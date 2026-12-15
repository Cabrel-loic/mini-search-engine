"""The search engine facade used by the web app, the CLI and the experiments.

It owns the documents, the text pipeline, the positional index and the
rankers, and hides how they are wired together.  The index is loaded from
disk when a matching saved copy exists and built (then saved) otherwise.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import config
import cranfield
from boolean import MAX_QUERY_LENGTH, BooleanEngine, QueryError
from improve import GUIDE_PRF, TUNED_PRF, HybridRanker, PRFConfig, RocchioPRF
from index import IndexFormatError, InvertedIndex, collection_fingerprint
from lsi import LSI
from ranking import BM25, CompiledPostings, Ranker, TfIdfCosine, query_weights
from snippets import Segment, highlight_text, make_snippet
from suggest import SpellingLexicon
from textproc import TextPipeline

log = logging.getLogger(__name__)

#: Ranking models offered to users, best first.
MODELS = {
    "hybrid": "Hybrid (BM25 + feedback + LSI)",
    "bm25_prf": "BM25 with pseudo-relevance feedback",
    "bm25": "BM25",
    "tfidf": "tf-idf (cosine)",
    "lsi": "LSI (latent semantic)",
}
DEFAULT_MODEL = "hybrid"
LSI_DIMENSIONS = 150
HYBRID_ALPHA = 0.5


@dataclass
class Hit:
    """One search result ready for display."""

    rank: int
    doc_id: int
    title: str
    score: float
    snippet: List[Segment] = field(default_factory=list)
    authors: str = ""
    source: str = ""
    abstract: str = ""
    matched: List[str] = field(default_factory=list)
    added: List[str] = field(default_factory=list)
    parts: Optional[Dict[str, float]] = None


class SearchEngine:
    """Documents + index + rankers behind one small interface."""

    def __init__(
        self,
        docs: Sequence[cranfield.Record],
        index: InvertedIndex,
        pipeline: TextPipeline,
        index_dir: Optional[Path] = None,
    ) -> None:
        self.docs = {int(d["id"]): d for d in docs}  # type: ignore[arg-type]
        self.index = index
        self.pipeline = pipeline
        self.index_dir = Path(index_dir) if index_dir else None
        self.compiled = CompiledPostings(index)
        self._rankers: Dict[str, Ranker] = {}
        self._boolean = BooleanEngine(index, pipeline)
        self.spelling = SpellingLexicon(
            (cranfield.doc_text(doc) for doc in self.docs.values()),
            pipeline,
        )

    # ------------------------------------------------------------------
    @classmethod
    def from_collection(
        cls,
        stop: bool = True,
        stem: bool = True,
        index_dir: Optional[Path] = None,
        rebuild: bool = False,
    ) -> "SearchEngine":
        """Load the saved JSON index when its fingerprint matches, else build it."""
        index_dir = Path(index_dir or config.INDEX_DIR)
        docs = cranfield.load_documents()
        pipeline = TextPipeline(stop=stop, stem=stem)
        fingerprint = collection_fingerprint(stop, stem, title_repeat=1)
        path = index_dir / f"index_{pipeline.name}.json"
        index = None
        if path.exists() and not rebuild:
            try:
                index = InvertedIndex.load(path)
                if not _index_current(index, fingerprint, stop, stem, len(docs)):
                    log.info("Index %s does not match the collection; rebuilding", path.name)
                    index = None
            except IndexFormatError as exc:
                log.warning("Ignoring unusable index file: %s", exc)
        if index is None:
            log.info("Building the index (%s)", pipeline.name)
            index = InvertedIndex.build(docs, pipeline)
            index.config["fingerprint"] = fingerprint
            size = index.save(path)
            log.info("Saved %s (%d bytes, %d documents)", path.name, size, index.N)
        else:
            log.info("Loaded index %s (%d documents)", path.name, index.N)
        return cls(docs, index, pipeline, index_dir)

    # ------------------------------------------------------------------
    # Rankers (built on first use)
    # ------------------------------------------------------------------
    def ranker(self, model: str) -> Ranker:
        if model not in MODELS:
            raise ValueError(f"unknown model {model!r}")
        if model not in self._rankers:
            self._rankers[model] = self._make(model)
        return self._rankers[model]

    def _make(self, model: str) -> Ranker:
        c = self.compiled
        if model == "bm25":
            return BM25(self.index, compiled=c)
        if model == "tfidf":
            return TfIdfCosine(self.index, compiled=c)
        if model == "lsi":
            cache = (
                self.index_dir / f"lsi_{self.pipeline.name}_{LSI_DIMENSIONS}.npz"
                if self.index_dir
                else None
            )
            return LSI(self.index, k=LSI_DIMENSIONS, compiled=c, cache=cache)
        if model == "bm25_prf":
            return RocchioPRF(self.ranker("bm25"), TUNED_PRF)  # type: ignore[arg-type]
        return HybridRanker(
            self.ranker("bm25_prf"), self.ranker("lsi"), HYBRID_ALPHA  # type: ignore[arg-type]
        )

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def analyze_query(self, text: str) -> Dict[str, float]:
        """Query -> ``{term: weight}`` with the same pipeline as the documents."""
        return query_weights(self.pipeline.analyze(text))

    def suggest(self, text: str) -> Optional[str]:
        """A spelling alternative using only words from the collection, or None."""
        return self.spelling.rewrite(text, self.index.postings)

    def rank_all(self, text: str, model: str = DEFAULT_MODEL) -> List[int]:
        """Full ranking of every document (used for evaluation)."""
        return self.ranker(model).rank(self.analyze_query(text))

    def search(
        self,
        text: str,
        model: str = DEFAULT_MODEL,
        limit: Optional[int] = None,
        offset: int = 0,
        k: Optional[int] = None,
    ) -> "SearchPage":
        """One page of ranked results, with the total number of matches."""
        text = _guard(text)
        limit, offset = _window(limit, offset, k)
        weights = self.analyze_query(text)
        if not weights:
            return SearchPage([], 0, offset, limit, original_terms=[])
        ranker = self.ranker(model)
        pairs, total = ranker.page(weights, limit, offset)
        expanded, added = self._expansion(model, weights)
        highlight = dict(weights)
        highlight.update({term: 1.0 for term in added})
        hits = [
            self._hit(i, doc_id, score, highlight, weights, added, model)
            for i, (doc_id, score) in enumerate(pairs, start=offset + 1)
        ]
        return SearchPage(
            hits,
            total,
            offset,
            limit,
            original_terms=sorted(weights),
            expanded_terms=added,
        )

    def boolean_search(
        self,
        text: str,
        limit: Optional[int] = None,
        offset: int = 0,
        k: Optional[int] = None,
    ) -> "SearchPage":
        """Boolean / phrase query; one page, still in document-number order."""
        text = _guard(text)
        limit, offset = _window(limit, offset, k)
        matches = self._boolean.search(text)  # may raise QueryError
        terms = set(self.pipeline.analyze(" ".join(_words(text))))
        weights = dict.fromkeys(terms, 1.0)
        page = matches[offset : offset + limit]
        hits = [
            self._hit(i, doc_id, 0.0, weights, weights, [], "boolean")
            for i, doc_id in enumerate(page, start=offset + 1)
        ]
        return SearchPage(
            hits,
            len(matches),
            offset,
            limit,
            ignored=list(self._boolean.ignored),
            original_terms=sorted(terms),
        )

    # ------------------------------------------------------------------
    def _expansion(self, model: str, weights: Dict[str, float]) -> Tuple[Dict[str, float], List[str]]:
        ranker = self._rankers.get(model)
        if isinstance(ranker, HybridRanker):
            expanded = ranker.prf.expand(weights)
        elif isinstance(ranker, RocchioPRF):
            expanded = ranker.expand(weights)
        else:
            expanded = dict(weights)
        added = sorted(term for term in expanded if term not in weights)
        return expanded, added

    def _parts(self, model: str, doc_id: int) -> Optional[Dict[str, float]]:
        ranker = self._rankers.get(model)
        if not isinstance(ranker, HybridRanker) or not ranker.last_parts:
            return None
        prf_scores, lsi_scores = ranker.last_parts
        row = self.compiled.row_of[doc_id]

        def scaled(scores) -> float:
            top = float(scores.max()) if scores.size else 0.0
            return round(float(scores[row] / top), 3) if top > 0 else 0.0

        return {"bm25_feedback": scaled(prf_scores), "lsi": scaled(lsi_scores)}

    def _hit(
        self,
        rank: int,
        doc_id: int,
        score: float,
        highlight: Dict[str, float],
        query_terms: Dict[str, float],
        added_terms: Sequence[str],
        model: str,
    ) -> Hit:
        doc = self.docs[doc_id]
        abstract = str(doc.get("W", ""))
        matched = sorted(term for term in query_terms if self.index.tf(term, doc_id))
        added = [term for term in added_terms if self.index.tf(term, doc_id)]
        return Hit(
            rank=rank,
            doc_id=doc_id,
            title=cranfield.doc_title(doc),
            score=score,
            snippet=make_snippet(abstract, highlight, self.pipeline),
            authors=str(doc.get("A", "")),
            source=str(doc.get("B", "")),
            abstract=abstract,
            matched=matched,
            added=added,
            parts=self._parts(model, doc_id),
        )

    def document(
        self, doc_id: int, highlight: Optional[Dict[str, float]] = None
    ) -> Optional[Hit]:
        """Full record for the detail page (None if the number is unknown)."""
        doc = self.docs.get(doc_id)
        if doc is None:
            return None
        abstract = str(doc.get("W", ""))
        if highlight and abstract:
            snippet = highlight_text(abstract, highlight, self.pipeline)
        elif abstract:
            snippet = [(abstract, False)]
        else:
            snippet = []
        return Hit(
            rank=0,
            doc_id=doc_id,
            title=cranfield.doc_title(doc),
            score=0.0,
            snippet=snippet,
            authors=str(doc.get("A", "")),
            source=str(doc.get("B", "")),
            abstract=abstract,
        )


@dataclass
class BooleanResult:
    total: int
    hits: List[Hit]
    ignored: List[str]


@dataclass
class SearchPage:
    """One window of a result list, plus the metadata the page and API share."""

    hits: List[Hit]
    total: int
    offset: int
    limit: int
    ignored: List[str] = field(default_factory=list)
    original_terms: List[str] = field(default_factory=list)
    expanded_terms: List[str] = field(default_factory=list)

    @property
    def page(self) -> int:
        if self.limit <= 0:
            return 1
        return self.offset // self.limit + 1

    @property
    def pages(self) -> int:
        if self.total <= 0 or self.limit <= 0:
            return 0
        return (self.total + self.limit - 1) // self.limit


def _index_current(
    index: InvertedIndex, fingerprint: str, stop: bool, stem: bool, n_docs: int
) -> bool:
    """True when a saved index was built from this collection and these settings."""
    cfg = index.config
    try:
        title_repeat = int(cfg.get("title_repeat", 1))
    except (TypeError, ValueError):
        return False
    return (
        cfg.get("fingerprint") == fingerprint
        and cfg.get("stop") is stop
        and cfg.get("stem") is stem
        and title_repeat == 1
        and index.N == n_docs
    )


def _guard(text: str) -> str:
    """Strip the query and reject text longer than the Boolean parser allows."""
    text = "" if text is None else str(text).strip()
    if len(text) > MAX_QUERY_LENGTH:
        raise QueryError(f"The query is too long (maximum {MAX_QUERY_LENGTH} characters).")
    return text


def _window(limit: Optional[int], offset: int, k: Optional[int]) -> Tuple[int, int]:
    """Normalise ``limit`` / ``offset``. ``k`` is the older name for ``limit``."""
    if k is not None:
        limit = k
    if limit is None:
        limit = config.TOP_K
    limit = max(0, min(int(limit), config.MAX_RESULTS))
    offset = max(0, int(offset))
    return limit, offset


def _words(text: str) -> List[str]:
    """Query words without operators, quotes and brackets (for highlighting)."""
    import re

    return [w for w in re.findall(r"[A-Za-z0-9]+", text) if w.upper() not in ("AND", "OR", "NOT")]


__all__ = [
    "SearchEngine",
    "Hit",
    "BooleanResult",
    "SearchPage",
    "QueryError",
    "MODELS",
    "DEFAULT_MODEL",
    "GUIDE_PRF",
    "TUNED_PRF",
    "PRFConfig",
]

"""Milestone M6: pseudo-relevance feedback and the hybrid ranker.

``RocchioPRF`` is the improvement asked for by the brief (option A).  Run
BM25, assume the top ``k`` documents are relevant, average their normalised
tf-idf vectors (the Rocchio centroid with gamma = 0), add the ``m`` strongest
terms that are not already in the query with weight ``w`` and rank again.

``HybridRanker`` goes one step further.  Feedback documents are weighted by
their first-pass score (a good first result counts more than a doubtful
one), and the expanded BM25 ranking is fused with an LSI ranking, a
semantic signal that does not depend on exact word matches.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Mapping, Optional

import numpy as np

from fusion import linear_fusion
from lsi import LSI
from ranking import BM25, Ranker


@dataclass(frozen=True)
class PRFConfig:
    """Feedback settings.

    ``fb_docs``      documents assumed relevant (k)
    ``fb_terms``     expansion terms added (m)
    ``weight``       weight of an added term (original terms keep weight 1)
    ``scaled``       scale an added term by its centroid weight relative to
                     the strongest one (otherwise every added term gets ``weight``)
    ``score_weighted``  weight feedback documents by first-pass score
    """

    fb_docs: int = 10
    fb_terms: int = 10
    weight: float = 0.5
    scaled: bool = False
    score_weighted: bool = False

    def label(self) -> str:
        extra = ", scaled" if self.scaled else ""
        extra += ", score-weighted" if self.score_weighted else ""
        return f"k={self.fb_docs}, m={self.fb_terms}, w={self.weight}{extra}"


#: The settings of the course guide (Option A), fixed before any tuning.
GUIDE_PRF = PRFConfig(10, 10, 0.5, False, False)
#: The settings chosen for the shipped engine (see run_experiments.py).
TUNED_PRF = PRFConfig(8, 10, 1.0, True, True)


class RocchioPRF(Ranker):
    """BM25 with Rocchio pseudo-relevance feedback."""

    name = "bm25+prf"

    def __init__(
        self,
        bm25: BM25,
        config: PRFConfig = GUIDE_PRF,
        first_pass: Optional[Ranker] = None,
    ) -> None:
        super().__init__(bm25.index, bm25.compiled)
        self.bm25 = bm25
        self.config = config
        self.first_pass = first_pass or bm25
        self._vectors = self._unit_vectors()
        self._exp_key: Optional[tuple] = None
        self._exp_value: Dict[str, float] = {}

    def _unit_vectors(self) -> Dict[int, Dict[str, float]]:
        """Length-normalised tf-idf vector of every document (by row)."""
        index, comp = self.index, self.compiled
        raw: Dict[int, Dict[str, float]] = defaultdict(dict)
        for term, docs in index.postings.items():
            idf = math.log10(index.N / len(docs))
            for doc_id, positions in docs.items():
                raw[comp.row_of[doc_id]][term] = (1.0 + math.log10(len(positions))) * idf
        vectors = {}
        for row, vec in raw.items():
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            vectors[row] = {t: v / norm for t, v in vec.items()}
        return vectors

    def expand(
        self, query: Mapping[str, float], first_scores: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """Return the query plus its feedback terms.

        The same query is expanded only once.  The search page asks for the
        added terms after scoring, and this keeps that second look free.
        """
        key = None if first_scores is not None else tuple(sorted(query.items()))
        if key is not None and key == self._exp_key:
            return dict(self._exp_value)
        cfg = self.config
        scores = self.first_pass.score(query) if first_scores is None else first_scores
        top = np.lexsort((self.compiled.doc_ids, -scores))[: cfg.fb_docs]
        best = float(scores[top[0]]) if len(top) else 0.0
        if best <= 0:
            return dict(query)
        centroid: Dict[str, float] = defaultdict(float)
        for row in top:
            if scores[row] <= 0:
                continue
            factor = scores[row] / best if cfg.score_weighted else 1.0
            for term, value in self._vectors.get(int(row), {}).items():
                centroid[term] += factor * value
        candidates = sorted(((v, t) for t, v in centroid.items() if t not in query), reverse=True)[
            : cfg.fb_terms
        ]
        expanded = dict(query)
        if candidates:
            strongest = candidates[0][0]
            for value, term in candidates:
                expanded[term] = cfg.weight * (value / strongest if cfg.scaled else 1.0)
        if key is not None:
            self._exp_key = key
            self._exp_value = expanded
        return dict(expanded)

    def score(self, query: Mapping[str, float]) -> np.ndarray:
        return self.bm25.score(self.expand(query))


class HybridRanker(Ranker):
    """Expanded BM25 fused with LSI: the strongest model of the project."""

    name = "hybrid"

    def __init__(
        self,
        prf: RocchioPRF,
        lsi: LSI,
        alpha: float = 0.5,
    ) -> None:
        super().__init__(prf.index, prf.compiled)
        self.prf, self.lsi, self.alpha = prf, lsi, alpha
        self.last_parts: Optional[tuple] = None

    def score(self, query: Mapping[str, float]) -> np.ndarray:
        prf_scores = self.prf.score(query)
        lsi_scores = self.lsi.score(query)
        self.last_parts = (prf_scores, lsi_scores)
        return linear_fusion(prf_scores, lsi_scores, self.alpha)

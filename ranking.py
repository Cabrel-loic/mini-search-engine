"""Ranked retrieval: tf-idf with cosine and BM25 (milestone M4).

Both models are written from the formulas of Lectures 6 and 7 and score
*term at a time*: for every query term only its postings are visited and a
score is accumulated per document.  No loop ever runs over all 1,400
documents for each term.

Every ranker returns a score for each of the N documents (zero for documents
that share no term with the query).  :func:`rank_documents` turns scores into
the full ranked list, ties broken by document number, as TREC-style
evaluation requires.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

import config
from index import InvertedIndex

QueryWeights = Mapping[str, float]


class CompiledPostings:
    """Numpy view of an :class:`InvertedIndex` for fast term-at-a-time scoring.

    Documents are addressed by their row ``0..N-1`` (document numbers sorted),
    so scores live in one dense float array.
    """

    def __init__(self, index: InvertedIndex) -> None:
        self.index = index
        self.doc_ids = np.asarray(index.doc_ids, dtype=np.int64)
        self.row_of = {d: i for i, d in enumerate(index.doc_ids)}
        self.doc_len = np.asarray([index.doc_len[d] for d in index.doc_ids], dtype=np.float64)
        self._cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def term(self, term: str) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(rows, tf)`` arrays of a term (empty arrays if unknown)."""
        hit = self._cache.get(term)
        if hit is None:
            postings = self.index.postings.get(term, {})
            rows = np.fromiter(
                (self.row_of[d] for d in postings), dtype=np.int64, count=len(postings)
            )
            tfs = np.fromiter(
                (len(p) for p in postings.values()), dtype=np.float64, count=len(postings)
            )
            hit = self._cache[term] = (rows, tfs)
        return hit


def rank_documents(scores: np.ndarray, doc_ids: np.ndarray) -> List[int]:
    """All documents, best first; equal scores ordered by document number."""
    order = np.lexsort((doc_ids, -scores))
    return [int(d) for d in doc_ids[order]]


class Ranker:
    """Base class: subclasses implement :meth:`score`."""

    name = "ranker"

    def __init__(self, index: InvertedIndex, compiled: CompiledPostings = None) -> None:
        self.index = index
        self.compiled = compiled or CompiledPostings(index)

    def score(self, query: QueryWeights) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def rank(self, query: QueryWeights) -> List[int]:
        """Full ranking of all documents for a weighted query."""
        return rank_documents(self.score(query), self.compiled.doc_ids)

    def page(
        self, query: QueryWeights, limit: int = config.TOP_K, offset: int = 0
    ) -> Tuple[List[Tuple[int, float]], int]:
        """``(hits, total)`` for documents with score > 0.

        ``hits`` is the slice ``[offset, offset + limit)`` of the full ranking.
        Ties break by document number, the same order as :func:`rank_documents`.
        """
        limit = max(0, int(limit))
        offset = max(0, int(offset))
        scores = self.score(query)
        order = np.lexsort((self.compiled.doc_ids, -scores))
        ranked = [int(i) for i in order if scores[i] > 0]
        window = ranked[offset : offset + limit]
        hits = [(int(self.compiled.doc_ids[i]), float(scores[i])) for i in window]
        return hits, len(ranked)

    def top(self, query: QueryWeights, k: int = config.TOP_K) -> List[Tuple[int, float]]:
        """Top ``k`` ``(doc_id, score)`` pairs, only documents with score > 0."""
        return self.page(query, k, 0)[0]


# ----------------------------------------------------------------------
# tf-idf with cosine similarity (Lecture 6)
# ----------------------------------------------------------------------
class TfIdfCosine(Ranker):
    """Weight ``(1 + log10 tf) * log10(N / df)`` for documents and queries.

    The score is the cosine between the query and the document vector.  The
    length of every document vector is computed once, at construction.
    """

    name = "tfidf"

    def __init__(self, index: InvertedIndex, compiled: CompiledPostings = None) -> None:
        super().__init__(index, compiled)
        n = index.N
        self.idf = {t: math.log10(n / len(p)) for t, p in index.postings.items()}
        sq = np.zeros(n, dtype=np.float64)
        for term in index.postings:
            rows, tfs = self.compiled.term(term)
            w = (1.0 + np.log10(tfs)) * self.idf[term]
            np.add.at(sq, rows, w * w)
        self.doc_norm = np.sqrt(sq)

    def doc_weight(self, term: str) -> Tuple[np.ndarray, np.ndarray]:
        rows, tfs = self.compiled.term(term)
        return rows, (1.0 + np.log10(tfs)) * self.idf.get(term, 0.0)

    def score(self, query: QueryWeights) -> np.ndarray:
        scores = np.zeros(self.index.N, dtype=np.float64)
        q_sq = 0.0
        for term, qtf in query.items():
            if term not in self.index.postings or qtf <= 0:
                continue
            wq = (1.0 + math.log10(qtf)) * self.idf[term] if qtf >= 1 else qtf * self.idf[term]
            q_sq += wq * wq
            rows, wd = self.doc_weight(term)
            scores[rows] += wq * wd
        if q_sq == 0.0:
            return scores
        norm = self.doc_norm * math.sqrt(q_sq)
        np.divide(scores, norm, out=scores, where=norm > 0)
        return scores


# ----------------------------------------------------------------------
# BM25 (Lecture 7)
# ----------------------------------------------------------------------
class BM25(Ranker):
    """Okapi BM25, written from the formula.

    ``score(d, q) = sum_t qtf * idf(t) * tf (k1 + 1) / (tf + k1 (1 - b + b |d| / avgdl))``

    Parameters
    ----------
    k1, b:
        Saturation and length-normalisation parameters (defaults 1.2 / 0.75).
    idf:
        ``"floor"``  ``max(0, ln((N - df + 0.5) / (df + 0.5)))``: the Okapi
        form, floored at zero so very common terms never *punish* a document;
        ``"lucene"`` ``ln(1 + (N - df + 0.5) / (df + 0.5))``: always positive;
        ``"okapi"``  the raw Okapi form, which turns negative for df > N / 2.
    """

    name = "bm25"

    def __init__(
        self,
        index: InvertedIndex,
        k1: float = config.BM25_K1,
        b: float = config.BM25_B,
        idf: str = "floor",
        compiled: CompiledPostings = None,
    ) -> None:
        super().__init__(index, compiled)
        if idf not in ("floor", "lucene", "okapi"):
            raise ValueError(f"unknown idf variant: {idf!r}")
        self.k1, self.b, self.idf_kind = k1, b, idf
        avgdl = index.avgdl or 1.0
        self._len_norm = k1 * (1.0 - b + b * self.compiled.doc_len / avgdl)
        self._impact: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def idf(self, term: str) -> float:
        n, df = self.index.N, self.index.df(term)
        raw = (n - df + 0.5) / (df + 0.5)
        if self.idf_kind == "lucene":
            return math.log(1.0 + raw)
        value = math.log(raw)
        return max(0.0, value) if self.idf_kind == "floor" else value

    def impact(self, term: str) -> Tuple[np.ndarray, np.ndarray]:
        """Per-document contribution of ``term`` (idf already multiplied in)."""
        hit = self._impact.get(term)
        if hit is None:
            rows, tfs = self.compiled.term(term)
            weights = self.idf(term) * tfs * (self.k1 + 1.0) / (tfs + self._len_norm[rows])
            hit = self._impact[term] = (rows, weights)
        return hit

    def score(self, query: QueryWeights) -> np.ndarray:
        scores = np.zeros(self.index.N, dtype=np.float64)
        for term, weight in query.items():
            if term not in self.index.postings or weight == 0:
                continue
            rows, impact = self.impact(term)
            scores[rows] += weight * impact
        return scores


# ----------------------------------------------------------------------
# Query helpers
# ----------------------------------------------------------------------
def query_weights(terms: Sequence[str]) -> Dict[str, float]:
    """Query term frequencies: a repeated word counts once per occurrence."""
    return {t: float(c) for t, c in Counter(terms).items()}

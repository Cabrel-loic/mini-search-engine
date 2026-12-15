"""Latent semantic indexing: a semantic retrieval signal that works offline.

The (document x term) tf-idf matrix is factorised with a truncated SVD and
documents and queries are compared in the ``k``-dimensional latent space.
Words that occur in similar contexts (``wing`` / ``airfoil`` / ``lift``) end
up close together, so LSI finds documents that share *meaning* with a query
but few exact words.  That is exactly what BM25 cannot do, which makes the
two models complementary.

Only numpy is needed.  Instead of a full SVD of the 1,400 x ~4,700 matrix
the 1,400 x 1,400 Gram matrix ``X X^T`` is diagonalised (a few hundred
milliseconds); its eigenvectors are the left singular vectors.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Mapping, Optional

import numpy as np

from index import InvertedIndex
from ranking import CompiledPostings, Ranker


class LSI(Ranker):
    """Cosine ranking in a ``k``-dimensional latent semantic space."""

    name = "lsi"

    def __init__(
        self,
        index: InvertedIndex,
        k: int = 150,
        compiled: Optional[CompiledPostings] = None,
        cache: Optional[Path] = None,
    ) -> None:
        super().__init__(index, compiled)
        self.k = min(k, index.N - 1)
        self.vocab = index.vocabulary()
        self.term_row = {t: i for i, t in enumerate(self.vocab)}
        self.idf = {t: math.log10(index.N / index.df(t)) for t in self.vocab}
        if not (cache and self._load(Path(cache))):
            self._fit()
            if cache:
                self._save(Path(cache))

    # ------------------------------------------------------------------
    def _fingerprint(self) -> np.ndarray:
        idx = self.index
        return np.asarray([idx.N, len(self.vocab), idx.total_tokens, self.k])

    def _source(self) -> str:
        """Index fingerprint, so a rebuilt collection cannot reuse this cache."""
        return str(self.index.config.get("fingerprint", ""))

    def _matrix(self) -> np.ndarray:
        """Row-normalised tf-idf matrix, documents x terms."""
        x = np.zeros((self.index.N, len(self.vocab)), dtype=np.float64)
        for term, col in self.term_row.items():
            rows, tfs = self.compiled.term(term)
            x[rows, col] = (1.0 + np.log10(tfs)) * self.idf[term]
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        np.divide(x, norms, out=x, where=norms > 0)
        return x

    def _fit(self) -> None:
        x = self._matrix()
        gram = x @ x.T
        eigvals, eigvecs = np.linalg.eigh(gram)  # ascending order
        top = np.argsort(eigvals)[::-1][: self.k]
        sigma = np.sqrt(np.clip(eigvals[top], 1e-12, None))
        u = eigvecs[:, top]
        self.vt = (u.T @ x) / sigma[:, None]  # k x V term loadings
        docs = u * sigma  # documents in latent space
        norms = np.linalg.norm(docs, axis=1, keepdims=True)
        self.doc_vectors = np.divide(docs, norms, out=np.zeros_like(docs), where=norms > 0)

    def _save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp.npz")
        try:
            np.savez_compressed(
                tmp,
                fingerprint=self._fingerprint(),
                source=np.asarray(self._source()),
                vt=self.vt,
                docs=self.doc_vectors,
            )
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    def _load(self, path: Path) -> bool:
        """Load a cached factorisation; False if absent, corrupt or stale."""
        if not path.exists():
            return False
        try:
            with np.load(path) as data:
                if not np.array_equal(data["fingerprint"], self._fingerprint()):
                    return False
                source = data["source"].item() if "source" in data.files else ""
                if str(source) != self._source():
                    return False
                vt = np.array(data["vt"], dtype=np.float64)
                docs = np.array(data["docs"], dtype=np.float64)
            if vt.shape != (self.k, len(self.vocab)) or docs.shape != (self.index.N, self.k):
                return False
            self.vt, self.doc_vectors = vt, docs
        except (OSError, ValueError, KeyError):
            return False
        return True

    # ------------------------------------------------------------------
    def score(self, query: Mapping[str, float]) -> np.ndarray:
        """Cosine between the folded-in query and every document."""
        qv = np.zeros(len(self.vocab), dtype=np.float64)
        for term, weight in query.items():
            col = self.term_row.get(term)
            if col is None or weight <= 0:
                continue
            tf_part = 1.0 + math.log10(weight) if weight >= 1 else weight
            qv[col] = tf_part * self.idf[term]
        latent = self.vt @ qv
        norm = np.linalg.norm(latent)
        if norm == 0:
            return np.zeros(self.index.N, dtype=np.float64)
        return self.doc_vectors @ (latent / norm)

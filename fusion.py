"""Score normalisation and fusion helpers used by the hybrid ranker (M6)."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def max_normalize(scores: np.ndarray) -> np.ndarray:
    """Divide by the largest score so the best document gets 1.0."""
    top = float(scores.max()) if scores.size else 0.0
    return scores / top if top > 0 else scores.copy()


def linear_fusion(first: np.ndarray, second: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """``alpha * first + (1 - alpha) * second`` after max-normalisation."""
    return alpha * max_normalize(first) + (1.0 - alpha) * max_normalize(second)


def reciprocal_rank_fusion(
    score_lists: Sequence[np.ndarray], doc_ids: np.ndarray, k: int = 60
) -> np.ndarray:
    """Reciprocal rank fusion: ``sum 1 / (k + rank)`` over the input rankings."""
    fused = np.zeros(len(doc_ids), dtype=np.float64)
    for scores in score_lists:
        order = np.lexsort((doc_ids, -scores))
        ranks = np.empty(len(doc_ids), dtype=np.float64)
        ranks[order] = np.arange(1, len(doc_ids) + 1)
        fused += 1.0 / (k + ranks)
    return fused

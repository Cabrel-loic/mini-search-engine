"""Evaluation measures (milestone M5): P@k, average precision, nDCG@k.

Conventions, fixed once and used by every measure (they are repeated in the
README and the report because they decide whether numbers are comparable):

* Binary measures (P@10, AP) count the codes in ``RELEVANT_CODES`` (1-4).
* Judgments with the code -1 are NOT relevant and have gain 0.
* nDCG@k uses the grades: gain 4, 3, 2, 1 for codes 1, 2, 3, 4 (small code =
  more relevant), discount ``1 / log2(rank + 1)``, and the ideal ranking is
  built from all judged documents of the query.
* Queries are averaged over all 225, including those that score 0.
* Average precision divides by the number of relevant documents, so relevant
  documents that are never retrieved (document 995 for query 125) count as 0.
"""

from __future__ import annotations

import math
import random
from typing import Dict, Iterable, Mapping, Sequence, Set, Tuple

from cranfield import GAIN, RELEVANT_CODES, relevant_set

MEASURES = ("P@10", "MAP", "nDCG@10")


def precision_at_k(ranking: Sequence[int], relevant: Set[int], k: int = 10) -> float:
    """Fraction of the first ``k`` results that are relevant."""
    if k <= 0:
        return 0.0
    return sum(1 for d in ranking[:k] if d in relevant) / k


def average_precision(ranking: Sequence[int], relevant: Set[int]) -> float:
    """Mean of the precision values at each rank holding a relevant document."""
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for rank, doc_id in enumerate(ranking, start=1):
        if doc_id in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)


def dcg(gains: Iterable[float]) -> float:
    return sum(g / math.log2(rank + 1) for rank, g in enumerate(gains, start=1))


def ndcg_at_k(ranking: Sequence[int], judgments: Mapping[int, int], k: int = 10) -> float:
    """Graded nDCG@k; ``judgments`` is ``{doc_id: code}`` for one query."""
    gains = [GAIN.get(judgments.get(d, 0), 0) for d in ranking[:k]]
    ideal = sorted((GAIN.get(c, 0) for c in judgments.values()), reverse=True)[:k]
    best = dcg(ideal)
    return dcg(gains) / best if best else 0.0


def evaluate_query(
    ranking: Sequence[int],
    judgments: Mapping[int, int],
    codes: Sequence[int] = RELEVANT_CODES,
) -> Dict[str, float]:
    """The three measures for one query."""
    relevant = relevant_set(dict(judgments), codes)
    return {
        "P@10": precision_at_k(ranking, relevant, 10),
        "MAP": average_precision(ranking, relevant),
        "nDCG@10": ndcg_at_k(ranking, judgments, 10),
    }


def evaluate_run(
    run: Mapping[int, Sequence[int]],
    qrels: Mapping[int, Mapping[int, int]],
    codes: Sequence[int] = RELEVANT_CODES,
) -> Dict[int, Dict[str, float]]:
    """Per-query measures for ``run = {qid: ranking}``."""
    return {qid: evaluate_query(r, qrels.get(qid, {}), codes) for qid, r in run.items()}


def mean_scores(
    per_query: Mapping[int, Mapping[str, float]], qids: Iterable[int] = None
) -> Dict[str, float]:
    """Average each measure over ``qids`` (default: every query in the run)."""
    keys = list(per_query) if qids is None else list(qids)
    if not keys:
        return {m: 0.0 for m in MEASURES}
    return {m: sum(per_query[q][m] for q in keys) / len(keys) for m in MEASURES}


# ----------------------------------------------------------------------
# Comparing two systems
# ----------------------------------------------------------------------
def win_loss_tie(
    base: Mapping[int, Mapping[str, float]],
    new: Mapping[int, Mapping[str, float]],
    measure: str = "MAP",
    eps: float = 1e-9,
) -> Tuple[int, int, int]:
    """Queries where ``new`` is better, worse and equal (by ``measure``)."""
    better = worse = tie = 0
    for qid in base:
        diff = new[qid][measure] - base[qid][measure]
        if diff > eps:
            better += 1
        elif diff < -eps:
            worse += 1
        else:
            tie += 1
    return better, worse, tie


def randomization_test(
    base: Mapping[int, Mapping[str, float]],
    new: Mapping[int, Mapping[str, float]],
    measure: str = "MAP",
    trials: int = 10000,
    seed: int = 13,
) -> float:
    """Two-sided paired randomisation (sign-flip) test p-value.

    Recommended by Smucker, Allan and Carterette (CIKM 2007) for comparing
    two systems on per-query scores.
    """
    diffs = [new[q][measure] - base[q][measure] for q in base]
    observed = abs(sum(diffs))
    rng = random.Random(seed)
    extreme = 0
    for _ in range(trials):
        total = sum(d if rng.random() < 0.5 else -d for d in diffs)
        if abs(total) >= observed - 1e-12:
            extreme += 1
    return (extreme + 1) / (trials + 1)

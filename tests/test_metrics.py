"""M5: metric code, checked on the walkthrough of the brief and on paper."""

import math

import pytest

import metrics


def test_walkthrough_of_the_brief():
    # query 1: ranking [2, 1, 3], relevant {2}  -> AP 1.0
    # query 2: ranking [3, 2, 1], relevant {1}  -> AP 1/3
    # query 3: ranking [3, 2, 1], relevant {2, 3} -> AP 1.0
    aps = [
        metrics.average_precision([2, 1, 3], {2}),
        metrics.average_precision([3, 2, 1], {1}),
        metrics.average_precision([3, 2, 1], {2, 3}),
    ]
    assert aps == pytest.approx([1.0, 1 / 3, 1.0])
    assert sum(aps) / 3 == pytest.approx(0.778, abs=0.001)


def test_precision_counts_missing_ranks_as_misses():
    assert metrics.precision_at_k([1, 2], {1, 2}, 10) == pytest.approx(0.2)
    assert metrics.precision_at_k([1, 2, 3], {9}, 3) == 0.0


def test_average_precision_penalises_unretrieved_relevant_documents():
    assert metrics.average_precision([1], {1, 99}) == pytest.approx(0.5)
    assert metrics.average_precision([1], set()) == 0.0


def test_ndcg_gain_rises_as_code_falls():
    judgments = {1: 1, 2: 4}  # doc 1 is the better one
    best_first = metrics.ndcg_at_k([1, 2], judgments)
    worst_first = metrics.ndcg_at_k([2, 1], judgments)
    assert best_first == pytest.approx(1.0) and worst_first < 1.0
    ideal = 4 + 1 / math.log2(3)
    assert worst_first == pytest.approx((1 + 4 / math.log2(3)) / ideal)


def test_code_minus_one_is_not_relevant_and_has_no_gain():
    judgments = {1: -1, 2: 3}
    assert metrics.evaluate_query([1, 2], judgments)["P@10"] == pytest.approx(0.1)
    assert metrics.ndcg_at_k([1, 2], judgments) == pytest.approx((2 / math.log2(3)) / 2)


def test_queries_without_judgments_score_zero():
    assert metrics.evaluate_query([1, 2, 3], {}) == {"P@10": 0.0, "MAP": 0.0, "nDCG@10": 0.0}


def test_win_loss_and_randomisation_test():
    base = {i: {"P@10": 0, "MAP": 0.1, "nDCG@10": 0} for i in range(1, 41)}
    new = {
        i: {"P@10": 0, "MAP": 0.1 + (0.05 if i <= 30 else -0.01), "nDCG@10": 0}
        for i in range(1, 41)
    }
    assert metrics.win_loss_tie(base, new) == (30, 10, 0)
    assert metrics.randomization_test(base, new, trials=2000) < 0.01
    assert metrics.randomization_test(base, base, trials=500) == pytest.approx(1.0)

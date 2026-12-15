"""M6: feedback, LSI and the hybrid ranker."""

import numpy as np
import pytest

import metrics
from fusion import linear_fusion, max_normalize, reciprocal_rank_fusion
from improve import GUIDE_PRF, TUNED_PRF, HybridRanker, RocchioPRF
from lsi import LSI
from ranking import BM25, query_weights


@pytest.fixture(scope="module")
def systems(stem_index):
    pipeline, index = stem_index
    bm25 = BM25(index)
    return pipeline, bm25, RocchioPRF(bm25, TUNED_PRF), LSI(index, k=150, compiled=bm25.compiled)


def _mean(ranker, pipeline, queries, qrels):
    run = {q["qid"]: ranker.rank(query_weights(pipeline.analyze(q["W"]))) for q in queries}
    return metrics.mean_scores(metrics.evaluate_run(run, qrels))


def test_expansion_adds_new_terms_only(systems, queries):
    pipeline, bm25, _, _ = systems
    prf = RocchioPRF(bm25, GUIDE_PRF)
    query = query_weights(pipeline.analyze(queries[0]["W"]))
    expanded = prf.expand(query)
    added = set(expanded) - set(query)
    assert 0 < len(added) <= GUIDE_PRF.fb_terms
    assert all(expanded[t] == GUIDE_PRF.weight for t in added)
    assert all(expanded[t] == query[t] for t in query)


def test_expansion_of_unknown_query_is_a_noop(systems):
    _, bm25, _, _ = systems
    assert RocchioPRF(bm25).expand({"zzzz": 1.0}) == {"zzzz": 1.0}


def test_prf_improves_map_over_bm25(systems, queries, qrels):
    pipeline, bm25, prf, _ = systems
    base = _mean(bm25, pipeline, queries, qrels)["MAP"]
    assert _mean(RocchioPRF(bm25, GUIDE_PRF), pipeline, queries, qrels)["MAP"] > base + 0.015
    assert _mean(prf, pipeline, queries, qrels)["MAP"] > base + 0.03


def test_hybrid_is_the_best_system(systems, queries, qrels):
    pipeline, bm25, prf, lsi = systems
    hybrid = _mean(HybridRanker(prf, lsi, 0.5), pipeline, queries, qrels)
    base = _mean(bm25, pipeline, queries, qrels)
    assert hybrid["MAP"] > base["MAP"] + 0.04
    assert hybrid["nDCG@10"] > base["nDCG@10"] + 0.04
    assert hybrid["MAP"] > _mean(prf, pipeline, queries, qrels)["MAP"]


def test_lsi_cache_round_trip(stem_index, tmp_path):
    _, index = stem_index
    path = tmp_path / "lsi.npz"
    first = LSI(index, k=20, cache=path)
    assert path.exists()
    second = LSI(index, k=20, cache=path)
    q = {"wing": 1.0, "flutter": 1.0}
    assert np.allclose(first.score(q), second.score(q))
    assert LSI(index, k=21, cache=path).k == 21  # other k: refitted, no crash
    assert second.score({"zzzz": 1.0}).max() == 0.0


def test_fusion_helpers():
    a, b = np.array([2.0, 0.0, 1.0]), np.array([0.0, 4.0, 2.0])
    assert max_normalize(a).tolist() == [1.0, 0.0, 0.5]
    assert max_normalize(np.zeros(2)).tolist() == [0.0, 0.0]
    assert linear_fusion(a, b, 0.5).tolist() == pytest.approx([0.5, 0.5, 0.5])
    fused = reciprocal_rank_fusion([a, b], np.array([1, 2, 3]), k=60)
    assert fused[0] == pytest.approx(fused[1])  # 1st + 3rd in either order
    assert fused[2] == pytest.approx(2 / 62)  # 2nd in both rankings

"""M4: own tf-idf and BM25, checked against the guide and against rank_bm25."""

import math

import pytest

import metrics
from index import InvertedIndex
from ranking import BM25, TfIdfCosine, query_weights, rank_documents
from textproc import TextPipeline


def _map(ranker, pipeline, queries, qrels):
    run = {q["qid"]: ranker.rank(query_weights(pipeline.analyze(q["W"]))) for q in queries}
    return metrics.mean_scores(metrics.evaluate_run(run, qrels))


@pytest.mark.parametrize(
    "stop, stem, expected",
    [
        (True, False, {"P@10": 0.231, "MAP": 0.291, "nDCG@10": 0.356}),
        (True, True, {"P@10": 0.239, "MAP": 0.315, "nDCG@10": 0.372}),
    ],
)
def test_bm25_reproduces_guide_table(docs, queries, qrels, stop, stem, expected):
    pipeline = TextPipeline(stop, stem)
    got = _map(BM25(InvertedIndex.build(docs, pipeline)), pipeline, queries, qrels)
    for key, value in expected.items():
        assert got[key] == pytest.approx(value, abs=0.002)


@pytest.mark.parametrize(
    "stem, expected",
    [
        (False, {"P@10": 0.204, "MAP": 0.254, "nDCG@10": 0.310}),
        (True, {"P@10": 0.221, "MAP": 0.276, "nDCG@10": 0.337}),
    ],
)
def test_tfidf_reproduces_guide_table(docs, queries, qrels, stem, expected):
    pipeline = TextPipeline(True, stem)
    got = _map(TfIdfCosine(InvertedIndex.build(docs, pipeline)), pipeline, queries, qrels)
    for key, value in expected.items():
        assert got[key] == pytest.approx(value, abs=0.002)


def test_bm25_close_to_rank_bm25_library(docs, queries, qrels):
    rank_bm25 = pytest.importorskip("rank_bm25")
    pipeline = TextPipeline(True, True)
    token_lists = [pipeline.analyze(d.get("T", "") + " " + d.get("W", "")) for d in docs]
    lib = rank_bm25.BM25Okapi(token_lists, k1=1.2, b=0.75)
    ids = [d["id"] for d in docs]
    run = {}
    for q in queries:
        scores = lib.get_scores(pipeline.analyze(q["W"]))
        run[q["qid"]] = [ids[i] for i in sorted(range(len(ids)), key=lambda i: (-scores[i], i))]
    lib_map = metrics.mean_scores(metrics.evaluate_run(run, qrels))["MAP"]
    ours = _map(BM25(InvertedIndex.build(docs, pipeline)), pipeline, queries, qrels)["MAP"]
    assert abs(ours - lib_map) < 0.01


def test_bm25_formula_on_a_tiny_collection():
    docs = [
        {"id": 1, "T": "wing lift", "W": ""},
        {"id": 2, "T": "wing", "W": ""},
        {"id": 3, "T": "plate", "W": ""},
        {"id": 4, "T": "plate shock", "W": ""},
    ]
    pipeline = TextPipeline(False, False)
    index = InvertedIndex.build(docs, pipeline)
    bm = BM25(index, k1=1.2, b=0.75, idf="okapi")
    idf = math.log((4 - 2 + 0.5) / (2 + 0.5))  # df(wing) = 2 -> idf 0
    assert bm.idf("wing") == pytest.approx(idf)
    lucene = BM25(index, idf="lucene")
    expected = math.log(1 + 1.0) * 1 * 2.2 / (1 + 1.2 * (1 - 0.75 + 0.75 * 2 / 1.5))
    assert lucene.score({"wing": 1.0})[0] == pytest.approx(expected)
    assert lucene.score({"wing": 1.0})[2] == 0.0  # document without the term


def test_floor_idf_never_negative_and_okapi_can_be(stem_index):
    _, index = stem_index
    assert BM25(index, idf="okapi").idf("flow") < 0
    assert BM25(index, idf="floor").idf("flow") == 0.0
    assert BM25(index, idf="lucene").idf("flow") > 0


def test_ranking_is_complete_and_ties_break_by_document_number(stem_index):
    pipeline, index = stem_index
    bm = BM25(index)
    ranking = bm.rank(query_weights(pipeline.analyze("flutter")))
    assert len(ranking) == 1400 and sorted(ranking) == list(range(1, 1401))
    zero_tail = ranking[bm.score(query_weights(["flutter"])).astype(bool).sum() :]
    assert zero_tail == sorted(zero_tail)


def test_top_returns_only_matching_documents(stem_index):
    pipeline, index = stem_index
    top = BM25(index).top(query_weights(pipeline.analyze("flutter")), 10)
    assert 0 < len(top) <= 10 and all(score > 0 for _, score in top)
    assert BM25(index).top({"zzzz": 1.0}) == []


def test_rank_documents_orders_scores_then_ids():
    import numpy as np

    assert rank_documents(np.array([1.0, 3.0, 3.0, 0.0]), np.array([10, 20, 30, 40])) == [
        20,
        30,
        10,
        40,
    ]

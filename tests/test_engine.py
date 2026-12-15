"""Facade: paging, query limits, and rebuilding a stale saved index."""

import pytest

from engine import QueryError, SearchEngine


def test_ranked_and_boolean_results_are_paged(engine):
    first = engine.search("heat transfer", "bm25", limit=5, offset=0)
    second = engine.search("heat transfer", "bm25", limit=5, offset=5)
    assert first.total == second.total and first.total > 5
    assert [hit.rank for hit in first.hits] == [1, 2, 3, 4, 5]
    assert second.hits[0].rank == 6
    assert first.hits[0].doc_id != second.hits[0].doc_id
    assert first.hits[0].matched

    boolean = engine.boolean_search("wing", limit=5, offset=5)
    assert boolean.total > 5 and boolean.hits[0].rank == 6 and boolean.pages > 1


def test_overlong_query_is_rejected_before_ranking(engine):
    with pytest.raises(QueryError):
        engine.search("wing " * 200)


def test_a_corrupt_index_file_is_rebuilt(tmp_path):
    first = SearchEngine.from_collection(index_dir=tmp_path)
    path = tmp_path / "index_stop+stem.json"
    path.write_text("{", encoding="utf-8")
    second = SearchEngine.from_collection(index_dir=tmp_path)
    assert second.index.N == first.index.N == 1400
    assert second.index.same_content(first.index)
    assert second.index.config.get("fingerprint")

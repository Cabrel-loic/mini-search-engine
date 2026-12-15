"""M1: the reader reproduces the numbers printed by the collection's verify_data.py."""

from collections import Counter

import cranfield


def test_counts(docs, queries, qrels):
    assert len(docs) == 1400
    assert len(queries) == 225
    assert len(qrels) == 225
    assert sum(len(v) for v in qrels.values()) == 1837


def test_relevance_code_counts(qrels):
    codes = Counter(c for judgments in qrels.values() for c in judgments.values())
    assert dict(codes) == {-1: 225, 1: 128, 2: 387, 3: 734, 4: 363}


def test_query_numbers_follow_file_order_not_dot_i(queries):
    assert [q["qid"] for q in queries] == list(range(1, 226))
    assert [q["id"] for q in queries[:4]] == [1, 2, 4, 8]  # the .I numbers skip


def test_empty_documents_are_kept(docs):
    by_id = {d["id"]: d for d in docs}
    assert [d["id"] for d in docs] == list(range(1, 1401))
    for doc_id in (471, 995):
        assert by_id[doc_id].get("T", "") == "" and by_id[doc_id].get("W", "") == ""
        assert cranfield.doc_title(by_id[doc_id]) == "(no title)"


def test_parse_small_sample():
    text = ".I 1\n.T\nA title\n.A\nsomeone\n.B\nsource\n.W\nfirst line\nsecond line\n"
    (record,) = cranfield.parse_cranfield(text)
    assert record["T"] == "A title" and record["W"] == "first line second line"


def test_relevant_set_codes():
    judgments = {1: 1, 2: 3, 3: 4, 4: -1}
    assert cranfield.relevant_set(judgments) == {1, 2, 3}
    assert cranfield.relevant_set(judgments, codes=(1, 2, 3)) == {1, 2}

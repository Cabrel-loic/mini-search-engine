"""M1: the text pipeline against the checkpoints of the step-by-step guide."""

import cranfield
from textproc import TextPipeline, process, tokenize


def test_document_one_is_stemmed_and_title_appears_twice(docs):
    terms = TextPipeline(True, True).analyze(cranfield.doc_text(docs[0]))
    assert terms[:7] == [
        "experiment",
        "investig",
        "aerodynam",
        "wing",
        "slipstream",
        "experiment",
        "investig",
    ]


def test_query_one(queries):
    terms = TextPipeline(True, True).analyze(queries[0]["W"])
    assert (
        terms == "similar law must obey construct aeroelast model heat high speed aircraft".split()
    )


def test_token_counts_before_and_after_stop_words(docs):
    raw = sum(len(tokenize(cranfield.doc_text(d))) for d in docs)
    stop = TextPipeline(True, False)
    kept = sum(len(stop.analyze(cranfield.doc_text(d))) for d in docs)
    assert (raw, kept) == (242776, 143833)


def test_switches_and_same_function_for_documents_and_queries():
    assert process("The aerodynamics of wings", stop=True, stem=True) == ["aerodynam", "wing"]
    assert process("The aerodynamics of wings", stop=False, stem=False) == [
        "the",
        "aerodynamics",
        "of",
        "wings",
    ]


def test_positions_count_raw_tokens_so_stop_words_leave_gaps():
    pairs = TextPipeline(True, False).analyze_positions("flow of air")
    assert pairs == [("flow", 0), ("air", 2)]

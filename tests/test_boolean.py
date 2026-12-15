"""M3: Boolean and phrase queries (guide Table G.3, plain pipeline)."""

import pytest

from boolean import (
    And,
    BooleanEngine,
    Not,
    Or,
    Phrase,
    QueryError,
    Term,
    and_not,
    intersect,
    parse,
    union,
)
from index import InvertedIndex
from textproc import TextPipeline

TABLE_G3 = [
    ("boundary", 458),
    ("layer", 397),
    ("boundary AND layer", 358),
    ("boundary OR layer", 497),
    ("boundary AND NOT layer", 100),
    ('"heat transfer"', 180),
    ("heat AND transfer", 183),
    ("supersonic OR hypersonic", 408),
    ("NOT flow", 698),
    ('"boundary layer"', 352),
    ('"mach number"', 300),
    ('"boundary layer" AND NOT laminar', 173),
]


@pytest.fixture(scope="module")
def plain(plain_index):
    pipeline, index = plain_index
    return BooleanEngine(index, pipeline)


@pytest.mark.parametrize("query, count", TABLE_G3)
def test_counts_match_guide(plain, query, count):
    assert len(plain.search(query)) == count


def test_first_five_for_heat_transfer(plain):
    assert plain.search('"heat transfer"')[:5] == [12, 21, 22, 23, 24]


def test_phrase_is_subset_of_and(plain):
    phrase = set(plain.search('"boundary layer"'))
    assert phrase <= set(plain.search("boundary AND layer"))
    assert len(phrase) == 352 < 358


def test_matches_python_sets(plain, plain_index):
    _, index = plain_index
    a, b = set(index.docs_of("wing")), set(index.docs_of("flutter"))
    assert plain.search("wing AND flutter") == sorted(a & b)
    assert plain.search("wing OR flutter") == sorted(a | b)
    assert plain.search("wing AND NOT flutter") == sorted(a - b)


def test_merges_on_sorted_lists():
    assert intersect([1, 3, 5, 7], [3, 4, 5, 8]) == [3, 5]
    assert union([1, 3, 5], [2, 3, 6]) == [1, 2, 3, 5, 6]
    assert and_not([1, 2, 3, 4], [2, 4, 9]) == [1, 3]
    assert intersect([], [1]) == [] and union([], []) == [] and and_not([], [1]) == []


def test_precedence_and_brackets_and_implicit_and(plain):
    assert parse("a OR b AND c") == Or([Term("a"), And([Term("b"), Term("c")])])
    assert parse("(a OR b) AND c") == And([Or([Term("a"), Term("b")]), Term("c")])
    assert parse("NOT a AND b") == And([Not(Term("a")), Term("b")])
    assert parse('a "b c"') == And([Term("a"), Phrase("b c")])
    assert plain.search("boundary layer") == plain.search("boundary AND layer")
    assert plain.search("boundary and layer") == plain.search("boundary AND layer")


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        "AND",
        "boundary AND",
        "(boundary",
        "boundary)",
        '"boundary layer',
        "OR layer",
        "x" * 600,
    ],
)
def test_malformed_queries_raise_readable_errors(plain, bad):
    with pytest.raises(QueryError) as info:
        plain.search(bad)
    assert str(info.value)


def test_unknown_word_gives_empty_result_not_error(plain):
    assert plain.search("zzzzqqqq") == []


def test_stop_word_phrase_keeps_its_gap(docs):
    """'flow of air' must not match 'flow air' once stop words are removed."""
    pipeline = TextPipeline(stop=True, stem=False)
    index = InvertedIndex.build(docs, pipeline)
    engine = BooleanEngine(index, pipeline)
    exact = set(engine.search('"flow of air"'))
    adjacent = set(engine.search('"flow air"'))
    assert exact and exact.isdisjoint(adjacent)


def test_all_stop_word_query_explains_itself(docs):
    pipeline = TextPipeline(stop=True, stem=True)
    engine = BooleanEngine(InvertedIndex.build(docs, pipeline), pipeline)
    with pytest.raises(QueryError):
        engine.search("the of")
    both = engine.search("the AND wing")
    assert engine.ignored == ["the"]
    assert both == engine.search("wing")

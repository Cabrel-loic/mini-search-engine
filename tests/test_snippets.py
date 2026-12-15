"""Snippets: around the first query word, highlighted, safe for empty text."""

from snippets import highlight_text, make_snippet
from textproc import TextPipeline

PIPE = TextPipeline(True, True)
TEXT = (
    " ".join(f"word{i}" for i in range(40))
    + " Aerodynamics of the wing "
    + " ".join(f"tail{i}" for i in range(40))
)


def test_snippet_is_centred_on_first_hit_and_flags_stemmed_matches():
    segments = make_snippet(TEXT, ["aerodynam"], PIPE, length=25)
    plain = "".join(t for t, _ in segments)
    assert plain.startswith("… ") and plain.endswith(" …")
    assert [t for t, flag in segments if flag] == ["Aerodynamics"]
    assert 20 <= len(plain.split()) <= 30


def test_fallback_to_first_words_and_empty_text():
    segments = make_snippet(TEXT, ["zzz"], PIPE, length=10)
    assert "".join(t for t, _ in segments).startswith("word0 word1")
    assert not any(flag for _, flag in segments)
    assert make_snippet("", ["wing"], PIPE) == []


def test_highlight_text_marks_every_occurrence_and_keeps_spacing():
    text = "Wing flow.\nA second wing."
    segments = highlight_text(text, ["wing"], PIPE)
    assert [t for t, flag in segments if flag] == ["Wing", "wing"]
    assert "".join(t for t, _ in segments) == text


def test_short_text_has_no_ellipsis():
    plain = "".join(t for t, _ in make_snippet("a small wing", ["wing"], PIPE))
    assert plain == "a small wing"

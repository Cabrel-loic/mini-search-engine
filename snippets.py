"""Result snippets: the stretch of the abstract around the first query word.

A snippet is returned as a list of ``(text, is_hit)`` segments rather than as
an HTML string.  The template decides how a hit is shown, and Jinja escapes
every segment, so a query or a document can never inject markup.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Set, Tuple

from textproc import TextPipeline

Segment = Tuple[str, bool]
_WORD_RE = re.compile(r"\S+")
_ALNUM_RE = re.compile(r"[A-Za-z0-9]+")


def _hit(word: str, terms: Set[str], pipeline: TextPipeline) -> bool:
    """Does a raw word of the abstract match one of the (processed) query terms?"""
    return any(
        pipeline.stem_word(tok) in terms
        for tok in (m.lower() for m in _ALNUM_RE.findall(word))
        if tok not in pipeline.stopwords
    )


def highlight_text(
    text: str,
    query_terms: Iterable[str],
    pipeline: TextPipeline,
) -> List[Segment]:
    """Flag every query word in ``text``, keeping the original spacing.

    Used on the document page, where the whole abstract should stay visible.
    """
    if not text:
        return []
    terms = set(query_terms)
    segments: List[Segment] = []
    for part in re.split(r"(\s+|[A-Za-z0-9]+)", text):
        if not part:
            continue
        if part.isspace():
            segments.append((part, False))
        elif re.fullmatch(r"[A-Za-z0-9]+", part):
            segments.append((part, _hit(part, terms, pipeline)))
        else:
            segments.append((part, False))
    return segments


def make_snippet(
    text: str,
    query_terms: Iterable[str],
    pipeline: TextPipeline,
    length: int = 25,
) -> List[Segment]:
    """About ``length`` words around the first query word, hits flagged.

    Falls back to the first ``length`` words when no query word occurs (for
    example when the match came from query expansion or LSI).  An empty text
    gives an empty snippet.
    """
    words = _WORD_RE.findall(text)
    if not words:
        return []
    terms = set(query_terms)
    flags = [_hit(w, terms, pipeline) for w in words]
    first = flags.index(True) if True in flags else 0
    start = max(0, min(first - length // 3, len(words) - length))
    end = min(len(words), start + length)

    segments: List[Segment] = []
    if start > 0:
        segments.append(("… ", False))
    buffer: List[str] = []
    for word, flag in zip(words[start:end], flags[start:end]):
        if flag:
            if buffer:
                segments.append((" ".join(buffer) + " ", False))
                buffer = []
            segments.append((word, True))
            segments.append((" ", False))
        else:
            buffer.append(word)
    if buffer:
        segments.append((" ".join(buffer), False))
    elif segments and segments[-1] == (" ", False):
        segments.pop()
    if end < len(words):
        segments.append((" …", False))
    return segments

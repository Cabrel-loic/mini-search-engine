"""Spelling suggestions drawn only from words in the Cranfield collection.

A mistyped query word is compared with the words that actually occur in the
abstracts.  The suggestion is never applied by itself: the page offers it as
a link, so a near miss cannot change the ranking behind the user's back.
Words whose stem is already in the index are left alone, because the search
will match them.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Mapping, Optional

from textproc import TextPipeline, tokenize

_WORD = re.compile(r"[A-Za-z0-9]+")
_OPERATORS = frozenset({"AND", "OR", "NOT"})


def edit_distance(left: str, right: str, limit: int) -> int:
    """Levenshtein distance, or ``limit + 1`` once the distance exceeds ``limit``."""
    if left == right:
        return 0
    if abs(len(left) - len(right)) > limit:
        return limit + 1
    previous = list(range(len(right) + 1))
    for i, ca in enumerate(left, start=1):
        current = [i]
        best_in_row = i
        for j, cb in enumerate(right, start=1):
            cost = 0 if ca == cb else 1
            value = min(previous[j] + 1, current[-1] + 1, previous[j - 1] + cost)
            current.append(value)
            if value < best_in_row:
                best_in_row = value
        if best_in_row > limit:
            return limit + 1
        previous = current
    return previous[-1]


class SpellingLexicon:
    """Surface forms harvested from the documents, grouped by length."""

    def __init__(self, texts: Iterable[str], pipeline: TextPipeline) -> None:
        counts: Counter[str] = Counter()
        for text in texts:
            for token in tokenize(text):
                if len(token) < 4 or token in pipeline.stopwords:
                    continue
                counts[token] += 1
        self.pipeline = pipeline
        self.by_length: Dict[int, List[tuple]] = defaultdict(list)
        for token, count in counts.items():
            self.by_length[len(token)].append((token, count))
        self._cache: Dict[str, Optional[str]] = {}

    def closest(self, word: str) -> Optional[str]:
        """Most plausible collection word within a small edit distance."""
        if word in self._cache:
            return self._cache[word]
        limit = 1 if len(word) < 6 else 2
        best: Optional[str] = None
        best_key: Optional[tuple] = None
        for length in range(max(4, len(word) - limit), len(word) + limit + 1):
            for form, count in self.by_length.get(length, ()):
                if limit == 2 and word[:2] != form[:2]:
                    continue
                distance = edit_distance(word, form, limit)
                if distance < 1 or distance > limit:
                    continue
                key = (distance, -count, form)
                if best_key is None or key < best_key:
                    best_key = key
                    best = form
        self._cache[word] = best
        return best

    def rewrite(self, text: str, known_terms: Mapping[str, object]) -> Optional[str]:
        """Return the query with unknown words replaced, or None if nothing changes."""
        if not text or not text.strip():
            return None
        pieces: List[str] = []
        cursor = 0
        changed = False
        for match in _WORD.finditer(text):
            pieces.append(text[cursor : match.start()])
            word = match.group()
            cursor = match.end()
            replacement = self._replacement(word, known_terms)
            if replacement != word:
                changed = True
            pieces.append(replacement)
        pieces.append(text[cursor:])
        if not changed:
            return None
        return "".join(pieces)

    def _replacement(self, word: str, known_terms: Mapping[str, object]) -> str:
        if word.upper() in _OPERATORS:
            return word
        lower = word.lower()
        if len(lower) < 4 or lower in self.pipeline.stopwords:
            return word
        if self.pipeline.stem_word(lower) in known_terms:
            return word
        fix = self.closest(lower)
        if not fix or fix == lower:
            return word
        return _match_case(word, fix)


def _match_case(source: str, replacement: str) -> str:
    if source.isupper():
        return replacement.upper()
    if source[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement

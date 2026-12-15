"""Text processing pipeline (milestone M1).

One pipeline turns raw text into index terms: lower-case, split on
``[a-z0-9]+``, optionally drop stop words, optionally apply the Porter
stemmer.  Documents and queries MUST go through the same pipeline with the
same switches; otherwise ``aerodynamics`` never meets the indexed
``aerodynam`` and BM25 collapses without any error message.

Positions are numbered in the *original* token stream (before stop-word
removal).  Phrase matching therefore respects the real distance between
words: the phrase ``flow of air`` demands that ``air`` stands exactly two
positions after ``flow``, and the stop word ``of`` acts as a one-word
wildcard.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import FrozenSet, Iterable, List, Optional, Tuple

import config

TOKEN_RE = re.compile(r"[a-z0-9]+")


@lru_cache(maxsize=None)
def load_stopwords(path: Optional[str] = None) -> FrozenSet[str]:
    """Read the stop-word list (NLTK's 198 English words, saved locally)."""
    file = Path(path) if path else config.STOPWORDS_FILE
    return frozenset(file.read_text(encoding="utf-8").split())


def tokenize(text: str) -> List[str]:
    """Lower-case ``text`` and return its ``[a-z0-9]+`` tokens."""
    return TOKEN_RE.findall(text.lower())


class TextPipeline:
    """Configurable tokenise -> stop-word -> stem pipeline.

    Parameters
    ----------
    stop:
        Remove stop words.
    stem:
        Apply NLTK's Porter stemmer.  Stemmed words are memoised, which turns
        about 140,000 stemmer calls into roughly 5,000.
    stopwords:
        Custom stop-word set; defaults to ``data/english_stopwords.txt``.
    """

    def __init__(
        self,
        stop: bool = True,
        stem: bool = True,
        stopwords: Optional[Iterable[str]] = None,
    ) -> None:
        self.stop = stop
        self.stem = stem
        self.stopwords: FrozenSet[str] = (
            (frozenset(stopwords) if stopwords is not None else load_stopwords())
            if stop
            else frozenset()
        )
        self._stemmer = None
        self._cache: dict = {}
        if stem:
            try:
                from nltk.stem import PorterStemmer
            except ImportError as exc:  # pragma: no cover - environment issue
                raise RuntimeError(
                    "nltk is required for stemming: pip install -r requirements.txt"
                ) from exc
            self._stemmer = PorterStemmer()

    # -- configuration helpers ------------------------------------------
    @property
    def name(self) -> str:
        parts = ["stop" if self.stop else "nostop", "stem" if self.stem else "nostem"]
        return "+".join(parts)

    def config(self) -> dict:
        """Serialisable description stored next to a saved index."""
        return {"stop": self.stop, "stem": self.stem}

    # -- processing -------------------------------------------------------
    def stem_word(self, word: str) -> str:
        """Stem one lower-case word (identity when stemming is off)."""
        if self._stemmer is None:
            return word
        cached = self._cache.get(word)
        if cached is None:
            cached = self._cache[word] = self._stemmer.stem(word)
        return cached

    def analyze_positions(self, text: str) -> List[Tuple[str, int]]:
        """Return ``(term, position)`` pairs; positions count raw tokens."""
        out: List[Tuple[str, int]] = []
        for position, token in enumerate(tokenize(text)):
            if token in self.stopwords:
                continue
            out.append((self.stem_word(token), position))
        return out

    def analyze(self, text: str) -> List[str]:
        """Return the index terms of ``text`` in order."""
        return [term for term, _ in self.analyze_positions(text)]


def process(text: str, stop: bool = True, stem: bool = True) -> List[str]:
    """Convenience wrapper: ``process(text, stop=True, stem=True)``."""
    return _pipeline(stop, stem).analyze(text)


@lru_cache(maxsize=4)
def _pipeline(stop: bool, stem: bool) -> TextPipeline:
    return TextPipeline(stop=stop, stem=stem)

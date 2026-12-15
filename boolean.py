"""Boolean and phrase retrieval (milestone M3).

Grammar (precedence NOT > AND > OR, brackets override, juxtaposition = AND)::

    query  := or
    or     := and ( "OR" and )*
    and    := not ( ["AND"] not )*
    not    := "NOT" not | atom
    atom   := "(" query ")" | PHRASE | TERM

``AND NOT`` therefore works as expected (``boundary AND NOT layer``).  The
operator words are case-insensitive.  Every query word goes through the same
text pipeline as the documents.

The set operations are the postings merges of Lecture 2: two sorted lists of
document numbers are walked in step (:func:`intersect`, :func:`union`,
:func:`and_not`).  The operands of an AND are merged in order of increasing
size, which is the classic query optimisation (Lecture 2, p. 29).  A quoted
phrase is answered with the positional index: intersect the documents of all
its terms, then keep a document only if the terms stand at the right
distances from each other.

A word that the pipeline removes (a stop word) is ignored in a Boolean
query.  If nothing is left, a :class:`QueryError` explains why.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from index import InvertedIndex
from textproc import TextPipeline

MAX_QUERY_LENGTH = 500


class QueryError(ValueError):
    """A malformed or unusable Boolean query; the message is user-readable."""


# ----------------------------------------------------------------------
# Postings merges (sorted lists of document numbers)
# ----------------------------------------------------------------------
def intersect(a: Sequence[int], b: Sequence[int]) -> List[int]:
    """AND: documents present in both lists."""
    out: List[int] = []
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            out.append(a[i])
            i += 1
            j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return out


def union(a: Sequence[int], b: Sequence[int]) -> List[int]:
    """OR: documents present in either list."""
    out: List[int] = []
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            out.append(a[i])
            i += 1
            j += 1
        elif a[i] < b[j]:
            out.append(a[i])
            i += 1
        else:
            out.append(b[j])
            j += 1
    out.extend(a[i:])
    out.extend(b[j:])
    return out


def and_not(a: Sequence[int], b: Sequence[int]) -> List[int]:
    """AND NOT: documents of ``a`` that are not in ``b``."""
    out: List[int] = []
    i = j = 0
    while i < len(a):
        if j >= len(b) or a[i] < b[j]:
            out.append(a[i])
            i += 1
        elif a[i] == b[j]:
            i += 1
            j += 1
        else:
            j += 1
    return out


# ----------------------------------------------------------------------
# Query tree
# ----------------------------------------------------------------------
@dataclass
class Term:
    word: str


@dataclass
class Phrase:
    words: str


@dataclass
class Not:
    child: object


@dataclass
class And:
    children: List[object] = field(default_factory=list)


@dataclass
class Or:
    children: List[object] = field(default_factory=list)


def _lex(text: str) -> List[Tuple[str, str]]:
    """Split a query into ``(kind, value)`` tokens."""
    tokens: List[Tuple[str, str]] = []
    pos = 0
    text = text.strip()
    while pos < len(text):
        if text[pos].isspace():
            pos += 1
            continue
        if text[pos] == '"':
            end = text.find('"', pos + 1)
            if end == -1:
                raise QueryError('Unbalanced quotation mark: close the phrase with ".')
            tokens.append(("PHRASE", text[pos + 1 : end]))
            pos = end + 1
            continue
        if text[pos] in "()":
            tokens.append((text[pos], text[pos]))
            pos += 1
            continue
        match = re.match(r'[^\s()"]+', text[pos:])
        word = match.group(0)  # type: ignore[union-attr]
        upper = word.upper()
        kind = upper if upper in ("AND", "OR", "NOT") else "TERM"
        tokens.append((kind, word))
        pos += len(word)
    return tokens


class _Parser:
    """Recursive-descent parser for the grammar in the module docstring."""

    def __init__(self, tokens: List[Tuple[str, str]]) -> None:
        self.tokens = tokens
        self.i = 0

    def peek(self) -> Optional[str]:
        return self.tokens[self.i][0] if self.i < len(self.tokens) else None

    def take(self) -> Tuple[str, str]:
        tok = self.tokens[self.i]
        self.i += 1
        return tok

    def parse(self):
        if not self.tokens:
            raise QueryError("The query is empty.")
        node = self.parse_or()
        if self.peek() is not None:
            kind = self.peek()
            if kind == ")":
                raise QueryError("Unbalanced parenthesis: unexpected ')'.")
            raise QueryError(f"Unexpected '{self.tokens[self.i][1]}'.")
        return node

    def parse_or(self):
        children = [self.parse_and()]
        while self.peek() == "OR":
            self.take()
            children.append(self.parse_and())
        return children[0] if len(children) == 1 else Or(children)

    def parse_and(self):
        children = [self.parse_not()]
        while True:
            kind = self.peek()
            if kind == "AND":
                self.take()
                children.append(self.parse_not())
            elif kind in ("TERM", "PHRASE", "(", "NOT"):  # implicit AND
                children.append(self.parse_not())
            else:
                break
        return children[0] if len(children) == 1 else And(children)

    def parse_not(self):
        if self.peek() == "NOT":
            self.take()
            return Not(self.parse_not())
        return self.parse_atom()

    def parse_atom(self):
        kind = self.peek()
        if kind is None:
            raise QueryError("The query ends where a word was expected.")
        if kind == "(":
            self.take()
            node = self.parse_or()
            if self.peek() != ")":
                raise QueryError("Unbalanced parenthesis: missing ')'.")
            self.take()
            return node
        if kind == "TERM":
            return Term(self.take()[1])
        if kind == "PHRASE":
            return Phrase(self.take()[1])
        raise QueryError(f"Unexpected '{self.tokens[self.i][1]}': a word was expected.")


def parse(text: str):
    """Parse a Boolean query into a tree (raises :class:`QueryError`)."""
    if len(text) > MAX_QUERY_LENGTH:
        raise QueryError(f"The query is too long (maximum {MAX_QUERY_LENGTH} characters).")
    return _Parser(_lex(text)).parse()


# ----------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------
class BooleanEngine:
    """Answers Boolean and phrase queries from a positional index."""

    def __init__(self, index: InvertedIndex, pipeline: TextPipeline) -> None:
        self.index = index
        self.pipeline = pipeline
        self.ignored: List[str] = []

    # -- public API ------------------------------------------------------
    def search(self, text: str) -> List[int]:
        """Sorted document numbers matching the query."""
        self.ignored = []
        tree = parse(text)
        result = self._eval(tree)
        if result is None:
            raise QueryError(
                "Nothing to search for: every word of the query is a stop word " "and was removed."
            )
        return result

    # -- evaluation -------------------------------------------------------
    # _eval returns a sorted list, or None for "no constraint" (a query part
    # that consisted only of stop words).
    def _eval(self, node) -> Optional[List[int]]:
        if isinstance(node, Term):
            return self._term(node.word)
        if isinstance(node, Phrase):
            return self._phrase(node.words)
        if isinstance(node, Not):
            inner = self._eval(node.child)
            if inner is None:
                return None
            return and_not(self.index.doc_ids, inner)
        if isinstance(node, And):
            return self._and(node)
        if isinstance(node, Or):
            parts = [r for r in (self._eval(c) for c in node.children) if r is not None]
            if not parts:
                return None
            result = parts[0]
            for part in parts[1:]:
                result = union(result, part)
            return result
        raise QueryError("Unsupported query.")  # pragma: no cover

    def _and(self, node: And) -> Optional[List[int]]:
        positive, negative = [], []
        for child in node.children:
            if isinstance(child, Not):
                inner = self._eval(child.child)
                if inner is not None:
                    negative.append(inner)
            else:
                part = self._eval(child)
                if part is not None:
                    positive.append(part)
        if not positive and not negative:
            return None
        # smallest operand first: the intermediate result stays small
        positive.sort(key=len)
        result = positive[0] if positive else list(self.index.doc_ids)
        for part in positive[1:]:
            if not result:
                break
            result = intersect(result, part)
        for part in negative:
            result = and_not(result, part)
        return result

    def _term(self, word: str) -> Optional[List[int]]:
        terms = self.pipeline.analyze(word)
        if not terms:
            self.ignored.append(word)
            return None
        result = self.index.docs_of(terms[0])
        for term in terms[1:]:  # a token like "heat-transfer" splits in two
            result = intersect(result, self.index.docs_of(term))
        return result

    def _phrase(self, words: str) -> Optional[List[int]]:
        pairs = self.pipeline.analyze_positions(words)
        if not pairs:
            self.ignored.append(words)
            return None
        return self.phrase_docs(pairs)

    def phrase_docs(self, pairs: Sequence[Tuple[str, int]]) -> List[int]:
        """Documents where every term stands at its offset from the first.

        ``pairs`` holds ``(term, offset)`` with offsets from the raw query
        tokens, so a removed stop word leaves a gap of the right size.
        """
        base = pairs[0][1]
        shifted = [(t, off - base) for t, off in pairs]
        # intersect the rarest terms first
        order = sorted(shifted, key=lambda p: self.index.df(p[0]))
        candidates = self.index.docs_of(order[0][0])
        for term, _ in order[1:]:
            if not candidates:
                return []
            candidates = intersect(candidates, self.index.docs_of(term))
        hits: List[int] = []
        first_term = shifted[0][0]
        for doc in candidates:
            starts = self.index.postings[first_term][doc]
            others = [(set(self.index.postings[t][doc]), off) for t, off in shifted[1:]]
            if any(all((p + off) in pos for pos, off in others) for p in starts):
                hits.append(doc)
        return hits

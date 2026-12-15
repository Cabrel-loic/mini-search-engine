"""Positional inverted index (milestone M2).

Layout::

    postings[term] = {doc_id: [pos, pos, ...]}      # positions ascending
    tf(term, doc)  = len(postings[term][doc])
    df(term)       = len(postings[term])
    doc_len[doc]   = number of indexed terms of the document

``N``, ``doc_len`` and the average length are stored next to the postings:
every ranking formula needs them, and computing them once is far cheaper than
at every query.

The interface persists indexes as JSON.  Pickle is still written for the
format comparison in the experiments, but :meth:`InvertedIndex.load` will
not unpickle a file unless the caller passes ``allow_pickle=True`` (a file
this program has just written).  A format version, a schema check and the
pipeline switches are stored with the index, so a stale or mismatched file
is rejected instead of silently giving wrong results.  Saves are written to
a temporary file, checked, then renamed into place.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cranfield
from textproc import TextPipeline

FORMAT_VERSION = 1

Postings = Dict[str, Dict[int, List[int]]]


class IndexFormatError(ValueError):
    """Raised when a saved index is unreadable or does not match the code."""


class InvertedIndex:
    """A positional inverted index over a list of Cranfield records."""

    def __init__(
        self,
        postings: Postings,
        doc_len: Dict[int, int],
        config: dict,
    ) -> None:
        self.postings = postings
        self.doc_len = doc_len
        self.config = config
        self.doc_ids: List[int] = sorted(doc_len)
        self.N = len(self.doc_ids)
        total = sum(doc_len.values())
        self.total_tokens = total
        self.avgdl = total / self.N if self.N else 0.0

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @classmethod
    def build(
        cls,
        docs: Sequence[cranfield.Record],
        pipeline: TextPipeline,
        title_repeat: int = 1,
    ) -> "InvertedIndex":
        """Index title + abstract of every record, empty ones included.

        ``title_repeat`` > 1 repeats the title (a crude field weight); the
        default 1 indexes ``.T + .W`` exactly as the course guide does.
        """
        postings: Postings = {}
        doc_len: Dict[int, int] = {}
        for doc in docs:
            doc_id = int(doc["id"])  # type: ignore[arg-type]
            text = cranfield.doc_text(doc)
            if title_repeat > 1 and doc.get("T"):
                text = " ".join([str(doc["T"])] * (title_repeat - 1) + [text])
            pairs = pipeline.analyze_positions(text)
            doc_len[doc_id] = len(pairs)
            for term, position in pairs:
                postings.setdefault(term, {}).setdefault(doc_id, []).append(position)
        config = dict(pipeline.config(), title_repeat=title_repeat)
        return cls(postings, doc_len, config)

    # ------------------------------------------------------------------
    # Access
    # ------------------------------------------------------------------
    def __contains__(self, term: str) -> bool:
        return term in self.postings

    def df(self, term: str) -> int:
        return len(self.postings.get(term, ()))

    def tf(self, term: str, doc_id: int) -> int:
        return len(self.postings.get(term, {}).get(doc_id, ()))

    def docs_of(self, term: str) -> List[int]:
        """Sorted list of the documents containing ``term``."""
        return sorted(self.postings.get(term, ()))

    def vocabulary(self) -> List[str]:
        return sorted(self.postings)

    # ------------------------------------------------------------------
    # Statistics (Lecture 5)
    # ------------------------------------------------------------------
    def stats(self) -> dict:
        """Vocabulary size, postings, tokens, average length, highest df."""
        if self.postings:
            top_term, top_df = max(
                ((t, len(p)) for t, p in self.postings.items()),
                key=lambda x: (x[1], x[0]),
            )
        else:
            top_term, top_df = None, 0
        return {
            "documents": self.N,
            "vocabulary": len(self.postings),
            "postings": sum(len(p) for p in self.postings.values()),
            "tokens": self.total_tokens,
            "avg_length": round(self.avgdl, 1),
            "highest_df_term": top_term,
            "highest_df": top_df,
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def to_payload(self) -> dict:
        return {
            "version": FORMAT_VERSION,
            "config": self.config,
            "doc_len": self.doc_len,
            "postings": self.postings,
        }

    def save(self, path: Path, fmt: Optional[str] = None) -> int:
        """Write the index; ``fmt`` is ``pickle`` or ``json`` (from suffix).

        The bytes go to a temporary file in the same directory, that file is
        read back and checked, and only then is it renamed over ``path``.
        An interrupted build therefore cannot leave a half-written index
        under the final name.  Returns the number of bytes written.
        """
        path = Path(path)
        fmt = _format(path, fmt)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_payload()
        tmp = path.with_suffix(path.suffix + ".tmp")
        try:
            if fmt == "pickle":
                with open(tmp, "wb") as handle:
                    pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
                    handle.flush()
                    os.fsync(handle.fileno())
            else:
                with open(tmp, "w", encoding="utf-8") as handle:
                    json.dump(payload, handle, separators=(",", ":"))
                    handle.flush()
                    os.fsync(handle.fileno())
            loaded = InvertedIndex.load(tmp, fmt, allow_pickle=(fmt == "pickle"))
            if not loaded.same_content(self):
                raise IndexFormatError(f"saved index {path.name} does not match memory")
            os.replace(tmp, path)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        return path.stat().st_size

    @classmethod
    def load(
        cls, path: Path, fmt: Optional[str] = None, allow_pickle: bool = False
    ) -> "InvertedIndex":
        """Read an index saved by :meth:`save`.

        JSON is the safe format: integer keys come back as strings and are
        converted here, then the schema is checked.  Pickle can execute code
        while it is being read, so it is refused unless ``allow_pickle`` is
        true.  Pass that only for a file this program has just written.
        """
        path = Path(path)
        fmt = _format(path, fmt)
        if fmt == "pickle" and not allow_pickle:
            raise IndexFormatError(
                f"refusing to unpickle {path.name}; save and load JSON, "
                "or pass allow_pickle=True for a file this program just wrote"
            )
        try:
            if fmt == "pickle":
                with open(path, "rb") as handle:
                    payload = pickle.load(handle)
            else:
                with open(path, encoding="utf-8") as handle:
                    payload = json.load(handle)
            return _index_from_payload(payload)
        except IndexFormatError:
            raise
        except (
            KeyError,
            TypeError,
            AttributeError,
            ValueError,
            EOFError,
            pickle.UnpicklingError,
            json.JSONDecodeError,
        ) as exc:
            raise IndexFormatError(f"cannot read index {path}: {exc}") from exc

    def same_content(self, other: "InvertedIndex") -> bool:
        """True when both indexes hold identical postings and lengths."""
        return self.postings == other.postings and self.doc_len == other.doc_len


def collection_fingerprint(stop: bool, stem: bool, title_repeat: int = 1) -> str:
    """Fingerprint of the files and switches that change what gets indexed.

    The stop-word file is included only when stop-word removal is on, because
    that is the only time its contents affect the postings.
    """
    import config

    paths = [config.DOCS_FILE]
    if stop:
        paths.append(config.STOPWORDS_FILE)
    return content_fingerprint(*paths, stop=stop, stem=stem, title_repeat=title_repeat)


def content_fingerprint(*paths: Path, **flags: object) -> str:
    """Hash the collection files and the index settings that change postings.

    The engine stores this on the index and rebuilds when it differs, so a
    new collection file or stop-word list cannot be served from an old index.
    """
    digest = hashlib.sha256()
    for path in paths:
        path = Path(path)
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        digest.update(b"\0")
    digest.update(json.dumps(flags, sort_keys=True, default=str).encode("utf-8"))
    digest.update(f"|v{FORMAT_VERSION}".encode("utf-8"))
    return digest.hexdigest()


def _format(path: Path, fmt: Optional[str]) -> str:
    fmt = fmt or ("json" if path.suffix == ".json" else "pickle")
    if fmt not in ("json", "pickle"):
        raise ValueError(f"unknown index format: {fmt!r}")
    return fmt


def _document_number(value: object) -> int:
    if isinstance(value, bool) or isinstance(value, int):
        if isinstance(value, bool) or value < 0:
            raise IndexFormatError(f"document number must be a non-negative integer, got {value!r}")
        return int(value)
    if isinstance(value, str) and value.isdigit():
        return int(value)
    raise IndexFormatError(f"document number must be an integer, got {value!r}")


def _count(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise IndexFormatError(f"{label} must be a non-negative integer")
    return value


def _index_from_payload(payload: object) -> InvertedIndex:
    """Check version, types and document coverage, then build an index."""
    if not isinstance(payload, dict):
        raise IndexFormatError("index payload must be an object")
    version = payload.get("version")
    if version != FORMAT_VERSION:
        raise IndexFormatError(f"index format {version!r} != expected {FORMAT_VERSION}")
    config = payload.get("config")
    raw_len = payload.get("doc_len")
    raw_postings = payload.get("postings")
    if not isinstance(config, dict):
        raise IndexFormatError("index config must be an object")
    if not isinstance(raw_len, dict) or not isinstance(raw_postings, dict):
        raise IndexFormatError("index doc_len and postings must be objects")
    doc_len: Dict[int, int] = {}
    for key, length in raw_len.items():
        doc_len[_document_number(key)] = _count(length, "document length")
    known = set(doc_len)
    postings: Postings = {}
    for term, docs in raw_postings.items():
        if not isinstance(term, str) or not isinstance(docs, dict):
            raise IndexFormatError("each posting must map a term to documents")
        bucket: Dict[int, List[int]] = {}
        for key, positions in docs.items():
            doc_id = _document_number(key)
            if doc_id not in known:
                raise IndexFormatError(f"posting for document {doc_id}, which has no length")
            if not isinstance(positions, list):
                raise IndexFormatError(f"positions of {term!r} in document {doc_id} must be a list")
            bucket[doc_id] = [_count(pos, "position") for pos in positions]
        postings[term] = bucket
    return InvertedIndex(postings, doc_len, config)

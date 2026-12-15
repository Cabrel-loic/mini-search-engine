"""Reading the Cranfield collection (milestone M1).

Three files make up the collection: 

* ``cran.all.1400``  documents, fields ``.I`` ``.T`` ``.A`` ``.B`` ``.W``
* ``cran.qry``       queries, fields ``.I`` and ``.W``
* ``cranqrel``       judgments: ``query_number document_number code``

``parse_cranfield``, ``load_documents``, ``load_queries`` and the idea of
keeping the codes in ``load_qrels`` come from the course starter code
(``starter.py``, Tangu Achilis Shey Dor, NAHPI 2026/2027); they are tested
and acknowledged here as the project README requires.

Two data traps are handled here once so that no other module has to care:

1. The ``.I`` numbers of ``cran.qry`` skip (001, 002, 004, ...), but
   ``cranqrel`` numbers the queries 1..225 in file order.  Every query
   therefore gets a ``qid`` equal to its position in the file.
2. Documents 471 and 995 are empty.  They are kept, with empty text, so the
   document numbers stay aligned with the judgments.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

import config

Record = Dict[str, object]
Qrels = Dict[int, Dict[int, int]]

#: Cleverdon codes counted as relevant for the binary measures (P@10, MAP).
RELEVANT_CODES = (1, 2, 3, 4)
#: Graded gain for nDCG.  A SMALL code means MORE relevant, so the gain rises
#: as the code falls.  The code -1 (one per query, unexplained in the
#: collection notes) and any other value get gain 0.
GAIN = {1: 4, 2: 3, 3: 2, 4: 1}

NO_TITLE = "(no title)"

_FIELD_RE = re.compile(r"^\.[TABW]$")


def parse_cranfield(text: str) -> List[Record]:
    """Split a ``.I/.T/.A/.B/.W`` file into a list of records."""
    records: List[Record] = []
    for block in re.split(r"^\.I ", text, flags=re.M)[1:]:
        lines = block.split("\n")
        record: Record = {"id": int(lines[0])}
        field: Optional[str] = None
        for line in lines[1:]:
            stripped = line.strip()
            if _FIELD_RE.match(stripped):
                field = stripped[1]
                record[field] = ""
            elif field:
                record[field] += stripped + " "  # type: ignore[operator]
        for name in "TABW":
            if name in record:
                record[name] = str(record[name]).strip()
        records.append(record)
    return records


def load_documents(path: Optional[Path] = None) -> List[Record]:
    """Read all 1,400 document records (two of them are empty)."""
    path = Path(path or config.DOCS_FILE)
    return parse_cranfield(path.read_text(encoding="utf-8", errors="replace"))


def load_queries(path: Optional[Path] = None) -> List[Record]:
    """Read the 225 queries and add ``qid``, the number ``cranqrel`` uses."""
    path = Path(path or config.QUERIES_FILE)
    queries = parse_cranfield(path.read_text(encoding="utf-8", errors="replace"))
    for qid, query in enumerate(queries, start=1):
        query["qid"] = qid
    return queries


def load_qrels(path: Optional[Path] = None) -> Qrels:
    """Return ``{qid: {doc_id: code}}``; the codes are kept, not reduced.

    nDCG needs the grades, binary measures reduce them with
    :func:`relevant_set` only when needed.
    """
    path = Path(path or config.QRELS_FILE)
    qrels: Qrels = defaultdict(dict)
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        qid, doc_id, code = (int(p) for p in parts)
        qrels[qid][doc_id] = code
    return dict(qrels)


def relevant_set(judgments: Dict[int, int], codes: Sequence[int] = RELEVANT_CODES) -> Set[int]:
    """Document numbers whose code counts as relevant."""
    return {doc_id for doc_id, code in judgments.items() if code in codes}


def doc_text(doc: Record) -> str:
    """Text that is indexed: title plus abstract (``.T`` + ``.W``)."""
    return f"{doc.get('T', '')} {doc.get('W', '')}".strip()


def doc_title(doc: Record) -> str:
    """Title for display; empty records show ``(no title)`` instead of crashing."""
    return str(doc.get("T") or "").strip() or NO_TITLE

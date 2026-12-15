"""Starter code walkthrough: from Cranfield files to MAP

Information Retrieval lecture notes, Tangu Achilis Shey Dor, NAHPI 2026/2027.
Run with:  python starter.py
"""


# ---- Step 1: The Cranfield file format ----
SAMPLE_DOCS = """.I 1
.T
experimental investigation of the aerodynamics of a wing in a slipstream
.A
brenckman,m.
.B
j. ae. scs. 25, 1958, 324.
.W
an experimental study of a wing in a propeller slipstream was made in order to
determine the spanwise distribution of the lift increase due to slipstream.
.I 2
.T
simple shear flow past a flat plate in an incompressible fluid of small viscosity
.A
ting-yili
.B
department of aeronautical engineering, rensselaer polytechnic institute
.W
in the study of high-speed viscous flow past a two-dimensional body it is usually
necessary to consider a curved shock wave emitting from the nose of the body.
.I 3
.T
the boundary layer in simple shear flow past a flat plate
.A
m. b. glauert
.B
department of mathematics, university of manchester
.W
the boundary-layer equations are presented for steady incompressible flow with
no pressure gradient.
"""
SAMPLE_QUERIES = """.I 001
.W
what similarity laws must be obeyed when constructing aeroelastic models
of heated high speed aircraft .
.I 002
.W
what are the structural and aeroelastic problems associated with flight
of high speed aircraft .
.I 004
.W
what problems of heat conduction in boundary layer flow past a flat plate exist .
"""
SAMPLE_QRELS = """1 2 2
2 1 3
3 3 1
3 2 2
"""


# ---- Step 2: Parsing the documents and queries ----
import re


def parse_cranfield(text):
    records = []
    for block in re.split(r"^\.I ", text, flags=re.M)[1:]:
        lines = block.split("\n")
        record, field = {"id": int(lines[0])}, None
        for line in lines[1:]:
            if re.match(r"^\.[TABW]$", line.strip()):
                field = line.strip()[1]                # T, A, B or W
                record[field] = ""
            elif field:
                record[field] += line.strip() + " "
        for f in "TABW":
            if f in record:
                record[f] = record[f].strip()
        records.append(record)
    return records


docs = parse_cranfield(SAMPLE_DOCS)
queries = parse_cranfield(SAMPLE_QUERIES)
for i, q in enumerate(queries, start=1):
    q["qid"] = i                     # qrels number queries 1, 2, 3, ... in file order
print(len(docs), "documents; doc 3 title:", docs[2]["T"])
print([(q["id"], q["qid"]) for q in queries])


# ---- Step 3: Reading the relevance judgments ----
from collections import defaultdict


def parse_qrels(text, max_code=3):
    qrels = defaultdict(set)
    for line in text.strip().split("\n"):
        qid, doc_id, code = map(int, line.split())
        if 1 <= code <= max_code:
            qrels[qid].add(doc_id)
    return qrels


qrels = parse_qrels(SAMPLE_QRELS)
print(dict(qrels))


# ---- Step 4: Ranking with BM25 and evaluating with MAP ----
from rank_bm25 import BM25Okapi


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def average_precision(ranking, relevant):
    hits, total = 0, 0.0
    for k, d in enumerate(ranking, start=1):
        if d in relevant:
            hits += 1
            total += hits / k
    return total / len(relevant) if relevant else 0.0


doc_ids = [d["id"] for d in docs]
bm25 = BM25Okapi([tokenize(d.get("T", "") + " " + d.get("W", "")) for d in docs])
aps = []
for q in queries:
    scores = bm25.get_scores(tokenize(q["W"]))
    ranking = [doc_ids[i] for i in sorted(range(len(docs)), key=lambda i: -scores[i])]
    ap = average_precision(ranking, qrels[q["qid"]])
    aps.append(ap)
    relevant = sorted(qrels[q["qid"]])
    print(f"query {q['qid']}: ranking {ranking}  relevant {relevant}  AP = {ap:.3f}")
print(f"MAP = {sum(aps) / len(aps):.3f}")

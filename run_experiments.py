"""One command that rebuilds every configuration and prints the results.

    python run_experiments.py            # everything (about a minute)
    python run_experiments.py --fast     # skip the cross-fitted tuning grid

Outputs (also written to ``results/``):

* index statistics for the three text-processing configurations (Table G.2)
  with save / reload timings for pickle and JSON;
* the results table: P@10, MAP, nDCG@10 for every configuration;
* the improvement (M6) against the baseline: change in each measure, number
  of queries better / worse, and a paired randomisation test;
* ``per_query_ap.csv`` with the average precision of every query and system;
* ``stemming_effect.md`` with the queries where stemming helped and hurt most.

Relevance rule, fixed once for every measure (see metrics.py): codes 1-4 are
relevant for P@10 and MAP, the code -1 is not relevant, nDCG uses gains
4, 3, 2, 1 for codes 1, 2, 3, 4.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

import config
import cranfield
import metrics
from fusion import linear_fusion
from improve import GUIDE_PRF, TUNED_PRF, HybridRanker, PRFConfig, RocchioPRF
from index import InvertedIndex
from lsi import LSI
from ranking import BM25, CompiledPostings, TfIdfCosine, query_weights, rank_documents
from textproc import TextPipeline

PerQuery = Dict[int, Dict[str, float]]


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
class Setup:
    """Index, compiled postings and analysed queries for one text pipeline."""

    def __init__(self, docs, queries, stop: bool, stem: bool) -> None:
        self.pipeline = TextPipeline(stop=stop, stem=stem)
        self.index = InvertedIndex.build(docs, self.pipeline)
        self.compiled = CompiledPostings(self.index)
        self.queries = {q["qid"]: query_weights(self.pipeline.analyze(q["W"])) for q in queries}


def run_ranker(ranker, setup: Setup) -> Dict[int, List[int]]:
    return {qid: ranker.rank(q) for qid, q in setup.queries.items()}


def evaluate(run, qrels) -> Tuple[PerQuery, Dict[str, float]]:
    per_query = metrics.evaluate_run(run, qrels)
    return per_query, metrics.mean_scores(per_query)


def table(rows: Sequence[Tuple[str, Dict[str, float]]]) -> str:
    width = max(len(name) for name, _ in rows)
    lines = [f"{'Configuration':<{width}}  {'P@10':>6}  {'MAP':>6}  {'nDCG@10':>7}"]
    lines.append("-" * len(lines[0]))
    for name, m in rows:
        lines.append(f"{name:<{width}}  {m['P@10']:>6.3f}  {m['MAP']:>6.3f}  {m['nDCG@10']:>7.3f}")
    return "\n".join(lines)


def markdown_table(rows: Sequence[Tuple[str, Dict[str, float]]]) -> str:
    out = ["| Configuration | P@10 | MAP | nDCG@10 |", "|---|---:|---:|---:|"]
    for name, m in rows:
        out.append(f"| {name} | {m['P@10']:.3f} | {m['MAP']:.3f} | {m['nDCG@10']:.3f} |")
    return "\n".join(out)


def compare(base: PerQuery, new: PerQuery) -> str:
    better, worse, tie = metrics.win_loss_tie(base, new, "MAP")
    p = metrics.randomization_test(base, new, "MAP", trials=5000)
    mb, mn = metrics.mean_scores(base), metrics.mean_scores(new)
    deltas = ", ".join(f"{m} {mn[m] - mb[m]:+.3f}" for m in metrics.MEASURES)
    return (
        f"{deltas}; queries better/worse/equal (AP): {better}/{worse}/{tie}; "
        f"randomisation test on MAP p = {p:.4f}"
    )


# ----------------------------------------------------------------------
# index statistics (Table G.2) and persistence timings
# ----------------------------------------------------------------------
def index_statistics(docs, out: List[str]) -> None:
    out.append("## Index statistics (title + abstract)\n")
    out.append("| Configuration | Vocabulary | Postings | Tokens | Avg length | Highest df |")
    out.append("|---|---:|---:|---:|---:|---|")
    built = {}
    for stop, stem, label in [
        (False, False, "No stop-word removal, no stemming"),
        (True, False, "Stop words removed"),
        (True, True, "Stop words removed, Porter stemming"),
    ]:
        pipeline = TextPipeline(stop=stop, stem=stem)
        index = InvertedIndex.build(docs, pipeline)
        s = index.stats()
        built[label] = index
        out.append(
            f"| {label} | {s['vocabulary']:,} | {s['postings']:,} | {s['tokens']:,} | "
            f"{s['avg_length']} | {s['highest_df_term']} ({s['highest_df']:,}) |"
        )
    index = built["Stop words removed, Porter stemming"]
    out.append("\nSave / reload of the stemmed index (loaded copy must be identical):\n")
    out.append("| Format | Size | Save | Reload | Identical |")
    out.append("|---|---:|---:|---:|---|")
    tmp = config.RESULTS_DIR / "_index_timing"
    for fmt in ("pickle", "json"):
        path = tmp.with_suffix(".pkl" if fmt == "pickle" else ".json")
        t0 = time.perf_counter()
        size = index.save(path, fmt)
        t1 = time.perf_counter()
        loaded = InvertedIndex.load(path, fmt, allow_pickle=(fmt == "pickle"))
        t2 = time.perf_counter()
        same = loaded.same_content(index)
        out.append(f"| {fmt} | {size / 1e6:.2f} MB | {t1 - t0:.2f} s | {t2 - t1:.2f} s | {same} |")
        path.unlink()


# ----------------------------------------------------------------------
# M6 with a fair test: tune on one half of the queries, report the other
# ----------------------------------------------------------------------
HYBRID_GRID = {
    "fb_docs": (5, 8, 10, 15),
    "fb_terms": (10, 20),
    "lsi_k": (100, 150, 200),
    "alpha": (0.3, 0.5, 0.7),
}


def cross_fitted_hybrid(setup: Setup, bm25: BM25, qrels, lsi_by_k) -> Tuple[PerQuery, List[str]]:
    """Choose the hybrid's settings on odd queries, test on even ones, and back.

    Returns per-query measures where every query was scored by settings that
    never saw it: an honest estimate of the gain on unseen queries.
    """
    qids = sorted(setup.queries)
    folds = {"odd": [q for q in qids if q % 2 == 1], "even": [q for q in qids if q % 2 == 0]}
    first = {q: bm25.score(setup.queries[q]) for q in qids}
    prf_scores: Dict[Tuple[int, int], Dict[int, np.ndarray]] = {}
    for fb_docs, fb_terms in itertools.product(HYBRID_GRID["fb_docs"], HYBRID_GRID["fb_terms"]):
        prf = RocchioPRF(bm25, PRFConfig(fb_docs, fb_terms, 1.0, True, True))
        prf_scores[(fb_docs, fb_terms)] = {
            q: bm25.score(prf.expand(setup.queries[q], first[q])) for q in qids
        }
    lsi_scores = {k: {q: lsi.score(setup.queries[q]) for q in qids} for k, lsi in lsi_by_k.items()}
    ids = setup.compiled.doc_ids

    def map_of(cfg, subset):
        fb_docs, fb_terms, k, alpha = cfg
        aps = []
        for q in subset:
            fused = linear_fusion(prf_scores[(fb_docs, fb_terms)][q], lsi_scores[k][q], alpha)
            ranking = rank_documents(fused, ids)
            aps.append(metrics.average_precision(ranking, cranfield.relevant_set(qrels[q])))
        return sum(aps) / len(aps)

    grid = list(itertools.product(*HYBRID_GRID.values()))
    result: PerQuery = {}
    notes: List[str] = []
    for train, test in (("odd", "even"), ("even", "odd")):
        best = max(grid, key=lambda cfg: map_of(cfg, folds[train]))
        notes.append(
            f"tuned on {train} queries: k={best[0]}, m={best[1]}, LSI dims={best[2]}, "
            f"alpha={best[3]} (train MAP {map_of(best, folds[train]):.3f}, "
            f"held-out MAP {map_of(best, folds[test]):.3f})"
        )
        for q in folds[test]:
            fused = linear_fusion(
                prf_scores[(best[0], best[1])][q], lsi_scores[best[2]][q], best[3]
            )
            result[q] = metrics.evaluate_query(rank_documents(fused, ids), qrels[q])
    return result, notes


# ----------------------------------------------------------------------
# stemming analysis
# ----------------------------------------------------------------------
def stemming_report(
    queries, nostem: PerQuery, stem: PerQuery, setup_stem: Setup, setup_plain: Setup
) -> str:
    by_qid = {q["qid"]: q for q in queries}
    diffs = sorted(((stem[q]["MAP"] - nostem[q]["MAP"], q) for q in nostem), reverse=True)
    lines = ["# Where stemming helped and hurt (BM25, change in average precision)\n"]
    for title, picks in (("Helped most", diffs[:5]), ("Hurt most", diffs[::-1][:5])):
        lines.append(f"## {title}\n")
        for diff, qid in picks:
            plain = " ".join(setup_plain.pipeline.analyze(by_qid[qid]["W"]))
            stemmed = " ".join(setup_stem.pipeline.analyze(by_qid[qid]["W"]))
            lines.append(
                f"* **Query {qid}** (AP {nostem[qid]['MAP']:.3f} -> {stem[qid]['MAP']:.3f}, "
                f"{diff:+.3f}): {by_qid[qid]['W']}\n"
                f"  * unstemmed terms: {plain}\n  * stemmed terms: {stemmed}"
            )
        lines.append("")
    better = sum(1 for d, _ in diffs if d > 1e-9)
    worse = sum(1 for d, _ in diffs if d < -1e-9)
    lines.append(
        f"Overall: stemming improved {better} queries, hurt {worse}, "
        f"left {len(diffs) - better - worse} unchanged."
    )
    return "\n".join(lines)


# ----------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fast", action="store_true", help="skip the cross-fitted tuning grid")
    args = parser.parse_args()

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    docs = cranfield.load_documents()
    queries = cranfield.load_queries()
    qrels = cranfield.load_qrels()
    out: List[str] = []

    out.append("# UBaSearch experiment results\n")
    out.append(
        f"{len(docs)} documents, {len(queries)} queries, "
        f"{sum(len(v) for v in qrels.values())} judgments. Relevance: codes 1-4 relevant "
        "for P@10 and MAP, code -1 not relevant, nDCG gains 4/3/2/1 for codes 1/2/3/4. "
        f"BM25 k1={config.BM25_K1}, b={config.BM25_B}, idf floored at 0. "
        "Documents 471 and 995 are empty and kept (they can never be retrieved).\n"
    )
    index_statistics(docs, out)

    plain = Setup(docs, queries, stop=True, stem=False)
    stem = Setup(docs, queries, stop=True, stem=True)

    systems: Dict[str, PerQuery] = {}
    rows: List[Tuple[str, Dict[str, float]]] = []

    def add(name: str, ranker, setup: Setup) -> None:
        per_query, mean = evaluate(run_ranker(ranker, setup), qrels)
        systems[name] = per_query
        rows.append((name, mean))

    t0 = time.perf_counter()
    add("tf-idf with cosine, no stemming", TfIdfCosine(plain.index, compiled=plain.compiled), plain)
    add(
        "tf-idf with cosine, Porter stemming", TfIdfCosine(stem.index, compiled=stem.compiled), stem
    )
    add("BM25, no stemming", BM25(plain.index, compiled=plain.compiled), plain)
    bm25 = BM25(stem.index, compiled=stem.compiled)
    add("BM25, Porter stemming", bm25, stem)
    elapsed = time.perf_counter() - t0
    baseline_name = "BM25, Porter stemming"

    out.append("\n## Baselines (title + abstract, stop words removed)\n")
    out.append(markdown_table(rows))
    out.append(f"\nAll four configurations over 225 queries took {elapsed:.2f} s.\n")

    # --- M6 -----------------------------------------------------------
    m6_start = len(rows)
    prf_guide = RocchioPRF(bm25, GUIDE_PRF)
    add(f"BM25 + Rocchio PRF, guide settings ({GUIDE_PRF.label()})", prf_guide, stem)
    prf_tuned = RocchioPRF(bm25, TUNED_PRF)
    add(f"BM25 + Rocchio PRF, tuned ({TUNED_PRF.label()})", prf_tuned, stem)
    lsi = LSI(stem.index, k=150, compiled=stem.compiled)
    add("LSI, 150 dimensions", lsi, stem)
    hybrid = HybridRanker(prf_tuned, lsi, 0.5)
    add("Hybrid: PRF-BM25 + LSI (alpha 0.5, shipped engine)", hybrid, stem)

    cross_notes: List[str] = []
    if not args.fast:
        lsi_by_k = {
            k: (lsi if k == 150 else LSI(stem.index, k=k, compiled=stem.compiled))
            for k in HYBRID_GRID["lsi_k"]
        }
        per_query, notes = cross_fitted_hybrid(stem, bm25, qrels, lsi_by_k)
        systems["Hybrid, settings chosen on the other half (fair test)"] = per_query
        rows.append(
            (
                "Hybrid, settings chosen on the other half (fair test)",
                metrics.mean_scores(per_query),
            )
        )
        cross_notes = notes

    out.append("\n## Improvement (M6) against the best baseline\n")
    out.append(markdown_table([(baseline_name, dict(rows)[baseline_name])] + rows[m6_start:]))
    out.append("")
    for name, _ in rows[m6_start:]:
        out.append(
            f"* **{name}** vs {baseline_name}: {compare(systems[baseline_name], systems[name])}"
        )
    if cross_notes:
        out.append(
            "\nFair-tuning protocol: the hybrid's settings (feedback documents k, "
            "expansion terms m, LSI dimensions, fusion weight alpha) were chosen on odd-numbered "
            "queries and scored on even-numbered ones, then the roles were swapped:\n"
        )
        out.extend(f"* {n}" for n in cross_notes)
    out.append(
        "\nThe 'guide settings' row uses values fixed before looking at any result; "
        "the 'tuned' and shipped rows use settings found on all 225 queries and are therefore "
        "optimistic; the fair-test row is the honest estimate of the gain on unseen queries."
    )

    # --- files --------------------------------------------------------
    report = "\n".join(out)
    (config.RESULTS_DIR / "results.md").write_text(report + "\n", encoding="utf-8")
    with open(config.RESULTS_DIR / "results.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["configuration", "P@10", "MAP", "nDCG@10"])
        for name, m in rows:
            writer.writerow([name] + [f"{m[k]:.4f}" for k in metrics.MEASURES])
    names = list(systems)
    with open(config.RESULTS_DIR / "per_query_ap.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["qid"] + names)
        for qid in sorted(next(iter(systems.values()))):
            writer.writerow([qid] + [f"{systems[n][qid]['MAP']:.4f}" for n in names])
    (config.RESULTS_DIR / "stemming_effect.md").write_text(
        stemming_report(
            queries, systems["BM25, no stemming"], systems["BM25, Porter stemming"], stem, plain
        )
        + "\n",
        encoding="utf-8",
    )

    print(report)
    print(f"\nFiles written to {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()

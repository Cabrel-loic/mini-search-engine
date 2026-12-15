# UBaSearch: design and evaluation of a mini search engine

*Information Retrieval, NAHPI, The University of Bamenda, 2026/2027. Group: ______ . Date: ______ .*

> **Draft prepared from the real results of `python run_experiments.py`.** Replace the bracketed
> parts, add your own observations, and make sure every member can explain every section. Export to PDF
> (6-8 pages) when finished.

## 1. Introduction

UBaSearch is a search engine for the Cranfield 1400 collection (1,400 aerodynamics abstracts, 225 queries,
1,837 judgments; Cleverdon, obtained from the University of Glasgow). It supports ranked, Boolean and phrase
retrieval, a Flask interface and a full evaluation with P@10, MAP and nDCG@10.

## 2. System design

```
 cranfield.py --> textproc.py --> index.py ---+--> boolean.py -----------+
 (read files)     (tokens, stop    (positional |--> ranking.py (tf-idf,   |
                   words, Porter)   inverted   |     BM25)               +--> engine.py --> app.py / CLI
                                    index)     |--> lsi.py --+            |
                                               +--> improve.py (Rocchio, hybrid) <-- fusion.py
 metrics.py <-- run_experiments.py --> results/ (tables, per-query CSV)
```

**Text processing (M1).** Lower-case, tokens `[a-z0-9]+`, NLTK's 198-word stop list, Porter stemmer
(memoised). One `TextPipeline` object serves documents and queries, because an index stemmed while queries are
not collapses BM25 (MAP 0.315 -> 0.165). Title and abstract are indexed together; the abstract repeats the title in
1,394 of 1,400 records, so title words count twice, which acts as a mild title boost.

**Index (M2).** `term -> {doc: [positions]}` with `doc_len`, N = 1,400 and average length stored beside it.
Positions are numbered in the raw token stream before stop-word removal: phrase distances are then exact and
the stop word inside `"flow of air"` acts as a one-word wildcard. Documents 471 and 995 are empty and are kept
(length 0) so document numbers match the judgments. The index is saved as pickle (0.89 MB, reload 0.05 s) or JSON
(1.26 MB); JSON keys are converted back to integers and a format version is checked on loading.

**Boolean and phrase search (M3).** Recursive-descent parser; precedence NOT > AND > OR; brackets; implicit AND.
Postings merges walk two sorted lists; AND operands are merged smallest first. A phrase intersects the postings
of its terms and then checks the distances between positions. All twelve counts of the guide's test table are
reproduced exactly (for example `"boundary layer"` 352 against 358 for `boundary AND layer`).

**Ranking (M4).** tf-idf: weight (1 + log10 tf) x log10(N/df) for documents and queries, cosine similarity with
document norms precomputed. BM25: k1 = 1.2, b = 0.75, Okapi idf **floored at zero**. Scoring is term-at-a-time over
postings (numpy arrays per term), so all 225 queries of four configurations run in 0.3 s.

**Evaluation (M5).** Relevant for P@10 and MAP: codes 1-4; code -1 is not relevant; nDCG@10 gains 4, 3, 2, 1 for
codes 1-4; averages over all 225 queries; queries are numbered in file order (not by `.I`).

**Improvement (M6).** Described in section 5.

## 3. Index statistics

| Configuration | Vocabulary | Postings | Tokens | Avg length | Highest df |
|---|---:|---:|---:|---:|---|
| No stop-word removal, no stemming | 7,467 | 122,680 | 242,776 | 173.4 | of (1,394) |
| Stop words removed | 7,348 | 92,608 | 143,833 | 102.7 | flow (702) |
| Stop words removed, Porter stemming | 4,706 | 86,562 | 143,833 | 102.7 | flow (730) |

Stop-word removal cuts the postings by 25% and the tokens by 41% but the vocabulary by only 2%: stop words are
few types and very many tokens. Stemming shrinks the vocabulary by 36%.

## 4. Baseline results (title + abstract, stop words removed, 225 queries)

| Configuration | P@10 | MAP | nDCG@10 |
|---|---:|---:|---:|
| tf-idf with cosine, no stemming | 0.204 | 0.254 | 0.310 |
| tf-idf with cosine, Porter stemming | 0.221 | 0.276 | 0.337 |
| BM25, no stemming | 0.231 | 0.291 | 0.356 |
| BM25, Porter stemming | 0.239 | 0.315 | 0.372 |

These agree with the reference table of the guide to three decimals. Our BM25 also agrees with `rank_bm25` run on
the same tokens and parameters (checked by a unit test, difference < 0.01 MAP).

**Discussion.** BM25 beats tf-idf in every column (+0.039 MAP with stemming) because of term-frequency
saturation and length normalisation: Cranfield abstracts are short, and repeating a word ten times says little more than
repeating it three times. Stemming helps both models (+0.024 MAP for BM25), improving 126 queries and hurting 92.
It helps when query and abstract use different inflections of one concept: query 205 (*investigated, theoretically,
stabilize, flexibility*) goes from AP 0.040 to 0.833 and query 143 (*pressurized, solutions, stresses*) from 0.303 to 0.667,
because the stemmed query terms now meet the forms used in the abstracts. It hurts when a stem turns a specific word into a
generic one: in query 14 *papers* becomes `paper`, a term found in 200 abstracts (AP 0.833 -> 0.591), and in query 144
*pressurized* and *pressure* both become `pressur`, a term in 551 of the 1,400 abstracts, so its idf falls and the
query's specific words lose weight. See `results/stemming_effect.md` for the ten queries. [Add your own reading of the top documents of two of these queries.]

## 5. Improvement (M6): feedback, LSI and their fusion

**Method.** (a) *Rocchio pseudo-relevance feedback*: assume the top k BM25 documents are relevant, average their
normalised tf-idf vectors, add the m strongest terms not in the query, rank again. (b) *LSI*: truncated SVD of the tf-idf
matrix (150 dimensions, via the eigen-decomposition of the 1,400 x 1,400 Gram matrix, numpy only); queries are folded
into the latent space and compared by cosine. (c) *Hybrid*: feedback documents weighted by first-pass score, added terms
weighted by their relative strength, then linear fusion of the max-normalised scores of expanded BM25 and LSI (alpha = 0.5).
Dense retrieval with sentence-transformers was not used: it requires a model download at run time and there is no published
evidence that it beats a tuned lexical model on Cranfield. LSI supplies the semantic signal without that dependency.

**Fair evaluation.** The guide's settings (k = 10, m = 10, w = 0.5) were fixed before any experiment. For the hybrid, k, m,
the number of LSI dimensions and alpha were chosen on odd-numbered queries and scored on even-numbered ones, then the
roles were swapped, so that every reported query was scored with settings that never saw it.

| Configuration | P@10 | MAP | nDCG@10 | better / worse (AP) | p (MAP) |
|---|---:|---:|---:|---:|---:|
| BM25, Porter stemming (baseline) | 0.239 | 0.315 | 0.372 | - | - |
| + Rocchio PRF, guide settings (k=10, m=10, w=0.5) | 0.257 | 0.339 | 0.389 | 127 / 94 | 0.0016 |
| + Rocchio PRF, tuned (k=8, m=10, w=1, scaled, score-weighted)* | 0.274 | 0.362 | 0.415 | 143 / 75 | 0.0002 |
| LSI, 150 dimensions | 0.277 | 0.357 | 0.419 | 146 / 73 | 0.0002 |
| Hybrid, shipped settings* | 0.287 | 0.377 | 0.432 | 161 / 54 | 0.0002 |
| **Hybrid, settings chosen on the other half (fair test)** | **0.284** | **0.371** | **0.429** | **157 / 55** | **0.0002** |

\* Settings fitted on all 225 queries: optimistic. p = two-sided paired randomisation test on per-query AP (Smucker et al., 2007).

The two halves chose almost the same settings (k = 10 or 8, m = 10 or 20, 150 dimensions, alpha = 0.5) and the held-out MAP
(0.362 and 0.379) is close to the training MAP (0.387 and 0.374): the gain is not an artefact of tuning.

**Discussion.** Feedback helps because Cranfield queries are long, specific and share few exact words with the relevant
abstracts; the top documents supply the missing vocabulary. Weighting feedback documents by score matters: a query whose
top results are poor should not pull in many terms from them. LSI alone is as good as feedback (0.357 MAP, the best
nDCG@10 of the single models) because it matches by topic, and the two are complementary (feedback is lexical and precise,
LSI semantic and smooth), so their fusion gains a further +0.015 to +0.020 MAP over either. The hybrid never scores AP 0 on any query
(BM25 also never does). It helped most on short, vague queries (query 180 *scale height vs altitude in an atmosphere*,
+0.45; query 14 *papers on shock-sound wave interaction*, +0.41) and hurt most when the query's key word is rare and exact
(query 59 *non-circular cylinders*, -0.31; query 95 *hemisphere*, -0.26), where expansion and latent smoothing dilute an exact match.
Three things were *not* worth it: tuning k1 and b (best grid point MAP 0.324 against 0.315 for the defaults), the Lucene idf
form (no gain over flooring), and fusing BM25 with LSI without feedback (0.357, the same as LSI alone).

## 6. Interface

Flask application with an application factory; the index is loaded once at start-up. Ranked mode (five models) and Boolean /
phrase mode; top 10 with document number, title, score and a snippet of about 25 words centred on the first query word with
matches highlighted (stemmed forms match: *aerodynamics* is highlighted for *aerodynamic*). Snippets are returned as segments and
escaped by Jinja, so queries and documents cannot inject markup. Empty queries, unknown words, all-stop-word queries and
Boolean typos give messages; records 471 and 995 show `(no title)`. A JSON endpoint (`/api/search`) and a command-line client
are included. Typing the text of query 1 returns the top 10 in about 2 ms (measured on the hybrid model).

## 7. Limits and future work

* Cranfield is small and 40 years old; conclusions about LSI and feedback may differ on larger collections.
* The settings are tuned on Cranfield; the odd/even protocol gives an honest estimate but not on a separate test collection.
* No query-time spelling correction; Boolean mode does not stem-expand wildcards.
* Possible extensions: BM25F with separate title field, a dense retriever fused by RRF (`fusion.reciprocal_rank_fusion` is ready), proximity features.

## 8. Contributions

| Member | Contribution |
|---|---|
| [name] | [e.g. reader, text processing, index (M1, M2)] |
| ... | ... |

## 9. Reproducibility and acknowledgements

`pip install -r requirements.txt`, `python build_index.py`, `python run_experiments.py`, `python app.py` (see README.md).
BM25 parameters k1 = 1.2 and b = 0.75, idf floored at zero; relevant = codes 1-4; code -1 not relevant; documents 471 and 995
empty and kept. Reader functions adapted from the course starter code; Cranfield collection from the University of Glasgow;
NLTK Porter stemmer and stop-word list.

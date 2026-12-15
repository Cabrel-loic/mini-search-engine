# UBaSearch experiment results

1400 documents, 225 queries, 1837 judgments. Relevance: codes 1-4 relevant for P@10 and MAP, code -1 not relevant, nDCG gains 4/3/2/1 for codes 1/2/3/4. BM25 k1=1.2, b=0.75, idf floored at 0. Documents 471 and 995 are empty and kept (they can never be retrieved).

## Index statistics (title + abstract)

| Configuration | Vocabulary | Postings | Tokens | Avg length | Highest df |
|---|---:|---:|---:|---:|---|
| No stop-word removal, no stemming | 7,467 | 122,680 | 242,776 | 173.4 | of (1,394) |
| Stop words removed | 7,348 | 92,608 | 143,833 | 102.7 | flow (702) |
| Stop words removed, Porter stemming | 4,706 | 86,562 | 143,833 | 102.7 | flow (730) |

Save / reload of the stemmed index (loaded copy must be identical):

| Format | Size | Save | Reload | Identical |
|---|---:|---:|---:|---|
| pickle | 0.89 MB | 0.54 s | 0.14 s | True |
| json | 1.26 MB | 0.62 s | 0.38 s | True |

## Baselines (title + abstract, stop words removed)

| Configuration | P@10 | MAP | nDCG@10 |
|---|---:|---:|---:|
| tf-idf with cosine, no stemming | 0.204 | 0.254 | 0.310 |
| tf-idf with cosine, Porter stemming | 0.221 | 0.276 | 0.337 |
| BM25, no stemming | 0.231 | 0.291 | 0.356 |
| BM25, Porter stemming | 0.239 | 0.315 | 0.372 |

All four configurations over 225 queries took 0.60 s.


## Improvement (M6) against the best baseline

| Configuration | P@10 | MAP | nDCG@10 |
|---|---:|---:|---:|
| BM25, Porter stemming | 0.239 | 0.315 | 0.372 |
| BM25 + Rocchio PRF, guide settings (k=10, m=10, w=0.5) | 0.257 | 0.339 | 0.389 |
| BM25 + Rocchio PRF, tuned (k=8, m=10, w=1.0, scaled, score-weighted) | 0.274 | 0.362 | 0.415 |
| LSI, 150 dimensions | 0.277 | 0.357 | 0.419 |
| Hybrid: PRF-BM25 + LSI (alpha 0.5, shipped engine) | 0.287 | 0.377 | 0.432 |
| Hybrid, settings chosen on the other half (fair test) | 0.284 | 0.371 | 0.429 |

* **BM25 + Rocchio PRF, guide settings (k=10, m=10, w=0.5)** vs BM25, Porter stemming: P@10 +0.019, MAP +0.024, nDCG@10 +0.016; queries better/worse/equal (AP): 127/94/4; randomisation test on MAP p = 0.0016
* **BM25 + Rocchio PRF, tuned (k=8, m=10, w=1.0, scaled, score-weighted)** vs BM25, Porter stemming: P@10 +0.036, MAP +0.047, nDCG@10 +0.042; queries better/worse/equal (AP): 143/75/7; randomisation test on MAP p = 0.0002
* **LSI, 150 dimensions** vs BM25, Porter stemming: P@10 +0.039, MAP +0.042, nDCG@10 +0.046; queries better/worse/equal (AP): 146/73/6; randomisation test on MAP p = 0.0002
* **Hybrid: PRF-BM25 + LSI (alpha 0.5, shipped engine)** vs BM25, Porter stemming: P@10 +0.048, MAP +0.062, nDCG@10 +0.060; queries better/worse/equal (AP): 161/54/10; randomisation test on MAP p = 0.0002
* **Hybrid, settings chosen on the other half (fair test)** vs BM25, Porter stemming: P@10 +0.046, MAP +0.056, nDCG@10 +0.056; queries better/worse/equal (AP): 157/55/13; randomisation test on MAP p = 0.0002

Fair-tuning protocol: the hybrid's settings (feedback documents k, expansion terms m, LSI dimensions, fusion weight alpha) were chosen on odd-numbered queries and scored on even-numbered ones, then the roles were swapped:

* tuned on odd queries: k=10, m=10, LSI dims=150, alpha=0.5 (train MAP 0.387, held-out MAP 0.362)
* tuned on even queries: k=8, m=20, LSI dims=150, alpha=0.5 (train MAP 0.374, held-out MAP 0.379)

The 'guide settings' row uses values fixed before looking at any result; the 'tuned' and shipped rows use settings found on all 225 queries and are therefore optimistic; the fair-test row is the honest estimate of the gain on unseen queries.

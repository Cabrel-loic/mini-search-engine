# UBaSearch: a mini search engine for the Cranfield collection

Information Retrieval project, NAHPI, The University of Bamenda, 2026/2027.

UBaSearch indexes the 1,400 Cranfield aerodynamics abstracts and answers
three kinds of queries: **ranked** natural-language queries, **Boolean**
queries (`AND`, `OR`, `NOT`, brackets) and **phrase** queries (`"boundary layer"`).
The index, both ranking models, the Boolean engine and all evaluation measures are
written from scratch; the only libraries are Flask (interface), numpy (arrays) and
NLTK (Porter stemmer).

| | P@10 | MAP | nDCG@10 |
|---|---:|---:|---:|
| BM25 + Porter stemming (baseline) | 0.239 | 0.315 | 0.372 |
| **Hybrid engine, settings chosen on the other half of the queries (fair test)** | **0.284** | **0.371** | **0.429** |

Hybrid = BM25 with pseudo-relevance feedback fused with LSI. It beats the baseline on 157 of 225
queries and loses on 55 (randomisation test p = 0.0002). Full tables: `python run_experiments.py`.

## 1. Install (Windows, macOS, Linux)

Python 3.13 or newer is needed.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS / Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

No internet is needed after that: the stop-word list and the collection are in `data/`.

## 2. Build the index

```bash
python build_index.py            # stemmed index used by the interface (< 2 s)
python build_index.py --all      # also the other two configurations of the report
```

It prints vocabulary size, postings, tokens and index size and saves
`index/index_stop+stem.json`. It also writes a pickle copy for format comparison,
but the application and CLI load only JSON; pickle is no longer part of startup
because loading it can execute code. The JSON index is checked for a collection
fingerprint and rebuilt if the data or text-processing settings change.
(Starting the interface or the CLI builds the index automatically if it is missing, so this step is optional.)

## 3. Run queries

### Web interface

```bash
python app.py                    # then open http://127.0.0.1:5000
```

Type a query and see ten results per page with title, document number, score and a highlighted snippet.
Choose **Ranked** or **Boolean / phrase** mode and, in ranked mode, the model
(hybrid, BM25 + feedback, BM25, tf-idf, LSI). Clicking a title opens the whole record.
A JSON version is at `/api/search?q=heat+transfer&mode=ranked&model=bm25&limit=10&offset=0`.
Unknown words offer a conservative spelling suggestion based only on words that occur
in the Cranfield collection.
Set `PORT` or `HOST` environment variables to change the address. The first start takes a few seconds
(it factorises the matrix for LSI and caches it in `index/`).

### Command line

```bash
python search_cli.py                                   # interactive
python search_cli.py -q "what similarity laws must be obeyed when constructing aeroelastic models"
python search_cli.py -m boolean -q '"boundary layer" AND NOT laminar'
```

### Boolean syntax

`AND`, `OR`, `NOT` (precedence NOT, then AND, then OR), brackets, quoted phrases, and
juxtaposition meaning AND: `supersonic AND (nozzle OR inlet) AND NOT hypersonic`.
Stop words in a query are ignored (and reported); a stop word inside a quoted phrase stays a
one-word wildcard, so `"flow of air"` does not match `flow air`.
Typos (`(boundary`, `"boundary layer`, `boundary AND`) give a message, never a traceback.

## 4. Reproduce every number

```bash
python run_experiments.py          # about 10 s; add --fast to skip the cross-fitted tuning
python -m pytest                   # 96 passing tests and 1 skipped, about 20 s (needs requirements-dev.txt)
```

`run_experiments.py` rebuilds all configurations and writes to `results/`:

* `results.md` / `results.csv`: index statistics, the results table, M6 against the baseline;
* `per_query_ap.csv`: average precision of each of the 225 queries for every system;
* `stemming_effect.md`: the five queries stemming helped most and hurt most, with their terms.

### Decisions that make the numbers comparable (state them in your report)

1. **BM25**: k1 = 1.2, b = 0.75. The Okapi idf is **floored at 0** (otherwise terms in more than half of
   the documents, such as `flow`, would punish a document). `idf="lucene"` and `"okapi"` are also available.
2. **Relevance for P@10 and MAP**: Cleverdon codes 1, 2, 3 and 4 (small code = more relevant).
3. **Code -1** (one per query, unexplained in the collection notes): not relevant, gain 0.
4. **Documents 471 and 995** are empty. They are kept with empty text so document numbers match the
   judgments. 995 is judged relevant for query 125 and can never be retrieved.
5. **nDCG@10**: gains 4, 3, 2, 1 for codes 1, 2, 3, 4; ideal ranking from all judged documents.
6. **Text**: title + abstract indexed together; the abstract usually repeats the title, so title words
   count twice (accepted, as in the course guide).
7. **Queries** are numbered 1..225 in file order (`qid`), the numbering used by `cranqrel`, not by the `.I` lines.
8. **Positions** are numbered in the raw token stream (before stop-word removal), so phrase distances are exact.

## 5. Design

```
cran.all.1400 cran.qry cranqrel          data/
        |                                   |
   cranfield.py  (reader, qid, qrels)       |
        |                                   |
   textproc.py   (tokenise, stop, Porter)   |  same pipeline for documents AND queries
        |                                   |
   index.py      (positional inverted index, pickle / JSON, statistics)
        |
        +--> boolean.py  (parser, merges, phrase)  -----------+
        +--> ranking.py  (tf-idf cosine, BM25, term-at-a-time)|
        +--> lsi.py      (latent semantic space, numpy)        +--> engine.py --> app.py (Flask)
        +--> improve.py  (Rocchio PRF, hybrid)  <-- fusion.py  |             \-> search_cli.py
                                                               |
   metrics.py (P@10, AP, nDCG@10, tests)  <-- run_experiments.py --> results/
```

| Module | Milestone | Content |
|---|---|---|
| `cranfield.py` | M1 | Reader (parse functions adapted from the course `starter.py`, as the guide allows), qid numbering, qrels with codes kept |
| `textproc.py` | M1 | `TextPipeline(stop, stem)`; memoised Porter stemmer |
| `index.py` | M2 | `term -> {doc: [positions]}`, `doc_len`, N, average length, save / load with version check |
| `boolean.py` | M3 | Recursive-descent parser, `intersect` / `union` / `and_not` merges, AND operands ordered by size, positional phrases |
| `ranking.py` | M4 | tf-idf with cosine (norms precomputed) and BM25, term-at-a-time over postings |
| `metrics.py`, `run_experiments.py` | M5 | P@10, AP, nDCG@10, win/loss counts, randomisation test, results table |
| `improve.py`, `lsi.py`, `fusion.py` | M6 | Rocchio feedback (option A), LSI and the hybrid ranker |
| `engine.py`, `snippets.py`, `app.py`, `search_cli.py` | interface | Facade, snippets, Flask app, command line |

### The improvement (M6) and why it is fair

* **Rocchio feedback** (course option A): top-k BM25 documents, centroid of their tf-idf vectors, m new terms.
  With the guide's fixed settings (k=10, m=10, w=0.5): MAP 0.315 -> 0.339.
* **Hybrid** (the shipped engine): feedback documents weighted by their score, expansion terms scaled by
  strength, then **fusion with LSI** (150 dimensions, tf-idf, numpy only). LSI finds documents that share
  meaning, not words, with the query, so it fixes what BM25 cannot see; BM25 with feedback fixes what LSI blurs.
* **Fair tuning**: settings were chosen on odd-numbered queries and scored on even-numbered ones, and
  the reverse; the "fair test" row is the honest estimate for unseen queries. The shipped constants
  (`TUNED_PRF`, `HYBRID_ALPHA`, `LSI_DIMENSIONS`) were fitted on all queries and are slightly optimistic.
* **Dense retrieval** (option C) was not chosen: the model must be downloaded at run time and no published
  evidence shows it beating tuned lexical models on Cranfield. LSI gives the semantic signal with no download.

## 6. Layout

```
app.py  build_index.py  search_cli.py  run_experiments.py   entry points
cranfield.py textproc.py index.py boolean.py ranking.py lsi.py improve.py fusion.py
metrics.py engine.py snippets.py suggest.py config.py         modules
templates/ static/        web pages and style
data/                     Cranfield files + stop-word list (from the course pack)
tests/                    96 passing tests and 1 skipped (guide tables G.2, G.3, G.4 are test cases)
docs/REPORT.md  docs/DEMO.md   report draft and demonstration script
```

## Acknowledgements

Cranfield 1400 collection (Cleverdon, College of Aeronautics, Cranfield), obtained from the University of Glasgow
(<https://ir.dcs.gla.ac.uk/resources/test_collections/cran/>) through the course pack. Reader functions adapted from the
course starter code. NLTK's PorterStemmer and English stop-word list. rank_bm25 is used in one test only, as a yardstick.

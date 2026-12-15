# 10-minute demonstration script

Everything runs from the saved index; nothing is rebuilt on stage. Start `python app.py` beforehand and warm the page.

| Minutes | What to show | What to say |
|---|---|---|
| 0:00-1:00 | Architecture (README diagram) | Reader -> one text pipeline -> positional index -> Boolean / ranking / LSI -> interface. Same pipeline for documents and queries. |
| 1:00-2:30 | **Ranked**: paste the text of query 1 | Top 10 in milliseconds; titles, snippets, highlights (stemmed matches). Switch the model dropdown from *tf-idf* to *Hybrid* to show the ranking change. |
| 2:30-3:30 | **Boolean**: `supersonic AND (nozzle OR inlet) AND NOT hypersonic` | Parser, precedence, merges walked in order of list size. Then a typo `(boundary` shows a message. |
| 3:30-4:30 | **Phrase**: `"heat transfer"` vs `heat AND transfer` | 180 vs 183 documents (plain pipeline): the positional index checks adjacency. Show `"flow of air"`: the stop word is a wildcard. |
| 4:30-5:30 | Edge cases | Empty query, unknown word `zzzz`, document 471 shows `(no title)`. |
| 5:30-8:30 | `python run_experiments.py` output (already run) | Index table; baseline table; BM25 > tf-idf, stemming helps (+ examples from `stemming_effect.md`); PRF; LSI; hybrid; odd/even protocol, 157 better / 55 worse. |
| 8:30-10:00 | Questions | Likely: why floor the BM25 idf? why positions before stop-word removal? what is the code -1? why not dense retrieval? how does LSI work (Gram matrix eigenvectors)? why odd/even? |

Rehearse once with a timer. Every member should be able to explain any module (see the table in the README).

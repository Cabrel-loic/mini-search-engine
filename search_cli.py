"""Command-line interface: type a query, see one page of results.

    python search_cli.py                       # interactive
    python search_cli.py -q "boundary layer"   # one query, then exit
    python search_cli.py -m boolean -q '"heat transfer" AND NOT laminar'
    python search_cli.py -q "wing" --page 2

Interactive commands: ``:mode ranked|boolean``, ``:model <name>``,
``:page <n>``, ``:quit``.
"""

from __future__ import annotations

import argparse
import textwrap

import config
from boolean import MAX_QUERY_LENGTH
from engine import DEFAULT_MODEL, MODELS, QueryError, SearchEngine


def show(engine: SearchEngine, query: str, mode: str, model: str, page: int) -> None:
    query = query.strip()
    if not query:
        print("Please type a query.")
        return
    if len(query) > MAX_QUERY_LENGTH:
        print(f"The query is too long (maximum {MAX_QUERY_LENGTH} characters).")
        return
    offset = (max(1, page) - 1) * config.TOP_K
    try:
        if mode == "boolean":
            result = engine.boolean_search(query, limit=config.TOP_K, offset=offset)
        else:
            result = engine.search(query, model, limit=config.TOP_K, offset=offset)
    except QueryError as exc:
        print(f"Query problem: {exc}")
        return
    tip = engine.suggest(query)
    if tip:
        print(f"Did you mean: {tip}")
    if result.total == 0:
        print("No results.")
        return
    end = result.offset + len(result.hits)
    print(f"Showing {result.offset + 1}–{end} of {result.total} (page {result.page} of {result.pages})")
    if result.ignored:
        print("Ignored stop words:", ", ".join(result.ignored))
    if result.expanded_terms:
        print("Added by feedback:", ", ".join(result.expanded_terms))
    for hit in result.hits:
        snippet = "".join(f"[{t.strip()}]" + " " if flag else t for t, flag in hit.snippet)
        score = f"  score {hit.score:.3f}" if mode == "ranked" else ""
        print(f"\n{hit.rank:>2}. {hit.title}  (doc {hit.doc_id}{score})")
        if hit.matched:
            extra = f"  matched {', '.join(hit.matched)}"
            if hit.added:
                extra += f"  added {', '.join(hit.added)}"
            print(extra)
        print(textwrap.indent(textwrap.fill(snippet, 88), "    "))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("-q", "--query", help="run one query and exit")
    parser.add_argument("-m", "--mode", choices=("ranked", "boolean"), default="ranked")
    parser.add_argument("--model", choices=sorted(MODELS), default=DEFAULT_MODEL)
    parser.add_argument("--page", type=int, default=1, help="result page (10 documents each)")
    args = parser.parse_args()

    engine = SearchEngine.from_collection()
    if args.query is not None:
        show(engine, args.query, args.mode, args.model, args.page)
        return
    mode, model, page = args.mode, args.model, 1
    print(
        f"UBaSearch - mode {mode}, model {model}. "
        "':quit' to leave, ':mode', ':model', or ':page' to change."
    )
    while True:
        try:
            line = input("\nquery> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if line.strip() in (":quit", ":q"):
            return
        if line.startswith(":mode "):
            value = line.split(maxsplit=1)[1].strip()
            if value in ("ranked", "boolean"):
                mode = value
                print(f"Mode is {mode}.")
            else:
                print("Modes: ranked, boolean")
            continue
        if line.startswith(":model "):
            value = line.split(maxsplit=1)[1].strip()
            if value in MODELS:
                model = value
                print(f"Model is {model}.")
            else:
                print("Models:", ", ".join(MODELS))
            continue
        if line.startswith(":page "):
            value = line.split(maxsplit=1)[1].strip()
            try:
                page = max(1, int(value))
                print(f"Page is {page}.")
            except ValueError:
                print("Page must be a positive integer.")
            continue
        show(engine, line, mode, model, page)


if __name__ == "__main__":
    main()

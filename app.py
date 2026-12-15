"""UBaSearch web interface (Flask).

Run with::

    python app.py                 # http://127.0.0.1:5000
    flask --app app run           # equivalent

The index is loaded once at start-up (built and saved on the very first run),
never per query.  Every bad input -- empty query, unknown word, Boolean typo,
overlong text -- produces a readable message, not a traceback.

Search state lives in the query string (``q``, ``mode``, ``model``, ``page``),
so a result link can be shared and the document page can return to it.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional
from urllib.parse import urlsplit

from flask import Flask, abort, jsonify, redirect, render_template, request, url_for

import config
from boolean import MAX_QUERY_LENGTH, QueryError
from engine import DEFAULT_MODEL, MODELS, Hit, SearchEngine, SearchPage

log = logging.getLogger(__name__)

EXAMPLES = [
    (
        "Natural language",
        "what similarity laws must be obeyed when constructing aeroelastic models "
        "of heated high speed aircraft",
        "ranked",
    ),
    ("Ranked", "boundary layer transition on a flat plate", "ranked"),
    ("Boolean", "supersonic AND (nozzle OR inlet) AND NOT hypersonic", "boolean"),
    ("Phrase", '"boundary layer" AND NOT laminar', "boolean"),
]

MODEL_NOTES = {
    "hybrid": "BM25 with feedback, fused with LSI. This is the model behind the reported scores.",
    "bm25_prf": "BM25, then a second pass that adds distinctive terms from the top documents.",
    "bm25": "The baseline: term frequency, inverse document frequency, and length normalisation.",
    "tfidf": "Cosine similarity between tf-idf vectors of the query and each abstract.",
    "lsi": "Compares the query and the abstracts in a 150-topic space, so shared meaning can match.",
}


def create_app(engine: Optional[SearchEngine] = None, testing: bool = False) -> Flask:
    """Application factory.  Tests pass a ready-made ``engine``."""
    app = Flask(__name__)
    app.config.update(TESTING=testing, JSON_SORT_KEYS=False)
    app.extensions["engine"] = engine or SearchEngine.from_collection()
    if not testing:
        _warm_up(app.extensions["engine"])

    def get_engine() -> SearchEngine:
        return app.extensions["engine"]

    @app.context_processor
    def shell():
        index = get_engine().index
        return {
            "stats": index.stats(),
            "models": MODELS,
            "model_notes": MODEL_NOTES,
            "default_model": DEFAULT_MODEL,
        }

    # ------------------------------------------------------------------
    def run_query(q: str, mode: str, model: str, limit: int, offset: int) -> dict:
        """Execute a query and return everything the page and the API need."""
        engine = get_engine()
        info: dict = {
            "query": q,
            "mode": mode,
            "model": model,
            "hits": [],
            "total": 0,
            "offset": offset,
            "limit": limit,
            "page": 1,
            "pages": 0,
            "message": None,
            "error": None,
            "ignored": [],
            "expanded": [],
            "suggestion": None,
            "seconds": 0.0,
            "http_status": 200,
        }
        q = q.strip()
        info["query"] = q
        if not q:
            info.update(
                message="Please type a query.",
                error="empty",
                http_status=400,
            )
            return info
        if len(q) > MAX_QUERY_LENGTH:
            info.update(
                message=f"The query is too long (maximum {MAX_QUERY_LENGTH} characters).",
                error="too_long",
                http_status=400,
            )
            return info
        start = time.perf_counter()
        try:
            if mode == "boolean":
                page = engine.boolean_search(q, limit=limit, offset=offset)
                _fill(info, page)
                if not page.total:
                    info["message"] = "No document matches this Boolean query."
            else:
                page = engine.search(q, model, limit=limit, offset=offset)
                _fill(info, page)
                if not engine.analyze_query(q):
                    info.update(
                        message=(
                            "Nothing to search for: every word of the query is a "
                            "stop word and was removed."
                        ),
                        error="stopwords",
                        http_status=400,
                    )
                elif not page.total:
                    info.update(
                        message=(
                            "No results: none of your words occurs in the collection. "
                            "Try other or more general words."
                        ),
                        error="unknown_terms",
                        http_status=422,
                    )
        except QueryError as exc:
            info.update(message=str(exc), error="query", http_status=400)
        if info["error"] not in ("empty", "too_long", "stopwords"):
            info["suggestion"] = engine.suggest(q)
        info["seconds"] = time.perf_counter() - start
        log.info(
            "search mode=%s model=%s status=%s total=%s ms=%.1f",
            mode,
            model if mode == "ranked" else "-",
            info["http_status"],
            info["total"],
            info["seconds"] * 1000,
        )
        return info

    def parse_search(api: bool) -> tuple:
        """Read query-string search state.  The HTML form falls back; the API does not."""
        q = request.args.get("q", "")
        mode = request.args.get("mode", "ranked")
        model = request.args.get("model", DEFAULT_MODEL)
        problems = []
        if mode not in ("ranked", "boolean"):
            problems.append(f"Unknown mode {mode!r}. Use ranked or boolean.")
            if not api:
                mode = "ranked"
        if model not in MODELS:
            problems.append(
                f"Unknown model {model!r}. Choose one of: {', '.join(MODELS)}."
            )
            if not api:
                model = DEFAULT_MODEL
        limit = config.TOP_K
        offset = 0
        page = _int_arg("page", 1)
        if api:
            if "limit" in request.args:
                parsed = _int_arg("limit", None)
                if parsed is None or parsed < 1:
                    problems.append("limit must be an integer of at least 1.")
                else:
                    limit = min(parsed, config.MAX_RESULTS)
            if "offset" in request.args:
                parsed = _int_arg("offset", None)
                if parsed is None or parsed < 0:
                    problems.append("offset must be an integer of zero or more.")
                else:
                    offset = parsed
            elif page is not None and page > 1:
                offset = (page - 1) * limit
        else:
            if page is None or page < 1:
                page = 1
            offset = (page - 1) * limit
        return q, mode, model, limit, offset, problems

    # ------------------------------------------------------------------
    @app.get("/")
    def home():
        q, mode, model, limit, offset, _problems = parse_search(api=False)
        submitted = "q" in request.args
        info = run_query(q, mode, model, limit, offset) if submitted else None
        if info and info["total"] and not info["hits"] and info["offset"] >= info["total"]:
            last = max(1, info["pages"])
            return redirect(url_for("home", q=q, mode=mode, model=model, page=last))
        return render_template(
            "index.html",
            info=info,
            q=q,
            mode=mode,
            model=model,
            examples=EXAMPLES,
        )

    @app.get("/api/search")
    def api_search():
        q, mode, model, limit, offset, problems = parse_search(api=True)
        if problems:
            return (
                jsonify(
                    query=q,
                    mode=mode if mode in ("ranked", "boolean") else None,
                    model=model if model in MODELS else None,
                    total=0,
                    offset=offset,
                    limit=limit,
                    message=problems[0],
                    error="bad_request",
                    results=[],
                ),
                400,
            )
        info = run_query(q, mode, model, limit, offset)
        body = dict(
            query=info["query"],
            mode=mode,
            model=model if mode == "ranked" else None,
            total=info["total"],
            offset=info["offset"],
            limit=info["limit"],
            page=info["page"],
            pages=info["pages"],
            message=info["message"],
            error=info["error"],
            ignored=info["ignored"],
            expanded_terms=info["expanded"],
            suggestion=info["suggestion"],
            seconds=round(info["seconds"], 4),
            results=[_hit_json(h) for h in info["hits"]],
        )
        return jsonify(body), info["http_status"]

    @app.get("/doc/<int:doc_id>")
    def document(doc_id: int):
        engine = get_engine()
        q = request.args.get("q", "")
        highlight = engine.analyze_query(q) if q.strip() else None
        hit = engine.document(doc_id, highlight)
        if hit is None:
            abort(404)
        back = _safe_back(request.args.get("back", ""))
        return render_template("document.html", doc=hit, back=back, q=q)

    @app.get("/healthz")
    def health():
        index = get_engine().index
        ready = index.N > 0 and bool(index.config.get("fingerprint"))
        status = "ok" if ready else "index missing"
        return (
            jsonify(
                status=status,
                documents=index.N,
                vocabulary=len(index.postings),
                index="ready" if ready else "missing",
            ),
            200 if ready else 503,
        )

    @app.errorhandler(404)
    def not_found(_):
        if request.path.startswith("/api/"):
            return jsonify(error="not_found", message="That document or path does not exist."), 404
        return (
            render_template(
                "error.html", title="Page not found", text="That page or document does not exist."
            ),
            404,
        )

    @app.errorhandler(500)
    def server_error(err):  # pragma: no cover - defensive
        log.error("request failed", exc_info=err)
        if request.path.startswith("/api/"):
            return jsonify(error="server", message="The search could not be completed."), 500
        return (
            render_template(
                "error.html",
                title="Something went wrong",
                text="The search could not be completed. Please try again.",
            ),
            500,
        )

    return app


def _fill(info: dict, page: SearchPage) -> None:
    info.update(
        hits=page.hits,
        total=page.total,
        offset=page.offset,
        limit=page.limit,
        page=page.page,
        pages=page.pages,
        ignored=list(page.ignored),
        expanded=list(page.expanded_terms),
    )


def _hit_json(hit: Hit) -> dict:
    return {
        "rank": hit.rank,
        "doc_id": hit.doc_id,
        "title": hit.title,
        "authors": hit.authors,
        "score": round(hit.score, 4),
        "snippet": "".join(text for text, _ in hit.snippet),
        "matched": list(hit.matched),
        "added": list(hit.added),
        "parts": hit.parts,
    }


def _int_arg(name: str, default: Optional[int]) -> Optional[int]:
    raw = request.args.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return None


def _safe_back(raw: str) -> str:
    """Keep a return path that points at the search page on this site."""
    raw = (raw or "").strip()
    if not raw.startswith("/") or raw.startswith("//") or "\\" in raw:
        return ""
    if any(ch in raw for ch in ("\n", "\r")):
        return ""
    parts = urlsplit(raw)
    if parts.scheme or parts.netloc or parts.path != "/":
        return ""
    return raw


def _warm_up(engine: SearchEngine) -> None:
    """Build every ranker now so the first query is as fast as the rest."""
    log.info("warming rankers (%d documents)", engine.index.N)
    for model in MODELS:
        engine.ranker(model)
    log.info("rankers ready")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    port = int(os.environ.get("PORT", "5000"))
    # debug stays off: the interactive debugger would execute code for any visitor
    create_app().run(host=os.environ.get("HOST", "127.0.0.1"), port=port, debug=False)

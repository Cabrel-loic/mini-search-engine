"""Interface: every input gives a readable page; markup is always escaped."""

import pytest

from app import create_app


@pytest.fixture(scope="module")
def client(engine):
    return create_app(engine, testing=True).test_client()


def test_home_page_lists_examples(client):
    page = client.get("/")
    assert page.status_code == 200 and b"Try one" in page.data


def test_ranked_query_shows_ten_results_with_titles_and_snippets(client, queries):
    page = client.get("/", query_string={"q": queries[0]["W"]})
    html = page.get_data(as_text=True)
    assert page.status_code == 200
    assert html.count("<li>") >= 10 and "<mark>" in html and "Document " in html


@pytest.mark.parametrize(
    "query, expected",
    [
        ("", "Please type a query"),
        ("   ", "Please type a query"),
        ("zzzzqqqq", "No results"),
        ("the of and", "stop word"),
        ("x" * 600, "too long"),
    ],
)
def test_bad_ranked_queries_give_a_message(client, query, expected):
    page = client.get("/", query_string={"q": query})
    assert page.status_code == 200 and expected in page.get_data(as_text=True)


@pytest.mark.parametrize(
    "query, expected",
    [
        ("(boundary", "parenthesis"),
        ('"boundary layer', "quotation"),
        ("boundary AND", "ends where a word"),
        ("zzzz AND qqqq", "No document matches"),
    ],
)
def test_boolean_errors_give_a_message_not_a_traceback(client, query, expected):
    page = client.get("/", query_string={"q": query, "mode": "boolean"})
    html = page.get_data(as_text=True)
    assert page.status_code == 200 and expected in html and "Traceback" not in html


def test_boolean_and_phrase_results(client):
    html = client.get(
        "/", query_string={"q": '"boundary layer" AND NOT laminar', "mode": "boolean"}
    ).get_data(as_text=True)
    assert "matching document" in html


def test_markup_in_queries_is_escaped(client):
    html = client.get("/", query_string={"q": "<script>alert(1)</script> wing"}).get_data(
        as_text=True
    )
    assert "<script>alert(1)" not in html


def test_unknown_mode_or_model_fall_back_to_defaults(client):
    assert client.get("/", query_string={"q": "wing", "mode": "x", "model": "y"}).status_code == 200


def test_json_api(client):
    data = client.get(
        "/api/search", query_string={"q": "heat transfer", "model": "bm25"}
    ).get_json()
    assert data["total"] >= 10 and len(data["results"]) == 10
    assert data["results"][0]["title"] and "matched" in data["results"][0]
    assert data["page"] == 1 and data["error"] is None
    assert client.get("/api/search", query_string={"q": ""}).status_code == 400


def test_api_rejects_bad_input_and_pages_results(client):
    bad = client.get("/api/search", query_string={"q": "wing", "model": "nope"})
    assert bad.status_code == 400 and bad.get_json()["error"] == "bad_request"
    assert client.get("/api/search", query_string={"q": "the of and"}).status_code == 400
    unknown = client.get("/api/search", query_string={"q": "zzzzqqqq"})
    assert unknown.status_code == 422 and unknown.get_json()["error"] == "unknown_terms"
    page = client.get(
        "/api/search", query_string={"q": "wing", "model": "bm25", "limit": 5, "offset": 5}
    ).get_json()
    assert page["offset"] == 5 and page["limit"] == 5
    assert page["total"] > 5 and page["results"][0]["rank"] == 6
    ignored = client.get(
        "/api/search", query_string={"q": "the AND wing", "mode": "boolean"}
    ).get_json()
    assert ignored["ignored"] == ["the"] and ignored["total"] >= 1


def test_second_page_and_document_keep_the_query(client):
    html = client.get("/", query_string={"q": "wing", "model": "bm25", "page": "2"}).get_data(
        as_text=True
    )
    assert "Page 2 of" in html and "Previous" in html
    doc = client.get(
        "/doc/12", query_string={"q": "heat", "back": "/?q=heat&mode=ranked"}
    ).get_data(as_text=True)
    assert "Back to results" in doc and "Abstract" in doc
    evil = client.get("/doc/12", query_string={"back": "https://evil.example/phish"}).get_data(
        as_text=True
    )
    assert "evil.example" not in evil and "Back to search" in evil


def test_empty_documents_do_not_crash(client):
    assert b"(no title)" in client.get("/doc/471").data
    assert client.get("/doc/995").status_code == 200
    assert client.get("/doc/99999").status_code == 404
    assert client.get("/nope").status_code == 404
    health = client.get("/healthz")
    body = health.get_json()
    assert health.status_code == 200 and body["status"] == "ok" and body["documents"] == 1400
    assert body["vocabulary"] > 1000 and body["index"] == "ready"

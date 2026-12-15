"""Shared fixtures: the collection is read and indexed once per test session."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cranfield  # noqa: E402
from engine import SearchEngine  # noqa: E402
from index import InvertedIndex  # noqa: E402
from textproc import TextPipeline  # noqa: E402


@pytest.fixture(scope="session")
def docs():
    return cranfield.load_documents()


@pytest.fixture(scope="session")
def queries():
    return cranfield.load_queries()


@pytest.fixture(scope="session")
def qrels():
    return cranfield.load_qrels()


@pytest.fixture(scope="session")
def plain_index(docs):
    """Plain pipeline of the guide: lower-case, [a-z0-9]+, no stop words, no stemming."""
    pipeline = TextPipeline(stop=False, stem=False)
    return pipeline, InvertedIndex.build(docs, pipeline)


@pytest.fixture(scope="session")
def stem_index(docs):
    pipeline = TextPipeline(stop=True, stem=True)
    return pipeline, InvertedIndex.build(docs, pipeline)


@pytest.fixture(scope="session")
def engine(docs, tmp_path_factory):
    index_dir = tmp_path_factory.mktemp("index")
    return SearchEngine.from_collection(index_dir=index_dir)

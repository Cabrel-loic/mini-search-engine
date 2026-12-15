"""Central configuration: file locations and default model parameters.

Paths can be overridden with environment variables so the project also runs
from a different data folder without editing the code.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA_DIR = Path(os.environ.get("UBASEARCH_DATA_DIR", ROOT / "data"))
INDEX_DIR = Path(os.environ.get("UBASEARCH_INDEX_DIR", ROOT / "index"))
RESULTS_DIR = Path(os.environ.get("UBASEARCH_RESULTS_DIR", ROOT / "results"))

DOCS_FILE = DATA_DIR / "cran.all.1400"
QUERIES_FILE = DATA_DIR / "cran.qry"
QRELS_FILE = DATA_DIR / "cranqrel"
STOPWORDS_FILE = DATA_DIR / "english_stopwords.txt"

def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return default if raw is None or raw.strip() == "" else float(raw)


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return default if raw is None or raw.strip() == "" else int(raw)


# BM25 parameters (Robertson et al.); the brief and guide use these values.
# Override only for a local trial: UBASEARCH_BM25_K1 / UBASEARCH_BM25_B.
BM25_K1 = _float_env("UBASEARCH_BM25_K1", 1.2)
BM25_B = _float_env("UBASEARCH_BM25_B", 0.75)

# Number of results shown per page in the interface and the CLI.
TOP_K = _int_env("UBASEARCH_TOP_K", 10)
# Upper bound for one page of API results. The collection has 1,400 documents.
MAX_RESULTS = _int_env("UBASEARCH_MAX_RESULTS", 100)

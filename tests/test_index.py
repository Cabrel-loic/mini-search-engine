"""M2: index statistics (guide Table G.2) and lossless save / reload."""

import pytest

from index import FORMAT_VERSION, IndexFormatError, InvertedIndex
from textproc import TextPipeline


@pytest.mark.parametrize(
    "stop, stem, expected",
    [
        (False, False, (7467, 122680, 242776, "of", 1394)),
        (True, False, (7348, 92608, 143833, "flow", 702)),
        (True, True, (4706, 86562, 143833, "flow", 730)),
    ],
)
def test_statistics_match_guide_table(docs, stop, stem, expected):
    stats = InvertedIndex.build(docs, TextPipeline(stop, stem)).stats()
    got = (
        stats["vocabulary"],
        stats["postings"],
        stats["tokens"],
        stats["highest_df_term"],
        stats["highest_df"],
    )
    assert got == expected


def test_average_length(stem_index):
    _, index = stem_index
    assert round(index.avgdl, 1) == 102.7 and index.N == 1400


def test_postings_hold_positions_tf_and_df(plain_index):
    _, index = plain_index
    assert index.tf("layer", 3) == len(index.postings["layer"][3])
    assert index.df("layer") == 397
    assert index.postings["layer"][3] == sorted(index.postings["layer"][3])


@pytest.mark.parametrize("fmt", ["pickle", "json"])
def test_save_reload_is_identical(stem_index, tmp_path, fmt):
    _, index = stem_index
    path = tmp_path / f"i.{'json' if fmt == 'json' else 'pkl'}"
    index.save(path, fmt)
    loaded = InvertedIndex.load(path, fmt, allow_pickle=(fmt == "pickle"))
    assert not path.with_suffix(path.suffix + ".tmp").exists()
    assert loaded.same_content(index)
    assert loaded.config == index.config
    assert loaded.df("layer") == index.df("layer")
    # JSON would turn document numbers into strings; they must be ints again
    assert all(isinstance(d, int) for d in loaded.postings["layer"])


def test_unreadable_or_stale_index_is_rejected(stem_index, tmp_path):
    import json

    _, index = stem_index
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    with pytest.raises(IndexFormatError):
        InvertedIndex.load(bad)
    refused = tmp_path / "refused.pkl"
    refused.write_bytes(b"not an index")
    with pytest.raises(IndexFormatError, match="unpickle"):
        InvertedIndex.load(refused)
    payload = index.to_payload()
    payload["version"] = FORMAT_VERSION + 1
    stale = tmp_path / "stale.json"
    stale.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(IndexFormatError, match="format"):
        InvertedIndex.load(stale)
    broken = tmp_path / "coverage.json"
    broken.write_text(
        json.dumps(
            {
                "version": FORMAT_VERSION,
                "config": {"stop": True, "stem": True},
                "doc_len": {"1": 1},
                "postings": {"term": {"9": [0]}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(IndexFormatError, match="no length"):
        InvertedIndex.load(broken)


def test_empty_index_has_statistics():
    stats = InvertedIndex({}, {}, {"stop": False, "stem": False}).stats()
    assert stats["documents"] == 0
    assert stats["vocabulary"] == 0
    assert stats["highest_df_term"] is None
    assert stats["highest_df"] == 0

"""Build and save the indexes, and print their statistics.

python build_index.py            # stemmed index used by the web app
python build_index.py --all      # also the two other configurations

The interface loads the JSON file. A pickle copy is written beside it so the
two formats can be compared; the application never unpickles it on startup.
"""

from __future__ import annotations

import argparse
import time

import config
import cranfield
from index import InvertedIndex, collection_fingerprint
from textproc import TextPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--all", action="store_true", help="build all three configurations")
    args = parser.parse_args()

    docs = cranfield.load_documents()
    configs = [(True, True)] if not args.all else [(False, False), (True, False), (True, True)]
    for stop, stem in configs:
        pipeline = TextPipeline(stop=stop, stem=stem)
        start = time.perf_counter()
        index = InvertedIndex.build(docs, pipeline)
        index.config["fingerprint"] = collection_fingerprint(stop, stem)
        built = time.perf_counter() - start
        path = config.INDEX_DIR / f"index_{pipeline.name}.json"
        size = index.save(path)
        pickle_path = path.with_suffix(".pkl")
        pickle_size = index.save(pickle_path, "pickle")
        stats = index.stats()
        print(f"[{pipeline.name}] built in {built:.2f} s -> {path.name} ({size / 1e6:.2f} MB)")
        print(f"    pickle copy: {pickle_path.name} ({pickle_size / 1e6:.2f} MB), not loaded by the app")
        print(
            f"    vocabulary {stats['vocabulary']:,} | postings {stats['postings']:,} | "
            f"tokens {stats['tokens']:,} | avg length {stats['avg_length']} | "
            f"highest df {stats['highest_df_term']} ({stats['highest_df']:,})"
        )


if __name__ == "__main__":
    main()

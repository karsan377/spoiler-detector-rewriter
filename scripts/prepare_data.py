"""Build data/processed/ from data/raw/.

Usage (from the repo root):
    python scripts/prepare_data.py [--raw data/raw] [--out data/processed] [--seed 42]

Outputs:
    movies.jsonl            one row per usable movie: cleaned summary, synopsis passages, split
    reviews_<split>.jsonl   sampled reviews per split, already split into sentences
    stats.json              counts, for the paper's data section
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from spoilers.data import (
    SPLITS,
    ReviewCaps,
    SplitSizes,
    assign_splits,
    load_usable_movies,
    movie_records,
    sample_reviews,
    write_jsonl,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/processed"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sentences-per-passage", type=int, default=3)
    args = ap.parse_args()

    movies = load_usable_movies(args.raw / "IMDB_movie_details.json")
    movie_split = assign_splits([m["movie_id"] for m in movies], SplitSizes(), args.seed)
    n_movies = write_jsonl(args.out / "movies.jsonl", movie_records(movies, movie_split, args.sentences_per_passage))
    print(f"movies: {n_movies} usable")

    by_split = sample_reviews(args.raw / "IMDB_reviews.json", movie_split, ReviewCaps(), args.seed)

    stats = {"seed": args.seed, "movies": dict(Counter(movie_split.values())), "reviews": {}}
    for split in SPLITS:
        rows = by_split[split]
        write_jsonl(args.out / f"reviews_{split}.jsonl", rows)
        stats["reviews"][split] = {
            "reviews": len(rows),
            "spoiler_reviews": sum(r["is_spoiler"] for r in rows),
            "sentences": sum(len(r["sentences"]) for r in rows),
        }
        print(f"{split:>9}: {stats['reviews'][split]}")

    (args.out / "stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

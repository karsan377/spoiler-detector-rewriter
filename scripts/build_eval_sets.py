"""Build the evaluation sets from the test and guideline splits.

Usage:
    python scripts/build_eval_sets.py [--annotators josh karthik marcos achintya]

Outputs (all under data/, which is gitignored because it holds review text):
    data/eval_sets/annotation.jsonl  ~60 test reviews for sentence-level human labels:
                                     50 spoiler-flagged, 10 unflagged. The unflagged ones are
                                     the reviews with the most plot overlap, so they test
                                     over-editing on hard cases (plot talk that is not a spoiler).
    data/eval_sets/auto.jsonl        500 other test reviews (250/250) for automatic metrics.
    data/eval_sets/guideline.jsonl   20 guideline-split reviews for prompt and guideline work.
    data/eval_sets/dev.jsonl         200 validation-split reviews (100/100) for prompt tuning metrics.
    data/annotation/sheet_<name>.csv one blank labelling sheet per annotator, one row per sentence.
"""

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from spoilers.data import load_movies, load_reviews, write_jsonl
from spoilers.retrieval import PassageIndex


def length_ok(r, lo, hi):
    return lo <= len(r["sentences"]) <= hi


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--annotation-movies", type=int, default=12)
    ap.add_argument("--annotation-spoiler", type=int, default=50)
    ap.add_argument("--annotation-clean", type=int, default=10)
    ap.add_argument("--auto-per-class", type=int, default=250)
    ap.add_argument("--dev-per-class", type=int, default=100)
    ap.add_argument("--annotators", nargs="*", default=[])
    args = ap.parse_args()
    rng = random.Random(args.seed)

    movies = load_movies(args.processed)
    test = [r for r in load_reviews(args.processed, "test") if length_ok(r, 4, 20)]

    # Annotation set: a few movies, several reviews each, so annotators learn each plot once.
    by_movie = defaultdict(list)
    for r in test:
        by_movie[r["movie_id"]].append(r)
    eligible = sorted(m for m, rs in by_movie.items() if sum(r["is_spoiler"] for r in rs) >= 5)
    chosen_movies = rng.sample(eligible, args.annotation_movies)

    per_movie = -(-args.annotation_spoiler // args.annotation_movies)  # ceil
    spoiler_pool = []
    for m in chosen_movies:
        sp = [r for r in by_movie[m] if r["is_spoiler"]]
        spoiler_pool += rng.sample(sp, min(per_movie, len(sp)))
    spoiler_part = rng.sample(spoiler_pool, args.annotation_spoiler)

    index = PassageIndex({m: movies[m] for m in movies})
    clean = [r for m in chosen_movies for r in by_movie[m] if not r["is_spoiler"]]
    clean.sort(key=lambda r: -float(index.max_scores(r["movie_id"], r["sentences"]).max()))
    clean_part = clean[: args.annotation_clean]

    annotation = sorted(spoiler_part + clean_part, key=lambda r: (r["movie_id"], r["review_id"]))
    used = {r["review_id"] for r in annotation}

    # Automatic set: other test reviews, any test movie, balanced.
    rest = [r for r in load_reviews(args.processed, "test") if r["review_id"] not in used and length_ok(r, 4, 25)]
    auto = []
    for label in (True, False):
        pool = [r for r in rest if r["is_spoiler"] == label]
        auto += rng.sample(pool, args.auto_per_class)
    auto.sort(key=lambda r: (r["movie_id"], r["review_id"]))

    guideline = rng.sample([r for r in load_reviews(args.processed, "guideline") if length_ok(r, 4, 20)], 20)

    # Dev set for prompt tuning: validation-split movies, disjoint from every test movie.
    # Sampled last so adding it left the three sets above unchanged.
    val = [r for r in load_reviews(args.processed, "val") if length_ok(r, 4, 25)]
    dev = []
    for label in (True, False):
        dev += rng.sample([r for r in val if r["is_spoiler"] == label], args.dev_per_class)
    dev.sort(key=lambda r: (r["movie_id"], r["review_id"]))

    sets_dir = args.out / "eval_sets"
    for name, rows in (("annotation", annotation), ("auto", auto), ("guideline", guideline), ("dev", dev)):
        n = write_jsonl(sets_dir / f"{name}.jsonl", rows)
        print(f"{name}: {n} reviews, {sum(r['is_spoiler'] for r in rows)} flagged, "
              f"{sum(len(r['sentences']) for r in rows)} sentences")
    print(f"annotation movies: {', '.join(chosen_movies)}")

    sheet_dir = args.out / "annotation"
    sheet_dir.mkdir(parents=True, exist_ok=True)
    for name in args.annotators:
        path = sheet_dir / f"sheet_{name}.csv"
        if path.exists():
            print(f"exists, not overwriting: {path}")
            continue
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            # is_spoiler is deliberately left out so annotators label blind.
            w.writerow(["review_id", "movie_id", "sentence_idx", "sentence", "spoiler (1/0)", "notes"])
            for r in annotation:
                for i, s in enumerate(r["sentences"]):
                    w.writerow([r["review_id"], r["movie_id"], i, s, "", ""])
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

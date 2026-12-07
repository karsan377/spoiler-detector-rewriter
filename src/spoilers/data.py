"""Load the raw IMDb Spoiler Dataset, split by movie, and sample reviews.

Splits are by movie, never by review, so no movie's reviews or synopsis leak
between training and evaluation:
- guideline: a handful of movies for writing prompts, few-shot demonstrations,
  and annotation guidelines. Never used for evaluation.
- test: movies the human-annotated evaluation set is drawn from.
- val: movies for tuning detector thresholds and retrieval settings.
- train: the rest, for training the detectors.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from spoilers.text import chunk_passages, clean_summary, split_sentences

SPLITS = ("train", "val", "test", "guideline")


@dataclass(frozen=True)
class SplitSizes:
    guideline: int = 5
    test: int = 100
    val: int = 100  # train gets the remaining movies


@dataclass(frozen=True)
class ReviewCaps:
    """Max reviews kept per (movie, is_spoiler) pair, per split.

    Sampling the same number of spoiler and non-spoiler reviews per movie keeps
    the classes balanced and stops a few popular movies from dominating.
    """

    train: int = 30
    val: int = 20
    test: int = 50
    guideline: int = 50

    def for_split(self, split: str) -> int:
        return getattr(self, split)


def iter_jsonl(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def load_usable_movies(details_path: Path) -> list[dict]:
    """Movies with both a non-empty plot summary and a non-empty synopsis."""
    movies = []
    for m in iter_jsonl(details_path):
        summary = clean_summary(m.get("plot_summary", ""))
        synopsis = (m.get("plot_synopsis") or "").strip()
        if summary and synopsis:
            movies.append(
                {
                    "movie_id": m["movie_id"],
                    "summary": summary,
                    "synopsis": synopsis,
                    "genre": m.get("genre", []),
                    "release_date": m.get("release_date"),
                }
            )
    return movies


def assign_splits(movie_ids: list[str], sizes: SplitSizes, seed: int) -> dict[str, str]:
    ids = sorted(movie_ids)
    random.Random(seed).shuffle(ids)
    a = sizes.guideline
    b = a + sizes.test
    c = b + sizes.val
    if c >= len(ids):
        raise ValueError(f"split sizes ({c}) leave no training movies out of {len(ids)}")
    out = {}
    for i, mid in enumerate(ids):
        out[mid] = "guideline" if i < a else "test" if i < b else "val" if i < c else "train"
    return out


def sample_reviews(
    reviews_path: Path,
    movie_split: dict[str, str],
    caps: ReviewCaps,
    seed: int,
) -> dict[str, list[dict]]:
    """Stream the 950 MB review file once, reservoir-sampling per (movie, label).

    Memory stays bounded by the caps, not by the file size.
    """
    rng = random.Random(seed)
    reservoirs: dict[tuple[str, bool], list[tuple[int, dict]]] = defaultdict(list)
    seen: dict[tuple[str, bool], int] = defaultdict(int)

    for line_no, r in enumerate(iter_jsonl(reviews_path)):
        split = movie_split.get(r["movie_id"])
        if split is None:
            continue
        key = (r["movie_id"], bool(r["is_spoiler"]))
        cap = caps.for_split(split)
        seen[key] += 1
        res = reservoirs[key]
        if len(res) < cap:
            res.append((line_no, r))
        else:
            j = rng.randrange(seen[key])
            if j < cap:
                res[j] = (line_no, r)

    by_split: dict[str, list[dict]] = {s: [] for s in SPLITS}
    for (movie_id, _), res in reservoirs.items():
        split = movie_split[movie_id]
        for line_no, r in res:
            sentences = split_sentences(r["review_text"])
            if not sentences:
                continue
            by_split[split].append(
                {
                    "review_id": f"r{line_no}",
                    "movie_id": movie_id,
                    # Pseudonymous IMDb user id. Used only to keep the same reviewer out of
                    # both judge training and evaluation. Never include it in released data.
                    "user_id": r.get("user_id"),
                    "is_spoiler": bool(r["is_spoiler"]),
                    "rating": int(r["rating"]) if str(r.get("rating", "")).isdigit() else None,
                    "review_summary": r.get("review_summary", ""),
                    "sentences": sentences,
                }
            )
    for rows in by_split.values():
        rows.sort(key=lambda row: (row["movie_id"], row["review_id"]))
    return by_split


def movie_records(movies: list[dict], movie_split: dict[str, str], sentences_per_passage: int) -> list[dict]:
    return [
        {
            "movie_id": m["movie_id"],
            "split": movie_split[m["movie_id"]],
            "genre": m["genre"],
            "release_date": m["release_date"],
            "summary": m["summary"],
            "passages": chunk_passages(m["synopsis"], sentences_per_passage),
        }
        for m in movies
    ]


def load_movies(processed_dir: Path) -> dict[str, dict]:
    return {m["movie_id"]: m for m in iter_jsonl(processed_dir / "movies.jsonl")}


def load_reviews(processed_dir: Path, split: str) -> list[dict]:
    return list(iter_jsonl(processed_dir / f"reviews_{split}.jsonl"))

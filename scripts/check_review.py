"""Check a review for spoilers and print a spoiler-free version.

The movie is given by its IMDb id (the tt... part of its imdb.com URL); its plot summary is
the context the detector uses, as in the experiments. The dataset covers 1,339 movies; for
any other movie, pass --summary with a short spoiler-free premise, or use --mode none.

Usage:
    # find a movie id by a word from its plot summary (character, place, ...):
    python scripts/check_review.py --find "Jack Ryan"

    # one review (on a GPU machine; see "Checking a review" in README.md):
    python scripts/check_review.py --movie tt0105112 --text "Great thriller. Ryan kills ..."
    python scripts/check_review.py --movie tt0105112 --file review.txt

    # several reviews without reloading the model: omit --text/--file
    python scripts/check_review.py --movie tt0105112

    # plumbing test on a laptop, no model download:
    python scripts/check_review.py --backend mock --movie tt0105112 --text "He dies in the end. Fun film."

--mode summary (the default) gives the detector the plot premise; retrieval also gives it the
synopsis passages closest to each sentence; none gives it only the review.
"""

import argparse
import json
import pickle
import sys
import textwrap
from pathlib import Path

from spoilers.checker import check_review
from spoilers.data import load_movies
from spoilers.llm import load_chat_model
from spoilers.retrieval import PassageIndex
from spoilers.text import mask_spoiler_warnings

WIDTH = 88


def wrap(text: str, indent: str = "  ") -> str:
    return textwrap.fill(text, WIDTH, initial_indent=indent, subsequent_indent=indent)


def load_judge(path: Path):
    """The independent TF-IDF review judge, if it has been trained (scripts/train_tfidf_judge.py)."""
    if not (path / "model.pkl").exists():
        return None
    with open(path / "model.pkl", "rb") as f:
        judge = pickle.load(f)

    def prob(text: str) -> float:
        X = judge["vectorizer"].transform([mask_spoiler_warnings(text or " ")])
        return float(judge["classifier"].predict_proba(X)[0, 1])

    return prob


def show(result: dict, judge) -> None:
    print()
    if result["has_spoilers"]:
        print(f"SPOILERS: {len(result['spoilers'])} of {len(result['sentences'])} sentences")
    else:
        print(f"NO SPOILERS found in {len(result['sentences'])} sentences")
    for s in result["spoilers"]:
        print(f"\n  sentence {s['sentence_number']}: {s['sentence']}")
        if s["reveals"]:
            print(f"    reveals: {s['reveals']}")
        print(f"    rewrite: {s['rewrite'] if s['rewrite'] else '(deleted)'}")
    if result["has_spoilers"]:
        print("\nSpoiler-free version:")
        print(wrap(result["rewritten_review"]))
    if judge:
        before = judge(" ".join(result["sentences"]))
        after = judge(result["rewritten_review"])
        print(f"\nIndependent judge, spoiler probability: {before:.2f} before, {after:.2f} after "
              f"(TF-IDF classifier, test AUC 0.72: a rough second opinion)")
    print()


def read_review() -> str | None:
    print("Paste the review, then an empty line (empty review to quit):")
    lines = []
    for line in sys.stdin:
        if not line.strip():
            break
        lines.append(line.rstrip("\n"))
    return " ".join(lines).strip() or None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--movie", help="IMDb id, e.g. tt0105112")
    ap.add_argument("--summary", help="spoiler-free premise, for a movie outside the dataset")
    ap.add_argument("--text", help="the review text")
    ap.add_argument("--file", type=Path, help="file containing the review")
    ap.add_argument("--find", help="search plot summaries for this text and list matching movie ids")
    ap.add_argument("--mode", choices=["none", "summary", "retrieval"], default="summary")
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--judge", type=Path, default=Path("outputs/judges/tfidf"))
    ap.add_argument("--backend", choices=["hf", "mock"], default="hf")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = ap.parse_args()

    movies = load_movies(args.processed)
    if args.find:
        hits = [m for m in movies.values() if args.find.lower() in m["summary"].lower()]
        for m in hits[:20]:
            print(f"{m['movie_id']}  {m['release_date'][:4]}  {m['summary'][:100]}...")
        print(f"{len(hits)} match(es)" + (" (first 20 shown)" if len(hits) > 20 else ""))
        return

    if args.movie:
        if args.movie not in movies:
            sys.exit(f"{args.movie} is not in the dataset: pass --summary with a premise, or --mode none")
        movie = movies[args.movie]
    elif args.summary:
        movie = {"summary": args.summary}
    else:
        movie = None
    if args.summary and movie is not None:
        movie = {**movie, "summary": args.summary}
    mode = args.mode
    if movie is None and mode != "none":
        print("No --movie or --summary given: using --mode none (the review alone).", file=sys.stderr)
        mode = "none"
    if mode == "retrieval" and "movie_id" not in (movie or {}):
        sys.exit("--mode retrieval needs --movie from the dataset")
    index = PassageIndex(movies) if mode == "retrieval" else None

    model = load_chat_model(args.backend, args.model, batch_size=8, device=args.device)
    judge = load_judge(args.judge)

    def run(text: str) -> None:
        result = check_review(model, text, mode, movie, index)
        if args.json:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            show(result, judge)

    if args.text or args.file:
        run(args.text or args.file.read_text())
        return
    while (text := read_review()) is not None:
        run(text)


if __name__ == "__main__":
    main()

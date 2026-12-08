"""Make a sheet for a person to check Claude's sentence labels on a sample of reviews.

Usage:
    python scripts/make_label_check.py [--n-spoiler 6] [--n-clean 4] [--seed 7]

Samples reviews from the 200 labelled test reviews (some with at least one Claude-labelled
spoiler, some with none; 4-15 sentences each) and writes:
  - data/annotation/label_check.csv: one row per sentence with Claude's label and an empty
    "your label (1/0)" column. For an unbiased agreement number, hide the "claude label" column
    and label first, then compare; `python scripts/score_label_check.py` reports agreement.
  - results/label_check.md: the same sample, easy to read, spoiler sentences in bold.
"""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path


# The IMDb Spoiler Dataset has no title field. Titles for movies that can land in the sample were
# added by hand from the IMDb id (and checked against the dataset's release dates); others show the id.
TITLES = {
    "tt0041959": "The Third Man (1949)",
    "tt0103776": "Batman Returns (1992)",
    "tt0107362": "Last Action Hero (1993)",
    "tt0362227": "The Terminal (2004)",
    "tt0945513": "Source Code (2011)",
    "tt1148204": "Orphan (2009)",
    "tt1267297": "Hercules (2014)",
    "tt1496422": "The Paperboy (2012)",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-spoiler", type=int, default=6)
    ap.add_argument("--n-clean", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--resample", action="store_true",
                    help="draw a new sample even if label_check.csv exists (discards labels typed into it)")
    args = ap.parse_args()

    movies = {m["movie_id"]: m for m in map(json.loads, open("data/processed/movies.jsonl"))}
    reviews = defaultdict(list)
    for f in sorted(Path("data/annotation").glob("labels_claude*.csv")):
        for r in csv.DictReader(open(f)):
            reviews[r["review_id"]].append(r)
    out = Path("data/annotation/label_check.csv")
    kept = {}  # (review_id, sentence_idx) -> a label someone already typed
    if out.exists() and not args.resample:
        # Keep the existing sample and any labels already entered; only refresh the other columns.
        old = list(csv.DictReader(open(out)))
        pick = list(dict.fromkeys(r["review_id"] for r in old))
        kept = {(r["review_id"], r["sentence_idx"]): r["your label (1/0)"] for r in old if r["your label (1/0)"].strip()}
    else:
        ok = {k: v for k, v in reviews.items() if 4 <= len(v) <= 15}
        spoil = sorted(k for k, v in ok.items() if any(r["spoiler (1/0)"] == "1" for r in v))
        clean = sorted(k for k in ok if k not in spoil)
        rng = random.Random(args.seed)
        pick = rng.sample(spoil, args.n_spoiler) + rng.sample(clean, args.n_clean)
        rng.shuffle(pick)

    rows, md = [], ["# Check Claude's sentence labels", "",
                    f"{len(pick)} reviews sampled from the 200 labelled test reviews (`scripts/make_label_check.py`, seed {args.seed}). "
                    "**Bold** = Claude labelled it a spoiler. Mark disagreements in `data/annotation/label_check.csv`.", ""]
    for rid in pick:
        sents = sorted(reviews[rid], key=lambda r: int(r["sentence_idx"]))
        m = movies[sents[0]["movie_id"]]
        title = TITLES.get(m["movie_id"], m["movie_id"])
        md += [f"## {title} ({rid})", "", f"*Premise:* {m['summary']}", ""]
        for r in sents:
            s = r["sentence"].replace("|", "\\|")
            md.append(f"{int(r['sentence_idx'])}. " + (f"**{s}**" if r["spoiler (1/0)"] == "1" else s))
            rows.append([rid, m["movie_id"], title, m["summary"], r["sentence_idx"], r["sentence"],
                         kept.get((rid, r["sentence_idx"]), ""), r["spoiler (1/0)"]])
        md.append("")
    with open("data/annotation/label_check.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["review_id", "movie_id", "movie", "premise", "sentence_idx", "sentence", "your label (1/0)", "claude label"])
        w.writerows(rows)
    Path("results/label_check.md").write_text("\n".join(md))
    n1 = sum(r[-1] == "1" for r in rows)
    print(f"{len(pick)} reviews, {len(rows)} sentences, {n1} labelled spoilers")


if __name__ == "__main__":
    main()

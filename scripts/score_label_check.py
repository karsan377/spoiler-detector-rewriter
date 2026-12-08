"""Agreement between a person's labels and Claude's on data/annotation/label_check.csv.

Usage:
    python scripts/score_label_check.py [data/annotation/label_check.csv]

Prints Cohen's kappa, raw agreement, and every sentence where the two disagree.
"""

import csv
import sys

from sklearn.metrics import cohen_kappa_score

path = sys.argv[1] if len(sys.argv) > 1 else "data/annotation/label_check.csv"
rows = [r for r in csv.DictReader(open(path)) if r["your label (1/0)"].strip() in ("0", "1")]
if not rows:
    raise SystemExit("no rows labelled yet: fill the 'your label (1/0)' column")
you = [int(r["your label (1/0)"]) for r in rows]
claude = [int(r["claude label"]) for r in rows]
print(f"{len(rows)} sentences labelled; you: {sum(you)} spoilers, Claude: {sum(claude)}")
print(f"raw agreement {sum(a == b for a, b in zip(you, claude)) / len(rows):.3f}, Cohen's kappa {cohen_kappa_score(you, claude):.3f}")
for r, a, b in zip(rows, you, claude):
    if a != b:
        print(f"  {r['review_id']} #{r['sentence_idx']} you={a} claude={b}: {r['sentence'][:120]}")

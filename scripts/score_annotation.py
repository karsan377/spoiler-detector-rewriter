"""Score the detector against sentence labels, and measure agreement between label sets.

Usage:
    python scripts/score_annotation.py [--runs qwen7b final] [--boot 2000]

Label files in data/annotation/:
  - sheet_<name>.csv: human annotators, annotation set (60 reviews). Counts once every row is 0 or 1.
  - labels_claude.csv: labels written by Claude (an LLM, not a person), annotation set.
  - labels_claude_auto.csv: Claude's labels for 140 extra test reviews drawn from the auto set
    (70 IMDb-spoiler, 70 not; seed 42).

Reference labels for the annotation set: the majority vote of the completed human sheets (ties
count as spoiler), or Claude's labels if no human sheet is complete. The 140 extra reviews only
have Claude's labels. Every output says which was used.

Two review sets are scored:
  - "all 200": the annotation set (detections from runs/<run>/annotation) plus the 140 extra
    reviews (detections from runs/<run>/auto). This is the headline number.
  - "annotation 60": the annotation set alone, also used for the retriever ablation
    (outputs/runs/ablation/<retriever>_k<k>, which only ran on the annotation set).

Precision, recall and F1 come with 95% bootstrap intervals that resample whole reviews.

Writes results/tables/annotation_agreement.csv, results/tables/annotation_detection.csv and
results/annotation.md.
"""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score, matthews_corrcoef

MODES = ("none", "summary", "retrieval")
MODE_CONDITIONS = {"none": "deletion, review-only", "summary": "summary", "retrieval": "retrieval"}


def read_labels(path: Path) -> dict[tuple[str, int], int] | None:
    labels = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        v = r["spoiler (1/0)"].strip()
        if v not in ("0", "1"):
            return None
        labels[(r["review_id"], int(r["sentence_idx"]))] = int(v)
    return labels


def read_flags(path: Path) -> set[tuple[str, int]] | None:
    if not path.exists():
        return None
    flagged = set()
    for d in map(json.loads, open(path)):
        flagged |= {(d["review_id"], i) for i in d["flags"]}
    return flagged


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def score(reference, flagged, n_boot, seed=0):
    """Point estimates and review-level bootstrap 95% intervals for P/R/F1."""
    keys = sorted(reference)
    y = np.array([reference[k] for k in keys])
    p = np.array([int(k in flagged) for k in keys])
    reviews = sorted({k[0] for k in keys})
    idx = {r: i for i, r in enumerate(reviews)}
    rev = np.array([idx[k[0]] for k in keys])
    # per-review counts, so a bootstrap sample is a weighted sum
    tp = np.bincount(rev, (y == 1) & (p == 1), len(reviews))
    fp = np.bincount(rev, (y == 0) & (p == 1), len(reviews))
    fn = np.bincount(rev, (y == 1) & (p == 0), len(reviews))
    point = prf(tp.sum(), fp.sum(), fn.sum())
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(reviews), len(reviews)), minlength=len(reviews))
        boots.append(prf(w @ tp, w @ fp, w @ fn))
    lo, hi = np.percentile(np.array(boots), [2.5, 97.5], axis=0)
    return {"reviews": len(reviews), "sentences": len(keys), "flagged": int(p.sum()),
            "point": point, "lo": lo, "hi": hi, "mcc": matthews_corrcoef(y, p)}


def paired_f1_diff(reference, flags_a, flags_b, n_boot, seed=0):
    """F1(b) - F1(a) with a paired review-level bootstrap: point, 2.5%, 97.5%, share > 0."""
    keys = sorted(reference)
    reviews = sorted({k[0] for k in keys})
    idx = {r: i for i, r in enumerate(reviews)}
    rev = np.array([idx[k[0]] for k in keys])
    y = np.array([reference[k] for k in keys])
    counts = []
    for fl in (flags_a, flags_b):
        p = np.array([int(k in fl) for k in keys])
        counts.append([np.bincount(rev, m, len(reviews)) for m in ((y == 1) & (p == 1), (y == 0) & (p == 1), (y == 1) & (p == 0))])
    f1 = lambda c, w: prf(*(w @ x for x in c))[2]
    ones = np.ones(len(reviews))
    point = f1(counts[1], ones) - f1(counts[0], ones)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(reviews), len(reviews)), minlength=len(reviews))
        diffs.append(f1(counts[1], w) - f1(counts[0], w))
    diffs = np.array(diffs)
    return point, *np.percentile(diffs, [2.5, 97.5]), float((diffs > 0).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotation", type=Path, default=Path("data/annotation"))
    ap.add_argument("--runs-dir", type=Path, default=Path("outputs/runs"))
    ap.add_argument("--runs", nargs="+", default=["qwen7b", "final"])
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    sheets = {}
    for path in sorted(args.annotation.glob("*.csv")):
        if path.stem in ("labels_claude_auto", "label_check"):
            continue
        name = "claude" if path.stem == "labels_claude" else path.stem.removeprefix("sheet_")
        labels = read_labels(path)
        if labels is None:
            print(f"skipping {path.name}: not every row is labelled")
        else:
            sheets[name] = labels
    humans = [n for n in sheets if n != "claude"]
    if humans:
        keys = sorted(sheets[humans[0]])
        ref_ann = {k: int(2 * sum(sheets[h][k] for h in humans) >= len(humans)) for k in keys}
        source = f"annotation set: majority vote of human annotators ({', '.join(humans)})"
    elif "claude" in sheets:
        ref_ann = sheets["claude"]
        source = "annotation set: Claude (LLM) labels, not human annotation"
    else:
        raise SystemExit("no completed label files in " + str(args.annotation))
    auto_path = args.annotation / "labels_claude_auto.csv"
    ref_auto = read_labels(auto_path) if auto_path.exists() else None
    if ref_auto:
        source += "; 140 extra test reviews: Claude (LLM) labels"
    ref_all = {**ref_ann, **(ref_auto or {})}
    n_rev = lambda ref: len({k[0] for k in ref})
    print(f"reference: {source}")
    print(f"  annotation: {sum(ref_ann.values())} spoilers / {len(ref_ann)} sentences / {n_rev(ref_ann)} reviews")
    if ref_auto:
        print(f"  all: {sum(ref_all.values())} spoilers / {len(ref_all)} sentences / {n_rev(ref_all)} reviews")

    (args.out / "tables").mkdir(parents=True, exist_ok=True)
    md = ["# Detection against sentence labels", "",
          f"Generated by `scripts/score_annotation.py`. **Reference labels: {source}.**", ""]
    md += ["| review set | reviews | sentences | spoiler sentences |", "|---|---|---|---|",
           f"| annotation 60 | {n_rev(ref_ann)} | {len(ref_ann)} | {sum(ref_ann.values())} |"]
    if ref_auto:
        md += [f"| extra 140 (from auto) | {n_rev(ref_auto)} | {len(ref_auto)} | {sum(ref_auto.values())} |",
               f"| all 200 | {n_rev(ref_all)} | {len(ref_all)} | {sum(ref_all.values())} |"]
    md.append("")

    # Agreement between every pair of label sets (annotation set only: that is where human sheets live).
    keys = sorted(ref_ann)
    agreement = [[a, b, f"{cohen_kappa_score([sheets[a][k] for k in keys], [sheets[b][k] for k in keys]):.3f}"]
                 for a, b in itertools.combinations(sheets, 2)]
    with open(args.out / "tables" / "annotation_agreement.csv", "w", newline="") as f:
        csv.writer(f).writerows([["annotator A", "annotator B", "Cohen's kappa"], *agreement])
    md += ["## Agreement", "", "`tables/annotation_agreement.csv`.", ""]
    if agreement:
        md += ["| annotator A | annotator B | Cohen's kappa |", "|---|---|---|", *[f"| {a} | {b} | {k} |" for a, b, k in agreement]]
    else:
        md.append("Only one completed label set, so no agreement can be computed yet.")
    md.append("")

    # Detection quality per run, review set and context mode.
    jobs = []  # (run label, review set, mode, reference, flags)
    for run in args.runs:
        for mode in MODES:
            ann = read_flags(args.runs_dir / run / "annotation" / f"detect_{mode}.jsonl")
            auto = read_flags(args.runs_dir / run / "auto" / f"detect_{mode}.jsonl")
            if ann is None:
                continue
            if ref_auto and auto is not None:
                jobs.append((run, "all 200", mode, ref_all, ann | auto))
            jobs.append((run, "annotation 60", mode, ref_ann, ann))
    for d in sorted((args.runs_dir / "ablation").glob("*_k*")):
        for mode in MODES:
            fl = read_flags(d / f"detect_{mode}.jsonl")
            if fl is not None:
                jobs.append((f"ablation: {d.name}", "annotation 60", mode, ref_ann, fl))

    rows = []
    for run, rset, mode, ref, fl in jobs:
        s = score(ref, fl, args.boot)
        (p, r, f), lo, hi = s["point"], s["lo"], s["hi"]
        rows.append([run, rset, mode, MODE_CONDITIONS[mode], s["reviews"], s["flagged"],
                     f"{p:.3f}", f"{lo[0]:.3f}", f"{hi[0]:.3f}",
                     f"{r:.3f}", f"{lo[1]:.3f}", f"{hi[1]:.3f}",
                     f"{f:.3f}", f"{lo[2]:.3f}", f"{hi[2]:.3f}", f"{s['mcc']:.3f}"])
    header = ["run", "review set", "detection mode", "used by conditions", "reviews", "sentences flagged",
              "precision", "precision lo", "precision hi", "recall", "recall lo", "recall hi",
              "F1", "F1 lo", "F1 hi", "MCC"]
    with open(args.out / "tables" / "annotation_detection.csv", "w", newline="") as f:
        csv.writer(f).writerows([header, *rows])

    ci = lambda r, i: f"{r[i]} [{r[i + 1]}, {r[i + 2]}]"
    short = ["run", "review set", "detection mode", "used by conditions", "sentences flagged",
             "precision [95% CI]", "recall [95% CI]", "F1 [95% CI]", "MCC"]
    md += ["## Sentence-level detection", "",
           "`tables/annotation_detection.csv`. Run `qwen7b` = original v0 prompts; `final` = tuned prompts; "
           "`ablation: <retriever>_k<k>` = final prompts, retrieval context only, TF-IDF or dense (bge-small) retrieval "
           "of the top k passages per sentence (the `final` run is TF-IDF, k=1); the ablation ran on the annotation set only. "
           f"Brackets are 95% bootstrap intervals ({args.boot} resamples of whole reviews). "
           "Recall is also the share of labelled spoilers the rewriter got to edit; a missed sentence stays in the review.", "",
           "| " + " | ".join(short) + " |", "|" + "---|" * len(short),
           *[f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[5]} | {ci(r, 6)} | {ci(r, 9)} | {ci(r, 12)} | {r[15]} |" for r in rows], ""]
    # Paired bootstrap of the F1 change between the first two runs (same resampled reviews for both).
    if len(args.runs) >= 2:
        a, b = args.runs[:2]
        drows = []
        for rset in ("all 200", "annotation 60"):
            for mode in MODES:
                ja = next((j for j in jobs if j[:3] == (a, rset, mode)), None)
                jb = next((j for j in jobs if j[:3] == (b, rset, mode)), None)
                if not (ja and jb):
                    continue
                d = paired_f1_diff(ja[3], ja[4], jb[4], args.boot)
                drows.append([f"{b} - {a}", rset, mode, *(f"{x:.3f}" for x in d)])
        dheader = ["comparison", "review set", "detection mode", "F1 change", "lo", "hi", "share of resamples > 0"]
        with open(args.out / "tables" / "annotation_f1_change.csv", "w", newline="") as f:
            csv.writer(f).writerows([dheader, *drows])
        md += ["## F1 change between prompt versions", "",
               f"`tables/annotation_f1_change.csv`. Paired bootstrap: each resample draws the same reviews for both runs "
               f"({args.boot} resamples).", "",
               "| comparison | review set | detection mode | F1 change [95% CI] | share of resamples > 0 |", "|---|---|---|---|---|",
               *[f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} [{r[4]}, {r[5]}] | {r[6]} |" for r in drows], ""]
        for r in drows:
            print("  ".join(r))
    (args.out / "annotation.md").write_text("\n".join(md))
    for r in rows:
        print(f"{r[0]:22} {r[1]:14} {r[2]:9} flagged={r[5]:4}  P={ci(r, 6)}  R={ci(r, 9)}  F1={ci(r, 12)}")


if __name__ == "__main__":
    main()

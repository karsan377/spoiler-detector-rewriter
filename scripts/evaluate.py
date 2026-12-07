"""CPU metrics for a pipeline run (section 5 of DESIGN.md).

Usage:
    python scripts/evaluate.py --run outputs/runs/qwen7b [--judge outputs/judges/tfidf]

For each condition:
- judge_flag_rate: share of reviews the independent TF-IDF judge flags, before and
  after editing. Lower after is better.
- judge_prob_drop: mean drop in the judge's spoiler probability.
- edit_rate_flagged / edit_rate_clean: share of spoiler-labelled and clean reviews
  that were edited at all. Edits to clean reviews are over-editing.
- sentences_kept / words_kept: how much of the review survives.
- detection_parse_failures: detector outputs that could not be parsed.
Each mean has a bootstrap 95% CI over reviews (Section 5.4).

Model-based metrics (sentiment, BERTScore, perplexity) need a GPU and are not here.
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from spoilers.data import iter_jsonl
from spoilers.pipeline import CONDITIONS, DETECTION_MODE
from spoilers.text import mask_spoiler_warnings


def bootstrap_ci(values, n_boot=2000, seed=0):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return [float("nan")] * 3
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return [float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--judge", type=Path, default=Path("outputs/judges/tfidf"))
    args = ap.parse_args()

    with open(args.judge / "model.pkl", "rb") as f:
        judge = pickle.load(f)

    def judge_probs(texts):
        X = judge["vectorizer"].transform([mask_spoiler_warnings(t) for t in texts])
        return judge["classifier"].predict_proba(X)[:, 1]

    report = {}
    for condition in CONDITIONS:
        path = args.run / f"output_{condition}.jsonl"
        if not path.exists():
            continue
        rows = list(iter_jsonl(path))
        before = judge_probs([" ".join(r["original_sentences"]) for r in rows])
        after = judge_probs([" ".join(r["output_sentences"]) or " " for r in rows])
        thr = judge["threshold"]
        flagged = np.array([r["is_spoiler"] for r in rows])
        edited = np.array([bool(r["edits"]) for r in rows])
        words = lambda ss: sum(len(s.split()) for s in ss)
        detections = list(iter_jsonl(args.run / f"detect_{DETECTION_MODE[condition]}.jsonl"))
        report[condition] = {
            "n_reviews": len(rows),
            "judge_flag_rate_before": bootstrap_ci(before >= thr),
            "judge_flag_rate_after": bootstrap_ci(after >= thr),
            "judge_prob_drop": bootstrap_ci(before - after),
            "edit_rate_flagged": bootstrap_ci(edited[flagged]),
            "edit_rate_clean": bootstrap_ci(edited[~flagged]),
            "sentences_kept": bootstrap_ci([len(r["output_sentences"]) / len(r["original_sentences"]) for r in rows]),
            "words_kept": bootstrap_ci([words(r["output_sentences"]) / max(1, words(r["original_sentences"])) for r in rows]),
            "detection_parse_failures": sum(d["parse_failed"] for d in detections),
        }

    (args.run / "metrics_cpu.json").write_text(json.dumps(report, indent=2))
    cols = ["judge_flag_rate_after", "judge_prob_drop", "edit_rate_flagged", "edit_rate_clean", "words_kept"]
    print(f"{'condition':<12}" + "".join(f"{c:>26}" for c in cols))
    for condition, m in report.items():
        cells = "".join(f"{m[c][0]:>9.3f} [{m[c][1]:.3f},{m[c][2]:.3f}]" for c in cols)
        print(f"{condition:<12}{cells}")


if __name__ == "__main__":
    main()

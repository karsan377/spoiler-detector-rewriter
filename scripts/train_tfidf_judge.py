"""Train the review-level TF-IDF + logistic regression spoiler judge (Lecture 4).

This is the cheap independent judge: it scores whole reviews (original or
rewritten) for spoiler probability. It is a different model family from the
LLM that detects and rewrites, so the rewriter is not graded by its own judge.

Usage:
    python scripts/train_tfidf_judge.py [--processed data/processed] [--out outputs/judges/tfidf]
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score

from spoilers.data import load_reviews
from spoilers.text import mask_spoiler_warnings


def texts_labels(rows):
    texts = [mask_spoiler_warnings(" ".join(r["sentences"])) for r in rows]
    return texts, np.array([r["is_spoiler"] for r in rows], dtype=int)


def exclude_eval_users(train, eval_rows):
    """Drop training reviews by anyone who also wrote a val/test review.

    Prolific reviewers have signature formats ("Dir:", "Score: 10"), so without
    this the judge partly learns who wrote a review rather than what it reveals.
    """
    eval_users = {r["user_id"] for r in eval_rows}
    kept = [r for r in train if r["user_id"] not in eval_users]
    print(f"judge training: kept {len(kept)} of {len(train)} reviews after removing val/test users")
    return kept


def metrics(y, p, threshold):
    yhat = (p >= threshold).astype(int)
    return {
        "threshold": threshold,
        "auc": roc_auc_score(y, p),
        "precision": precision_score(y, yhat),
        "recall": recall_score(y, yhat),
        "f1": f1_score(y, yhat),
        "mcc": matthews_corrcoef(y, yhat),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("outputs/judges/tfidf"))
    ap.add_argument("--C", type=float, default=4.0)
    args = ap.parse_args()

    train, val, test = (load_reviews(args.processed, s) for s in ("train", "val", "test"))
    train = exclude_eval_users(train, val + test)
    xtr, ytr = texts_labels(train)
    xva, yva = texts_labels(val)
    xte, yte = texts_labels(test)

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=300_000, sublinear_tf=True)
    Xtr = vec.fit_transform(xtr)
    clf = LogisticRegression(C=args.C, max_iter=2000)
    clf.fit(Xtr, ytr)

    pva = clf.predict_proba(vec.transform(xva))[:, 1]
    # Pick the threshold on val that maximises F1; report test at that threshold.
    grid = np.linspace(0.05, 0.95, 91)
    best = max(grid, key=lambda t: f1_score(yva, (pva >= t).astype(int)))
    pte = clf.predict_proba(vec.transform(xte))[:, 1]
    report = {"val": metrics(yva, pva, float(best)), "test": metrics(yte, pte, float(best))}

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "model.pkl", "wb") as f:
        pickle.dump({"vectorizer": vec, "classifier": clf, "threshold": float(best)}, f)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2))

    terms = np.array(vec.get_feature_names_out())
    order = np.argsort(clf.coef_[0])
    print("top spoiler n-grams:", ", ".join(terms[order[-25:]][::-1]))
    print("top non-spoiler n-grams:", ", ".join(terms[order[:15]]))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

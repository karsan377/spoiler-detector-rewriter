"""Model-based quality metrics for a pipeline run (DESIGN.md sections 5.2-5.3).

Usage:
    python scripts/quality_metrics.py --run outputs/runs/final/auto [--run ...]

Computed on the reviews each condition actually edited (unedited reviews are identical to the
original and would only dilute the averages). For each condition:
- sentiment: P(positive) from a DistilBERT SST-2 classifier on the original and edited review;
  mean absolute change and the share whose label (positive/negative) is unchanged.
- bertscore_f1: BERTScore F1 between original and edited review (roberta-large, rescaled with
  the baseline, so 0 is roughly unrelated text and 1 is identical).
- perplexity: GPT-2 perplexity of the edited review relative to the original (ratio of the two;
  above 1 = less fluent). Reported as the median ratio and the share of reviews that got worse.
- sentence_perplexity: the same ratio for each rewritten sentence against its original sentence
  (rewriting conditions only; deleted sentences have no rewrite). This isolates the grammar cost
  of the rewriter from the rest of the review.
Bootstrap 95% CIs over reviews (or sentences). Writes metrics_quality.json next to the run.
Needs torch, transformers and bert-score; runs on a laptop (CPU or Apple MPS) in minutes.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from spoilers.data import iter_jsonl

CONDITIONS = ("deletion", "review_only", "summary", "retrieval")


def bootstrap(values, stat=np.mean, n_boot=2000, seed=0):
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return [float("nan")] * 3
    rng = np.random.default_rng(seed)
    boots = [stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n_boot)]
    return [float(stat(v)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


class Scorers:
    def __init__(self, device: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

        self.torch, self.device = torch, device
        name = "distilbert-base-uncased-finetuned-sst-2-english"
        self.sent_tok = AutoTokenizer.from_pretrained(name)
        self.sent_model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
        self.lm_tok = AutoTokenizer.from_pretrained("gpt2")
        self.lm = AutoModelForCausalLM.from_pretrained("gpt2").to(device).eval()
        self.cache_sent, self.cache_ppl = {}, {}

    def positive(self, texts: list[str]) -> list[float]:
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache_sent]
        for i in range(0, len(todo), 32):
            batch = todo[i : i + 32]
            enc = self.sent_tok(batch, truncation=True, max_length=512, padding=True, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                p = self.torch.softmax(self.sent_model(**enc).logits, -1)[:, 1].cpu().tolist()
            self.cache_sent.update(zip(batch, p))
        return [self.cache_sent[t] for t in texts]

    def perplexity(self, texts: list[str]) -> list[float]:
        for t in dict.fromkeys(texts):
            if t in self.cache_ppl:
                continue
            ids = self.lm_tok(t, return_tensors="pt", truncation=True, max_length=1024).input_ids.to(self.device)
            if ids.shape[1] < 2:
                self.cache_ppl[t] = float("nan")
                continue
            with self.torch.no_grad():
                loss = self.lm(ids, labels=ids).loss.item()
            self.cache_ppl[t] = math.exp(loss)
        return [self.cache_ppl[t] for t in texts]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, nargs="+", required=True)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    import torch
    from bert_score import BERTScorer

    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    scorers = Scorers(device)
    bs = BERTScorer(model_type="roberta-large", lang="en", rescale_with_baseline=True, device=device, batch_size=16)

    for run in args.run:
        report = {}
        for condition in CONDITIONS:
            path = run / f"output_{condition}.jsonl"
            if not path.exists():
                continue
            rows = [r for r in iter_jsonl(path) if any(e["rewrite"] != e["original"] for e in r["edits"])]
            orig = [" ".join(r["original_sentences"]) for r in rows]
            new = [" ".join(r["output_sentences"]) or "." for r in rows]
            p0, p1 = np.array(scorers.positive(orig)), np.array(scorers.positive(new))
            _, _, f1 = bs.score(new, orig)
            ppl0, ppl1 = np.array(scorers.perplexity(orig)), np.array(scorers.perplexity(new))
            ratio = ppl1 / ppl0
            ratio = ratio[np.isfinite(ratio)]
            m = {
                "n_edited_reviews": len(rows),
                "sentiment_abs_change": bootstrap(np.abs(p1 - p0)),
                "sentiment_label_kept": bootstrap((p0 >= 0.5) == (p1 >= 0.5)),
                "bertscore_f1": bootstrap(f1.numpy()),
                "perplexity_ratio_median": bootstrap(ratio, stat=np.median),
                "perplexity_worse_share": bootstrap(ratio > 1),
            }
            if condition != "deletion":
                pairs = [(e["original"], e["rewrite"]) for r in rows for e in r["edits"]
                         if e["rewrite"] and e["rewrite"] != e["original"]]
                s0 = np.array(scorers.perplexity([a for a, _ in pairs]))
                s1 = np.array(scorers.perplexity([b for _, b in pairs]))
                sr = s1 / s0
                sr = sr[np.isfinite(sr)]
                m["n_rewritten_sentences"] = len(pairs)
                m["sentence_perplexity_ratio_median"] = bootstrap(sr, stat=np.median)
                m["sentence_perplexity_worse_share"] = bootstrap(sr > 1)
            report[condition] = m
            print(f"{run} {condition}: n={len(rows)} sentiment |d|={m['sentiment_abs_change'][0]:.3f} "
                  f"kept={m['sentiment_label_kept'][0]:.3f} bertscore={m['bertscore_f1'][0]:.3f} "
                  f"ppl ratio={m['perplexity_ratio_median'][0]:.3f}"
                  + (f" sent ppl ratio={m['sentence_perplexity_ratio_median'][0]:.3f}" if "n_rewritten_sentences" in m else ""))
        (run / "metrics_quality.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

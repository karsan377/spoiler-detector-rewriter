"""Run detection and rewriting for the experimental conditions.

Usage:
    # laptop plumbing test, no model download:
    python scripts/run_pipeline.py --input data/eval_sets/auto.jsonl --backend mock --limit 20 --out outputs/runs/mock

    # cluster (see k8s/pipeline-job.yaml):
    python scripts/run_pipeline.py --input data/eval_sets/auto.jsonl --backend hf \
        --model Qwen/Qwen2.5-7B-Instruct --out /work/outputs/runs/qwen7b

Re-running with the same --out resumes: finished reviews are skipped.
"""

import argparse
import json
import time
from pathlib import Path

from spoilers.data import iter_jsonl, load_movies
from spoilers.llm import load_chat_model
from spoilers.pipeline import CONDITIONS, PipelineConfig, run_all


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True, help="JSONL of reviews (from scripts/build_eval_sets.py)")
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--backend", choices=["hf", "mock"], default="hf")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="auto", help="auto picks cuda, then Apple mps, then cpu")
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    ap.add_argument("--top-k", type=int, default=1)
    ap.add_argument("--max-passages", type=int, default=8)
    ap.add_argument("--retriever", choices=["tfidf", "dense"], default="tfidf", help="passage retriever for the retrieval condition")
    ap.add_argument("--limit", type=int, default=None, help="only the first N reviews (smoke tests)")
    ap.add_argument("--detect-only", action="store_true", help="run detection for the conditions' modes, skip rewriting")
    args = ap.parse_args()

    reviews = list(iter_jsonl(args.input))[: args.limit]
    movies = load_movies(args.processed)
    cfg = PipelineConfig(top_k=args.top_k, max_passages=args.max_passages, retriever=args.retriever)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "run_config.json").write_text(
        json.dumps({**vars(args), "input": str(args.input), "processed": str(args.processed), "out": str(args.out),
                    "pipeline": cfg.__dict__}, indent=2)
    )
    model = load_chat_model(args.backend, args.model, args.batch_size, args.device)
    t0 = time.time()
    run_all(model, reviews, movies, args.out, args.conditions, cfg, detect_only=args.detect_only)
    print(f"done in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()

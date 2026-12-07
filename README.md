# Spoiler Detector-Rewriter

Remove spoilers from IMDb reviews by rewriting the spoiling sentences instead of hiding the whole review, using the movie's plot summary and synopsis as context. Final project for LIGN 167. See [PROPOSAL.md](PROPOSAL.md) for the proposal and [DESIGN.md](DESIGN.md) for the current design and findings.

## Layout

| Path | What it is |
|---|---|
| `src/spoilers/text.py` | cleaning, sentence splitting, synopsis passages, spoiler-warning masking |
| `src/spoilers/data.py` | movie-level splits, review sampling |
| `src/spoilers/retrieval.py` | TF-IDF passage retrieval |
| `src/spoilers/prompts.py` | detection and rewrite prompts, output parsing |
| `src/spoilers/llm.py` | Hugging Face chat model backend, and a mock backend for laptops |
| `src/spoilers/pipeline.py` | the four conditions: deletion, review-only, summary, retrieval |
| `scripts/` | entry points, in run order below |
| `k8s/` | Nautilus (NRP) jobs |
| `tests/` | `pytest` |

`data/` and `outputs/` are gitignored: they hold IMDb review text and model outputs.

## Laptop setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest

python scripts/download_data.py      # Kaggle dataset -> data/raw (no Kaggle login needed)
python scripts/prepare_data.py       # -> data/processed (about 20 s)
python scripts/build_eval_sets.py --annotators josh karthik marcos achintya
python scripts/train_tfidf_judge.py  # -> outputs/judges/tfidf (about 40 s)

# Pipeline plumbing test without a GPU:
python scripts/run_pipeline.py --input data/eval_sets/auto.jsonl --backend mock --limit 20 --out outputs/runs/mock
python scripts/evaluate.py --run outputs/runs/mock
```

All splits and samples are seeded (42), so every machine builds identical sets.

## Who needs a GPU?

Only the LLM step (`scripts/run_pipeline.py --backend hf`). Everything else (data prep, eval sets, annotation sheets, the judge, evaluation) runs on any laptop CPU in under a minute each.

| Where | Model | Good for |
|---|---|---|
| Laptop, mock backend | none | testing code changes |
| Laptop, CPU or Apple Silicon GPU (MPS) | `Qwen/Qwen2.5-0.5B-Instruct` or `-1.5B-Instruct` | trying prompt changes on a few reviews |
| DataHub GPU | 3B if the GPU has ~12 GB (check `nvidia-smi`), 7B if it has 24 GB+ | larger prompt experiments |
| Nautilus (NRP) | `Qwen/Qwen2.5-7B-Instruct` | the reported results |

All reported numbers must come from one model (the 7B on Nautilus). Small models are only for development: the 0.5B model flags nearly every sentence as a spoiler.

Laptop run with a small model:

```bash
pip install -e ".[local]"    # adds torch + transformers
python scripts/run_pipeline.py --input data/eval_sets/guideline.jsonl --backend hf \
    --model Qwen/Qwen2.5-1.5B-Instruct --batch-size 4 --limit 5 --out outputs/runs/dev
```

`--device` defaults to `auto` (CUDA, then Apple MPS, then CPU). Use the `dev` (200 validation-split reviews, for metrics) and `guideline` (20 reviews, for reading outputs) sets for prompt work, never `annotation` or `auto`: those are the test sets. `--detect-only` skips rewriting, so a detection change can be checked on all of `dev` in about 4 minutes on Nautilus.

## Running on Nautilus

To use Nautilus, a teammate signs in once at the NRP portal (nrp.ai) with their UCSD login, asks the namespace admin to add them to the namespace, and downloads their own kubeconfig from the portal. They then run the same `kubectl` commands. Job names start with `ksankaran-`; rename `metadata.name` in a copy so two people's jobs don't collide.

Jobs clone this repo from GitHub `main`, so push before applying a job. After `kubectl apply`, the pod can take a few minutes to appear and then sit in `Pending` until a GPU frees up; `kubectl logs -f` fails with "timed out waiting for the condition" until it is running. Check with `kubectl get pods | grep spoilers`. The model cache and outputs live on the `ksankaran-spoilers` claim.

```bash
kubectl apply -f k8s/pvc.yaml                   # once
kubectl apply -f k8s/pipeline-smoke-job.yaml    # 8 reviews, checks everything end to end
kubectl logs -f job/ksankaran-spoilers-smoke

kubectl apply -f k8s/pipeline-job.yaml          # annotation (60) + auto (500) sets, all conditions
kubectl logs -f job/ksankaran-spoilers-pipeline

# Copy results back (only while no job is using the claim):
kubectl apply -f k8s/fetch-pod.yaml
kubectl wait --for=condition=Ready pod/ksankaran-spoilers-fetch
kubectl cp ksankaran-spoilers-fetch:/work/pvc/runs outputs/runs
kubectl delete pod ksankaran-spoilers-fetch

python scripts/evaluate.py --run outputs/runs/qwen7b/auto
```

The pipeline job is resumable: delete the job and apply it again, and finished reviews are skipped.

For prompt iteration, `k8s/dev-pod.yaml` starts an interactive GPU pod you copy code into, so you can rerun without pushing; the commands are at the top of the file. Delete it as soon as a batch of runs finishes: it holds a GPU the whole time it exists.

## Annotation

Each annotator fills in `data/annotation/sheet_<name>.csv` (one row per sentence, `spoiler (1/0)` column). The sheets hide the review's `is_spoiler` label. Agree on the guideline using the `guideline` eval set before labelling.

## AI use

Per the course policy, all LLM use must be disclosed in the paper. Code in this repository was written with help from Claude (Anthropic) and has been reviewed and tested; see the tests in `tests/`.

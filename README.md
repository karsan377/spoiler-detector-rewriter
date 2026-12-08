# Spoiler Detector-Rewriter

Remove spoilers from IMDb reviews by rewriting the spoiling sentences instead of hiding the whole review, using the movie's plot summary and synopsis as context. Final project for LIGN 167. See [PROPOSAL.md](PROPOSAL.md) for the proposal, [DESIGN.md](DESIGN.md) for the current design and findings, and [results/](results/README.md) for report-ready tables, figures and examples.

## Status (as of 7 Dec 2026)

**How it works.** One model, Qwen2.5-7B-Instruct, runs in two stages. First it flags spoiler sentences. Then it rewrites them. We compare four conditions, which differ in how much plot information the model gets:

| Condition | What happens to flagged sentences | Plot information given |
|---|---|---|
| deletion | deleted | none |
| review-only | rewritten | none |
| summary | rewritten | IMDb plot summary (the premise) |
| retrieval | rewritten | summary, plus the synopsis passages that best match each review sentence |

An independent classifier, the "judge", scores each whole review for spoilers before and after editing.

**Done**
- **Data.** 573,913 IMDb reviews, of which 538,828 belong to the 1,339 movies with a usable plot summary and synopsis. The data is cleaned, split by movie, and sampled into evaluation sets. See [DESIGN.md](DESIGN.md) section 2.
- **Evaluation sets.**

  | Set | Reviews | Use |
  |---|---|---|
  | `annotation` | 60 | test set for human sentence labels; blank labelling sheets are in `data/annotation/` |
  | `auto` | 500 | test set for automatic metrics |
  | `dev` | 200 | prompt tuning |
  | `guideline` | 20 | prompt tuning and writing the labelling guideline |

- **Finding: word overlap with the synopsis doesn't detect spoilers.** We tested TF-IDF overlap between each review sentence and the synopsis. Its AUC is about 0.52, so we dropped it as a source of labels. This is worth a paragraph in the paper.
- **Judge.** TF-IDF plus logistic regression, AUC 0.72 on the test set. It was cleaned of two shortcuts: reviewers' own "spoiler warning" lines, and reviewer identity.
- **First full run.** All four conditions ran on both test sets, using the original prompts (about 95 minutes on one GPU). Results are in DESIGN.md. The prompts flagged far too many sentences and toned down reviewers' opinions, which led to the tuning below.
- **Prompt tuning** on the `dev` and `guideline` sets only, never the test sets. Clean reviews (not marked as spoilers on IMDb) now get far fewer flags. In the retrieval condition, the share of clean sentences flagged fell from 22% to 7%. See [DESIGN.md](DESIGN.md) section 3.4 for each version and the reason for each change.

**In progress: the rewriter**
- **v7 (latest).** The code cuts out the exact words the detector quoted as the spoiler, and fills the gap with a fixed vague phrase ("the ending", "what happens") or nothing. The spoiler is reliably gone, and every other word stays exactly as the reviewer wrote it.
- **Problem:** some sentences come out as ungrammatical fragments, for example "This movie shines in how much.". When we let the model write the filler itself, it invented events, some of them new spoilers: "He'll get mauled by a grizzly bear" became "He'll die".
- **Trade-off:** across all the versions we tried, the rewriter could keep any two of these three but never all three: removing the spoiler, keeping the reviewer's words, and keeping the sentence grammatical. This trade-off is a result for the paper.

**Next**
1. **Human annotation (the most important step).** Agree on a labelling guideline using the `guideline` set, then each person labels the 60 `annotation` reviews in their sheet. These labels are our only real measure of whether detection works, and they give us annotator agreement.
2. **Re-run the test sets** with the final prompts as one Nautilus job, about 95 minutes.
3. **Quality metrics on GPU:** sentiment kept, BERTScore, perplexity.
4. **Optional:** a fine-tuned rewriter for comparison, and a BERT judge.
5. **Paper:** 8 pages, ACL format.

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

## Checking a review

`scripts/check_review.py` runs the final system on one review: it reports whether the review has spoilers, which sentences spoil and what they reveal, and prints a spoiler-free version. It uses the same prompts and parsing as the experiments (`src/spoilers/checker.py`).

The movie is given by its IMDb id: the `tt...` part of its imdb.com URL. Its plot summary is the context the detector uses. The dataset covers 1,339 movies:
- To find a movie's id, search the plot summaries for a word, for example a character's name: `python scripts/check_review.py --find "Jack Ryan"`. This needs no GPU.
- For a movie outside the dataset, pass `--summary "<spoiler-free premise>"`, or use `--mode none` to give the detector the review alone.

The 7B model needs a GPU with 24 GB, so run the checker in the dev pod. The pod shares the storage claim with the jobs, so start it only when no job is running:

```bash
kubectl apply -f k8s/dev-pod.yaml
kubectl wait --for=condition=Ready pod/ksankaran-spoilers-dev --timeout=30m
kubectl exec -it ksankaran-spoilers-dev -- bash -c "cd /work/repo && python scripts/train_tfidf_judge.py > /dev/null && \
    python scripts/check_review.py --movie tt0105112"
# paste a review, then an empty line; repeat; an empty review quits
kubectl delete pod ksankaran-spoilers-dev     # straight after: the pod holds a GPU
```

The judge step is optional: if the judge has been trained, the checker also prints its spoiler probability before and after rewriting, as a rough second opinion. `--backend mock` tests the plumbing on a laptop without a model.

## Annotation

Each annotator fills in `data/annotation/sheet_<name>.csv` (one row per sentence, `spoiler (1/0)` column). The sheets hide the review's `is_spoiler` label. Agree on the guideline using the `guideline` eval set before labelling.

## AI use

Per the course policy, all LLM use must be disclosed in the paper. Code in this repository was written with help from Claude (Anthropic) and has been reviewed and tested; see the tests in `tests/`.

# Spoiler Detector-Rewriter

Remove spoilers from IMDb reviews by rewriting the spoiling sentences instead of hiding the whole review, using the movie's plot summary and synopsis as context. Final project for LIGN 167. See [PROPOSAL.md](PROPOSAL.md) for the proposal, [DESIGN.md](DESIGN.md) for the current design and findings, and [results/](results/README.md) for report-ready tables, figures and examples.

## Status (as of 7 Dec 2026)

The experiments are finished. Everything the paper needs is in [results/](results/README.md): tables, figures, examples, and a list of which numbers are final.

**How it works.** One model, Qwen2.5-7B-Instruct, runs in two stages. First it flags spoiler sentences, quoting the words that give the event away. Then the code cuts out the quoted words and fills the gap from a fixed list of vague phrases ("the ending", "what happens") or nothing. We compare four conditions, which differ in how much plot information the model gets:

| Condition | What happens to flagged sentences | Plot information given to the detector |
|---|---|---|
| deletion | deleted | none |
| review-only | spoiler cut out | none |
| summary | spoiler cut out | IMDb plot summary (the premise) |
| retrieval | spoiler cut out | summary, plus the synopsis passages that best match each review sentence (retrieval-augmented) |

**Evaluation sets**

| Set | Reviews | Use |
|---|---|---|
| `annotation` | 60 (733 sentences) | test set with sentence-level labels |
| `auto` | 500 | test set for automatic metrics |
| `dev` | 200 | prompt tuning |
| `guideline` | 20 | prompt tuning |

**Sentence labels are LLM labels.** The group did not do the human annotation. Instead, Claude (Anthropic's LLM) labelled all 733 `annotation` sentences (64 spoilers), plus the 1,589 sentences of 140 more test reviews drawn from `auto` (70 IMDb-spoiler, 70 not, seed 42; 99 spoilers), using the detector's spoiler definition and each movie's premise as context. That makes 200 labelled reviews, 2,322 sentences and 163 spoilers. The labels are in `data/annotation/labels_claude.csv` and `data/annotation/labels_claude_auto.csv`, and copies without the review text are in `results/`. The paper must call them LLM labels, not human annotation, and note that sharing the definition with the detector may favour it. `scripts/score_annotation.py` scores the detector against them. If anyone completes a human sheet, it switches automatically to the human majority vote and also reports agreement.

**Done**
- **Data:** 573,913 IMDb reviews, of which 538,828 belong to the 1,339 movies with a usable plot summary and synopsis. The data is split by movie and sampled into the sets above ([DESIGN.md](DESIGN.md) section 2).
- **Finding: word overlap with the synopsis doesn't detect spoilers.** It scores an AUC of 0.52, so we dropped it as a source of labels.
- **Judge:** TF-IDF plus logistic regression, with a test AUC of 0.72. It was cleaned of two shortcuts: spoiler-warning lines and reviewer identity.
- **Prompt tuning:** v0 to v7, on `dev` and `guideline` only ([DESIGN.md](DESIGN.md) section 3.4).
- **Two full test-set runs:** the original prompts (`outputs/runs/qwen7b`) and the final prompts (`outputs/runs/final`).
- **Detection against the sentence labels, v0 → final (200 reviews):**
  - F1 rose in every context: none 0.27 → 0.37, summary 0.32 → 0.40, retrieval 0.30 → 0.40. Each gain is significant by a paired bootstrap over reviews (95% CIs exclude zero); on the first 60 reviews alone it was not.
  - Precision rose and recall fell: tuning traded missed spoilers for fewer false flags.
  - Plot context helps. Retrieval misses the fewest spoilers.
- **Spoilers actually removed** (`scripts/score_removal.py`, judged by Claude): of the 163 labelled spoilers, final prompts remove 27-36% in the rewriting conditions (v0: 13-25%) and deletion 49%. Among the spoilers it edits, the final rewriter removes 54-60%, versus 27-31% for v0's paraphrases, which mostly restated the event in softer words.
- **Over-editing fell:** the share of IMDb non-spoiler reviews edited went 57% → 44% (none), 50% → 40% (summary) and 81% → 46% (retrieval).
- **Quality metrics** (`scripts/quality_metrics.py`):
  - The final rewriter keeps meaning better (BERTScore 0.88-0.90, up from 0.80-0.84).
  - Sentiment is barely touched.
  - Rewritten sentences are about 30% less fluent (GPT-2 perplexity). This is the grammar cost of cutting out the spoiler.
- **Error analysis** ([results/error_analysis.md](results/error_analysis.md)):
  - False flags are mostly premise retold.
  - Missed spoilers are mostly hidden inside opinions, or assume a twist without stating it.
- **Retrieval check:** the top synopsis passage contains the spoiled event for only 38% (TF-IDF) and 31% (dense retrieval) of labelled spoiler sentences.
- **Trade-off:** no rewriter we tried managed all three of removing the spoiler, keeping the reviewer's words, and staying grammatical. This is a main result for the paper.
- **Review checker:** `scripts/check_review.py` runs the system on any review you paste in (see "Checking a review" below).

- **Retriever ablation** (detection only, `annotation` set, `outputs/runs/ablation`): TF-IDF vs dense (bge-small), 1 or 3 passages per sentence. All four give F1 0.38-0.40 with overlapping intervals, so the retriever and k don't matter. This fits the retrieval check: the retrieved passage rarely contains the spoiled event.
- **Label check sheet:** `data/annotation/label_check.csv` (10 reviews, with movie titles and premises) for a person or another LLM to check Claude's labels; `python scripts/score_label_check.py` reports agreement. One inconsistency found in such a check was fixed: vague mentions of Batman being framed (Batman Returns) are now 0 in both reviews, r492640 #11 changed (noted in the labels file).

**Next**
1. **The paper:** 8 pages, ACL format. Draft in the Google Doc, then move to Overleaf.
2. **Optional:** each of two people labels the same 5 reviews, to measure human-human and human-Claude agreement. This would make the LLM labels much easier to defend.
3. **Optional:** a fine-tuned rewriter, or letting the model repair grammar under code checks.

## Layout

| Path | What it is |
|---|---|
| `src/spoilers/text.py` | cleaning, sentence splitting, synopsis passages, spoiler-warning masking |
| `src/spoilers/data.py` | movie-level splits, review sampling |
| `src/spoilers/retrieval.py` | TF-IDF and dense (bi-encoder) passage retrieval |
| `src/spoilers/prompts.py` | detection and rewrite prompts, output parsing |
| `src/spoilers/llm.py` | Hugging Face chat model backend, and a mock backend for laptops |
| `src/spoilers/pipeline.py` | the four conditions: deletion, review-only, summary, retrieval |
| `src/spoilers/checker.py` | the same pipeline on a single review (used by `scripts/check_review.py`) |
| `results/` | report-ready tables, figures, examples and findings (generated) |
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

Only the LLM step (`scripts/run_pipeline.py --backend hf`) and `scripts/check_review.py` with the 7B model. Everything else (data prep, eval sets, the judge, evaluation, quality metrics, results) runs on a laptop.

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

python scripts/evaluate.py --run outputs/runs/final/auto
```

After a run, rebuild everything in `results/` (laptop, no GPU):

```bash
python scripts/evaluate.py --run outputs/runs/final/auto          # and .../annotation
python scripts/quality_metrics.py --run outputs/runs/final/auto   # sentiment, BERTScore, perplexity (a few minutes)
python scripts/score_annotation.py                                # detection vs sentence labels
python scripts/make_results.py                                    # tables, figures, examples
```

The pipeline job is resumable: delete the job and apply it again, and finished reviews are skipped. It writes to `runs/$RUN/`, set in the job file; use a new `RUN` name for a new prompt version, or the resume will skip every review.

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

Sentence labels for the `annotation` set and for 140 extra `auto` reviews were written by Claude, an LLM (`data/annotation/labels_claude.csv`, `data/annotation/labels_claude_auto.csv`; see Status above). `python scripts/score_annotation.py` scores the detector on all 200 reviews and on the 60 alone, with review-level bootstrap CIs and a paired bootstrap for the v0 → final F1 change. The blank human sheets, `data/annotation/sheet_<name>.csv` (one row per sentence, with a `spoiler (1/0)` column), are still there. They hide the review's IMDb `is_spoiler` label, so labelling is blind. A sheet counts once every row has a 0 or 1. `python scripts/score_annotation.py` then uses the human majority vote as the reference and reports Cohen's kappa between every pair of label sets, Claude included.

## AI use

Per the course policy, all LLM use must be disclosed in the paper:
- **Code:** written with help from Claude (Anthropic), reviewed and tested (`tests/`).
- **Sentence labels:** the reference labels for all 200 labelled test reviews (`annotation` plus 140 from `auto`) were written by Claude.
- **Error analysis:** the error categories and the retrieval-check judgments were assigned by Claude.
- **Spoiler-removal check:** whether each rewritten spoiler sentence still reveals the event was judged by Claude (`results/tables/removal_judgments.csv`).
- **Model under study:** Qwen2.5-7B-Instruct is the system being evaluated.

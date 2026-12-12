# Spoiler Detector-Rewriter

Code, data pipeline and results for our LIGN 167 final project. Existing spoiler systems hide a whole review once it is flagged, which throws away the reviewer's opinion along with the spoiler. We test whether a prompted language model (Qwen2.5-7B-Instruct, no fine-tuning) can find the spoiling part of an IMDb review and remove only that part, with and without the movie's plot as context.

The paper is submitted separately. This repository holds everything behind it:

| You want | Look at |
|---|---|
| The numbers, tables and figures in the paper | [results/README.md](results/README.md) |
| The prompts the model was given | [src/spoilers/prompts.py](src/spoilers/prompts.py), or the readable version in [results/appendix_prompts.md](results/appendix_prompts.md) |

## How the system works

One model runs in two stages.

1. **Detect.** The model reads the review as numbered sentences and returns each spoiler sentence, the shortest phrase that gives the event away, and the event it reveals. The code checks that the quoted phrase really appears in the review. A quote that matches a different sentence moves the flag there, and a quote that matches no sentence is dropped.
2. **Rewrite.** If the quote is a short enough part of the sentence, the code cuts it out and the model fills the gap from a fixed list ("what happens", "the ending", "the story", "something") or leaves it empty. Otherwise the model rewrites the whole sentence, or deletes it.

We compare four conditions, which differ in what happens to flagged sentences and in how much plot information the model gets:

| Condition | Plot information given to the detector | What happens to flagged sentences |
|---|---|---|
| deletion | none | deleted |
| review-only | none | spoiler cut out, or sentence rewritten without plot context |
| summary | IMDb plot summary (the premise) | spoiler cut out, or rewritten with the summary |
| retrieval | summary, plus the synopsis passages that best match each review sentence | spoiler cut out, or rewritten with the summary |

Each condition was run twice on the test sets: with the original prompts (v0) and with the final prompts, which were developed on separate data.

## Data

The [IMDb Spoiler Dataset](https://arxiv.org/abs/2212.06034) has 573,913 reviews, each with a review-level spoiler tag. We keep the 1,339 movies that have both a plot summary and a synopsis (538,828 reviews), split them by movie so no movie appears in more than one split, and sample these sets:

| Set | Reviews | Use |
|---|---|---|
| `dev` | 200 (validation movies) | prompt development |
| `guideline` | 20 | prompt development, reading outputs |
| `annotation` | 60 (733 sentences) | test set, with sentence-level labels |
| `auto` | 500 | test set for automatic metrics; 140 of its reviews also have sentence-level labels |

Prompts were developed only on `dev` and `guideline`, never on the test sets. All splits and samples use seed 42.

**Sentence labels are LLM labels, not human annotation.** The dataset only labels whole reviews, so Claude (Anthropic's LLM) labelled the sentences of 200 test reviews: all 60 `annotation` reviews and 140 drawn from `auto` (2,322 sentences, 163 spoilers). It used the same spoiler definition as the detector, which may favour the detector. The labels are in [results/labels_claude.csv](results/labels_claude.csv) and [results/labels_claude_auto.csv](results/labels_claude_auto.csv), without review text. A spot check of 10 reviews found one inconsistency, which was fixed (noted in the labels file).

`data/` and `outputs/` are not in the repository because they contain IMDb review text and model outputs. The scripts below rebuild them.

## Repository layout

| Path | What it is |
|---|---|
| `src/spoilers/text.py` | cleaning, sentence splitting, synopsis passages |
| `src/spoilers/data.py` | movie-level splits, review sampling |
| `src/spoilers/retrieval.py` | TF-IDF and dense (bge-small) passage retrieval |
| `src/spoilers/prompts.py` | detection and rewrite prompts, output parsing, quote checking |
| `src/spoilers/llm.py` | Hugging Face model backend, and a mock backend for testing without a GPU |
| `src/spoilers/pipeline.py` | the four conditions |
| `src/spoilers/checker.py` | the same pipeline on a single review |
| `scripts/` | entry points, in the order used below |
| `results/` | tables, figures, examples and findings, generated from the saved runs |
| `k8s/` | job files for the GPU runs on the National Research Platform (Nautilus) |
| `tests/` | unit tests (`pytest`) |

## Reproducing the results

### Without a GPU

Everything except the language-model step runs on a laptop:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest

python scripts/download_data.py      # IMDb Spoiler Dataset -> data/raw (no Kaggle login needed)
python scripts/prepare_data.py       # cleaning and movie-level splits -> data/processed (about 20 s)
python scripts/build_eval_sets.py    # dev, guideline, annotation and auto sets -> data/eval_sets
python scripts/train_tfidf_judge.py  # review-level TF-IDF judge -> outputs/judges/tfidf (about 40 s)

# Check the pipeline end to end with a mock model:
python scripts/run_pipeline.py --input data/eval_sets/auto.jsonl --backend mock --limit 20 --out outputs/runs/mock
python scripts/evaluate.py --run outputs/runs/mock
```

### The language-model runs

The reported results come from Qwen2.5-7B-Instruct with greedy decoding on 24 GB GPUs. We ran it on Nautilus with the jobs in `k8s/`; the job and storage names there are specific to our namespace. On any machine with a suitable GPU, the equivalent command is:

```bash
pip install -e ".[local]"    # adds torch and transformers
for set in annotation auto; do
  python scripts/run_pipeline.py --input data/eval_sets/$set.jsonl --backend hf \
      --model Qwen/Qwen2.5-7B-Instruct --out outputs/runs/final/$set
done
```

The code in this repository has the final prompts; the v0 prompts are in the git history. A full run of both test sets took about 50 minutes on Nautilus. The run is resumable: rerunning skips reviews that are already done.

### Rebuilding `results/`

```bash
python scripts/evaluate.py --run outputs/runs/final/auto          # and .../annotation
python scripts/quality_metrics.py --run outputs/runs/final/auto   # sentiment, BERTScore, perplexity (a few minutes)
python scripts/score_annotation.py                                # detection against the sentence labels
python scripts/score_removal.py                                   # were the labelled spoilers removed?
python scripts/make_results.py                                    # tables, figures, examples
python scripts/make_prompt_appendix.py                            # results/appendix_prompts.md
```

## Trying the system on a review

`scripts/check_review.py` runs the final system on any review you paste in. It reports which sentences spoil and what they reveal, and prints a spoiler-free version. The movie is given by its IMDb id (the `tt...` part of its URL), and its plot summary is used as context:

```bash
python scripts/check_review.py --find "Jack Ryan"     # find a movie's id by searching plot summaries (no GPU)
python scripts/check_review.py --movie tt0105112      # then paste a review and an empty line
```

For a movie outside the dataset, pass `--summary "<spoiler-free premise>"`, or `--mode none` to use the review alone. The 7B model needs a 24 GB GPU. `--backend mock` tests the plumbing without one.

## AI use in code

- **Code:** written with help from Claude (Anthropic), then reviewed and tested by the group (`tests/`).
- **Sentence labels:** the reference labels for the 200 labelled test reviews were written by Claude (see Data above).
- **Error analysis:** the error categories and the retrieval-check judgments were assigned by Claude.
- **Spoiler-removal check:** whether each rewritten spoiler sentence still reveals the event was judged by Claude ([results/tables/removal_judgments.csv](results/tables/removal_judgments.csv)).
- **Model under study:** Qwen2.5-7B-Instruct is the system being evaluated, not a tool we used.


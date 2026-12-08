# Design: Plot-Conditioned Spoiler Rewriting

Internal design notes for the final project. This file is planning material. Do not paste it into the submitted paper: the course policy requires all paper prose to be written by the group.

Lecture references below are to the course sessions in `slides/`.

## 1. Research question

Can a language model that sees a movie's plot summary and synopsis rewrite spoiler sentences in an IMDb review so that spoilers are removed while the reviewer's opinion, sentiment, and readability survive?

Sub-questions:
- RQ1: Does conditioning on the synopsis reduce residual spoilers compared with review-only rewriting?
- RQ2: Does retrieving synopsis passages per sentence beat feeding the whole summary?
- RQ3: Does rewriting preserve more critique than sentence deletion, at a similar spoiler-removal rate?

## 2. Data

**Source:** IMDb Spoiler Dataset (Misra, Kaggle `rmisra/imdb-spoiler-dataset`). Download with `python scripts/download_data.py`; files land in `data/raw/` (gitignored). Both files are JSON lines.

- `IMDB_reviews.json` (950 MB): 573,913 reviews, 150,924 with `is_spoiler = True`. Fields: `review_date`, `movie_id`, `user_id`, `is_spoiler`, `review_text`, `rating` (1-10), `review_summary` (the review's headline).
- `IMDB_movie_details.json`: 1,572 movies. Fields: `movie_id`, `plot_summary`, `plot_synopsis`, `duration`, `genre`, `rating`, `release_date`.

**Filter:** keep the 1,339 movies with non-empty `plot_summary` and `plot_synopsis`. These cover 538,828 reviews (143,109 spoilers), far more than we need, so the detector's training set can be subsampled and balanced.

**Measured properties that affect the design:**
- Summaries are short (median 98 words) and mostly premise; synopses are long (median 1,260 words) and narrate the full plot, ending included. This is the contrast the method relies on.
- 1,489 of 1,572 summaries end with `Written by` plus the author's email address. Strip this before any use, and never include it in prompts or released data.
- About half of reviews (10,070 of the first 20,000) have sentences glued together without a space (`life sentence.After opening`), because paragraph breaks were removed. The sentence splitter must insert a break at `[a-z][.!?][A-Z]` before splitting, or sentence-level labels will be wrong.
- `rating` is available per review, so "does the rewrite still match the user's score?" is a usable check for critique preservation (section 5.2).

**Splits (by movie, never by review), seed 42** (`scripts/prepare_data.py`, `src/spoilers/data.py`):

| Split | Movies | Reviews sampled | Spoiler reviews | Use |
|---|---|---|---|---|
| guideline | 5 | 500 | 250 | prompts, few-shot demos, annotation guideline |
| test | 100 | 9,491 | 4,520 | evaluation sets |
| val | 100 | 3,974 | 1,974 | thresholds, retrieval settings |
| train | 1,134 | 66,273 | 32,333 | judge training |

Reviews are reservoir-sampled up to a cap per (movie, label) pair (train 30, val 20, test 50), which balances the classes and stops popular movies dominating. Lecture 9 (out-of-domain evaluation) motivates the movie-level split.

**Evaluation sets** (`scripts/build_eval_sets.py`):
- `annotation`: 60 test reviews (4-20 sentences, 733 sentences in total) from 12 movies: 50 spoiler-flagged and 10 unflagged. The 10 unflagged reviews are the ones with the most synopsis overlap, so they test over-editing on plot talk that is not a spoiler. Blank labelling sheets per annotator are in `data/annotation/`; they omit `is_spoiler`, so labelling is blind.
- `auto`: 500 other test reviews (250/250, 6,031 sentences) for automatic metrics.
- `guideline`: 20 guideline-split reviews for prompt work.

**Finding: lexical synopsis overlap does not identify spoiler sentences.** The earlier plan was to make weak sentence labels from TF-IDF overlap between review sentences and synopsis passages. On the val split, max overlap barely separates sentences from spoiler and non-spoiler reviews:

| Overlap signal | Sentence-level AUC vs review label |
|---|---|
| plain overlap with any passage | 0.528 |
| overlap after masking summary (premise) terms | 0.521 |
| overlap with last third of synopsis (endings) | 0.529 |
| review-level max of masked overlap | 0.602 (review-level) |

Non-spoiler reviews retell the premise and name characters, so they overlap the synopsis about as much as spoiler reviews do, and many spoilers are paraphrased or implied rather than worded like the synopsis. We dropped overlap-based weak labels. This result belongs in the paper: it is the motivation for detection with a language model that reads the plot rather than matching words.

**Human annotation:** each group member labels independently; disagreements are resolved by discussion. Record the guideline version. Report agreement (for example, Cohen's kappa over the sentence labels for each pair of annotators).

**What was done instead:** the group did not collect human labels. Claude (Anthropic's LLM) labelled all 733 `annotation` sentences against the detector's spoiler definition, with each movie's premise as context (64 spoilers; `data/annotation/labels_claude.csv`). Because 60 reviews gave intervals too wide to separate prompt versions, Claude also labelled 140 more test reviews drawn from `auto` (70 IMDb-spoiler, 70 not, seed 42; 1,589 sentences, 99 spoilers; `data/annotation/labels_claude_auto.csv`), for 200 labelled reviews in all. These are LLM labels and must be reported as such. Only 58 of the 120 IMDb-tagged spoiler reviews contain a spoiler sentence by these labels, and 10 of the 70 untagged extra reviews do, so IMDb's user tags are a noisy label.

## 3. Components

### 3.1 Sentence-level spoiler detector (stage 1)

Because there are no usable sentence labels for training (section 2), stage 1 is the same prompted instruction-tuned model as the rewriter (`src/spoilers/prompts.py`). It sees the numbered review sentences plus the condition's plot context. For each spoiler sentence it answers with the sentence number, the shortest phrase from the sentence that gives the event away (`quote`), and the event revealed (`reveals`):

```
[{"n": 4, "quote": "he dies at the end", "reveals": "the main character dies"}]
```

The quote is checked in code: a flag whose quote is not in any review sentence is dropped (the model was describing the synopsis, not the review), and a flag whose quote is in a different sentence moves there (the model numbered off by one). Detection quality is measured against the sentence labels on the `annotation` set, which were written by Claude, an LLM (section 2). See section 3.4 for how the prompt was developed.

### 3.1b Independent review-level judge

A separate classifier scores whole reviews for spoiler probability, before and after editing (`scripts/train_tfidf_judge.py`). `is_spoiler` is a clean label at the review level, so this classifier can be trained on it directly. It is a different model family from the LLM, so the rewriter is not graded by its own judge.

TF-IDF (1-2 grams) + logistic regression (Lecture 4). Two shortcuts had to be removed:
- **Self-declared warnings.** The top features at first were `spoilers`, `spoiler`, `warning`, `spoiler alert`, `may contain`. They say nothing about whether the text reveals the plot, and a rewriter could fool the judge by deleting them. The judge masks them (`mask_spoiler_warnings` in `src/spoilers/text.py`).
- **Reviewer identity.** Prolific reviewers have signature formats (`Dir:`, `Score: 10`, their own name), and the same reviewers write in both train and test movies. Training drops reviews by anyone who also wrote a val or test review (66,273 → 44,123 training reviews).

| Judge version | Test AUC | Test F1 | Test MCC |
|---|---|---|---|
| raw text | 0.744 | 0.684 | 0.335 |
| + warnings masked | 0.730 | 0.680 | 0.275 |
| + val/test reviewers removed from training | 0.721 | 0.682 | 0.289 |

The final judge's top spoiler features are content: `killed`, `died`, `ending`, `dies`, `death`, `the end`. These are both shortcuts Lecture 9 warns about (heuristics that work on most training examples), and both are worth a paragraph in the paper.

A BERT review-level judge (Lectures 6-7, 9) is a possible upgrade if the TF-IDF judge proves too weak; it would run on NRP.

### 3.2 Retrieval (for the retrieval-assisted condition)

- Split each synopsis into passages (about 3 sentences each; sweep 2, 3, and 5 on dev).
- Score passages against each review sentence with:
  - **TF-IDF cosine** (Lecture 10: classic IR), or
  - **Bi-encoder dot product** with precomputed passage vectors (Lecture 10, "approach 2"). Note the stated limitation: passage vectors are not query-aware.
- Keep the top k passages (k = 1 or 3 on dev).

### 3.3 Rewriter (stage 2)

A decoder LM, the same model as the detector. Only flagged sentences change; every other sentence stays byte-identical. Two paths:

- **Cut and fill (main path).** If the detector's quote is an exact substring covering less than 90% of the sentence, the code cuts it out and puts `[...]` in its place. The model sees only the gapped sentence and picks a filler from a fixed list ("what happens", "the ending", "the story", "something") or `[NONE]`; anything else it writes counts as `[NONE]`. The code splices the filler in and removes words left dangling ("and.", "but yet."). The model never sees the spoiler, so it cannot copy it back in, and every word outside the gap is kept exactly, so opinions and tone survive by construction. The cost is grammar: some sentences read as fragments ("This movie shines in how much.").
- **Whole-sentence rewrite (fallback).** Otherwise the model gets the sentence, the premise (except in review-only), and the detector's `reveals` note, and is told to remove the event completely while copying everything else word for word.

The rewriter does not see the rest of the review: with it, the model copied spoilers from other sentences into the one it was editing. It never sees synopsis passages either.

Decoding: greedy and nucleus sampling (top-p = 0.9) are both in Lecture 10. Use greedy as the main setting because it is deterministic and easier to compare. Run nucleus as an ablation. Greedy is prone to repetition, so check for that in the error analysis.

**Model choice.** We have no gold rewrites, and we are not bound to the proposal's "one fine-tuned model" wording. With NRP GPUs available, run both and compare them; the comparison is itself a result (Lecture 9 contrasts fine-tuning with in-context demonstrations):
- **(a) Prompted, main system.** An open-weights instruction-tuned decoder (7-8B parameters) served on an NRP GPU, with few-shot demonstrations written on the development movies (Lectures 9 and 11). No weight updates. This gets the pipeline running end to end first.
- **(b) Fine-tuned, comparison.** A small decoder fine-tuned on rewrite pairs: about 200 hand-written rewrites from the development movies, optionally padded with outputs from (a) that annotators accepted. Use parameter-efficient fine-tuning (Lecture 9 mentions updating a subset of parameters) and the Lecture 8 training loop: next-token NLL with teacher forcing, validation on held-out pairs.

If (a) outputs are used to train (b), say so in the paper: (b) then partly learns from (a), so the comparison is not fully independent.

Running open-weights models locally (rather than through a commercial API) also keeps results reproducible, and it is needed anyway for perplexity in section 5.3.

**Current model:** Qwen2.5-7B-Instruct (open weights, not gated), bfloat16, greedy decoding, batch size 8. It fits on one 24 GB GPU.

**Compute plan:** NRP for 7-8B inference, LoRA fine-tuning, and BERT fine-tuning. DataHub as backup or for smaller jobs (TF-IDF baseline, BERTScore, sentiment scoring). Data preprocessing and annotation run on laptops.

### 3.4 Prompt development

Prompts were tuned only on development data, never on the test sets (`annotation`, `auto`):
- `dev`: 200 validation-split reviews (100 IMDb spoiler, 100 not; `scripts/build_eval_sets.py`). No sentence labels, so the detection proxy is the gap between flag rates on IMDb-spoiler and clean reviews, and the review-level AUC of the share of sentences flagged.
- `guideline`: 20 guideline-split reviews, read by hand. For quick comparison, Claude labelled their 242 sentences (14 spoilers); these provisional labels are a development tool only, are not the group's annotation, and are not reported as results.

Each version ran on Nautilus (`k8s/dev-pod.yaml`). Detection, dev set, v0 → v6:

| Mode | Flag rate, spoiler reviews | Flag rate, clean reviews | Clean reviews with any flag | Review AUC | Guideline F1 (provisional) |
|---|---|---|---|---|---|
| none | 0.235 → 0.139 | 0.139 → 0.067 | 0.41 → 0.36 | 0.662 → 0.655 | 0.13 → 0.33 |
| summary | 0.173 → 0.114 | 0.115 → 0.053 | 0.40 → 0.27 | 0.621 → 0.654 | 0.21 → 0.45 |
| retrieval | 0.329 → 0.151 | 0.224 → 0.069 | 0.67 → 0.35 | 0.652 → 0.679 | 0.19 → 0.34 |

What changed and why, each from failures seen on the guideline set:
- **v1.** Explicit lists of what is and is not a spoiler (premise, opinions, vague "the ending was good", rhetorical questions, the reviewer's life, real-world history), "judge each sentence on its own", and a second few-shot demo whose answer is `[]`. The v0 demo always had spoilers and the model flagged runs of neighbouring sentences.
- **v2.** Each flag must state the event it reveals. Opinions have no event to state, so they stopped being flagged: the largest single gain.
- **v3.** Each flag must also quote the sentence, and unquotable flags are dropped. Retrieval mode had been flagging sentences by describing what the synopsis excerpt revealed ("At best, watch it on your television" → "Needy kills Jennifer").
- **v4.** Off-by-one flags move to the sentence the quote comes from; the prompt says spoilers hide in long sentences and at the end of reviews (v3 had become too cautious).
- **v5-v7 (rewriter).** v0 paraphrased whole sentences and softened opinions ("monstrous tripe" → "despite my reservations"). A "change as few words as possible" prompt kept the tone but left the spoiler readable ("he dies at the end" → "he meets a tragic end"), and with the full review in context it copied other sentences' spoilers in. Cutting out the quoted span removed spoilers reliably, but when the model rewrote the gapped sentence it dropped words and invented events (v6). v7 had the model return only the filler and spliced it in code: the words outside the gap survived, but the free-text fillers still invented events, some of them new spoilers ("He'll get mauled by a grizzly bear" → "He'll die"; "she was transformed into a flesh-eater succubus" → "she faked her death"). Fillers are now limited to a fixed list (checked offline on v7's raw outputs: no invented content, but more fragments).

The rewriter faces a three-way trade-off, and each version so far sits at a different corner: letting the model write freely gives fluent sentences that keep or invent plot (v0, v5, v6); fixed edits in code keep the reviewer's words and remove the plot but break grammar (v7 with fixed fillers). The paper should present this trade-off, not hide it. A possible next step is to let the model repair grammar but accept the repair only if every word outside the gap is kept and the detector does not flag the result again.

Rewriting, dev set, summary condition: v0 kept 94.7% of words and edited 40% of clean reviews; v6 keeps 97.1% and edits 25%. The judge's probability drop is smaller (0.025 → 0.011) because fewer sentences are flagged: deletion of v6's flags drops it by only 0.053, versus 0.074 for v0's. The judge is a bag of words whose top features (`killed`, `died`, `ending`) also fire on premise text, so it cannot tell a targeted edit from a blanket one; the sentence labels and the quality metrics (`results/`) decide which is better.

## 4. Conditions

| Condition | Detection input | Rewrite input |
|---|---|---|
| Sentence deletion | review | none (delete flagged) |
| Review-only rewrite | review | flagged sentence |
| Summary-only rewrite | review + summary | flagged sentence + summary |
| Retrieval-assisted rewrite | review + summary + retrieved passages | flagged sentence + summary |

(Cut-and-fill rewrites see only the gapped sentence in every condition; the context column applies to the whole-sentence fallback.)

Deletion and review-only rewriting share one detection run, so they start from the same flags and differ only in what happens to a flagged sentence. The rewriter never sees synopsis passages, even in the retrieval condition: passages help recognise spoilers, but giving them to the generator invites it to copy plot details back in. Implemented in `src/spoilers/pipeline.py`; retrieval takes the top-1 passage per sentence and keeps at most 8 per review.

Run all four conditions with the prompted rewriter (a). Run the fine-tuned rewriter (b) on the best-performing context condition only, so the prompted-vs-fine-tuned comparison costs one extra run instead of four.

Ablation (only if time): greedy vs nucleus decoding, and k = 1 vs k = 3 retrieved passages.

## 5. Evaluation

Three axes, following the proposal. Each metric has a lecture anchor.

### 5.1 Spoiler removal
- **Detection quality** on the labelled sentences (labels written by Claude, an LLM; `scripts/score_annotation.py`): precision, recall, F1, and Matthews correlation (Lecture 9 lists MCC for classification). Report class-balanced numbers, since most sentences are not spoilers.
- **Residual spoilers:** run the independent judge (section 3.1b) on original and edited reviews. Report the fraction still flagged and the mean drop in spoiler probability (`scripts/evaluate.py`).
- **Synopsis overlap:** for each rewritten sentence, the highest TF-IDF overlap with any synopsis passage. Lower is better.

### 5.2 Critique preservation
- **Sentiment agreement:** score original and rewritten reviews with the same sentiment classifier; report the absolute difference and the sign agreement. Lecture 9 treats sentiment as a downstream classification task. Note that a sentiment model may not capture the nuance of a critique.
- **Opinion retention (human, not done):** annotators mark which opinion statements in the original survive in the rewrite. Replaced by sentiment agreement and BERTScore.
- **Over-editing on spoiler-free reviews:** fraction of the 10 unflagged reviews that were edited at all. Target: zero or near zero.

### 5.3 Readability and meaning
- **Perplexity** of the rewritten review under a fixed reference LM, compared with the original (Lectures 2-3: an LM is a distribution over strings, so perplexity is the natural readability proxy). Report the change, not the absolute value.
- **Semantic similarity:** BERTScore between original and rewrite (Lecture 9 lists BERTScore for generation evaluation).
- **Readability (human, not done):** blind pairwise or 1-5 rating. Replaced by GPT-2 perplexity of rewritten sentences.

Blind human judgments (planned, not done; the automatic metrics above stand in): group members who do not know which system produced an output rate three things: spoilers present, opinion preserved, readable. Report each separately, and always show the original.

### 5.4 Statistics
With about 60 reviews, differences will be small. Report bootstrap 95% confidence intervals over reviews, and say which differences are not significant. Do not claim a winner on a difference inside the interval.

## 6. Error analysis

Sample at least 10 failures per condition and tag each with one of these categories:
- **Missed implied spoiler:** the review hints at an event without naming it (the case retrieval should help most).
- **Over-flag on performance:** a sentence about an actor's performance that mentions a character in a revealing passage. This is the false-flag failure Lecture 9 calls heuristics: a model learns "character name = spoiler".
- **Opinion lost:** the rewrite drops the evaluative word.
- **Opinion added:** the rewrite invents a critique.
- **Repetition or fluency:** especially under greedy decoding (Lecture 10).

Add a small **control set** of 20 sentences that name synopsis characters without revealing events. Report the detector's false-flag rate on this set. It is a direct test of the heuristic failure described above.

## 7. Risks and mitigations

| Risk | Mitigation |
|---|---|
| No sentence-level training labels (overlap labels failed, section 2) | Prompted LLM detector, measured against LLM-written sentence labels (human labels were not collected) |
| The judge learns shortcuts | Warnings masked, reviewer overlap removed (section 3.1b); inspect top features after any change |
| 60 reviews is small | Bootstrap CIs; avoid strong claims; label more if time |
| Rewriter has no gold targets | Option (a) first; be explicit in the paper about what is and is not fine-tuned |
| Judging with the same model that rewrote | Independent detector (section 5.1) |
| Annotator leakage between development and test | Development movies never appear in the test set |
| Compute queue waits on NRP | Start GPU jobs early; DataHub as backup; cache all model outputs to disk so runs are never repeated |

## 8. Schedule against the course deadlines

- Weeks 1-2: form group (4-6 people); finalise split; download the dataset.
- Week 3: lab groups due (Thursday).
- Week 4: meeting with instructor and TA (15 min): tell them how the plan differs from the proposal (prompted vs fine-tuned rewriter, section 3.3).
- Week 5: proposal due (Tuesday). Proposal is 2000 words maximum.
- Weeks 5-9: annotation guidelines on development movies; annotate test set; build baseline detector; run condition 1 and 2.
- Week 10: run conditions 3 and 4; human judgments; error analysis.
- Week 11: paper due (Wednesday). Paper: 8 pages, ACL template, plus annotated notebook or repository.

## 9. Paper outline (ACL template, 8 pages)

1. **Abstract** (about 150 words)
2. **Introduction:** the spoiler problem; why flag-and-hide loses the opinion; our framing as rewriting. Contributions as in the proposal.
3. **Background:** spoiler detection (Renghe et al., Wan et al.); detect-and-rewrite (Pryzant et al.); LM and decoding (course sessions 2-3, 10); retrieval (session 10).
4. **Data and annotation:** dataset, filtering, movie-level splits, annotation procedure and agreement.
5. **Methods:** detector; retrieval; rewriter; four conditions.
6. **Evaluation setup:** the three axes; the statistics.
7. **Results:** one main table (conditions x metrics, with CIs); one figure (spoiler rate vs opinion retention, trade-off).
8. **Analysis:** error categories with examples; control-set false-flag rate.
9. **Limitations:** weak labels, small test set, single dataset, LLM policy.
10. **Conclusion**
11. **References**

Plus an annotated notebook or repository that reproduces the tables.

## 10. Open items

1. **Group roles:** who annotates, and who owns the detector, retrieval, rewriter, and evaluation? Align with section 8.
2. **Exact rewriter model:** pick the 7-8B instruction-tuned model once we confirm what fits on the NRP GPUs we can get.
3. **Annotation guideline:** draft on the development movies before sampling the test set.

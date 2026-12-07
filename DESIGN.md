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

**Splits (by movie, never by review):**
- Development: about 5 movies, used only to write prompts and annotation guidelines. Lecture 9 (out-of-domain evaluation) motivates keeping these separate.
- Test: the remaining movies, sampled for the evaluation set.
- Evaluation set: about 60 reviews from several films: 50 flagged, 10 unflagged. Two or three of the 10 unflagged reviews should mention characters or plot events, so the test checks over-editing on hard cases.

**Weak labels for training the detector:** `is_spoiler` is review-level. Each sentence inherits the review label, which is noisy: many sentences in a spoiler review are pure opinion. Mitigation: label a sentence as a likely spoiler only if its content overlaps a synopsis passage above a similarity threshold (tuned on dev). Report this heuristic as a limitation.

**Human annotation:** each group member labels independently; disagreements are resolved by discussion. Record the guideline version. Report agreement (for example, Cohen's kappa over the sentence labels for each pair of annotators).

## 3. Components

### 3.1 Sentence-level spoiler detector (stage 1)

Three candidates, in order of effort:

1. **Logistic regression over TF-IDF features** (Lecture 4: logistic regression and gradient descent). Input: sentence, plus optional overlap features with the synopsis. This is the cheapest baseline and makes the error analysis easy to read.
2. **Encoder classifier** (Lectures 6-7: encoder models, MLM, `[CLS]`). Fine-tune a BERT-style model with the sentence as the first segment and the best-matching synopsis passage as the second segment. This is sequence-pair classification (Lecture 9).
3. **Decoder classifier:** skip unless time remains.

Train with cross-entropy on weak labels; tune the threshold on dev to maximise recall, since a missed spoiler costs more than an extra edit (the earlier En-List project made the same trade-off, lowering its threshold to 0.195).

### 3.2 Retrieval (for the retrieval-assisted condition)

- Split each synopsis into passages (about 3 sentences each; sweep 2, 3, and 5 on dev).
- Score passages against each review sentence with:
  - **TF-IDF cosine** (Lecture 10: classic IR), or
  - **Bi-encoder dot product** with precomputed passage vectors (Lecture 10, "approach 2"). Note the stated limitation: passage vectors are not query-aware.
- Keep the top k passages (k = 1 or 3 on dev).

### 3.3 Rewriter (stage 2)

A decoder LM. Inputs: the flagged sentence, the full review (for context), the short plot summary, and (retrieval condition only) the retrieved passages.

Output rule: rewrite only the flagged sentence. Keep every other sentence byte-identical. Instruct the model to keep the opinion word(s) and remove the event.

Decoding: greedy and nucleus sampling (top-p = 0.9) are both in Lecture 10. Use greedy as the main setting because it is deterministic and easier to compare. Run nucleus as an ablation. Greedy is prone to repetition, so check for that in the error analysis.

**Model choice.** We have no gold rewrites, and we are not bound to the proposal's "one fine-tuned model" wording. With NRP GPUs available, run both and compare them; the comparison is itself a result (Lecture 9 contrasts fine-tuning with in-context demonstrations):
- **(a) Prompted, main system.** An open-weights instruction-tuned decoder (7-8B parameters) served on an NRP GPU, with few-shot demonstrations written on the development movies (Lectures 9 and 11). No weight updates. This gets the pipeline running end to end first.
- **(b) Fine-tuned, comparison.** A small decoder fine-tuned on rewrite pairs: about 200 hand-written rewrites from the development movies, optionally padded with outputs from (a) that annotators accepted. Use parameter-efficient fine-tuning (Lecture 9 mentions updating a subset of parameters) and the Lecture 8 training loop: next-token NLL with teacher forcing, validation on held-out pairs.

If (a) outputs are used to train (b), say so in the paper: (b) then partly learns from (a), so the comparison is not fully independent.

Running open-weights models locally (rather than through a commercial API) also keeps results reproducible, and it is needed anyway for perplexity in section 5.3.

**Compute plan:** NRP for 7-8B inference, LoRA fine-tuning, and BERT fine-tuning. DataHub as backup or for smaller jobs (TF-IDF baseline, BERTScore, sentiment scoring). Data preprocessing and annotation run on laptops.

## 4. Conditions

| Condition | Detection input | Rewrite input |
|---|---|---|
| Sentence deletion | review sentence | none (delete flagged) |
| Review-only rewrite | review | flagged sentence + review |
| Summary-only rewrite | review + summary | flagged sentence + review + summary |
| Retrieval-assisted rewrite | review + retrieved passages | flagged sentence + review + summary |

Keep the detector fixed across the three rewrite conditions so only the rewrite-side context changes. Use the same detector outputs for deletion, so deletion and rewriting start from the same flags.

Run all four conditions with the prompted rewriter (a). Run the fine-tuned rewriter (b) on the best-performing context condition only, so the prompted-vs-fine-tuned comparison costs one extra run instead of four.

Ablation (only if time): greedy vs nucleus decoding, and k = 1 vs k = 3 retrieved passages.

## 5. Evaluation

Three axes, following the proposal. Each metric has a lecture anchor.

### 5.1 Spoiler removal
- **Detection quality** on the human-labelled sentences: precision, recall, F1, and Matthews correlation (Lecture 9 lists MCC for classification). Report class-balanced numbers, since most sentences are not spoilers.
- **Residual spoilers:** run the *independent* detector on rewritten reviews. The independent detector should be a different model family from stage 1 (for example, a TF-IDF logistic regression if stage 1 is BERT), so we do not grade the rewriter with its own judge. Report the fraction of reviews still flagged.
- **Synopsis overlap:** for each rewritten sentence, the highest TF-IDF overlap with any synopsis passage. Lower is better.

### 5.2 Critique preservation
- **Sentiment agreement:** score original and rewritten reviews with the same sentiment classifier; report the absolute difference and the sign agreement. Lecture 9 treats sentiment as a downstream classification task. Note that a sentiment model may not capture the nuance of a critique.
- **Opinion retention (human):** annotators mark which opinion statements in the original survive in the rewrite. Report as a proportion.
- **Over-editing on spoiler-free reviews:** fraction of the 10 unflagged reviews that were edited at all. Target: zero or near zero.

### 5.3 Readability and meaning
- **Perplexity** of the rewritten review under a fixed reference LM, compared with the original (Lectures 2-3: an LM is a distribution over strings, so perplexity is the natural readability proxy). Report the change, not the absolute value.
- **Semantic similarity:** BERTScore between original and rewrite (Lecture 9 lists BERTScore for generation evaluation).
- **Readability (human):** blind pairwise or 1-5 rating.

Blind human judgments: group members who do not know which system produced an output rate three things: spoilers present, opinion preserved, readable. Report each separately, and always show the original.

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
| Weak sentence labels make the detector learn review-level signal | Human-labelled test set; overlap-based relabelling; report the limitation |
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

# Results

The tables, figures and examples behind the paper. Everything here is generated from the saved runs by `python scripts/make_results.py`, except this file and [appendix_prompts.md](appendix_prompts.md) (`python scripts/make_prompt_appendix.py`). All numbers come from Qwen2.5-7B-Instruct with greedy decoding. Brackets are 95% bootstrap intervals over reviews (2,000 resamples).

| File | What it shows |
|---|---|
| [tables.md](tables.md) | all tables, with bootstrap intervals; one CSV per table in `tables/` |
| [annotation.md](annotation.md) | detection against the sentence labels (200 reviews), the paired v0 → final test, and the retriever ablation |
| [spoiler_removal.md](spoiler_removal.md) | for each labelled spoiler and condition: left in, deleted, rewritten away, or rewritten but still revealing (judgments in `tables/removal_judgments.csv`) |
| [error_analysis.md](error_analysis.md) | categories of false flags and missed spoilers |
| [examples.md](examples.md) | before/after sentences: successes and each failure type |
| [label_check.md](label_check.md) | 10 sampled reviews with the LLM sentence labels, used to spot-check them |
| [appendix_prompts.md](appendix_prompts.md) | the detection and rewriting prompts, copied from `src/spoilers/prompts.py` |
| `labels_claude.csv`, `labels_claude_auto.csv` | the LLM sentence labels for the 200 labelled test reviews, without review text |
| `figures/annotation_detection.png` | precision, recall and F1 per detection context, v0 vs final prompts |
| `figures/test_conditions.png` | the four conditions on the `auto` test set, v0 vs final: judge score, words kept, over-editing |
| `figures/dev_detection_by_version.png` | prompt development: share of sentences flagged in spoiler vs non-spoiler reviews, v0 to v7 |
| `figures/rewriter_tradeoff.png` | rewriter versions during development: judge score vs words kept |

## Which results are which

| Result | Data | Role |
|---|---|---|
| Detection precision, recall, F1 | 200 labelled test reviews (`annotation` plus 140 from `auto`) | headline result, against LLM sentence labels |
| Spoiler removal | the 163 labelled spoilers in those 200 reviews | headline result, judged by Claude |
| Words kept, BERTScore, sentiment, perplexity, over-editing | `auto` test set (500 reviews) | headline result |
| Error analysis, retrieval check, retriever ablation | `annotation` (60 reviews) | supporting analysis |
| Synopsis overlap, TF-IDF judge quality | validation and test splits | supporting analysis |
| Prompt development, v0 to v7 | `dev` (200 validation reviews) | explains the design choices; not test results |

## Main findings

1. **Prompt development raised detection F1 in every context** (200 labelled test reviews, 2,322 sentences, 163 spoilers). Precision rose (none 0.19 → 0.30, summary 0.23 → 0.33, retrieval 0.18 → 0.29), while recall held or fell (0.49 → 0.49, 0.55 → 0.50, 0.80 → 0.63). F1 rose from 0.27 to 0.37, 0.32 to 0.40, and 0.30 to 0.40. A paired bootstrap puts every F1 gain above zero (+0.10 [0.04, 0.15], +0.08 [0.03, 0.13], +0.10 [0.06, 0.14]). On the first 60 reviews alone the gains were not significant, which is why we labelled 140 more. Absolute performance is still low: about two in three flags are wrong ([annotation.md](annotation.md)).

2. **Plot context helped only a little.** With the final prompts, retrieval caught 63% [57, 69] of labelled spoilers against 49% [40, 57] with no context, at similar precision. The intervals nearly touch, so this gain is tentative. The plot summary made no measurable difference to F1 (0.40 vs 0.37, overlapping intervals).

3. **Retrieval rarely finds the spoiled event.** For the labelled spoiler sentences in `annotation`, the top TF-IDF passage describes the spoiled event for 38%, dense retrieval (bge-small) for 31%, and either for 49%. The retriever and the number of passages made no measurable difference: TF-IDF or dense, 1 or 3 passages per sentence, all give F1 0.38–0.40 with overlapping intervals. Word overlap with the synopsis also separates spoiler from non-spoiler reviews only at chance (AUC 0.52–0.53 on the validation split), because non-spoiler reviews name the characters and retell the premise too.

4. **Deletion removed more spoilers than rewriting** ([spoiler_removal.md](spoiler_removal.md)). Of the 163 labelled spoilers, a reader can no longer learn the event in 49% of cases after deletion, 27–36% after the final rewriters, and 13–25% after the v0 rewriters. Among the spoilers the rewriter actually edited, the final rewriter removed 54–60% and v0 only 27–31%: v0 paraphrased whole sentences and usually restated the event in softer words ("Holmes appears to meet a tragic end"). The final rewriter's remaining misses are sentences where the rest of the sentence still gives the event away after the quoted span is cut.

5. **Rewriting kept far more of the review** (`quality` table, `auto` set, edited reviews only, v0 in parentheses):
   - Words kept: 95–97% for rewriting (90–95%), 86% for deletion (80%).
   - BERTScore F1: 0.88–0.90 for rewriting (0.80–0.84), 0.76 for deletion (0.74).
   - Sentiment label kept: 94–96% for rewriting (93–94%), 91% for deletion (88%).

6. **The final rewriter is less fluent.** The median rewritten sentence has 28–33% higher GPT-2 perplexity than its original. v0's paraphrases were slightly more fluent than the originals (ratio 0.86–0.89). The cost comes from cutting a span without repairing the sentence around it ([examples.md](examples.md)).

7. **Over-editing fell but is still high.** The share of reviews that users did not tag as spoilers that got at least one edit fell from 57% to 44% (no context), 50% to 40% (summary) and 81% to 46% (retrieval). Some edits are expected: by the LLM labels, 10 of 70 untagged reviews do contain a spoiler.

8. **Errors** ([error_analysis.md](error_analysis.md), `annotation`, final prompts, summary context). Of false flags, 52% retell the premise or first act and 28% are opinions with no plot event. Of missed spoilers, 47% sit inside an opinion, complaint or plot-hole question, and 29% assume a twist without stating it.

9. **The rewriter faces a three-way trade-off.** Across the development versions, no rewriter managed all three of removing the spoiler, keeping the reviewer's words, and staying grammatical:
   - free whole-sentence rewriting (v0): fluent, but often kept the spoiler in vaguer words;
   - minimal-edit prompts (v4, v5): kept 98–99% of words, but removed almost nothing;
   - cutting the quoted span with the model writing the filler (v7): sometimes invented a new event ("He'll get mauled by a grizzly bear" → "He'll die");
   - cutting with fixed fillers (final): invents nothing, but leaves some sentences as fragments.

10. **The TF-IDF judge is a secondary measure.** A review-level TF-IDF and logistic-regression classifier reaches test AUC 0.72, after removing two shortcuts (spoiler-warning phrases and reviewer identity). Its strongest features are words like `killed`, `died` and `ending`, so it rewards removing plot vocabulary whether or not the event survives. It preferred v0, which contradicts the direct removal check in finding 4, so we give it less weight.

## Limitations

- **The sentence labels come from an LLM.** Claude wrote them using the detector's own spoiler definition, which may favour the detector. A spot check of 10 reviews found one inconsistency, which was fixed (review r492640, sentence 11).
- **User spoiler tags are noisy.** By the LLM labels, only 58 of the 120 user-tagged reviews contain a spoiler sentence, while 10 of the 70 untagged ones do. Results that use the review-level tag (over-editing) inherit this noise.
- **The error analysis and retrieval check predate that one label fix**, so they count 65 spoilers in `annotation` rather than 64.
- **One model and one decoding setting:** Qwen2.5-7B-Instruct with greedy decoding throughout.
- **Prompts were developed only on `dev` and `guideline`**, never on the test sets.
- [examples.md](examples.md) quotes short excerpts of IMDb reviews from the IMDb Spoiler Dataset.

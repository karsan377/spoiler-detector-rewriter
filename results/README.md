# Results so far (7 Dec 2026)

Report-ready tables, figures and examples. Everything except this file is generated from the saved runs by `python scripts/make_results.py`; re-run it after any new run (after `scripts/evaluate.py` on that run).

| File | What it shows |
|---|---|
| [tables.md](tables.md) | all tables below, with bootstrap 95% CIs; one CSV per table in `tables/` |
| [examples.md](examples.md) | before/after sentences: successes and each failure type |
| `figures/dev_detection_by_version.png` | prompt tuning: share of sentences flagged on spoiler vs non-spoiler reviews, v0 to v7 |
| `figures/test_conditions.png` | test set, the four conditions, v0 vs final prompts: spoiler removed, words kept, over-editing |
| `figures/annotation_detection.png` | sentence-level precision, recall and F1 per detection context, v0 vs final |
| [annotation.md](annotation.md) | detection against the sentence labels, and annotator agreement |
| `figures/rewriter_tradeoff.png` | rewriter versions: spoiler removal vs words kept |

## Which numbers are final

| Result | Data | Status |
|---|---|---|
| Synopsis overlap doesn't detect spoilers | val split | final |
| Judge quality | test split | final |
| Four conditions on the test sets | `auto` (500), `annotation` (60) | final: both the v0 run and the final-prompt run (`outputs/runs/final`) |
| Prompt tuning, detection and rewriting | `dev` (200 val-split reviews) | development results; they explain the design choices and are not the headline numbers |
| Detection precision/recall/F1 | `annotation` | against **Claude's (LLM) sentence labels** ([annotation.md](annotation.md), `python scripts/score_annotation.py`); switches to human majority vote automatically once any human sheet is complete |
| Sentiment kept, BERTScore, perplexity | both test sets, both runs | final (`scripts/quality_metrics.py`, `quality` table) |
| Error analysis, retrieval check | `annotation` | final, categories and judgments by Claude ([error_analysis.md](error_analysis.md), `retrieval_check` table) |

## Main findings

1. **Word overlap with the synopsis doesn't find spoilers.** Sentence-level AUC is 0.52-0.53 against the IMDb label, because non-spoiler reviews retell the premise and name the characters too. This motivates using a language model that reads the plot (`synopsis_overlap` table).
2. **The judge.** TF-IDF + logistic regression reaches test AUC 0.72 after removing two shortcuts: spoiler-warning phrases and reviewer identity. Its top features (`killed`, `died`, `ending`) mean it can't tell a targeted edit from a blanket one, so it is a rough measure of spoiler removal (`judge` table).
3. **Detection against the sentence labels (`annotation` set).** Tuning raised precision in every context (none 0.22 → 0.29, summary 0.26 → 0.32, retrieval 0.21 → 0.28) and lowered recall (0.54 → 0.46, 0.57 → 0.48, 0.81 → 0.63); F1 rose in all three (0.31 → 0.35, 0.35 → 0.39, 0.34 → 0.39). Plot context helps: summary and retrieval beat no context on F1, and retrieval has by far the highest recall (it misses the fewest spoilers) at similar precision (annotation.md, figure `annotation_detection.png`).
4. **Four conditions on the test set (`auto`, 500 reviews), v0 → final prompts.**
   - Over-editing fell: share of IMDb non-spoiler reviews edited went 57% → 44% (none), 50% → 40% (summary), 81% → 46% (retrieval).
   - Words kept rose: rewriting conditions keep 95-97% (was 90-95%); deletion keeps 86% (was 80%).
   - The judge's spoiler-probability drop fell (deletion 0.093 → 0.068; rewriting 0.03-0.06 → 0.014-0.023), because fewer sentences are flagged and the rewriter cuts only the quoted span. The judge is a bag of words, so this measures how much plot vocabulary was removed, not whether the spoiler was.
   - Deletion always removes the most by the judge and keeps the fewest words; retrieval is the strongest rewriting condition on the judge (`test_conditions` table and figure).
   - On `annotation`, flag rates separate spoiler from non-spoiler reviews poorly (review AUC 0.40-0.63), but its 10 non-spoiler reviews were chosen for heavy plot talk, the hardest case (`test_detection`).
5. **Prompt tuning halved flags on non-spoiler reviews.** Dev-set changes from v0 to v7, by detection context:

   | Context | Clean sentences flagged | Clean reviews with any flag |
   |---|---|---|
   | none | 14% → 7% | 41% → 36% |
   | summary | 12% → 5% | 40% → 27% |
   | retrieval | 22% → 7% | 67% → 35% |

   Requiring each flag to state the event it reveals (v2) and to quote the sentence (v3) gave the largest gains. The separation between spoiler and non-spoiler reviews improved only slightly: review AUC went from 0.65 to 0.68 for retrieval (`dev_detection_by_version`, figure `dev_detection_by_version.png`).
6. **The rewriter has a three-way trade-off.** Across the versions, no rewriter managed all three of: removing the spoiler, keeping the reviewer's words, and staying grammatical.
   - **Free whole-sentence rewriting (v0):** fluent, but it softens opinions and sometimes keeps the spoiler in vaguer words ("Swayze is killed" → "Swayze meets an unfortunate end").
   - **Minimal-edit prompts (v4, v5):** keep 98-99% of words, but barely remove anything.
   - **Cutting out the quoted spoiler, with the model writing the filler (v7):** the model invented new events ("He'll get mauled by a grizzly bear" → "He'll die").
   - **Fixed fillers (current):** nothing is invented, but some sentences become fragments.

   See `dev_rewriter_by_version`, figure `rewriter_tradeoff.png`, and examples.md.

7. **Quality metrics put numbers on the trade-off** (`quality` table, `auto` set, edited reviews only, v0 → final):
   - Meaning kept: BERTScore F1 rose for every rewriting condition (review-only 0.83 → 0.89, summary 0.84 → 0.90, retrieval 0.80 → 0.88). Deletion is lowest (0.74 → 0.76).
   - Sentiment is barely touched: the positive/negative label survives in 94-96% of rewritten reviews in both runs; deletion changes it most (88-91%).
   - Fluency went the other way: v0's paraphrases were *more* fluent than the originals (GPT-2 perplexity ratio of rewritten sentences 0.86-0.89), while the final cut-and-fill sentences are less fluent (1.28-1.33). This is the grammar cost of keeping the reviewer's words and cutting out the spoiler.
8. **Errors** ([error_analysis.md](error_analysis.md)): 52% of false flags retell the premise or first act despite the summary in context; 28% are opinions. Of missed spoilers, 47% sit inside an opinion, complaint or plot-hole question, and 29% presuppose a twist the detector already flagged elsewhere.
9. **Retrieval rarely surfaces the spoiled event** (`retrieval_check`): the top TF-IDF passage describes it for 38% of labelled spoiler sentences, dense retrieval for 31%, either for 49%. This caps what the retrieval condition can gain.

## Caveats to state in the report

- Prompts were tuned only on `dev` and `guideline`, never on the test sets.
- Sentence labels on the `annotation` set were written by Claude (Anthropic's LLM), following the detector's spoiler definition (`SPOILER_DEFINITION` in `src/spoilers/prompts.py`), with each movie's premise as context. They are an LLM reference, not human annotation, and must be described that way. Sharing the definition with the detector may favour it. Claude found spoiler sentences in only 25 of the 50 reviews IMDb users tagged as spoilers: user tags are a noisy label.
- The other detection numbers use the review-level IMDb label as a proxy. A spoiler review still has mostly non-spoiler sentences, so a perfect detector would not flag 100% of them.
- One model throughout: Qwen2.5-7B-Instruct, greedy decoding, on Nautilus.
- examples.md quotes short excerpts of IMDb reviews (IMDb Spoiler Dataset, Kaggle).

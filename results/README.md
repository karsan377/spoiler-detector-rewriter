# Results so far (7 Dec 2026)

Report-ready tables, figures and examples. Everything except this file is generated from the saved runs by `python scripts/make_results.py`; re-run it after any new run (after `scripts/evaluate.py` on that run).

| File | What it shows |
|---|---|
| [tables.md](tables.md) | all tables below, with bootstrap 95% CIs; one CSV per table in `tables/` |
| [examples.md](examples.md) | before/after sentences: successes and each failure type |
| `figures/dev_detection_by_version.png` | prompt tuning: share of sentences flagged on spoiler vs non-spoiler reviews, v0 to v7 |
| `figures/test_conditions.png` | test set, the four conditions: spoiler removal vs words kept |
| `figures/rewriter_tradeoff.png` | rewriter versions: spoiler removal vs words kept |

## Which numbers are final

| Result | Data | Status |
|---|---|---|
| Synopsis overlap doesn't detect spoilers | val split | final |
| Judge quality | test split | final |
| Four conditions on the test sets | `auto` (500), `annotation` (60) | **v0 prompts**: the first run, before tuning; to be re-run with the final prompts |
| Prompt tuning, detection and rewriting | `dev` (200 val-split reviews) | development results; they explain the design choices and are not the headline numbers |
| Detection precision/recall/F1 | `annotation` | against **Claude's (LLM) sentence labels** ([annotation.md](annotation.md), `python scripts/score_annotation.py`); switches to human majority vote automatically once any human sheet is complete |
| Sentiment kept, BERTScore, perplexity | | **missing**: GPU metrics not run yet |

## Main findings

1. **Word overlap with the synopsis doesn't find spoilers.** Sentence-level AUC is 0.52-0.53 against the IMDb label, because non-spoiler reviews retell the premise and name the characters too. This motivates using a language model that reads the plot (`synopsis_overlap` table).
2. **The judge.** TF-IDF + logistic regression reaches test AUC 0.72 after removing two shortcuts: spoiler-warning phrases and reviewer identity. Its top features (`killed`, `died`, `ending`) mean it can't tell a targeted edit from a blanket one, so it is a rough measure of spoiler removal (`judge` table).
3. **Conditions, first test run (v0 prompts).** Deleting flagged sentences drops the judge's spoiler probability most (0.093 on `auto`) but keeps only 80% of words. Rewriting keeps 90-95% of words but drops the probability by only 0.03-0.06. Retrieval context gives the largest drop among the rewriting conditions (0.055), but it flags the most sentences: it edited 81% of non-spoiler reviews (`test_conditions`, figure `test_conditions.png`).
4. **v0 over-flagged.** On `auto`, 50-81% of IMDb non-spoiler reviews were edited. On `annotation`, flag rates are the same for spoiler and non-spoiler reviews (review AUC about 0.5), but its 10 non-spoiler reviews were deliberately chosen for heavy plot talk (`test_detection`).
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

## Caveats to state in the report

- Prompts were tuned only on `dev` and `guideline`, never on the test sets.
- Sentence labels on the `annotation` set were written by Claude (Anthropic's LLM), following the detector's spoiler definition (`SPOILER_DEFINITION` in `src/spoilers/prompts.py`), with each movie's premise as context. They are an LLM reference, not human annotation, and must be described that way. Sharing the definition with the detector may favour it. Claude found spoiler sentences in only 25 of the 50 reviews IMDb users tagged as spoilers: user tags are a noisy label.
- The other detection numbers use the review-level IMDb label as a proxy. A spoiler review still has mostly non-spoiler sentences, so a perfect detector would not flag 100% of them.
- One model throughout: Qwen2.5-7B-Instruct, greedy decoding, on Nautilus.
- examples.md quotes short excerpts of IMDb reviews (IMDb Spoiler Dataset, Kaggle).

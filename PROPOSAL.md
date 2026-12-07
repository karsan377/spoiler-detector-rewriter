# Project Proposal: Spoiler Removal via Plot-Conditioned Rewriting

## 1. Motivation / Research Question

User-generated reviews on social media and review platforms are important for shaping public opinion and decision making, offering appraisals of acting, plot, pacing, and visual effects. But reviews and movie comments often contain spoiling elements that diminish the surprise factor and enjoyment of a movie for prospective viewers. Existing approaches focus on detecting spoilers and then hiding or flagging entire reviews, which protects readers but discards the reviewer's opinion along with the spoiler. To what extent can a language model conditioned on plot synopses/summaries accurately censor and rewrite spoiler comments while preserving the original critique, sentiment, and readability of the original message?

## 2. Brief Lit Review

Renghe et al., Content Recommendation System Using Sentiment Analysis and Spoiler Detection. International Journal for Multidisciplinary Research (IJFMR), 6(2), 1–10.

Renghe, Udamale, Vaidya, and Halbe develop a web app ("En-List") that combines movie recommendations with sentimental analysis and spoiler detection to improve the user viewing experience. Using the same Kaggle IMDb Spoiler Dataset by Misra along TMDB metadata, the authors implement pipelines to evaluate user reviews scraped for movies and TV series. In particular, they deployed two distinct neural network architectures. For sentiment analysis, they used a fine-tuned DistilBERT model trained with binary cross-entropy loss. This model achieved 95.77% training accuracy and 87.05% validation accuracy over three epochs. For spoiler detection, they used a sequential model built with Keras. It consisted of an initial embedding layer of GloVe word vectors, two Bidirectional Long Short-Term Memory (BiLSTM) layers, and a final sigmoid output layer. The spoiler detection model achieved an accuracy of 76.06%. To further safeguard against spoilers, the team tweaked the model to prioritize recall and minimize false negatives by lowering the classification decision threshold to 0.195. In addition to these networks, the team designed a frontend interface to mark spoilers on the display-end.

Wan, M., Misra, R., Nakashole, N., & McAuley, J. (2019). Fine-Grained Spoiler Detection from Large-Scale Review Corpora. In Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics (ACL), pages 2605–2610.

Wan et al. attempt spoiler detection at a finer, sentence-level granularity. They introduce a large-scale corpus with over 17 million book reviews from Goodreads with user-labelled sentence tags. To detect spoiler sentences within reviews, they authors created SpoilerNet, a neural network architecture that integrates both word- and sentence-level bidirectional encoders with attention. The model also ties in DF-IDF to represent domain-specific features and to quantify keywords. Their model significantly outperformed traditional classifiers such as SVMs, CNNs, and RNNs in both precision and AUC. One limitation of the framework is that its attention model captures dependencies within reviews but lacks external understanding. Therefore, this solution remains bound to a binary classification problem and is not able to satisfy the generative aspect we are seeking.

## 3. Overview of Methods (Data/Models) & Planned Analysis

We will be testing whether or not retrieving relevant plot details helps a language model to remove spoilers from IMDb reviews while also preserving the original opinions and readability. We will use the IMDb Spoiler Dataset (https://www.kaggle.com/datasets/rmisra/imdb-spoiler-dataset/data). The dataset contains 573,913 reviews, including 150,924 marked as containing spoilers. We will join reviews to metadata using movie_id and sample from the 1,339 movies with both a nonempty plot summary and a nonempty synopsis. The shorter summary will provide context about the premise of the movie, while the larger synopsis will help the model to identify events a review may be spoiling.

Because the dataset's is_spoiler field applies to whole reviews, we will create sentence-level annotations for a small evaluation set. We aim to sample around 60 reviews from several films, including about 50 flagged reviews and 10 unflagged. Group members will then independently annotate the original reviews and resolve disagreements before evaluating model outputs. We will mark a sentence as spoiling if it reveals or strongly implies a major plot event beyond the premise. The verified spoiler-free reviews will help us to measure how often our model edits text unnecessarily. We will use separate movies to develop the prompts and annotation guidelines.

We will be using one fine-tuned language model in a two-stage pipeline. First, the model will identify spoiler sentences in the context of the review. Then, it will rewrite the flagged sentences to remove revealing details, while still keeping the original points of the reviewer.

We will compare four conditions on the same reviews:

- **Sentence deletion:** Remove sentences flagged by the review-only model. This provides a baseline measuring how much of the original review survives simple deletion.
- **Review-only rewrite:** Detect and rewrite spoilers using the review text alone.
- **Summary-only rewrite:** Give the model the review and the movie's plot summary during detection and rewrite.
- **Retrieval-assisted rewriting:** Same as summary-only, but during detection, split the movie's synopsis into passages and retrieve the most relevant passages for each review sentence. The rewrite step receives the flagged sentence, the original, and short summary.

We will compare summary-only and retrieval-assisted rewriting to see the effects of having the synopsis passages. For spoiler detection, we will report sentence-level precision and recall against the human annotations. For the final outputs, group members who do not know which system produced each version will judge three outcomes: whether the edited review has spoilers, whether it preserves the original opinions, and whether it is readable. We will report each outcome separately and preserve the original review. We will also examine examples where systems miss an implied spoiler, remove useful opinions, or add extra opinions.

## 4. Discussion of Possible Outcomes

We expect that retrieval will help the most with indirect spoilers. A review may hint at an event without naming it, and a relevant synopsis can help the model understand what the review is revealing. If retrieval-assisted rewriting leaves fewer spoilers than summary-only rewriting while also preserving original opinions, that would support using synopsis retrieval for spoiler detection. If both conditions perform similarly, we will inspect the retrieved passages to see whether they missed the relevant event or whether the review and short summary had already given the model enough context.

Retrieval could also make the system too aggressive. For example, a sentence about an actor's performance may mention a character who is part of a revealing synopsis passage, leading the model to give a false flag. If retrieval reduces the number of spoilers but also reduces opinion preservation, we will see whether the detector flagged too many sentences or whether the rewriter removes too much. The spoiler-free reviews will help us see how often that behavior affects reviews that don't need edits.

The deletion baseline will show when rewriting adds value. If rewriting preserves more of the original critique at a similar rate of spoiler removal, it would support editing sentences that mix opinion with plot details. If deletion leaves fewer spoilers, the error analysis can show what details the rewrites still reveal and whether the extra critique they preserve comes at the cost of spoilers.

## 5. Planned Contributions

With this project we aim to make four main contributions.

First, we treat spoilers as rewriting text under constraints rather than as classification. Previous works on this subject focus on either flagging or hiding the entire review (Renghe et al.) or individual sentences (Wan et al.). While this protects users from spoilers, it can often mask the reviewer's opinion of non-spoiler attributes, like acting or pacing, that are essential to reviews. So, we define our objective as follows: given a review and the item's plot information, produce a version that keeps the critique, sentiment, and readability of the original review while removing spoilers for potential viewers.

Second, we aim to build on Pryzant et al.'s detect-and-rewrite framework and adapt it for spoilers, using plot text as outside knowledge. A limitation of SpoilerNet is that it has no understanding of the movie beyond the review. Our dataset provides two data points for each movie: a spoiler-free plot summary and a synopsis with spoilers. This contrast helps us find spoiler sentences even though the is_spoiler label only marks whole reviews, not individual sentences.

Third, we propose a three-way framework for evaluating our model:

- **Spoiler removal:** the fraction of the review that a separately trained spoiler classifier flags, alongside how much each rewrite overlaps with information found in the synopsis.
- **Critique:** whether a sentiment analysis gives the original and rewritten review the same score. We also want to see whether the rewrite aligns with the user's rating.
- **Readability:** perplexity score on the output to measure coherence, and a semantic similarity test to measure how much meaning persists compared to the original.

Taken together, these measures let us quantify the trade-offs the system makes in the process of removing spoilers.

Finally, we plan to release the paired reviews that our pipeline produces. To our knowledge, no existing system does this. This dataset can therefore serve as a starting point for training and evaluating more supervised models in the future.

## 6. Individual Contributions

- Josh: Part 1
- Karthik: Part 2
- Marcos: Parts 3 and 4
- Achintya: Part 5

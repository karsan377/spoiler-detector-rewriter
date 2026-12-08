# Error analysis: detector, final prompts, summary context, annotation set

Every detector error against the reference sentence labels (written by Claude, an LLM), sorted into categories by hand by Claude. Per-sentence categories: `tables/error_analysis.csv`. 96 sentences flagged: 31 correct, 65 false positives; 34 labelled spoilers missed.

## False positives (65): flagged, but not a spoiler

| Category | Count | Share |
|---|---|---|
| premise or setup retold | 34 | 52% |
| opinion or comment with no plot event | 18 | 28% |
| vague hint (says there is a twist or ending, not what it is) | 7 | 11% |
| real-world history | 2 | 3% |
| borderline: minor scene detail or context next to a spoiler | 4 | 6% |

Over half the false positives retell the premise or the first act, even though the detector is given the plot summary in this condition. The summaries are short and sometimes garbled (Batman Returns), so the model cannot always tell which events are setup. Most of the rest are opinions or vague hints, the categories prompt tuning targeted; they fell from v0 but did not vanish.

Examples:

*Premise retold* (Ghost: the murder is in the plot summary):
> One night he gets shot in a mugging.

*Opinion with no event:*
> That in the end is what ruins this film.

*Vague hint:*
> Revelation of the third man's identity was underwhelming, without imagination.

## False negatives (34): spoilers the detector missed

| Category | Count | Share |
|---|---|---|
| spoiler inside an opinion, critique or rhetorical question | 16 | 47% |
| presupposes a twist instead of stating it | 10 | 29% |
| plain plot retelling missed | 8 | 24% |

Missed spoilers are mostly not plain plot summaries. Half sit inside an opinion, a complaint, a plot-hole question or a comparison, which is exactly where the prompt warns spoilers hide. Another third presuppose a twist instead of stating it: once the detector has flagged the twist in one sentence, it rarely flags later sentences that only make sense if you know it. The answers were not truncated (checked): the detector is selective, not cut off. Two long, spoiler-dense Third Man reviews account for 15 of the 34 misses.

Examples:

*Inside a plot-hole question:*
> Not that Harry Lime wouldn't have wanted to fake his own death, but why didn't anyone who attended his funeral realize that it wasn't Harry in the coffin?

*Presupposes the twist* (only makes sense if Harry is alive):
> First, his meeting with Harry at the giant Ferris wheel demonstrates Harry's disregard for Anna  a former girl friend -- as simply a means to an end, like all the ant-like people Harry dismissively i…

*Inside an opinion:*
> And about Batman in this film: he kills !!

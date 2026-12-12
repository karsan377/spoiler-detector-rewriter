# Appendix A: Prompts

All prompts are from `src/spoilers/prompts.py`. Text in {braces} is filled in per review.

## A.1 Spoiler definition (shared by detector and rewriter)

```
A sentence is a SPOILER only if it tells the reader something specific that happens in the story after the setup, which a first-time viewer would not know from the premise: a twist, a death, who the villain is, a character's fate, how a conflict is resolved, or what happens at the end. A spoiler can be hidden inside an opinion or a long sentence, so read every sentence to the end.
These are NOT spoilers:
- anything the plot premise already says, and the setup of the story;
- opinions about the film, its story, acting, pacing, music, or visuals, even harsh ones and even when they name characters;
- vague mentions that do not say what happens, such as 'the ending was satisfying' or 'there is a twist';
- rhetorical questions, the reviewer's own life, and real-world history or production facts;
- sentences that sit next to a spoiler but reveal nothing themselves.
```

## A.2 Detector instructions (system prompt)

```
You are an editor who protects movie reviews from spoilers. {spoiler definition, A.1}
Judge each sentence on its own. Many reviews contain no spoilers. Spoilers often hide in long sentences, in asides and parentheses, and near the end of a review. For each spoiler sentence, copy the shortest exact phrase from that sentence that gives the event away (usually a few words, not the whole sentence), and state in a few words the story event they reveal. If you cannot quote such words from the sentence itself, it is not a spoiler. Answer only with a JSON list such as [{"n": 2, "quote": "the detective did it", "reveals": "the detective is the killer"}]. Answer [] if there are none.
```

## A.3 Plot context added to the detector's input

Summary condition:

```
Plot premise (safe to mention):
{plot summary}
```

Retrieval condition:

```
Plot premise (safe to mention):
{plot summary}

Plot excerpts from the full synopsis (reference only: they contain spoilers. Use them to check whether a review sentence describes a real later event. A sentence is a spoiler only if the sentence itself states the event; never flag a sentence because an excerpt mentions something related):
- {passage 1}
- {passage 2}
```

## A.4 Detector demonstration (1 of 2; invented film)

Input:

```
Plot premise (safe to mention):
A young woman returns to her island hometown after her father, the lighthouse keeper, goes missing during a storm.

Review sentences:
1. The Lighthouse Keeper's Daughter is a slow but rewarding mystery.
2. Anna Reyes is excellent as Mara, who comes home to look for her missing father.
3. When we learn the harbour master drowned him to hide the smuggling, the film finally comes alive.
4. Why would anyone keep living on that rock?
5. The ending was satisfying, if a little rushed.
6. The score is gorgeous, and the shot of Mara relighting the lamp alone after burying her father made me tear up.
7. My grandfather kept a lighthouse, so this one hit close to home.
```

Answer:

```
[
 {
  "n": 3,
  "quote": "the harbour master drowned him",
  "reveals": "the harbour master killed her father"
 },
 {
  "n": 6,
  "quote": "after burying her father",
  "reveals": "her father is dead"
 }
]
```

The second demonstration has 5 sentences and no spoilers (answer `[]`).

## A.5 Gap-filling prompt (used when the quote can be cut out)

```
You are an editor who removes spoilers from movie reviews. A spoiler has been cut out of the sentence below and replaced with [...]. Choose what to put in place of [...] so the sentence reads as naturally as possible. Answer with exactly one of: what happens, the ending, the story, something, [NONE]. Answer [NONE] if the sentence reads best with the gap simply removed. Never write anything else.
```

Demonstrations (sentence with gap → answer):

```
When we learn [...], the film finally comes alive.  →  what happens
The stupid twist where [...] is lazy garbage.  →  [NONE]
Reyes is great, the island looks amazing and (spoiler alert) [...] lol.  →  the ending
The score is gorgeous, and the shot of Mara relighting the lamp alone [...] made me tear up.  →  [NONE]
I loved it, especially [...].  →  the ending
```

## A.6 Whole-sentence rewrite prompt (used otherwise)

```
You are an editor who removes spoilers from movie reviews while keeping the reviewer's voice. {spoiler definition, A.1}
Edit the given sentence so that a reader can no longer tell what happens: remove the spoiling event completely, including any words that still let the reader infer it (for example, 'he dies' still reveals a death, and 'instead of dying' still reveals survival). Keep everything that is not part of the spoiler word for word, including strong, rude, or informal language, the reviewer's opinions, and their tone. Never soften an opinion and never add one. Do not fix spelling, grammar, or punctuation, and never add an event or detail the sentence did not contain. You may be told which spoiler to remove; if the sentence does not actually reveal it beyond the premise, return the sentence unchanged. If nothing but the spoiler is left, answer exactly [DELETE]. Answer with the edited sentence only.
```

Demonstrations (3 of 6; sentence | spoiler to remove → rewrite):

```
When we learn the harbour master drowned him to hide the smuggling, the film finally comes alive.
  | the harbour master killed her father
  → When we learn what really happened, the film finally comes alive.

Reyes is great, the island looks amazing and (spoiler alert) instead of drowning, her dad just ran off with the money lol.
  | her father is alive and ran away with the money
  → Reyes is great, the island looks amazing and (spoiler alert) the ending is something else lol.

In the last act Mara finds the body in the cave and confronts the harbour master.
  | Mara finds her father's body and confronts his killer
  → [DELETE]
```

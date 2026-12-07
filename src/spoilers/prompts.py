"""Prompts for the two pipeline stages: sentence-level detection and rewriting.

The same instruction-tuned model runs both stages. What changes between
conditions is the plot context it sees:
- none:      the review alone
- summary:   the review plus the short, premise-level plot summary
- retrieval: the review plus synopsis passages retrieved per sentence

Few-shot demonstrations use an invented film so no real movie is spoiled and no
evaluation movie leaks into the prompt. Replace or extend them with examples the
group writes from the guideline-split movies.
"""

from __future__ import annotations

import json
import re

CONTEXT_MODES = ("none", "summary", "retrieval")

SPOILER_DEFINITION = (
    "A sentence is a SPOILER only if it tells the reader something specific that happens in the "
    "story after the setup, which a first-time viewer would not know from the premise: a twist, "
    "a death, who the villain is, a character's fate, how a conflict is resolved, or what "
    "happens at the end. A spoiler can be hidden inside an opinion or a long sentence, so read "
    "every sentence to the end.\n"
    "These are NOT spoilers:\n"
    "- anything the plot premise already says, and the setup of the story;\n"
    "- opinions about the film, its story, acting, pacing, music, or visuals, even harsh ones "
    "and even when they name characters;\n"
    "- vague mentions that do not say what happens, such as 'the ending was satisfying' or "
    "'there is a twist';\n"
    "- rhetorical questions, the reviewer's own life, and real-world history or production "
    "facts;\n"
    "- sentences that sit next to a spoiler but reveal nothing themselves."
)

_DETECT_SYSTEM = (
    "You are an editor who protects movie reviews from spoilers. " + SPOILER_DEFINITION + "\n"
    "Judge each sentence on its own. Many reviews contain no spoilers. Spoilers often hide in "
    "long sentences, in asides and parentheses, and near the end of a review. "
    "For each spoiler sentence, copy the shortest exact phrase from that sentence that gives the "
    "event away (usually a few words, not the whole sentence), and state in a few words the story event they reveal. If you cannot quote such "
    "words from the sentence itself, it is not a spoiler. Answer only with a JSON list such as "
    '[{"n": 2, "quote": "the detective did it", "reveals": "the detective is the killer"}]. '
    "Answer [] if there are none."
)

_REWRITE_SYSTEM = (
    "You are an editor who removes spoilers from movie reviews while keeping the reviewer's "
    "voice. " + SPOILER_DEFINITION + "\n"
    "Edit the given sentence so that a reader can no longer tell what happens: remove the "
    "spoiling event completely, including any words that still let the reader infer it (for "
    "example, 'he dies' still reveals a death, and 'instead of dying' still reveals survival). "
    "Keep everything that is not part of the spoiler word for word, including strong, rude, or "
    "informal language, the reviewer's opinions, and their tone. Never soften an opinion and "
    "never add one. Do not fix spelling, grammar, or punctuation, and never add an event or "
    "detail the sentence did not contain. You may be told which spoiler to remove; if the "
    "sentence does not actually reveal it beyond the premise, return the sentence unchanged. If "
    "nothing but the spoiler is left, answer exactly [DELETE]. Answer with the edited sentence "
    "only."
)

_INFILL_SYSTEM = (
    "You are an editor who removes spoilers from movie reviews. A spoiler has been cut out of "
    "the sentence below and replaced with [...]. Choose what to put in place of [...] so the "
    "sentence reads as naturally as possible. Answer with exactly one of: what happens, the "
    "ending, the story, something, [NONE]. Answer [NONE] if the sentence reads best with the "
    "gap simply removed. Never write anything else."
)

# The only fillers accepted. Anything else the model writes (it invents events, e.g.
# "he'll die" or "she faked her death", when allowed free text) is treated as [NONE].
ALLOWED_FILLERS = ("what happens", "the ending", "the story", "something")

# (sentence with the spoiler cut out, words to put in the gap)
_INFILL_FEWSHOT = [
    ("When we learn [...], the film finally comes alive.", "what happens"),
    ("The stupid twist where [...] is lazy garbage.", "[NONE]"),
    ("Reyes is great, the island looks amazing and (spoiler alert) [...] lol.", "the ending"),
    ("The score is gorgeous, and the shot of Mara relighting the lamp alone [...] made me tear up.", "[NONE]"),
    ("I loved it, especially [...].", "the ending"),
]
MASK = "[...]"


def mask_quote(sentence: str, quote: str | None, max_share: float = 0.9) -> str | None:
    """The sentence with the quoted spoiler replaced by [...], or None when the quote is not
    an exact (case-insensitive) substring or covers nearly the whole sentence."""
    if not quote or not quote.strip():
        return None
    q = quote.strip().strip(".")
    start = sentence.lower().find(q.lower())
    if start < 0 or len(_WORD.findall(q.lower())) >= max_share * len(_WORD.findall(sentence.lower())):
        return None
    return sentence[:start] + MASK + sentence[start + len(q):]


def infill_messages(masked: str) -> list[dict]:
    """Ask only for the words that fill the gap; the code splices them in (see splice_infill),
    so every word outside the gap is kept exactly."""
    messages = [{"role": "system", "content": _INFILL_SYSTEM}]
    for gapped, filler in _INFILL_FEWSHOT:
        messages.append({"role": "user", "content": f"Sentence with the spoiler cut out:\n{gapped}"})
        messages.append({"role": "assistant", "content": filler})
    messages.append({"role": "user", "content": f"Sentence with the spoiler cut out:\n{masked}"})
    return messages


def parse_infill(text: str) -> str:
    """The gap filler: one of ALLOWED_FILLERS, or '' for [NONE] and anything else."""
    line = (text or "").strip().splitlines()[0] if (text or "").strip() else ""
    line = re.sub(r"[\[\]\"'.]", "", line).strip().lower()
    return line if line in ALLOWED_FILLERS else ""


def splice_infill(masked: str, filler: str) -> str | None:
    """Put the filler into the gap and tidy spacing and punctuation. None if nothing is left."""
    out = masked.replace(MASK, filler)
    out = re.sub(r"\(\s*\)", "", out)  # an emptied parenthesis
    out = re.sub(r"\s+([,.;:!?)])", r"\1", out)
    out = re.sub(r"([,;:])\s*([,;:.!?])", r"\2", out)  # ", ." -> "."
    # A conjunction or preposition left dangling before the end or a comma: "and." -> "."
    out = re.sub(r"\s+(?:and|but|or|so|where|when|that|which|with|to|of|after|before|until|then)\s*([,.;:!?]|$)",
                 r"\1", out, flags=re.I)
    out = re.sub(r"\s+([,.;:!?)])", r"\1", out)
    out = re.sub(r"([,;:])\s*([,;:.!?])", r"\2", out)  # again, after the dangling-word removal
    out = re.sub(r"\s{2,}", " ", out).strip()
    out = re.sub(r"^[,;:\s]+", "", out)
    if len(_WORD.findall(out.lower())) < 2:
        return None
    return out[0].upper() + out[1:] if out[0].islower() and masked.strip()[0].isupper() else out


# Invented films, so no real movie is spoiled and no evaluation movie leaks into the prompt.
_FEWSHOT_PREMISE = (
    "A young woman returns to her island hometown after her father, the lighthouse keeper, "
    "goes missing during a storm."
)
_FEWSHOT_PREMISE_2 = (
    "Two rival chefs are forced to share a kitchen when their restaurants merge, and must win a "
    "national cooking competition to save the business."
)

_DETECT_FEWSHOT = [
    {
        "premise": _FEWSHOT_PREMISE,
        "sentences": [
            "The Lighthouse Keeper's Daughter is a slow but rewarding mystery.",
            "Anna Reyes is excellent as Mara, who comes home to look for her missing father.",
            "When we learn the harbour master drowned him to hide the smuggling, the film finally comes alive.",
            "Why would anyone keep living on that rock?",
            "The ending was satisfying, if a little rushed.",
            "The score is gorgeous, and the shot of Mara relighting the lamp alone after burying her father made me tear up.",
            "My grandfather kept a lighthouse, so this one hit close to home.",
        ],
        "answer": [
            {"n": 3, "quote": "the harbour master drowned him", "reveals": "the harbour master killed her father"},
            {"n": 6, "quote": "after burying her father", "reveals": "her father is dead"},
        ],
    },
    {
        "premise": _FEWSHOT_PREMISE_2,
        "sentences": [
            "Absolute garbage.",
            "Two chefs who hate each other have to run one kitchen, and you can guess how that goes.",
            "The competition scenes drag on forever and the judges are cartoon villains.",
            "Is this really the best the writers could do?",
            "I'm a line cook and nothing about their kitchen looked real.",
        ],
        "answer": [],
    },
]

# (sentence, spoiler to remove, edited sentence)
_REWRITE_FEWSHOT = [
    (
        "When we learn the harbour master drowned him to hide the smuggling, the film finally comes alive.",
        "the harbour master killed her father",
        "When we learn what really happened, the film finally comes alive.",
    ),
    (
        "The score is gorgeous, and the shot of Mara relighting the lamp alone after burying her father made me tear up.",
        "her father is dead",
        "The score is gorgeous, and the shot of Mara relighting the lamp alone made me tear up.",
    ),
    (
        "The stupid twist where the harbour master turns out to be her uncle is lazy garbage.",
        "the harbour master is her uncle",
        "The stupid twist is lazy garbage.",
    ),
    (
        "Reyes is great, the island looks amazing and (spoiler alert) instead of drowning, her dad just ran off with the money lol.",
        "her father is alive and ran away with the money",
        "Reyes is great, the island looks amazing and (spoiler alert) the ending is something else lol.",
    ),
    (
        "Mara's island childhood is shown in some lovely flashbacks.",
        "Mara grew up on the island",
        "Mara's island childhood is shown in some lovely flashbacks.",
    ),
    (
        "In the last act Mara finds the body in the cave and confronts the harbour master.",
        "Mara finds her father's body and confronts his killer",
        "[DELETE]",
    ),
]


def _numbered(sentences: list[str]) -> str:
    return "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sentences))


def _context_block(mode: str, summary: str | None, passages: list[str] | None) -> str:
    if mode == "none":
        return ""
    if mode == "summary":
        return f"Plot premise (safe to mention):\n{summary}\n\n"
    if mode == "retrieval":
        excerpt = "\n".join(f"- {p}" for p in passages or [])
        return (
            f"Plot premise (safe to mention):\n{summary}\n\n"
            f"Plot excerpts from the full synopsis (reference only: they contain spoilers. Use "
            f"them to check whether a review sentence describes a real later event. A sentence "
            f"is a spoiler only if the sentence itself states the event; never flag a sentence "
            f"because an excerpt mentions something related):\n{excerpt}\n\n"
        )
    raise ValueError(f"unknown context mode: {mode}")


def detect_messages(sentences: list[str], mode: str, summary: str | None = None, passages: list[str] | None = None):
    messages = [{"role": "system", "content": _DETECT_SYSTEM}]
    for demo in _DETECT_FEWSHOT:
        demo_context = "" if mode == "none" else f"Plot premise (safe to mention):\n{demo['premise']}\n\n"
        messages.append({"role": "user", "content": f"{demo_context}Review sentences:\n{_numbered(demo['sentences'])}"})
        messages.append({"role": "assistant", "content": json.dumps(demo["answer"])})
    messages.append(
        {"role": "user", "content": f"{_context_block(mode, summary, passages)}Review sentences:\n{_numbered(sentences)}"}
    )
    return messages


def rewrite_messages(
    sentence: str,
    review_sentences: list[str],
    mode: str,
    summary: str | None = None,
    spoiler: str | None = None,
):
    """Rewrite one flagged sentence (used when its quote cannot be cut out; see infill_messages).

    `spoiler` is the detector's note on what the sentence reveals, when it gave one.

    The rewriter gets the premise but never the synopsis passages, even in the
    retrieval condition: passages help recognise spoilers, and giving them to the
    generator invites it to copy plot details back in.
    """
    rewrite_mode = "none" if mode == "none" else "summary"
    messages = [{"role": "system", "content": _REWRITE_SYSTEM}]
    for original, note, rewritten in _REWRITE_FEWSHOT:
        demo_context = "" if rewrite_mode == "none" else f"Plot premise (safe to mention):\n{_FEWSHOT_PREMISE}\n\n"
        messages.append(
            {"role": "user", "content": f"{demo_context}Spoiler to remove: {note}\n\nSentence to rewrite:\n{original}"}
        )
        messages.append({"role": "assistant", "content": rewritten})
    note_line = f"Spoiler to remove: {spoiler}\n\n" if spoiler else ""
    # The rest of the review is not shown: with it, the model copied other sentences' spoilers in.
    messages.append(
        {
            "role": "user",
            "content": (
                f"{_context_block(rewrite_mode, summary, None)}"
                f"{note_line}"
                f"Sentence to rewrite:\n{sentence}"
            ),
        }
    )
    return messages


_INT_LIST = re.compile(r"\[[\d,\s]*\]")


_N_FIELD = re.compile(r'"n"\s*:\s*(\d+)')
_FLAG = re.compile(r'"n"\s*:\s*(\d+)\s*,\s*"quote"\s*:\s*"((?:[^"\\]|\\.)*)"')
_WORD = re.compile(r"[a-z0-9']+")


_REVEALS = re.compile(r'"n"\s*:\s*(\d+)[^{}]*?"reveals"\s*:\s*"((?:[^"\\]|\\.)*)"')


def parse_flag_details(text: str, sentences: list[str] | None = None) -> dict[int, dict]:
    """Zero-based sentence index -> {"quote", "reveals"} from the detector, where given.
    Given the sentences, details follow their quotes the same way parse_detection's flags do."""
    text = text or ""
    notes = {int(n) - 1: note for n, note in _REVEALS.findall(text)}
    quoted = {int(n) - 1: q for n, q in _FLAG.findall(text)}
    details = {}
    for i in set(notes) | set(quoted):
        where = i
        if sentences is not None:
            if not 0 <= i < len(sentences):
                continue
            if i in quoted:
                where = locate_quote(quoted[i], sentences, i)
                if where is None:
                    continue
        details[where] = {"quote": quoted.get(i), "reveals": notes.get(i)}
    return details


def parse_spoiler_notes(text: str, sentences: list[str] | None = None) -> dict[int, str]:
    """Zero-based sentence index -> the detector's 'reveals' note, where it gave one."""
    return {i: d["reveals"] for i, d in parse_flag_details(text, sentences).items() if d["reveals"]}


def quote_overlap(quote: str, sentence: str) -> float:
    """Share of the quote's words that appear in the sentence."""
    q = _WORD.findall(quote.lower())
    if not q:
        return 0.0
    words = set(_WORD.findall(sentence.lower()))
    return sum(w in words for w in q) / len(q)


def quote_in_sentence(quote: str, sentence: str, min_overlap: float = 0.8) -> bool:
    """True if most of the quote's words appear in the sentence (tolerates small copy slips)."""
    return quote_overlap(quote, sentence) >= min_overlap


def locate_quote(quote: str, sentences: list[str], claimed: int, min_overlap: float = 0.8) -> int | None:
    """Zero-based index of the sentence the quote comes from: the claimed one if it matches,
    otherwise the best-matching sentence (the model sometimes numbers off by one), else None."""
    if quote_in_sentence(quote, sentences[claimed], min_overlap):
        return claimed
    scores = [quote_overlap(quote, s) for s in sentences]
    best = max(range(len(sentences)), key=scores.__getitem__)
    return best if scores[best] >= min_overlap else None


def parse_detection(text: str, n_sentences: int, sentences: list[str] | None = None) -> list[int] | None:
    """Parse the detector's answer into zero-based indices. Returns None if unparseable.

    Accepts '[{"n": 2, "quote": "...", "reveals": "..."}]', the same without "quote", and a
    plain list '[2, 5]'. Given the sentences, a flag is moved to the sentence its quote comes
    from, and dropped if the quote is in no sentence: the detector was describing something
    else, usually the synopsis.
    """
    text = text or ""
    quoted = {int(n): q for n, q in _FLAG.findall(text)}
    numbers = [int(n) for n in _N_FIELD.findall(text)]
    if numbers:
        keep = set()
        for n in numbers:
            if not 1 <= n <= n_sentences:
                continue
            if sentences is not None and n in quoted:
                where = locate_quote(quoted[n], sentences, n - 1)
                if where is not None:
                    keep.add(where)
                continue
            keep.add(n - 1)
        return sorted(keep)
    match = _INT_LIST.search(text or "")
    if not match:
        return None
    try:
        numbers = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return sorted({n - 1 for n in numbers if isinstance(n, int) and 1 <= n <= n_sentences})


def parse_rewrite(text: str) -> str | None:
    """Return the rewritten sentence, or None for [DELETE]."""
    text = (text or "").strip()
    first_line = text.splitlines()[0].strip().strip('"').strip() if text else ""
    if not first_line or "[DELETE]" in first_line.upper():
        return None
    return first_line

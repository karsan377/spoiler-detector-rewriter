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
    "A sentence is a SPOILER if it reveals, or strongly implies, a major plot event that a "
    "first-time viewer would not know from the premise: a twist, a death, the ending, who the "
    "villain is, or how the conflict is resolved. Describing the premise or setup is NOT a "
    "spoiler. Opinions about acting, pacing, music, visuals, or quality are NOT spoilers, even "
    "when they mention a character by name."
)

_DETECT_SYSTEM = (
    "You are an editor who protects movie reviews from spoilers. " + SPOILER_DEFINITION + " "
    "Answer only with a JSON list of the numbers of the spoiler sentences, for example [2, 5]. "
    "Answer [] if there are none."
)

_REWRITE_SYSTEM = (
    "You are an editor who removes spoilers from movie reviews while keeping the reviewer's "
    "voice. " + SPOILER_DEFINITION + " Rewrite the given sentence so that it reveals no plot "
    "event beyond the premise, but keeps every opinion, judgement, and the reviewer's tone. "
    "Keep it about the same length. Do not add opinions the reviewer did not express. If the "
    "sentence contains no opinion at all, answer exactly [DELETE]. Answer with the rewritten "
    "sentence only."
)

# Invented film: "The Lighthouse Keeper's Daughter".
_FEWSHOT_PREMISE = (
    "A young woman returns to her island hometown after her father, the lighthouse keeper, "
    "goes missing during a storm."
)

_DETECT_FEWSHOT = {
    "sentences": [
        "The Lighthouse Keeper's Daughter is a slow but rewarding mystery.",
        "Anna Reyes is excellent as Mara, who comes home to look for her missing father.",
        "When we learn the harbour master drowned him to hide the smuggling, the film finally comes alive.",
        "The final shot of Mara relighting the lamp alone made me tear up.",
        "The score is gorgeous and the island looks bleak in the best way.",
    ],
    "answer": [3, 4],
}

_REWRITE_FEWSHOT = [
    (
        "When we learn the harbour master drowned him to hide the smuggling, the film finally comes alive.",
        "Once the central mystery starts to unravel, the film finally comes alive.",
    ),
    (
        "The final shot of Mara relighting the lamp alone made me tear up.",
        "The final shot made me tear up.",
    ),
    (
        "In the last act Mara finds the body in the cave and confronts the harbour master.",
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
            f"Plot excerpts from the full synopsis (these contain spoilers; use them to recognise "
            f"what the review reveals, never copy them):\n{excerpt}\n\n"
        )
    raise ValueError(f"unknown context mode: {mode}")


def detect_messages(sentences: list[str], mode: str, summary: str | None = None, passages: list[str] | None = None):
    demo_context = "" if mode == "none" else f"Plot premise (safe to mention):\n{_FEWSHOT_PREMISE}\n\n"
    return [
        {"role": "system", "content": _DETECT_SYSTEM},
        {"role": "user", "content": f"{demo_context}Review sentences:\n{_numbered(_DETECT_FEWSHOT['sentences'])}"},
        {"role": "assistant", "content": json.dumps(_DETECT_FEWSHOT["answer"])},
        {"role": "user", "content": f"{_context_block(mode, summary, passages)}Review sentences:\n{_numbered(sentences)}"},
    ]


def rewrite_messages(
    sentence: str,
    review_sentences: list[str],
    mode: str,
    summary: str | None = None,
):
    """Rewrite one flagged sentence.

    The rewriter gets the premise but never the synopsis passages, even in the
    retrieval condition: passages help recognise spoilers, and giving them to the
    generator invites it to copy plot details back in.
    """
    rewrite_mode = "none" if mode == "none" else "summary"
    messages = [{"role": "system", "content": _REWRITE_SYSTEM}]
    for original, rewritten in _REWRITE_FEWSHOT:
        demo_context = "" if rewrite_mode == "none" else f"Plot premise (safe to mention):\n{_FEWSHOT_PREMISE}\n\n"
        messages.append({"role": "user", "content": f"{demo_context}Sentence to rewrite:\n{original}"})
        messages.append({"role": "assistant", "content": rewritten})
    review = " ".join(review_sentences)
    messages.append(
        {
            "role": "user",
            "content": (
                f"{_context_block(rewrite_mode, summary, None)}"
                f"Full review, for context:\n{review}\n\n"
                f"Sentence to rewrite:\n{sentence}"
            ),
        }
    )
    return messages


_INT_LIST = re.compile(r"\[[\d,\s]*\]")


def parse_detection(text: str, n_sentences: int) -> list[int] | None:
    """Parse '[2, 5]' into zero-based indices. Returns None if unparseable."""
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

"""Text cleaning, sentence splitting, and synopsis chunking.

Two properties of the IMDb Spoiler Dataset drive this module:
- Most plot summaries end with "Written by" and the author's email address.
  That attribution is stripped so it never reaches prompts or released data.
- Paragraph breaks were removed from reviews, so about half of them contain
  sentences glued together without a space ("life sentence.After opening").
  The splitter inserts the missing space before splitting.
"""

from __future__ import annotations

import re

_WRITTEN_BY = re.compile(r"\s*Written by\b.*\Z", flags=re.S)
_EMAIL = re.compile(r"\S+@\S+\.\S+")

# "word.Word" -> "word. Word". Lowercase or digit or closing quote/paren before the
# punctuation, uppercase after. Requiring a lowercase letter or digit before the dot
# avoids splitting initials ("U.S.A") and most abbreviations.
_GLUED = re.compile(r"([a-z0-9\)\"'])([.!?]+)([\"']?[A-Z])")

# Abbreviations that end with a period but do not end a sentence.
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e",
    "no", "vol", "approx", "dept", "est", "lt", "col", "gen", "sgt", "capt",
}

# Group 1 holds closing quotes/brackets, which stay with the sentence they close.
_BOUNDARY = re.compile(r"(?<=[.!?])([\"')\]]*)\s+(?=[\"'(\[]?[A-Z0-9])")
_WS = re.compile(r"\s+")


def clean_summary(text: str) -> str:
    """Remove the 'Written by <author>' attribution and any email addresses."""
    text = _WRITTEN_BY.sub("", text or "")
    text = _EMAIL.sub("", text)
    return _WS.sub(" ", text).strip()


def clean_review(text: str) -> str:
    """Normalise whitespace and re-insert spaces between glued sentences."""
    text = _GLUED.sub(r"\1\2 \3", text or "")
    return _WS.sub(" ", text).strip()


# Reviewers often label their own spoilers ("SPOILER ALERT", "no spoilers here").
# Those words are the strongest features for a review-level classifier, but they
# say nothing about whether the text actually reveals the plot, and a rewriter
# could fool a judge by deleting them. The judge sees text with them masked.
_SPOILER_WARNING = re.compile(
    r"\(?\*?\s*(?:\b(?:this\s+)?(?:review\s+|comment\s+)?(?:may|might|will|does\s+not|doesn't|could)\s+)?"
    r"(?:\bcontains?\s+)?"
    r"(?:\b(?:possible|potential|minor|major|mild|some|small|slight|no|heavy|big|huge)\s+)?"
    r"\bspoil(?:er|ers|ing|ed)?\b(?:\s+(?:alert|warning|ahead|free|below|follow|included))?"
    r"(?:\s*[!:.\-]+)?\s*\*?\)?",
    flags=re.I,
)
_WARNING_WORD = re.compile(r"\bwarnings?\b\s*[!:.\-]*", flags=re.I)


def mask_spoiler_warnings(text: str) -> str:
    """Remove self-declared spoiler labels so a judge must read the content."""
    text = _SPOILER_WARNING.sub(" ", text)
    text = _WARNING_WORD.sub(" ", text)
    return _WS.sub(" ", text).strip()


def split_sentences(text: str) -> list[str]:
    """Split cleaned text into sentences with a rule-based splitter.

    Rule-based rather than a trained splitter (e.g. NLTK punkt) so the output is
    deterministic and needs no model download inside cluster jobs.
    """
    text = clean_review(text)
    if not text:
        return []
    pieces: list[str] = []
    start = 0
    for match in _BOUNDARY.finditer(text):
        end = match.end(1)
        candidate = text[start:end].strip()
        last_word = candidate.rsplit(" ", 1)[-1].rstrip(".!?\"')]").lower()
        if candidate.endswith(".") and last_word in _ABBREVIATIONS:
            continue
        # A single capital letter before the period is usually an initial ("J. Smith").
        if re.search(r"(?:^|\s)[A-Z]\.$", candidate):
            continue
        pieces.append(candidate)
        start = match.end()
    tail = text[start:].strip()
    if tail:
        pieces.append(tail)
    return [p for p in pieces if p]


def chunk_passages(text: str, sentences_per_passage: int = 3, stride: int | None = None) -> list[str]:
    """Split a synopsis into passages of consecutive sentences.

    stride defaults to sentences_per_passage (no overlap). A smaller stride gives
    overlapping windows, which helps when an event spans a passage boundary.
    """
    sentences = split_sentences(text)
    if not sentences:
        return []
    stride = stride or sentences_per_passage
    passages = []
    for i in range(0, len(sentences), stride):
        window = sentences[i : i + sentences_per_passage]
        passages.append(" ".join(window))
        if i + sentences_per_passage >= len(sentences):
            break
    return passages

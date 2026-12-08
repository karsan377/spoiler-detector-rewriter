"""Check one review: is it a spoiler, which sentences spoil, and a spoiler-free version.

Same prompts and parsing as the experimental pipeline (src/spoilers/pipeline.py), applied to a
single review in memory instead of an eval set on disk. Used by scripts/check_review.py.
"""

from __future__ import annotations

from spoilers.llm import ChatModel
from spoilers.pipeline import PipelineConfig, retrieve_for_review
from spoilers.prompts import (
    detect_messages,
    infill_messages,
    mask_quote,
    parse_detection,
    parse_flag_details,
    parse_infill,
    parse_rewrite,
    rewrite_messages,
    splice_infill,
)
from spoilers.retrieval import PassageIndex
from spoilers.text import split_sentences


def check_review(
    model: ChatModel,
    text: str,
    mode: str = "summary",
    movie: dict | None = None,
    index: PassageIndex | None = None,
    cfg: PipelineConfig | None = None,
) -> dict:
    """Detect and rewrite spoilers in one review.

    mode: "none", "summary" or "retrieval" (the detection context, as in the experiments).
    movie: a record from data/processed/movies.jsonl, or {"summary": ...} for a movie outside
    the dataset; without one, only mode "none" is possible. retrieval also needs `index`.
    """
    cfg = cfg or PipelineConfig()
    sentences = split_sentences(text)
    summary = (movie or {}).get("summary")
    if mode != "none" and not summary:
        raise ValueError(f"mode {mode!r} needs a plot summary; use mode 'none' or give a movie")
    passages = None
    if mode == "retrieval":
        if index is None or "movie_id" not in movie:
            raise ValueError("mode 'retrieval' needs a movie from the dataset and a PassageIndex")
        passages = retrieve_for_review(index, {"movie_id": movie["movie_id"], "sentences": sentences}, cfg)

    raw = model.generate([detect_messages(sentences, mode, summary, passages)], cfg.detect_max_new_tokens)[0]
    flags = parse_detection(raw, len(sentences), sentences) or []
    details = parse_flag_details(raw, sentences)

    # Rewrite each flagged sentence exactly as pipeline.run_condition does.
    rewrite_mode = "none" if mode == "none" else "summary"
    jobs = []
    for i in flags:
        d = details.get(i, {})
        masked = mask_quote(sentences[i], d.get("quote"))
        conv = infill_messages(masked) if masked is not None else rewrite_messages(
            sentences[i], sentences, rewrite_mode, summary, d.get("reveals"))
        jobs.append((i, conv, masked))
    outs = model.generate([c for _, c, _ in jobs], cfg.rewrite_max_new_tokens) if jobs else []

    spoilers, rewritten = [], list(sentences)
    for (i, _, masked), out in zip(jobs, outs):
        new = splice_infill(masked, parse_infill(out)) if masked is not None else parse_rewrite(out)
        rewritten[i] = new
        spoilers.append({
            "sentence_number": i + 1,
            "sentence": sentences[i],
            "quote": details.get(i, {}).get("quote"),
            "reveals": details.get(i, {}).get("reveals"),
            "rewrite": new,
        })
    return {
        "mode": mode,
        "has_spoilers": bool(flags),
        "spoilers": spoilers,
        "rewritten_review": " ".join(s for s in rewritten if s),
        "deleted_review": " ".join(s for i, s in enumerate(sentences) if i not in flags),
        "sentences": sentences,
        "detector_raw": raw,
    }

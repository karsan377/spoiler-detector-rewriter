"""Two-stage detect-then-rewrite pipeline over the four experimental conditions.

Condition          detection context   rewrite context
deletion           none                (flagged sentences deleted)
review_only        none                none
summary            summary             summary
retrieval          retrieved passages  summary

deletion and review_only share one detection run, so they start from the same
flags and differ only in what happens to a flagged sentence.

Every stage appends to a JSONL file in chunks and skips review_ids already
written, so a killed cluster job resumes where it stopped.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from spoilers.data import iter_jsonl
from spoilers.llm import ChatModel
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
from spoilers.retrieval import PassageIndex, build_index

CONDITIONS = ("deletion", "review_only", "summary", "retrieval")
DETECTION_MODE = {"deletion": "none", "review_only": "none", "summary": "summary", "retrieval": "retrieval"}
REWRITE_MODE = {"review_only": "none", "summary": "summary", "retrieval": "summary"}


@dataclass
class PipelineConfig:
    top_k: int = 1  # passages retrieved per review sentence
    max_passages: int = 8  # cap on the union of retrieved passages per review
    retriever: str = "tfidf"  # "tfidf" or "dense" (bi-encoder); all main runs use tfidf
    # Each flag carries a short "reveals" note (~20 tokens), so leave room for ~12 flags.
    # Truncated answers still parse: every complete "n" field is kept.
    detect_max_new_tokens: int = 256
    rewrite_max_new_tokens: int = 96
    chunk_size: int = 64


def _done_ids(path: Path) -> set[str]:
    return {row["review_id"] for row in iter_jsonl(path)} if path.exists() else set()


def _append(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def retrieve_for_review(index: PassageIndex, review: dict, cfg: PipelineConfig) -> list[str]:
    """Union of the top-k passages for each sentence, in synopsis order."""
    scores = index.scores(review["movie_id"], review["sentences"])
    if scores.shape[1] == 0:
        return []
    best: dict[int, float] = {}
    for row in scores:
        for j in row.argsort()[::-1][: cfg.top_k]:
            best[int(j)] = max(best.get(int(j), 0.0), float(row[j]))
    keep = sorted(best, key=lambda j: -best[j])[: cfg.max_passages]
    passages = index.passages[review["movie_id"]]
    return [passages[j] for j in sorted(keep)]


def run_detection(
    model: ChatModel,
    reviews: list[dict],
    movies: dict[str, dict],
    mode: str,
    out_path: Path,
    cfg: PipelineConfig,
    index: PassageIndex | None = None,
) -> None:
    todo = [r for r in reviews if r["review_id"] not in _done_ids(out_path)]
    print(f"detect[{mode}]: {len(todo)} reviews to do")
    for start in range(0, len(todo), cfg.chunk_size):
        chunk = todo[start : start + cfg.chunk_size]
        convs, contexts = [], []
        for r in chunk:
            summary = movies[r["movie_id"]]["summary"]
            passages = retrieve_for_review(index, r, cfg) if mode == "retrieval" else None
            contexts.append(passages)
            convs.append(detect_messages(r["sentences"], mode, summary, passages))
        raw = model.generate(convs, cfg.detect_max_new_tokens)
        rows = []
        for r, text, passages in zip(chunk, raw, contexts):
            flags = parse_detection(text, len(r["sentences"]), r["sentences"])
            details = parse_flag_details(text, r["sentences"])
            rows.append(
                {
                    "review_id": r["review_id"],
                    "mode": mode,
                    "flags": flags or [],
                    "details": {str(i): details[i] for i in flags or [] if i in details},
                    "parse_failed": flags is None,
                    "raw": text,
                    "passages": passages,
                }
            )
        _append(out_path, rows)
        print(f"detect[{mode}]: {start + len(chunk)}/{len(todo)}")


def run_condition(
    model: ChatModel,
    reviews: list[dict],
    movies: dict[str, dict],
    condition: str,
    detections_path: Path,
    out_path: Path,
    cfg: PipelineConfig,
) -> None:
    detections = {d["review_id"]: d for d in iter_jsonl(detections_path)}
    todo = [r for r in reviews if r["review_id"] not in _done_ids(out_path)]
    print(f"{condition}: {len(todo)} reviews to do")
    for start in range(0, len(todo), cfg.chunk_size):
        chunk = todo[start : start + cfg.chunk_size]
        # (review position in chunk, sentence index, conversation, masked sentence or None).
        # When the detector's quote can be cut out of the sentence, the model only fills the
        # gap and never sees the spoiler; otherwise it rewrites the whole sentence.
        jobs = []
        for pos, r in enumerate(chunk):
            if condition == "deletion":
                continue
            summary = movies[r["movie_id"]]["summary"]
            det = detections[r["review_id"]]
            details = det.get("details", {})
            for i in det["flags"]:
                d = details.get(str(i), {})
                masked = mask_quote(r["sentences"][i], d.get("quote"))
                if masked is not None:
                    conv = infill_messages(masked)
                else:
                    conv = rewrite_messages(r["sentences"][i], r["sentences"], REWRITE_MODE[condition], summary, d.get("reveals"))
                jobs.append((pos, i, conv, masked))
        raw = model.generate([c for _, _, c, _ in jobs], cfg.rewrite_max_new_tokens) if jobs else []
        rewrites = {(pos, i): (text, masked) for (pos, i, _, masked), text in zip(jobs, raw)}

        rows = []
        for pos, r in enumerate(chunk):
            flags = detections[r["review_id"]]["flags"]
            new_sentences, edits = [], []
            for i, s in enumerate(r["sentences"]):
                if i not in flags:
                    new_sentences.append(s)
                    continue
                if condition == "deletion":
                    edits.append({"index": i, "original": s, "rewrite": None, "raw": None})
                    continue
                text, masked = rewrites[(pos, i)]
                if masked is not None:
                    new = splice_infill(masked, parse_infill(text))
                else:
                    new = parse_rewrite(text)
                edits.append({"index": i, "original": s, "rewrite": new, "raw": text,
                              "method": "infill" if masked is not None else "rewrite", "masked": masked})
                if new is not None:
                    new_sentences.append(new)
            rows.append(
                {
                    "review_id": r["review_id"],
                    "movie_id": r["movie_id"],
                    "condition": condition,
                    "is_spoiler": r["is_spoiler"],
                    "rating": r.get("rating"),
                    "flags": flags,
                    "edits": edits,
                    "original_sentences": r["sentences"],
                    "output_sentences": new_sentences,
                }
            )
        _append(out_path, rows)
        print(f"{condition}: {start + len(chunk)}/{len(todo)}")


def run_all(
    model: ChatModel,
    reviews: list[dict],
    movies: dict[str, dict],
    out_dir: Path,
    conditions: list[str],
    cfg: PipelineConfig,
    detect_only: bool = False,
) -> None:
    modes = sorted({DETECTION_MODE[c] for c in conditions})
    index = build_index(cfg.retriever, movies) if "retrieval" in modes else None
    for mode in modes:
        run_detection(model, reviews, movies, mode, out_dir / f"detect_{mode}.jsonl", cfg, index)
    if detect_only:
        return
    for condition in conditions:
        run_condition(
            model,
            reviews,
            movies,
            condition,
            out_dir / f"detect_{DETECTION_MODE[condition]}.jsonl",
            out_dir / f"output_{condition}.jsonl",
            cfg,
        )

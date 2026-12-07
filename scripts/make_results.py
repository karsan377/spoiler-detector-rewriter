"""Collect report-ready tables, figures and examples into results/.

Usage (after scripts/evaluate.py has been run on each run directory):
    python scripts/make_results.py

Reads outputs/judges/tfidf/metrics.json and the metrics_cpu.json / output_*.jsonl files
under outputs/runs/. Writes:
    results/tables/*.csv     one file per table
    results/tables.md        the same tables as Markdown
    results/figures/*.png    figures for the report
    results/examples.md      before/after sentences, chosen by hand (see EXAMPLES)
Needs matplotlib (pip install matplotlib).
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUNS = Path("outputs/runs")
OUT = Path("results")
CONDITIONS = ("deletion", "review_only", "summary", "retrieval")
MODES = ("none", "summary", "retrieval")

# Prompt versions, in order. The detector changed in v1-v4 and v6; v5 and v7 changed only the rewriter.
DETECT_VERSIONS = {
    "v0": "original prompt",
    "v1": "spoiler / not-spoiler lists, judge each sentence alone, a no-spoiler demo",
    "v2": "each flag must state the event it reveals",
    "v3": "each flag must quote the sentence; unquotable flags dropped",
    "v4": "off-by-one flags moved to the quoted sentence",
    "v5": "(same detector as v4)",
    "v6": "quote the shortest phrase that gives the event away, not the whole sentence",
    "v7": "(same detector as v6)",
}
REWRITE_VERSIONS = {
    "v0full": "v0: model rewrites the whole sentence",
    "v4": "v4: 'change as few words as possible', full review in context",
    "v5": "v5: whole-sentence rewrite with the detector's note, no review context",
    "v6": "v6: spoiler cut out, model rewrites the gapped sentence",
    "v7": "v7: spoiler cut out, model writes only the filler",
    "v7b_offline": "v7 + fixed fillers (re-parsed offline)",
}

# Light-mode categorical slots 1-2 of the dataviz reference palette, plus text inks.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

# (heading, explanation, [(run dir, condition, review_id, sentence index)]).
EXAMPLES = [
    (
        "Spoiler removed, rest of the sentence kept (latest rewriter, v7 + fixed fillers)",
        "The detector's quoted span is cut out and replaced by a fixed phrase or nothing. Every other word is the reviewer's.",
        [
            ("dev/v7b_offline/dev", "summary", "r85911", 12),
            ("dev/v7b_offline/dev", "summary", "r483542", 5),
            ("dev/v7b_offline/dev", "summary", "r330119", 3),
            ("dev/v7b_offline/dev", "summary", "r525366", 2),
        ],
    ),
    (
        "Failure: the cut leaves an ungrammatical fragment (v7 + fixed fillers)",
        "The price of never letting the model write: the sentence around the gap is not repaired.",
        [
            ("dev/v7b_offline/dev", "summary", "r47715", 12),
            ("dev/v7b_offline/dev", "summary", "r510308", 4),
            ("dev/v7b_offline/dev", "summary", "r85911", 10),
        ],
    ),
    (
        "Failure: a non-spoiler is flagged and an opinion is cut (v7 + fixed fillers, IMDb non-spoiler reviews)",
        "Over-flagging on clean reviews removes the reviewer's opinion or the film's premise.",
        [
            ("dev/v7b_offline/dev", "summary", "r330179", 11),
            ("dev/v7b_offline/dev", "summary", "r53027", 3),
            ("dev/v7b_offline/dev", "summary", "r85911", 7),
        ],
    ),
    (
        "Failure: a free-text filler invents an event (v7, before fillers were restricted)",
        "When the model chose the filler itself, it sometimes wrote a new, different spoiler.",
        [
            ("dev/v7/guideline", "summary", "r228634", 1),
            ("dev/v7/guideline", "summary", "r474996", 6),
            ("dev/v7/dev", "summary", "r554212", 4),
        ],
    ),
    (
        "Failure: whole-sentence rewriting softens opinions or keeps the spoiler (v0, first test run, auto set)",
        "The original prompt paraphrased whole sentences: opinions were toned down and some spoilers stayed readable.",
        [
            ("qwen7b/auto", "summary", "r74694", 3),
            ("qwen7b/auto", "summary", "r78545", 3),
            ("qwen7b/auto", "summary", "r482216", 5),
        ],
    ),
]


def load_json(path: Path):
    return json.loads(path.read_text())


def fmt_ci(v) -> str:
    return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"


def write_table(name: str, title: str, note: str, header: list[str], rows: list[list], md: list[str]) -> None:
    with open(OUT / "tables" / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    md += [f"## {title}", "", f"`tables/{name}.csv`. {note}", ""]
    md.append("| " + " | ".join(header) + " |")
    md.append("|" + "---|" * len(header))
    md += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    md.append("")


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main() -> None:
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    md = [
        "# Result tables",
        "",
        "Generated by `scripts/make_results.py`; do not edit by hand. Ranges are bootstrap 95% CIs over reviews.",
        "",
    ]

    # 1. Judge.
    judge = load_json(Path("outputs/judges/tfidf/metrics.json"))
    write_table(
        "judge", "Review-level judge (TF-IDF + logistic regression)",
        "Spoiler warnings masked; reviewers who also wrote val/test reviews removed from training.",
        ["split", "AUC", "precision", "recall", "F1", "MCC", "threshold"],
        [[s, *(f"{judge[s][k]:.3f}" for k in ("auc", "precision", "recall", "f1", "mcc", "threshold"))] for s in ("val", "test")],
        md,
    )

    # 2. Synopsis overlap as a label source (computed during data prep; numbers from DESIGN.md section 2).
    write_table(
        "synopsis_overlap", "TF-IDF overlap with the synopsis does not identify spoilers",
        "Val split, against the review-level IMDb label. From the data-preparation analysis (DESIGN.md section 2).",
        ["overlap signal", "AUC"],
        [
            ["sentence: max overlap with any synopsis passage", "0.528"],
            ["sentence: overlap after masking summary (premise) terms", "0.521"],
            ["sentence: overlap with the last third of the synopsis", "0.529"],
            ["review: max of masked sentence overlap", "0.602"],
        ],
        md,
    )

    # 3-4. Test sets, first full run (v0 prompts).
    test = {s: load_json(RUNS / "qwen7b" / s / "metrics_cpu.json") for s in ("auto", "annotation")}
    cols = ["judge_flag_rate_before", "judge_flag_rate_after", "judge_prob_drop", "edit_rate_flagged",
            "edit_rate_clean", "sentences_kept", "words_kept"]
    rows = []
    for s in ("auto", "annotation"):
        for c in CONDITIONS:
            m = test[s][c]
            rows.append([s, c, m["n_reviews"], *(fmt_ci(m[k]) for k in cols)])
    write_table(
        "test_conditions", "Test sets: four conditions, first full run (v0 prompts)",
        "Qwen2.5-7B-Instruct, greedy. Run with the original v0 prompts, before prompt tuning; to be re-run with the final prompts. "
        "`edit_rate_clean` = share of IMDb non-spoiler reviews that were edited (over-editing).",
        ["set", "condition", "n", *cols], rows, md,
    )
    rows = []
    for s in ("auto", "annotation"):
        for mode, d in test[s]["detection"].items():
            rows.append([s, mode, *(f"{d[k]:.3f}" for k in ("sentence_flag_rate_spoiler", "sentence_flag_rate_clean",
                                                          "review_any_flag_spoiler", "review_any_flag_clean", "review_auc"))])
    det_header = ["flag rate, spoiler reviews", "flag rate, clean reviews", "any flag, spoiler reviews",
                  "any flag, clean reviews", "review AUC"]
    write_table(
        "test_detection", "Test sets: detection by context mode, first full run (v0 prompts)",
        "Flag rate = mean share of a review's sentences flagged. Review AUC uses that share to separate IMDb spoiler from non-spoiler reviews. "
        "Sentence-level precision/recall needs the human labels (not yet collected).",
        ["set", "mode", *det_header], rows, md,
    )

    # 5. Dev detection by version.
    dev = {v: load_json(RUNS / "dev" / v / "dev" / "metrics_cpu.json") for v in [*DETECT_VERSIONS, "v0full", "v7b_offline"]}
    rows = []
    for v, desc in DETECT_VERSIONS.items():
        for mode in MODES:
            d = dev[v]["detection"][mode]
            rows.append([v, mode, *(f"{d[k]:.3f}" for k in ("sentence_flag_rate_spoiler", "sentence_flag_rate_clean",
                                                          "review_any_flag_spoiler", "review_any_flag_clean", "review_auc")), desc])
    write_table(
        "dev_detection_by_version", "Prompt tuning: detection on the dev set (200 val-split reviews, 100 spoiler / 100 not)",
        "Development data only, never the test sets. v5 reuses the v4 detector and v7 the v6 detector (identical outputs).",
        ["version", "mode", *det_header, "change"], rows, md,
    )

    # 6. Dev rewriter by version.
    rows = []
    for v, desc in REWRITE_VERSIONS.items():
        for c in CONDITIONS:
            m = dev[v].get(c)
            if m is None:
                continue
            rows.append([v, c, *(fmt_ci(m[k]) for k in ("judge_prob_drop", "judge_flag_rate_after", "edit_rate_clean", "words_kept")), desc])
    write_table(
        "dev_rewriter_by_version", "Prompt tuning: rewriting on the dev set",
        "`deletion` rows show how much the judge drops if the same flagged sentences are deleted outright (an upper reference). "
        "The judge's top features (`killed`, `died`, `ending`) also fire on premise text, so it cannot tell a targeted edit from a blanket one.",
        ["version", "condition", "judge prob drop", "judge flag rate after", "clean reviews edited", "words kept", "rewriter"], rows, md,
    )
    (OUT / "tables.md").write_text("\n".join(md))

    # Figure 1: detection flag rates by version, one panel per mode.
    versions = list(DETECT_VERSIONS)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, mode in zip(axes, MODES):
        sp = [dev[v]["detection"][mode]["sentence_flag_rate_spoiler"] for v in versions]
        cl = [dev[v]["detection"][mode]["sentence_flag_rate_clean"] for v in versions]
        ax.plot(versions, sp, color=BLUE, lw=2, marker="o", ms=5, label="IMDb spoiler reviews")
        ax.plot(versions, cl, color=ORANGE, lw=2, marker="o", ms=5, label="IMDb non-spoiler reviews")
        ax.set_title(f"detection context: {mode}", fontsize=10, color=INK, loc="left")
        style(ax)
    axes[0].set_ylabel("share of sentences flagged", color=INK2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.62, 1.0))
    fig.suptitle("Prompt tuning cut flags on non-spoiler reviews by half or more (dev set)", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "dev_detection_by_version.png", dpi=200)
    plt.close(fig)

    # Figure 2: test-set conditions, judge drop and words kept (v0 prompts).
    m = test["auto"]
    labels = ["deletion", "review-only", "summary", "retrieval"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8))
    for ax, key, title in zip(axes, ("judge_prob_drop", "words_kept"),
                              ("drop in judge's spoiler probability (higher = more removed)", "share of words kept (higher = more preserved)")):
        for y, c in enumerate(CONDITIONS):
            mean, lo, hi = m[c][key]
            ax.plot([lo, hi], [y, y], color=BLUE, lw=2, solid_capstyle="round")
            ax.plot(mean, y, "o", color=BLUE, ms=8, markeredgecolor="white", markeredgewidth=2)
            ax.text(mean, y - 0.2, f"{mean:.3f}", fontsize=8, color=INK2, ha="center", va="bottom")
        ax.set_yticks(range(4), labels)
        ax.set_ylim(3.5, -0.75)  # top-to-bottom, with room for the top label
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.suptitle("Test set (auto, 500 reviews), first run with v0 prompts: deletion removes most, rewriting keeps most",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "test_conditions.png", dpi=200)
    plt.close(fig)

    # Figure 3: rewriter trade-off on dev, summary condition.
    fig, ax = plt.subplots(figsize=(6, 4))
    short = {"v0full": "v0", "v4": "v4", "v5": "v5", "v6": "v6", "v7": "v7", "v7b_offline": "v7 + fixed fillers"}
    for v, name in short.items():
        mm = dev[v]["summary"]
        x, y = mm["words_kept"][0], mm["judge_prob_drop"][0]
        ax.plot(x, y, "o", color=BLUE, ms=8, markeredgecolor="white", markeredgewidth=2)
        ax.annotate(name, (x, y), xytext=(6, 4), textcoords="offset points", fontsize=8, color=INK)
    ax.set_xlabel("share of words kept", color=INK2, fontsize=9)
    ax.set_ylabel("drop in judge's spoiler probability", color=INK2, fontsize=9)
    ax.set_title("Rewriter versions, dev set, summary condition", fontsize=10, color=INK, loc="left")
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.text(0.01, 0.01, "Neither axis measures grammar; see examples.md for the fragments v7 + fixed fillers produces.",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "figures" / "rewriter_tradeoff.png", dpi=200)
    plt.close(fig)

    # Examples.
    cache: dict[tuple[str, str], dict] = {}
    lines = [
        "# Example rewrites",
        "",
        "Generated by `scripts/make_results.py` from saved pipeline outputs (examples chosen by hand, condition: summary). "
        "Review text is from the IMDb Spoiler Dataset. `dev` and `guideline` are development sets; `auto` is a test set.",
        "",
    ]
    for heading, explanation, items in EXAMPLES:
        lines += [f"## {heading}", "", explanation, ""]
        for run, cond, rid, idx in items:
            key = (run, cond)
            if key not in cache:
                cache[key] = {json.loads(l)["review_id"]: json.loads(l) for l in open(RUNS / run / f"output_{cond}.jsonl")}
            r = cache[key][rid]
            e = next(e for e in r["edits"] if e["index"] == idx)
            label = "IMDb spoiler review" if r["is_spoiler"] else "IMDb non-spoiler review"
            lines += [
                f"*{run.split('/')[-1]} set, review {rid} ({label}), sentence {idx + 1}*",
                "",
                f"> **Before:** {e['original']}",
                ">",
                f"> **After:** {e['rewrite'] if e['rewrite'] is not None else '(sentence deleted)'}",
                "",
            ]
    (OUT / "examples.md").write_text("\n".join(lines))
    print(f"wrote {OUT}/tables.md, {OUT}/examples.md, {OUT}/tables/*.csv, {OUT}/figures/*.png")


if __name__ == "__main__":
    main()

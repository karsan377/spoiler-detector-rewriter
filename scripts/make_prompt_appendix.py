"""Write the paper's prompt appendix, copied verbatim from src/spoilers/prompts.py.

Usage:
    python scripts/make_prompt_appendix.py [--out results/appendix_prompts.md]

Every prompt and demonstration comes from the code, so the appendix always matches what the
model was given. Only headings are added here.
"""

import argparse
import json
from pathlib import Path

from spoilers import prompts as P


def block(text: str) -> str:
    return "```\n" + text.strip() + "\n```\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results/appendix_prompts.md"))
    args = ap.parse_args()

    demo = P._DETECT_FEWSHOT[0]
    detect_user = f"Plot premise (safe to mention):\n{demo['premise']}\n\nReview sentences:\n{P._numbered(demo['sentences'])}"
    retrieval_context = P._context_block("retrieval", "{plot summary}", ["{passage 1}", "{passage 2}"])

    parts = [
        "# Appendix A: Prompts\n",
        "All prompts are from `src/spoilers/prompts.py`. Text in {braces} is filled in per review.\n",
        "## A.1 Spoiler definition (shared by detector and rewriter)\n",
        block(P.SPOILER_DEFINITION),
        "## A.2 Detector instructions (system prompt)\n",
        block(P._DETECT_SYSTEM.replace(P.SPOILER_DEFINITION, "{spoiler definition, A.1}")),
        "## A.3 Plot context added to the detector's input\n",
        "Summary condition:\n",
        block(P._context_block("summary", "{plot summary}", None)),
        "Retrieval condition:\n",
        block(retrieval_context),
        "## A.4 Detector demonstration (1 of 2; invented film)\n",
        "Input:\n",
        block(detect_user),
        "Answer:\n",
        block(json.dumps(demo["answer"], indent=1)),
        f"The second demonstration has {len(P._DETECT_FEWSHOT[1]['sentences'])} sentences and no spoilers (answer `[]`).\n",
        "## A.5 Gap-filling prompt (used when the quote can be cut out)\n",
        block(P._INFILL_SYSTEM),
        "Demonstrations (sentence with gap → answer):\n",
        block("\n".join(f"{s}  →  {a}" for s, a in P._INFILL_FEWSHOT)),
        "## A.6 Whole-sentence rewrite prompt (used otherwise)\n",
        block(P._REWRITE_SYSTEM.replace(P.SPOILER_DEFINITION, "{spoiler definition, A.1}")),
        f"Demonstrations (3 of {len(P._REWRITE_FEWSHOT)}; sentence | spoiler to remove → rewrite):\n",
        block("\n\n".join(f"{s}\n  | {n}\n  → {r}" for s, n, r in [P._REWRITE_FEWSHOT[i] for i in (0, 3, 5)])),
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

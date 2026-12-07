import json

from spoilers.llm import MockChat
from spoilers.pipeline import PipelineConfig, run_all
from spoilers.prompts import detect_messages, parse_detection, parse_rewrite, rewrite_messages


def test_parse_detection():
    assert parse_detection("[2, 5]", 6) == [1, 4]
    assert parse_detection("Spoilers: [3]\n", 3) == [2]
    assert parse_detection("[]", 4) == []
    assert parse_detection("[0, 9, 2]", 4) == [1]  # out-of-range numbers dropped
    assert parse_detection("none of them", 4) is None


def test_parse_rewrite():
    assert parse_rewrite('"Great film."\nExtra line') == "Great film."
    assert parse_rewrite("[DELETE]") is None
    assert parse_rewrite("") is None


def test_detection_context_modes():
    s = ["A.", "B."]
    assert "Plot premise" not in detect_messages(s, "none")[-1]["content"]
    assert "Plot premise" in detect_messages(s, "summary", "premise")[-1]["content"]
    last = detect_messages(s, "retrieval", "premise", ["passage one"])[-1]["content"]
    assert "passage one" in last


def test_rewriter_never_sees_synopsis_passages():
    msgs = rewrite_messages("He dies.", ["Good.", "He dies."], "retrieval", "premise")
    assert "excerpts" not in msgs[-1]["content"]
    assert "premise" in msgs[-1]["content"]


def test_run_all_mock(tmp_path):
    movies = {"m1": {"summary": "A man goes to sea.", "passages": ["He sails.", "He dies at sea in the end."]}}
    reviews = [
        {"review_id": "r1", "movie_id": "m1", "is_spoiler": True, "rating": 8,
         "sentences": ["Great acting.", "He dies at the end.", "Lovely score."]},
        {"review_id": "r2", "movie_id": "m1", "is_spoiler": False, "rating": 6,
         "sentences": ["Slow but fine.", "Nice visuals."]},
    ]
    run_all(MockChat(), reviews, movies, tmp_path, ["deletion", "review_only", "retrieval"], PipelineConfig())
    deletion = [json.loads(l) for l in open(tmp_path / "output_deletion.jsonl")]
    assert deletion[0]["output_sentences"] == ["Great acting.", "Lovely score."]
    assert deletion[1]["output_sentences"] == reviews[1]["sentences"]
    rewritten = [json.loads(l) for l in open(tmp_path / "output_review_only.jsonl")]
    assert rewritten[0]["edits"][0]["index"] == 1
    assert len(rewritten[0]["output_sentences"]) == 3

    # Resume: a second run appends nothing.
    run_all(MockChat(), reviews, movies, tmp_path, ["deletion"], PipelineConfig())
    assert len(open(tmp_path / "output_deletion.jsonl").readlines()) == 2

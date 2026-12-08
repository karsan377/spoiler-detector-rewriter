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


def test_parse_detection_evidence_format():
    text = '[{"n": 2, "reveals": "x dies"}, {"n": 9, "reveals": "out of range"}, {"n": 1, "rev'
    assert parse_detection(text, 5) == [0, 1]
    assert parse_detection("[]", 5) == []


def test_parse_detection_drops_ungrounded_quotes():
    sentences = ["Great score.", "Then Bob dies in the fire.", "Watch it on TV."]
    text = ('[{"n": 2, "quote": "Bob dies in the fire", "reveals": "Bob dies"}, '
            '{"n": 3, "quote": "Needy kills Jennifer", "reveals": "Needy kills Jennifer"}]')
    assert parse_detection(text, 3, sentences) == [1]
    shifted = '[{"n": 1, "quote": "Bob dies in the fire", "reveals": "Bob dies"}]'
    assert parse_detection(shifted, 3, sentences) == [1]
    assert parse_detection(text, 3) == [1, 2]


def test_spoiler_notes_reach_rewriter():
    from spoilers.prompts import parse_spoiler_notes

    text = '[{"n": 2, "quote": "Bob dies", "reveals": "Bob dies in the fire"}]'
    assert parse_spoiler_notes(text) == {1: "Bob dies in the fire"}
    msgs = rewrite_messages("Then Bob dies.", ["Great.", "Then Bob dies."], "summary", "Premise.", "Bob dies in the fire")
    assert "Spoiler to remove: Bob dies in the fire" in msgs[-1]["content"]


def test_mask_quote_and_splice():
    from spoilers.prompts import infill_messages, mask_quote, parse_infill, splice_infill

    s = "Great acting, and (spoiler) Bob dies in the fire lol."
    masked = mask_quote(s, "bob dies in the fire")
    assert masked == "Great acting, and (spoiler) [...] lol."
    assert mask_quote(s, "not in it") is None
    assert mask_quote("Bob dies.", "Bob dies") is None  # whole sentence: fall back to rewriting
    assert "Bob dies" not in infill_messages(masked)[-1]["content"]
    assert splice_infill(masked, parse_infill("the ending")) == "Great acting, and (spoiler) the ending lol."
    # Free text is never accepted: the model invents events when allowed to.
    assert parse_infill("she faked her death") == ""
    assert parse_infill("[ NONE ]") == "" and parse_infill("[The Ending].") == "the ending"
    assert splice_infill("I cried when [...], honestly.", "") == "I cried, honestly."
    assert splice_infill("It hits home and [...].", "") == "It hits home."
    assert splice_infill("[...].", "") is None
    assert splice_infill("It was great, and [...].", "") == "It was great."
    assert splice_infill("I saw no change, where [...], which we did.", "") == "I saw no change, which we did."


class _ScriptedChat:
    """Answers detection with fixed evidence, gap fills with "the ending", rewrites with [DELETE]."""

    name = "scripted"

    def __init__(self, detection: str):
        self.detection = detection

    def generate(self, conversations, max_new_tokens):
        out = []
        for conv in conversations:
            text = conv[-1]["content"]
            if "Review sentences:" in text:
                out.append(self.detection)
            elif "Sentence with the spoiler cut out:" in text:
                out.append("the ending")
            else:
                out.append("[DELETE]")
        return out


def test_check_review():
    from spoilers.checker import check_review

    review = "Great cast and a tense first hour. I gasped when the butler poisons the twins. Totally worth it."
    detection = json.dumps([
        {"n": 2, "quote": "the butler poisons the twins", "reveals": "the butler is the killer"},
        {"n": 3, "quote": "Totally worth it.", "reveals": "nothing"},  # whole sentence: cannot be cut
    ])
    r = check_review(_ScriptedChat(detection), review, "summary", {"summary": "A family gathers at a manor."})
    assert r["has_spoilers"]
    assert [s["sentence_number"] for s in r["spoilers"]] == [2, 3]
    assert r["spoilers"][0]["rewrite"] == "I gasped when the ending."
    assert r["spoilers"][1]["rewrite"] is None  # rewrite path answered [DELETE]
    assert r["rewritten_review"] == "Great cast and a tense first hour. I gasped when the ending."
    assert r["deleted_review"] == "Great cast and a tense first hour."

    clean = check_review(_ScriptedChat("[]"), "Lovely film.", "none")
    assert not clean["has_spoilers"] and clean["rewritten_review"] == "Lovely film."

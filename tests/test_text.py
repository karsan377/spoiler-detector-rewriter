from spoilers.text import (
    chunk_passages,
    clean_review,
    clean_summary,
    mask_spoiler_warnings,
    split_sentences,
)


def test_mask_spoiler_warnings():
    assert mask_spoiler_warnings("SPOILER ALERT! He dies.") == "He dies."
    assert mask_spoiler_warnings("(Possible spoilers) Great film.") == "Great film."
    assert mask_spoiler_warnings("Warning: spoilers ahead. Fun.") == "Fun."
    assert mask_spoiler_warnings("No spoilers here, I promise.") == "here, I promise."
    assert mask_spoiler_warnings("It spoiled the mood.") == "It the mood."
    assert mask_spoiler_warnings("This review may contain spoilers. Fun.") == "Fun."
    assert mask_spoiler_warnings("Contains spoilers! Fun.") == "Fun."
    assert mask_spoiler_warnings("Plain review.") == "Plain review."


def test_clean_summary_strips_attribution_and_email():
    text = "Jack goes on vacation.                Written by\nsomeone@yahoo.com"
    assert clean_summary(text) == "Jack goes on vacation."


def test_clean_summary_strips_stray_email():
    assert clean_summary("A plot. Contact a.b@c.org now.") == "A plot. Contact now."


def test_clean_review_unglues_sentences():
    assert clean_review("a life sentence.After opening") == "a life sentence. After opening"
    assert clean_review("it was great!The end") == "it was great! The end"


def test_clean_review_keeps_initialisms():
    assert clean_review("He fled the U.S.A. quickly.") == "He fled the U.S.A. quickly."


def test_split_glued_review():
    text = "Failure wasn't a life sentence.After opening on 33 screens, it fell fast."
    assert split_sentences(text) == [
        "Failure wasn't a life sentence.",
        "After opening on 33 screens, it fell fast.",
    ]


def test_split_keeps_abbreviations_and_initials():
    text = "Mr. Smith met Dr. Jones. Directed by J. J. Abrams, it works. Great!"
    assert split_sentences(text) == [
        "Mr. Smith met Dr. Jones.",
        "Directed by J. J. Abrams, it works.",
        "Great!",
    ]


def test_split_handles_quotes():
    text = 'He said "it is over." Then he left.'
    assert split_sentences(text) == ['He said "it is over."', "Then he left."]


def test_split_empty():
    assert split_sentences("") == []
    assert split_sentences("   ") == []


def test_chunk_passages_no_overlap():
    text = "A one. B two. C three. D four. E five."
    assert chunk_passages(text, sentences_per_passage=2) == [
        "A one. B two.",
        "C three. D four.",
        "E five.",
    ]


def test_chunk_passages_overlap():
    text = "A one. B two. C three. D four."
    assert chunk_passages(text, sentences_per_passage=3, stride=1) == [
        "A one. B two. C three.",
        "B two. C three. D four.",
    ]

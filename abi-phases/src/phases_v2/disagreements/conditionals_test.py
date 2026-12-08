from phases_v2.disagreements.conditionals import split_sentence


def test_split_at_last_then_keeps_commas_in_the_antecedent():
    assert split_sentence("If A, B and C, then D.") == ("A, B and C", "D")


def test_split_accepts_dash_and_comma_after_then():
    assert split_sentence("If an ending is near—then goals shift.") == (
        "an ending is near",
        "goals shift",
    )
    assert split_sentence(
        "If parents overprotect, then, in combination, risk rises."
    ) == (
        "parents overprotect",
        "in combination, risk rises",
    )


def test_split_is_case_insensitive_and_spans_lines():
    assert split_sentence(
        "if older adults\nlive alone, THEN they report more loneliness."
    ) == (
        "older adults\nlive alone",
        "they report more loneliness",
    )


def test_split_keeps_a_closing_quote_that_holds_the_comma():
    assert split_sentence(
        "If adults feel 'emancipated innocence,' then they transcend conventions."
    ) == (
        "adults feel 'emancipated innocence'",
        "they transcend conventions",
    )


def test_split_without_a_comma_cuts_at_the_first_then():
    assert split_sentence(
        "If firefighters are older (45+) then they first rest and then work."
    ) == (
        "firefighters are older (45+)",
        "they first rest and then work",
    )


def test_split_prefers_the_comma_over_a_later_and_then():
    assert split_sentence(
        "If children meet novelty, then children first explore and then play."
    ) == (
        "children meet novelty",
        "children first explore and then play",
    )


def test_split_rejects_sentences_not_in_the_form():
    assert split_sentence("Solitude allows reflection.") is None
    assert split_sentence("When adults are alone, then they rest.") is None
    assert (
        split_sentence("If silence occurs in a context, power determines its meaning.")
        is None
    )
    assert split_sentence("If A, then .") is None
    assert split_sentence("") is None

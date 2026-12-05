import pytest

from phases_v2.disagreements import normalizer
from phases_v2.disagreements.normalizer import (
    NORMALIZER_ID,
    End,
    clean,
    normalize_claim,
    normalize_end,
)


@pytest.mark.parametrize(
    ("raw", "cleaned"),
    [
        ("  Experiencing   Loneliness. ", "experiencing loneliness"),
        ("Loneliness..", "loneliness"),
        ("social\tisolation\n", "social isolation"),
        ("", ""),
    ],
)
def test_clean_lowers_trims_and_drops_the_final_period(raw, cleaned):
    assert clean(raw) == cleaned


@pytest.mark.parametrize(
    ("raw", "end"),
    [
        ("experiencing loneliness", "loneliness"),
        ("Experience of loneliness.", "loneliness"),
        ("onset of depression", "depression"),
        ("occurrence of anxiety", "anxiety"),
        ("development of gerotranscendence", "gerotranscendence"),
        ("the onset of loneliness", "loneliness"),
        ("experiencing the risk of depression", "depression"),
        ("spending time alone", "spending time alone"),
    ],
)
def test_process_wrappers_at_the_start_are_removed(raw, end):
    assert normalize_end(raw) == End(end, False)


@pytest.mark.parametrize(
    ("raw", "end"),
    [
        ("lower positive affect", "positive affect"),
        ("low self-esteem", "self-esteem"),
        ("reduced social interaction", "social interaction"),
        ("decreased eeg activity", "eeg activity"),
        ("less time alone", "time alone"),
        ("fewer friends", "friends"),
        ("lack of social support", "social support"),
        ("absence of peers", "peers"),
        ("loss of interest", "interest"),
        ("poor sleep", "sleep"),
        ("poorer family functioning", "family functioning"),
        ("experiencing lower positive affect", "positive affect"),
        ("having fewer friends", "friends"),
        ("feeling less lonely", "lonely"),
    ],
)
def test_a_negative_word_at_the_start_is_removed_and_reverses(raw, end):
    assert normalize_end(raw) == End(end, True)


@pytest.mark.parametrize(
    ("raw", "end"),
    [
        ("higher self-esteem", "self-esteem"),
        ("increased loneliness", "loneliness"),
        ("more time alone", "time alone"),
        ("increase in loneliness", "loneliness"),
        ("experiencing heightened levels of anxiety", "anxiety"),
    ],
)
def test_a_positive_word_at_the_start_is_removed_with_no_change(raw, end):
    assert normalize_end(raw) == End(end, False)


def test_two_negative_words_cancel():
    assert normalize_end("lower lack of sleep") == End("sleep", False)


@pytest.mark.parametrize(
    "raw",
    [
        "low-income households",  # a hyphen is not a space
        "lowering of mood",  # a longer word
        "positive affect and lower negative affect",  # not at the start
        "experiencing",  # nothing would stay
        "lower",
    ],
)
def test_words_are_removed_only_at_the_start_and_only_whole(raw):
    assert normalize_end(raw) == End(clean(raw), False)


@pytest.mark.parametrize(
    ("subject", "target", "direction", "expected"),
    [
        ("being alone", "experiencing lower positive affect", "increases",
         ("being alone", "positive affect", "decreases")),
        ("lower self-esteem", "loneliness", "decreases",
         ("self-esteem", "loneliness", "increases")),
        ("less time alone", "lower loneliness", "increases",
         ("time alone", "loneliness", "increases")),
        ("lack of sleep", "experiencing reduced mood", "no-effect",
         ("sleep", "mood", "no-effect")),
        ("spending time alone", "experiencing loneliness", "increases",
         ("spending time alone", "loneliness", "increases")),
        ("higher solitude", "more loneliness", "decreases",
         ("solitude", "loneliness", "decreases")),
    ],
)  # fmt: skip
def test_the_direction_is_reversed_once_per_negative_end(
    subject, target, direction, expected
):
    claim = normalize_claim(subject, target, direction)
    assert (claim.subject, claim.target, claim.direction) == expected


def test_an_unknown_direction_is_refused():
    with pytest.raises(ValueError, match="direction"):
        normalize_claim("a", "b", "uncertain")


def test_the_id_names_the_normalizer_and_its_version():
    assert NORMALIZER_ID.startswith(f"{normalizer.NAME}_{normalizer.VERSION}_")


def test_the_id_changes_when_a_word_list_changes(monkeypatch):
    from phases_v2.identity import normalizer_id

    params = {
        "articles": list(normalizer.ARTICLES),
        "wrappers": list(normalizer.WRAPPERS),
        "negative": list(normalizer.NEGATIVE),
        "positive": list(normalizer.POSITIVE),
    }
    assert normalizer_id(normalizer.NAME, normalizer.VERSION, params) == NORMALIZER_ID
    changed = {**params, "negative": [*params["negative"], "scarce"]}
    assert normalizer_id(normalizer.NAME, normalizer.VERSION, changed) != NORMALIZER_ID


def test_a_conditional_keeps_if_then_and_a_reversed_half_reverses_it():
    assert (
        normalize_claim(
            "people spend time alone", "loneliness", normalizer.IF_THEN
        ).direction
        == normalizer.IF_THEN
    )
    reversed_ = normalize_claim("lower social support", "loneliness", "if-then")
    assert (reversed_.subject, reversed_.direction) == (
        "social support",
        normalizer.IF_THEN_REVERSED,
    )
    both = normalize_claim("lower social support", "less loneliness", "if-then")
    assert both.direction == normalizer.IF_THEN


def test_a_statement_is_only_cleaned():
    assert (
        normalizer.normalize_statement("  No gender differences were found. ")
        == "no gender differences were found"
    )
    with pytest.raises(ValueError, match="empty"):
        normalizer.normalize_statement(" . ")


def test_the_new_rules_keep_the_id_of_the_relation_claims():
    # The claims, ends and pairs made on production before #1265 were made
    # under this id; the rules for conditionals and statements do not
    # change what a relation gives.
    assert NORMALIZER_ID == "claim_end_1_cb0068a9c195"

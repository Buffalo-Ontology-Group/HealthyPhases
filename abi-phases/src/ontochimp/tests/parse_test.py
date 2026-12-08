import pytest

from ontochimp.domain.errors import InvalidKeyError, UpstreamError
from ontochimp.domain.models import (
    PROJECT_KEY_MAX,
    ProjectTerms,
    Term,
    parse_project_key,
)
from ontochimp.domain.parse import parse_project_terms
from ontochimp.tests.conftest import SIX_TERMS, answer


def test_the_model_names_come_from_the_keys_in_the_order_they_first_occur():
    result = parse_project_terms(SIX_TERMS, 156)

    assert result.project_key == 156
    assert result.count == 6
    assert result.models == ("ModelA", "ModelB", "ModelC")
    assert result.terms[0] == Term(
        "will to live", {"ModelA": True, "ModelB": False, "ModelC": True}
    )
    assert [term.term for term in result.terms] == [
        "will to live",
        "solitude",
        "loneliness",
        "hope",
        "meaning in life",
        "social isolation",
    ]


def test_a_new_model_shows_with_no_code_change():
    payload = answer(
        7,
        {"term_norm": "hope", "ModelB": 1, "ModelA": 0},
        {"term_norm": "grit", "ModelA": 1, "ModelB": 0, "Model D (new)": True},
    )

    result = parse_project_terms(payload, 7)

    assert result.models == ("ModelB", "ModelA", "Model D (new)")
    # The first term does not report the new model: it is not invented.
    assert result.terms[0].found_by == {"ModelB": True, "ModelA": False}
    assert result.terms[1].found_by["Model D (new)"] is True


def test_no_terms_is_a_valid_answer():
    assert parse_project_terms(answer(999999), 999999) == ProjectTerms(
        999999, 0, (), ()
    )


def test_the_term_name_is_trimmed_and_html_is_kept_as_text():
    payload = answer(1, {"term_norm": "  <b>bold</b>  ", "ModelA": 1})

    assert parse_project_terms(payload, 1).terms[0].term == "<b>bold</b>"


def test_count_and_project_key_may_be_left_out():
    payload = {"terms": [{"term_norm": "hope", "ModelA": 1}]}

    result = parse_project_terms(payload, 3)

    assert (result.project_key, result.count) == (3, 1)


@pytest.mark.parametrize(
    "payload",
    [
        [],
        "terms",
        {"project_key": 156, "count": 0},
        {"project_key": 156, "count": 0, "terms": {"term_norm": "hope"}},
        {"project_key": "156", "terms": []},
        {"project_key": 157, "terms": []},
        {"project_key": 156, "count": -1, "terms": []},
        {"project_key": 156, "count": "6", "terms": []},
        answer(156, {"ModelA": 1}),
        answer(156, {"term_norm": "", "ModelA": 1}),
        answer(156, {"term_norm": 12, "ModelA": 1}),
        answer(156, {"term_norm": "hope", "ModelA": 2}),
        answer(156, {"term_norm": "hope", "ModelA": "1"}),
        answer(156, {"term_norm": "hope", "ModelA": 1.0}),
        answer(156, {"term_norm": "hope", "ModelA": None}),
        answer(156, {"term_norm": "hope", " ": 1}),
        {"project_key": 156, "terms": ["hope"]},
    ],
)
def test_an_answer_with_the_wrong_shape_is_an_upstream_error(payload):
    with pytest.raises(UpstreamError):
        parse_project_terms(payload, 156)


@pytest.mark.parametrize(
    ("raw", "key"),
    [("156", 156), ("1", 1), (str(PROJECT_KEY_MAX), PROJECT_KEY_MAX), (42, 42)],
)
def test_a_project_key_is_a_whole_number_in_range(raw, key):
    assert parse_project_key(raw) == key


@pytest.mark.parametrize(
    "raw",
    ["0", "-1", "2147483648", "99999999999", "1.5", "1e3", " 156", "abc", "", True, 0],
)
def test_a_bad_project_key_is_refused_with_a_clear_message(raw):
    with pytest.raises(InvalidKeyError, match="whole number from 1 to 2147483647"):
        parse_project_key(raw)

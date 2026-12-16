"""The split of "If X, then Y." statements.

Every sentence here is made up for the test; none comes from a paper.
"""

from __future__ import annotations

import subprocess
import sys

from phases_v2.term_clustering.split import normalize_part, split_sentence


def test_the_split_is_at_the_last_then_so_commas_stay_in_the_antecedent():
    assert split_sentence("If A, B and C, then D.") == ("A, B and C", "D")


def test_the_split_accepts_a_dash_and_a_comma_after_then():
    assert split_sentence("If a deadline is near—then plans change.") == (
        "a deadline is near",
        "plans change",
    )
    assert split_sentence("If pets rest, then, in time, owners rest.") == (
        "pets rest",
        "in time, owners rest",
    )


def test_the_split_ignores_case_and_spans_lines():
    assert split_sentence("if cats\nsleep long, THEN they eat less.") == (
        "cats\nsleep long",
        "they eat less",
    )


def test_the_split_keeps_a_closing_quote_that_holds_the_comma():
    assert split_sentence("If a word is 'odd,' then readers stop.") == (
        "a word is 'odd'",
        "readers stop",
    )


def test_without_a_comma_the_split_is_at_the_first_then():
    assert split_sentence("If X (45+) then Y and then Z.") == (
        "X (45+)",
        "Y and then Z",
    )


def test_a_comma_before_a_then_without_one_is_not_split():
    # The no-comma form applies only when no comma comes before any "then":
    # here it would give the antecedent "A, B, and".
    assert split_sentence("If A, B, and then C.") is None


def test_a_sentence_not_in_the_form_is_not_split():
    assert split_sentence("Cats sleep a lot.") is None
    assert split_sentence("If , then .") is None


def test_the_key_folds_case_spacing_and_the_final_period():
    assert normalize_part("  Older   Cats. ") == "older cats"


def test_the_split_loads_neither_scikit_learn_nor_scipy():
    code = (
        "import sys; import phases_v2.term_clustering.split; "
        "print(sorted(m for m in ('scipy', 'sklearn') if m in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"

"""The rules of an expert decision."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from phases_v2.term_clustering.decisions import (
    MAX_LENGTH,
    latest_per_user,
    make_decision,
)
from phases_v2.term_clustering.interfaces import (
    MERGE,
    NOT_TERM,
    TERM,
    UNSURE,
    Decision,
    InvalidDecision,
)

AT = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
NODES = {"C0", "C1", "L1:0"}


def make(values, node="C0", **changes):
    arguments = dict(
        decision_id="d1",
        run_id="terms_a",
        node=node,
        user_id="user-1",
        decided_at=AT,
        nodes=NODES,
    )
    arguments.update(changes)
    return make_decision(values, **arguments)


def decision(decision_id, minutes=0, user="user-1", node="C0", value=TERM):
    return Decision(
        decision_id=decision_id,
        run_id="terms_a",
        node=node,
        user_id=user,
        decided_at=AT + timedelta(minutes=minutes),
        decision=value,
    )


def test_a_term_keeps_its_label_definition_and_comment():
    d = make(
        {
            "decision": TERM,
            "label": "  short   sleep\n",
            "definition": "Sleep of less than six hours.\nPer night.",
            "comment": " Check the scale. ",
        }
    )

    assert (d.decision, d.merge_into, d.node, d.user_id) == (TERM, None, "C0", "user-1")
    assert d.label == "short sleep"
    assert d.definition == "Sleep of less than six hours.\nPer night."
    assert d.comment == "Check the scale."
    assert (d.run_id, d.decided_at, d.decision_id) == ("terms_a", AT, "d1")


@pytest.mark.parametrize("value", [NOT_TERM, UNSURE])
def test_the_other_values_need_no_text(value):
    d = make({"decision": value})
    assert (d.decision, d.label, d.definition, d.comment) == (value, "", "", "")


def test_a_merge_names_another_cluster_of_the_run():
    assert make({"decision": MERGE, "merge_into": "C1"}).merge_into == "C1"
    assert make({"decision": MERGE, "merge_into": "L1:0"}).merge_into == "L1:0"


@pytest.mark.parametrize(
    ("values", "says"),
    [
        ({}, "decision is one of: term, not_term, merge, unsure"),
        ({"decision": "maybe"}, "decision is one of"),
        ({"decision": 1}, "decision must be text"),
        ({"decision": MERGE}, "Choose the cluster to merge"),
        ({"decision": MERGE, "merge_into": "C0"}, "cannot merge into itself"),
        ({"decision": MERGE, "merge_into": "C9"}, "C9 is not a cluster of this run"),
        ({"decision": TERM, "merge_into": "C1"}, "only with the decision merge"),
        ({"decision": TERM, "user_id": "someone"}, "Unknown field"),
        ({"decision": TERM, "label": ["a"]}, "label must be text"),
        (
            {"decision": TERM, "comment": "x" * (MAX_LENGTH["comment"] + 1)},
            "comment has 4001 characters",
        ),
    ],
)
def test_a_decision_the_expert_must_correct_is_refused(values, says):
    with pytest.raises(InvalidDecision, match=says):
        make(values)


def test_a_decision_that_is_not_an_object_is_refused():
    with pytest.raises(InvalidDecision, match="JSON object"):
        make(["term"])


def test_control_characters_are_removed_and_line_breaks_kept():
    d = make({"decision": TERM, "comment": "a\x00b\tc\nd\x1b"})
    assert d.comment == "ab\tc\nd"


def test_the_latest_decision_of_each_expert_on_each_cluster_is_current():
    decisions = [
        decision("a", 0),
        decision("b", 5, value=NOT_TERM),
        decision("c", 1, user="user-2", value=UNSURE),
        decision("d", 2, node="C1"),
    ]

    current = latest_per_user(decisions)

    assert [d.decision_id for d in current] == ["b", "d", "c"]


def test_of_two_decisions_at_one_time_the_larger_id_is_current():
    assert [d.decision_id for d in latest_per_user([decision("b"), decision("a")])] == [
        "b"
    ]

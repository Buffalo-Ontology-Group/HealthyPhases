"""Expert decisions as the app shapes them, on the Terms test run.

The run and its clusters come from ``term_clusters_test``; the decisions are
kept in the fake store, so each test starts with none.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from itertools import count

import pytest

from phases_v2.app.pipeline_management import ManagementUnavailable
from phases_v2.app.term_clusters import TermClusters, TermRunNotFound
from phases_v2.app.term_clusters_test import OTHER, RUN, half
from phases_v2.app.term_clusters_test import rows as rows  # noqa: F401 - fixture
from phases_v2.app.term_decisions import CSV_COLUMNS, MIXED, TermDecisions
from phases_v2.ownership import SYSTEM, Actor, NotAllowed
from phases_v2.term_clustering.fakes import FakeDecisionStore
from phases_v2.term_clustering.interfaces import InvalidDecision

ADA = Actor.user("user-1", "Ada Expert")
BEA = Actor.user("user-2", "Bea Expert")
START = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)


class Users:
    def names(self):
        return {"user-1": "Ada Expert", "user-2": "Bea Expert"}


@pytest.fixture
def decisions(rows):  # noqa: F811 - the fixture imported above
    ticks = count()
    ids = count()
    return TermDecisions(
        FakeDecisionStore(),
        TermClusters(rows),
        Users(),
        clock=lambda: START + timedelta(minutes=next(ticks)),
        new_id=lambda: f"d{next(ids)}",
    )


def test_a_decision_is_saved_with_the_caller_and_the_time(decisions):
    answer = decisions.save(
        RUN,
        "C0",
        {
            "decision": "term",
            "label": "short sleep",
            "definition": "Less than six hours.",
            "comment": "Check C2.",
        },
        ADA,
    )

    saved = answer["saved"]
    assert saved["decision_id"] == "d0"
    assert (saved["decision"], saved["label"], saved["comment"]) == (
        "term",
        "short sleep",
        "Check C2.",
    )
    assert saved["decided_at"] == START.isoformat()
    assert (saved["decided_by_name"], saved["decided_by_you"]) == ("Ada Expert", True)
    assert answer["yours"]["decision_id"] == "d0"
    assert answer["summary"] == "term"
    # Read again, as after a reload.
    again = decisions.cluster(RUN, "C0", ADA)
    assert [d["label"] for d in again["current"]] == ["short sleep"]


def test_a_new_decision_is_current_and_the_earlier_one_stays_in_the_history(
    decisions,
):
    decisions.save(RUN, "C0", {"decision": "term"}, ADA)
    decisions.save(RUN, "C0", {"decision": "unsure", "comment": "Too wide."}, ADA)

    page = decisions.cluster(RUN, "C0", ADA)
    assert [d["decision"] for d in page["current"]] == ["unsure"]
    assert [d["decision"] for d in page["history"]] == ["unsure", "term"]
    assert page["history_more"] is False


def test_the_history_shows_the_latest_decisions_and_tells_there_are_more(rows):  # noqa: F811
    ticks = count()
    decisions = TermDecisions(
        FakeDecisionStore(),
        TermClusters(rows),
        clock=lambda: START + timedelta(minutes=next(ticks)),
        history_limit=2,
    )
    for value in ("term", "unsure", "not_term"):
        decisions.save(RUN, "C0", {"decision": value}, ADA)

    page = decisions.cluster(RUN, "C0", ADA)
    assert [d["decision"] for d in page["history"]] == ["not_term", "unsure"]
    assert page["history_more"] is True


def test_each_expert_has_a_current_decision_and_sees_whose_it_is(decisions):
    decisions.save(RUN, "C0", {"decision": "term"}, ADA)
    decisions.save(RUN, "C0", {"decision": "merge", "merge_into": "C2"}, BEA)

    page = decisions.cluster(RUN, "C0", BEA)
    assert [(d["decided_by_name"], d["decided_by_you"]) for d in page["current"]] == [
        ("Bea Expert", True),
        ("Ada Expert", False),
    ]
    assert page["current"][0]["merge_into_handle"] == "C2 handle"
    assert page["yours"]["decision"] == "merge"
    assert page["summary"] == MIXED


def test_the_run_summary_counts_each_cluster_and_marks_the_callers_value(decisions):
    decisions.save(RUN, "C0", {"decision": "term"}, ADA)
    decisions.save(RUN, "C0", {"decision": "term"}, BEA)
    decisions.save(RUN, "C1", {"decision": "merge", "merge_into": "C0"}, ADA)
    decisions.save(RUN, "C2", {"decision": "unsure"}, BEA)
    decisions.save(RUN, "C2", {"decision": "not_term"}, ADA)

    run = decisions.run(RUN, ADA)

    assert len(run["decisions"]) == 5
    assert run["clusters"]["C0"] == {
        "counts": {"term": 2},
        "summary": "term",
        "merge_into": [],
        "yours": "term",
    }
    assert run["clusters"]["C1"]["merge_into"] == ["C0"]
    assert run["clusters"]["C2"]["summary"] == MIXED
    assert run["clusters"]["C2"]["yours"] == "not_term"
    assert "L1:0" not in run["clusters"]


def test_decisions_stay_with_their_run(decisions):
    decisions.save(RUN, "C0", {"decision": "term"}, ADA)

    assert decisions.run(OTHER, ADA)["decisions"] == []
    assert decisions.run(RUN, ADA)["decisions"][0]["run_id"] == RUN


def test_a_tree_parent_takes_a_decision_too(decisions):
    answer = decisions.save(RUN, "L1:0", {"decision": "term"}, ADA)
    assert answer["node"] == "L1:0"


@pytest.mark.parametrize(
    ("run_id", "node"),
    [(RUN, "C9"), ("terms_none", "C0"), (OTHER, "C0")],
)
def test_an_unknown_run_or_cluster_is_not_found(decisions, run_id, node):
    with pytest.raises(TermRunNotFound):
        decisions.save(run_id, node, {"decision": "term"}, ADA)
    with pytest.raises(TermRunNotFound):
        decisions.cluster(run_id, node, ADA)


def test_a_merge_into_a_baseline_cluster_is_refused(decisions):
    # The baseline has a "C0" too, but only half clusters are targets.
    with pytest.raises(InvalidDecision, match="C7 is not a cluster"):
        decisions.save(RUN, "C0", {"decision": "merge", "merge_into": "C7"}, ADA)


@pytest.mark.parametrize("actor", [SYSTEM, Actor()])
def test_only_a_signed_in_member_decides(decisions, actor):
    with pytest.raises(NotAllowed, match="belongs to a person"):
        decisions.save(RUN, "C0", {"decision": "term"}, actor)


def test_without_a_store_decisions_are_unavailable(rows):  # noqa: F811
    decisions = TermDecisions(None, TermClusters(rows))
    with pytest.raises(ManagementUnavailable):
        decisions.run(RUN, ADA)


def test_the_export_has_one_row_per_current_decision_by_cluster(decisions):
    decisions.save(RUN, "C1", {"decision": "unsure"}, BEA)
    decisions.save(RUN, "C0", {"decision": "unsure"}, ADA)
    decisions.save(
        RUN,
        "C0",
        {"decision": "term", "label": "short sleep", "definition": "=1+1"},
        ADA,
    )
    decisions.save(RUN, "C0", {"decision": "not_term"}, BEA)

    rows = decisions.export_rows(RUN)

    assert [(r["cluster"], r["user"], r["decision"]) for r in rows] == [
        ("C0", "Ada Expert", "term"),
        ("C0", "Bea Expert", "not_term"),
        ("C1", "Bea Expert", "unsure"),
    ]
    first = rows[0]
    assert set(first) == set(CSV_COLUMNS)
    assert first["keywords"] == "sleep"
    assert first["central_members"] == "people sleep less | people sleep badly"
    assert first["label"] == "short sleep" and first["definition"] == "=1+1"
    assert first["run_id"] == RUN and first["handle"] == "C0 handle"
    assert rows[2]["central_members"] == "they feel tired"
    assert half("people sleep less") not in first["central_members"]

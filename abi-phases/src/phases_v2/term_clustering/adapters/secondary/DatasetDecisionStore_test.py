"""The decision store, against a real local dataset catalog."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from naas_abi_core.services.dataset.adapters.secondary.DatasetSecondaryAdapterDuckLake import (
    DatasetSecondaryAdapterDuckLake,
)
from naas_abi_core.services.dataset.DatasetService import DatasetService

from phases_v2.datasets.row_store import DatasetRowStore
from phases_v2.datasets.store import ensure_datasets
from phases_v2.term_clustering.adapters.secondary.DatasetDecisionStore import (
    DECISIONS,
    DatasetDecisionStore,
)
from phases_v2.term_clustering.interfaces import (
    MERGE,
    NOT_TERM,
    TERM,
    UNSURE,
    Decision,
)

AT = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)


def _decision(decision_id, minutes=0, **changes) -> Decision:
    values = dict(
        decision_id=decision_id,
        run_id="terms_a",
        node="C0",
        user_id="user-1",
        decided_at=AT + timedelta(minutes=minutes),
        decision=TERM,
    )
    values.update(changes)
    return Decision(**values)


@pytest.fixture
def rows(tmp_path):
    dataset = DatasetService(
        adapter=DatasetSecondaryAdapterDuckLake(
            catalog=f"sqlite:{tmp_path / 'catalog.sqlite'}",
            data_path=str(tmp_path / "warehouse") + "/",
        )
    )
    ensure_datasets(dataset)
    return DatasetRowStore(dataset)


@pytest.fixture
def store(rows):
    return DatasetDecisionStore(rows)


def test_a_decision_is_written_and_read_back_whole(store):
    store.add(
        _decision(
            "d1",
            decision=MERGE,
            merge_into="C3",
            label="short sleep",
            definition="Less than six hours.\nPer night.",
            comment="It's the same as C3.",
        )
    )

    [back] = store.current("terms_a")
    assert back == _decision(
        "d1",
        decision=MERGE,
        merge_into="C3",
        label="short sleep",
        definition="Less than six hours.\nPer night.",
        comment="It's the same as C3.",
    )
    assert back.decided_at.tzinfo is not None


def test_a_new_decision_keeps_the_earlier_one_in_the_history(store):
    store.add(_decision("d1", 0))
    store.add(_decision("d2", 5, decision=NOT_TERM))

    assert [d.decision_id for d in store.current("terms_a", "C0")] == ["d2"]
    assert [d.decision_id for d in store.history("terms_a", "C0")] == ["d2", "d1"]
    assert [d.decision_id for d in store.history("terms_a", "C0", limit=1)] == ["d2"]


def test_each_expert_has_a_current_decision_on_each_cluster(store):
    store.add(_decision("a", 0))
    store.add(_decision("b", 1, user_id="user-2", decision=UNSURE))
    store.add(_decision("c", 2, node="C1"))
    store.add(_decision("d", 3, user_id="user-2"))
    store.add(_decision("e", 4, run_id="terms_b"))

    assert [d.decision_id for d in store.current("terms_a")] == ["d", "c", "a"]
    assert [d.decision_id for d in store.current("terms_a", "C0")] == ["d", "a"]
    assert [d.decision_id for d in store.current("terms_b")] == ["e"]


def test_a_run_or_a_cluster_without_decisions_has_none(store):
    store.add(_decision("a"))

    assert store.current("terms_z") == []
    assert store.history("terms_a", "C9") == []
    # A value is data, not SQL.
    assert store.current("terms_a", "C0' OR '1'='1") == []


def test_a_stored_decision_without_a_time_is_an_error(store, rows):
    rows.write_rows(
        DECISIONS,
        [
            {
                "decision_id": "bad",
                "run_id": "terms_a",
                "node": "C0",
                "user_id": "user-1",
                "decision": TERM,
            }
        ],
    )

    with pytest.raises(ValueError, match="bad has no time"):
        store.history("terms_a", "C0")


def test_a_store_that_cannot_be_read_raises():
    class Broken:
        def query(self, sql):
            raise RuntimeError("catalog unreachable")

        def write_rows(self, name, rows):
            raise RuntimeError("catalog unreachable")

    store = DatasetDecisionStore(Broken())
    with pytest.raises(RuntimeError, match="unreachable"):
        store.current("terms_a")
    with pytest.raises(RuntimeError, match="unreachable"):
        store.add(_decision("d1"))

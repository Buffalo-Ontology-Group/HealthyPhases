"""The request store, against a real local dataset catalog."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from naas_abi_core.services.dataset.adapters.secondary.DatasetSecondaryAdapterDuckLake import (
    DatasetSecondaryAdapterDuckLake,
)
from naas_abi_core.services.dataset.DatasetService import DatasetService

from phases_v2.datasets.row_store import DatasetRowStore
from phases_v2.datasets.store import ensure_datasets
from phases_v2.term_clustering.adapters.secondary.DatasetRequestStore import (
    DatasetRequestStore,
)
from phases_v2.term_clustering.interfaces import (
    FAILED,
    PENDING,
    RUNNING,
    SUCCEEDED,
    ClusteringRequest,
    RequestNotFound,
)

AT = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)


def _request(request_id: str, minutes: int = 0, **changes) -> ClusteringRequest:
    values = dict(
        request_id=request_id,
        status=PENDING,
        collection_id="solitude",
        model_id="openai/gpt-4.1-mini",
        prompt_id="cond_1",
        chunker_id="window_1_abc",
        min_cluster_size=40,
        max_cost_usd=20.0,
        snapshot=12345678901,
        planned_run_id="terms_a",
        estimate={"usd": 0.11, "halves": 63582},
        requested_by="user-1",
        requested_at=AT + timedelta(minutes=minutes),
    )
    values.update(changes)
    return ClusteringRequest(**values)


@pytest.fixture
def store(tmp_path):
    dataset = DatasetService(
        adapter=DatasetSecondaryAdapterDuckLake(
            catalog=f"sqlite:{tmp_path / 'catalog.sqlite'}",
            data_path=str(tmp_path / "warehouse") + "/",
        )
    )
    ensure_datasets(dataset)
    return DatasetRequestStore(DatasetRowStore(dataset))


def test_a_request_is_written_and_read_back_whole(store):
    request = _request("r1")

    store.save(request)

    back = store.get("r1")
    assert back.estimate == {"usd": 0.11, "halves": 63582}
    assert back.snapshot == 12345678901 and back.min_cluster_size == 40
    assert back.requested_at == AT and back.started_at is None
    assert (back.status, back.planned_run_id, back.requested_by) == (
        PENDING,
        "terms_a",
        "user-1",
    )


def test_a_second_save_is_an_upsert(store):
    store.save(_request("r1"))
    store.save(_request("r1", status=SUCCEEDED, run_id="terms_b"))

    assert [r.status for r in store.recent()] == [SUCCEEDED]
    assert store.get("r1").run_id == "terms_b"


def test_an_unknown_request_is_not_found(store):
    with pytest.raises(RequestNotFound):
        store.get("nope")


def test_pending_active_and_recent_keep_their_order(store):
    store.save(_request("old", 0, status=RUNNING))
    store.save(_request("new", 2))
    store.save(_request("done", 1, status=FAILED))

    assert [r.request_id for r in store.pending()] == ["new"]
    assert [r.request_id for r in store.active()] == ["old", "new"]
    assert [r.request_id for r in store.recent()] == ["new", "done", "old"]
    assert [r.request_id for r in store.recent(1)] == ["new"]


def test_recent_keeps_the_requesters_asked_for_before_the_limit(store):
    for minute in range(5):
        store.save(_request(f"other{minute}", 10 + minute, requested_by="user-2"))
    store.save(_request("mine", 0, requested_by="user-1"))
    store.save(_request("by-email", 1, requested_by="one@example.org"))
    store.save(_request("by-key", 2, requested_by=None))

    # The caller's own are older than the limit of everyone's latest.
    assert [r.request_id for r in store.recent(2)] == ["other4", "other3"]
    mine = store.recent(2, requested_by={"user-1", "one@example.org"})
    assert [r.request_id for r in mine] == ["by-email", "mine"]
    assert [r.request_id for r in store.recent(5, requested_by={None})] == ["by-key"]
    assert store.recent(5, requested_by=set()) == []
    # A requester is data, not SQL.
    assert store.recent(5, requested_by={"x' OR '1'='1"}) == []


def test_the_requests_of_a_run_are_found_by_planned_or_written_id(store):
    store.save(_request("planned", 0))
    store.save(_request("written", 1, planned_run_id="terms_x", run_id="terms_a"))
    store.save(_request("other", 2, planned_run_id="terms_z"))

    assert [r.request_id for r in store.for_run("terms_a")] == [
        "written",
        "planned",
    ]


def test_ids_are_data_not_sql(store):
    store.save(_request("r1"))

    assert store.for_run("x' OR '1'='1") == []
    with pytest.raises(RequestNotFound):
        store.get("r1' OR '1'='1")


def test_a_request_with_no_estimate_reads_back_empty(store):
    store.save(replace(_request("r1"), estimate={}))

    assert store.get("r1").estimate == {}

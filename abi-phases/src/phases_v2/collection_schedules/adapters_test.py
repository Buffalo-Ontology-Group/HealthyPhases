"""The adapters of collection schedules, success and failure paths."""

from __future__ import annotations

import os
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from naas_abi_core.services.dataset.adapters.secondary.DatasetSecondaryAdapterDuckLake import (
    DatasetSecondaryAdapterDuckLake,
)
from naas_abi_core.services.dataset.DatasetService import DatasetService

from phases_v2.collection_schedules.adapters.secondary.DagsterRunMonitor import (
    TAGS,
    DagsterRunMonitor,
    container_started_at,
    is_lost,
)
from phases_v2.collection_schedules.adapters.secondary.DatasetScheduleStore import (
    DatasetScheduleStore,
)
from phases_v2.collection_schedules.adapters.secondary.LocalDiskSpace import (
    LocalDiskSpace,
)
from phases_v2.collection_schedules.adapters.secondary.PubmedScheduleSearches import (
    PubmedScheduleSearches,
    UnavailableSearches,
)
from phases_v2.collection_schedules.interfaces import (
    DOWNLOAD,
    PIPELINE,
    REFRESH,
    Process,
    RefreshIncomplete,
    Schedule,
    ScheduleNotFound,
    ScheduleState,
    Source,
    SourceUnavailable,
)
from phases_v2.datasets.row_store import DatasetRowStore
from phases_v2.datasets.store import ensure_datasets
from pubmed.application.pubmed_service import PubmedService
from pubmed.domain.pubmed_errors import AcquisitionError
from pubmed.tests.pubmed_saved_searches_test import FlakySource
from pubmed.tests.pubmed_service_test import MemoryStorage, MemoryStore

NOW = datetime(2026, 12, 6, 8, 0, tzinfo=UTC)
BOOT = NOW.timestamp()


# -- lost Dagster runs -----------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "created", "booted", "lost"),
    [
        (None, None, BOOT, False),  # not started yet: its sensor starts it
        ("STARTED", BOOT + 60, BOOT, False),  # running in this container
        ("STARTING", BOOT + 60, BOOT, False),
        ("QUEUED", BOOT + 60, BOOT, False),
        ("STARTED", BOOT - 60, BOOT, True),  # its container is gone
        ("NOT_STARTED", BOOT - 60, BOOT, True),
        ("CANCELING", BOOT - 60, BOOT, True),
        ("SUCCESS", BOOT + 60, BOOT, True),  # ended without its result
        ("FAILURE", BOOT + 60, BOOT, True),
        ("CANCELED", BOOT + 60, BOOT, True),
        ("STARTED", BOOT - 60, None, False),  # start of the container unknown
    ],
)
def test_the_lost_run_rule(status, created, booted, lost):
    assert is_lost(status, created, booted) is lost


class Instance:
    def __init__(self, records):
        self.records = records
        self.filters = []

    def get_run_records(self, filters=None, limit=None):
        self.filters.append((filters.tags, limit))
        return self.records


def record(status, created):
    import dagster as dg

    return SimpleNamespace(
        dagster_run=SimpleNamespace(status=dg.DagsterRunStatus(status)),
        create_timestamp=created,
    )


def test_the_monitor_finds_the_newest_run_by_the_tag_of_its_work():
    instance = Instance(
        [record("STARTED", datetime.fromtimestamp(BOOT - 3600, tz=UTC))]
    )
    monitor = DagsterRunMonitor(instance, booted_at=lambda: BOOT)

    assert monitor.lost(PIPELINE, "request-1") is True
    assert monitor.lost(DOWNLOAD, "dl-1") is True
    assert monitor.lost(REFRESH, "cycle-1") is True
    assert instance.filters == [
        ({"phases_v2/request_id": "request-1"}, 1),
        ({"pubmed/request_id": "dl-1"}, 1),
        ({"phases_v2/schedule_cycle": "cycle-1"}, 1),
    ]
    assert DagsterRunMonitor(Instance([]), lambda: BOOT).lost(PIPELINE, "r") is False
    alive = Instance([record("STARTED", datetime.fromtimestamp(BOOT + 5, tz=UTC))])
    assert DagsterRunMonitor(alive, lambda: BOOT).lost(PIPELINE, "r") is False


def test_the_tags_are_those_that_the_runs_carry():
    from phases_v2.orchestrations.PhasesV2Orchestration import (
        REQUEST_TAG,
        SCHEDULE_CYCLE_TAG,
    )
    from pubmed.orchestrations.pubmed_orchestration import TAG

    assert TAGS == {
        REFRESH: SCHEDULE_CYCLE_TAG,
        DOWNLOAD: TAG,
        PIPELINE: REQUEST_TAG,
    }


def test_the_container_start_comes_from_process_1(tmp_path):
    (tmp_path / "1").mkdir()
    # Field 22 is the start time in clock ticks; the name has a space and ")".
    fields = ["S", *["0"] * 18, "250", "0"]
    (tmp_path / "1" / "stat").write_text(f"1 (dagster dev) x) {' '.join(fields)}\n")
    (tmp_path / "stat").write_text("cpu 1 2 3\nbtime 1764000000\n")

    assert container_started_at(tmp_path) == 1764000000 + 250 / os.sysconf("SC_CLK_TCK")
    assert container_started_at(tmp_path / "missing") is None


# -- disk space ---------------------------------------------------------------


def test_free_space_is_read_on_the_nearest_folder_that_exists(tmp_path):
    assert LocalDiskSpace(tmp_path / "storage" / "datasets").free_bytes() > 0
    assert LocalDiskSpace(tmp_path).free_bytes() > 0


# -- the dataset store ----------------------------------------------------------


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


def schedule(schedule_id="s1", collection_id="c1"):
    return Schedule(
        schedule_id=schedule_id,
        collection_id=collection_id,
        owner_id="user-ada",
        source=Source("solitude", "2020-01-01", ""),
        query_id="q1",
        interval_hours=24,
        process=Process("window_1", ("a@v1", "b@v2"), "openai/gpt-4.1-mini"),
        enabled=True,
        created_at=NOW,
        updated_at=NOW,
        process_changed_at=NOW,
    )


def test_schedules_and_states_round_trip_on_the_datasets(rows):
    store = DatasetScheduleStore(rows)
    store.save(schedule())
    store.save(schedule("s2", "c2"))
    store.save(replace(schedule("s3"), deleted_at=NOW))
    state = ScheduleState(
        "s1",
        status="running",
        cycle_id="cycle-1",
        started_at=NOW,
        matches=321,
        members_added=0,
        download_request_ids=("dl-1", "dl-2"),
        request_id="r1",
        submitted_at=NOW,
        completed_request_id="r0",
        completed_at=NOW,
    )
    store.save_state(state)

    assert store.schedule("s1") == schedule()
    assert sorted(s.schedule_id for s in store.schedules()) == ["s1", "s2"]
    assert [s.schedule_id for s in store.schedules("c1")] == ["s1"]
    assert store.schedule("s3").deleted_at == NOW
    assert store.state("s1") == state
    assert store.states() == {"s1": state}
    assert store.state("s2") is None
    with pytest.raises(ScheduleNotFound):
        store.schedule("nope")

    store.save_state(replace(state, status="succeeded"))
    assert store.state("s1").status == "succeeded"
    assert len(rows.query("SELECT * FROM collection_schedule_states")) == 1


# -- PubMed ------------------------------------------------------------------------


def pubmed(count=5):
    publisher = PubmedService(MemoryStore(), FlakySource(count), MemoryStorage())
    return publisher, PubmedScheduleSearches(lambda: publisher)


def test_pubmed_counts_tracks_refreshes_and_follows_downloads():
    publisher, searches = pubmed()

    assert searches.count(Source("solitude")) == 2  # FakeSource.count
    query_id = searches.track(Source("solitude", "2020-01-01"))
    result = searches.refresh(query_id)

    assert (result.matches, result.members_added, result.downloads_queued) == (5, 5, 5)
    assert searches.active_downloads() == result.request_ids
    searches.fail_download(result.request_ids[0], "lost")
    assert searches.active_downloads() == []
    failed = publisher.store.rows("run_requests")[0]
    assert (failed["status"], failed["error"]) == ("failed", "lost")
    assert len(publisher.store.rows("queries")) == 1


def test_pubmed_failures_become_source_unavailable():
    publisher, searches = pubmed()
    query_id = searches.track(Source("solitude"))

    publisher.source.down = True
    with pytest.raises(RefreshIncomplete) as partial:
        searches.refresh(query_id)
    assert partial.value.result["matches"] == 5

    publisher.source.down = False

    def listing_fails(*_args, **_kwargs):
        raise AcquisitionError("NCBI request failed after three attempts")

    publisher.source.search_ids = listing_fails
    with pytest.raises(SourceUnavailable, match="Nothing changed"):
        searches.refresh(query_id)

    publisher.source.error = AcquisitionError("HTTP 503")
    with pytest.raises(SourceUnavailable, match="HTTP 503"):
        searches.count(Source("solitude"))


def test_without_pubmed_every_use_says_why():
    searches = UnavailableSearches("PubMed is not set up on this deployment.")
    with pytest.raises(SourceUnavailable, match="not set up"):
        searches.count(Source("solitude"))
    with pytest.raises(SourceUnavailable, match="not set up"):
        searches.refresh("q1")

"""Each step of the run cycle, as the sensor and the refresh job move it on."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from phases_v2.collection_schedules.cycle import (
    LOST_DOWNLOAD,
    LOST_PIPELINE,
    LOST_REFRESH,
    LOST_REQUEST,
    REFRESH_OVERDUE,
    SEARCH_GONE,
    ScheduleCycle,
    planned_request_id,
)
from phases_v2.collection_schedules.domain import CollectionSchedules
from phases_v2.collection_schedules.fakes import (
    Clock,
    FakeCollections,
    FakeDisk,
    FakeMonitor,
    FakePipeline,
    FakeProcessCheck,
    FakeScheduleStore,
    FakeSearches,
    artifact,
    incomplete,
)
from phases_v2.collection_schedules.interfaces import (
    DOWNLOAD,
    PIPELINE,
    REFRESH,
    Launch,
    Process,
    RefreshResult,
    SavedSearchMissing,
    Source,
    SourceUnavailable,
)
from phases_v2.ownership import Actor

ADA = Actor.user("user-ada", "Ada")
PROCESS = Process("window_1", ("solitude_what@v1",), "openai/gpt-4.1-mini")
GB = 1024**3


@pytest.fixture
def env():
    clock = Clock()
    store = FakeScheduleStore()
    searches = FakeSearches(matches={"solitude": 321, "loneliness": 50})
    collections = FakeCollections(owners={"solitude": "user-ada", "other": None})
    pipeline = FakePipeline(
        collections={"solitude": [artifact("1"), artifact("2")], "other": []},
        clock=clock,
    )
    monitor = FakeMonitor()
    disk = FakeDisk()
    schedules = CollectionSchedules(
        store, searches, collections, FakeProcessCheck(), clock=clock
    )
    cycle = ScheduleCycle(
        store, searches, collections, pipeline, monitor, disk, clock=clock
    )
    created = schedules.create("solitude", Source("solitude"), PROCESS, 24, ADA)
    return SimpleNamespace(
        clock=clock,
        store=store,
        searches=searches,
        collections=collections,
        pipeline=pipeline,
        monitor=monitor,
        disk=disk,
        schedules=schedules,
        cycle=cycle,
        schedule_id=created["schedule_id"],
        query_id=created["query_id"],
    )


def state(env, schedule_id=None):
    return env.store.state(schedule_id or env.schedule_id)


def refreshed(env, result=None, schedule_id=None):
    """The sensor starts the run, and the refresh job does its work."""
    env.searches.next_refresh = result or RefreshResult(matches=321)
    launches = env.cycle.tick()
    assert [launch.schedule_id for launch in launches] == [
        schedule_id or env.schedule_id
    ]
    env.cycle.refresh(launches[0].schedule_id, launches[0].cycle_id)
    return launches[0]


def complete_run(env):
    """One whole run with new work: refresh, queue, and a run that succeeds."""
    refreshed(env)
    env.cycle.tick()
    request_id = state(env).request_id
    env.pipeline.finish(request_id)
    env.cycle.tick()
    assert state(env).status == "succeeded"
    return request_id


def next_day(env):
    env.clock.advance(hours=24)


# -- step 1: due, and the disk stop ------------------------------------------


def test_a_due_run_starts_its_refresh_job_and_a_new_one_waits(env):
    launches = env.cycle.tick()

    assert launches == [Launch(env.schedule_id, state(env).cycle_id)]
    assert state(env).status == "refreshing"
    assert state(env).started_at == env.clock.now


def test_a_run_that_is_not_due_or_disabled_does_not_start(env):
    complete_run(env)
    env.clock.advance(hours=23)
    assert env.cycle.tick() == []

    env.schedules.update("solitude", env.schedule_id, ADA, enabled=False)
    env.clock.advance(hours=2)
    assert env.cycle.tick() == []

    env.schedules.update("solitude", env.schedule_id, ADA, enabled=True)
    assert len(env.cycle.tick()) == 1


def test_less_than_5_gb_free_fails_the_run_and_downloads_nothing(env):
    env.disk.free = 4 * GB

    assert env.cycle.tick() == []

    failed = state(env)
    assert failed.status == "failed"
    assert "4.0 GB" in failed.error and "5 GB" in failed.error
    assert "downloaded nothing" in failed.error
    assert env.searches.refreshed == []
    # The next run still happens, one interval after the start of this one.
    env.disk.free = 30 * GB
    env.clock.advance(hours=23)
    assert env.cycle.tick() == []
    env.clock.advance(hours=1)
    assert len(env.cycle.tick()) == 1


def test_a_disk_that_cannot_be_read_fails_the_run(env):
    env.disk.error = OSError("No such file or directory: 'storage'")
    assert env.cycle.tick() == []
    assert state(env).status == "failed"
    assert "could not be read" in state(env).error


# -- step 2: the refresh -----------------------------------------------------


def test_the_refresh_records_its_results_and_makes_no_saved_search(env):
    tracked = dict(env.searches.tracked)

    refreshed(
        env,
        RefreshResult(
            matches=321,
            members_added=3,
            downloads_queued=3,
            waiting_for_retry=65,
            in_progress=0,
            request_ids=["dl-1"],
        ),
    )

    s = state(env)
    assert s.status == "downloading"
    assert (s.matches, s.members_added, s.downloads_queued) == (321, 3, 3)
    assert (s.waiting_for_retry, s.in_progress) == (65, 0)
    assert s.download_request_ids == ("dl-1",)
    assert env.searches.refreshed == [env.query_id]
    assert env.searches.tracked == tracked


def test_a_refresh_job_runs_only_for_its_own_run(env):
    launch = env.cycle.tick()[0]

    assert env.cycle.refresh(env.schedule_id, "another-cycle") is None
    assert env.cycle.refresh(launch.schedule_id, launch.cycle_id).status == (
        "downloading"
    )
    # Started twice, the job does nothing the second time.
    assert env.cycle.refresh(launch.schedule_id, launch.cycle_id) is None
    assert env.searches.refreshed == [env.query_id]


def test_the_sensor_asks_again_for_the_refresh_job_while_it_runs(env):
    first = env.cycle.tick()
    assert env.cycle.tick() == first


def test_pubmed_not_available_fails_the_run_and_the_next_still_happens(env):
    refreshed(env, SourceUnavailable("NCBI did not answer: HTTP 503"))

    s = state(env)
    assert s.status == "failed"
    assert s.error == "PubMed is not available: NCBI did not answer: HTTP 503"
    next_day(env)
    assert len(env.cycle.tick()) == 1


def test_a_refresh_that_stops_part_way_keeps_what_it_queued(env):
    refreshed(
        env,
        incomplete(RefreshResult(matches=900, members_added=200, request_ids=["dl-1"])),
    )

    s = state(env)
    assert s.status == "failed"
    assert "ESummary timed out" in s.error
    assert s.members_added == 200
    assert s.download_request_ids == ("dl-1",)


# -- step 3: the downloads ---------------------------------------------------


def test_the_run_waits_until_its_downloads_end(env):
    refreshed(env, RefreshResult(matches=321, request_ids=["dl-1", "dl-2"]))
    env.searches.downloads["dl-1"] = "succeeded"
    env.searches.downloads["dl-2"] = "running"

    env.cycle.tick()
    assert state(env).status == "downloading"
    assert env.pipeline.submitted == []

    env.searches.downloads["dl-2"] = "partial"
    env.cycle.tick()
    assert state(env).status == "running"


def test_a_lost_download_of_another_source_does_not_block_for_ever(env):
    env.searches.downloads["old-dl"] = "running"
    env.monitor.lost_runs.add((DOWNLOAD, "old-dl"))
    refreshed(env, RefreshResult(matches=321, request_ids=["dl-1"]))

    env.cycle.tick()
    assert env.searches.downloads["old-dl"] == "failed"
    assert state(env).status == "downloading"

    env.searches.downloads["dl-1"] = "succeeded"
    env.cycle.tick()
    assert state(env).status == "running"


def test_a_lost_download_run_fails_the_run_and_its_request(env):
    refreshed(env, RefreshResult(matches=321, request_ids=["dl-1"]))
    env.monitor.lost_runs.add((DOWNLOAD, "dl-1"))

    env.cycle.tick()

    assert state(env).status == "failed"
    assert state(env).error == LOST_DOWNLOAD
    assert env.searches.failed == {"dl-1": LOST_REQUEST}
    assert env.pipeline.submitted == []


# -- step 4: new work --------------------------------------------------------


def test_the_first_run_queues_the_pinned_process_for_the_owner(env):
    refreshed(env)
    env.cycle.tick()

    s = state(env)
    assert s.status == "running"
    assert s.work_reason == "No scheduled run has completed yet."
    assert env.pipeline.submitted == [
        {
            "request_id": s.request_id,
            "collection_id": "solitude",
            "process": PROCESS,
            "requested_by": "user-ada",
        }
    ]


def test_no_new_work_so_no_run(env):
    complete_run(env)
    next_day(env)

    refreshed(env)
    env.cycle.tick()

    assert state(env).status == "no_new_work"
    assert len(env.pipeline.submitted) == 1


def test_new_papers_in_the_collection_so_a_run(env):
    complete_run(env)
    next_day(env)
    env.pipeline.collections["solitude"].append(artifact("3"))

    refreshed(env, RefreshResult(matches=322, members_added=1))
    env.cycle.tick()

    assert state(env).status == "running"
    assert state(env).work_reason == "1 new paper in the collection."
    assert len(env.pipeline.submitted) == 2


def test_a_paper_whose_pdf_came_later_is_new_work_too(env):
    # A member added on an earlier day joins the collection once its PDF is
    # ready, for example after its 30-day retry: the refresh adds no member.
    complete_run(env)
    next_day(env)
    env.pipeline.collections["solitude"].append(artifact("retried"))

    refreshed(env, RefreshResult(matches=321, members_added=0))
    env.cycle.tick()

    assert state(env).status == "running"


def test_a_process_change_so_a_run(env):
    complete_run(env)
    env.clock.advance(hours=2)
    newer = Process("window_1", ("solitude_what@v2",), "openai/gpt-4.1-mini")
    env.schedules.update("solitude", env.schedule_id, ADA, process=newer)
    next_day(env)

    refreshed(env)
    env.cycle.tick()

    assert state(env).status == "running"
    assert "changed" in state(env).work_reason
    assert env.pipeline.submitted[-1]["process"] == newer


def test_a_process_set_back_before_the_next_run_is_no_new_work(env):
    complete_run(env)
    env.clock.advance(hours=1)
    newer = Process("window_1", ("solitude_what@v2",), "openai/gpt-4.1-mini")
    env.schedules.update("solitude", env.schedule_id, ADA, process=newer)
    env.clock.advance(hours=1)
    back = Process("window_1", ("solitude_what@v1",), "openai/gpt-4.1-mini")
    env.schedules.update("solitude", env.schedule_id, ADA, process=back)
    next_day(env)

    refreshed(env)
    env.cycle.tick()

    assert state(env).status == "no_new_work"
    assert len(env.pipeline.submitted) == 1


def test_a_change_of_frequency_alone_is_no_new_work(env):
    complete_run(env)
    env.schedules.update("solitude", env.schedule_id, ADA, interval_hours=168)
    env.clock.advance(hours=168)

    refreshed(env)
    env.cycle.tick()

    assert state(env).status == "no_new_work"


def test_a_failed_run_is_not_completed_so_the_next_run_queues_again(env):
    refreshed(env)
    env.cycle.tick()
    env.pipeline.finish(state(env).request_id, "failed", "Paper ingestion failed")
    env.cycle.tick()
    assert state(env).status == "failed"
    assert "Paper ingestion failed" in state(env).error
    assert state(env).request_status == "failed"
    assert state(env).completed_request_id == ""
    next_day(env)

    refreshed(env)
    env.cycle.tick()

    assert state(env).status == "running"
    assert len(env.pipeline.submitted) == 2


def test_a_run_with_some_failed_chunks_is_completed(env):
    # Failed chunks do not fail the request: it ends as succeeded.
    first = complete_run(env)
    assert state(env).completed_request_id == first
    next_day(env)

    refreshed(env)
    env.cycle.tick()

    assert state(env).status == "no_new_work"


def test_a_collection_above_10000_papers_fails_with_the_reason(env):
    env.pipeline.refusals["solitude"] = (
        "This collection has 10,001 papers, and one run reads at most 10,000."
    )
    refreshed(env)
    env.cycle.tick()

    assert state(env).status == "failed"
    assert "10,001 papers" in state(env).error
    next_day(env)
    assert len(env.cycle.tick()) == 1


# -- step 5: wait for the other Phase v2 requests ----------------------------


@pytest.mark.parametrize("status", ["pending", "running"])
def test_wait_while_another_phase_v2_request_is_pending_or_running(env, status):
    other = env.pipeline.other_request(status)
    refreshed(env)

    env.cycle.tick()
    env.cycle.tick()
    assert state(env).status == "waiting"
    assert env.pipeline.submitted == []

    env.pipeline.finish(other)
    env.cycle.tick()
    assert state(env).status == "running"


def test_a_lost_request_of_another_source_does_not_block_for_ever(env):
    other = env.pipeline.other_request("running")
    env.monitor.lost_runs.add((PIPELINE, other))
    refreshed(env)

    env.cycle.tick()

    assert env.pipeline.requests[other]["status"] == "failed"
    assert env.pipeline.requests[other]["error"] == LOST_REQUEST
    assert state(env).status == "running"


def test_a_model_that_is_no_longer_available_fails_the_run(env):
    env.pipeline.submit_error = (
        "The selected model_id is unavailable on this deployment"
    )
    refreshed(env)
    env.cycle.tick()

    assert state(env).status == "failed"
    assert "model_id is unavailable" in state(env).error
    next_day(env)
    assert len(env.cycle.tick()) == 1


# -- step 6: follow the request ----------------------------------------------


def test_the_run_follows_its_request_to_the_end(env):
    refreshed(env)
    env.cycle.tick()
    request_id = state(env).request_id

    env.pipeline.requests[request_id]["status"] = "running"
    env.cycle.tick()
    assert state(env).status == "running"
    assert state(env).request_status == "running"

    env.pipeline.finish(request_id)
    env.cycle.tick()
    s = state(env)
    assert (s.status, s.request_status) == ("succeeded", "succeeded")
    assert s.completed_request_id == request_id
    assert s.completed_at == s.submitted_at
    assert s.finished_at == env.clock.now


# -- lost Dagster runs -------------------------------------------------------


def test_a_lost_refresh_job_fails_the_run_and_the_next_run_happens(env):
    launch = env.cycle.tick()[0]
    env.monitor.lost_runs.add((REFRESH, launch.cycle_id))

    assert env.cycle.tick() == []
    assert state(env).status == "failed"
    assert state(env).error == LOST_REFRESH
    # A refresh job that still ends later changes nothing.
    assert env.cycle.refresh(launch.schedule_id, launch.cycle_id) is None
    next_day(env)
    assert len(env.cycle.tick()) == 1


def test_a_lost_phase_v2_run_is_recorded_and_queued_again_next_time(env):
    refreshed(env)
    env.cycle.tick()
    request_id = state(env).request_id
    env.pipeline.requests[request_id]["status"] = "running"
    env.monitor.lost_runs.add((PIPELINE, request_id))

    env.cycle.tick()

    assert state(env).status == "failed"
    assert state(env).error == LOST_PIPELINE
    assert state(env).request_status == "failed"
    assert env.pipeline.requests[request_id]["status"] == "failed"
    # Nothing waits for it any more, and the next run queues a new request.
    next_day(env)
    refreshed(env)
    env.cycle.tick()
    assert state(env).status == "running"
    assert state(env).request_id != request_id


# -- one schedule at a time --------------------------------------------------


def test_one_schedule_moves_at_a_time(env):
    # Both are due: the one due first goes first.
    env.clock.advance(minutes=1)
    second = env.schedules.create("other", Source("loneliness"), PROCESS, 24, ADA)[
        "schedule_id"
    ]
    env.pipeline.collections["other"] = [artifact("9")]

    first_launch = env.cycle.tick()
    assert [launch.schedule_id for launch in first_launch] == [env.schedule_id]
    # While the first run is active, the second does not start.
    env.cycle.refresh(env.schedule_id, first_launch[0].cycle_id)
    env.cycle.tick()
    assert state(env).status == "running"
    assert state(env, second) is None
    assert env.cycle.tick() == []

    env.pipeline.finish(state(env).request_id)
    env.cycle.tick()
    second_launch = env.cycle.tick()
    assert [launch.schedule_id for launch in second_launch] == [second]


def test_an_archived_collection_s_schedules_stop(env):
    env.collections.archived.add("solitude")
    assert env.cycle.tick() == []
    assert state(env) is None


def test_an_active_run_of_an_archived_collection_stops_too(env):
    refreshed(env)
    env.collections.archived.add("solitude")
    env.cycle.tick()
    assert state(env).status == "downloading"
    assert env.pipeline.submitted == []


def test_a_deleted_schedule_stops_even_during_its_refresh(env):
    launch = env.cycle.tick()[0]
    env.schedules.delete("solitude", env.schedule_id, ADA)

    assert env.cycle.refresh(launch.schedule_id, launch.cycle_id) is None
    assert env.searches.refreshed == []
    assert env.cycle.tick() == []


# -- errors and races ---------------------------------------------------------


def test_a_read_error_keeps_the_state_and_the_next_tick_tries_again(env, caplog):
    refreshed(env)
    papers = env.pipeline.papers

    def broken(collection_id):
        raise RuntimeError("catalog connection reset")

    env.pipeline.papers = broken
    env.cycle.tick()
    assert state(env).status == "downloading"
    assert "tries again" in caplog.text

    env.pipeline.papers = papers
    env.cycle.tick()
    assert state(env).status == "running"


def test_the_run_keeps_following_its_request_through_a_read_error(env):
    refreshed(env)
    env.cycle.tick()
    request_id = state(env).request_id
    env.monitor.error = RuntimeError("Dagster run storage timed out")
    env.pipeline.requests[request_id]["status"] = "running"

    env.cycle.tick()
    assert state(env).status == "running"

    env.monitor.error = None
    env.pipeline.finish(request_id)
    env.cycle.tick()
    assert state(env).status == "succeeded"
    assert state(env).completed_request_id == request_id


def test_an_error_while_queueing_fails_the_run(env):
    refreshed(env)

    def broken(collection_id, process, requested_by, request_id):
        raise RuntimeError("commit conflict")

    env.pipeline.submit = broken
    env.cycle.tick()

    assert state(env).status == "failed"
    assert "could not be queued: commit conflict" in state(env).error


def test_a_refused_submission_keeps_why_there_was_new_work(env):
    env.pipeline.submit_error = (
        "The selected model_id is unavailable on this deployment"
    )
    refreshed(env)
    env.cycle.tick()

    assert state(env).status == "failed"
    assert state(env).work_reason == "No scheduled run has completed yet."


def test_a_saved_search_deleted_in_the_library_fails_with_what_to_do(env):
    refreshed(env, SavedSearchMissing(env.query_id))

    assert state(env).status == "failed"
    assert state(env).error == SEARCH_GONE
    next_day(env)
    assert len(env.cycle.tick()) == 1


def test_an_unexpected_refresh_error_is_recorded_then_raised(env):
    env.searches.next_refresh = RuntimeError("store write failed")
    launch = env.cycle.tick()[0]

    with pytest.raises(RuntimeError, match="store write failed"):
        env.cycle.refresh(launch.schedule_id, launch.cycle_id)

    assert state(env).status == "failed"
    assert "store write failed" in state(env).error
    # Nothing blocks the other schedules.
    assert env.cycle.tick() == []


def test_a_refresh_that_ends_during_the_check_is_not_lost(env):
    launch = env.cycle.tick()[0]
    key = (REFRESH, launch.cycle_id)
    env.monitor.lost_runs.add(key)
    env.monitor.meanwhile[key] = lambda: env.cycle.refresh(
        launch.schedule_id, launch.cycle_id
    )

    env.cycle.tick()

    assert state(env).status == "downloading"
    assert state(env).error == ""


def test_a_phase_v2_run_that_succeeds_during_the_check_is_completed(env):
    refreshed(env)
    env.cycle.tick()
    request_id = state(env).request_id
    env.pipeline.requests[request_id]["status"] = "running"
    key = (PIPELINE, request_id)
    env.monitor.lost_runs.add(key)
    env.monitor.meanwhile[key] = lambda: env.pipeline.finish(request_id)

    env.cycle.tick()

    assert state(env).status == "succeeded"
    assert state(env).completed_request_id == request_id
    assert env.pipeline.requests[request_id]["status"] == "succeeded"


def test_a_download_that_ends_during_the_check_is_not_lost(env):
    refreshed(env, RefreshResult(matches=321, request_ids=["dl-1"]))
    key = (DOWNLOAD, "dl-1")
    env.monitor.lost_runs.add(key)
    env.monitor.meanwhile[key] = lambda: env.searches.downloads.update(
        {"dl-1": "succeeded"}
    )

    env.cycle.tick()

    assert env.searches.failed == {}
    assert state(env).status == "running"


# -- the state save fails after the submission (review finding 1) -------------


def test_a_lost_state_save_after_the_submit_follows_that_request(env):
    refreshed(env)
    # DOWNLOADING -> WAITING is saved; the save of RUNNING fails once.
    saves = env.store.save_state

    def fail_running(new_state):
        if new_state.status == "running":
            env.store.save_state = saves
            raise RuntimeError("DuckLake commit conflict")
        saves(new_state)

    env.store.save_state = fail_running
    env.cycle.tick()
    assert state(env).status == "waiting"
    assert len(env.pipeline.submitted) == 1
    request_id = env.pipeline.submitted[0]["request_id"]
    assert request_id == planned_request_id(state(env).cycle_id)

    # The next tick finds the request of this run: it is not "another source".
    env.cycle.tick()
    s = state(env)
    assert (s.status, s.request_id) == ("running", request_id)
    assert s.submitted_at is not None
    assert len(env.pipeline.submitted) == 1

    env.pipeline.finish(request_id)
    env.cycle.tick()
    s = state(env)
    assert (s.status, s.completed_request_id) == ("succeeded", request_id)
    assert len(env.pipeline.submitted) == 1


def test_a_request_that_ended_before_the_state_was_saved_is_followed(env):
    refreshed(env)
    saves = env.store.save_state

    def fail_running(new_state):
        if new_state.status == "running":
            env.store.save_state = saves
            raise RuntimeError("DuckLake commit conflict")
        saves(new_state)

    env.store.save_state = fail_running
    env.cycle.tick()
    request_id = env.pipeline.submitted[0]["request_id"]
    env.pipeline.finish(request_id)

    env.cycle.tick()
    s = state(env)
    assert (s.status, s.completed_request_id) == ("succeeded", request_id)
    assert len(env.pipeline.submitted) == 1


def test_a_submit_error_after_the_request_was_recorded_follows_it(env):
    refreshed(env)
    env.pipeline.error_after_submit = TimeoutError("read timed out")
    env.cycle.tick()
    assert state(env).status == "waiting"
    assert "read timed out" in state(env).error

    env.pipeline.error_after_submit = None
    env.cycle.tick()
    s = state(env)
    assert s.status == "running"
    assert s.request_id == env.pipeline.submitted[0]["request_id"]
    assert s.error == ""
    assert len(env.pipeline.submitted) == 1


def test_each_run_queues_its_own_request_id(env):
    first = complete_run(env)
    next_day(env)
    env.pipeline.collections["solitude"].append(artifact("3"))
    refreshed(env)
    env.cycle.tick()
    second = state(env).request_id
    assert second != first
    assert second == planned_request_id(state(env).cycle_id)


def test_a_request_that_is_gone_fails_the_run_in_plain_words(env):
    refreshed(env)
    env.cycle.tick()
    request_id = state(env).request_id
    del env.pipeline.requests[request_id]

    env.cycle.tick()
    assert state(env).status == "failed"
    assert f"request {request_id} of this run is not found" in state(env).error
    next_day(env)
    assert len(env.cycle.tick()) == 1


# -- time limits and shown errors (review finding 2) -------------------------


def test_a_download_that_never_ends_fails_the_run_after_24_hours(env):
    refreshed(env, RefreshResult(matches=321, request_ids=["dl-1", "dl-2"]))
    env.searches.downloads["dl-1"] = "succeeded"
    env.clock.advance(hours=23, minutes=59)
    env.cycle.tick()
    assert state(env).status == "downloading"

    env.clock.advance(minutes=1)
    assert env.cycle.tick() == []
    s = state(env)
    assert s.status == "failed"
    assert "1 PDF download request did not end within 24 hours" in s.error
    assert "dl-2" in s.error and "dl-1" not in s.error
    assert env.pipeline.submitted == []
    # The request itself is not changed, and the next run starts at once.
    assert env.searches.downloads["dl-2"] == "pending"
    assert len(env.cycle.tick()) == 1


def test_a_stuck_run_does_not_stop_the_other_schedules(env):
    refreshed(env, RefreshResult(matches=321, request_ids=["dl-1"]))
    other = env.schedules.create(
        "other", Source("loneliness"), PROCESS, 24, Actor.user("user-bob", "Bob")
    )
    env.clock.advance(hours=12)
    assert env.cycle.tick() == []  # still waiting for dl-1

    env.clock.advance(hours=12)
    env.cycle.tick()
    assert state(env).status == "failed"
    assert [launch.schedule_id for launch in env.cycle.tick()] == [other["schedule_id"]]


def test_a_refresh_job_that_never_ends_fails_the_run_after_24_hours(env):
    launch = env.cycle.tick()[0]
    env.clock.advance(hours=24)

    assert env.cycle.tick() == []
    assert state(env).status == "failed"
    assert state(env).error == REFRESH_OVERDUE
    # A refresh job that still runs later changes nothing.
    assert env.cycle.refresh(launch.schedule_id, launch.cycle_id) is None


def test_a_repeated_check_error_past_24_hours_fails_the_download_step(env):
    refreshed(env, RefreshResult(matches=321, request_ids=["dl-1"]))
    env.searches.active_downloads = lambda: (_ for _ in ()).throw(
        RuntimeError("PubMed store unreadable")
    )
    env.clock.advance(hours=24)
    env.cycle.tick()
    s = state(env)
    assert s.status == "failed"
    assert "did not get past the PDF downloads within 24 hours" in s.error
    assert "PubMed store unreadable" in s.error


def test_an_error_that_repeats_shows_on_the_schedule_once(env):
    refreshed(env)
    env.cycle.tick()
    request_id = state(env).request_id

    def broken(request_id):
        raise RuntimeError("run_requests table is locked")

    request = env.pipeline.request
    env.pipeline.request = broken
    env.cycle.tick()
    s = state(env)
    assert s.status == "running"
    assert "run_requests table is locked" in s.error
    assert "next check tries again" in s.error
    shown = env.store.state_saves
    env.cycle.tick()
    assert env.store.state_saves == shown  # the same error is not written again
    listed = env.schedules.list("solitude", ADA)[0]
    assert "run_requests table is locked" in listed["error"]

    # The next check that goes on removes the error.
    env.pipeline.request = request
    env.pipeline.requests[request_id]["status"] = "running"
    env.cycle.tick()
    s = state(env)
    assert (s.status, s.request_status, s.error) == ("running", "running", "")


def test_an_error_while_waiting_shows_and_goes_with_the_next_step(env):
    other = env.pipeline.other_request()
    refreshed(env)
    env.cycle.tick()
    assert state(env).status == "waiting"
    env.monitor.error = RuntimeError("Dagster run storage timed out")

    env.cycle.tick()
    assert state(env).status == "waiting"
    assert "Dagster run storage timed out" in state(env).error

    env.monitor.error = None
    env.pipeline.finish(other)
    env.cycle.tick()
    assert (state(env).status, state(env).error) == ("running", "")


def test_a_check_error_that_cannot_be_saved_is_logged_only(env, caplog):
    refreshed(env)
    env.cycle.tick()
    env.pipeline.request = lambda request_id: (_ for _ in ()).throw(
        RuntimeError("run_requests table is locked")
    )
    env.store.failing_state_saves = 1
    env.cycle.tick()
    assert state(env).status == "running"
    assert state(env).error == ""
    assert "could not be read or saved" in caplog.text


# -- the disk before the Phase v2 run (review finding 3) ---------------------


def test_enough_disk_for_the_phase_v2_run_queues_it(env):
    refreshed(env, RefreshResult(matches=321, downloads_queued=100))
    env.disk.free = 9 * GB  # 100 papers take about 3.7 GB: 5.3 GB stay free.
    env.cycle.tick()
    assert state(env).status == "running"
    assert len(env.pipeline.submitted) == 1


def test_less_than_5_gb_before_the_phase_v2_run_fails_and_queues_nothing(env):
    refreshed(env)
    env.disk.free = 4 * GB
    env.cycle.tick()

    s = state(env)
    assert s.status == "failed"
    assert "4.0 GB" in s.error and "5 GB" in s.error
    assert "queued no Phase v2 run" in s.error
    assert s.work_reason == "No scheduled run has completed yet."
    assert env.pipeline.submitted == []
    # The next run still happens, and queues the run when there is room.
    env.disk.free = 30 * GB
    next_day(env)
    refreshed(env)
    env.cycle.tick()
    assert state(env).status == "running"


def test_new_papers_that_would_leave_less_than_5_gb_are_not_processed(env):
    refreshed(env, RefreshResult(matches=321, downloads_queued=200))
    env.disk.free = 10 * GB  # 200 papers take about 7.4 GB.
    env.cycle.tick()

    s = state(env)
    assert s.status == "failed"
    assert "200 new papers" in s.error and "7.4 GB" in s.error
    assert "less than 5 GB" in s.error
    assert env.pipeline.submitted == []


def test_the_disk_is_checked_only_when_the_run_can_be_queued(env):
    other = env.pipeline.other_request()
    refreshed(env)
    env.disk.error = OSError("disk gone")
    env.cycle.tick()
    assert state(env).status == "waiting"  # busy: no disk check yet

    env.pipeline.finish(other)
    env.cycle.tick()
    assert state(env).status == "failed"
    assert "could not be read (disk gone)" in state(env).error
    assert "queued no Phase v2 run" in state(env).error

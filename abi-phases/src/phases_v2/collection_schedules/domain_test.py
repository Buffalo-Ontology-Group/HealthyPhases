"""Adding, changing, deleting and listing collection schedules."""

from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace

import pytest

from phases_v2.collection_schedules.domain import (
    CollectionSchedules,
    new_papers,
    new_work,
    next_run_at,
)
from phases_v2.collection_schedules.fakes import (
    Clock,
    FakeCollections,
    FakeProcessCheck,
    FakeScheduleStore,
    FakeSearches,
    artifact,
)
from phases_v2.collection_schedules.interfaces import (
    LargeSource,
    Process,
    ScheduleNotFound,
    ScheduleState,
    Source,
    SourceUnavailable,
)
from phases_v2.ownership import NOBODY, SYSTEM, Actor, NotAllowed

ADA = Actor.user("user-ada", "Ada")
BEA = Actor.user("user-bea", "Bea")
PROCESS = Process(
    "window_1", ("solitude_what@v1", "solitude_when@v1"), "openai/gpt-4.1-mini"
)


@pytest.fixture
def env():
    clock = Clock()
    store = FakeScheduleStore()
    searches = FakeSearches(matches={"solitude": 321, "suicide": 44_260})
    collections = FakeCollections(owners={"ada-col": "user-ada", "shared-col": None})
    schedules = CollectionSchedules(
        store, searches, collections, FakeProcessCheck(), clock=clock
    )
    return SimpleNamespace(
        clock=clock,
        store=store,
        searches=searches,
        collections=collections,
        schedules=schedules,
    )


def add(env, actor=ADA, collection_id="ada-col", query="solitude", **options):
    return env.schedules.create(
        collection_id, Source(query), PROCESS, 24, actor, **options
    )


# -- create -------------------------------------------------------------


def test_the_owner_adds_a_schedule_whose_first_run_is_due_at_once(env):
    created = add(env)

    assert created["owner_id"] == "user-ada"
    assert created["status"] == "idle"
    assert created["next_run_at"] == env.clock.now
    assert created["process"] == {
        "chunker_id": "window_1",
        "prompt_ids": ["solitude_what@v1", "solitude_when@v1"],
        "model_id": "openai/gpt-4.1-mini",
    }
    # The source became one tracked saved search, which joined the collection.
    assert list(env.searches.tracked.values()) == [Source("solitude")]
    assert env.collections.members["ada-col"] == [created["query_id"]]
    assert [s.schedule_id for s in env.store.schedules("ada-col")] == [
        created["schedule_id"]
    ]


def test_only_who_can_change_the_collection_adds_a_schedule(env):
    with pytest.raises(NotAllowed):
        add(env, actor=BEA)
    with pytest.raises(NotAllowed):
        add(env, actor=NOBODY)
    assert env.store.rows == {}
    assert env.searches.tracked == {}

    # A shared collection is everyone's to change, and the API key changes any.
    assert add(env, actor=BEA, collection_id="shared-col")["owner_id"] == "user-bea"
    assert add(env, actor=SYSTEM)["owner_id"] is None


def test_an_archived_or_unknown_collection_gets_no_schedule(env):
    env.collections.archived.add("ada-col")
    with pytest.raises(KeyError):
        add(env)
    with pytest.raises(KeyError):
        add(env, collection_id="nowhere")


def test_above_1000_matches_the_user_must_accept_the_warning(env):
    with pytest.raises(LargeSource) as warning:
        add(env, query="suicide")
    assert warning.value.matches == 44_260
    assert "44,260" in str(warning.value)
    assert env.store.rows == {} and env.searches.tracked == {}

    created = add(env, query="suicide", accept_large=True)
    assert created["source"]["query"] == "suicide"


def test_exactly_1000_matches_needs_no_warning(env):
    env.searches.matches["edge"] = 1000
    assert add(env, query="edge")["source"]["query"] == "edge"


def test_the_count_says_whether_the_warning_applies(env):
    assert env.schedules.count("ada-col", Source("suicide"), ADA) == {
        "query": "suicide",
        "start_date": "",
        "end_date": "",
        "total": 44_260,
        "large": True,
        "limit": 1000,
    }
    assert env.schedules.count("ada-col", Source("solitude"), ADA)["large"] is False
    with pytest.raises(NotAllowed):
        env.schedules.count("ada-col", Source("solitude"), BEA)


def test_an_invalid_process_is_refused_before_anything_is_saved(env):
    for process, words in [
        (Process("nope", PROCESS.prompt_ids, PROCESS.model_id), "chunker"),
        (Process("window_1", PROCESS.prompt_ids, "google/gemini"), "unavailable"),
        (Process("window_1", (), PROCESS.model_id), "prompt"),
    ]:
        with pytest.raises(ValueError, match=words):
            env.schedules.create("ada-col", Source("solitude"), process, 24, ADA)
    assert env.store.rows == {} and env.searches.tracked == {}


def test_a_schedule_runs_every_day_or_every_week_only(env):
    with pytest.raises(ValueError, match="every 24 hours"):
        env.schedules.create("ada-col", Source("solitude"), PROCESS, 12, ADA)
    assert add(env)["interval_hours"] == 24
    created = env.schedules.create("ada-col", Source("solitude"), PROCESS, 168, ADA)
    assert created["interval_hours"] == 168


def test_a_full_collection_gets_no_schedule_and_no_saved_search(env):
    env.collections.max_members = 1
    env.collections.members["ada-col"] = ["folder-1"]

    with pytest.raises(ValueError, match="at most 1 members"):
        add(env)

    assert env.searches.tracked == {}
    assert env.store.rows == {}


def test_an_edit_that_read_the_schedule_before_a_delete_does_not_bring_it_back(env):
    created = add(env)
    reads = env.store.schedule

    def delete_after_the_read(schedule_id):
        found = reads(schedule_id)
        env.store.schedule = reads
        env.schedules.delete("ada-col", schedule_id, ADA)
        return found

    env.store.schedule = delete_after_the_read

    with pytest.raises(ScheduleNotFound):
        env.schedules.update("ada-col", created["schedule_id"], ADA, enabled=False)
    assert env.schedules.list("ada-col", ADA) == []


def test_pubmed_not_available_stops_the_creation_with_its_reason(env):
    env.searches.unavailable = True
    with pytest.raises(SourceUnavailable, match="NCBI"):
        add(env)
    assert env.store.rows == {}


# -- list -----------------------------------------------------------------


def test_others_read_the_schedules_but_cannot_change_them(env):
    created = add(env)

    mine = env.schedules.list("ada-col", ADA)
    theirs = env.schedules.list("ada-col", BEA)

    assert [s["schedule_id"] for s in theirs] == [created["schedule_id"]]
    assert mine[0]["can_change"] is True
    assert theirs[0]["can_change"] is False
    with pytest.raises(NotAllowed):
        env.schedules.update("ada-col", created["schedule_id"], BEA, enabled=False)
    with pytest.raises(NotAllowed):
        env.schedules.delete("ada-col", created["schedule_id"], BEA)


# -- edit -----------------------------------------------------------------


def test_a_new_process_records_when_it_changed(env):
    created = add(env)
    env.clock.advance(hours=3)
    newer = Process("window_1", ("solitude_what@v2",), "openai/gpt-4.1-mini")

    changed = env.schedules.update(
        "ada-col", created["schedule_id"], ADA, process=newer
    )

    assert changed["process"]["prompt_ids"] == ["solitude_what@v2"]
    assert changed["process_changed_at"] == env.clock.now
    assert changed["updated_at"] == env.clock.now


def test_the_same_process_again_is_no_change_of_process(env):
    created = add(env)
    env.clock.advance(hours=3)

    changed = env.schedules.update(
        "ada-col", created["schedule_id"], ADA, process=PROCESS
    )

    assert changed["process_changed_at"] == created["process_changed_at"]


def test_the_same_prompts_in_another_order_are_no_change_of_process(env):
    created = add(env)
    env.clock.advance(hours=3)
    reordered = Process(
        PROCESS.chunker_id, tuple(reversed(PROCESS.prompt_ids)), PROCESS.model_id
    )

    changed = env.schedules.update(
        "ada-col", created["schedule_id"], ADA, process=reordered
    )

    assert changed["process_changed_at"] == created["process_changed_at"]
    assert changed["process"]["prompt_ids"] == list(PROCESS.prompt_ids)


def test_frequency_and_enabled_change_and_the_source_stays(env):
    created = add(env)
    env.clock.advance(hours=1)

    changed = env.schedules.update(
        "ada-col", created["schedule_id"], ADA, interval_hours=168, enabled=False
    )

    assert changed["interval_hours"] == 168
    assert changed["enabled"] is False
    assert changed["next_run_at"] is None
    assert changed["source"] == created["source"]
    assert changed["query_id"] == created["query_id"]
    assert changed["process_changed_at"] == created["process_changed_at"]
    with pytest.raises(ValueError, match="every 24 hours"):
        env.schedules.update("ada-col", created["schedule_id"], ADA, interval_hours=1)


def test_an_edit_with_an_invalid_process_changes_nothing(env):
    created = add(env)
    with pytest.raises(ValueError, match="unavailable"):
        env.schedules.update(
            "ada-col",
            created["schedule_id"],
            ADA,
            process=Process("window_1", ("x",), "google/gemini"),
            enabled=False,
        )
    assert env.store.schedule(created["schedule_id"]).enabled is True


def test_a_schedule_is_changed_only_under_its_own_collection(env):
    created = add(env)
    env.collections.owners["ada-other"] = "user-ada"
    with pytest.raises(ScheduleNotFound):
        env.schedules.update("ada-other", created["schedule_id"], ADA, enabled=False)
    with pytest.raises(ScheduleNotFound):
        env.schedules.update("ada-col", "no-such-schedule", ADA, enabled=False)


# -- delete ---------------------------------------------------------------


def test_delete_removes_the_schedule_and_keeps_the_member_and_papers(env):
    created = add(env)

    env.schedules.delete("ada-col", created["schedule_id"], ADA)

    assert env.schedules.list("ada-col", ADA) == []
    assert env.collections.members["ada-col"] == [created["query_id"]]
    with pytest.raises(ScheduleNotFound):
        env.schedules.delete("ada-col", created["schedule_id"], ADA)
    with pytest.raises(ScheduleNotFound):
        env.schedules.update("ada-col", created["schedule_id"], ADA, enabled=True)


def test_an_archived_collection_shows_and_changes_no_schedule(env):
    created = add(env)
    env.collections.archived.add("ada-col")
    with pytest.raises(KeyError):
        env.schedules.list("ada-col", ADA)
    with pytest.raises(KeyError):
        env.schedules.update("ada-col", created["schedule_id"], ADA, enabled=False)


# -- pure rules -----------------------------------------------------------


def test_the_next_run_is_one_interval_after_the_start_of_the_last(env):
    created = add(env)
    schedule = env.store.schedule(created["schedule_id"])
    started = env.clock.now + timedelta(minutes=5)
    state = ScheduleState(schedule.schedule_id, status="succeeded", started_at=started)

    assert next_run_at(schedule, None) == schedule.created_at
    assert next_run_at(schedule, state) == started + timedelta(hours=24)


def test_new_papers_are_those_the_completed_run_did_not_read():
    a, b, c = artifact("1"), artifact("2"), artifact("3")
    moved = dict(b, storage_prefix="elsewhere")
    not_ingested = {
        "storage_prefix": "phases_v2/mine",
        "storage_key": "a.pdf",
        "content_sha256": "",
    }
    ingested_since = dict(not_ingested, content_sha256="f" * 64)

    assert new_papers([a, b], [a, b]) == 0
    assert new_papers([a, b, c], [a, b]) == 1
    assert new_papers([a, moved], [a, b]) == 0
    assert new_papers([ingested_since], [not_ingested]) == 0
    # A paper that left the collection is no new work.
    assert new_papers([a], [a, b]) == 0


def test_new_work_reasons(env):
    created = add(env)
    schedule = env.store.schedule(created["schedule_id"])
    queued = env.clock.now + timedelta(hours=1)
    done = ScheduleState(
        schedule.schedule_id, completed_request_id="r1", completed_at=queued
    )
    a, b = artifact("1"), artifact("2")

    assert "No scheduled run" in new_work(schedule, ScheduleState("s"), [a], None)
    assert new_work(schedule, done, [a], [a]) == ""
    assert new_work(schedule, done, [a, b], [a]) == "1 new paper in the collection."
    changed = schedule.__class__(
        **{**schedule.__dict__, "process_changed_at": queued + timedelta(minutes=1)}
    )
    assert "changed" in new_work(changed, done, [a], [a])
    assert "not known" in new_work(schedule, done, [a], None)

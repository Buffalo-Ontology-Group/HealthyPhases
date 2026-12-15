"""Starting a run from the app: each refusal, the repeated start and the
request's lifecycle, on fakes."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from phases_v2.projection.fakes import FakeProjectionLedger
from phases_v2.term_clustering import domain
from phases_v2.term_clustering.domain import Plan
from phases_v2.term_clustering.fakes import (
    FakeHostResources,
    FakeRequestStore,
    FakeResultStore,
    FakeStatementSource,
    FakeTokenCounter,
    FakeVectorStore,
)
from phases_v2.term_clustering.interfaces import (
    FAILED,
    PENDING,
    RUNNING,
    SUCCEEDED,
    ClusteringBusy,
    CostRefused,
    Estimate,
    EstimateBusy,
    InvalidTransition,
    NothingToCluster,
    Parameters,
    ResourcesTooLow,
    RunInputs,
    Statement,
)
from phases_v2.term_clustering.launch import (
    CANCELED_MESSAGE,
    GIB,
    SETTLED_FAILED,
    SETTLED_IGNORED,
    SETTLED_SUCCEEDED,
    STOPPED_MESSAGE,
    Launcher,
    PlanCache,
    expire_stale,
    finish,
    mark_failed,
    needs,
    settle,
    start,
)

NOW = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
INPUTS = RunInputs("solitude", "openai/gpt-4.1-mini", "cond_1", requested_by="u1")


def _plan(**changes) -> Plan:
    values = dict(
        run_id="terms_a",
        snapshot=7,
        collection_papers=3,
        ingested_papers=3,
        statements=100,
        unparsed=2,
        papers=3,
        chunks=10,
        halves=180,
        estimate=Estimate(180, 0, 180, 1800, 0.01, 20.0),
        existing_status=None,
        sentences_with_vector=90,
    )
    values.update(changes)
    return Plan(**values)


class World:
    def __init__(self, plan: Plan | None = None, **resources):
        self.plan = plan or _plan()
        self.planned: list[RunInputs] = []
        self.requests = FakeRequestStore()
        self.runs = FakeResultStore()
        self.resources = FakeHostResources(**resources)
        self.now = NOW
        self.launcher = Launcher(
            self.planner,
            self.requests,
            self.runs,
            self.resources,
            now=lambda: self.now,
        )

    def planner(self, inputs: RunInputs) -> Plan:
        self.planned.append(inputs)
        return self.plan

    def run_row(self, run_id: str, status: str, started: datetime) -> None:
        self.runs.write_run({"run_id": run_id, "status": status, "started_at": started})


# ---- the estimate --------------------------------------------------------


def test_the_preview_gives_the_counts_the_cost_and_the_room_and_writes_nothing():
    world = World()

    preview = world.launcher.preview(INPUTS)

    data = preview.as_dict()
    assert data["statements"] == 100 and data["halves"] == 180
    assert data["halves_to_embed"] == 180 and data["usd"] == 0.01
    assert data["run_id"] == "terms_a" and data["snapshot"] == 7
    assert data["refusal"] is None and data["refused_for"] is None
    assert data["memory_needed"] == preview.needs.memory
    assert data["memory_free"] == world.resources.memory
    assert world.requests.requests == {}


def test_the_needs_grow_with_the_points_and_the_new_vectors():
    p = Parameters()
    small = needs(_plan(halves=100, sentences_with_vector=0), p)
    large = needs(_plan(halves=100_000, sentences_with_vector=0), p)
    embed = needs(_plan(estimate=Estimate(100, 0, 100_000, 1, 0.1, 20.0)), p)

    assert small.memory < large.memory
    assert large.memory - small.memory == 2 * (100_000 - 100) * 3072 * 4
    assert embed.disk - needs(_plan(), p).disk == 3 * (100_000 - 180) * 3072 * 4
    # The Solitude run (63,582 halves, 35,589 statements) fits in production.
    solitude = needs(_plan(halves=63_582, sentences_with_vector=35_589), p)
    assert 3 * GIB < solitude.memory < 5 * GIB


# ---- the refusals ----------------------------------------------------------


@pytest.mark.parametrize(
    ("plan", "words"),
    [
        (_plan(statements=5, unparsed=5), "no statements in the 'If X, then Y.' form"),
        (_plan(halves=15), "15 distinct statement halves"),
    ],
)
def test_a_collection_with_too_few_statements_is_refused(plan, words):
    world = World(plan)

    assert words in world.launcher.preview(INPUTS).refusal
    with pytest.raises(NothingToCluster, match=words):
        world.launcher.submit(INPUTS)
    assert world.requests.requests == {}


def test_another_active_request_is_refused_with_its_start():
    world = World()
    world.launcher.submit(INPUTS)
    world.plan = _plan(run_id="terms_b")

    preview = world.launcher.preview(replace(INPUTS, collection_id="other"))

    assert preview.refused_for == "busy"
    assert "Another term clustering run is pending since 2026-12-15 12:00" in (
        preview.refusal
    )
    with pytest.raises(ClusteringBusy):
        world.launcher.submit(replace(INPUTS, collection_id="other"))
    assert len(world.requests.requests) == 1


def test_a_run_started_by_hand_is_an_active_run_too():
    world = World()
    world.run_row("terms_other", RUNNING, NOW - timedelta(minutes=10))

    with pytest.raises(ClusteringBusy, match="started outside the app"):
        world.launcher.submit(INPUTS)


def test_the_same_run_started_by_hand_is_refused_as_this_run():
    world = World()
    world.run_row("terms_a", RUNNING, NOW - timedelta(minutes=10))

    with pytest.raises(ClusteringBusy, match="^This run is running since"):
        world.launcher.submit(INPUTS)


def test_a_request_with_no_end_status_after_the_timeout_does_not_block():
    world = World()
    world.launcher.submit(INPUTS)
    world.run_row("terms_old", RUNNING, NOW - timedelta(hours=1))
    world.now = NOW + timedelta(hours=3)
    world.plan = _plan(run_id="terms_b")

    submitted = world.launcher.submit(replace(INPUTS, collection_id="other"))

    assert submitted.created and len(world.requests.requests) == 2


def test_an_estimate_above_the_limit_is_refused():
    world = World(_plan(estimate=Estimate(180, 0, 180, 9_000_000, 25.5, 20.0)))

    preview = world.launcher.preview(INPUTS)

    assert preview.refused_for == "cost"
    assert "USD 25.50, above the limit of USD 20.00" in preview.refusal
    with pytest.raises(CostRefused):
        world.launcher.submit(INPUTS)
    assert world.requests.requests == {}


@pytest.mark.parametrize(
    ("resources", "words"),
    [
        ({"memory": 2 * 10**9}, "of free memory (2.0 GB free)"),
        ({"disk": 10**9}, "of free disk (1.0 GB free)"),
    ],
)
def test_too_little_free_memory_or_disk_is_refused(resources, words):
    world = World(**resources)

    preview = world.launcher.preview(INPUTS)

    assert preview.refused_for == "resources" and words in preview.refusal
    with pytest.raises(ResourcesTooLow, match="too little room"):
        world.launcher.submit(INPUTS)
    assert world.requests.requests == {}


def test_a_busy_machine_is_said_before_the_cost_and_the_room():
    world = World(
        _plan(estimate=Estimate(180, 0, 180, 9_000_000, 25.5, 20.0)), memory=1
    )
    world.run_row("terms_other", RUNNING, NOW - timedelta(minutes=1))

    assert world.launcher.preview(INPUTS).refused_for == "busy"


# ---- the start -------------------------------------------------------------


def test_a_start_records_a_pending_request_with_what_the_member_saw():
    world = World()

    submitted = world.launcher.submit(INPUTS)

    assert submitted.created
    request = world.requests.get(submitted.request.request_id)
    assert request.status == PENDING and request.requested_by == "u1"
    assert request.planned_run_id == "terms_a" and request.snapshot == 7
    assert (request.collection_id, request.model_id, request.prompt_id) == (
        "solitude",
        "openai/gpt-4.1-mini",
        "cond_1",
    )
    assert request.min_cluster_size == 40 and request.max_cost_usd == 20.0
    assert request.estimate["usd"] == 0.01 and request.requested_at == NOW


def test_a_repeated_start_gives_the_queued_request_and_records_nothing():
    world = World()
    first = world.launcher.submit(INPUTS)

    second = world.launcher.submit(replace(INPUTS, requested_by="u2"))

    assert not second.created
    assert second.request == first.request
    assert len(world.requests.requests) == 1
    assert world.launcher.preview(INPUTS).existing == first.request


def test_a_start_of_a_succeeded_run_gives_the_run_and_records_nothing():
    world = World()
    first = world.launcher.submit(INPUTS)
    finish(world.requests, first.request.request_id, run_id="terms_a")
    world.run_row("terms_a", SUCCEEDED, NOW)

    again = world.launcher.submit(INPUTS)

    assert not again.created and again.preview.done
    assert again.request.request_id == first.request.request_id
    assert len(world.requests.requests) == 1


def test_a_succeeded_run_made_by_hand_has_no_request():
    world = World()
    world.run_row("terms_a", SUCCEEDED, NOW)

    again = world.launcher.submit(INPUTS)

    assert not again.created and again.request is None
    assert world.requests.requests == {}


def test_a_failed_request_can_be_started_again_as_a_new_one():
    world = World()
    first = world.launcher.submit(INPUTS)
    mark_failed(world.requests, first.request.request_id, "the run failed")

    again = world.launcher.submit(INPUTS)

    assert again.created
    assert again.request.request_id != first.request.request_id


def test_the_plan_s_run_status_is_read_again():
    world = World(_plan(existing_status=SUCCEEDED))

    # The plan was kept from before the run row was written, or deleted since.
    assert world.launcher.preview(INPUTS).plan.existing_status is None


def test_the_launcher_works_with_the_real_plan():
    sentences = [
        Statement(
            f"i{n}", f"p{n % 3}", f"c{n}", f"If cats {n} sleep, then dogs {n} bark."
        )
        for n in range(20)
    ]
    vectors = FakeVectorStore()
    runs = FakeResultStore()
    launcher = Launcher(
        lambda inputs: domain.plan_run(
            inputs,
            source=FakeStatementSource(sentences),
            counter=FakeTokenCounter(),
            ledger=FakeProjectionLedger(),
            reader=vectors,
            store=runs,
        ),
        FakeRequestStore(),
        runs,
        FakeHostResources(),
        now=lambda: NOW,
    )

    submitted = launcher.submit(INPUTS)

    assert submitted.created
    assert submitted.preview.plan.halves == 40
    assert submitted.request.planned_run_id.startswith("terms_")


# ---- the plan cache ----------------------------------------------------------


def test_a_plan_is_kept_under_its_snapshot_for_the_start():
    world = World()
    clock = [0.0]
    cache = PlanCache(world.planner, seconds=60, clock=lambda: clock[0])

    first = cache(INPUTS)
    again = cache(replace(INPUTS, snapshot=7, requested_by="u2"))
    clock[0] = 61
    later = cache(replace(INPUTS, snapshot=7))

    assert first is again is later
    assert [i.snapshot for i in world.planned] == [None, 7]


def test_a_plan_at_the_current_snapshot_is_always_made_again():
    world = World()
    cache = PlanCache(world.planner, seconds=60, clock=lambda: 0.0)

    cache(INPUTS)
    cache(INPUTS)

    assert len(world.planned) == 2


def test_a_plan_is_kept_from_when_it_was_made():
    world = World()
    clock = [0.0]

    def slow_planner(inputs):
        clock[0] += 90.0  # the plan takes 90 s
        return world.planner(inputs)

    cache = PlanCache(slow_planner, seconds=600, clock=lambda: clock[0])
    pinned = replace(INPUTS, snapshot=None)
    cache(pinned)
    clock[0] = 90.0 + 590.0

    cache(replace(INPUTS, snapshot=7))

    assert len(world.planned) == 1, "kept 600 s from the end of the plan"


def test_the_cache_keeps_a_bounded_number_of_plans():
    world = World()
    cache = PlanCache(world.planner, seconds=60, entries=2, clock=lambda: 0.0)

    for size in (10, 11, 12):
        world.plan = _plan(snapshot=size)
        cache(replace(INPUTS, parameters=Parameters(min_cluster_size=size)))

    assert len(cache._kept) == 2


# ---- the request's lifecycle -------------------------------------------------


def test_a_request_moves_from_pending_to_running_to_succeeded():
    world = World()
    request = world.launcher.submit(INPUTS).request

    running = start(world.requests, request.request_id, dagster_run_id="dg-1")
    done = finish(world.requests, request.request_id, run_id="terms_written")

    assert running.status == RUNNING and running.dagster_run_id == "dg-1"
    assert done.status == SUCCEEDED and done.run_id == "terms_written"
    assert done.planned_run_id == "terms_a" and done.finished_at


def test_a_request_is_started_once_and_ends_once():
    world = World()
    request = world.launcher.submit(INPUTS).request
    start(world.requests, request.request_id, dagster_run_id="dg-1")

    with pytest.raises(InvalidTransition):
        start(world.requests, request.request_id, dagster_run_id="dg-2")
    mark_failed(world.requests, request.request_id, "killed")
    with pytest.raises(InvalidTransition):
        finish(world.requests, request.request_id, run_id="terms_a")
    assert world.requests.get(request.request_id).status == FAILED


# ---- a job that ends without recording it ----------------------------------


def _started(world, dagster_run_id="dg-1"):
    request = world.launcher.submit(INPUTS).request
    start(
        world.requests, request.request_id, dagster_run_id=dagster_run_id, now=world.now
    )
    return request.request_id


def test_a_failed_job_marks_its_own_request_failed():
    world = World()
    request_id = _started(world)

    done = settle(
        world.requests, world.runs, request_id, dagster_run_id="dg-1", error="OOM"
    )

    assert done == SETTLED_FAILED
    request = world.requests.get(request_id)
    assert request.status == FAILED and request.error == "OOM"


def test_a_job_that_failed_before_it_started_its_request_marks_it_failed():
    world = World()
    request_id = world.launcher.submit(INPUTS).request.request_id

    done = settle(
        world.requests, world.runs, request_id, dagster_run_id="dg-1", error="x"
    )

    assert done == SETTLED_FAILED and world.requests.get(request_id).status == FAILED


def test_a_second_job_for_a_request_does_not_fail_the_first_job_s_request():
    # A re-execute in Dagster copies the tags: the second job fails at start,
    # while the first one still runs and later ends well.
    world = World()
    request_id = _started(world, "dg-1")
    with pytest.raises(InvalidTransition):
        start(world.requests, request_id, dagster_run_id="dg-2")

    done = settle(
        world.requests, world.runs, request_id, dagster_run_id="dg-2", error="taken"
    )

    assert done == SETTLED_IGNORED
    assert world.requests.get(request_id).status == RUNNING
    finished = finish(world.requests, request_id, run_id="terms_a")
    assert finished.status == SUCCEEDED


def test_a_job_that_failed_after_its_run_succeeded_marks_the_request_succeeded():
    # The run row was written, then the request could not be: the run is
    # there, so the request is not failed.
    world = World()
    request_id = _started(world)
    world.run_row("terms_a", SUCCEEDED, NOW)

    done = settle(
        world.requests, world.runs, request_id, dagster_run_id="dg-1", error="IO"
    )

    assert done == SETTLED_SUCCEEDED
    request = world.requests.get(request_id)
    assert request.status == SUCCEEDED and request.run_id == "terms_a"
    assert request.error is None


def test_an_ended_or_unknown_request_is_left_alone():
    world = World()
    request_id = _started(world)
    finish(world.requests, request_id, run_id="terms_a")

    for wanted in (request_id, "nowhere"):
        done = settle(
            world.requests, world.runs, wanted, dagster_run_id="dg-1", error="x"
        )
        assert done == SETTLED_IGNORED
    assert world.requests.get(request_id).status == SUCCEEDED


def test_a_cancelled_job_says_so():
    world = World()
    request_id = _started(world)

    settle(
        world.requests,
        world.runs,
        request_id,
        dagster_run_id="dg-1",
        error=CANCELED_MESSAGE,
    )

    assert world.requests.get(request_id).error == CANCELED_MESSAGE


def test_requests_with_no_end_status_after_the_timeout_are_marked_stopped():
    world = World()
    running = _started(world)
    pending = replace(
        world.requests.get(running),
        request_id="other",
        status=PENDING,
        dagster_run_id=None,
        started_at=None,
        requested_at=NOW + timedelta(minutes=1),
    )
    world.requests.save(pending)
    later = NOW + timedelta(hours=2, seconds=30)

    ended = expire_stale(world.requests, world.runs, now=later)

    # The running one started at NOW is stale; the pending one, recorded a
    # minute later, is not yet.
    assert ended == [running]
    request = world.requests.get(running)
    assert request.status == FAILED and request.error == STOPPED_MESSAGE
    assert world.requests.get(pending.request_id).status == PENDING
    assert expire_stale(world.requests, world.runs, now=later) == []


def test_a_stale_request_whose_run_succeeded_is_marked_succeeded():
    world = World()
    request_id = _started(world)
    world.run_row("terms_a", SUCCEEDED, NOW)

    expire_stale(world.requests, world.runs, now=NOW + timedelta(hours=3))

    assert world.requests.get(request_id).status == SUCCEEDED


def test_a_job_marked_stopped_that_then_ends_well_is_marked_succeeded():
    world = World()
    request_id = _started(world)
    expire_stale(world.requests, world.runs, now=NOW + timedelta(hours=3))

    done = finish(world.requests, request_id, run_id="terms_a")

    assert done.status == SUCCEEDED and done.run_id == "terms_a"
    # A succeeded request ends there.
    with pytest.raises(InvalidTransition):
        mark_failed(world.requests, request_id, "late")


def test_two_starts_at_the_same_time_record_one_request():
    import threading

    world = World()
    inside, go = threading.Event(), threading.Event()
    planner = world.launcher._planner

    def slow(inputs):
        if not inside.is_set():
            inside.set()
            assert go.wait(5)
        return planner(inputs)

    world.launcher._planner = slow
    results = []

    def submit():
        results.append(world.launcher.submit(INPUTS))

    first = threading.Thread(target=submit)
    first.start()
    assert inside.wait(5)
    second = threading.Thread(target=submit)
    second.start()
    second.join(0.3)
    # The second start waits for the first to be saved.
    assert second.is_alive() and len(world.planned) == 0
    go.set()
    first.join(5)
    second.join(5)

    assert sorted(r.created for r in results) == [False, True]
    assert len(world.requests.requests) == 1
    assert results[0].request.request_id == results[1].request.request_id


def test_one_plan_is_made_at_a_time():
    world = World()
    cache = PlanCache(world.planner, clock=lambda: 0.0)
    inner = []

    def planner(inputs):
        # A second estimate while this one reads the collection.
        with pytest.raises(EstimateBusy, match="Another estimate"):
            cache(replace(inputs, collection_id="other"))
        inner.append(inputs)
        return world.plan

    cache._planner = planner

    assert cache(INPUTS) is world.plan
    assert len(inner) == 1
    # Once it is made, the next one goes on.
    assert cache(replace(INPUTS, collection_id="other")) is world.plan

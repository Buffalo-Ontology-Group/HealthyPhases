"""Starting a clustering run from the app: the estimate first, then a request.

The app never runs the clustering. :meth:`Launcher.submit` records a pending
:class:`~phases_v2.term_clustering.interfaces.ClusteringRequest`; the sensor
``phases_v2_term_clustering_request_sensor`` starts the Dagster job for it,
and the job moves the request to running, then to succeeded or failed
(:func:`start`, :func:`finish`, :func:`mark_failed`).

Before a request is recorded, the launcher plans the run (``domain.plan_run``:
reads only) and refuses, with a message for the member:

- a collection with too few statements in the form (:class:`NothingToCluster`);
- another active clustering run, from the app or from the script
  (:class:`ClusteringBusy`): the machine runs one at a time;
- an estimate above the cost limit (:class:`CostRefused`);
- too little free memory or disk for the run now (:class:`ResourcesTooLow`).

The same inputs give the same run id. A second submit of a run that is
queued, running or done records nothing and gives the existing request or run.

A pending or running request counts as active for :data:`RUNNING_TIMEOUT`
only, as a running run row does in ``domain``: a deploy can stop a job with no
end status, and its request must not block every later run.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from phases_v2.term_clustering.interfaces import (
    FAILED,
    PENDING,
    RUNNING,
    RUNNING_TIMEOUT,
    SUCCEEDED,
    ClusteringBusy,
    ClusteringRequest,
    CostRefused,
    EstimateBusy,
    HostResources,
    InvalidTransition,
    NothingToCluster,
    Parameters,
    RequestNotFound,
    RequestStore,
    ResourcesTooLow,
    ResultStore,
    RunInputs,
)

if TYPE_CHECKING:
    # The domain loads scikit-learn: the app loads it at the first plan only.
    from phases_v2.term_clustering.domain import Plan

GIB = 1024**3
#: Bytes of one vector value (float32).
BYTES_PER_VALUE = 4
#: Memory a run uses besides its vectors: Python, the libraries, the rows.
MEMORY_BASE = 1 * GIB
#: The vectors in memory, times this: the matrix, its unit-length copy and
#: what UMAP builds from it. The Solitude run (99,000 points of 3,072
#: dimensions, 1.2 GB of vectors) stayed under 3 GB.
MEMORY_FACTOR = 2
#: Memory left to the other services while the run works.
MEMORY_RESERVE = 1 * GIB
#: Disk left free for the datasets, the logs and the other services.
DISK_RESERVE = 2 * GIB
#: Disk per new vector, times its bytes: Qdrant keeps the vector, its index
#: and its payload.
DISK_FACTOR = 3

Planner = Callable[[RunInputs], "Plan"]

#: How long a plan at a pinned snapshot is kept for the start after its
#: estimate, and how many are kept.
PLAN_SECONDS = 600.0
PLAN_ENTRIES = 16


class PlanCache:
    """A planner that keeps each plan under its pinned snapshot.

    A plan reads the collection's statements and counts their tokens: tens
    of seconds on a large collection. The estimate plans at the current
    snapshot and gives it to the app; the start sends it back, so it gets the
    same plan from here, and the run reads what the member saw. A plan asked
    at the current snapshot (None) is always made again.

    One plan is made at a time: a second caller meanwhile gets
    :class:`EstimateBusy` at once, so many estimates cannot hold every worker
    of the API.
    """

    def __init__(
        self,
        planner: Planner,
        *,
        seconds: float = PLAN_SECONDS,
        entries: int = PLAN_ENTRIES,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._planner = planner
        self._seconds = seconds
        self._entries = entries
        self._clock = clock
        self._kept: dict[RunInputs, tuple[float, Plan]] = {}
        self._lock = threading.Lock()
        self._planning = threading.Lock()

    def __call__(self, inputs: RunInputs) -> Plan:
        key = replace(inputs, requested_by=None)
        now = self._clock()
        if inputs.snapshot is not None:
            with self._lock:
                kept = self._kept.get(key)
            if kept is not None and now - kept[0] < self._seconds:
                return kept[1]
        if not self._planning.acquire(blocking=False):
            raise EstimateBusy(
                "Another estimate is being made now. Try again in a minute."
            )
        try:
            plan = self._planner(inputs)
        finally:
            self._planning.release()
        # A plan is kept from when it was made, not from when it was asked.
        now = self._clock()
        pinned = replace(key, snapshot=plan.snapshot)
        with self._lock:
            self._kept = {
                k: v for k, v in self._kept.items() if now - v[0] < self._seconds
            }
            while len(self._kept) >= self._entries:
                del self._kept[next(iter(self._kept))]
            self._kept[pinned] = (now, plan)
        return plan


@dataclass(frozen=True)
class Needs:
    """Free memory and disk a run needs before it starts, in bytes."""

    memory: int
    disk: int


def needs(plan: Plan, parameters: Parameters) -> Needs:
    vector = parameters.embedding_dimension * BYTES_PER_VALUE
    points = plan.halves + plan.sentences_with_vector
    return Needs(
        memory=MEMORY_BASE + MEMORY_RESERVE + MEMORY_FACTOR * points * vector,
        disk=DISK_RESERVE + DISK_FACTOR * plan.estimate.to_embed * vector,
    )


@dataclass(frozen=True)
class Preview:
    """What a member sees before the start, and what the start would do."""

    inputs: RunInputs
    plan: Plan
    needs: Needs
    free_memory: int
    free_disk: int
    #: The queued or running request for the same run.
    existing: ClusteringRequest | None
    #: Why a start would be refused now; None when it would be recorded, or
    #: when the run exists already (see ``existing`` and ``plan``).
    refusal: str | None
    #: The refusal's kind: "nothing", "busy", "cost" or "resources".
    refused_for: str | None

    @property
    def done(self) -> bool:
        """A run with these inputs has succeeded: a start records nothing."""
        return self.plan.existing_status == SUCCEEDED

    def as_dict(self) -> dict[str, Any]:
        plan, estimate = self.plan, self.plan.estimate
        return {
            "collection_id": self.inputs.collection_id,
            "model_id": self.inputs.model_id,
            "prompt_id": self.inputs.prompt_id,
            "chunker_id": self.inputs.chunker_id,
            "min_cluster_size": self.inputs.parameters.min_cluster_size,
            "snapshot": plan.snapshot,
            "run_id": plan.run_id,
            "run_status": plan.existing_status,
            "collection_papers": plan.collection_papers,
            "ingested_papers": plan.ingested_papers,
            "papers": plan.papers,
            "statements": plan.statements,
            "unparsed": plan.unparsed,
            "halves": plan.halves,
            "halves_to_embed": estimate.to_embed,
            "halves_lost": plan.halves_lost,
            "sentences_with_vector": plan.sentences_with_vector,
            "tokens": estimate.tokens,
            "usd": estimate.usd,
            "max_usd": estimate.max_usd,
            "memory_needed": self.needs.memory,
            "memory_free": self.free_memory,
            "disk_needed": self.needs.disk,
            "disk_free": self.free_disk,
            "refusal": self.refusal,
            "refused_for": self.refused_for,
        }


@dataclass(frozen=True)
class Submitted:
    """What a submit did: recorded a new request, or found the run."""

    preview: Preview
    #: The new request, or the existing one for the same run (None when the
    #: run exists and no request of the app made it).
    request: ClusteringRequest | None
    created: bool


class Launcher:
    def __init__(
        self,
        planner: Planner,
        requests: RequestStore,
        runs: ResultStore,
        resources: HostResources,
        *,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ):
        self._planner = planner
        self._requests = requests
        self._runs = runs
        self._resources = resources
        self._now = now
        self._submitting = threading.Lock()

    def preview(self, inputs: RunInputs) -> Preview:
        """The estimate, and why a start would be refused now. Writes nothing.

        Raises ``SelectionError`` when the collection cannot be read."""
        plan = self._planner(inputs)
        # A kept plan can be minutes old: read the run's status again.
        row = self._runs.run(plan.run_id)
        plan = replace(plan, existing_status=row.get("status") if row else None)
        now = self._now()
        active = [r for r in self._requests.active() if _fresh(r, now)]
        existing = next((r for r in active if r.planned_run_id == plan.run_id), None)
        need = needs(plan, inputs.parameters)
        free_memory = self._resources.free_memory()
        free_disk = self._resources.free_disk()
        refused_for, refusal = None, None
        if existing is None and plan.existing_status != SUCCEEDED:
            for kind, check in (
                ("nothing", lambda: _nothing(plan, inputs)),
                ("busy", lambda: self._busy(plan, active, now)),
                ("cost", lambda: _cost(plan)),
                ("resources", lambda: _resources(need, free_memory, free_disk)),
            ):
                refusal = check()
                if refusal:
                    refused_for = kind
                    break
        return Preview(
            inputs, plan, need, free_memory, free_disk, existing, refusal, refused_for
        )

    def submit(self, inputs: RunInputs) -> Submitted:
        """Record a pending request for the run, or give the existing one.

        Raises the refusal of :meth:`preview` as its exception. One submit at
        a time in this process: two starts in the same second (two members,
        or two tabs) cannot both pass the checks before either is saved. The
        API is one process; in more than one, the Dagster tag limit still
        runs the jobs one at a time.
        """
        with self._submitting:
            return self._submit(inputs)

    def _submit(self, inputs: RunInputs) -> Submitted:
        preview = self.preview(inputs)
        if preview.existing is not None:
            return Submitted(preview, preview.existing, created=False)
        if preview.done:
            found = self._requests.for_run(preview.plan.run_id)
            return Submitted(preview, found[0] if found else None, created=False)
        if preview.refusal:
            raise {
                "nothing": NothingToCluster,
                "busy": ClusteringBusy,
                "cost": CostRefused,
                "resources": ResourcesTooLow,
            }[preview.refused_for or ""](preview.refusal)
        request = ClusteringRequest(
            request_id=str(uuid.uuid4()),
            status=PENDING,
            collection_id=inputs.collection_id,
            model_id=inputs.model_id,
            prompt_id=inputs.prompt_id,
            chunker_id=inputs.chunker_id,
            min_cluster_size=inputs.parameters.min_cluster_size,
            max_cost_usd=inputs.max_cost_usd,
            snapshot=preview.plan.snapshot,
            planned_run_id=preview.plan.run_id,
            estimate=preview.as_dict(),
            requested_by=inputs.requested_by,
            requested_at=self._now(),
        )
        self._requests.save(request)
        return Submitted(preview, request, created=True)

    def _busy(
        self, plan: Plan, active: list[ClusteringRequest], now: datetime
    ) -> str | None:
        if active:
            other = active[0]
            since = other.started_at or other.requested_at
            return (
                f"Another term clustering run is {other.status} since "
                f"{_when(since)}, and the machine runs one at a time. Wait for "
                "it to end (see Runs), then start this one."
            )
        for row in self._runs.running():
            started = row.get("started_at")
            if started is not None and now - _as_utc(started) < RUNNING_TIMEOUT:
                same = row.get("run_id") == plan.run_id
                return (
                    ("This run" if same else "Another term clustering run")
                    + f" is running since {_when(started)}, started outside "
                    "the app. Wait for it to end, then try again."
                )
        return None


def _nothing(plan: Plan, inputs: RunInputs) -> str | None:
    in_form = plan.statements - plan.unparsed
    neighbours = inputs.parameters.neighbours
    if not in_form:
        return (
            "This collection has no statements in the 'If X, then Y.' form "
            f"from {inputs.model_id} with prompt version {inputs.prompt_id}. "
            "Run that prompt on the collection first (see Runs)."
        )
    if plan.halves <= neighbours:
        return (
            f"This collection gives {plan.halves} distinct statement halves; "
            f"a run needs more than {neighbours}. Add papers, or extract more "
            "of them first."
        )
    return None


def _cost(plan: Plan) -> str | None:
    estimate = plan.estimate
    if not estimate.above_limit:
        return None
    return (
        f"Embedding {estimate.to_embed:,} new halves would cost about USD "
        f"{estimate.usd:.2f}, above the limit of USD {estimate.max_usd:.2f} for "
        "a run started from the app. Choose a smaller collection, or ask an "
        "administrator to run it by hand with a higher limit."
    )


def _resources(need: Needs, free_memory: int, free_disk: int) -> str | None:
    short = []
    if free_memory < need.memory:
        short.append(f"{_gb(need.memory)} of free memory ({_gb(free_memory)} free)")
    if free_disk < need.disk:
        short.append(f"{_gb(need.disk)} of free disk ({_gb(free_disk)} free)")
    if not short:
        return None
    return (
        "The server has too little room for this run now: it needs "
        + " and ".join(short)
        + ". Try again when other runs have ended, or tell an administrator."
    )


def _gb(value: int) -> str:
    return f"{value / 1e9:.1f} GB"


def _as_utc(moment: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def _when(moment: datetime | None) -> str:
    if moment is None:
        return "an unknown time"
    return _as_utc(moment).strftime("%Y-%m-%d %H:%M UTC")


def _fresh(request: ClusteringRequest, now: datetime) -> bool:
    """Whether an active request still counts: one without an end status
    for longer than ``RUNNING_TIMEOUT`` stopped without one."""
    since = request.started_at or request.requested_at
    return since is None or now - _as_utc(since) < RUNNING_TIMEOUT


# --------------------------------------------------------------------------
# The request's lifecycle, moved by the job
# --------------------------------------------------------------------------


def start(
    store: RequestStore,
    request_id: str,
    *,
    dagster_run_id: str,
    now: datetime | None = None,
) -> ClusteringRequest:
    """Move a pending request to running. Called by the job, not the sensor:
    a second start means two jobs took one request."""
    request = store.get(request_id)
    if request.status != PENDING:
        raise InvalidTransition(
            f"Request {request_id} is {request.status}, so it cannot be started."
        )
    updated = replace(
        request,
        status=RUNNING,
        dagster_run_id=dagster_run_id,
        started_at=now or datetime.now(UTC),
    )
    store.save(updated)
    return updated


def finish(
    store: RequestStore,
    request_id: str,
    *,
    run_id: str,
    now: datetime | None = None,
) -> ClusteringRequest:
    """Mark the request succeeded with the run id the job wrote.

    A request marked stopped (:func:`expire_stale`) whose job then ends well
    is marked succeeded too: the run is there.
    """
    request = store.get(request_id)
    if not (request.status == FAILED and request.error == STOPPED_MESSAGE):
        request = _unfinished(store, request_id)
    updated = replace(
        request,
        status=SUCCEEDED,
        run_id=run_id,
        finished_at=now or datetime.now(UTC),
    )
    store.save(updated)
    return updated


def mark_failed(
    store: RequestStore,
    request_id: str,
    error: str,
    *,
    now: datetime | None = None,
) -> ClusteringRequest:
    """Record a failure. A failed request is never pending again: to try
    again, the member starts the run again, which is a new request."""
    request = _unfinished(store, request_id)
    updated = replace(
        request,
        status=FAILED,
        error=error,
        finished_at=now or datetime.now(UTC),
    )
    store.save(updated)
    return updated


#: What a request shows when its job stopped with no end status.
STOPPED_MESSAGE = (
    "This run stopped without an end status, probably because the server was "
    "redeployed while it ran. Start it again."
)
#: What a request shows when its job was cancelled in Dagster.
CANCELED_MESSAGE = "This run was cancelled in Dagster. Start it again."

#: What :func:`settle` did.
SETTLED_FAILED = "failed"
SETTLED_SUCCEEDED = "succeeded"
SETTLED_IGNORED = "ignored"


def settle(
    store: RequestStore,
    runs: ResultStore,
    request_id: str,
    *,
    dagster_run_id: str,
    error: str,
    now: datetime | None = None,
) -> str:
    """Record the end of a job that failed or was cancelled outside the op.

    Only the request's own job may end it: a pending request (its job did not
    get to start it), or a running one that this job started. A second job
    for one request (a re-execute copies the tags) fails at :func:`start`;
    its failure leaves the first job's request alone. When the run row of the
    request is there and succeeded (the job failed after it wrote it), the
    request is marked succeeded, not failed.
    """
    try:
        request = store.get(request_id)
    except RequestNotFound:
        return SETTLED_IGNORED
    if request.status not in (PENDING, RUNNING):
        return SETTLED_IGNORED
    if request.status == RUNNING and request.dagster_run_id != dagster_run_id:
        return SETTLED_IGNORED
    return _close(store, runs, request, error, now)


def expire_stale(
    store: RequestStore,
    runs: ResultStore,
    *,
    now: datetime | None = None,
) -> list[str]:
    """End the requests pending or running for longer than
    :data:`RUNNING_TIMEOUT`: a deploy stops a job with no end status, and
    no sensor sees it. Returns the ids of the requests it ended."""
    moment = now or datetime.now(UTC)
    ended = []
    for request in store.active():
        if _fresh(request, moment):
            continue
        _close(store, runs, request, STOPPED_MESSAGE, moment)
        ended.append(request.request_id)
    return ended


def _close(
    store: RequestStore,
    runs: ResultStore,
    request: ClusteringRequest,
    error: str,
    now: datetime | None,
) -> str:
    run_id = request.planned_run_id
    row = runs.run(run_id) if run_id else None
    if row is not None and row.get("status") == SUCCEEDED:
        finish(store, request.request_id, run_id=run_id, now=now)
        return SETTLED_SUCCEEDED
    mark_failed(store, request.request_id, error, now=now)
    return SETTLED_FAILED


def _unfinished(store: RequestStore, request_id: str) -> ClusteringRequest:
    request = store.get(request_id)
    if request.status in (SUCCEEDED, FAILED):
        raise InvalidTransition(
            f"Request {request_id} already ended as {request.status}."
        )
    return request

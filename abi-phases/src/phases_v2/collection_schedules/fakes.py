"""In-memory ports for the collection schedule tests."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from phases_v2.collection_schedules.interfaces import (
    REQUEST_FAILED,
    REQUEST_PENDING,
    REQUEST_RUNNING,
    Process,
    RefreshIncomplete,
    RefreshResult,
    RequestState,
    Schedule,
    ScheduleNotFound,
    ScheduleState,
    Source,
    SourceUnavailable,
)
from phases_v2.ownership import Actor, NotAllowed


class Clock:
    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2026, 12, 6, 8, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **delta: float) -> None:
        self.now += timedelta(**delta)


class FakeScheduleStore:
    def __init__(self) -> None:
        self.rows: dict[str, Schedule] = {}
        self.state_rows: dict[str, ScheduleState] = {}
        #: The next state saves that fail, as a DuckLake write conflict would.
        self.failing_state_saves = 0
        self.state_saves = 0

    def schedules(self, collection_id=None):
        return [
            s
            for s in self.rows.values()
            if s.deleted_at is None
            and (collection_id is None or s.collection_id == collection_id)
        ]

    def schedule(self, schedule_id):
        try:
            return self.rows[schedule_id]
        except KeyError as missing:
            raise ScheduleNotFound(schedule_id) from missing

    def save(self, schedule):
        self.rows[schedule.schedule_id] = schedule

    def states(self):
        return dict(self.state_rows)

    def state(self, schedule_id):
        return self.state_rows.get(schedule_id)

    def save_state(self, state):
        if self.failing_state_saves:
            self.failing_state_saves -= 1
            raise RuntimeError("DuckLake commit conflict")
        self.state_saves += 1
        self.state_rows[state.schedule_id] = state


@dataclass
class FakeSearches:
    """PubMed: matches per query text, and download requests by id."""

    matches: dict[str, int] = field(default_factory=dict)
    tracked: dict[str, Source] = field(default_factory=dict)
    #: What the next refresh returns, or raises.
    next_refresh: RefreshResult | Exception | None = None
    refreshed: list[str] = field(default_factory=list)
    #: request id -> "pending" | "running" | "succeeded" | "failed".
    downloads: dict[str, str] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)
    unavailable: bool = False

    def count(self, source):
        if self.unavailable:
            raise SourceUnavailable("NCBI did not answer")
        return self.matches.get(source.query, 0)

    def track(self, source):
        query_id = str(uuid.uuid4())
        self.tracked[query_id] = source
        return query_id

    def refresh(self, query_id):
        self.refreshed.append(query_id)
        outcome = self.next_refresh or RefreshResult()
        if isinstance(outcome, Exception):
            raise outcome
        for request_id in outcome.request_ids:
            self.downloads.setdefault(request_id, "pending")
        return outcome

    def active_downloads(self):
        return [
            r
            for r, status in self.downloads.items()
            if status in ("pending", "running")
        ]

    def fail_download(self, request_id, message):
        if self.downloads.get(request_id) not in ("pending", "running"):
            return False
        self.downloads[request_id] = "failed"
        self.failed[request_id] = message
        return True


def incomplete(result: RefreshResult) -> RefreshIncomplete:
    return RefreshIncomplete(
        "ESummary timed out",
        {
            "matches": result.matches,
            "members_added": result.members_added,
            "downloads_queued": result.downloads_queued,
            "waiting_for_retry": result.waiting_for_retry,
            "in_progress": result.in_progress,
            "request_ids": result.request_ids,
        },
    )


@dataclass
class FakeCollections:
    #: collection id -> owner id (None: shared).
    owners: dict[str, str | None] = field(default_factory=dict)
    archived: set[str] = field(default_factory=set)
    members: dict[str, list[str]] = field(default_factory=dict)
    max_members: int = 500

    def _known(self, collection_id):
        if collection_id not in self.owners or collection_id in self.archived:
            raise KeyError("Collection not found. It may have been archived.")

    def can_change(self, collection_id, actor: Actor):
        self._known(collection_id)
        owner = self.owners[collection_id]
        return actor.system or (
            bool(actor.user_id) and (owner is None or owner == actor.user_id)
        )

    def changeable(self, collection_id, actor):
        if not self.can_change(collection_id, actor):
            raise NotAllowed("Only the owner changes this collection.")

    def check_room(self, collection_id):
        if len(self.members.get(collection_id, [])) >= self.max_members:
            raise ValueError(
                f"A collection can hold at most {self.max_members} members."
            )

    def add_search(self, collection_id, query_id, actor):
        self.changeable(collection_id, actor)
        self.members.setdefault(collection_id, []).append(query_id)

    def live(self, collection_ids):
        return {
            c for c in collection_ids if c in self.owners and c not in self.archived
        }


@dataclass
class FakeProcessCheck:
    available_models: set[str] = field(default_factory=lambda: {"openai/gpt-4.1-mini"})
    chunkers: set[str] = field(default_factory=lambda: {"window_1"})

    def check(self, collection_id, process: Process):
        if process.chunker_id not in self.chunkers:
            raise ValueError("Unknown chunker_id")
        if process.model_id not in self.available_models:
            raise ValueError("The selected model_id is unavailable on this deployment")
        if not process.prompt_ids:
            raise ValueError("Choose at least one prompt")


def artifact(name: str) -> dict[str, Any]:
    """A PubMed PDF of the collection, as a run manifest names it."""
    return {
        "storage_prefix": f"pubmed/papers/{name}",
        "storage_key": f"{name}.pdf",
        "content_sha256": f"{name:0>64}"[-64:],
        "artifact_id": name,
    }


@dataclass
class FakePipeline:
    #: collection id -> the artifacts a run would read now.
    collections: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    #: collection id -> why a run cannot cover it.
    refusals: dict[str, str] = field(default_factory=dict)
    #: request id -> (status, error, artifacts read).
    requests: dict[str, dict[str, Any]] = field(default_factory=dict)
    submitted: list[dict[str, Any]] = field(default_factory=list)
    submit_error: str = ""
    #: Raised by a submit after it recorded the request (a timeout, say).
    error_after_submit: Exception | None = None
    clock: Any = None

    def papers(self, collection_id):
        if collection_id in self.refusals:
            raise ValueError(self.refusals[collection_id])
        return list(self.collections.get(collection_id, []))

    def manifest(self, request_id):
        request = self.requests.get(request_id)
        return None if request is None else list(request["artifacts"])

    def active(self):
        return [
            rid
            for rid, r in self.requests.items()
            if r["status"] in (REQUEST_PENDING, REQUEST_RUNNING)
        ]

    def submit(self, collection_id, process, requested_by, request_id):
        if self.submit_error:
            raise ValueError(self.submit_error)
        assert request_id not in self.requests, "a request id is used two times"
        artifacts = self.papers(collection_id)
        self.requests[request_id] = {
            "status": REQUEST_PENDING,
            "error": "",
            "artifacts": artifacts,
            "process": process,
            "queued_at": self.clock() if self.clock else None,
        }
        self.submitted.append(
            {
                "request_id": request_id,
                "collection_id": collection_id,
                "process": process,
                "requested_by": requested_by,
            }
        )
        if self.error_after_submit is not None:
            raise self.error_after_submit
        return request_id

    def request(self, request_id):
        r = self.requests.get(request_id)
        if r is None:
            return None
        return RequestState(
            r["status"], r["error"], r.get("queued_at"), r.get("process")
        )

    def fail(self, request_id, message):
        request = self.requests[request_id]
        if request["status"] not in (REQUEST_PENDING, REQUEST_RUNNING):
            return False
        request.update(status=REQUEST_FAILED, error=message)
        return True

    def finish(self, request_id, status="succeeded", error=""):
        self.requests[request_id].update(status=status, error=error)

    def other_request(self, status=REQUEST_RUNNING) -> str:
        """A request queued by someone else, on another collection."""
        request_id = str(uuid.uuid4())
        self.requests[request_id] = {"status": status, "error": "", "artifacts": []}
        return request_id


@dataclass
class FakeMonitor:
    """Which runs are lost, by (kind, key)."""

    lost_runs: set[tuple[str, str]] = field(default_factory=set)
    #: Called during the check, to end the work just then (a race).
    meanwhile: dict[tuple[str, str], Any] = field(default_factory=dict)
    #: Raised by every check, as a Dagster storage error would be.
    error: Exception | None = None

    def lost(self, kind, key):
        if self.error is not None:
            raise self.error
        if (kind, key) in self.meanwhile:
            self.meanwhile.pop((kind, key))()
        return (kind, key) in self.lost_runs


@dataclass
class FakeDisk:
    free: int = 30 * 1024**3
    error: OSError | None = None

    def free_bytes(self):
        if self.error is not None:
            raise self.error
        return self.free

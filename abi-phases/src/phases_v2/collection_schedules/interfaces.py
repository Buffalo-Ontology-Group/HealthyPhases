"""What collection schedules are, and what they need from the rest of the system.

A schedule belongs to a collection. It has a source (a PubMed query with
optional publication dates), a process (chunker, prompts and model) and a
frequency. At each run it adds the new PubMed Central papers of its source to
the collection, waits for their downloads, and then runs the Phase v2 pipeline
on the collection when there is new work.

The rules never name Dagster, DuckLake or the PubMed module: they read and
change the world only through the ports below.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol

from phases_v2.ownership import Actor

#: The frequencies a schedule can have: every day or every week.
DAILY = 24
WEEKLY = 168
INTERVALS = (DAILY, WEEKLY)

#: Above this number of PMC matches, the user must accept a warning.
LARGE_SOURCE = 1000

#: A run stops before it downloads anything, and before it queues its Phase v2
#: run, when less disk space is free.
MIN_FREE_BYTES = 5 * 1024**3

#: About how much disk one paper takes once the Phase v2 run processed it (PDF,
#: chunks, vectors and results). Most of it comes from the Phase v2 run.
PROCESSED_PAPER_BYTES = 38 * 1024**2

#: How long a run may stay in REFRESHING or DOWNLOADING, from its start. After
#: it, the run fails, so that one stuck request does not stop every schedule.
STEP_HOURS = 24

# Where a schedule is in its run cycle. A schedule rests in IDLE (it never
# ran), SUCCEEDED, NO_NEW_WORK or FAILED until its next run is due.
IDLE = "idle"
#: The PubMed refresh job runs.
REFRESHING = "refreshing"
#: The download requests that the refresh queued have not ended.
DOWNLOADING = "downloading"
#: There is new work, and another Phase v2 request is pending or running.
WAITING = "waiting"
#: The schedule's Phase v2 request is pending or running.
RUNNING = "running"
SUCCEEDED = "succeeded"
NO_NEW_WORK = "no_new_work"
FAILED = "failed"

ACTIVE = (REFRESHING, DOWNLOADING, WAITING, RUNNING)

# The kinds of work whose Dagster run can be lost (see RunMonitor).
REFRESH = "refresh"
DOWNLOAD = "download"
PIPELINE = "pipeline"

# Phase v2 request statuses, as the run-request domain records them.
REQUEST_PENDING = "pending"
REQUEST_RUNNING = "running"
REQUEST_SUCCEEDED = "succeeded"
REQUEST_FAILED = "failed"


class ScheduleNotFound(KeyError):
    """The schedule does not exist, was deleted, or is not in that collection."""


class SourceUnavailable(RuntimeError):
    """PubMed could not answer. The message says why, in plain words."""


class SavedSearchMissing(LookupError):
    """The tracked saved search of a schedule does not exist any more."""


class RefreshIncomplete(SourceUnavailable):
    """PubMed failed part way through a refresh. ``result`` holds what it did."""

    def __init__(self, message: str, result: dict[str, Any]) -> None:
        super().__init__(message)
        self.result = result


class LargeSource(ValueError):
    """The source has more PMC papers than a schedule takes without a warning."""

    def __init__(self, matches: int) -> None:
        super().__init__(
            f"This search finds {matches:,} PubMed Central papers, which is more "
            f"than {LARGE_SOURCE:,}. Each paper takes disk space and model time. "
            "To add the schedule anyway, accept the warning."
        )
        self.matches = matches


@dataclass(frozen=True)
class Source:
    """A PubMed query and optional publication dates (YYYY-MM-DD, or empty)."""

    query: str
    start_date: str = ""
    end_date: str = ""

    def as_dict(self) -> dict[str, str]:
        return {
            "query": self.query,
            "start_date": self.start_date,
            "end_date": self.end_date,
        }


@dataclass(frozen=True)
class Process:
    """What a Phase v2 run does. Each prompt id names one prompt version."""

    chunker_id: str
    prompt_ids: tuple[str, ...]
    model_id: str


@dataclass(frozen=True)
class Schedule:
    """What the user chose. Only the API changes it."""

    schedule_id: str
    collection_id: str
    owner_id: str | None
    source: Source
    #: The tracked saved search that the schedule refreshes. It is a member of
    #: the collection.
    query_id: str
    interval_hours: int
    process: Process
    enabled: bool
    created_at: datetime
    updated_at: datetime
    #: When the process last changed: a run after it has new work.
    process_changed_at: datetime
    deleted_at: datetime | None = None


@dataclass(frozen=True)
class ScheduleState:
    """Where a schedule is in its run cycle, and what its last run did.

    Only the run cycle changes it, so an edit of the schedule never writes
    over it.
    """

    schedule_id: str
    status: str = IDLE
    #: One id for each run. The refresh job of a run carries it.
    cycle_id: str = ""
    started_at: datetime | None = None
    finished_at: datetime | None = None
    #: What the PubMed refresh did.
    matches: int | None = None
    members_added: int | None = None
    downloads_queued: int | None = None
    waiting_for_retry: int | None = None
    in_progress: int | None = None
    download_request_ids: tuple[str, ...] = ()
    #: Why this run queued a Phase v2 run, in plain words.
    work_reason: str = ""
    request_id: str = ""
    request_status: str = ""
    submitted_at: datetime | None = None
    error: str = ""
    #: The last Phase v2 request of this schedule that completed, and when it
    #: was queued. New work is measured from it.
    completed_request_id: str = ""
    completed_at: datetime | None = None


@dataclass(frozen=True)
class Launch:
    """Start the refresh job of this run of this schedule."""

    schedule_id: str
    cycle_id: str


@dataclass(frozen=True)
class RequestState:
    status: str
    error: str = ""
    #: When the request was queued.
    queued_at: datetime | None = None
    #: What the request runs.
    process: Process | None = None


@dataclass
class RefreshResult:
    matches: int = 0
    members_added: int = 0
    downloads_queued: int = 0
    waiting_for_retry: int = 0
    in_progress: int = 0
    request_ids: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# Ports
# --------------------------------------------------------------------------


class ScheduleStore(Protocol):
    def schedules(self, collection_id: str | None = None) -> list[Schedule]:
        """Schedules that are not deleted; of one collection, if given."""
        ...

    def schedule(self, schedule_id: str) -> Schedule:
        """One schedule, deleted ones included. :class:`ScheduleNotFound` if none."""
        ...

    def save(self, schedule: Schedule) -> None: ...

    def states(self) -> dict[str, ScheduleState]: ...

    def state(self, schedule_id: str) -> ScheduleState | None: ...

    def save_state(self, state: ScheduleState) -> None: ...


class PubmedSearches(Protocol):
    """The PubMed side. Errors from PubMed are :class:`SourceUnavailable`."""

    def count(self, source: Source) -> int:
        """The number of PMC matches of the source now. Saves nothing."""
        ...

    def track(self, source: Source) -> str:
        """Save a tracked search for the source, with no members yet. Its id."""
        ...

    def refresh(self, query_id: str) -> RefreshResult:
        """Add the new PMC matches to the search and queue their downloads.

        Never makes a new saved search, and never sends again a paper that
        was tried in the last 30 days. Raises :class:`RefreshIncomplete` when
        PubMed failed part way.
        """
        ...

    def active_downloads(self) -> list[str]:
        """Every download request that is pending or running, from any source.

        PubMed downloads one request at a time, so a request of another
        source can hold back the schedule's own.
        """
        ...

    def fail_download(self, request_id: str, message: str) -> bool:
        """Record a download request as failed, when its run was lost.

        False when the request was not pending or running any more: the end
        that its run recorded stands.
        """
        ...


class ScheduleCollections(Protocol):
    """The collections that schedules belong to, with their owner rules."""

    def changeable(self, collection_id: str, actor: Actor) -> None:
        """Return when ``actor`` may change the collection.

        Raises ``NotAllowed`` otherwise, and ``KeyError`` for a collection
        that does not exist or was archived.
        """
        ...

    def can_change(self, collection_id: str, actor: Actor) -> bool:
        """Whether ``actor`` may change the collection. ``KeyError`` as above."""
        ...

    def check_room(self, collection_id: str) -> None:
        """Raise ``ValueError`` in plain words when no member can be added."""
        ...

    def add_search(self, collection_id: str, query_id: str, actor: Actor) -> None:
        """Make the saved search a ``pubmed_query`` member of the collection."""
        ...

    def live(self, collection_ids: set[str]) -> set[str]:
        """Those of ``collection_ids`` that exist and are not archived."""
        ...


class ProcessCheck(Protocol):
    def check(self, collection_id: str, process: Process) -> None:
        """Raise ``ValueError`` in plain words for a process that cannot run.

        A model that this deployment cannot build is refused.
        """
        ...


class Pipeline(Protocol):
    """Phase v2 run requests on collections."""

    def papers(self, collection_id: str) -> list[dict[str, Any]]:
        """The artifacts a run on the collection would read now.

        Each has ``storage_prefix``, ``storage_key`` and ``content_sha256``.
        Raises ``ValueError`` in plain words for a collection that a run cannot
        cover: more than 10,000 papers, a member that cannot be read, or no
        papers.
        """
        ...

    def manifest(self, request_id: str) -> list[dict[str, Any]] | None:
        """The artifacts that request read, as :meth:`papers` gives them."""
        ...

    def active(self) -> list[str]:
        """Every Phase v2 request that is pending or running, from any source."""
        ...

    def submit(
        self,
        collection_id: str,
        process: Process,
        requested_by: str | None,
        request_id: str,
    ) -> str:
        """Queue a run on the collection now, with this request id. The id.

        The caller chooses the id, so that it can find the request again when
        it could not record it. Raises ``ValueError`` in plain words when the
        run cannot be queued, for example when the model is not available.
        """
        ...

    def request(self, request_id: str) -> RequestState | None:
        """The request, or ``None`` when there is no request with this id."""
        ...

    def fail(self, request_id: str, message: str) -> bool:
        """Record the request as failed, when its run was lost.

        False when the request had ended already: the end that its run
        recorded stands.
        """
        ...


class RunMonitor(Protocol):
    def lost(self, kind: str, key: str) -> bool:
        """Whether the run started for this work stopped without its result.

        ``kind`` is REFRESH (``key``: the cycle id), DOWNLOAD or PIPELINE
        (``key``: the request id). A run that has not started yet is not lost.
        """
        ...


class DiskSpace(Protocol):
    def free_bytes(self) -> int:
        """Free bytes on the disk that holds the datastore."""
        ...

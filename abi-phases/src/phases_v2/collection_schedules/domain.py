"""The rules of collection schedules: who changes them, and when a run is due.

Who may add, change or delete a schedule follows the collection: the users who
may change the collection. Everyone else reads its schedules. The source of a
schedule stays fixed; to change it, the user deletes the schedule and adds a
new one. See :mod:`phases_v2.collection_schedules.cycle` for what a run does.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterable
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from typing import Any

from phases_v2.collection_schedules.interfaces import (
    INTERVALS,
    LARGE_SOURCE,
    LargeSource,
    Process,
    ProcessCheck,
    PubmedSearches,
    Schedule,
    ScheduleCollections,
    ScheduleNotFound,
    ScheduleState,
    ScheduleStore,
    Source,
)
from phases_v2.ownership import Actor

Clock = Callable[[], datetime]


def _now() -> datetime:
    return datetime.now(UTC)


def next_run_at(schedule: Schedule, state: ScheduleState | None) -> datetime:
    """One interval after the start of the last run; at once for a new schedule.

    Computed, not stored, so a change of frequency applies to the next run.
    """
    if state is None or state.started_at is None:
        return schedule.created_at
    return state.started_at + timedelta(hours=schedule.interval_hours)


def paper_keys(artifacts: Iterable[dict[str, Any]]) -> set[str]:
    """What tells papers apart: their checksum when known, and their path."""
    keys: set[str] = set()
    for artifact in artifacts:
        if artifact.get("content_sha256"):
            keys.add(artifact["content_sha256"])
        keys.add(f"{artifact['storage_prefix']}/{artifact['storage_key']}")
    return keys


def new_papers(
    current: Iterable[dict[str, Any]], completed: Iterable[dict[str, Any]]
) -> int:
    """How many of ``current`` the completed run did not read.

    A paper is known when the completed run read its content or its path, so
    a paper found again at another path, or a folder document ingested since,
    is not new.
    """
    known = paper_keys(completed)
    return sum(
        1
        for artifact in current
        if not (
            (artifact.get("content_sha256") and artifact["content_sha256"] in known)
            or f"{artifact['storage_prefix']}/{artifact['storage_key']}" in known
        )
    )


def new_work(
    schedule: Schedule,
    state: ScheduleState,
    current: list[dict[str, Any]],
    completed: list[dict[str, Any]] | None,
    completed_process: Process | None = None,
) -> str:
    """Why a Phase v2 run is needed now, in plain words; empty when it is not.

    There is new work when no scheduled run has completed yet, when the
    process changed after the last completed run was queued, or when the
    collection holds papers that the last completed run did not read. A run
    that failed or was canceled is not completed; a run that ended with a few
    failed chunks is. A process that was changed and then set back to that of
    the last completed run (``completed_process``, when known) is no change.
    """
    if not state.completed_request_id or state.completed_at is None:
        return "No scheduled run has completed yet."
    if completed is None:
        return "The papers of the last completed run are not known."
    if schedule.process_changed_at > state.completed_at and not (
        completed_process is not None
        and same_process(schedule.process, completed_process)
    ):
        return "The chunker, prompts or model changed."
    added = new_papers(current, completed)
    if added:
        return f"{added:,} new {'paper' if added == 1 else 'papers'} in the collection."
    return ""


def view(
    schedule: Schedule, state: ScheduleState | None, can_change: bool
) -> dict[str, Any]:
    """A schedule as the API shows it: its choices, its state and its next run."""
    state = state or ScheduleState(schedule.schedule_id)
    shown = asdict(state)
    shown.pop("schedule_id")
    shown["download_request_ids"] = list(state.download_request_ids)
    return {
        "schedule_id": schedule.schedule_id,
        "collection_id": schedule.collection_id,
        "owner_id": schedule.owner_id,
        "source": schedule.source.as_dict(),
        "query_id": schedule.query_id,
        "interval_hours": schedule.interval_hours,
        "process": {
            "chunker_id": schedule.process.chunker_id,
            "prompt_ids": list(schedule.process.prompt_ids),
            "model_id": schedule.process.model_id,
        },
        "enabled": schedule.enabled,
        "created_at": schedule.created_at,
        "updated_at": schedule.updated_at,
        "process_changed_at": schedule.process_changed_at,
        "next_run_at": next_run_at(schedule, state) if schedule.enabled else None,
        "can_change": can_change,
        **shown,
    }


def same_process(one: Process, other: Process) -> bool:
    """Whether two processes do the same work. The order of prompts does not count."""
    return (
        one.chunker_id == other.chunker_id
        and one.model_id == other.model_id
        and sorted(one.prompt_ids) == sorted(other.prompt_ids)
    )


def check_interval(interval_hours: int) -> int:
    if interval_hours not in INTERVALS:
        raise ValueError(
            "A schedule runs every 24 hours (every day) or every 168 hours "
            "(every week)."
        )
    return interval_hours


class CollectionSchedules:
    """Add, change, delete and list the schedules of a collection."""

    def __init__(
        self,
        store: ScheduleStore,
        searches: PubmedSearches,
        collections: ScheduleCollections,
        process_check: ProcessCheck,
        clock: Clock | None = None,
    ) -> None:
        self._store = store
        self._searches = searches
        self._collections = collections
        self._process = process_check
        self._clock = clock or _now

    def list(self, collection_id: str, actor: Actor) -> list[dict[str, Any]]:
        """The collection's schedules, oldest first. Anyone may read them."""
        can_change = self._collections.can_change(collection_id, actor)
        states = self._store.states()
        return [
            view(schedule, states.get(schedule.schedule_id), can_change)
            for schedule in sorted(
                self._store.schedules(collection_id),
                key=lambda s: (s.created_at, s.schedule_id),
            )
        ]

    def count(self, collection_id: str, source: Source, actor: Actor) -> dict[str, Any]:
        """The PMC matches of a source now, before a schedule is added for it."""
        self._collections.changeable(collection_id, actor)
        total = self._searches.count(source)
        return {
            **source.as_dict(),
            "total": total,
            "large": total > LARGE_SOURCE,
            "limit": LARGE_SOURCE,
        }

    def create(
        self,
        collection_id: str,
        source: Source,
        process: Process,
        interval_hours: int,
        actor: Actor,
        *,
        enabled: bool = True,
        accept_large: bool = False,
    ) -> dict[str, Any]:
        """Add a schedule. Its first run is due at once.

        The source becomes a tracked saved search, which joins the collection
        as a ``pubmed_query`` member. Every check comes before the first write.
        If a later write fails (the member or the schedule), the saved search
        that was made stays, with no members, and maybe as a member of the
        collection. It holds no papers, so a run reads nothing from it; a new
        try makes a new saved search.
        """
        self._collections.changeable(collection_id, actor)
        check_interval(interval_hours)
        self._process.check(collection_id, process)
        self._collections.check_room(collection_id)
        matches = self._searches.count(source)
        if matches > LARGE_SOURCE and not accept_large:
            raise LargeSource(matches)
        query_id = self._searches.track(source)
        self._collections.add_search(collection_id, query_id, actor)
        now = self._clock()
        schedule = Schedule(
            schedule_id=str(uuid.uuid4()),
            collection_id=collection_id,
            owner_id=actor.owner_id,
            source=source,
            query_id=query_id,
            interval_hours=interval_hours,
            process=process,
            enabled=enabled,
            created_at=now,
            updated_at=now,
            process_changed_at=now,
        )
        self._store.save(schedule)
        return view(schedule, None, True)

    def update(
        self,
        collection_id: str,
        schedule_id: str,
        actor: Actor,
        *,
        process: Process | None = None,
        interval_hours: int | None = None,
        enabled: bool | None = None,
    ) -> dict[str, Any]:
        """Change the process, the frequency or whether the schedule runs.

        A new process records the time of the change, so the next run has new
        work. The source cannot change.
        """
        self._collections.changeable(collection_id, actor)
        current = self._own(collection_id, schedule_id)
        changes: dict[str, Any] = {}
        if interval_hours is not None:
            changes["interval_hours"] = check_interval(interval_hours)
        if enabled is not None:
            changes["enabled"] = enabled
        now = self._clock()
        if process is not None and not same_process(process, current.process):
            self._process.check(collection_id, process)
            changes.update(process=process, process_changed_at=now)
        updated = replace(current, updated_at=now, **changes)
        # A delete saved since the read above stands: never write it back.
        self._own(collection_id, schedule_id)
        self._store.save(updated)
        return view(updated, self._store.state(schedule_id), True)

    def delete(self, collection_id: str, schedule_id: str, actor: Actor) -> None:
        """Remove the schedule. The collection keeps its saved search and papers.

        A Phase v2 run that the schedule queued before goes on to its end.
        """
        self._collections.changeable(collection_id, actor)
        current = self._own(collection_id, schedule_id)
        now = self._clock()
        self._store.save(replace(current, updated_at=now, deleted_at=now))

    def _own(self, collection_id: str, schedule_id: str) -> Schedule:
        try:
            schedule = self._store.schedule(schedule_id)
        except ScheduleNotFound:
            schedule = None
        if (
            schedule is None
            or schedule.deleted_at is not None
            or schedule.collection_id != collection_id
        ):
            raise ScheduleNotFound(
                "Schedule not found. It may have been deleted already."
            )
        return schedule

"""The run cycle of collection schedules.

A run goes through these steps. Its state stays on the schedule's state row,
and a sensor moves it on with :meth:`ScheduleCycle.tick`. Nothing waits in a
loop: each tick reads the state, does what it can now, and returns.

1. When the run is due: if less than 5 GB of disk is free, the run fails and
   downloads nothing. Otherwise the refresh job starts (REFRESHING).
2. The refresh job adds the new PMC papers to the tracked saved search and
   queues their downloads (:meth:`ScheduleCycle.refresh`; DOWNLOADING).
3. When those download requests have ended, the run decides whether there is
   new work. With none, it ends (NO_NEW_WORK). Else it waits (WAITING).
4. When no Phase v2 request is pending or running, from any source, it queues
   one on the collection with the schedule's process (RUNNING).
5. It follows that request to its end (SUCCEEDED or FAILED).

Only one schedule moves at a time: while a run is active, no other starts. So
two refreshes of one saved search never overlap, and the schedules never
queue two Phase v2 runs at the same time.

A failure puts the schedule in FAILED with a plain message, and the next run
still happens one interval after the start of this one. A Dagster run that
stopped before it recorded its result (for example, when a deploy recreated
Dagster) is lost: its request is recorded as failed, so that nothing waits for
it for ever.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime

from phases_v2.collection_schedules.domain import new_work, next_run_at
from phases_v2.collection_schedules.interfaces import (
    ACTIVE,
    DOWNLOAD,
    DOWNLOADING,
    FAILED,
    MIN_FREE_BYTES,
    NO_NEW_WORK,
    PIPELINE,
    REFRESH,
    REFRESHING,
    REQUEST_FAILED,
    REQUEST_PENDING,
    REQUEST_SUCCEEDED,
    RUNNING,
    SUCCEEDED,
    WAITING,
    DiskSpace,
    Launch,
    Pipeline,
    PubmedSearches,
    RefreshIncomplete,
    RefreshResult,
    RunMonitor,
    SavedSearchMissing,
    Schedule,
    ScheduleCollections,
    ScheduleNotFound,
    ScheduleState,
    ScheduleStore,
    SourceUnavailable,
)

logger = logging.getLogger(__name__)

#: What a lost Dagster run means for the user. A run is lost when it ended
#: without its result, or when a deploy stopped it.
LOST_REFRESH = (
    "The PubMed refresh stopped before it recorded its result, for example "
    "because it was canceled or Dagster restarted during a deploy. The next run "
    "tries again."
)
LOST_DOWNLOAD = (
    "A PDF download stopped before it recorded its result, for example because "
    "it was canceled or Dagster restarted during a deploy. The next run "
    "downloads the missing PDFs."
)
LOST_PIPELINE = (
    "The Phase v2 run stopped before it recorded its result, for example "
    "because it was canceled or Dagster restarted during a deploy. The next run "
    "queues it again, and that run skips the work that is already done."
)
#: Recorded on a request whose Dagster run was lost.
LOST_REQUEST = (
    "The Dagster run of this request stopped before it recorded its result, for "
    "example because it was canceled or Dagster restarted during a deploy."
)
SEARCH_GONE = (
    "The PubMed saved search of this schedule is gone, for example because it "
    "was deleted in the Library. Delete this schedule and add it again."
)
REQUEST_ENDED = (REQUEST_SUCCEEDED, REQUEST_FAILED)


class SubmitFailed(RuntimeError):
    """The Phase v2 run could not be queued. The message says why."""


def _now() -> datetime:
    return datetime.now(UTC)


class ScheduleCycle:
    def __init__(
        self,
        store: ScheduleStore,
        searches: PubmedSearches,
        collections: ScheduleCollections,
        pipeline: Pipeline,
        monitor: RunMonitor | None = None,
        disk: DiskSpace | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._store = store
        self._searches = searches
        self._collections = collections
        self._pipeline = pipeline
        self._monitor = monitor
        self._disk = disk
        self._clock = clock or _now

    # -- the sensor -------------------------------------------------------

    def tick(self) -> list[Launch]:
        """Move one schedule on. The refresh jobs to start, if any.

        An active run goes on before a due run starts. Schedules that are
        deleted or whose collection is archived are not moved on: they stop.
        A refresh job is asked again at each tick while its run is active;
        the sensor gives it a run key, so Dagster starts it only once.
        """
        schedules = {s.schedule_id: s for s in self._store.schedules()}
        live = self._collections.live({s.collection_id for s in schedules.values()})
        schedules = {sid: s for sid, s in schedules.items() if s.collection_id in live}
        states = self._store.states()
        active = [
            states[sid]
            for sid in schedules
            if sid in states and states[sid].status in ACTIVE
        ]
        if active:
            state = min(
                active, key=lambda s: (s.started_at or self._clock(), s.schedule_id)
            )
            return self._advance(schedules[state.schedule_id], state)
        now = self._clock()
        due = [
            s
            for s in schedules.values()
            if s.enabled and next_run_at(s, states.get(s.schedule_id)) <= now
        ]
        if not due:
            return []
        schedule = min(
            due,
            key=lambda s: (next_run_at(s, states.get(s.schedule_id)), s.schedule_id),
        )
        return self._start(schedule, states.get(schedule.schedule_id))

    def _start(
        self, schedule: Schedule, previous: ScheduleState | None
    ) -> list[Launch]:
        now = self._clock()
        state = ScheduleState(
            schedule_id=schedule.schedule_id,
            status=REFRESHING,
            cycle_id=str(uuid.uuid4()),
            started_at=now,
            completed_request_id=previous.completed_request_id if previous else "",
            completed_at=previous.completed_at if previous else None,
        )
        stop = self._disk_stop()
        if stop:
            self._store.save_state(self._failed(state, stop))
            return []
        self._store.save_state(state)
        return [Launch(schedule.schedule_id, state.cycle_id)]

    def _disk_stop(self) -> str:
        """Why the run must not download anything; empty when it may."""
        if self._disk is None:
            return ""
        try:
            free = self._disk.free_bytes()
        except OSError as unreadable:
            return (
                f"The free disk space could not be read ({unreadable}), so this run "
                "downloaded nothing. The next run tries again."
            )
        if free >= MIN_FREE_BYTES:
            return ""
        return (
            f"Only {free / 1024**3:.1f} GB of disk space is free, and a run needs at "
            f"least {MIN_FREE_BYTES // 1024**3} GB. This run downloaded nothing. "
            "Free some disk space; the next run tries again."
        )

    def _advance(self, schedule: Schedule, state: ScheduleState) -> list[Launch]:
        """Do the step of ``state``. Errors are handled in three ways.

        A refusal in plain words (``ValueError``, ``SourceUnavailable``) and
        any error of the submission fail the run. Any other error while the
        step only reads (storage slow, Dagster storage error) leaves the state
        as it is, so the next tick tries again and the schedule keeps
        following its work. A failure is recorded on the newest saved state.
        """
        try:
            if state.status == REFRESHING:
                return self._refreshing(schedule, state)
            if state.status == DOWNLOADING:
                self._downloading(schedule, state)
            elif state.status == WAITING:
                self._waiting(schedule, state)
            elif state.status == RUNNING:
                self._running(state)
        except (ValueError, SourceUnavailable, SubmitFailed) as refused:
            self._fail_latest(state, str(refused))
        except Exception:
            logger.exception(
                "Collection schedule %s: step %s stopped on an error. Its state "
                "stays as it is, and the next tick tries again.",
                schedule.schedule_id,
                state.status,
            )
        return []

    def _fail_latest(self, state: ScheduleState, error: str) -> None:
        latest = self._store.state(state.schedule_id) or state
        if latest.cycle_id == state.cycle_id and latest.status in ACTIVE:
            self._store.save_state(self._failed(latest, error))

    def _refreshing(self, schedule: Schedule, state: ScheduleState) -> list[Launch]:
        if self._lost(REFRESH, state.cycle_id):
            # The job saves its result before its run ends: read it again.
            latest = self._store.state(schedule.schedule_id)
            if latest == state:
                self._store.save_state(self._failed(state, LOST_REFRESH))
            return []
        return [Launch(schedule.schedule_id, state.cycle_id)]

    def _downloading(self, schedule: Schedule, state: ScheduleState) -> None:
        # A lost request of another source stops the PubMed queue, so every
        # active request is checked, not only the schedule's own.
        ours = set(state.download_request_ids)
        lost_ours = False
        for request_id in self._searches.active_downloads():
            if self._lost(DOWNLOAD, request_id):
                # False when the request ended meanwhile: its end stands.
                recorded = self._searches.fail_download(request_id, LOST_REQUEST)
                lost_ours = lost_ours or (recorded and request_id in ours)
        if lost_ours:
            self._store.save_state(self._failed(state, LOST_DOWNLOAD))
            return
        if ours & set(self._searches.active_downloads()):
            return
        current = self._pipeline.papers(schedule.collection_id)
        completed = (
            self._pipeline.manifest(state.completed_request_id)
            if state.completed_request_id
            else None
        )
        reason = new_work(schedule, state, current, completed)
        if not reason:
            self._store.save_state(
                replace(state, status=NO_NEW_WORK, finished_at=self._clock())
            )
            return
        state = replace(state, status=WAITING, work_reason=reason)
        self._store.save_state(state)
        self._waiting(schedule, state)

    def _waiting(self, schedule: Schedule, state: ScheduleState) -> None:
        busy = False
        for request_id in self._pipeline.active():
            if self._lost(PIPELINE, request_id):
                # Recorded as failed now, or it ended meanwhile: either way it
                # is not active any more.
                self._pipeline.fail(request_id, LOST_REQUEST)
            else:
                busy = True
        if busy:
            return
        try:
            request_id = self._pipeline.submit(
                schedule.collection_id, schedule.process, schedule.owner_id
            )
        except (ValueError, SourceUnavailable):
            raise
        except Exception as failed:
            logger.exception(
                "Collection schedule %s: the Phase v2 run could not be queued",
                schedule.schedule_id,
            )
            raise SubmitFailed(
                f"The Phase v2 run could not be queued: {failed}. "
                "The next run tries again."
            ) from failed
        self._store.save_state(
            replace(
                state,
                status=RUNNING,
                request_id=request_id,
                request_status=REQUEST_PENDING,
                submitted_at=self._clock(),
            )
        )

    def _running(self, state: ScheduleState) -> None:
        request = self._pipeline.request(state.request_id)
        if request.status not in REQUEST_ENDED and self._lost(
            PIPELINE, state.request_id
        ):
            if self._pipeline.fail(state.request_id, LOST_REQUEST):
                self._store.save_state(
                    self._failed(
                        replace(state, request_status=REQUEST_FAILED), LOST_PIPELINE
                    )
                )
                return
            # The run recorded its end meanwhile: follow that end.
            request = self._pipeline.request(state.request_id)
        if request.status == REQUEST_SUCCEEDED:
            self._store.save_state(
                replace(
                    state,
                    status=SUCCEEDED,
                    request_status=request.status,
                    finished_at=self._clock(),
                    completed_request_id=state.request_id,
                    completed_at=state.submitted_at,
                )
            )
        elif request.status == REQUEST_FAILED:
            self._store.save_state(
                self._failed(
                    replace(state, request_status=request.status),
                    f"The Phase v2 run failed: {request.error or 'no reason given'}. "
                    "The next run queues it again.",
                )
            )
        elif request.status != state.request_status:
            self._store.save_state(replace(state, request_status=request.status))

    # -- the refresh job ----------------------------------------------------

    def refresh(self, schedule_id: str, cycle_id: str) -> ScheduleState | None:
        """Refresh the schedule's saved search for this run. Called by the job.

        Does nothing (``None``) unless the run is still at this step: a job
        started twice, or one whose run the sensor already marked lost,
        changes nothing. Every error is recorded on the run in plain words;
        an unexpected one is raised again after that, so the job fails too.
        """
        state = self._store.state(schedule_id)
        if state is None or state.status != REFRESHING or state.cycle_id != cycle_id:
            return None
        try:
            schedule = self._store.schedule(schedule_id)
        except ScheduleNotFound:
            return None
        if schedule.deleted_at is not None:
            return None
        unexpected: Exception | None = None
        try:
            result = self._searches.refresh(schedule.query_id)
        except RefreshIncomplete as partial:
            done = self._failed(
                self._with(state, _result(partial.result)),
                f"PubMed is not available: {partial}",
            )
        except SourceUnavailable as unavailable:
            done = self._failed(state, f"PubMed is not available: {unavailable}")
        except SavedSearchMissing:
            done = self._failed(state, SEARCH_GONE)
        except Exception as error:  # noqa: BLE001 - recorded, then raised again
            unexpected = error
            done = self._failed(
                state,
                f"The PubMed refresh stopped on an unexpected error: {error}. "
                "The next run tries again.",
            )
        else:
            done = replace(self._with(state, result), status=DOWNLOADING)
        # The sensor may have marked the run lost meanwhile: keep its word.
        latest = self._store.state(schedule_id)
        if latest is None or latest.status != REFRESHING or latest.cycle_id != cycle_id:
            return None
        self._store.save_state(done)
        if unexpected is not None:
            raise unexpected
        return done

    # -- helpers ------------------------------------------------------------

    def _lost(self, kind: str, key: str) -> bool:
        return self._monitor is not None and self._monitor.lost(kind, key)

    def _failed(self, state: ScheduleState, error: str) -> ScheduleState:
        return replace(state, status=FAILED, error=error, finished_at=self._clock())

    @staticmethod
    def _with(state: ScheduleState, result: RefreshResult) -> ScheduleState:
        return replace(
            state,
            matches=result.matches,
            members_added=result.members_added,
            downloads_queued=result.downloads_queued,
            waiting_for_retry=result.waiting_for_retry,
            in_progress=result.in_progress,
            download_request_ids=tuple(result.request_ids),
        )


def _result(raw: dict) -> RefreshResult:
    return RefreshResult(
        matches=raw.get("matches", 0),
        members_added=raw.get("members_added", 0),
        downloads_queued=raw.get("downloads_queued", 0),
        waiting_for_retry=raw.get("waiting_for_retry", 0),
        in_progress=raw.get("in_progress", 0),
        request_ids=list(raw.get("request_ids", [])),
    )

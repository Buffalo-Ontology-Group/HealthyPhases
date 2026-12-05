"""Which Dagster runs were lost, as the schedules' :class:`RunMonitor` port.

A run is lost when its work is still pending or running but no process will
end it:

- Dagster says the run is STARTED (or CANCELING), but it started before this
  container did. Every deploy recreates the ``dagster`` container, which stops
  the runs in progress and leaves them STARTED for ever.
- Dagster says the run ended (succeeded, failed or canceled) more than
  :data:`ENDED_GRACE_SECONDS` ago. A run that ends records its own result,
  and the failure sensors record the reason of a failure (PubMed also of a
  cancellation): they get that time first. Phase v2 has no sensor for
  canceled runs, so its canceled requests are recorded here.

A run that is QUEUED, NOT_STARTED or STARTING is not lost: the run queue keeps
it across a deploy, in the Dagster database, and starts it later.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from phases_v2.collection_schedules.interfaces import DOWNLOAD, PIPELINE, REFRESH

#: The tag that names the work of each run, by kind of work.
TAGS = {
    REFRESH: "phases_v2/schedule_cycle",
    DOWNLOAD: "pubmed/request_id",
    PIPELINE: "phases_v2/request_id",
}

ENDED = {"SUCCESS", "FAILURE", "CANCELED"}
#: Statuses of a run whose process was working on it.
WORKING = {"STARTED", "CANCELING"}
#: How long after its end a run's own result, or its failure sensor, has to
#: record what happened.
ENDED_GRACE_SECONDS = 300


def is_lost(
    status: str | None,
    started_at: float | None,
    ended_at: float | None,
    booted_at: float | None,
    now: float,
) -> bool:
    """The rule above, for the newest run of a piece of active work.

    ``status`` is the Dagster run status (``None``: no run yet), and the times
    are POSIX timestamps: when the run's process started, when the run ended
    (or last changed), when this container started, and now.
    """
    if status in ENDED:
        return ended_at is not None and now - ended_at >= ENDED_GRACE_SECONDS
    if status in WORKING:
        return (
            booted_at is not None and started_at is not None and started_at < booted_at
        )
    return False


def container_started_at(proc: Path = Path("/proc")) -> float | None:
    """When process 1 started, as a POSIX timestamp; ``None`` if unknown.

    In the ``dagster`` container, process 1 is ``dagster dev``, and the runs
    are its children: a run that started before it belongs to a container
    that is gone.
    """
    try:
        stat = (proc / "1" / "stat").read_text()
        # The fields after the command name, which is in parentheses: the
        # start time is field 22, in clock ticks after the system booted.
        ticks = int(stat.rsplit(")", 1)[1].split()[19])
        booted = next(
            int(line.split()[1])
            for line in (proc / "stat").read_text().splitlines()
            if line.startswith("btime ")
        )
        return booted + ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError, StopIteration):
        return None


def _seconds(value: datetime | float | None) -> float | None:
    if isinstance(value, datetime):
        return value.timestamp()
    return value


class DagsterRunMonitor:
    def __init__(
        self,
        instance,
        booted_at: Callable[[], float | None] = container_started_at,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._instance = instance
        self._booted_at = booted_at
        self._clock = clock

    def lost(self, kind: str, key: str) -> bool:
        import dagster as dg

        records = self._instance.get_run_records(
            filters=dg.RunsFilter(tags={TAGS[kind]: key}), limit=1
        )
        if not records:
            return False
        record = records[0]
        return is_lost(
            record.dagster_run.status.value,
            _seconds(record.start_time),
            _seconds(record.end_time) or _seconds(record.update_timestamp),
            self._booted_at(),
            self._clock(),
        )

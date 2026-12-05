"""Which Dagster runs were lost, as the schedules' :class:`RunMonitor` port.

A run is lost when its work is still pending or running but no process will
end it:

- Dagster says the run ended (succeeded, failed or canceled). A run that ends
  records its own result first, so its work would not be active any more. The
  failure sensor of Phase v2 ignores canceled runs, for example.
- Dagster says the run is still going, but it started before this container
  did. Every deploy recreates the ``dagster`` container, which stops the runs
  in progress and leaves them STARTED for ever.

A run that Dagster has not started yet is not lost: its sensor starts it.
"""

from __future__ import annotations

import os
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


def is_lost(
    status: str | None, created_at: float | None, booted_at: float | None
) -> bool:
    """The rule above, for the newest run of a piece of active work.

    ``status`` is the Dagster run status (``None``: no run yet), and the times
    are POSIX timestamps.
    """
    if status is None:
        return False
    if status in ENDED:
        return True
    return booted_at is not None and created_at is not None and created_at < booted_at


def container_started_at(proc: Path = Path("/proc")) -> float | None:
    """When process 1 started, as a POSIX timestamp; ``None`` if unknown.

    In the ``dagster`` container, process 1 is ``dagster dev``, and the runs
    are its children: a run created before it started belongs to a container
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


class DagsterRunMonitor:
    def __init__(
        self, instance, booted_at: Callable[[], float | None] = container_started_at
    ) -> None:
        self._instance = instance
        self._booted_at = booted_at

    def lost(self, kind: str, key: str) -> bool:
        import dagster as dg

        records = self._instance.get_run_records(
            filters=dg.RunsFilter(tags={TAGS[kind]: key}), limit=1
        )
        if not records:
            return False
        record = records[0]
        created = record.create_timestamp
        return is_lost(
            record.dagster_run.status.value,
            created.timestamp() if isinstance(created, datetime) else created,
            self._booted_at(),
        )

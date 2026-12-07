"""The ``collection_schedules`` and ``collection_schedule_states`` datasets."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

from phases_v2.collection_schedules.interfaces import (
    Process,
    Schedule,
    ScheduleNotFound,
    ScheduleState,
    Source,
)
from phases_v2.ports import RowStore
from phases_v2.sql import literal


def _json(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


def _time(value: Any) -> datetime | None:
    """A stored time, always with its time zone (UTC when the store drops it)."""
    if value is None or value == "":
        return None
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    return value if value.tzinfo else value.replace(tzinfo=UTC)


class DatasetScheduleStore:
    def __init__(self, rows: RowStore) -> None:
        self._rows = rows

    # -- schedules ----------------------------------------------------------

    def schedules(self, collection_id: str | None = None) -> list[Schedule]:
        where = "deleted_at IS NULL"
        if collection_id is not None:
            where += f" AND collection_id = {literal(collection_id)}"
        rows = self._rows.query(
            f"SELECT * FROM collection_schedules WHERE {where}"  # nosec B608 - values go through literal
        )
        return [_schedule(row) for row in rows]

    def schedule(self, schedule_id: str) -> Schedule:
        rows = self._rows.query(
            "SELECT * FROM collection_schedules "  # nosec B608
            f"WHERE schedule_id = {literal(schedule_id)}"
        )
        if not rows:
            raise ScheduleNotFound(schedule_id)
        return _schedule(rows[0])

    def save(self, schedule: Schedule) -> None:
        self._rows.write_rows(
            "collection_schedules",
            [
                {
                    "schedule_id": schedule.schedule_id,
                    "collection_id": schedule.collection_id,
                    "owner_id": schedule.owner_id,
                    **schedule.source.as_dict(),
                    "query_id": schedule.query_id,
                    "interval_hours": schedule.interval_hours,
                    "chunker_id": schedule.process.chunker_id,
                    "prompt_ids": list(schedule.process.prompt_ids),
                    "model_id": schedule.process.model_id,
                    "enabled": schedule.enabled,
                    "created_at": schedule.created_at,
                    "updated_at": schedule.updated_at,
                    "process_changed_at": schedule.process_changed_at,
                    "deleted_at": schedule.deleted_at,
                }
            ],
        )

    # -- states -------------------------------------------------------------

    def states(self) -> dict[str, ScheduleState]:
        rows = self._rows.query("SELECT * FROM collection_schedule_states")
        return {row["schedule_id"]: _state(row) for row in rows}

    def state(self, schedule_id: str) -> ScheduleState | None:
        rows = self._rows.query(
            "SELECT * FROM collection_schedule_states "  # nosec B608
            f"WHERE schedule_id = {literal(schedule_id)}"
        )
        return _state(rows[0]) if rows else None

    def save_state(self, state: ScheduleState) -> None:
        row = asdict(state)
        row["download_request_ids"] = list(state.download_request_ids)
        self._rows.write_rows("collection_schedule_states", [row])


def _schedule(row: dict[str, Any]) -> Schedule:
    return Schedule(
        schedule_id=row["schedule_id"],
        collection_id=row["collection_id"],
        owner_id=row.get("owner_id"),
        source=Source(
            row["query"], row.get("start_date") or "", row.get("end_date") or ""
        ),
        query_id=row["query_id"],
        interval_hours=int(row["interval_hours"]),
        process=Process(
            row["chunker_id"],
            tuple(_json(row["prompt_ids"]) or []),
            row["model_id"],
        ),
        enabled=bool(row["enabled"]),
        created_at=_time(row["created_at"]),
        updated_at=_time(row["updated_at"]),
        process_changed_at=_time(row["process_changed_at"]),
        deleted_at=_time(row.get("deleted_at")),
    )


def _state(row: dict[str, Any]) -> ScheduleState:
    def number(name: str) -> int | None:
        return None if row.get(name) is None else int(row[name])

    return ScheduleState(
        schedule_id=row["schedule_id"],
        status=row["status"],
        cycle_id=row.get("cycle_id") or "",
        started_at=_time(row.get("started_at")),
        finished_at=_time(row.get("finished_at")),
        matches=number("matches"),
        members_added=number("members_added"),
        downloads_queued=number("downloads_queued"),
        waiting_for_retry=number("waiting_for_retry"),
        in_progress=number("in_progress"),
        download_request_ids=tuple(_json(row.get("download_request_ids")) or []),
        work_reason=row.get("work_reason") or "",
        request_id=row.get("request_id") or "",
        request_status=row.get("request_status") or "",
        submitted_at=_time(row.get("submitted_at")),
        error=row.get("error") or "",
        completed_request_id=row.get("completed_request_id") or "",
        completed_at=_time(row.get("completed_at")),
    )

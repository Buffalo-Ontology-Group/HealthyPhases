"""Collection schedules for the HTTP API: JSON commands in, JSON views out.

The rules are in :mod:`phases_v2.collection_schedules`. This layer checks each
command against its contract, and names each schedule's owner the way the
other lists do.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from phases_v2.app.contracts.app_validation import validate_command
from phases_v2.collection_schedules.domain import CollectionSchedules
from phases_v2.collection_schedules.interfaces import Process, Source
from phases_v2.ownership import NOBODY, Actor, owner_view


def _iso(value: Any) -> Any:
    return value.isoformat() if isinstance(value, datetime) else value


def _source(message) -> Source:
    return Source(message.query.strip(), message.start_date, message.end_date)


def _process(message) -> Process:
    return Process(message.chunker_id, tuple(message.prompt_ids), message.model_id)


class AppSchedules:
    def __init__(self, schedules: CollectionSchedules, users=None) -> None:
        self._schedules = schedules
        #: Names owners the way Nexus does; see ``AppUsers``.
        self._users = users

    def list(self, collection_id: str, actor: Actor = NOBODY) -> list[dict[str, Any]]:
        return self._views(self._schedules.list(collection_id, actor), actor)

    def count(
        self, collection_id: str, payload: dict[str, Any], actor: Actor = NOBODY
    ) -> dict[str, Any]:
        """The PMC matches of a source, before a schedule is added for it."""
        command = validate_command("ScheduleSource", payload)
        return self._schedules.count(collection_id, _source(command), actor)

    def create(
        self, collection_id: str, payload: dict[str, Any], actor: Actor = NOBODY
    ) -> dict[str, Any]:
        command = validate_command("CreateCollectionSchedule", payload)
        created = self._schedules.create(
            collection_id,
            _source(command.source),
            _process(command.process),
            command.interval_hours,
            actor,
            enabled=command.enabled if command.HasField("enabled") else True,
            accept_large=command.accept_large,
        )
        return self._views([created], actor)[0]

    def update(
        self,
        collection_id: str,
        schedule_id: str,
        payload: dict[str, Any],
        actor: Actor = NOBODY,
    ) -> dict[str, Any]:
        if isinstance(payload, dict) and "source" in payload:
            raise ValueError(
                "The search of a schedule cannot change. Delete the schedule and "
                "add a new one with the new search."
            )
        command = validate_command("UpdateCollectionSchedule", payload)
        changed = self._schedules.update(
            collection_id,
            schedule_id,
            actor,
            process=_process(command.process) if command.HasField("process") else None,
            interval_hours=(
                command.interval_hours if command.HasField("interval_hours") else None
            ),
            enabled=command.enabled if command.HasField("enabled") else None,
        )
        return self._views([changed], actor)[0]

    def delete(
        self, collection_id: str, schedule_id: str, actor: Actor = NOBODY
    ) -> None:
        self._schedules.delete(collection_id, schedule_id, actor)

    def _views(
        self, schedules: list[dict[str, Any]], actor: Actor
    ) -> list[dict[str, Any]]:
        names = self._users.names() if self._users is not None else {}
        return [
            {
                **{key: _iso(value) for key, value in schedule.items()},
                **owner_view(schedule["owner_id"], actor, names),
            }
            for schedule in schedules
        ]

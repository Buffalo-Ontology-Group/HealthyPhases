"""The ``term_cluster_requests`` dataset, as the launcher's :class:`RequestStore`.

Every write is an upsert on ``request_id`` through ``RowStore.write_rows``.
"""

from __future__ import annotations

import json
from collections.abc import Collection
from typing import Any

from phases_v2.ports import RowStore
from phases_v2.sql import in_list, literal
from phases_v2.term_clustering.adapters.secondary.DatasetResultStore import (
    parse_time,
)
from phases_v2.term_clustering.interfaces import (
    PENDING,
    RUNNING,
    ClusteringRequest,
    RequestNotFound,
)

REQUESTS = "term_cluster_requests"


class DatasetRequestStore:
    def __init__(self, rows: RowStore):
        self._rows = rows

    def save(self, request: ClusteringRequest) -> None:
        self._rows.write_rows(
            REQUESTS,
            [
                {
                    "request_id": request.request_id,
                    "status": request.status,
                    "collection_id": request.collection_id,
                    "model_id": request.model_id,
                    "prompt_id": request.prompt_id,
                    "chunker_id": request.chunker_id,
                    "min_cluster_size": request.min_cluster_size,
                    "max_cost_usd": request.max_cost_usd,
                    "snapshot_id": request.snapshot,
                    "planned_run_id": request.planned_run_id,
                    "run_id": request.run_id,
                    "dagster_run_id": request.dagster_run_id,
                    "estimate": dict(request.estimate),
                    "requested_by": request.requested_by,
                    "requested_at": request.requested_at,
                    "started_at": request.started_at,
                    "finished_at": request.finished_at,
                    "error": request.error,
                }
            ],
        )

    def get(self, request_id: str) -> ClusteringRequest:
        found = self._select(f"WHERE request_id = {literal(request_id)}")
        if not found:
            raise RequestNotFound(request_id)
        return found[0]

    def pending(self) -> list[ClusteringRequest]:
        return self._select(f"WHERE status = {literal(PENDING)} ORDER BY requested_at")

    def active(self) -> list[ClusteringRequest]:
        return self._select(
            f"WHERE status IN ({literal(PENDING)}, {literal(RUNNING)}) "
            "ORDER BY requested_at"
        )

    def recent(
        self, limit: int = 50, requested_by: Collection[str | None] | None = None
    ) -> list[ClusteringRequest]:
        where = ""
        if requested_by is not None:
            # Filter before the limit: "mine" is the caller's latest, not the
            # caller's among everyone's latest.
            named = sorted(v for v in requested_by if v is not None)
            conditions = [f"requested_by IN {in_list(named)}"] if named else []
            if None in requested_by:
                conditions.append("requested_by IS NULL")
            where = "WHERE " + (" OR ".join(conditions) or "FALSE") + " "
        return self._select(
            f"{where}ORDER BY requested_at DESC NULLS LAST, request_id "
            f"LIMIT {int(limit)}"
        )

    def for_run(self, run_id: str) -> list[ClusteringRequest]:
        value = literal(run_id)
        return self._select(
            f"WHERE planned_run_id = {value} OR run_id = {value} "
            "ORDER BY requested_at DESC NULLS LAST, request_id"
        )

    def _select(self, clause: str) -> list[ClusteringRequest]:
        rows = self._rows.query(
            f"SELECT * FROM {REQUESTS} {clause}"  # nosec B608 - values go through sql.literal
        )
        return [_to_request(row) for row in rows]


def _to_request(row: dict[str, Any]) -> ClusteringRequest:
    return ClusteringRequest(
        request_id=row["request_id"],
        status=row["status"],
        collection_id=row["collection_id"],
        model_id=row["model_id"],
        prompt_id=row["prompt_id"],
        chunker_id=row["chunker_id"],
        min_cluster_size=int(row["min_cluster_size"]),
        max_cost_usd=float(row["max_cost_usd"]),
        snapshot=row.get("snapshot_id"),
        planned_run_id=row["planned_run_id"],
        estimate=_json(row.get("estimate")),
        requested_by=row.get("requested_by"),
        requested_at=parse_time(row.get("requested_at")),
        started_at=parse_time(row.get("started_at")),
        finished_at=parse_time(row.get("finished_at")),
        run_id=row.get("run_id"),
        dagster_run_id=row.get("dagster_run_id"),
        error=row.get("error"),
    )


def _json(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        value = json.loads(value) if value else None
    return dict(value or {})

"""The term clustering datasets, as the run's :class:`ResultStore`.

Every write goes through ``RowStore.write_rows``, so it is an upsert on the
dataset's primary key. An upsert cannot remove the rows of an earlier attempt
that the new one does not write again, so a run clears its clusters, members
and relations first, through ``datasets.store.delete_rows``.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from phases_v2.ports import RowStore
from phases_v2.sql import literal
from phases_v2.term_clustering.interfaces import RUNNING

RUNS = "term_cluster_runs"
CLUSTERS = "term_clusters"
MEMBERS = "term_cluster_members"
RELATIONS = "term_cluster_relations"
#: Rows per write: one commit each, so a large run does not build one huge one.
WRITE_BATCH = 20_000


class DatasetResultStore:
    def __init__(self, rows: RowStore, dataset: Any):
        """``rows`` reads and writes; ``dataset`` is the dataset service that
        ``rows`` writes to, which deletes."""
        self._rows = rows
        self._dataset = dataset

    def run(self, run_id: str) -> dict[str, Any] | None:
        found = self._rows.query(
            f"SELECT * FROM {RUNS} WHERE run_id = {literal(run_id)}"  # nosec B608 - values go through sql.literal
        )
        return _with_times(found[0]) if found else None

    def running(self) -> list[dict[str, Any]]:
        found = self._rows.query(
            f"SELECT * FROM {RUNS} WHERE status = {literal(RUNNING)} "  # nosec B608 - values go through sql.literal
            "ORDER BY started_at"
        )
        return [_with_times(row) for row in found]

    def write_run(self, row: dict[str, Any]) -> None:
        self._rows.write_rows(RUNS, [row])

    def clear(self, run_id: str) -> None:
        from phases_v2.datasets.store import delete_rows

        for name in (CLUSTERS, MEMBERS, RELATIONS):
            delete_rows(self._dataset, name, "run_id", [run_id])

    def write_clusters(self, rows: list[dict[str, Any]]) -> None:
        self._write(CLUSTERS, rows)

    def write_members(self, rows: list[dict[str, Any]]) -> None:
        self._write(MEMBERS, rows)

    def write_relations(self, rows: list[dict[str, Any]]) -> None:
        self._write(RELATIONS, rows)

    def _write(self, name: str, rows: list[dict[str, Any]]) -> None:
        for start in range(0, len(rows), WRITE_BATCH):
            self._rows.write_rows(name, rows[start : start + WRITE_BATCH])


def _with_times(row: dict[str, Any]) -> dict[str, Any]:
    """The row with its times as ``datetime`` in UTC: the dataset gives them
    as ISO text without a zone, and the running guard compares them."""
    found = dict(row)
    for name in ("started_at", "finished_at"):
        found[name] = parse_time(found.get(name))
    return found


def parse_time(value: Any) -> datetime | None:
    """A stored time, always with its time zone (UTC when the store drops it)."""
    if value is None or value == "":
        return None
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    return value if value.tzinfo else value.replace(tzinfo=UTC)

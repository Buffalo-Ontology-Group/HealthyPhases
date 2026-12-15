"""The term clustering datasets, as the run's :class:`ResultStore`.

Every write goes through ``RowStore.write_rows``, so it is an upsert on the
dataset's primary key: a run written again writes over its own rows.
"""

from __future__ import annotations

from typing import Any

from phases_v2.ports import RowStore
from phases_v2.sql import literal

RUNS = "term_cluster_runs"
CLUSTERS = "term_clusters"
MEMBERS = "term_cluster_members"
RELATIONS = "term_cluster_relations"
#: Rows per write: one commit each, so a large run does not build one huge one.
WRITE_BATCH = 20_000


class DatasetResultStore:
    def __init__(self, rows: RowStore):
        self._rows = rows

    def run(self, run_id: str) -> dict[str, Any] | None:
        found = self._rows.query(
            f"SELECT * FROM {RUNS} WHERE run_id = {literal(run_id)}"  # nosec B608 - values go through sql.literal
        )
        return dict(found[0]) if found else None

    def write_run(self, row: dict[str, Any]) -> None:
        self._rows.write_rows(RUNS, [row])

    def write_clusters(self, rows: list[dict[str, Any]]) -> None:
        self._write(CLUSTERS, rows)

    def write_members(self, rows: list[dict[str, Any]]) -> None:
        self._write(MEMBERS, rows)

    def write_relations(self, rows: list[dict[str, Any]]) -> None:
        self._write(RELATIONS, rows)

    def _write(self, name: str, rows: list[dict[str, Any]]) -> None:
        for start in range(0, len(rows), WRITE_BATCH):
            self._rows.write_rows(name, rows[start : start + WRITE_BATCH])

"""The ``term_cluster_decisions`` dataset, as the :class:`DecisionStore`.

Each decision is a row of its own, written as an upsert on ``decision_id``
through ``RowStore.write_rows``: a new decision adds a row and never changes
an earlier one. The current decision of each expert is chosen in SQL.
"""

from __future__ import annotations

from typing import Any

from phases_v2.ports import RowStore
from phases_v2.sql import literal
from phases_v2.term_clustering.adapters.secondary.DatasetResultStore import (
    parse_time,
)
from phases_v2.term_clustering.interfaces import Decision

DECISIONS = "term_cluster_decisions"
_NEWEST_FIRST = "ORDER BY decided_at DESC, decision_id DESC"


class DatasetDecisionStore:
    def __init__(self, rows: RowStore):
        self._rows = rows

    def add(self, decision: Decision) -> None:
        self._rows.write_rows(
            DECISIONS,
            [
                {
                    "decision_id": decision.decision_id,
                    "run_id": decision.run_id,
                    "node": decision.node,
                    "user_id": decision.user_id,
                    "decided_at": decision.decided_at,
                    "decision": decision.decision,
                    "merge_into": decision.merge_into,
                    "label": decision.label,
                    "definition": decision.definition,
                    "comment": decision.comment,
                }
            ],
        )

    def current(self, run_id: str, node: str | None = None) -> list[Decision]:
        where = f"run_id = {literal(run_id)}"
        if node is not None:
            where += f" AND node = {literal(node)}"
        rows = self._rows.query(
            f"SELECT * FROM {DECISIONS} WHERE {where} "  # nosec B608 - values go through sql.literal
            "QUALIFY row_number() OVER (PARTITION BY node, user_id "
            f"{_NEWEST_FIRST}) = 1 {_NEWEST_FIRST}"
        )
        return [_to_decision(row) for row in rows]

    def history(self, run_id: str, node: str, limit: int = 100) -> list[Decision]:
        rows = self._rows.query(
            f"SELECT * FROM {DECISIONS} WHERE run_id = {literal(run_id)} "  # nosec B608
            f"AND node = {literal(node)} {_NEWEST_FIRST} LIMIT {int(limit)}"
        )
        return [_to_decision(row) for row in rows]


def _to_decision(row: dict[str, Any]) -> Decision:
    decided_at = parse_time(row.get("decided_at"))
    if decided_at is None:
        raise ValueError(f"Decision {row.get('decision_id')} has no time.")
    return Decision(
        decision_id=row["decision_id"],
        run_id=row["run_id"],
        node=row["node"],
        user_id=row["user_id"],
        decided_at=decided_at,
        decision=row["decision"],
        merge_into=row.get("merge_into") or None,
        label=row.get("label") or "",
        definition=row.get("definition") or "",
        comment=row.get("comment") or "",
    )

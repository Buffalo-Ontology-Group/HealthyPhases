"""The claim datasets and the ``projections`` ledger, as a :class:`ClaimStore`.

Relations are read through ``pinned``, a store pinned to one snapshot, as the
relation projection does; everything else through ``live``: the ledger and the
claims record what is done now. Every write goes through ``write_rows``, which
upserts.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from phases_v2.disagreements.interfaces import VECTOR_CLAIM_ENDS
from phases_v2.ports import RowStore
from phases_v2.sql import batches, in_list, literal

#: Rows in one write of ``claim_pairs``: one DuckLake commit each.
PAIRS_PER_WRITE = 10_000

RELATION_COLUMNS = (
    "relation_id",
    "extraction_id",
    "chunk_id",
    "paper_id",
    "prompt_id",
    "model_id",
    "subject_process",
    "subject_participant",
    "target_process",
    "direction",
    "evidence_text",
)
CLAIM_COLUMNS = (
    "claim_id",
    "paper_id",
    "model_id",
    "subject_end_id",
    "target_end_id",
    "normalized_direction",
)


def _scope(column: str, paper_ids: list[str] | None) -> str:
    if paper_ids is None:
        return ""
    return f"AND {column} IN {in_list(paper_ids)} " if paper_ids else "AND FALSE "


class DatasetClaimStore:
    def __init__(self, live: RowStore, pinned: RowStore | None = None):
        self._live = live
        self._pinned = pinned or live

    def outstanding_relations(self, model_id, target, paper_ids, after, limit):
        columns = ", ".join(f"r.{c}" for c in RELATION_COLUMNS)
        return self._pinned.query(
            f"SELECT {columns} FROM probabilistic_relations r "  # nosec B608 - every value goes through sql.literal
            f"WHERE r.model_id = {literal(model_id)} "
            f"{_scope('r.paper_id', paper_ids)}"
            f"AND r.relation_id > {literal(after)} "
            "AND NOT EXISTS (SELECT 1 FROM projections done "
            f"WHERE done.target = {literal(target)} AND done.key = r.relation_id) "
            f"ORDER BY r.relation_id LIMIT {int(limit)}"
        )

    def known_ends(self, end_ids: list[str]) -> set[str]:
        known: set[str] = set()
        for batch in batches(end_ids):
            known.update(
                row["end_id"]
                for row in self._live.query(
                    f"SELECT end_id FROM claim_ends WHERE end_id IN {in_list(list(batch))}"  # nosec B608
                )
            )
        return known

    def write_ends(self, rows: list[dict[str, Any]]) -> None:
        self._live.write_rows("claim_ends", rows)

    def write_claims(
        self, rows: list[dict[str, Any]], target: str, keys: list[str]
    ) -> None:
        self._live.write_rows("claims", rows)
        self._record(target, keys)

    def claims(
        self, model_id: str, paper_ids: list[str] | None
    ) -> list[dict[str, Any]]:
        return self._live.query(
            f"SELECT {', '.join(CLAIM_COLUMNS)} FROM claims "  # nosec B608
            f"WHERE model_id = {literal(model_id)} {_scope('paper_id', paper_ids)}"
            "ORDER BY claim_id"
        )

    def end_texts(self, end_ids: list[str]) -> dict[str, str]:
        texts: dict[str, str] = {}
        for batch in batches(end_ids):
            texts.update(
                (row["end_id"], row["text"])
                for row in self._live.query(
                    "SELECT end_id, text FROM claim_ends "  # nosec B608
                    f"WHERE end_id IN {in_list(list(batch))}"
                )
            )
        return texts

    def embedded_ends(self) -> set[str]:
        return {
            row["key"]
            for row in self._live.query(
                "SELECT key FROM projections "  # nosec B608
                f"WHERE target = {literal(VECTOR_CLAIM_ENDS)}"
            )
        }

    def record_embedded(self, end_ids: list[str]) -> None:
        self._record(VECTOR_CLAIM_ENDS, end_ids)

    def known_pairs(self, rule_id: str) -> set[str]:
        return {
            row["pair_id"]
            for row in self._live.query(
                f"SELECT pair_id FROM claim_pairs WHERE rule_id = {literal(rule_id)}"  # nosec B608
            )
        }

    def write_pairs(self, rows: list[dict[str, Any]]) -> None:
        for batch in batches(rows, PAIRS_PER_WRITE):
            self._live.write_rows("claim_pairs", list(batch))

    def _record(self, target: str, keys: list[str]) -> None:
        if not keys:
            return
        now = datetime.now(UTC)
        self._live.write_rows(
            "projections",
            [{"target": target, "key": key, "projected_at": now} for key in keys],
        )

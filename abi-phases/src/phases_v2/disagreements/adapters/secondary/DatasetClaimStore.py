"""The claim datasets and the ``projections`` ledger, as a :class:`ClaimStore`.

The sources (relations, pass-1 arguments, conditional statements) are read
through ``pinned``, a store pinned to one snapshot, as the relation projection
does; everything else through ``live``: the ledger and the claims record what
is done now. Every write goes through ``write_rows``, which upserts.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from phases_v2.disagreements.interfaces import (
    SOURCE_ARGUMENT,
    SOURCE_CONDITIONAL,
    SOURCE_KEYS,
    SOURCE_RELATION,
    VECTOR_CLAIM_ENDS,
)
from phases_v2.extraction.interfaces import SUCCEEDED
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
ARGUMENT_COLUMNS = (
    "argument_id",
    "extraction_id",
    "chunk_id",
    "paper_id",
    "prompt_id",
    "model_id",
    "conclusion",
    "quote",
    "subject",
    "direction",
    "target",
)
#: The source rows of each source: ``s`` is the source table, with the
#: columns the claim needs; ``{where}`` takes the filters.
_SOURCE_SQL = {
    SOURCE_RELATION: (
        f"SELECT {', '.join(f's.{c}' for c in RELATION_COLUMNS)} "
        "FROM probabilistic_relations s WHERE {where}"
    ),
    SOURCE_ARGUMENT: (
        f"SELECT {', '.join(f's.{c}' for c in ARGUMENT_COLUMNS)} "
        "FROM arguments s WHERE {where}"
    ),
    # A conditional statement is an item of a succeeded extraction; the
    # model is the extraction's.
    SOURCE_CONDITIONAL: (
        "SELECT s.item_id, s.extraction_id, s.chunk_id, s.paper_id, "
        "s.prompt_id, e.model_id, s.text FROM extracted_items s "
        "JOIN extractions e ON e.extraction_id = s.extraction_id "
        f"AND e.status = '{SUCCEEDED}' "
        "WHERE {where}"
    ),
}
_MODEL_COLUMN = {
    SOURCE_RELATION: "s.model_id",
    SOURCE_ARGUMENT: "s.model_id",
    SOURCE_CONDITIONAL: "e.model_id",
}
CLAIM_COLUMNS = (
    "claim_id",
    "source",
    "kind",
    "prompt_id",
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

    def outstanding(self, source, model_id, prompt_id, target, paper_ids, after, limit):
        key = f"s.{SOURCE_KEYS[source]}"
        where = (
            f"{_MODEL_COLUMN[source]} = {literal(model_id)} "
            + (f"AND s.prompt_id = {literal(prompt_id)} " if prompt_id else "")
            + _scope("s.paper_id", paper_ids)
            + f"AND {key} > {literal(after)} "
            "AND NOT EXISTS (SELECT 1 FROM projections done "
            f"WHERE done.target = {literal(target)} AND done.key = {key})"
        )
        return self._pinned.query(
            _SOURCE_SQL[source].format(where=where)  # nosec B608 - every value goes through sql.literal
            + f" ORDER BY {key} LIMIT {int(limit)}"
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
        self,
        model_id: str,
        paper_ids: list[str] | None,
        sources: dict[str, str | None],
    ) -> list[dict[str, Any]]:
        if not sources:
            return []
        wanted = " OR ".join(
            f"(source = {literal(source)}"
            + (f" AND prompt_id = {literal(prompt)})" if prompt else ")")
            for source, prompt in sorted(sources.items())
        )
        return self._live.query(
            f"SELECT {', '.join(CLAIM_COLUMNS)} FROM claims "  # nosec B608
            f"WHERE model_id = {literal(model_id)} {_scope('paper_id', paper_ids)}"
            f"AND ({wanted}) ORDER BY claim_id"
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

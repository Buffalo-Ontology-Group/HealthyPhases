"""The datasets of the arguers stage, as an :class:`ArguerStore`.

Reads ``arguments``, ``claims``, ``pair_judgements`` and ``papers`` of
``phases_v2``; the PubMed records (``pubmed.artifacts`` by content hash, then
``pubmed.papers.authors``) and the OpenAlex ones (``openalex.paper_enrichments``
by PMID, then ``openalex.works``) when those modules' tables exist: a
deployment without them gives no names, and every ``this_paper`` claim is
``no_author_record``. Those tables belong to their modules and are only read,
by SQL, as their contracts allow (see ``sources/library_links.py``).

Everything is read through ``pinned``, one snapshot, so the claims, votes and
records agree; ``arguers`` is written through ``live``, which upserts.
"""

from __future__ import annotations

import json
from typing import Any

from phases_v2.disagreements.interfaces import SOURCE_CONDITIONAL, SOURCE_RELATION
from phases_v2.ports import RowStore
from phases_v2.sources.library_links import OPENALEX, PUBMED, linked_schemas
from phases_v2.sql import batches, in_list, literal


def _json(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


class DatasetArguersStore:
    def __init__(self, live: RowStore, pinned: RowStore | None = None):
        self._live = live
        self._pinned = pinned or live

    def argument_claims(self, model_id: str) -> list[dict[str, Any]]:
        return self._pinned.query(
            "SELECT argument_id, paper_id, chunk_id, arguer, citation, quote "  # nosec B608 - values go through sql.literal
            f"FROM arguments WHERE model_id = {literal(model_id)} "
            "ORDER BY argument_id"
        )

    def _judged(self, model_id: str) -> str:
        """SQL for ``(claim_id, arguer)``: each side of each succeeded
        judgement of ``model_id``, whatever the pair prompt."""
        return " UNION ALL ".join(
            f"SELECT claim_{side}_id AS claim_id, arguer_{side} AS arguer "  # nosec B608
            "FROM pair_judgements WHERE status = 'succeeded' "
            f"AND model_id = {literal(model_id)}"
            for side in ("a", "b")
        )

    def relation_claims(self, model_id: str) -> list[dict[str, Any]]:
        return self._judged_claims(model_id, SOURCE_RELATION)

    def conditional_claims(self, model_id: str) -> list[dict[str, Any]]:
        return self._judged_claims(model_id, SOURCE_CONDITIONAL)

    def _judged_claims(self, model_id: str, source: str) -> list[dict[str, Any]]:
        return self._pinned.query(
            "SELECT claim_id, source_id, paper_id, chunk_id, quote FROM claims "  # nosec B608
            f"WHERE source = {literal(source)} AND model_id = {literal(model_id)} "
            f"AND claim_id IN (SELECT claim_id FROM ({self._judged(model_id)})) "
            "ORDER BY claim_id"
        )

    def votes(self, model_id: str) -> dict[str, tuple[int, int]]:
        return {
            row["claim_id"]: (int(row["cited"]), int(row["own"]))
            for row in self._pinned.query(
                "SELECT claim_id, "  # nosec B608
                "count(*) FILTER (WHERE arguer = 'cited') AS cited, "
                "count(*) FILTER (WHERE arguer = 'this_paper') AS own "
                f"FROM ({self._judged(model_id)}) GROUP BY claim_id"
            )
        }

    def papers(self, paper_ids: list[str]) -> dict[str, dict[str, Any]]:
        schemas = linked_schemas(self._pinned)
        if PUBMED[0] not in schemas or not paper_ids:
            return {}
        openalex = OPENALEX[0] in schemas
        columns = (
            "e.work_id, w.authorships, w.referenced_work_ids"
            if openalex
            else "CAST(NULL AS VARCHAR) AS work_id, NULL AS authorships, "
            "NULL AS referenced_work_ids"
        )
        joins = (
            # A failed refresh keeps the last matched work (openalex README).
            "LEFT JOIN (SELECT pmid, any_value(work_id) AS work_id "
            "FROM openalex.paper_enrichments "
            "WHERE status IN ('enriched', 'failed') AND work_id <> '' "
            "AND contract_version = 1 GROUP BY pmid) e ON e.pmid = a.pmid "
            "LEFT JOIN openalex.works w ON w.work_id = e.work_id "
            if openalex
            else ""
        )
        found: dict[str, dict[str, Any]] = {}
        for batch in batches(paper_ids):
            for row in self._pinned.query(
                f"SELECT p.paper_id, a.pmid, pp.authors AS pubmed_authors, {columns} "  # nosec B608
                "FROM papers p "
                "JOIN (SELECT content_sha256, min(pmid) AS pmid FROM pubmed.artifacts "
                "WHERE status = 'ready' AND contract_version = 1 "
                "AND content_sha256 <> '' GROUP BY content_sha256) a "
                "ON a.content_sha256 = p.content_sha256 "
                "LEFT JOIN (SELECT pmid, any_value(authors) AS authors "
                "FROM pubmed.papers GROUP BY pmid) pp ON pp.pmid = a.pmid "
                f"{joins}"
                f"WHERE p.paper_id IN {in_list(list(batch))}"
            ):
                found[row["paper_id"]] = {
                    "pmid": row["pmid"],
                    "pubmed_authors": _json(row["pubmed_authors"]) or [],
                    "work_id": row["work_id"] or None,
                    "authorships": _json(row["authorships"]) or [],
                    "referenced_work_ids": _json(row["referenced_work_ids"]) or [],
                }
        return found

    def works(self, work_ids: list[str]) -> dict[str, dict[str, Any]]:
        if OPENALEX[0] not in linked_schemas(self._pinned) or not work_ids:
            return {}
        found: dict[str, dict[str, Any]] = {}
        for batch in batches(work_ids):
            for row in self._pinned.query(
                "SELECT work_id, title, publication_year, authorships "  # nosec B608
                f"FROM openalex.works WHERE work_id IN {in_list(list(batch))}"
            ):
                found[row["work_id"]] = {
                    **row,
                    "authorships": _json(row["authorships"]) or [],
                }
        return found

    def missing_work_ids(self, work_ids: list[str]) -> set[str]:
        if not work_ids or not self._has("openalex", "missing_works"):
            return set()
        found: set[str] = set()
        for batch in batches(work_ids):
            found.update(
                row["work_id"]
                for row in self._pinned.query(
                    "SELECT work_id FROM openalex.missing_works "  # nosec B608
                    f"WHERE work_id IN {in_list(list(batch))}"
                )
            )
        return found

    def _has(self, schema: str, table: str) -> bool:
        """Whether a table exists: ``missing_works`` is newer than the other
        OpenAlex tables, so a deployment can have those without it."""
        return bool(
            self._pinned.query(
                "SELECT 1 FROM information_schema.tables "  # nosec B608
                "WHERE table_catalog = current_database() "
                f"AND table_schema = {literal(schema)} "
                f"AND table_name = {literal(table)}"
            )
        )

    def digests(self, model_id: str) -> dict[str, str]:
        return {
            row["claim_id"]: row["digest"]
            for row in self._live.query(
                "SELECT claim_id, digest FROM arguers "  # nosec B608
                f"WHERE model_id = {literal(model_id)}"
            )
        }

    def write_arguers(self, rows: list[dict[str, Any]]) -> None:
        self._live.write_rows("arguers", rows)

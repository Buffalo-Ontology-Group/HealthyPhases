"""The pair datasets as a :class:`JudgementStore`.

Candidates come from ``claim_pairs``, joined to ``claims`` for both claims and
to ``papers`` (and the PubMed title, when the PubMed tables exist) for the
paper each claim shows. The outstanding query is an anti-join on
``pair_judgements``: two claims, one model, one prompt, status ``succeeded``,
whatever rule found the pair. A batch writes its judgements, then their links.
Every write goes through ``write_rows``, which upserts.
"""

from __future__ import annotations

from typing import Any

from phases_v2.disagreements.interfaces import KIND_EFFECT
from phases_v2.disagreements.judgement import ARGO_LINKS
from phases_v2.extraction.interfaces import SUCCEEDED
from phases_v2.ports import RowStore
from phases_v2.prompts.pair import (
    EFFECT_PAIRS,
    MIXED_PAIRS,
    PairPrompt,
    register_pair_prompt,
)
from phases_v2.sources.library_links import linked_schemas, pubmed_by_hash
from phases_v2.sql import batches, in_list, literal

#: The columns of one claim in a pair row, and where they come from. ``{s}``
#: is the claim's table alias.
CLAIM_COLUMNS = {
    "paper_id": "{s}.paper_id",
    "chunk_id": "{s}.chunk_id",
    "extraction_id": "{s}.extraction_id",
    "source": "{s}.source",
    # NULL on the relation claims written before ``kind`` existed: effects.
    "kind": f"coalesce({{s}}.kind, '{KIND_EFFECT}')",
    "statement": "{s}.statement",
    "subject": "{s}.subject_text",
    "participant": "{s}.participant_text",
    "direction": "{s}.direction",
    "target": "{s}.target_text",
    "quote": "{s}.quote",
}
#: What a claim column of #1265 reads as in a ``claims`` table without it (a
#: snapshot from before the column was added): an effect, with no statement.
ADDED_CLAIM_COLUMNS = {"kind": f"'{KIND_EFFECT}'", "statement": "NULL"}


def _scope(paper_ids: list[str] | None) -> str:
    if paper_ids is None:
        return ""
    if not paper_ids:
        return "AND FALSE "
    papers = in_list(paper_ids)
    return f"AND p.paper_a_id IN {papers} AND p.paper_b_id IN {papers} "


def _pair_class(pairs: str) -> str:
    """SQL over the claims ``a`` and ``b`` of a pair: the pairs one prompt
    judges (``prompts.pair.PAIR_CLASSES``)."""
    effects = " AND ".join(
        f"coalesce({side}.kind, '{KIND_EFFECT}') = '{KIND_EFFECT}'"
        for side in ("a", "b")
    )
    if pairs == EFFECT_PAIRS:
        return f"AND {effects} "
    if pairs == MIXED_PAIRS:
        return f"AND NOT ({effects}) "
    raise ValueError(f"unknown class of pairs {pairs!r}")


class DatasetJudgementStore:
    def __init__(self, rows: RowStore):
        self._rows = rows

    def outstanding_pairs(
        self, rule_id, model_id, prompt_id, paper_ids, limit, pairs=EFFECT_PAIRS
    ):
        sides = []
        joins = []
        titles = pubmed_by_hash(linked_schemas(self._rows))
        for side in ("a", "b"):
            sides += [
                f"{column.format(s=side)} AS {side}_{name}"
                for name, column in CLAIM_COLUMNS.items()
            ]
            sides.append(
                f"coalesce(nullif(trim(t{side}.title), ''), "
                f"nullif(f{side}.file_name, ''), {side}.paper_id) AS {side}_paper"
            )
            joins.append(
                f"JOIN claims {side} ON {side}.claim_id = p.claim_{side}_id "
                f"LEFT JOIN papers f{side} ON f{side}.paper_id = {side}.paper_id "
                f"LEFT JOIN ({titles}) t{side} "
                f"ON t{side}.content_sha256 = f{side}.content_sha256 "
            )
        bound = f"LIMIT {int(limit)}" if limit is not None else ""
        return self._rows.query(
            "SELECT p.pair_id, p.rule_id, p.model_id, p.score, "  # nosec B608 - every value goes through sql.literal
            f"p.claim_a_id, p.claim_b_id, {', '.join(sides)} "
            f"FROM claim_pairs p {''.join(joins)}"
            f"WHERE p.rule_id = {literal(rule_id)} "
            f"AND p.model_id = {literal(model_id)} "
            f"{_scope(paper_ids)}{_pair_class(pairs)}"
            "AND NOT EXISTS (SELECT 1 FROM pair_judgements j "
            "WHERE j.claim_a_id = p.claim_a_id AND j.claim_b_id = p.claim_b_id "
            f"AND j.model_id = {literal(model_id)} "
            f"AND j.prompt_id = {literal(prompt_id)} "
            f"AND j.status = {literal(SUCCEEDED)}) "
            f"ORDER BY p.pair_id {bound}"
        )

    def count_pairs(self, rule_id, model_id, paper_ids, pairs=EFFECT_PAIRS):
        rows = self._rows.query(
            "SELECT count(*) AS n FROM claim_pairs p "  # nosec B608
            "JOIN claims a ON a.claim_id = p.claim_a_id "
            "JOIN claims b ON b.claim_id = p.claim_b_id "
            f"WHERE p.rule_id = {literal(rule_id)} "
            f"AND p.model_id = {literal(model_id)} {_scope(paper_ids)}"
            f"{_pair_class(pairs)}"
        )
        return int(rows[0]["n"])

    def is_registered(self, prompt_id: str) -> bool:
        return bool(
            self._rows.query(
                "SELECT prompt_id FROM prompts "  # nosec B608
                f"WHERE prompt_id = {literal(prompt_id)}"
            )
        )

    def register_prompt(self, prompt: PairPrompt) -> None:
        register_pair_prompt(self._rows, prompt)

    def write_batch(
        self, judgements: list[dict[str, Any]], links: list[dict[str, Any]]
    ) -> None:
        if judgements:
            self._rows.write_rows("pair_judgements", judgements)
        self.write_links(links)

    def judgements_without_link(self, model_id, prompt_id):
        claims = ", ".join(
            f"{side}.{column} AS {side}_{column}"
            for side in ("a", "b")
            for column in ("paper_id", "chunk_id", "quote")
        )
        return self._rows.query(
            f"SELECT j.*, {claims} FROM pair_judgements j "  # nosec B608 - every value goes through sql.literal
            "JOIN claims a ON a.claim_id = j.claim_a_id "
            "JOIN claims b ON b.claim_id = j.claim_b_id "
            f"WHERE j.model_id = {literal(model_id)} "
            f"AND j.prompt_id = {literal(prompt_id)} "
            f"AND j.status = {literal(SUCCEEDED)} "
            f"AND j.link IN {in_list(list(ARGO_LINKS))} "
            "AND NOT EXISTS (SELECT 1 FROM claim_links l "
            "WHERE l.judgement_id = j.judgement_id) "
            "ORDER BY j.judgement_id"
        )

    def write_links(self, links: list[dict[str, Any]]) -> None:
        if links:
            self._rows.write_rows("claim_links", links)

    def links_by_judgement(self, judgement_ids: list[str]) -> dict[str, dict[str, Any]]:
        """The ``claim_links`` row of each of ``judgement_ids`` that has one."""
        found: dict[str, dict[str, Any]] = {}
        for batch in batches(sorted(set(judgement_ids))):
            for row in self._rows.query(
                "SELECT * FROM claim_links "  # nosec B608
                f"WHERE judgement_id IN {in_list(list(batch))}"
            ):
                found[row["judgement_id"]] = row
        return found

    # ------------------------------------------------------------------
    # For the re-check of stored answers
    # ------------------------------------------------------------------

    def judgements(self, status: str) -> list[dict[str, Any]]:
        """Every judgement with ``status``, in ``judgement_id`` order."""
        return self._rows.query(
            "SELECT * FROM pair_judgements "  # nosec B608
            f"WHERE status = {literal(status)} ORDER BY judgement_id"
        )

    def judgements_by_id(self, judgement_ids: list[str]) -> dict[str, dict[str, Any]]:
        found: dict[str, dict[str, Any]] = {}
        for batch in batches(judgement_ids):
            for row in self._rows.query(
                "SELECT * FROM pair_judgements "  # nosec B608
                f"WHERE judgement_id IN {in_list(list(batch))}"
            ):
                found[row["judgement_id"]] = row
        return found

    def claim_context(self, claim_ids: list[str]) -> dict[str, dict[str, Any]]:
        """``paper_id``, ``chunk_id`` and ``quote`` of each claim."""
        found: dict[str, dict[str, Any]] = {}
        for batch in batches(sorted(set(claim_ids))):
            for row in self._rows.query(
                "SELECT claim_id, paper_id, chunk_id, quote FROM claims "  # nosec B608
                f"WHERE claim_id IN {in_list(list(batch))}"
            ):
                found[row["claim_id"]] = row
        return found

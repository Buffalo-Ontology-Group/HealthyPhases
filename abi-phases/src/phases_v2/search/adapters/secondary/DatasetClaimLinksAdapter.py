"""The judged links between claims, for the Disagreements search.

Reads ``claim_links`` joined to ``claims`` (both claims), ``claim_ends`` (their
normalized subjects and targets), ``chunks``, ``papers`` (and the PubMed title
and PMID, when the PubMed tables exist) and ``pair_judgements`` (the model's
reason). The ``disagreements`` module writes these datasets; this adapter only
reads them, at one snapshot.

Only the links of one pair prompt are read: the current one, by default. Two
versions of a prompt judge the same pairs twice, and their links must not
show side by side.

The arguer of a claim is read from all the links of that prompt, not from one
link: each pair judgement gives it again, from the same quote, and the model
does not always give the same answer. A claim that any link marks ``cited``
is ``cited`` in every result and for the arguer filter, so a claim that its
paper only reports is never shown as the paper's own claim. This holds until
the ``arguers`` dataset (#1263) gives one arguer per claim.
"""

from __future__ import annotations

from typing import Any

from phases_v2.ports import RowStore
from phases_v2.search.models import LinkHit, LinkQuery
from phases_v2.search.paths import source_folder
from phases_v2.search.search_keywords import exact_pattern, is_exact
from phases_v2.sources.library_links import linked_schemas, pubmed_by_hash
from phases_v2.sql import in_list, literal

UNATTRIBUTED = "unattributed"

#: The columns of one claim in a result, and where they come from. ``{s}`` is
#: the side, ``a`` or ``b``.
_SIDE = {
    "claim_id": "{s}_claim.claim_id",
    "subject": "{s}_claim.subject_text",
    "direction": "{s}_claim.direction",
    "target": "{s}_claim.target_text",
    "participant": "{s}_claim.participant_text",
    "subject_end": "{s}_subject_end.text",
    "target_end": "{s}_target_end.text",
    "quote": "l.quote_{s}",
    "arguer": f"coalesce({{s}}_arguer.arguer, '{UNATTRIBUTED}')",
    "paper_id": "l.paper_{s}_id",
    "paper_title": "nullif(trim({s}_title.title), '')",
    "pmid": "{s}_title.pmid",
    "paper_name": "{s}_paper.file_name",
    "storage_prefix": "{s}_paper.storage_prefix",
    "storage_key": "{s}_paper.storage_key",
    "chunk_id": "l.chunk_{s}_id",
    "chunk_seq": "{s}_chunk.seq",
    "chunk_text": "{s}_chunk.text",
}

_LINK = (
    "link_id",
    "argo_name",
    "direction",
    "match_method",
    "match_score",
    "model_id",
    "prompt_id",
    "judgement_id",
    "subject_match",
    "target_match",
)


def _number(value: float) -> str:
    return f"CAST({float(value)!r} AS DOUBLE)"


def _word_clause(column: str, token: str) -> str:
    if is_exact(token):
        pattern = exact_pattern(token, word_chars=r"\p{L}\p{N}_")
        return f"regexp_matches(LOWER({column}), {literal(pattern)})"
    return f"contains(LOWER({column}), {literal(token)})"


def query_match(words: bool | None, score: float | None) -> str | None:
    """How the query matched a link, in words for the result."""
    if words and score is not None:
        return "words and meaning"
    if words:
        return "words"
    if score is not None:
        return "meaning"
    return None


def _arguers(prompt_filter: str) -> str:
    """SQL for ``(claim_id, arguer)``: ``cited`` when a link marks the claim
    cited, else ``this_paper`` when one marks it so, else ``unattributed``."""
    sides = " UNION ALL ".join(
        f"SELECT claim_{side}_id AS claim_id, arguer_{side} AS arguer "  # nosec B608
        f"FROM claim_links l WHERE {prompt_filter}"
        for side in ("a", "b")
    )
    return (
        "SELECT claim_id, CASE WHEN bool_or(arguer = 'cited') THEN 'cited' "
        "WHEN bool_or(arguer = 'this_paper') THEN 'this_paper' "
        f"ELSE '{UNATTRIBUTED}' END AS arguer FROM ({sides}) GROUP BY claim_id"
    )


class DatasetClaimLinksAdapter:
    def __init__(self, rows: RowStore, prompt_id: str | None):
        """``prompt_id``: the pair prompt whose links are read."""
        self._rows = rows
        self._prompt_id = prompt_id

    def at_snapshot(self, snapshot: int | None) -> DatasetClaimLinksAdapter:
        return DatasetClaimLinksAdapter(
            self._rows.at_snapshot(snapshot), self._prompt_id
        )

    def _prompt_filter(self) -> str:
        return (
            f"l.prompt_id = {literal(self._prompt_id)}" if self._prompt_id else "TRUE"
        )

    def _with(self) -> str:
        return f"arguers AS ({_arguers(self._prompt_filter())})"

    def _filters(self, query: LinkQuery) -> list[str]:
        filters = [self._prompt_filter()]
        if query.models:
            filters.append(f"l.model_id IN {in_list(list(query.models))}")
        if query.links:
            filters.append(f"l.argo_name IN {in_list(list(query.links))}")
        if query.arguers:
            arguers = in_list(list(query.arguers))
            for side in ("a", "b"):
                filters.append(
                    f"coalesce({side}_arguer.arguer, '{UNATTRIBUTED}') IN {arguers}"
                )
        if query.papers is not None:
            if not query.papers:
                filters.append("FALSE")
            else:
                papers = in_list(list(query.papers))
                filters.append(f"l.paper_a_id IN {papers}")
                filters.append(f"l.paper_b_id IN {papers}")
        return filters

    def _hits(self, query: LinkQuery) -> str | None:
        """SQL for ``(link_id, words, query_score)`` of every matched link,
        or ``None`` when nothing can match."""
        where = " AND ".join(self._filters(query))
        arguers = (
            "LEFT JOIN arguers a_arguer ON a_arguer.claim_id = l.claim_a_id "
            "LEFT JOIN arguers b_arguer ON b_arguer.claim_id = l.claim_b_id "
        )
        if query.matches_all:
            return (
                "SELECT l.link_id, CAST(NULL AS BOOLEAN) AS words, "  # nosec B608 - values go through sql.literal
                f"CAST(NULL AS DOUBLE) AS query_score FROM claim_links l {arguers}"
                f"WHERE {where}"
            )
        sources = []
        if query.tokens:
            words = " AND ".join(_word_clause("text", t) for t in query.tokens)
            sources.append(
                "SELECT end_id, TRUE AS words, CAST(NULL AS DOUBLE) AS score "  # nosec B608
                f"FROM claim_ends WHERE {words}"
            )
        if query.end_scores:
            values = ", ".join(
                f"({literal(end)}, {_number(score)})" for end, score in query.end_scores
            )
            sources.append(
                "SELECT end_id, FALSE AS words, score "  # nosec B608
                f"FROM (VALUES {values}) AS v(end_id, score)"
            )
        if not sources:
            return None
        matched = (
            "SELECT end_id, bool_or(words) AS words, max(score) AS score "
            f"FROM ({' UNION ALL '.join(sources)}) GROUP BY end_id"
        )
        return (
            "SELECT l.link_id, bool_or(m.words) AS words, max(m.score) AS query_score "  # nosec B608
            "FROM claim_links l "
            "JOIN claims a ON a.claim_id = l.claim_a_id "
            "JOIN claims b ON b.claim_id = l.claim_b_id "
            f"{arguers}"
            f"JOIN ({matched}) m ON m.end_id IN "
            "(a.subject_end_id, a.target_end_id, b.subject_end_id, b.target_end_id) "
            f"WHERE {where} GROUP BY l.link_id"
        )

    def links_page(
        self, query: LinkQuery, limit: int, offset: int
    ) -> tuple[list[LinkHit], int]:
        hits = self._hits(query)
        if hits is None:
            return [], 0
        total = int(
            self._rows.query(
                f"WITH {self._with()} SELECT count(*) AS total FROM ({hits}) h"  # nosec B608
            )[0]["total"]
        )
        if not total:
            return [], 0
        titles = pubmed_by_hash(linked_schemas(self._rows))
        columns = [f"l.{name} AS {name}" for name in _LINK]
        joins = []
        for side in ("a", "b"):
            columns += [
                f"{source.format(s=side)} AS {side}_{name}"
                for name, source in _SIDE.items()
            ]
            joins.append(
                f"LEFT JOIN claims {side}_claim ON {side}_claim.claim_id = l.claim_{side}_id "
                f"LEFT JOIN arguers {side}_arguer ON {side}_arguer.claim_id = l.claim_{side}_id "
                f"LEFT JOIN claim_ends {side}_subject_end "
                f"ON {side}_subject_end.end_id = {side}_claim.subject_end_id "
                f"LEFT JOIN claim_ends {side}_target_end "
                f"ON {side}_target_end.end_id = {side}_claim.target_end_id "
                f"LEFT JOIN papers {side}_paper ON {side}_paper.paper_id = l.paper_{side}_id "
                f"LEFT JOIN titles {side}_title "
                f"ON {side}_title.content_sha256 = {side}_paper.content_sha256 "
                f"LEFT JOIN chunks {side}_chunk ON {side}_chunk.chunk_id = l.chunk_{side}_id "
            )
        rows = self._rows.query(
            f"WITH titles AS ({titles}), {self._with()}, hits AS ({hits}) "  # nosec B608 - values go through sql.literal
            f"SELECT h.words, h.query_score, j.reason, {', '.join(columns)} "
            "FROM hits h JOIN claim_links l ON l.link_id = h.link_id "
            f"{''.join(joins)}"
            "LEFT JOIN pair_judgements j ON j.judgement_id = l.judgement_id "
            "ORDER BY h.words DESC NULLS LAST, h.query_score DESC NULLS LAST, "
            "l.match_score DESC NULLS LAST, l.link_id "
            f"LIMIT {int(limit)} OFFSET {int(offset)}"
        )
        return [_hit(row) for row in rows], total


def _hit(row: dict[str, Any]) -> LinkHit:
    sides: dict[str, Any] = {}
    for side in ("a", "b"):
        for name in _SIDE:
            if name not in ("storage_prefix", "storage_key"):
                sides[f"{side}_{name}"] = row.get(f"{side}_{name}")
        sides[f"{side}_source_path"] = source_folder(
            row.get(f"{side}_storage_prefix"), row.get(f"{side}_storage_key")
        )
        if sides[f"{side}_pmid"] is not None:
            sides[f"{side}_pmid"] = str(sides[f"{side}_pmid"])
    score = row.get("query_score")
    return LinkHit(
        link_id=row["link_id"],
        link=row["argo_name"],
        link_direction=row.get("direction"),
        match_method=row.get("match_method"),
        match_score=row.get("match_score"),
        query_score=None if score is None else float(score),
        query_match=query_match(row.get("words"), score),
        model_id=row.get("model_id"),
        prompt_id=row.get("prompt_id"),
        judgement_id=row.get("judgement_id"),
        reason=row.get("reason"),
        subject_match=row.get("subject_match"),
        target_match=row.get("target_match"),
        **sides,
    )

"""The judged links between claims, for the Disagreements search.

Reads ``claim_links`` joined to ``claims`` (both claims), ``claim_ends`` (their
normalized subjects and targets), ``chunks``, ``papers`` (and the PubMed title
and PMID, when the PubMed tables exist) and ``pair_judgements`` (the model's
reason). The ``disagreements`` module writes these datasets; this adapter only
reads them, at one snapshot.

Only some rows of ``claim_links`` show, all through one filter
(:meth:`DatasetClaimLinksAdapter._shown`):

- the links of the current pair prompts, one per class of pairs (two effects;
  pairs with a conditional or a statement in them, #1265). Two versions of a
  prompt judge the same pairs twice, and their links must not show side by
  side; the prompts of two classes never judge the same pair;
- a match score at the minimum or above. ``claim_links`` is upsert only: when
  the candidate threshold goes up, the links of the pairs below it stay in the
  table. The factory gives
  :data:`phases_v2.disagreements.domain.LINK_MIN_MATCH_SCORE`;
- a judgement that still gives this link (``succeeded``, same ARGO name).
  A recheck of the stored answers does not remove a link whose judgement no
  longer gives one;
- both claims still in ``claims``.

The arguer of a claim comes from the ``arguers`` dataset (#1263), which also
names the arguers: the paper's authors, or the cited work and its authors.
The links that show still count: each pair judgement gives the arguer again,
and a judgement made after the last arguers run is not in ``arguers`` yet. So
a claim is ``cited`` when its ``arguers`` row or any link that shows marks it
cited; else it has the kind of its ``arguers`` row; else the links' answer
(``this_paper``), else ``unattributed``. A claim that its paper only reports
is never shown as the paper's own claim. A conditional statement has no
quote, so the links' answer does not count for it: it has the kind of its
``arguers`` row (``unattributed``), else ``unattributed``. The names, the citation and the
cited work show only when the claim's arguer is the kind of its ``arguers``
row: a stale ``this_paper`` row never puts the paper's authors on a claim
that a link marks cited.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from phases_v2.disagreements.interfaces import KIND_EFFECT, SOURCE_CONDITIONAL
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
    # Where the claim comes from ("relation", "argument", "conditional"), what
    # it says ("effect", "conditional", "statement"; NULL on the relation
    # claims written before the column: effects), and the claim as one
    # sentence (an argument's conclusion, a conditional statement).
    "source": "{s}_claim.source",
    "kind": f"coalesce({{s}}_claim.kind, '{KIND_EFFECT}')",
    "statement": "{s}_claim.statement",
    "subject": "{s}_claim.subject_text",
    "direction": "{s}_claim.direction",
    "target": "{s}_claim.target_text",
    "participant": "{s}_claim.participant_text",
    "subject_end": "{s}_subject_end.text",
    "target_end": "{s}_target_end.text",
    "quote": "l.quote_{s}",
    "arguer": f"coalesce({{s}}_arguer.arguer, '{UNATTRIBUTED}')",
    "authors": "{s}_arguer.authors",
    "arguer_method": "{s}_arguer.arguer_method",
    "citation": "{s}_arguer.citation",
    "cited_work_id": "{s}_arguer.cited_work_id",
    "cited_work_title": "{s}_arguer.cited_work_title",
    "cited_work_year": "{s}_arguer.cited_work_year",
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


def _arguers() -> str:
    """SQL for one row per claim of the links that show: ``claim_id``,
    ``arguer`` and, when ``arguer`` is the kind of the claim's ``arguers``
    row, its ``authors`` (names), ``arguer_method``, ``citation`` and cited
    work. See the module's docstring for the rule."""
    sides = " UNION ALL ".join(
        f"SELECT claim_{side}_id AS claim_id, CASE WHEN {side}_source = "
        f"'{SOURCE_CONDITIONAL}' THEN NULL ELSE arguer_{side} END AS arguer "
        "FROM shown"
        for side in ("a", "b")
    )
    links = (
        "SELECT claim_id, CASE WHEN bool_or(arguer = 'cited') THEN 'cited' "
        "WHEN bool_or(arguer = 'this_paper') THEN 'this_paper' "
        f"ELSE NULL END AS arguer FROM ({sides}) GROUP BY claim_id"
    )
    merged = (
        "SELECT k.claim_id, r.kind, r.author_names, r.method, r.citation, "  # nosec B608
        "r.cited_work_id, r.cited_work_title, r.cited_work_year, "
        "CASE WHEN r.kind = 'cited' OR k.arguer = 'cited' THEN 'cited' "
        "WHEN r.kind IS NOT NULL THEN r.kind "
        f"ELSE coalesce(k.arguer, '{UNATTRIBUTED}') END AS arguer "
        f"FROM ({links}) k LEFT JOIN arguers r ON r.claim_id = k.claim_id"
    )
    same = "arguer = kind"
    return (
        "SELECT claim_id, arguer, "  # nosec B608
        f"CASE WHEN {same} THEN author_names END AS authors, "
        f"CASE WHEN {same} THEN method END AS arguer_method, "
        f"CASE WHEN {same} AND kind = 'cited' THEN citation END AS citation, "
        f"CASE WHEN {same} AND kind = 'cited' THEN cited_work_id END AS cited_work_id, "
        f"CASE WHEN {same} AND kind = 'cited' THEN cited_work_title END "
        "AS cited_work_title, "
        f"CASE WHEN {same} AND kind = 'cited' THEN cited_work_year END "
        f"AS cited_work_year FROM ({merged})"
    )


class DatasetClaimLinksAdapter:
    def __init__(
        self,
        rows: RowStore,
        prompt_ids: Sequence[str] | str | None,
        min_match_score: float,
    ):
        """``prompt_ids``: the pair prompts whose links are read (``None``:
        every prompt). ``min_match_score``: the lowest match score of a link
        that shows."""
        self._rows = rows
        self._prompt_ids = (
            None
            if prompt_ids is None
            else ((prompt_ids,) if isinstance(prompt_ids, str) else tuple(prompt_ids))
        )
        self._min_match_score = float(min_match_score)

    def at_snapshot(self, snapshot: int | None) -> DatasetClaimLinksAdapter:
        return DatasetClaimLinksAdapter(
            self._rows.at_snapshot(snapshot), self._prompt_ids, self._min_match_score
        )

    def _shown(self) -> str:
        """SQL for the links that can show, with the four end ids of their
        claims. The one place that decides which rows of ``claim_links``
        are links."""
        if self._prompt_ids is None:
            prompt = "TRUE"
        elif self._prompt_ids:
            prompt = f"l.prompt_id IN {in_list(list(self._prompt_ids))}"
        else:
            prompt = "FALSE"
        return (
            "SELECT l.*, a.subject_end_id AS a_subject_end_id, "  # nosec B608 - values go through sql.literal
            "a.target_end_id AS a_target_end_id, "
            "b.subject_end_id AS b_subject_end_id, "
            "b.target_end_id AS b_target_end_id, "
            "a.source AS a_source, b.source AS b_source "
            "FROM claim_links l "
            "JOIN pair_judgements j ON j.judgement_id = l.judgement_id "
            "AND j.status = 'succeeded' AND j.link = l.argo_name "
            "JOIN claims a ON a.claim_id = l.claim_a_id "
            "JOIN claims b ON b.claim_id = l.claim_b_id "
            f"WHERE {prompt} "
            f"AND l.match_score >= {_number(self._min_match_score)}"
        )

    def _with(self) -> str:
        return f"shown AS ({self._shown()}), claim_arguers AS ({_arguers()})"

    def _filters(self, query: LinkQuery) -> list[str]:
        filters = ["TRUE"]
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
        or ``None`` when nothing can match. Both branches read the same
        links, with the same joins."""
        where = " AND ".join(self._filters(query))
        links = (
            "FROM shown l "
            "LEFT JOIN claim_arguers a_arguer ON a_arguer.claim_id = l.claim_a_id "
            "LEFT JOIN claim_arguers b_arguer ON b_arguer.claim_id = l.claim_b_id "
            f"WHERE {where}"
        )
        if query.matches_all:
            return (
                "SELECT l.link_id, CAST(NULL AS BOOLEAN) AS words, "  # nosec B608 - values go through sql.literal
                f"CAST(NULL AS DOUBLE) AS query_score {links}"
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
        # One row per end of each link, so that the match is an equi-join.
        ends = (
            "SELECT l.link_id, unnest([l.a_subject_end_id, l.a_target_end_id, "  # nosec B608
            f"l.b_subject_end_id, l.b_target_end_id]) AS end_id {links}"
        )
        return (
            "SELECT e.link_id, bool_or(m.words) AS words, max(m.score) AS query_score "  # nosec B608
            f"FROM ({ends}) e JOIN ({matched}) m ON m.end_id = e.end_id "
            "GROUP BY e.link_id"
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
                f"LEFT JOIN claim_arguers {side}_arguer ON {side}_arguer.claim_id = l.claim_{side}_id "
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
            "FROM hits h JOIN shown l ON l.link_id = h.link_id "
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

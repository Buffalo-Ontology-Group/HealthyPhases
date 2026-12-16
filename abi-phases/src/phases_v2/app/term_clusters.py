"""Term clustering runs, for the Terms section: read-only.

A run's rows (``term_cluster_runs``, ``term_clusters``,
``term_cluster_members``, ``term_cluster_relations``) come from
:mod:`phases_v2.term_clustering`. This reads them back for the app: the runs,
one run's clusters, its map, its relations, a noise sample and the baseline,
and for a cluster the statements, papers and chunks behind it.

A member's text is a half of a statement or a whole statement: paper text, so
nothing here logs it.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from typing import Any

from phases_v2.identity import term_half_id
from phases_v2.ports import RowStore
from phases_v2.sql import in_list, literal
from phases_v2.term_clustering.adapters.secondary.DatasetResultStore import parse_time
from phases_v2.term_clustering.interfaces import HALVES, SENTENCES, SUCCEEDED
from phases_v2.term_clustering.split import normalize_part, split_sentence

VARIANTS = (HALVES, SENTENCES)
#: Members a cluster page lists at most; a tree parent can hold thousands.
MEMBER_LIMIT = 500
#: Statements in one page, unless the caller asks for fewer.
STATEMENT_PAGE = 50
MAX_STATEMENT_PAGE = 200
#: Map coordinates are rounded to this many decimals: the map spans a few
#: tens of units, so 0.001 is far below a pixel, and the answer stays small.
MAP_DECIMALS = 3
#: Sentence clusters the baseline lists.
BASELINE_CLUSTERS = 20

_CLUSTER_COLUMNS = (
    "node, level, label, size, statement_count, paper_count, keywords, handle, "
    "central_members, x, y, term, term_similarity, parent, children, kind, "
    "method_share, measurement_share, stability"
)


class TermRunNotFound(KeyError):
    """No run, cluster or member with that id."""


class TermQueryInvalid(Exception):
    """A request value that the reader does not accept, such as an unknown
    variant. Only this error is the caller's fault: a bad stored value is a
    fault of the data and goes up as itself."""


class TermClusters:
    def __init__(
        self,
        rows: RowStore | None,
        *,
        users: Any = None,
        collections: Any = None,
        papers: Any = None,
    ):
        """``users`` names requesters (``AppUsers``), ``collections`` names
        collections (``AppResources``) and ``papers`` titles papers
        (``PapersCatalog``). Each is optional: without it, names and titles
        are left out."""
        self._rows = rows
        self._users = users
        self._collections = collections
        self._papers = papers

    # -- runs ---------------------------------------------------------------

    def runs(self, user_id: str | None = None) -> dict[str, Any]:
        """Every run, newest first, and the latest succeeded one."""
        rows = self._query(
            "SELECT * FROM term_cluster_runs "
            "ORDER BY coalesce(finished_at, started_at) DESC NULLS LAST, run_id"
        )
        names = self._collection_names()
        people = self._people()
        runs = [self._run_summary(row, names, people, user_id) for row in rows]
        succeeded = [r for r in runs if r["status"] == SUCCEEDED]
        latest = max(
            succeeded, key=lambda r: (r["finished_at"] or "", r["run_id"]), default=None
        )
        return {"runs": runs, "latest": latest["run_id"] if latest else None}

    def run(self, run_id: str, user_id: str | None = None) -> dict[str, Any]:
        """One run with its counts, parameters, snapshot and embedding cost."""
        row = self._run_row(run_id)
        summary = self._run_summary(
            row, self._collection_names(), self._people(), user_id
        )
        variants = (_json(row.get("counts")) or {}).get("variants") or {}
        return summary | {
            "parameters": _json(row.get("parameters")) or {},
            "counts": _json(row.get("counts")) or {},
            "embedding": _json(row.get("embedding")) or {},
            "selection_sha256": row.get("selection_sha256"),
            "error": row.get("error"),
            "baseline_skipped": (variants.get(SENTENCES) or {}).get("skipped"),
        }

    # -- clusters -----------------------------------------------------------

    def clusters(self, run_id: str, variant: str = HALVES) -> dict[str, Any]:
        """Every cluster of a variant (level 0) and every tree parent above,
        each with the text of its most central member."""
        self._run_row(run_id)
        rows = self._query(
            f"SELECT {_CLUSTER_COLUMNS} FROM term_clusters "  # nosec B608 - values go through sql.literal
            f"WHERE run_id = {literal(run_id)} AND variant = {literal(_variant(variant))} "
            "ORDER BY level, paper_count DESC, size DESC, node"
        )
        clusters = [_cluster(row) for row in rows]
        first = [c["central_members"][0] for c in clusters if c["central_members"]]
        texts = self._member_texts(run_id, variant, first)
        for c in clusters:
            ids = c["central_members"]
            c["example"] = texts.get(ids[0]) if ids else None
        return {"run_id": run_id, "variant": variant, "clusters": clusters}

    def cluster(self, run_id: str, node: str, variant: str = HALVES) -> dict[str, Any]:
        """One cluster: its members, central members, keywords, kind and
        stability, the papers and chunks behind it, the first page of its
        statements, its relations, the clusters merged with it and the tree
        parents above it.

        A tree parent (level above 0) has the members of its children.
        """
        run = self._run_row(run_id)
        variant = _variant(variant)
        cluster = self._cluster_row(run_id, variant, node)
        everything = {
            c["node"]: c
            for c in (
                _cluster(row)
                for row in self._query(
                    f"SELECT {_CLUSTER_COLUMNS} FROM term_clusters "  # nosec B608
                    f"WHERE run_id = {literal(run_id)} AND variant = {literal(variant)}"
                )
            )
        }
        leaves = _leaves(cluster, everything.values())
        members, member_total = self._members(run_id, variant, leaves)
        central_texts = self._member_texts(run_id, variant, cluster["central_members"])
        papers = self._cluster_papers(run_id, variant, leaves)
        result = cluster | {
            "run_id": run_id,
            "variant": variant,
            "central": [
                {"member_id": m, "text": central_texts.get(m)}
                for m in cluster["central_members"]
            ],
            "members": members,
            "member_total": member_total,
            "member_limit": MEMBER_LIMIT,
            "seeds": _seed_counts(
                self._query(
                    "SELECT seeds_clustered, count(*) AS n FROM term_cluster_members "  # nosec B608
                    f"WHERE run_id = {literal(run_id)} AND variant = {literal(variant)} "
                    f"AND cluster IN {in_list(leaves)} GROUP BY seeds_clustered"
                )
            ),
            "papers": papers,
            "chunk_count": sum(p["chunk_count"] for p in papers),
            "statements": self._statement_page(
                run_id,
                variant,
                self._cluster_source(run_id, variant, leaves),
                set(leaves) if variant == HALVES else set(),
                "",
                STATEMENT_PAGE,
                0,
            ),
            "leaves": leaves,
            "relations": self._cluster_relations(run_id, leaves, everything)
            if variant == HALVES
            else [],
            "merged_with": [
                _brief(c) | {"term_similarity": c["term_similarity"]}
                for c in everything.values()
                if c["level"] == 0
                and cluster["level"] == 0
                and c["term"] == cluster["term"]
                and c["node"] != node
            ],
            "parents": _parents(cluster, everything),
            "children": [_brief(everything[c]) for c in leaves if cluster["level"] > 0],
            "model_id": run.get("model_id"),
            "prompt_id": run.get("prompt_id"),
        }
        return result

    def statements(
        self,
        run_id: str,
        node: str,
        variant: str = HALVES,
        paper_id: str = "",
        limit: int = STATEMENT_PAGE,
        offset: int = 0,
    ) -> dict[str, Any]:
        """A page of the statements behind a cluster, most-cited papers first,
        then in reading order. ``paper_id`` keeps one paper's statements."""
        self._run_row(run_id)
        variant = _variant(variant)
        cluster = self._cluster_row(run_id, variant, node)
        leaves = self._leaf_nodes(run_id, variant, cluster)
        # A sentence cluster is no half cluster, even when the names match.
        here = set(leaves) if variant == HALVES else set()
        return self._statement_page(
            run_id,
            variant,
            self._cluster_source(run_id, variant, leaves),
            here,
            paper_id,
            limit,
            offset,
        )

    @staticmethod
    def _cluster_source(run_id: str, variant: str, leaves: list[str]) -> str:
        return (
            "SELECT DISTINCT unnest(from_json(statement_ids, '[\"VARCHAR\"]')) AS item_id "  # nosec B608
            f"FROM term_cluster_members WHERE run_id = {literal(run_id)} "
            f"AND variant = {literal(variant)} AND cluster IN {in_list(leaves)}"
        )

    def _leaf_nodes(
        self, run_id: str, variant: str, cluster: dict[str, Any]
    ) -> list[str]:
        """The level-0 clusters under a node, read only for a tree parent."""
        if cluster["level"] == 0:
            return [cluster["node"]]
        rows = self._query(
            "SELECT node, level, term FROM term_clusters "  # nosec B608
            f"WHERE run_id = {literal(run_id)} AND variant = {literal(variant)} "
            "AND level = 0"
        )
        return _leaves(cluster, rows)

    # -- members ------------------------------------------------------------

    def member(
        self,
        run_id: str,
        member_id: str,
        variant: str = HALVES,
        limit: int = STATEMENT_PAGE,
        offset: int = 0,
    ) -> dict[str, Any]:
        """One half (or one statement) with the statements that use it."""
        self._run_row(run_id)
        variant = _variant(variant)
        found = self._query(
            "SELECT member_id, text, cluster, probability, as_antecedent, "  # nosec B608
            "as_consequent, statement_count, paper_count, seeds_clustered "
            f"FROM term_cluster_members WHERE run_id = {literal(run_id)} "
            f"AND variant = {literal(variant)} AND member_id = {literal(member_id)}"
        )
        if not found:
            raise TermRunNotFound("That half or statement is not in this run.")
        member = _member(found[0])
        source = (
            "SELECT DISTINCT unnest(from_json(statement_ids, '[\"VARCHAR\"]')) AS item_id "  # nosec B608
            f"FROM term_cluster_members WHERE run_id = {literal(run_id)} "
            f"AND variant = {literal(variant)} AND member_id = {literal(member_id)}"
        )
        # Only a half belongs to a half cluster; a statement of the baseline
        # marks no half as here.
        halves = variant == HALVES
        nodes = {member["cluster"]} if halves and member["cluster"] else set()
        return member | {
            "run_id": run_id,
            "variant": variant,
            "statements": self._statement_page(
                run_id,
                variant,
                source,
                nodes,
                "",
                limit,
                offset,
                member_id=member_id if halves else None,
            ),
        }

    # -- relations ----------------------------------------------------------

    def relations(
        self, run_id: str, min_papers: int = 2, self_loops: bool = False
    ) -> dict[str, Any]:
        """The edges between half clusters with at least ``min_papers``
        papers, strongest first. Self-loops are left out unless asked for."""
        self._run_row(run_id)
        where = [
            f"run_id = {literal(run_id)}",
            f"paper_count >= {int(min_papers)}",
        ]
        if not self_loops:
            where.append("NOT self_loop")
        rows = self._query(
            "SELECT source, target, rank, statement_count, paper_count, self_loop "  # nosec B608
            f"FROM term_cluster_relations WHERE {' AND '.join(where)} ORDER BY rank"
        )
        totals = self._query(
            "SELECT count(*) AS edges, count(*) FILTER (WHERE self_loop) AS self_loops "  # nosec B608
            f"FROM term_cluster_relations WHERE run_id = {literal(run_id)}"
        )
        briefs = self._briefs(run_id, HALVES)
        return {
            "run_id": run_id,
            "min_papers": int(min_papers),
            "self_loops": bool(self_loops),
            "total_edges": int(totals[0]["edges"]) if totals else 0,
            "total_self_loops": int(totals[0]["self_loops"] or 0) if totals else 0,
            "relations": [_relation(row, briefs) for row in rows],
        }

    def relation(
        self,
        run_id: str,
        source: str,
        target: str,
        limit: int = STATEMENT_PAGE,
        offset: int = 0,
    ) -> dict[str, Any]:
        """One edge with a page of its statements."""
        self._run_row(run_id)
        where = (
            f"run_id = {literal(run_id)} AND source = {literal(source)} "
            f"AND target = {literal(target)}"
        )
        found = self._query(
            "SELECT source, target, rank, statement_count, paper_count, self_loop "  # nosec B608
            f"FROM term_cluster_relations WHERE {where}"
        )
        if not found:
            raise TermRunNotFound("These two clusters have no relation in this run.")
        source_sql = (
            "SELECT DISTINCT unnest(from_json(statement_ids, '[\"VARCHAR\"]')) AS item_id "  # nosec B608
            f"FROM term_cluster_relations WHERE {where}"
        )
        return _relation(found[0], self._briefs(run_id, HALVES)) | {
            "run_id": run_id,
            "statements": self._statement_page(
                run_id, HALVES, source_sql, {source, target}, "", limit, offset
            ),
        }

    # -- map, noise, baseline -------------------------------------------------

    def map_points(self, run_id: str, variant: str = HALVES) -> dict[str, Any]:
        """Every member's place on the 2-D map, in columns to keep the answer
        small: ``x``, ``y`` and ``cluster`` (an index into ``nodes``, -1 for
        noise). Noise comes first, so a map drawn in order puts clusters on top.
        """
        self._run_row(run_id)
        variant = _variant(variant)
        rows = self._query(
            f"SELECT round(x, {MAP_DECIMALS}) AS x, round(y, {MAP_DECIMALS}) AS y, "  # nosec B608
            "cluster FROM term_cluster_members "
            f"WHERE run_id = {literal(run_id)} AND variant = {literal(variant)} "
            "AND x IS NOT NULL AND y IS NOT NULL "
            "ORDER BY cluster NULLS FIRST, member_id"
        )
        nodes: list[str] = []
        index: dict[str, int] = {}
        xs: list[float] = []
        ys: list[float] = []
        labels: list[int] = []
        for row in rows:
            name = row["cluster"]
            if name is None:
                labels.append(-1)
            else:
                if name not in index:
                    index[name] = len(nodes)
                    nodes.append(name)
                labels.append(index[name])
            xs.append(float(row["x"]))
            ys.append(float(row["y"]))
        return {
            "run_id": run_id,
            "variant": variant,
            "points": len(xs),
            "nodes": nodes,
            "x": xs,
            "y": ys,
            "cluster": labels,
        }

    def noise(
        self, run_id: str, variant: str = HALVES, limit: int = 40, sample: int = 0
    ) -> dict[str, Any]:
        """A sample of the members no cluster took. The same ``sample`` gives
        the same members; another number gives another sample."""
        self._run_row(run_id)
        variant = _variant(variant)
        where = (
            f"run_id = {literal(run_id)} AND variant = {literal(variant)} "
            "AND cluster IS NULL"
        )
        rows = self._query(
            "SELECT member_id, text, cluster, probability, as_antecedent, "  # nosec B608
            "as_consequent, statement_count, paper_count, seeds_clustered "
            f"FROM term_cluster_members WHERE {where} "
            f"ORDER BY md5(member_id || {literal(str(int(sample)))}), member_id "
            f"LIMIT {int(limit)}"
        )
        total = self._query(
            f"SELECT count(*) AS n FROM term_cluster_members WHERE {where}"  # nosec B608
        )
        return {
            "run_id": run_id,
            "variant": variant,
            "sample": int(sample),
            "total": int(total[0]["n"]) if total else 0,
            "members": [_member(row) for row in rows],
        }

    def baseline(self, run_id: str) -> dict[str, Any]:
        """The whole-statement baseline next to the halves: the counts of both,
        and the sentence clusters with the most papers."""
        row = self._run_row(run_id)
        variants = (_json(row.get("counts")) or {}).get("variants") or {}
        sentences = variants.get(SENTENCES) or {}
        made = bool(sentences) and not sentences.get("skipped")
        top = self.clusters(run_id, SENTENCES)["clusters"] if made else []
        return {
            "run_id": run_id,
            "made": made,
            "skipped": sentences.get("skipped"),
            "without_vector": sentences.get("without_vector"),
            HALVES: variants.get(HALVES) or {},
            SENTENCES: sentences,
            "clusters": [c for c in top if c["level"] == 0][:BASELINE_CLUSTERS],
        }

    # -- for the decisions ---------------------------------------------------

    def half_nodes(self, run_id: str) -> dict[str, dict[str, Any]]:
        """Every half cluster and tree parent of a run, by node, in brief.
        Raises :class:`TermRunNotFound` for an unknown run."""
        self._run_row(run_id)
        return self._briefs(run_id, HALVES)

    def member_texts(self, run_id: str, ids: list[str]) -> dict[str, str]:
        """The text of each half of a run, by member id."""
        return self._member_texts(run_id, HALVES, ids)

    # -- reading --------------------------------------------------------------

    def _query(self, sql: str) -> list[dict[str, Any]]:
        if self._rows is None:
            raise TermRunNotFound("Term clustering is not set up on this deployment.")
        return self._rows.query(sql)

    def _run_row(self, run_id: str) -> dict[str, Any]:
        found = self._query(
            f"SELECT * FROM term_cluster_runs WHERE run_id = {literal(run_id)}"  # nosec B608
        )
        if not found:
            raise TermRunNotFound("That term clustering run does not exist.")
        return dict(found[0])

    def _cluster_row(self, run_id: str, variant: str, node: str) -> dict[str, Any]:
        found = self._query(
            f"SELECT {_CLUSTER_COLUMNS} FROM term_clusters "  # nosec B608
            f"WHERE run_id = {literal(run_id)} AND variant = {literal(variant)} "
            f"AND node = {literal(node)}"
        )
        if not found:
            raise TermRunNotFound("That cluster is not in this run.")
        return _cluster(found[0])

    def _members(
        self, run_id: str, variant: str, leaves: list[str]
    ) -> tuple[list[dict[str, Any]], int]:
        where = (
            f"run_id = {literal(run_id)} AND variant = {literal(variant)} "
            f"AND cluster IN {in_list(leaves)}"
        )
        rows = self._query(
            "SELECT member_id, text, cluster, probability, as_antecedent, "  # nosec B608
            "as_consequent, statement_count, paper_count, seeds_clustered, "
            "count(*) OVER () AS total "
            f"FROM term_cluster_members WHERE {where} "
            "ORDER BY paper_count DESC, statement_count DESC, probability DESC, member_id "
            f"LIMIT {MEMBER_LIMIT}"
        )
        total = int(rows[0]["total"]) if rows else 0
        return [_member(row) for row in rows], total

    def _member_texts(
        self, run_id: str, variant: str, ids: list[str]
    ) -> dict[str, str]:
        if not ids:
            return {}
        rows = self._query(
            "SELECT member_id, text FROM term_cluster_members "  # nosec B608
            f"WHERE run_id = {literal(run_id)} AND variant = {literal(variant)} "
            f"AND member_id IN {in_list(sorted(set(ids)))}"
        )
        return {row["member_id"]: row["text"] for row in rows}

    def _briefs(self, run_id: str, variant: str) -> dict[str, dict[str, Any]]:
        rows = self._query(
            "SELECT node, level, size, paper_count, handle, kind FROM term_clusters "  # nosec B608
            f"WHERE run_id = {literal(run_id)} AND variant = {literal(variant)}"
        )
        return {row["node"]: _brief(row) for row in rows}

    def _cluster_papers(
        self, run_id: str, variant: str, leaves: list[str]
    ) -> list[dict[str, Any]]:
        rows = self._query(
            "WITH s AS (SELECT DISTINCT unnest(from_json(statement_ids, '[\"VARCHAR\"]')) "  # nosec B608
            f"AS item_id FROM term_cluster_members WHERE run_id = {literal(run_id)} "
            f"AND variant = {literal(variant)} AND cluster IN {in_list(leaves)}) "
            "SELECT ei.paper_id, count(DISTINCT ei.item_id) AS statement_count, "
            "count(DISTINCT ei.chunk_id) AS chunk_count "
            "FROM s JOIN extracted_items ei ON ei.item_id = s.item_id "
            "GROUP BY ei.paper_id ORDER BY statement_count DESC, ei.paper_id"
        )
        titles = self._titles([row["paper_id"] for row in rows])
        return [
            {
                "paper_id": row["paper_id"],
                "statement_count": int(row["statement_count"]),
                "chunk_count": int(row["chunk_count"]),
                **titles.get(row["paper_id"], {"title": None, "pmid": None}),
            }
            for row in rows
        ]

    def _cluster_relations(
        self,
        run_id: str,
        leaves: list[str],
        everything: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        names = in_list(leaves)
        rows = self._query(
            "SELECT source, target, rank, statement_count, paper_count, self_loop "  # nosec B608
            f"FROM term_cluster_relations WHERE run_id = {literal(run_id)} "
            f"AND (source IN {names} OR target IN {names}) ORDER BY rank"
        )
        briefs = {name: _brief(c) for name, c in everything.items()}
        return [_relation(row, briefs) for row in rows]

    def _statement_page(
        self,
        run_id: str,
        variant: str,
        source: str,
        nodes: set[str],
        paper_id: str,
        limit: int,
        offset: int,
        member_id: str | None = None,
    ) -> dict[str, Any]:
        """``source`` is SQL giving the ``item_id`` of every statement; the
        page joins them to their items and chunks. ``nodes`` are the clusters
        the page is about: each statement's halves say whether they are in one.
        """
        limit = max(1, min(int(limit), MAX_STATEMENT_PAGE))
        offset = max(0, int(offset))
        paper = f"WHERE ei.paper_id = {literal(paper_id)}" if paper_id else ""
        rows = self._query(
            f"WITH s AS ({source}), found AS ("  # nosec B608
            "SELECT ei.item_id, ei.text, ei.paper_id, ei.chunk_id, ei.seq AS item_seq, "
            "c.seq AS chunk_seq, count(*) OVER (PARTITION BY ei.paper_id) AS in_paper "
            "FROM s JOIN extracted_items ei ON ei.item_id = s.item_id "
            f"LEFT JOIN chunks c ON c.chunk_id = ei.chunk_id {paper}) "
            "SELECT *, count(*) OVER () AS total FROM found "
            "ORDER BY in_paper DESC, paper_id, chunk_seq NULLS LAST, item_seq, item_id "
            f"LIMIT {limit} OFFSET {offset}"
        )
        total = int(rows[0]["total"]) if rows else 0
        if not rows and offset:
            counted = self._query(
                f"WITH s AS ({source}) SELECT count(*) AS n FROM s "  # nosec B608
                "JOIN extracted_items ei ON ei.item_id = s.item_id "
                f"{paper}"
            )
            total = int(counted[0]["n"]) if counted else 0
        statements = [_statement(row) for row in rows]
        self._place_halves(run_id, statements, nodes, member_id)
        titles = self._titles(sorted({s["paper_id"] for s in statements}))
        for s in statements:
            s["paper_title"] = titles.get(s["paper_id"], {}).get("title")
        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "paper_id": paper_id or None,
            "variant": variant,
            "items": statements,
        }

    def _place_halves(
        self,
        run_id: str,
        statements: list[dict[str, Any]],
        nodes: set[str],
        member_id: str | None,
    ) -> None:
        """Split each statement and name the half cluster of each half, so a
        reader sees which end belongs here and where the other end went."""
        ids: list[str] = []
        for s in statements:
            split = split_sentence(s["text"] or "")
            if split is None:
                s["antecedent"] = s["consequent"] = None
                continue
            for side, text in zip(("antecedent", "consequent"), split, strict=True):
                half = term_half_id(normalize_part(text))
                s[side] = {"text": text, "member_id": half}
                ids.append(half)
        if not ids:
            return
        found = self._query(
            "SELECT member_id, cluster FROM term_cluster_members "  # nosec B608
            f"WHERE run_id = {literal(run_id)} AND variant = {literal(HALVES)} "
            f"AND member_id IN {in_list(sorted(set(ids)))}"
        )
        cluster_of = {row["member_id"]: row["cluster"] for row in found}
        briefs = self._briefs(run_id, HALVES) if cluster_of else {}
        for s in statements:
            for side in ("antecedent", "consequent"):
                half = s.get(side)
                if not half:
                    continue
                node = cluster_of.get(half["member_id"])
                half["cluster"] = node
                half["handle"] = briefs.get(node, {}).get("handle") if node else None
                half["here"] = bool(
                    (node is not None and node in nodes)
                    or (member_id is not None and half["member_id"] == member_id)
                )

    def _titles(self, paper_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not paper_ids or self._papers is None:
            return {}
        return self._papers.titles(paper_ids)

    def _collection_names(self) -> dict[str, str]:
        if self._collections is None:
            return {}
        try:
            return {
                c["collection_id"]: c["name"]
                for c in self._collections.collections(include_archived=True)
            }
        except Exception:  # noqa: BLE001 - a name is a nicety; the run still shows
            return {}

    def _people(self) -> dict[str, str]:
        return self._users.names() if self._users is not None else {}

    @staticmethod
    def _run_summary(
        row: dict[str, Any],
        names: dict[str, str],
        people: dict[str, str],
        user_id: str | None,
    ) -> dict[str, Any]:
        counts = _json(row.get("counts")) or {}
        halves = (counts.get("variants") or {}).get(HALVES) or {}
        parameters = _json(row.get("parameters")) or {}
        requested_by = row.get("requested_by")
        return {
            "run_id": row["run_id"],
            "collection_id": row.get("collection_id"),
            "collection_name": names.get(row.get("collection_id") or ""),
            "snapshot_id": row.get("snapshot_id"),
            "model_id": row.get("model_id"),
            "prompt_id": row.get("prompt_id"),
            "chunker_id": row.get("chunker_id"),
            "status": row.get("status"),
            "started_at": _iso(row.get("started_at")),
            "finished_at": _iso(row.get("finished_at")),
            "cost_usd": row.get("cost_usd"),
            "requested_by_name": people.get(requested_by) if requested_by else None,
            "requested_by_you": bool(user_id and requested_by == user_id),
            "min_cluster_size": parameters.get("min_cluster_size"),
            "statements": counts.get("statements"),
            "papers": counts.get("papers"),
            "halves": counts.get("halves"),
            "clusters": halves.get("clusters"),
            "clustered_share": halves.get("clustered_share"),
        }


# -- row shapes -----------------------------------------------------------------


def _variant(variant: str) -> str:
    if variant not in VARIANTS:
        raise TermQueryInvalid(f"variant is one of: {', '.join(VARIANTS)}.")
    return variant


def _json(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


def _iso(value: Any) -> str | None:
    """A stored time as ISO text with its zone. The store gives zone-less text
    in UTC, and a browser reads zone-less text as its own local time."""
    parsed = parse_time(value)
    return parsed.isoformat() if parsed else None


def _number(value: Any) -> float | None:
    return None if value is None else float(value)


def _cluster(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "node": row["node"],
        "level": int(row["level"] or 0),
        "label": row.get("label"),
        "size": int(row["size"] or 0),
        "statement_count": int(row["statement_count"] or 0),
        "paper_count": int(row["paper_count"] or 0),
        "keywords": _json(row.get("keywords")) or [],
        "handle": row.get("handle") or "",
        "central_members": _json(row.get("central_members")) or [],
        "x": _number(row.get("x")),
        "y": _number(row.get("y")),
        "term": row.get("term"),
        "term_similarity": _number(row.get("term_similarity")),
        "parent": row.get("parent"),
        "children": _json(row.get("children")) or [],
        "kind": row.get("kind"),
        "method_share": _number(row.get("method_share")),
        "measurement_share": _number(row.get("measurement_share")),
        "stability": _number(row.get("stability")),
    }


def _brief(cluster: dict[str, Any]) -> dict[str, Any]:
    return {
        "node": cluster["node"],
        "level": int(cluster.get("level") or 0),
        "size": int(cluster.get("size") or 0),
        "paper_count": int(cluster.get("paper_count") or 0),
        "handle": cluster.get("handle") or "",
        "kind": cluster.get("kind"),
    }


def _leaves(cluster: dict[str, Any], clusters: Iterable[dict[str, Any]]) -> list[str]:
    """The level-0 clusters whose members a node holds.

    A tree parent names only the merged terms as its children; the clusters
    merged into a term keep their own name on their members, so they are
    leaves too: every level-0 cluster whose term is a child."""
    if cluster["level"] == 0:
        return [cluster["node"]]
    children = set(cluster["children"])
    leaves = {
        c["node"]
        for c in clusters
        if int(c.get("level") or 0) == 0
        and (c["node"] in children or c.get("term") in children)
    }
    return sorted(leaves, key=node_order)


def node_order(node: str) -> tuple[int, str]:
    """C2 before C10: by the number after the last letter or colon."""
    tail = node.rsplit(":", 1)[-1].lstrip("CL")
    return (int(tail), node) if tail.isdigit() else (1 << 30, node)


def _parents(
    cluster: dict[str, Any], everything: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """The tree parents above a node, nearest first."""
    out: list[dict[str, Any]] = []
    seen = {cluster["node"]}
    parent = cluster.get("parent")
    while parent and parent in everything and parent not in seen:
        seen.add(parent)
        node = everything[parent]
        out.append(_brief(node) | {"children": node["children"]})
        parent = node.get("parent")
    return out


def _member(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "member_id": row["member_id"],
        "text": row.get("text"),
        "cluster": row.get("cluster"),
        "probability": _number(row.get("probability")),
        "as_antecedent": row.get("as_antecedent"),
        "as_consequent": row.get("as_consequent"),
        "statement_count": int(row.get("statement_count") or 0),
        "paper_count": int(row.get("paper_count") or 0),
        "seeds_clustered": row.get("seeds_clustered"),
    }


def _relation(row: dict[str, Any], briefs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    unknown = {"handle": "", "size": 0, "paper_count": 0, "kind": None, "level": 0}
    return {
        "source": row["source"],
        "target": row["target"],
        "rank": int(row["rank"]),
        "statement_count": int(row["statement_count"]),
        "paper_count": int(row["paper_count"]),
        "self_loop": bool(row["self_loop"]),
        "source_cluster": briefs.get(row["source"], unknown | {"node": row["source"]}),
        "target_cluster": briefs.get(row["target"], unknown | {"node": row["target"]}),
    }


def _statement(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "item_id": row["item_id"],
        "text": row.get("text"),
        "paper_id": row.get("paper_id"),
        "chunk_id": row.get("chunk_id"),
        "chunk_seq": row.get("chunk_seq"),
    }


def _seed_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in rows:
        counts[str(row["seeds_clustered"])] += int(row["n"])
    return dict(sorted(counts.items()))

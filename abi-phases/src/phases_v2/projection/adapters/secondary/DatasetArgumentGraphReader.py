"""The datasets of the ARGO graph, as an :class:`ArgumentGraphReader`.

Reads ``claims``, ``arguments``, ``arguers``, ``claim_links`` and
``pair_judgements`` of ``phases_v2`` through one store; pinning that store to
a snapshot pins the whole run, so a link is never read without its claims.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from phases_v2.ports import RowStore
from phases_v2.sql import in_list


def _list(value: Any) -> list:
    if value is None:
        return []
    return json.loads(value) if isinstance(value, str) else list(value)


def _number(value: float) -> str:
    return f"CAST({float(value)!r} AS DOUBLE)"


class DatasetArgumentGraphReader:
    def __init__(self, rows: RowStore):
        self._rows = rows

    def claims(self) -> list[dict[str, Any]]:
        return self._rows.query(
            "SELECT claim_id, source, source_id, paper_id, chunk_id, "
            "extraction_id, model_id, prompt_id, subject_text, "
            "participant_text, target_text, direction, quote, kind, statement "
            "FROM claims "
            "WHERE source <> 'argument' ORDER BY claim_id"
        )

    def arguments(self) -> list[dict[str, Any]]:
        rows = self._rows.query(
            "SELECT argument_id, item_id, extraction_id, chunk_id, paper_id, "
            "model_id, prompt_id, arguer, citation, conclusion, quote, status, "
            "premises, suppositions FROM arguments ORDER BY argument_id"
        )
        for row in rows:
            row["premises"] = _list(row["premises"])
            row["suppositions"] = _list(row["suppositions"])
        return rows

    def arguers(self) -> list[dict[str, Any]]:
        rows = self._rows.query(
            "SELECT claim_id, paper_id, kind, citation, cited_work_id, "
            "cited_work_title, cited_work_year, authors FROM arguers "
            "ORDER BY claim_id"
        )
        for row in rows:
            row["authors"] = _list(row["authors"])
        return rows

    def links(
        self, prompt_ids: Sequence[str], min_match_score: float
    ) -> list[dict[str, Any]]:
        if not prompt_ids:
            return []
        return self._rows.query(
            "SELECT l.link_id, l.judgement_id, l.argo_name, l.direction, "  # nosec B608 - values go through sql.in_list
            "l.match_method, l.match_score, l.model_id, l.prompt_id, "
            "l.claim_a_id, l.claim_b_id, l.paper_a_id, l.paper_b_id, "
            "l.arguer_a, l.arguer_b, l.subject_match, l.target_match "
            "FROM claim_links l JOIN pair_judgements j "
            "ON j.judgement_id = l.judgement_id "
            f"WHERE l.prompt_id IN {in_list(list(prompt_ids))} "
            f"AND l.match_score >= {_number(min_match_score)} "
            "AND j.status = 'succeeded' AND j.link = l.argo_name "
            "ORDER BY l.link_id"
        )

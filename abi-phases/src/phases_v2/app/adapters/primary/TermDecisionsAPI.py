"""HTTP endpoints for expert decisions on term clusters.

Under ``/phases_v2/api/terms``, next to the Terms section's read routes:

- ``POST /terms/runs/{run_id}/clusters/{node}/decisions``: record the
  caller's decision on a half cluster (201). Earlier decisions stay.
- ``GET /terms/runs/{run_id}/clusters/{node}/decisions``: each expert's
  current decision on the cluster, and the history.
- ``GET /terms/runs/{run_id}/decisions``: the current decisions of a run, and
  a summary per cluster for the cluster table.
- ``GET /terms/runs/{run_id}/decisions/export``: the current decisions as
  CSV, one row per decision.

Every route needs a signed-in caller; the expert is the caller. An unknown
run or cluster is a 404, a value to correct a 422, a caller who is no person
a 403, and storage that cannot answer a 503.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Response
from naas_abi_core.apps.api.abi_api_key_auth import require_abi_api_token

from phases_v2.app.adapters.primary.SearchAPI import csv_line
from phases_v2.app.pipeline_management import ManagementUnavailable
from phases_v2.app.term_clusters import TermRunNotFound
from phases_v2.app.term_decisions import CSV_COLUMNS, TermDecisions
from phases_v2.ownership import Actor, NotAllowed
from phases_v2.term_clustering.interfaces import InvalidDecision

logger = logging.getLogger(__name__)


def build_router(decisions: TermDecisions, caller: Callable[..., Any]) -> APIRouter:
    router = APIRouter(prefix="/terms", tags=["phases_v2-terms"])

    @router.post(
        "/runs/{run_id}/clusters/{node}/decisions",
        status_code=201,
        dependencies=[Depends(require_abi_api_token)],
    )
    def save(run_id: str, node: str, body: dict, actor: Actor = Depends(caller)):
        return _call(decisions.save, run_id, node, body, actor)

    @router.get("/runs/{run_id}/clusters/{node}/decisions")
    def cluster(run_id: str, node: str, actor: Actor = Depends(caller)):
        return _call(decisions.cluster, run_id, node, actor)

    @router.get("/runs/{run_id}/decisions")
    def run(run_id: str, actor: Actor = Depends(caller)):
        return _call(decisions.run, run_id, actor)

    @router.get("/runs/{run_id}/decisions/export")
    def export(run_id: str):
        rows = _call(decisions.export_rows, run_id)
        body = b"\xef\xbb\xbf" + csv_line(CSV_COLUMNS)
        body += b"".join(csv_line(row[c] for c in CSV_COLUMNS) for row in rows)
        name = re.sub(r"[^0-9A-Za-z_-]", "", run_id)[:40] or "run"
        return Response(
            body,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": "attachment; "
                f'filename="healthyphases-term-decisions-{name}.csv"',
                "Cache-Control": "private, no-store",
            },
        )

    return router


def _call(operation: Callable[..., Any], *args: Any) -> Any:
    try:
        return operation(*args)
    except TermRunNotFound as missing:
        detail = missing.args[0] if missing.args else "Not found."
        raise HTTPException(status_code=404, detail=str(detail)) from missing
    except InvalidDecision as invalid:
        raise HTTPException(status_code=422, detail=str(invalid)) from invalid
    except NotAllowed as refused:
        raise HTTPException(status_code=403, detail=str(refused)) from refused
    except ManagementUnavailable as unavailable:
        raise HTTPException(status_code=503, detail=str(unavailable)) from unavailable
    except Exception as failure:  # a bad stored value too: logged, not shown
        logger.exception("Term cluster decisions failed")
        raise HTTPException(
            status_code=503,
            detail="Decisions cannot be read or saved now. Please retry.",
        ) from failure

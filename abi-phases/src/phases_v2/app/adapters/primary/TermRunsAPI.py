"""HTTP endpoints to start a term clustering run from the app.

Under ``/phases_v2/api/terms``, next to the Terms section's read routes:

- ``GET /terms/estimate``: what a run would read and cost, the free memory
  and disk, and why a start would be refused now. Writes nothing.
- ``POST /terms/requests``: record a pending request (201), or give the
  existing request or run for the same inputs (200).
- ``GET /terms/requests`` and ``GET /terms/requests/{request_id}``: the
  requests and their status, for Runs.

The API never runs the clustering: a Dagster sensor starts the job for each
pending request. Every route needs a signed-in caller; the requester is the
caller. A refusal is a status with its message: 409 another run is active,
422 a bad field, too few statements or a cost above the limit, 503 too little
free memory or disk.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from naas_abi_core.apps.api.abi_api_key_auth import require_abi_api_token

from phases_v2.app.app_resources import ResourceNotFound
from phases_v2.app.pipeline_management import ManagementUnavailable
from phases_v2.app.term_runs import TermRuns
from phases_v2.ownership import Actor, NotAllowed
from phases_v2.term_clustering.adapters.secondary.ProcHostResources import (
    ResourcesUnreadable,
)
from phases_v2.term_clustering.interfaces import (
    ClusteringBusy,
    CostRefused,
    EstimateBusy,
    NothingToCluster,
    RequestNotFound,
    ResourcesTooLow,
    SelectionError,
)

logger = logging.getLogger(__name__)

#: Lists show the caller's own requests (``mine``) or everyone's (``all``).
OWNER = Query(default="all", pattern="^(mine|all)$")


def build_router(term_runs: TermRuns, caller: Callable[..., Any]) -> APIRouter:
    router = APIRouter(prefix="/terms", tags=["phases_v2-terms"])

    @router.get("/estimate")
    def estimate(
        collection_id: str = Query(min_length=1, max_length=200),
        min_cluster_size: int | None = None,
        model_id: str = Query(default="", max_length=200),
        prompt_id: str = Query(default="", max_length=200),
        chunker_id: str = Query(default="", max_length=200),
        snapshot: int | None = None,
        actor: Actor = Depends(caller),
    ):
        values = {
            "collection_id": collection_id,
            "min_cluster_size": min_cluster_size,
            "model_id": model_id,
            "prompt_id": prompt_id,
            "chunker_id": chunker_id,
            "snapshot": snapshot,
        }
        return _call(term_runs.estimate, values, actor)

    @router.post("/requests", dependencies=[Depends(require_abi_api_token)])
    def submit(body: dict, response: Response, actor: Actor = Depends(caller)):
        answer = _call(term_runs.submit, body, actor)
        response.status_code = 201 if answer["created"] else 200
        return answer

    @router.get("/requests")
    def requests(
        limit: int = Query(default=20, ge=1, le=100),
        owner: str = OWNER,
        actor: Actor = Depends(caller),
    ):
        return {"requests": _call(term_runs.requests, limit, actor, owner)}

    @router.get("/requests/{request_id}")
    def one(request_id: str, actor: Actor = Depends(caller)):
        return _call(term_runs.request, request_id, actor)

    return router


def _call(operation: Callable[..., Any], *args: Any) -> Any:
    try:
        return operation(*args)
    except ClusteringBusy as busy:
        raise HTTPException(status_code=409, detail=str(busy)) from busy
    except (NothingToCluster, CostRefused, SelectionError, ValueError) as invalid:
        raise HTTPException(status_code=422, detail=str(invalid)) from invalid
    except ResourcesTooLow as low:
        raise HTTPException(status_code=503, detail=str(low)) from low
    except (ResourceNotFound, RequestNotFound) as missing:
        detail = missing.args[0] if missing.args else "Not found."
        if isinstance(missing, RequestNotFound):
            detail = f"No term clustering request has the id {detail}."
        raise HTTPException(status_code=404, detail=str(detail)) from missing
    except NotAllowed as refused:
        raise HTTPException(status_code=403, detail=str(refused)) from refused
    except (ManagementUnavailable, ResourcesUnreadable, EstimateBusy) as unavailable:
        raise HTTPException(status_code=503, detail=str(unavailable)) from unavailable
    except Exception as failure:
        logger.exception("Term clustering request failed")
        raise HTTPException(
            status_code=503,
            detail="The estimate could not be made now (the datasets or the "
            "vector store did not answer). Try again in a moment.",
        ) from failure

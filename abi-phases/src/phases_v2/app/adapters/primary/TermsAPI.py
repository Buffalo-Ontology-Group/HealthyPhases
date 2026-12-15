"""HTTP endpoints for the Terms section: term clustering runs, read-only.

Mounted inside the pipeline router (``PipelineAPI.build_router``), so every
route is under ``/phases_v2/api/terms`` and needs a signed-in caller like the
rest of the app. The decisions live in
:class:`~phases_v2.app.term_clusters.TermClusters`; these handlers map requests
to calls and errors to status codes: an unknown run, cluster, half or relation
is a 404, a bad value a 422, and storage that cannot answer a 503.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from phases_v2.app.term_clusters import (
    MAX_STATEMENT_PAGE,
    STATEMENT_PAGE,
    TermClusters,
    TermQueryInvalid,
    TermRunNotFound,
)
from phases_v2.ownership import Actor

#: ``halves`` (the split statements) or ``sentences`` (the baseline).
VARIANT = Query(default="halves", pattern="^(halves|sentences)$")
LIMIT = Query(default=STATEMENT_PAGE, ge=1, le=MAX_STATEMENT_PAGE)
OFFSET = Query(default=0, ge=0)


def build_router(terms: TermClusters, caller: Callable[..., Any]) -> APIRouter:
    router = APIRouter(prefix="/terms", tags=["phases_v2-terms"])

    def call(operation, *args, **kwargs):
        try:
            return operation(*args, **kwargs)
        except TermRunNotFound as missing:
            detail = missing.args[0] if missing.args else "Not found."
            raise HTTPException(status_code=404, detail=str(detail)) from missing
        except TermQueryInvalid as invalid:
            raise HTTPException(status_code=422, detail=str(invalid)) from invalid
        except Exception as failure:  # a bad stored value too: logged, not shown
            logging.getLogger(__name__).exception("Reading term clusters failed")
            raise HTTPException(
                status_code=503,
                detail="Term clusters cannot be read now. Please retry.",
            ) from failure

    @router.get("/runs")
    def runs(actor: Actor = Depends(caller)):
        """Every run, newest first, and ``latest``: the latest succeeded run."""
        return call(terms.runs, actor.user_id)

    @router.get("/runs/{run_id}")
    def run(run_id: str, actor: Actor = Depends(caller)):
        """One run: counts, parameters, snapshot and embedding cost."""
        return call(terms.run, run_id, actor.user_id)

    @router.get("/runs/{run_id}/clusters")
    def clusters(run_id: str, variant: str = VARIANT):
        return call(terms.clusters, run_id, variant)

    @router.get("/runs/{run_id}/clusters/{node}")
    def cluster(run_id: str, node: str, variant: str = VARIANT):
        return call(terms.cluster, run_id, node, variant)

    @router.get("/runs/{run_id}/clusters/{node}/statements")
    def cluster_statements(
        run_id: str,
        node: str,
        variant: str = VARIANT,
        paper_id: str = Query(default="", max_length=200),
        limit: int = LIMIT,
        offset: int = OFFSET,
    ):
        return call(terms.statements, run_id, node, variant, paper_id, limit, offset)

    @router.get("/runs/{run_id}/members/{member_id}")
    def member(
        run_id: str,
        member_id: str,
        variant: str = VARIANT,
        limit: int = LIMIT,
        offset: int = OFFSET,
    ):
        """One half (or statement) with a page of the statements that use it."""
        return call(terms.member, run_id, member_id, variant, limit, offset)

    @router.get("/runs/{run_id}/relations")
    def relations(
        run_id: str,
        min_papers: int = Query(default=2, ge=1, le=1000),
        self_loops: bool = False,
    ):
        return call(terms.relations, run_id, min_papers, self_loops)

    @router.get("/runs/{run_id}/relations/{source}/{target}")
    def relation(
        run_id: str, source: str, target: str, limit: int = LIMIT, offset: int = OFFSET
    ):
        return call(terms.relation, run_id, source, target, limit, offset)

    @router.get("/runs/{run_id}/map")
    def map_points(run_id: str, variant: str = VARIANT):
        return call(terms.map_points, run_id, variant)

    @router.get("/runs/{run_id}/noise")
    def noise(
        run_id: str,
        variant: str = VARIANT,
        limit: int = Query(default=40, ge=1, le=200),
        sample: int = Query(default=0, ge=0, le=1_000_000),
    ):
        return call(terms.noise, run_id, variant, limit, sample)

    @router.get("/runs/{run_id}/baseline")
    def baseline(run_id: str):
        return call(terms.baseline, run_id)

    return router

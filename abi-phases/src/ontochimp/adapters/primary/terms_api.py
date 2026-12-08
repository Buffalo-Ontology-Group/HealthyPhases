"""HTTP API for OntoChimp project terms, under ``/ontochimp/api``.

Every route needs the Nexus session token. Errors are ``{"detail": "..."}``.
"""

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from naas_abi_core import logger
from naas_abi_core.apps.api.abi_api_key_auth import require_abi_api_token

from ontochimp.application.terms import TermsLookup
from ontochimp.domain.errors import (
    InvalidKeyError,
    NotConfiguredError,
    UpstreamError,
    UpstreamRejectedError,
    UpstreamTimeoutError,
)
from ontochimp.domain.models import ProjectTerms

PREFIX = "/ontochimp/api"


def serialize(result: ProjectTerms) -> dict[str, Any]:
    return {
        "project_key": result.project_key,
        "count": result.count,
        "models": list(result.models),
        "terms": [
            {"term": term.term, "found_by": dict(term.found_by)}
            for term in result.terms
        ],
    }


def router(lookup: TermsLookup) -> APIRouter:
    api = APIRouter(
        prefix=PREFIX,
        tags=["ontochimp"],
        dependencies=[Depends(require_abi_api_token)],
    )

    @api.get("/settings")
    def settings() -> dict[str, Any]:
        return lookup.settings()

    # A sync route: FastAPI runs it in a thread, so the OntoChimp call does
    # not block the event loop. The key is checked here, not by FastAPI, so
    # that a bad key gets the same {"detail": "..."} as every other error.
    @api.get("/projects/{project_key}/terms")
    def project_terms(project_key: str) -> dict[str, Any]:
        try:
            return serialize(lookup.project_terms(project_key))
        except InvalidKeyError as exc:
            raise HTTPException(422, str(exc)) from None
        except NotConfiguredError as exc:
            raise HTTPException(409, str(exc)) from None
        except UpstreamRejectedError as exc:
            logger.warning(f"ontochimp: OntoChimp refused a request: {exc.detail}")
            raise HTTPException(422, exc.detail) from None
        except UpstreamTimeoutError as exc:
            logger.warning(f"ontochimp: {exc}")
            raise HTTPException(504, str(exc)) from None
        except UpstreamError as exc:
            logger.warning(f"ontochimp: {exc}")
            raise HTTPException(502, str(exc)) from None

    return api

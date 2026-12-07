"""The PubMed module, as the schedules' :class:`PubmedSearches` port.

This adapter is the only part of the schedules that imports the PubMed module.
The PubMed module imports nothing from Phase v2.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cached_property
from typing import Any

from phases_v2.collection_schedules.interfaces import (
    RefreshIncomplete,
    RefreshResult,
    SavedSearchMissing,
    Source,
    SourceUnavailable,
)
from pubmed.application.pubmed_saved_searches import ACTIVE_REQUESTS
from pubmed.application.pubmed_service import PubmedService
from pubmed.domain.pubmed_errors import AcquisitionError, PublicationNotFound
from pubmed.domain.pubmed_errors import RefreshIncomplete as PubmedRefreshIncomplete


def _result(raw: dict[str, Any]) -> RefreshResult:
    return RefreshResult(
        matches=raw["matches"],
        members_added=raw["members_added"],
        downloads_queued=raw["downloads_queued"],
        waiting_for_retry=raw["waiting_for_retry"],
        in_progress=raw.get("in_progress", 0),
        request_ids=list(raw["request_ids"]),
    )


class PubmedScheduleSearches:
    def __init__(self, publisher: Callable[[], PubmedService]) -> None:
        #: Built on first use: the API starts even when PubMed is not set up.
        self._publisher = publisher

    @cached_property
    def _service(self) -> PubmedService:
        return self._publisher()

    @cached_property
    def _saved(self):
        from pubmed.application.pubmed_saved_searches import PubmedSavedSearches

        return PubmedSavedSearches(self._service)

    def count(self, source: Source) -> int:
        try:
            return int(self._service.count(source.as_dict())["total"])
        except AcquisitionError as failed:
            raise SourceUnavailable(str(failed)) from failed

    def track(self, source: Source) -> str:
        return self._saved.track(source.as_dict())["query_id"]

    def refresh(self, query_id: str) -> RefreshResult:
        try:
            return _result(self._saved.refresh(query_id))
        except PublicationNotFound as missing:
            raise SavedSearchMissing(str(missing)) from missing
        except PubmedRefreshIncomplete as partial:
            raise RefreshIncomplete(str(partial), partial.result) from partial
        except AcquisitionError as failed:
            raise SourceUnavailable(str(failed)) from failed

    def active_downloads(self) -> list[str]:
        return [
            row["request_id"]
            for status in sorted(ACTIVE_REQUESTS)
            for row in self._service.store.rows("run_requests", status=status)
        ]

    def fail_download(self, request_id: str, message: str) -> bool:
        rows = self._service.store.rows("run_requests", request_id=request_id)
        if not rows or rows[0]["status"] not in ACTIVE_REQUESTS:
            return False
        self._service.fail(request_id, message, rows[0].get("run_id") or "")
        after = self._service.store.rows("run_requests", request_id=request_id)
        return (
            bool(after)
            and after[0]["status"] == "failed"
            and after[0]["error"] == message
        )


class UnavailableSearches:
    """PubMed is not set up on this deployment: every use says so."""

    def __init__(self, reason: str) -> None:
        self._reason = reason

    def _refuse(self, *_args: Any) -> Any:
        raise SourceUnavailable(self._reason)

    count = track = refresh = active_downloads = fail_download = _refuse

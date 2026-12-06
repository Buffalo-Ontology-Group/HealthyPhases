"""The Phase v2 app, as the schedules' collection, process and pipeline ports.

Collections keep their own owner rules (:class:`AppResources`), runs keep
their own checks and manifests (:class:`PipelineAppService`): the schedules
use them as they are.
"""

from __future__ import annotations

from typing import Any

from phases_v2.collection_schedules.interfaces import Process, RequestState
from phases_v2.ownership import Actor
from phases_v2.ports import RowStore
from phases_v2.requests.domain import mark_failed
from phases_v2.requests.interfaces import (
    InvalidTransition,
    RequestNotFound,
    RequestStore,
)


class AppCollections:
    """:class:`ScheduleCollections` over :class:`AppResources`."""

    def __init__(self, resources) -> None:
        self._resources = resources

    def changeable(self, collection_id: str, actor: Actor) -> None:
        self._resources.changeable(collection_id, actor)

    def can_change(self, collection_id: str, actor: Actor) -> bool:
        collection = self._resources.collection(collection_id)
        return bool(self._resources.with_owner(collection, actor)["can_change"])

    def check_room(self, collection_id: str) -> None:
        self._resources.check_room(collection_id)

    def add_search(self, collection_id: str, query_id: str, actor: Actor) -> None:
        self._resources.add_members(
            collection_id,
            {"members": [{"pubmed_query": {"query_id": query_id}}]},
            actor,
        )

    def live(self, collection_ids: set[str]) -> set[str]:
        if not collection_ids:
            return set()
        return {
            c["collection_id"] for c in self._resources.collections()
        } & collection_ids


class AppProcessCheck:
    """:class:`ProcessCheck` with the checks a run on a collection gets."""

    def __init__(self, management) -> None:
        self._management = management

    def check(self, collection_id: str, process: Process) -> None:
        self._management.validate_inputs(_inputs(collection_id, process))


class AppPipeline:
    """:class:`Pipeline` over the app service and the run-request store."""

    def __init__(self, service, requests: RequestStore, rows: RowStore) -> None:
        self._service = service
        self._requests = requests
        self._rows = rows

    def papers(self, collection_id: str) -> list[dict[str, Any]]:
        _collection, resolution = self._service.collection_run_scope(collection_id)
        return resolution.manifest()

    def manifest(self, request_id: str) -> list[dict[str, Any]] | None:
        from phases_v2.sources.phases_v2_sources import manifest_for

        return manifest_for(self._rows, request_id)

    def active(self) -> list[str]:
        return [request.request_id for request in self._requests.active()]

    def submit(
        self,
        collection_id: str,
        process: Process,
        requested_by: str | None,
        request_id: str,
    ) -> str:
        inputs = _inputs(collection_id, process)
        inputs.pop("locations")
        return self._service.submit_collection_run(
            **inputs, requested_by=requested_by, request_id=request_id
        ).request_id

    def request(self, request_id: str) -> RequestState | None:
        try:
            request = self._requests.get(request_id)
        except RequestNotFound:
            return None
        return RequestState(
            request.status,
            request.error or "",
            queued_at=request.requested_at,
            process=Process(
                request.chunker_id, tuple(request.prompt_ids), request.model_id
            ),
        )

    def fail(self, request_id: str, message: str) -> bool:
        try:
            mark_failed(self._requests, request_id, message)
        except InvalidTransition:
            # Its run recorded an end meanwhile: that end stands.
            return False
        return True


def _inputs(collection_id: str, process: Process) -> dict[str, Any]:
    return {
        "locations": [],
        "collection_id": collection_id,
        "chunker_id": process.chunker_id,
        "prompt_ids": list(process.prompt_ids),
        "model_id": process.model_id,
    }

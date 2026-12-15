"""Term clustering runs started from the app: the estimate, the start and
the requests, for the Terms and Runs sections.

The decisions are in :mod:`phases_v2.term_clustering.launch`. Here the app
checks the inputs against what it knows (collections, models, prompt
versions, chunkers), names the signed-in member as the requester, and shapes
the answers.

Who may start a run: any signed-in member, on any collection that is not
archived, as for extraction runs (see :mod:`phases_v2.ownership`). The
requester is always the caller, never a field of the request.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import TYPE_CHECKING, Any

from phases_v2.app.app_resources import AppResources
from phases_v2.app.app_users import AppUsers
from phases_v2.app.pipeline_management import ManagementUnavailable
from phases_v2.chunking.chunkers import DECLARED_CHUNKERS
from phases_v2.models.catalog import DECLARED_MODELS
from phases_v2.ownership import (
    EVERYONE,
    NOBODY,
    Actor,
    NotAllowed,
    check_filter,
    creation_refusal,
    requester_view,
)
from phases_v2.ports import RowStore
from phases_v2.sql import literal
from phases_v2.term_clustering.interfaces import (
    CONDITIONAL_PROMPT,
    ClusteringRequest,
    RequestStore,
)

if TYPE_CHECKING:
    from phases_v2.term_clustering.launch import Launcher, Submitted

#: The fields a start or an estimate takes. Anything else is refused, so a
#: ``requested_by`` or a cost limit in the body is never taken in silence.
FIELDS = (
    "collection_id",
    "min_cluster_size",
    "model_id",
    "prompt_id",
    "chunker_id",
    "snapshot",
)
#: The smallest cluster a member can ask for, and the largest.
MIN_CLUSTER_SIZE = (2, 1000)


class TermRuns:
    def __init__(
        self,
        launcher: Launcher | None,
        requests: RequestStore | None,
        rows: RowStore | None,
        resources: AppResources,
        users: AppUsers,
    ):
        self._launcher = launcher
        self._requests = requests
        self._rows = rows
        self._resources = resources
        self._users = users

    # -- the estimate and the start -------------------------------------

    def estimate(self, values: dict[str, Any], actor: Actor = NOBODY) -> dict:
        """What a run would read and cost, and why a start would be refused."""
        preview = self._ready().preview(self.inputs(values, actor))
        data = preview.as_dict()
        data["request"] = (
            self._json(preview.existing, actor) if preview.existing else None
        )
        return data

    def submit(self, values: dict[str, Any], actor: Actor = NOBODY) -> dict:
        """Record a request, or give the existing one for the same run.

        Raises the launcher's refusals (``ClusteringBusy``, ``CostRefused``,
        ``ResourcesTooLow``, ``NothingToCluster``)."""
        if refusal := creation_refusal(actor):
            raise NotAllowed(refusal)
        submitted: Submitted = self._ready().submit(self.inputs(values, actor))
        return {
            "created": submitted.created,
            "run_id": submitted.preview.plan.run_id,
            "run_status": submitted.preview.plan.existing_status,
            "request": self._json(submitted.request, actor)
            if submitted.request
            else None,
            "estimate": submitted.preview.as_dict(),
        }

    def inputs(self, values: dict[str, Any], actor: Actor):
        """The run's inputs from the form, checked; the requester is ``actor``."""
        from phases_v2.term_clustering.factory import run_inputs

        if not isinstance(values, dict):
            raise ValueError("Send the run's fields as a JSON object.")
        unknown = sorted(set(values) - set(FIELDS))
        if unknown:
            raise ValueError(
                f"Unknown field(s): {', '.join(unknown)}. A run takes "
                f"{', '.join(FIELDS)}."
            )
        collection_id = _text(values, "collection_id")
        if not collection_id:
            raise ValueError("Choose the collection to cluster.")
        # Unknown or archived: a 404 with the collection's own message.
        self._resources.collection(collection_id)
        model_id = _text(values, "model_id")
        if model_id and model_id not in {m.model_id for m in DECLARED_MODELS}:
            raise ValueError(f"Unknown model: {model_id}.")
        chunker_id = _text(values, "chunker_id")
        if chunker_id and chunker_id not in {c.chunker_id for c in DECLARED_CHUNKERS}:
            raise ValueError(f"Unknown chunker: {chunker_id}.")
        prompt_id = _text(values, "prompt_id")
        if prompt_id:
            self._check_prompt(prompt_id)
        size = _whole(values, "min_cluster_size")
        if size is not None and not MIN_CLUSTER_SIZE[0] <= size <= MIN_CLUSTER_SIZE[1]:
            raise ValueError(
                f"The smallest cluster size must be from {MIN_CLUSTER_SIZE[0]} "
                f"to {MIN_CLUSTER_SIZE[1]}."
            )
        snapshot = _whole(values, "snapshot")
        if snapshot is not None and snapshot < 0:
            raise ValueError("The snapshot must be 0 or more.")
        return run_inputs(
            collection_id,
            model_id=model_id or None,
            prompt_id=prompt_id or None,
            chunker_id=chunker_id or None,
            min_cluster_size=size,
            snapshot=snapshot,
            requested_by=actor.user_id,
        )

    def _check_prompt(self, prompt_id: str) -> None:
        if self._rows is None:
            raise ManagementUnavailable("Prompt versions cannot be read here.")
        found = self._rows.query(
            f"SELECT name FROM prompts WHERE prompt_id = {literal(prompt_id)}"  # nosec B608 - values go through sql.literal
        )
        if not found:
            raise ValueError(f"Unknown prompt version: {prompt_id}.")
        if found[0]["name"] != CONDITIONAL_PROMPT:
            raise ValueError(
                f"Prompt version {prompt_id} is not a version of "
                f"{CONDITIONAL_PROMPT}: only its 'If X, then Y.' statements "
                "can be clustered."
            )

    def _ready(self) -> Launcher:
        if self._launcher is None:
            raise ManagementUnavailable(
                "Term clustering runs cannot be started on this deployment."
            )
        return self._launcher

    # -- the requests ---------------------------------------------------

    def requests(
        self, limit: int = 20, actor: Actor = NOBODY, owner: str = EVERYONE
    ) -> list[dict[str, Any]]:
        """The latest requests, newest first; ``owner="mine"`` keeps the
        caller's own."""
        store = self._ready_store()
        if check_filter(owner) == EVERYONE:
            found = store.recent(limit)
        else:
            # Filtered in the query, before the limit, as for run requests.
            found = store.recent(limit, requested_by=actor.identities())
        names = self._collection_names()
        people = self._users.names()
        return [self._json(r, actor, names, people) for r in found]

    def request(self, request_id: str, actor: Actor = NOBODY) -> dict[str, Any]:
        """One request; ``RequestNotFound`` when there is none."""
        return self._json(self._ready_store().get(request_id), actor)

    def _ready_store(self) -> RequestStore:
        if self._requests is None:
            raise ManagementUnavailable(
                "Term clustering requests cannot be read on this deployment."
            )
        return self._requests

    def _collection_names(self) -> dict[str, str]:
        return {
            c["collection_id"]: c["name"]
            for c in self._resources.collections(include_archived=True)
        }

    def _json(
        self,
        request: ClusteringRequest,
        actor: Actor,
        names: dict[str, str] | None = None,
        people: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        names = self._collection_names() if names is None else names
        people = self._users.names() if people is None else people
        data = {
            "request_id": request.request_id,
            "status": request.status,
            "collection_id": request.collection_id,
            "collection_name": names.get(request.collection_id),
            "model_id": request.model_id,
            "prompt_id": request.prompt_id,
            "chunker_id": request.chunker_id,
            "min_cluster_size": request.min_cluster_size,
            "max_cost_usd": request.max_cost_usd,
            "snapshot": request.snapshot,
            "planned_run_id": request.planned_run_id,
            # The run to open: the one the job wrote, else the planned one.
            "run_id": request.run_id or request.planned_run_id,
            "estimate": request.estimate,
            "requested_at": _iso(request.requested_at),
            "started_at": _iso(request.started_at),
            "finished_at": _iso(request.finished_at),
            "error": request.error,
        }
        data.update(requester_view(request.requested_by, actor, people))
        return data


def _text(values: dict[str, Any], name: str) -> str:
    value = values.get(name)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be text.")
    return value.strip()


def _whole(values: dict[str, Any], name: str) -> int | None:
    value = values.get(name)
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a whole number.")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and re.fullmatch(r"-?[0-9]+", value.strip()):
        return int(value.strip())
    raise ValueError(f"{name} must be a whole number.")


def _iso(value: Any) -> Any:
    return value.isoformat() if isinstance(value, datetime) else value

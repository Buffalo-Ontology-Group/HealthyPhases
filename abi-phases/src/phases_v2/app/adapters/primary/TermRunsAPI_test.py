"""Starting a term clustering run through the HTTP API, on real datasets.

Ada and Bea sign in to Nexus (faked here). The plan is a fake, so no Qdrant
and no provider is needed; the launcher, the request dataset and the checks
are the real ones. Each refusal is a status with a message for the member.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from naas_abi_core.apps.api import abi_api_key_auth
from naas_abi_core.services.dataset.adapters.secondary.DatasetSecondaryAdapterDuckLake import (
    DatasetSecondaryAdapterDuckLake,
)
from naas_abi_core.services.dataset.DatasetService import DatasetService

from phases_v2.app.adapters.primary.PipelineAPI import PREFIX, register
from phases_v2.app.app_resources_test import PdfOnly, Storage
from phases_v2.app.service import PipelineAppService
from phases_v2.datasets.row_store import DatasetRowStore
from phases_v2.datasets.store import ensure_datasets
from phases_v2.ownership import Actor
from phases_v2.paper_collections.adapters.secondary.StoredMemberSources import (
    StoredMemberSources,
)
from phases_v2.requests.fakes import FakeRequestStore as FakeRunRequests
from phases_v2.sources.adapters.secondary.phases_v2_pubmed_catalog import PubmedCatalog
from phases_v2.term_clustering.adapters.secondary.DatasetRequestStore import (
    DatasetRequestStore,
)
from phases_v2.term_clustering.adapters.secondary.DatasetResultStore import (
    DatasetResultStore,
)
from phases_v2.term_clustering.domain import Plan
from phases_v2.term_clustering.fakes import FakeHostResources
from phases_v2.term_clustering.interfaces import Estimate, RunInputs
from phases_v2.term_clustering.launch import Launcher

API_KEY = "test-pipeline-key"
ADA = Actor.user("user-ada", "Ada Example", "ada@example.org")
BEA = Actor.user("user-bea", "Bea Example", "bea@example.org")
SESSIONS = {"ada-session": ADA, "bea-session": BEA}
COND = "conditional_statement_test1"
CLAIMS = "claims_test1"
URL = f"{PREFIX}/terms"


class Planner:
    """A plan from the inputs: one run id per collection and cluster size."""

    def __init__(self) -> None:
        self.statements = 100
        self.usd = 0.11
        self.error: Exception | None = None
        self.calls: list[RunInputs] = []

    def __call__(self, inputs: RunInputs) -> Plan:
        self.calls.append(inputs)
        if self.error:
            raise self.error
        size = inputs.parameters.min_cluster_size
        return Plan(
            run_id=f"terms_{inputs.collection_id[:8]}_{size}",
            snapshot=inputs.snapshot or 41,
            collection_papers=3,
            ingested_papers=3,
            statements=self.statements,
            unparsed=0,
            papers=3,
            chunks=9,
            halves=self.statements * 2,
            estimate=Estimate(200, 20, 180, 900_000, self.usd, 20.0),
            existing_status=None,
            sentences_with_vector=self.statements,
        )


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("ABI_API_KEY", API_KEY)
    monkeypatch.setattr(
        abi_api_key_auth,
        "_EXTRA_APP_HTML_TOKEN_VALIDATORS",
        [lambda token, _request: token in SESSIONS],
    )

    async def identify(token):
        return SESSIONS.get(token)

    dataset = DatasetService(
        adapter=DatasetSecondaryAdapterDuckLake(
            catalog=f"sqlite:{tmp_path / 'catalog.sqlite'}",
            data_path=str(tmp_path / "warehouse") + "/",
        )
    )
    ensure_datasets(dataset)
    rows = DatasetRowStore(dataset)
    rows.write_rows(
        "prompts",
        [
            {"prompt_id": COND, "name": "conditional_statement"},
            {"prompt_id": CLAIMS, "name": "claims"},
        ],
    )
    storage = Storage()
    storage.put_object("phases_v2/papers", "a.pdf", b"%PDF-1.7 a paper")
    planner = Planner()
    requests = DatasetRequestStore(rows)
    runs = DatasetResultStore(rows, dataset)
    host = FakeHostResources()
    clock = SimpleNamespace(now=datetime.now(UTC))
    launcher = Launcher(planner, requests, runs, host, now=lambda: clock.now)
    pubmed = PubmedCatalog(dataset)
    service = PipelineAppService(
        FakeRunRequests(),
        object_storage=storage,
        rows=rows,
        pubmed_catalog=pubmed,
        collection_sources=StoredMemberSources(rows, storage, pubmed),
        renderer=PdfOnly(),
        term_launcher=launcher,
        term_requests=requests,
    )
    app = FastAPI()
    register(app, service, identify=identify)

    def client(token=None):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        return TestClient(app, headers=headers)

    ada = client("ada-session")
    created = ada.post(
        f"{PREFIX}/collections",
        json={"name": "Cats", "members": [{"folder": {"prefix": "phases_v2/papers"}}]},
    )
    assert created.status_code == 201, created.text
    return SimpleNamespace(
        service=service,
        rows=rows,
        planner=planner,
        requests=requests,
        runs=runs,
        host=host,
        clock=clock,
        collection=created.json()["collection_id"],
        ada=ada,
        bea=client("bea-session"),
        anonymous=client(),
        app=app,
    )


def body(env, **changes):
    return {"collection_id": env.collection, "min_cluster_size": 30} | changes


def answer(response, status):
    assert response.status_code == status, response.text
    return response.json()


def detail(response, status):
    return answer(response, status)["detail"]


# -- the estimate -------------------------------------------------------------


def test_the_estimate_gives_the_counts_and_the_cost_and_records_nothing(env):
    data = answer(env.ada.get(f"{URL}/estimate", params=body(env)), 200)

    assert data["statements"] == 100 and data["halves"] == 200
    assert data["halves_to_embed"] == 180 and data["usd"] == 0.11
    assert data["snapshot"] == 41 and data["min_cluster_size"] == 30
    assert data["refusal"] is None and data["request"] is None
    assert data["memory_free"] == env.host.memory and data["memory_needed"] > 0
    assert env.requests.recent() == []
    # The defaults: the coverage model and the current conditional prompt.
    inputs = env.planner.calls[-1]
    assert inputs.model_id == "openai/gpt-4.1-mini"
    assert inputs.prompt_id.startswith("conditional_statement_")


def test_every_route_needs_a_signed_in_member(env):
    assert env.anonymous.get(f"{URL}/estimate", params=body(env)).status_code == 401
    assert env.anonymous.post(f"{URL}/requests", json=body(env)).status_code == 401
    assert env.anonymous.get(f"{URL}/requests").status_code == 401


# -- the start ------------------------------------------------------------------


def test_a_start_records_a_request_with_the_signed_in_member(env):
    data = answer(env.ada.post(f"{URL}/requests", json=body(env)), 201)

    assert data["created"] is True
    request = data["request"]
    assert request["status"] == "pending" and request["collection_name"] == "Cats"
    assert request["requested_by_you"] is True
    assert request["requested_by_name"] == "Ada Example"
    stored = env.requests.get(request["request_id"])
    assert stored.requested_by == "user-ada"
    assert stored.snapshot == 41 and stored.min_cluster_size == 30
    assert stored.estimate["usd"] == 0.11


def test_the_start_reads_at_the_snapshot_of_the_estimate(env):
    snapshot = answer(env.ada.get(f"{URL}/estimate", params=body(env)), 200)["snapshot"]

    answer(env.ada.post(f"{URL}/requests", json=body(env, snapshot=snapshot)), 201)

    assert env.planner.calls[-1].snapshot == snapshot


def test_the_requester_cannot_be_given_in_the_body(env):
    message = detail(
        env.ada.post(f"{URL}/requests", json=body(env, requested_by="user-bea")), 422
    )

    assert "Unknown field(s): requested_by" in message
    assert env.requests.recent() == []


def test_a_repeated_start_shows_the_existing_request(env):
    first = answer(env.ada.post(f"{URL}/requests", json=body(env)), 201)

    again = answer(env.bea.post(f"{URL}/requests", json=body(env)), 200)

    assert again["created"] is False
    assert again["request"]["request_id"] == first["request"]["request_id"]
    assert again["request"]["requested_by_you"] is False
    assert len(env.requests.recent()) == 1
    estimate = answer(env.bea.get(f"{URL}/estimate", params=body(env)), 200)
    assert estimate["request"]["request_id"] == first["request"]["request_id"]
    assert estimate["refusal"] is None


def test_a_start_of_a_done_run_shows_the_run(env):
    first = answer(env.ada.post(f"{URL}/requests", json=body(env)), 201)
    run_id = first["run_id"]
    env.runs.write_run({"run_id": run_id, "status": "succeeded"})

    again = answer(env.bea.post(f"{URL}/requests", json=body(env)), 200)

    assert again["created"] is False and again["run_status"] == "succeeded"
    assert again["request"]["request_id"] == first["request"]["request_id"]
    assert len(env.requests.recent()) == 1


# -- the refusals ------------------------------------------------------------------


def test_another_active_run_is_a_409(env):
    answer(env.ada.post(f"{URL}/requests", json=body(env)), 201)

    message = detail(
        env.bea.post(f"{URL}/requests", json=body(env, min_cluster_size=60)), 409
    )

    assert "Another term clustering run is pending since" in message
    assert "one at a time" in message
    assert len(env.requests.recent()) == 1


def test_a_run_started_by_hand_is_a_409_too(env):
    env.runs.write_run(
        {
            "run_id": "terms_by_hand",
            "status": "running",
            "started_at": env.clock.now - timedelta(minutes=5),
        }
    )

    message = detail(env.ada.post(f"{URL}/requests", json=body(env)), 409)

    assert "started outside the app" in message


def test_an_estimate_above_the_limit_is_a_422(env):
    env.planner.usd = 25.0

    estimate = answer(env.ada.get(f"{URL}/estimate", params=body(env)), 200)
    message = detail(env.ada.post(f"{URL}/requests", json=body(env)), 422)

    assert estimate["refused_for"] == "cost" and estimate["refusal"] == message
    assert "USD 25.00, above the limit of USD 20.00" in message
    assert env.requests.recent() == []


@pytest.mark.parametrize(
    ("free", "words"),
    [({"memory": 10**9}, "free memory"), ({"disk": 10**8}, "free disk")],
)
def test_too_little_memory_or_disk_is_a_503(env, free, words):
    for name, value in free.items():
        setattr(env.host, name, value)

    message = detail(env.ada.post(f"{URL}/requests", json=body(env)), 503)

    assert "too little room for this run now" in message and words in message
    assert env.requests.recent() == []


def test_a_collection_without_statements_is_a_422(env):
    env.planner.statements = 0

    message = detail(env.ada.post(f"{URL}/requests", json=body(env)), 422)

    assert "no statements in the 'If X, then Y.' form" in message


# -- the inputs ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "status", "words"),
    [
        ({"collection_id": ""}, 422, "Choose the collection"),
        ({"collection_id": "nope"}, 404, "Collection not found"),
        ({"model_id": "acme/model"}, 422, "Unknown model: acme/model"),
        ({"chunker_id": "nope"}, 422, "Unknown chunker: nope"),
        ({"prompt_id": "nope"}, 422, "Unknown prompt version: nope"),
        ({"prompt_id": CLAIMS}, 422, "is not a version of conditional_statement"),
        ({"min_cluster_size": 1}, 422, "from 2 to 1000"),
        ({"min_cluster_size": 1001}, 422, "from 2 to 1000"),
        ({"min_cluster_size": "forty"}, 422, "whole number"),
        ({"min_cluster_size": True}, 422, "whole number"),
        ({"min_cluster_size": "--5"}, 422, "whole number"),
        ({"min_cluster_size": "\u00b2"}, 422, "whole number"),
        ({"min_cluster_size": "4\u0662"}, 422, "whole number"),
        ({"snapshot": -1}, 422, "0 or more"),
        ({"max_cost_usd": 100}, 422, "Unknown field(s): max_cost_usd"),
    ],
)
def test_bad_inputs_are_refused_with_a_clear_message(env, changes, status, words):
    message = detail(env.ada.post(f"{URL}/requests", json=body(env, **changes)), status)

    assert words in message
    assert env.requests.recent() == []


def test_a_known_conditional_prompt_version_is_taken(env):
    answer(env.ada.post(f"{URL}/requests", json=body(env, prompt_id=COND)), 201)

    assert env.planner.calls[-1].prompt_id == COND


def test_an_archived_collection_cannot_be_clustered(env):
    answer(env.ada.delete(f"{PREFIX}/collections/{env.collection}"), 200)

    message = detail(env.ada.get(f"{URL}/estimate", params=body(env)), 404)

    assert "archived" in message


def test_a_plan_that_fails_is_a_503_with_a_plain_message(env):
    env.planner.error = ConnectionError("qdrant:6333 refused")

    message = detail(env.ada.get(f"{URL}/estimate", params=body(env)), 503)

    assert "could not be made now" in message and "qdrant" not in message


def test_without_a_launcher_the_routes_say_so(env):
    service = env.service
    service.term_runs._launcher = None
    service.term_runs._requests = None

    assert "cannot be started" in detail(
        env.ada.get(f"{URL}/estimate", params=body(env)), 503
    )
    assert "cannot be read" in detail(env.ada.get(f"{URL}/requests"), 503)


# -- the requests ----------------------------------------------------------------------


def test_the_requests_are_listed_and_followed(env):
    mine = answer(env.ada.post(f"{URL}/requests", json=body(env)), 201)["request"]

    listed = answer(env.bea.get(f"{URL}/requests"), 200)["requests"]
    own = answer(env.bea.get(f"{URL}/requests", params={"owner": "mine"}), 200)

    assert [r["request_id"] for r in listed] == [mine["request_id"]]
    assert listed[0]["requested_by_name"] == "Ada Example"
    assert own["requests"] == []
    one = answer(env.bea.get(f"{URL}/requests/{mine['request_id']}"), 200)
    assert one["status"] == "pending" and one["run_id"] == mine["planned_run_id"]


def test_mine_is_the_member_s_latest_not_theirs_among_everyone_s_latest(env):
    mine = answer(env.ada.post(f"{URL}/requests", json=body(env)), 201)["request"]
    # Bea starts more runs after Ada's than the list holds.
    for size in (50, 60, 70):
        stored = env.requests.get(mine["request_id"])
        env.requests.save(
            replace(
                stored,
                request_id=f"bea-{size}",
                min_cluster_size=size,
                requested_by=BEA.user_id,
                requested_at=env.clock.now + timedelta(minutes=size),
            )
        )

    everyone = answer(env.ada.get(f"{URL}/requests", params={"limit": 2}), 200)
    own = answer(
        env.ada.get(f"{URL}/requests", params={"limit": 2, "owner": "mine"}), 200
    )

    assert [r["request_id"] for r in everyone["requests"]] == ["bea-70", "bea-60"]
    assert [r["request_id"] for r in own["requests"]] == [mine["request_id"]]
    assert own["requests"][0]["requested_by_you"] is True


def test_an_unknown_request_is_a_404(env):
    message = detail(env.ada.get(f"{URL}/requests/nope"), 404)

    assert "No term clustering request has the id nope" in message


def test_a_stale_request_does_not_block_a_new_start(env):
    first = answer(env.ada.post(f"{URL}/requests", json=body(env)), 201)
    stored = env.requests.get(first["request"]["request_id"])
    env.requests.save(
        replace(
            stored,
            status="running",
            started_at=env.clock.now - timedelta(hours=3),
        )
    )

    again = answer(
        env.ada.post(f"{URL}/requests", json=body(env, min_cluster_size=60)), 201
    )

    assert again["created"] is True

"""Collection schedules on real datasets: the HTTP API, then whole runs.

Ada owns a collection and Bea reads it. PubMed is the real publisher on the
same dataset service, with a fake NCBI. The run cycle uses its real adapters,
except the Dagster run monitor and the disk, which the cycle tests cover.
"""

from __future__ import annotations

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
from phases_v2.chunking.chunkers import WINDOW_512_128
from phases_v2.collection_schedules.adapters.secondary.AppSchedulePorts import (
    AppCollections,
    AppPipeline,
)
from phases_v2.collection_schedules.adapters.secondary.DatasetScheduleStore import (
    DatasetScheduleStore,
)
from phases_v2.collection_schedules.adapters.secondary.PubmedScheduleSearches import (
    PubmedScheduleSearches,
)
from phases_v2.collection_schedules.cycle import ScheduleCycle, planned_request_id
from phases_v2.collection_schedules.fakes import Clock, FakeDisk, FakeMonitor
from phases_v2.collection_schedules.interfaces import Process
from phases_v2.datasets.row_store import DatasetRowStore
from phases_v2.datasets.store import ensure_datasets
from phases_v2.models.catalog import DECLARED_MODELS
from phases_v2.ownership import Actor
from phases_v2.paper_collections.adapters.secondary.StoredMemberSources import (
    StoredMemberSources,
)
from phases_v2.prompts.templates import declared_prompts
from phases_v2.requests.adapters.secondary.DatasetRequestStore import (
    DatasetRequestStore,
)
from phases_v2.requests.domain import finish, start
from phases_v2.sources.adapters.secondary.phases_v2_pubmed_catalog import PubmedCatalog
from pubmed.adapters.secondary.pubmed_dataset_store import PubmedDatasetStore
from pubmed.application.pubmed_service import PubmedService
from pubmed.domain.pubmed_errors import AcquisitionError
from pubmed.tests.pubmed_backfills_test import RangeSource

API_KEY = "test-pipeline-key"
ADA = Actor.user("user-ada", "Ada Example", "ada@example.org")
BEA = Actor.user("user-bea", "Bea Example", "bea@example.org")
SESSIONS = {"ada-session": ADA, "bea-session": BEA}


class Ncbi(RangeSource):
    """PMC matches 1..count, each with a PDF; ``down`` fails every call."""

    def __init__(self, count=3):
        super().__init__(count)
        self.down = False

    def count(self, parameters):
        if self.down:
            raise AcquisitionError("NCBI request failed after three attempts")
        return len(self.ids)

    def search_ids(self, parameters, lower=None, upper=None, limit=200):
        if self.down:
            raise AcquisitionError("NCBI request failed after three attempts")
        return super().search_ids(parameters, lower, upper, limit)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("ABI_API_KEY", API_KEY)
    monkeypatch.setattr(
        abi_api_key_auth,
        "_EXTRA_APP_HTML_TOKEN_VALIDATORS",
        [lambda token, _request: token in SESSIONS],
    )
    dataset = DatasetService(
        adapter=DatasetSecondaryAdapterDuckLake(
            catalog=f"sqlite:{tmp_path / 'catalog.sqlite'}",
            data_path=str(tmp_path / "warehouse") + "/",
        )
    )
    PubmedDatasetStore(dataset).ensure()
    ensure_datasets(dataset)
    rows = DatasetRowStore(dataset)
    storage = Storage()
    ncbi = Ncbi()
    publisher = PubmedService(PubmedDatasetStore(dataset), ncbi, storage)
    clock = Clock()
    searches = PubmedScheduleSearches(lambda: publisher)
    searches._saved.clock = clock

    async def identify(token):
        return SESSIONS.get(token)

    requests = DatasetRequestStore(rows)
    pubmed = PubmedCatalog(dataset)
    service = PipelineAppService(
        requests,
        object_storage=storage,
        rows=rows,
        pubmed_catalog=pubmed,
        collection_sources=StoredMemberSources(rows, storage, pubmed),
        renderer=PdfOnly(),
        schedule_searches=searches,
    )
    service.schedules._schedules._clock = clock
    app = FastAPI()
    register(app, service, identify=identify)
    cycle = ScheduleCycle(
        DatasetScheduleStore(rows),
        searches,
        AppCollections(service.resources),
        AppPipeline(service, requests, rows),
        FakeMonitor(),
        FakeDisk(),
        clock=clock,
    )

    def client(token):
        return TestClient(app, headers={"Authorization": f"Bearer {token}"})

    ada = client("ada-session")
    collection = ada.post(f"{PREFIX}/collections", json={"name": "Solitude"})
    assert collection.status_code == 201, collection.text
    return SimpleNamespace(
        ada=ada,
        bea=client("bea-session"),
        anonymous=TestClient(app),
        service=service,
        rows=rows,
        requests=requests,
        publisher=publisher,
        ncbi=ncbi,
        clock=clock,
        cycle=cycle,
        collection_id=collection.json()["collection_id"],
    )


def process():
    return {
        "chunker_id": WINDOW_512_128.chunker_id,
        "prompt_ids": [p.prompt_id for p in declared_prompts()[:2]],
        "model_id": DECLARED_MODELS[0].model_id,
    }


def url(env, *parts):
    return "/".join([f"{PREFIX}/collections/{env.collection_id}/schedules", *parts])


def ok(response, status=200):
    assert response.status_code == status, response.text
    return response.json()


def add(env, client=None, **body):
    payload = {
        "source": {"query": "solitude"},
        "process": process(),
        "interval_hours": 24,
        **body,
    }
    return ok((client or env.ada).post(url(env), json=payload), 201)


# -- the API ------------------------------------------------------------------


def test_the_owner_counts_then_adds_a_schedule_that_others_read(env):
    counted = ok(env.ada.post(url(env, "count"), json={"query": "solitude"}))
    assert counted["total"] == 3 and counted["large"] is False

    created = add(env)

    assert created["status"] == "idle"
    assert created["owned_by_you"] is True
    assert created["process"] == process()
    members = ok(env.ada.get(f"{PREFIX}/collections/{env.collection_id}"))["members"]
    assert [(m["kind"], m["query_id"]) for m in members] == [
        ("pubmed_query", created["query_id"])
    ]
    seen = ok(env.bea.get(url(env)))["schedules"]
    assert [s["schedule_id"] for s in seen] == [created["schedule_id"]]
    assert seen[0]["can_change"] is False
    assert seen[0]["owner_name"] == "Ada Example"
    assert seen[0]["next_run_at"] == created["created_at"]


def test_others_cannot_count_add_change_or_delete(env):
    created = add(env)
    body = {"source": {"query": "x"}, "process": process(), "interval_hours": 24}

    for response in (
        env.bea.post(url(env, "count"), json={"query": "solitude"}),
        env.bea.post(url(env), json=body),
        env.bea.patch(url(env, created["schedule_id"]), json={"enabled": False}),
        env.bea.delete(url(env, created["schedule_id"])),
    ):
        assert response.status_code == 403, response.text
    assert env.anonymous.get(url(env)).status_code == 401


def test_above_1000_matches_the_api_asks_to_accept_the_warning(env):
    env.ncbi.ids = [str(i) for i in range(1, 1202)]

    refused = env.ada.post(
        url(env),
        json={
            "source": {"query": "solitude"},
            "process": process(),
            "interval_hours": 24,
        },
    )

    assert refused.status_code == 409
    assert refused.json()["detail"]["matches"] == 1201
    assert "1,201" in refused.json()["detail"]["message"]
    assert ok(env.ada.get(url(env)))["schedules"] == []
    assert add(env, accept_large=True)["source"]["query"] == "solitude"


def test_invalid_schedules_are_refused_with_the_reason(env):
    for body, words in [
        ({"process": {**process(), "model_id": "nope/nope"}}, "model_id"),
        ({"process": {**process(), "chunker_id": "nope"}}, "chunker_id"),
        ({"process": {**process(), "prompt_ids": []}}, "prompt_ids"),
        ({"interval_hours": 12}, "every 24 hours"),
        ({"source": {"query": " "}}, "query"),
    ]:
        payload = {
            "source": {"query": "solitude"},
            "process": process(),
            "interval_hours": 24,
            **body,
        }
        response = env.ada.post(url(env), json=payload)
        assert response.status_code == 422, response.text
        assert words in response.json()["detail"], response.text
    assert ok(env.ada.get(url(env)))["schedules"] == []


def test_a_full_collection_refuses_a_schedule_before_any_write(env, monkeypatch):
    monkeypatch.setattr("phases_v2.app.app_resources.MAX_MEMBERS", 1)
    add(env)
    saved = len(env.publisher.store.rows("queries"))

    response = env.ada.post(
        url(env),
        json={
            "source": {"query": "loneliness"},
            "process": process(),
            "interval_hours": 24,
        },
    )

    assert response.status_code == 422, response.text
    assert "at most 1 members" in response.json()["detail"]
    assert len(env.publisher.store.rows("queries")) == saved
    assert len(ok(env.ada.get(url(env)))["schedules"]) == 1


def test_pubmed_not_available_is_a_502_with_the_reason(env):
    env.ncbi.down = True
    response = env.ada.post(url(env, "count"), json={"query": "solitude"})
    assert response.status_code == 502
    assert "three attempts" in response.json()["detail"]


def test_the_owner_edits_the_process_frequency_and_enabled_but_not_the_source(env):
    created = add(env)
    env.clock.advance(hours=1)
    newer = {**process(), "prompt_ids": [declared_prompts()[2].prompt_id]}

    changed = ok(
        env.ada.patch(
            url(env, created["schedule_id"]),
            json={"process": newer, "interval_hours": 168, "enabled": False},
        )
    )

    assert changed["process"] == newer
    assert changed["interval_hours"] == 168
    assert changed["enabled"] is False
    assert changed["process_changed_at"] > created["process_changed_at"]
    moved = env.ada.patch(
        url(env, created["schedule_id"]), json={"source": {"query": "loneliness"}}
    )
    assert moved.status_code == 422
    assert "Delete the schedule" in moved.json()["detail"]


def test_delete_keeps_the_member_and_an_archive_hides_the_schedules(env):
    created = add(env)

    ok(env.ada.delete(url(env, created["schedule_id"])))

    assert ok(env.ada.get(url(env)))["schedules"] == []
    assert env.ada.delete(url(env, created["schedule_id"])).status_code == 404
    detail = ok(env.ada.get(f"{PREFIX}/collections/{env.collection_id}"))
    assert [m["query_id"] for m in detail["members"]] == [created["query_id"]]

    add(env)
    ok(env.ada.delete(f"{PREFIX}/collections/{env.collection_id}"))
    assert env.ada.get(url(env)).status_code == 404
    assert env.cycle.tick() == []


# -- whole runs, on the real adapters ------------------------------------------


def run_downloads(env):
    for request in env.publisher.store.rows("run_requests", status="pending"):
        env.publisher.execute(request["request_id"], "run-" + request["request_id"])


def state_of(env, schedule_id):
    return DatasetScheduleStore(env.rows).state(schedule_id)


def one_run(env, schedule_id):
    """The sensor and the refresh job, until the run rests or waits for Phase v2."""
    launches = env.cycle.tick()
    assert [launch.schedule_id for launch in launches] == [schedule_id]
    env.cycle.refresh(schedule_id, launches[0].cycle_id)
    run_downloads(env)
    env.cycle.tick()
    return state_of(env, schedule_id)


def end_request(env, request_id):
    start(env.requests, request_id, run_id="dagster-run")
    finish(env.requests, request_id)
    env.cycle.tick()


def test_runs_add_new_papers_and_run_phase_v2_only_for_new_work(env):
    schedule_id = add(env)["schedule_id"]

    first = one_run(env, schedule_id)

    assert (first.matches, first.members_added, first.downloads_queued) == (3, 3, 3)
    assert first.status == "running"
    request = env.requests.get(first.request_id)
    assert request.requested_by == "user-ada"
    assert request.prompt_ids == process()["prompt_ids"]
    assert (
        len(
            AppPipeline(env.service, env.requests, env.rows).manifest(
                request.request_id
            )
        )
        == 3
    )
    end_request(env, first.request_id)
    assert state_of(env, schedule_id).status == "succeeded"

    # The next day PubMed has nothing new: no download, and no Phase v2 run.
    env.clock.advance(hours=24)
    second = one_run(env, schedule_id)
    assert (second.members_added, second.downloads_queued) == (0, 0)
    assert second.status == "no_new_work"
    assert len(env.requests.recent()) == 1

    # A new PMC paper: it is downloaded, and the run covers the collection.
    env.ncbi.ids.append("4")
    env.clock.advance(hours=24)
    third = one_run(env, schedule_id)
    assert (third.members_added, third.downloads_queued) == (1, 1)
    assert third.status == "running"
    assert third.work_reason == "1 new paper in the collection."
    manifest = AppPipeline(env.service, env.requests, env.rows).manifest(
        third.request_id
    )
    assert len(manifest) == 4

    # The runs refreshed one saved search, and made no other.
    assert len(env.publisher.store.rows("queries")) == 1


def test_the_scheduled_request_has_the_id_of_its_run_and_can_be_found(env):
    schedule_id = add(env)["schedule_id"]
    first = one_run(env, schedule_id)
    pipeline = AppPipeline(env.service, env.requests, env.rows)

    assert first.request_id == planned_request_id(first.cycle_id)
    found = pipeline.request(first.request_id)
    assert found.status == "pending"
    assert found.queued_at is not None
    assert found.process == Process(
        WINDOW_512_128.chunker_id,
        tuple(process()["prompt_ids"]),
        DECLARED_MODELS[0].model_id,
    )
    assert pipeline.request("no-such-request") is None


def test_a_paper_with_no_pdf_is_not_sent_again_before_30_days(env):
    env.ncbi.fail.add("PMC2")
    schedule_id = add(env)["schedule_id"]
    first = one_run(env, schedule_id)
    assert first.downloads_queued == 3
    end_request(env, first.request_id)

    env.clock.advance(hours=24)
    second = one_run(env, schedule_id)
    assert second.downloads_queued == 0
    assert second.waiting_for_retry == 1
    assert env.ncbi.calls.count("PMC2") == 1


def test_a_run_waits_for_a_phase_v2_request_of_another_source(env):
    schedule_id = add(env)["schedule_id"]
    launches = env.cycle.tick()
    env.cycle.refresh(schedule_id, launches[0].cycle_id)
    run_downloads(env)
    # Someone queues a run by hand while the schedule downloads.
    other = env.service.submit_collection_run(
        collection_id=env.collection_id,
        chunker_id=WINDOW_512_128.chunker_id,
        prompt_ids=process()["prompt_ids"],
        model_id=DECLARED_MODELS[0].model_id,
        requested_by="someone",
    )

    env.cycle.tick()
    assert state_of(env, schedule_id).status == "waiting"

    end_request(env, other.request_id)
    assert state_of(env, schedule_id).status == "running"


def test_a_disabled_schedule_does_not_run_and_others_still_do(env):
    created = add(env)
    ok(env.ada.patch(url(env, created["schedule_id"]), json={"enabled": False}))
    assert env.cycle.tick() == []
    assert state_of(env, created["schedule_id"]) is None
    env.clock.advance(hours=1)
    ok(env.ada.patch(url(env, created["schedule_id"]), json={"enabled": True}))
    assert len(env.cycle.tick()) == 1
    assert state_of(env, created["schedule_id"]).started_at == env.clock.now

from fastapi import FastAPI
from fastapi.testclient import TestClient

from pubmed.adapters.primary.pubmed_api import router


def test_http_validation_submission_and_status(service, monkeypatch):
    monkeypatch.setenv("ABI_API_KEY", "pubmed-test-key")
    app = FastAPI()
    app.include_router(router(service))
    client = TestClient(app, headers={"Authorization": "Bearer pubmed-test-key"})
    assert client.post("/pubmed/api/search", json={"query": ""}).status_code == 422
    query = client.post("/pubmed/api/search", json={"query": "solitude"}).json()[
        "query"
    ]
    submitted = client.post(
        "/pubmed/api/requests", json={"query_id": query["query_id"]}
    )
    assert submitted.status_code == 201
    row = client.get("/pubmed/api/requests/" + submitted.json()["request_id"]).json()
    assert row["status"] == "pending"
    assert client.get("/pubmed/api/requests/missing").status_code == 404
    assert not service.source.calls


def test_orchestration_mapping_is_stable():
    from pubmed.orchestrations.pubmed_orchestration import (
        PubmedOrchestration,
        build_run_requests,
    )

    rows = [{"request_id": "one"}, {"request_id": "two"}]
    assert [r.run_key for r in build_run_requests(rows)] == ["one", "two"]
    assert (
        build_run_requests(rows)[0].run_config["ops"]["publish_papers"]["config"][
            "request_id"
        ]
        == "one"
    )
    import dagster as dg

    definitions = PubmedOrchestration.New().definitions
    dg.Definitions.validate_loadable(definitions)
    assert {job.name for job in definitions.jobs} == {
        "pubmed_publish",
        "pubmed_backfill",
    }
    assert {sensor.name for sensor in definitions.sensors} == {
        "pubmed_backfill_sensor",
        "pubmed_run_request_sensor",
        "pubmed_failure_sensor",
        "pubmed_cancellation_sensor",
    }


def test_local_module_is_discoverable_and_mounts_its_api(monkeypatch, service):
    from types import SimpleNamespace

    from naas_abi_core.module.ModuleOrchestrationLoader import ModuleOrchestrationLoader

    from pubmed import ABIModule

    monkeypatch.setattr("pubmed.pubmed_factory.service", lambda *_args: service)
    engine = SimpleNamespace(services=SimpleNamespace(dataset_available=lambda: True))
    module = ABIModule(engine, ABIModule.Configuration.model_construct())
    app = FastAPI()
    module.api(app)
    assert TestClient(app).get("/pubmed/api/queries").status_code == 200
    classes = ModuleOrchestrationLoader.load_orchestrations(ABIModule)
    assert len(classes) == 1
    assert classes[0].New().definitions.jobs[0].name == "pubmed_publish"


def test_canceled_job_marks_request_failed_and_allows_retry(monkeypatch, service):
    import dagster as dg
    from dagster._core.storage.dagster_run import DagsterRun

    from pubmed.orchestrations.pubmed_orchestration import cancellation_sensor
    from pubmed.tests.pubmed_service_test import queue

    row = queue(service)
    service.store.claim(row["request_id"], "canceled-run")
    monkeypatch.setattr(
        "pubmed.orchestrations.pubmed_orchestration.service", lambda: service
    )
    run = DagsterRun(
        job_name="pubmed_publish",
        run_id="canceled-run",
        tags={"pubmed/request_id": row["request_id"]},
    )
    event = dg.DagsterEvent(
        event_type_value="PIPELINE_CANCELED", job_name="pubmed_publish"
    )
    with dg.DagsterInstance.ephemeral() as instance:
        context = dg.build_run_status_sensor_context(
            "pubmed_cancellation_sensor", event, instance, run
        )
        cancellation_sensor(context)
    assert (
        service.one("run_requests", request_id=row["request_id"])["status"] == "failed"
    )
    assert service.retry(row["request_id"])["status"] == "pending"


def test_pubmed_mutations_require_authentication(service, monkeypatch):
    monkeypatch.setenv("ABI_API_KEY", "pubmed-test-key")
    app = FastAPI()
    app.include_router(router(service))
    client = TestClient(app)
    for method, path in [
        ("post", "/search"),
        ("post", "/requests"),
        ("post", "/requests/id/retry"),
    ]:
        assert client.request(method, "/pubmed/api" + path, json={}).status_code in (
            401,
            403,
        )


def test_the_old_schedule_routes_are_gone(service, monkeypatch):
    monkeypatch.setenv("ABI_API_KEY", "pubmed-test-key")
    app = FastAPI()
    app.include_router(router(service))
    client = TestClient(app)
    headers = {"Authorization": "Bearer pubmed-test-key"}
    for method, path in [
        ("get", "/schedules"),
        ("post", "/schedules"),
        ("patch", "/schedules/id"),
        ("delete", "/schedules/id"),
    ]:
        response = client.request(
            method, "/pubmed/api" + path, json={}, headers=headers
        )
        assert response.status_code == 404


def test_count_and_show_more_routes(service, monkeypatch):
    from pubmed.domain.pubmed_errors import AcquisitionError

    monkeypatch.setenv("ABI_API_KEY", "pubmed-test-key")
    app = FastAPI()
    app.include_router(router(service))
    client = TestClient(app, headers={"Authorization": "Bearer pubmed-test-key"})
    counted = client.post("/pubmed/api/count", json={"query": "solitude"})
    assert counted.status_code == 200 and counted.json()["total"] == 2
    assert client.post("/pubmed/api/count", json={"query": ""}).status_code == 422
    assert TestClient(app).post(
        "/pubmed/api/count", json={"query": "q"}
    ).status_code in (
        401,
        403,
    )

    query = client.post("/pubmed/api/search", json={"query": "solitude"}).json()
    assert query["loaded"] == 2 and query["truncated"] is False
    more = client.post(f"/pubmed/api/queries/{query['query']['query_id']}/more")
    assert more.status_code == 200 and more.json()["loaded"] == 2
    assert client.post("/pubmed/api/queries/missing/more").status_code == 404

    service.source.error = AcquisitionError("PubMed rejected the search expression")
    failed = client.post("/pubmed/api/count", json={"query": "solitude"})
    assert failed.status_code == 502
    assert failed.json() == {"detail": "PubMed rejected the search expression"}

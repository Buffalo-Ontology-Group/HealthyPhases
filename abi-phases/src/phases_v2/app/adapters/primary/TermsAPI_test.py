"""The Terms section's routes, mounted as the app mounts them, on real datasets."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from phases_v2.app.adapters.primary.PipelineAPI import PREFIX, register
from phases_v2.app.service import PipelineAppService
from phases_v2.app.term_clusters_test import P1, RUN, half
from phases_v2.app.term_clusters_test import rows as rows  # noqa: F401 - fixture
from phases_v2.ownership import Actor
from phases_v2.requests.fakes import FakeRequestStore

TERMS = f"{PREFIX}/terms"


async def _signed_in(token: str):
    return Actor.user("user-1", "Ada Expert") if token == "member-token" else None


def _client(service) -> TestClient:
    app = FastAPI()
    register(app, service, identify=_signed_in)
    return TestClient(app)


@pytest.fixture
def client(rows, monkeypatch):  # noqa: F811 - the fixture imported above
    monkeypatch.setenv("ABI_API_KEY", "test-pipeline-key")
    service = PipelineAppService(request_store=FakeRequestStore(), rows=rows)
    client = _client(service)
    client.headers["Authorization"] = "Bearer member-token"
    return client


def test_a_member_reads_the_runs_and_the_latest_one(client):
    response = client.get(f"{TERMS}/runs")

    assert response.status_code == 200
    body = response.json()
    assert body["latest"] == RUN
    run = next(r for r in body["runs"] if r["run_id"] == RUN)
    assert run["requested_by_you"] is True
    one = client.get(f"{TERMS}/runs/{RUN}").json()
    assert one["snapshot_id"] == 7 and one["parameters"]["min_cluster_size"] == 2


def test_every_view_of_a_run_answers(client):
    assert [
        c["node"] for c in client.get(f"{TERMS}/runs/{RUN}/clusters").json()["clusters"]
    ][:3] == [
        "C0",
        "C1",
        "C2",
    ]
    baseline = client.get(
        f"{TERMS}/runs/{RUN}/clusters", params={"variant": "sentences"}
    )
    assert baseline.json()["variant"] == "sentences"
    assert client.get(f"{TERMS}/runs/{RUN}/map").json()["points"] == 6
    assert (
        client.get(f"{TERMS}/runs/{RUN}/noise", params={"limit": 1}).json()["total"]
        == 2
    )
    relations = client.get(
        f"{TERMS}/runs/{RUN}/relations", params={"min_papers": 1, "self_loops": True}
    )
    assert len(relations.json()["relations"]) == 2
    edge = client.get(f"{TERMS}/runs/{RUN}/relations/C0/C1").json()
    assert edge["statements"]["total"] == 2
    assert client.get(f"{TERMS}/runs/{RUN}/baseline").json()["made"] is True


def test_a_cluster_page_and_its_statements(client):
    page = client.get(f"{TERMS}/runs/{RUN}/clusters/C0")

    assert page.status_code == 200
    assert page.json()["papers"][0]["paper_id"] == P1
    statements = client.get(
        f"{TERMS}/runs/{RUN}/clusters/C0/statements",
        params={"paper_id": P1, "limit": 1, "offset": 1},
    ).json()
    assert statements["total"] == 2 and statements["items"][0]["item_id"] == "i2"
    member = client.get(f"{TERMS}/runs/{RUN}/members/{half('they feel tired')}").json()
    assert member["statements"]["total"] == 2


@pytest.mark.parametrize(
    "path",
    [
        "/runs/terms_nowhere",
        "/runs/terms_nowhere/clusters",
        "/runs/terms_nowhere/clusters/C0",
        "/runs/terms_nowhere/map",
        "/runs/terms_nowhere/noise",
        "/runs/terms_nowhere/relations",
        "/runs/terms_nowhere/baseline",
    ],
)
def test_an_unknown_run_is_a_404(client, path):
    response = client.get(f"{TERMS}{path}")

    assert response.status_code == 404
    assert response.json()["detail"] == "That term clustering run does not exist."


@pytest.mark.parametrize(
    "path",
    [
        f"/runs/{RUN}/clusters/C99",
        f"/runs/{RUN}/clusters/C99/statements",
        f"/runs/{RUN}/clusters/C2?variant=sentences",
    ],
)
def test_an_unknown_cluster_is_a_404(client, path):
    response = client.get(f"{TERMS}{path}")

    assert response.status_code == 404
    assert response.json()["detail"] == "That cluster is not in this run."


def test_an_unknown_half_or_relation_is_a_404(client):
    assert client.get(f"{TERMS}/runs/{RUN}/members/nothing").status_code == 404
    assert client.get(f"{TERMS}/runs/{RUN}/relations/C1/C0").status_code == 404


@pytest.mark.parametrize(
    "path",
    [
        f"/runs/{RUN}/clusters?variant=words",
        f"/runs/{RUN}/clusters/C0/statements?limit=0",
        f"/runs/{RUN}/clusters/C0/statements?limit=1000",
        f"/runs/{RUN}/relations?min_papers=0",
        f"/runs/{RUN}/noise?limit=500",
    ],
)
def test_a_bad_value_is_a_422(client, path):
    assert client.get(f"{TERMS}{path}").status_code == 422


def test_a_caller_who_is_not_signed_in_reads_nothing(client):
    for headers in ({"Authorization": ""}, {"Authorization": "Bearer stranger"}):
        response = client.get(f"{TERMS}/runs", headers=headers)
        assert response.status_code == 401


def test_storage_that_fails_is_a_503_with_no_detail_of_the_failure(monkeypatch):
    class Broken:
        def query(self, sql):
            raise RuntimeError("catalog is gone")

    monkeypatch.setenv("ABI_API_KEY", "test-pipeline-key")
    client = _client(
        PipelineAppService(request_store=FakeRequestStore(), rows=Broken())
    )

    response = client.get(
        f"{TERMS}/runs/{RUN}", headers={"Authorization": "Bearer member-token"}
    )

    assert response.status_code == 503
    assert (
        response.json()["detail"] == "Term clusters cannot be read now. Please retry."
    )


def test_a_bad_stored_value_is_a_logged_503_not_a_422(rows, monkeypatch, caplog):  # noqa: F811
    class BadCounts:
        def query(self, sql):
            out = rows.query(sql)
            for row in out:
                if "counts" in row:
                    row["counts"] = "{not json"
            return out

    monkeypatch.setenv("ABI_API_KEY", "test-pipeline-key")
    client = _client(
        PipelineAppService(request_store=FakeRequestStore(), rows=BadCounts())
    )

    with caplog.at_level("ERROR"):
        response = client.get(
            f"{TERMS}/runs/{RUN}", headers={"Authorization": "Bearer member-token"}
        )

    assert response.status_code == 503
    assert "json" not in response.json()["detail"].lower()
    assert any("Reading term clusters failed" in r.message for r in caplog.records)


def test_without_datasets_a_run_is_not_found(monkeypatch):
    monkeypatch.setenv("ABI_API_KEY", "test-pipeline-key")
    client = _client(PipelineAppService(request_store=FakeRequestStore(), rows=None))

    response = client.get(
        f"{TERMS}/runs", headers={"Authorization": "Bearer member-token"}
    )

    assert response.status_code == 404

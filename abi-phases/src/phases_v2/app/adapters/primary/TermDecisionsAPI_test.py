"""Decisions on term clusters through the HTTP API, on real datasets.

Ada and Bea sign in to Nexus (faked here). The run and its clusters are the
Terms test run; each test has its own catalog, so it starts with no decision.
"""

from __future__ import annotations

import csv
import io

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from naas_abi_core.apps.api import abi_api_key_auth
from naas_abi_core.services.dataset.adapters.secondary.DatasetSecondaryAdapterDuckLake import (
    DatasetSecondaryAdapterDuckLake,
)
from naas_abi_core.services.dataset.DatasetService import DatasetService

from phases_v2.app.adapters.primary.PipelineAPI import PREFIX, register
from phases_v2.app.service import PipelineAppService
from phases_v2.app.term_clusters_test import OTHER, RUN, seed
from phases_v2.app.term_decisions import CSV_COLUMNS
from phases_v2.datasets.row_store import DatasetRowStore
from phases_v2.datasets.store import ensure_datasets
from phases_v2.ownership import Actor
from phases_v2.requests.fakes import FakeRequestStore
from phases_v2.term_clustering.fakes import FakeDecisionStore

API_KEY = "test-pipeline-key"
SESSIONS = {
    "ada-session": Actor.user("user-ada", "Ada Example"),
    "bea-session": Actor.user("user-bea", "Bea Example"),
}
URL = f"{PREFIX}/terms/runs/{RUN}"


@pytest.fixture
def rows(tmp_path):
    dataset = DatasetService(
        adapter=DatasetSecondaryAdapterDuckLake(
            catalog=f"sqlite:{tmp_path / 'catalog.sqlite'}",
            data_path=str(tmp_path / "warehouse") + "/",
        )
    )
    ensure_datasets(dataset)
    rows = DatasetRowStore(dataset)
    seed(rows)
    return rows


def _client(service, token: str) -> TestClient:
    async def identify(value):
        return SESSIONS.get(value)

    app = FastAPI()
    register(app, service, identify=identify)
    client = TestClient(app)
    client.headers["Authorization"] = f"Bearer {token}"
    return client


@pytest.fixture
def service(rows, monkeypatch):
    monkeypatch.setenv("ABI_API_KEY", API_KEY)
    monkeypatch.setattr(
        abi_api_key_auth,
        "_EXTRA_APP_HTML_TOKEN_VALIDATORS",
        [lambda token, _request: token in SESSIONS],
    )
    return PipelineAppService(request_store=FakeRequestStore(), rows=rows)


@pytest.fixture
def ada(service):
    return _client(service, "ada-session")


@pytest.fixture
def bea(service):
    return _client(service, "bea-session")


DECISION = {
    "decision": "term",
    "label": "short sleep",
    "definition": "Sleep of less than six hours a night.",
    "comment": "Same idea as C2.",
}


def test_an_expert_records_a_decision_and_reads_it_again(ada):
    saved = ada.post(f"{URL}/clusters/C0/decisions", json=DECISION)

    assert saved.status_code == 201, saved.text
    body = saved.json()
    assert body["saved"]["decided_by_name"] == "Ada Example"
    assert body["saved"]["decided_by_you"] is True
    # A reload reads it from the dataset.
    page = ada.get(f"{URL}/clusters/C0/decisions").json()
    [current] = page["current"]
    assert {k: current[k] for k in DECISION} == DECISION
    assert page["yours"]["decision_id"] == current["decision_id"]
    assert page["summary"] == "term"


def test_the_decisions_of_all_experts_show_and_the_history_stays(ada, bea):
    ada.post(f"{URL}/clusters/C0/decisions", json=DECISION)
    ada.post(f"{URL}/clusters/C0/decisions", json={"decision": "unsure"})
    bea.post(
        f"{URL}/clusters/C0/decisions",
        json={"decision": "merge", "merge_into": "C2"},
    )

    page = bea.get(f"{URL}/clusters/C0/decisions").json()
    assert sorted(
        (d["decided_by_name"], d["decision"], d["decided_by_you"])
        for d in page["current"]
    ) == [("Ada Example", "unsure", False), ("Bea Example", "merge", True)]
    assert len(page["history"]) == 3
    assert page["summary"] == "mixed"
    run = ada.get(f"{URL}/decisions").json()
    assert run["clusters"]["C0"]["counts"] == {"unsure": 1, "merge": 1}
    assert run["clusters"]["C0"]["yours"] == "unsure"
    assert run["clusters"]["C0"]["merge_into"] == ["C2"]


def test_decisions_stay_with_their_run(ada):
    ada.post(f"{URL}/clusters/C0/decisions", json=DECISION)

    other = ada.get(f"{PREFIX}/terms/runs/{OTHER}/decisions")
    assert other.status_code == 200 and other.json()["decisions"] == []
    assert len(ada.get(f"{URL}/decisions").json()["decisions"]) == 1


@pytest.mark.parametrize(
    "body",
    [
        {"decision": "maybe"},
        {"decision": "merge"},
        {"decision": "merge", "merge_into": "C0"},
        {"decision": "merge", "merge_into": "C9"},
        {"decision": "term", "user_id": "user-bea"},
        {"decision": "term", "label": "x" * 201},
    ],
)
def test_an_invalid_decision_is_a_422_and_writes_nothing(ada, body):
    answer = ada.post(f"{URL}/clusters/C0/decisions", json=body)

    assert answer.status_code == 422
    assert isinstance(answer.json()["detail"], str)
    assert ada.get(f"{URL}/clusters/C0/decisions").json()["history"] == []


def test_a_body_that_is_not_an_object_is_a_422(ada):
    assert ada.post(f"{URL}/clusters/C0/decisions", json=["term"]).status_code == 422


@pytest.mark.parametrize(
    "path",
    [
        f"{URL}/clusters/C9/decisions",
        f"{PREFIX}/terms/runs/terms_none/clusters/C0/decisions",
    ],
)
def test_an_unknown_cluster_or_run_is_a_404(ada, path):
    saved = ada.post(path, json=DECISION)
    assert saved.status_code == 404
    assert "not" in saved.json()["detail"]
    assert ada.get(path).status_code == 404


def test_an_unknown_run_has_no_decisions_or_export(ada):
    assert ada.get(f"{PREFIX}/terms/runs/terms_none/decisions").status_code == 404
    export = ada.get(f"{PREFIX}/terms/runs/terms_none/decisions/export")
    assert export.status_code == 404


def test_the_api_key_is_no_expert(service):
    answer = _client(service, API_KEY).post(
        f"{URL}/clusters/C0/decisions", json=DECISION
    )
    assert answer.status_code == 403
    assert "belongs to a person" in answer.json()["detail"]


def test_a_caller_who_is_not_signed_in_is_refused(service):
    stranger = _client(service, "unknown")
    answer = stranger.post(f"{URL}/clusters/C0/decisions", json=DECISION)
    assert answer.status_code == 401
    for path in ("decisions", "decisions/export", "clusters/C0/decisions"):
        assert stranger.get(f"{URL}/{path}").status_code == 401, path


def test_the_csv_export_has_one_row_per_current_decision(ada, bea):
    ada.post(f"{URL}/clusters/C0/decisions", json={"decision": "unsure"})
    ada.post(
        f"{URL}/clusters/C0/decisions",
        json=DECISION | {"comment": "=HYPERLINK(1)"},
    )
    bea.post(f"{URL}/clusters/C1/decisions", json={"decision": "not_term"})

    export = ada.get(f"{URL}/decisions/export")

    assert export.status_code == 200
    assert export.headers["content-type"].startswith("text/csv")
    assert (
        f'filename="healthyphases-term-decisions-{RUN}.csv"'
        in export.headers["content-disposition"]
    )
    lines = list(csv.reader(io.StringIO(export.content.decode("utf-8-sig"))))
    assert tuple(lines[0]) == CSV_COLUMNS
    rows = [dict(zip(CSV_COLUMNS, line, strict=True)) for line in lines[1:]]
    assert [(r["cluster"], r["user"], r["decision"]) for r in rows] == [
        ("C0", "Ada Example", "term"),
        ("C1", "Bea Example", "not_term"),
    ]
    assert rows[0]["label"] == "short sleep"
    assert rows[0]["central_members"] == "people sleep less | people sleep badly"
    # A cell that a spreadsheet would run as a formula is kept as text.
    assert rows[0]["comment"] == "'=HYPERLINK(1)"


def test_a_store_that_cannot_answer_is_a_503(rows, monkeypatch):
    monkeypatch.setenv("ABI_API_KEY", API_KEY)
    monkeypatch.setattr(
        abi_api_key_auth,
        "_EXTRA_APP_HTML_TOKEN_VALIDATORS",
        [lambda token, _request: token in SESSIONS],
    )
    service = PipelineAppService(
        request_store=FakeRequestStore(),
        rows=rows,
        term_decisions=FakeDecisionStore(broken=True),
    )
    client = _client(service, "ada-session")

    saved = client.post(f"{URL}/clusters/C0/decisions", json=DECISION)
    assert saved.status_code == 503
    assert "unreachable" not in saved.json()["detail"]
    assert client.get(f"{URL}/decisions").status_code == 503

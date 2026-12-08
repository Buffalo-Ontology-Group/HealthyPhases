"""The /ontochimp/api routes on a fake port."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ontochimp.adapters.primary.terms_api import router
from ontochimp.application.terms import TermsLookup
from ontochimp.domain.errors import (
    UpstreamError,
    UpstreamRejectedError,
    UpstreamTimeoutError,
)
from ontochimp.domain.parse import parse_project_terms
from ontochimp.tests.conftest import SIX_TERMS, answer

API = "/ontochimp/api"
TOKEN = "ontochimp-test-token"
HIDDEN_URL = "https://ontochimp.hidden.example"


class FakePort:
    """Answers with ``payload`` (parsed as the client does) or raises ``error``."""

    def __init__(self, payload=SIX_TERMS, error=None):
        self.payload = payload
        self.error = error
        self.keys = []

    def retrieve_project_terms(self, project_key):
        self.keys.append(project_key)
        if self.error is not None:
            raise self.error
        return parse_project_terms(self.payload, project_key)


def client_for(lookup, *, token=TOKEN):
    app = FastAPI()
    app.include_router(router(lookup))
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return TestClient(app, headers=headers)


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("ABI_API_KEY", TOKEN)


@pytest.fixture
def port():
    return FakePort()


@pytest.fixture
def client(port):
    return client_for(TermsLookup(port))


def test_settings_when_configured(client):
    response = client.get(f"{API}/settings")

    assert response.status_code == 200
    assert response.json() == {"configured": True, "missing": []}


def test_settings_when_not_configured():
    client = client_for(TermsLookup(None, ["ONTOCHIMP_API_URL"]))

    assert client.get(f"{API}/settings").json() == {
        "configured": False,
        "missing": ["ONTOCHIMP_API_URL"],
    }


def test_project_terms(client, port):
    response = client.get(f"{API}/projects/156/terms")

    assert response.status_code == 200
    body = response.json()
    assert body["project_key"] == 156
    assert body["count"] == 6
    assert body["models"] == ["ModelA", "ModelB", "ModelC"]
    assert body["terms"][0] == {
        "term": "will to live",
        "found_by": {"ModelA": True, "ModelB": False, "ModelC": True},
    }
    assert len(body["terms"]) == 6
    assert port.keys == [156]


def test_project_terms_for_a_key_with_no_terms():
    client = client_for(TermsLookup(FakePort(answer(999999))))

    body = client.get(f"{API}/projects/999999/terms").json()

    assert body == {"project_key": 999999, "count": 0, "models": [], "terms": []}


@pytest.mark.parametrize(
    "key", ["0", "-1", "2147483648", "abc", "1.5", "%20156", "156abc"]
)
def test_a_bad_key_is_refused_with_a_clear_detail(client, port, key):
    response = client.get(f"{API}/projects/{key}/terms")

    assert response.status_code == 422
    assert response.json() == {
        "detail": "The project key must be a whole number from 1 to 2147483647."
    }
    assert port.keys == []


def test_not_configured_gives_409():
    client = client_for(TermsLookup(None, ["ONTOCHIMP_API_URL"]))

    response = client.get(f"{API}/projects/156/terms")

    assert response.status_code == 409
    assert response.json() == {
        "detail": "OntoChimp is not configured on this deployment: set "
        "ONTOCHIMP_API_URL in the deployment's environment."
    }


@pytest.mark.parametrize(
    ("error", "status", "detail"),
    [
        (
            UpstreamRejectedError("Exactly one project key is required."),
            422,
            "Exactly one project key is required.",
        ),
        (
            UpstreamTimeoutError("OntoChimp did not answer within 30 seconds."),
            504,
            "OntoChimp did not answer within 30 seconds.",
        ),
        (
            UpstreamError("Could not connect to OntoChimp. Try again in a moment."),
            502,
            "Could not connect to OntoChimp. Try again in a moment.",
        ),
        (
            UpstreamError("OntoChimp answered with status 500."),
            502,
            "OntoChimp answered with status 500.",
        ),
        (
            UpstreamError("OntoChimp sent an answer that is not JSON."),
            502,
            "OntoChimp sent an answer that is not JSON.",
        ),
        (
            UpstreamError("OntoChimp sent an answer larger than 1024 KiB."),
            502,
            "OntoChimp sent an answer larger than 1024 KiB.",
        ),
    ],
)
def test_each_upstream_error_has_its_status_and_detail(
    error, status, detail, log_messages
):
    client = client_for(TermsLookup(FakePort(error=error)))

    response = client.get(f"{API}/projects/156/terms")

    assert response.status_code == status
    assert response.json() == {"detail": detail}
    assert any(detail in message for message in log_messages)


def test_an_answer_with_the_wrong_shape_gives_502():
    port = FakePort({"project_key": 156, "terms": [{"ModelA": 1}]})

    response = client_for(TermsLookup(port)).get(f"{API}/projects/156/terms")

    assert response.status_code == 502
    assert "without a name" in response.json()["detail"]


@pytest.mark.parametrize("path", ["/settings", "/projects/156/terms"])
def test_a_request_without_a_token_gives_401(port, path):
    response = client_for(TermsLookup(port), token=None).get(f"{API}{path}")

    assert response.status_code == 401
    assert port.keys == []


def test_a_request_with_a_wrong_token_gives_401(port):
    response = client_for(TermsLookup(port), token="wrong").get(
        f"{API}/projects/156/terms"
    )

    assert response.status_code == 401
    assert port.keys == []


def test_only_get_routes_are_served(client):
    assert client.post(f"{API}/projects/156/terms").status_code == 405
    assert client.delete(f"{API}/settings").status_code == 405

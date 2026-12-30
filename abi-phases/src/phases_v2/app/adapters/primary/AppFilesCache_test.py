"""A deploy must reach browsers that already have the app's files."""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Response
from fastapi.responses import FileResponse
from fastapi.testclient import TestClient

import phases_v2


@pytest.fixture
def script(tmp_path):
    path = tmp_path / "main.js"
    path.write_text("export const version = 'old';")
    return path


@pytest.fixture
def client(script):
    """An app that this module's ``api()`` set up, with a file route like Nexus's."""
    app = FastAPI()

    @app.get("/app-html/phases_v2/workspace/js/main.js")
    def app_file():
        return FileResponse(script)

    @app.get("/app-html/other/own-rule.js")
    def own_rule():
        return Response(headers={"Cache-Control": "private, max-age=60"})

    @app.get("/elsewhere")
    def elsewhere():
        return {}

    # The engine has no services, so the two APIs log an error and do not mount.
    module = SimpleNamespace(
        _engine=None, _configuration=SimpleNamespace(papers_root="phases_v2")
    )
    phases_v2.ABIModule.api(module, app)
    return TestClient(app)


def test_browsers_must_check_an_app_file_before_they_reuse_it(client, script):
    url = "/app-html/phases_v2/workspace/js/main.js"
    before = client.get(url)

    assert before.status_code == 200
    assert before.headers["cache-control"] == "no-cache"

    script.write_text("export const version = 'the new one';")
    after = client.get(url)

    assert "the new one" in after.text
    assert after.headers["etag"] != before.headers["etag"]


def test_a_response_with_its_own_cache_rule_keeps_it(client):
    response = client.get("/app-html/other/own-rule.js")

    assert response.headers["cache-control"] == "private, max-age=60"


def test_other_routes_do_not_get_the_header(client):
    assert "cache-control" not in client.get("/elsewhere").headers

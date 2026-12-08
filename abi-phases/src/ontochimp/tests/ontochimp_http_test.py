"""The OntoChimp client against a fake OntoChimp on a local HTTP server."""

import json
import re
import socket
import time
from pathlib import Path

import pytest

from ontochimp.adapters.secondary import ontochimp_http
from ontochimp.adapters.secondary.ontochimp_http import (
    MAX_RESPONSE_BYTES,
    RETRIEVE_PROJECT_ROUTE,
    OntochimpHttp,
)
from ontochimp.domain.errors import (
    UpstreamError,
    UpstreamRejectedError,
    UpstreamTimeoutError,
)
from ontochimp.tests.conftest import SIX_TERMS, Reply, answer

PACKAGE = Path(__file__).resolve().parents[1]
#: OntoChimp routes that write to its database, and the other read route.
OTHER_ROUTES = (
    "register_run",
    "api_load_llm_to_tt",
    "api_model_doc_keyConcepts",
    "select_terms",
)


def client(fake, **options) -> OntochimpHttp:
    return OntochimpHttp(fake.url + "/", **options)


def assert_no_url(fake, *texts):
    host = fake.url.removeprefix("http://")
    for text in texts:
        assert fake.url not in text
        assert host not in text
        assert "127.0.0.1" not in text


def test_success_posts_the_one_key_to_the_retrieve_route(ontochimp):
    result = client(ontochimp).retrieve_project_terms(156)

    assert result.count == 6
    assert result.models == ("ModelA", "ModelB", "ModelC")
    [request] = ontochimp.received
    assert (request.method, request.path) == ("POST", "/ontochimp_retrieve_proj")
    assert request.json() == {"analysis_run_keys": [156]}
    assert request.headers["Accept"] == "application/json"
    assert request.headers["Content-Type"] == "application/json"


def test_a_key_with_no_terms_gives_zero_terms(ontochimp):
    ontochimp.handler = lambda _r: Reply(body=answer(999999))

    result = client(ontochimp).retrieve_project_terms(999999)

    assert (result.count, result.models, result.terms) == (0, (), ())


def test_an_ontochimp_422_is_rejected_with_its_detail(ontochimp, log_messages):
    detail = "Exactly one project key is required."
    ontochimp.handler = lambda _r: Reply(422, {"detail": detail})

    with pytest.raises(UpstreamRejectedError) as raised:
        client(ontochimp).retrieve_project_terms(156)

    assert raised.value.detail == detail


def test_a_422_detail_never_carries_the_ontochimp_url(ontochimp):
    ontochimp.handler = lambda _r: Reply(
        422, {"detail": f"See {ontochimp.url}/docs for the body."}
    )

    with pytest.raises(UpstreamRejectedError) as raised:
        client(ontochimp).retrieve_project_terms(156)

    assert raised.value.detail == "See OntoChimp/docs for the body."
    assert_no_url(ontochimp, str(raised.value))


def test_a_bare_host_name_in_a_422_detail_is_removed_whatever_its_case(ontochimp):
    ontochimp.handler = lambda _r: Reply(
        422, {"detail": "Host 127.0.0.1 refused; see LOCALHOST too."}
    )
    terms = OntochimpHttp("http://LocalHost:8000/")
    terms._url = ontochimp.url + RETRIEVE_PROJECT_ROUTE  # reach the fake server

    with pytest.raises(UpstreamRejectedError) as raised:
        terms.retrieve_project_terms(156)

    assert raised.value.detail == "Host 127.0.0.1 refused; see OntoChimp too."


def test_the_host_name_of_the_fake_server_is_removed_from_a_422_detail(ontochimp):
    ontochimp.handler = lambda _r: Reply(422, {"detail": "Ask 127.0.0.1 again."})

    with pytest.raises(UpstreamRejectedError) as raised:
        client(ontochimp).retrieve_project_terms(156)

    assert raised.value.detail == "Ask OntoChimp again."


def test_a_422_with_a_list_detail_joins_the_messages(ontochimp):
    ontochimp.handler = lambda _r: Reply(
        422,
        {
            "detail": [
                {"loc": ["body", "analysis_run_keys"], "msg": "Field required"},
                {"loc": ["body"], "msg": "Input should be a valid list"},
                {"loc": ["body"]},
            ]
        },
    )

    with pytest.raises(UpstreamRejectedError) as raised:
        client(ontochimp).retrieve_project_terms(156)

    assert raised.value.detail == "Field required; Input should be a valid list"


@pytest.mark.parametrize(
    "body", [{"detail": [{"loc": ["body"]}]}, {"detail": []}, "not json", b""]
)
def test_a_422_without_a_text_detail_has_a_generic_reason(ontochimp, body):
    ontochimp.handler = lambda _r: Reply(422, body)

    with pytest.raises(UpstreamRejectedError) as raised:
        client(ontochimp).retrieve_project_terms(156)

    assert raised.value.detail == "OntoChimp gave no reason."


def test_a_long_422_detail_is_cut(ontochimp):
    ontochimp.handler = lambda _r: Reply(422, {"detail": "x" * 5000})

    with pytest.raises(UpstreamRejectedError) as raised:
        client(ontochimp).retrieve_project_terms(156)

    assert len(raised.value.detail) == 500


def test_a_slow_answer_is_a_timeout(ontochimp, log_messages):
    ontochimp.handler = lambda _r: Reply(body=SIX_TERMS, delay=1.0)

    with pytest.raises(UpstreamTimeoutError) as raised:
        client(ontochimp, read_timeout=0.2).retrieve_project_terms(156)

    assert "did not answer within 0.2 seconds" in str(raised.value)
    assert_no_url(ontochimp, str(raised.value), *log_messages)


def test_a_body_sent_slowly_stops_at_the_full_answer_limit(ontochimp, log_messages):
    # Each byte comes before the read timeout, so only the full-answer limit
    # (connect + read = 1 s here) can stop it; the whole body takes 10 s.
    body = json.dumps(answer(156)).encode()
    ontochimp.handler = lambda _r: Reply(
        200, body, {"Content-Length": str(len(body))}, trickle=10 / len(body)
    )
    started = time.monotonic()

    with pytest.raises(UpstreamTimeoutError) as raised:
        client(ontochimp, connect_timeout=0.5, read_timeout=0.5).retrieve_project_terms(
            156
        )

    elapsed = time.monotonic() - started
    assert 0.9 <= elapsed < 1.6, elapsed
    assert str(raised.value) == (
        "OntoChimp did not send its full answer within 1 seconds. "
        "Try again in a moment."
    )
    assert_no_url(ontochimp, str(raised.value), *log_messages)


def test_a_pause_in_the_body_longer_than_the_read_timeout_stops_the_read(ontochimp):
    body = json.dumps(answer(156)).encode()
    ontochimp.handler = lambda _r: Reply(
        200, body, {"Content-Length": str(len(body))}, trickle=1.0
    )
    started = time.monotonic()

    with pytest.raises(UpstreamTimeoutError) as raised:
        client(ontochimp, connect_timeout=5, read_timeout=0.3).retrieve_project_terms(
            156
        )

    assert time.monotonic() - started < 0.8
    assert "did not answer within 0.3 seconds" in str(raised.value)


def test_a_body_sent_slowly_within_the_limit_is_read(ontochimp):
    body = json.dumps(answer(156)).encode()
    ontochimp.handler = lambda _r: Reply(
        200, body, {"Content-Length": str(len(body))}, trickle=0.3 / len(body)
    )

    result = client(
        ontochimp, connect_timeout=1, read_timeout=1
    ).retrieve_project_terms(156)

    assert result.count == 0


def test_each_request_uses_a_new_session_that_is_closed(ontochimp, monkeypatch):
    made = []
    real = ontochimp_http.requests.Session

    class CountedSession(real):
        def __init__(self):
            super().__init__()
            self.closed = False
            made.append(self)

        def close(self):
            self.closed = True
            super().close()

    monkeypatch.setattr(ontochimp_http.requests, "Session", CountedSession)
    terms = client(ontochimp)

    terms.retrieve_project_terms(156)
    terms.retrieve_project_terms(156)

    assert len(made) == 2
    assert all(session.closed for session in made)


def test_the_timeouts_are_10_s_to_connect_and_30_s_to_read(monkeypatch):
    seen = {}

    class Session:
        def post(self, url, **options):
            seen.update(options, url=url)
            raise ontochimp_http.requests.ConnectTimeout("http://hidden.example")

    with pytest.raises(UpstreamTimeoutError) as raised:
        OntochimpHttp(
            "https://hidden.example", session=Session()
        ).retrieve_project_terms(1)

    assert seen["timeout"] == (10.0, 30.0)
    assert seen["allow_redirects"] is False
    assert seen["url"] == "https://hidden.example/ontochimp_retrieve_proj"
    assert "hidden.example" not in str(raised.value)


@pytest.mark.parametrize("status", [500, 502, 503, 404, 401, 204])
def test_another_status_is_an_upstream_error(ontochimp, status, log_messages):
    ontochimp.handler = lambda _r: Reply(status, {"detail": f"{ontochimp.url} broke"})

    with pytest.raises(UpstreamError) as raised:
        client(ontochimp).retrieve_project_terms(156)

    assert str(raised.value) == f"OntoChimp answered with status {status}."
    assert_no_url(ontochimp, *log_messages)


@pytest.mark.parametrize("body", ["<html>Service Unavailable</html>", b"\xff\xfe", ""])
def test_an_answer_that_is_not_json_is_an_upstream_error(ontochimp, body):
    ontochimp.handler = lambda _r: Reply(200, body)

    with pytest.raises(UpstreamError, match="not JSON"):
        client(ontochimp).retrieve_project_terms(156)


def test_an_answer_with_the_wrong_shape_is_an_upstream_error(ontochimp):
    ontochimp.handler = lambda _r: Reply(200, {"project_key": 156, "count": 6})

    with pytest.raises(UpstreamError, match="without a list of terms"):
        client(ontochimp).retrieve_project_terms(156)


def test_an_answer_over_1_mib_is_refused(ontochimp):
    # No Content-Length: the server closes the connection at the end.
    ontochimp.handler = lambda _r: Reply(200, b" " * (MAX_RESPONSE_BYTES + 1))

    with pytest.raises(UpstreamError, match="larger than 1024 KiB"):
        client(ontochimp).retrieve_project_terms(156)


def test_an_answer_that_declares_over_1_mib_is_refused_before_it_is_read(ontochimp):
    ontochimp.handler = lambda _r: Reply(
        200, b"{}", {"Content-Length": str(MAX_RESPONSE_BYTES + 1)}
    )

    with pytest.raises(UpstreamError, match="larger than 1024 KiB"):
        client(ontochimp).retrieve_project_terms(156)


def test_an_answer_of_exactly_1_mib_is_read(ontochimp):
    body = json.dumps(SIX_TERMS).encode()
    padded = body + b" " * (MAX_RESPONSE_BYTES - len(body))
    ontochimp.handler = lambda _r: Reply(200, padded)

    assert client(ontochimp).retrieve_project_terms(156).count == 6


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_a_redirect_to_another_host_is_not_followed(
    ontochimp, other_host, status, log_messages
):
    target = other_host.url.replace("127.0.0.1", "localhost") + RETRIEVE_PROJECT_ROUTE
    ontochimp.handler = lambda _r: Reply(status, b"", {"Location": target})

    with pytest.raises(UpstreamError, match="redirect") as raised:
        client(ontochimp).retrieve_project_terms(156)

    assert other_host.received == []
    assert len(ontochimp.received) == 1
    assert_no_url(other_host, str(raised.value), *log_messages)


def test_a_redirect_on_the_same_host_is_not_followed_either(ontochimp):
    # It could lead to a route that writes.
    ontochimp.handler = lambda _r: Reply(307, b"", {"Location": "/register_run"})

    with pytest.raises(UpstreamError, match="redirect"):
        client(ontochimp).retrieve_project_terms(156)

    assert [r.path for r in ontochimp.received] == ["/ontochimp_retrieve_proj"]


def test_no_connection_is_an_upstream_error_without_the_url(log_messages):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"

    with pytest.raises(UpstreamError, match="Could not connect to OntoChimp") as raised:
        OntochimpHttp(url).retrieve_project_terms(156)

    for text in (str(raised.value), *log_messages):
        assert str(port) not in text and "127.0.0.1" not in text


def test_the_client_knows_only_the_retrieve_route():
    source = Path(ontochimp_http.__file__).read_text()

    paths = set(re.findall(r"""["'](/[A-Za-z0-9_./-]+)""", source))
    assert paths == {RETRIEVE_PROJECT_ROUTE}
    assert RETRIEVE_PROJECT_ROUTE == "/ontochimp_retrieve_proj"


def test_no_module_code_names_another_ontochimp_route():
    code = [
        path
        for path in PACKAGE.rglob("*")
        if path.suffix in {".py", ".js", ".html", ".json"}
        and "tests" not in path.relative_to(PACKAGE).parts
        and not path.name.endswith("_test.py")
    ]
    assert code
    for path in code:
        text = path.read_text()
        for route in OTHER_ROUTES:
            assert route not in text, (path, route)


def test_the_client_repr_does_not_show_the_url():
    assert "hidden" not in repr(OntochimpHttp("https://hidden.example"))

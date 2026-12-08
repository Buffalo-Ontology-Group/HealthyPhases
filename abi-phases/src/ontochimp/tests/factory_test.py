"""Settings: the OntoChimp URL from the configuration or the secret service."""

import pytest
from pydantic import ValidationError

from ontochimp.adapters.secondary.ontochimp_http import OntochimpHttp
from ontochimp.domain.errors import NotConfiguredError
from ontochimp.factory import (
    missing_settings,
    normalize_api_url,
    terms_lookup,
    with_secrets,
)
from ontochimp.tests.conftest import configuration

URL = "https://ontochimp.example.org"


def lookup_in(values):
    calls = []

    def lookup(name):
        calls.append(name)
        return values.get(name)

    lookup.calls = calls
    return lookup


def test_the_url_from_the_configuration_wins():
    lookup = lookup_in({"ONTOCHIMP_API_URL": "https://other.example.org"})

    config = with_secrets(configuration(api_url=URL + "/"), lookup)

    assert config.api_url == URL
    assert lookup.calls == []
    assert missing_settings(config) == []


def test_the_url_is_read_from_the_secret_service_by_name():
    lookup = lookup_in({"ONTOCHIMP_API_URL": f"  {URL}/  "})

    config = with_secrets(configuration(), lookup)

    assert lookup.calls == ["ONTOCHIMP_API_URL"]
    assert config.api_url == URL
    assert missing_settings(config) == []


@pytest.mark.parametrize("value", [None, "", "   "])
def test_a_missing_name_gives_not_configured(value):
    config = with_secrets(configuration(), lookup_in({"ONTOCHIMP_API_URL": value}))

    assert config.api_url is None
    assert missing_settings(config) == ["ONTOCHIMP_API_URL"]


def test_a_failed_lookup_gives_not_configured_and_is_logged(log_messages):
    def broken(_name):
        raise RuntimeError("vault down at https://vault.example")

    config = with_secrets(configuration(), broken)

    assert missing_settings(config) == ["ONTOCHIMP_API_URL"]
    assert any(
        "could not read ONTOCHIMP_API_URL" in m and "RuntimeError" in m
        for m in log_messages
    )
    assert not any("vault.example" in m for m in log_messages)


def test_a_secret_that_is_not_a_valid_url_is_unset_and_not_logged(log_messages):
    value = "http://plain.example.org"

    config = with_secrets(configuration(), lookup_in({"ONTOCHIMP_API_URL": value}))

    assert missing_settings(config) == ["ONTOCHIMP_API_URL"]
    assert any("must start with https://" in m for m in log_messages)
    assert not any("plain.example.org" in m for m in log_messages)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("https://a.example", "https://a.example"),
        ("https://a.example/", "https://a.example"),
        ("https://a.example/api//", "https://a.example/api"),
        ("https://a.example:8443", "https://a.example:8443"),
        ("http://127.0.0.1:8000/", "http://127.0.0.1:8000"),
        ("http://localhost:8000", "http://localhost:8000"),
        (None, None),
        ("  ", None),
    ],
)
def test_normalize_api_url(value, expected):
    assert normalize_api_url(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "http://a.example",
        "ftp://a.example",
        "a.example",
        "https://",
        "https://user:pw@a.example",
        "https://a.example/?x=1",
        "https://a.example/#top",
        "https://a.example:port",
    ],
)
def test_normalize_api_url_refuses_other_urls_without_showing_them(value):
    with pytest.raises(ValueError) as raised:
        normalize_api_url(value)

    assert "a.example" not in str(raised.value)
    assert "ONTOCHIMP_API_URL" in str(raised.value)


def test_a_bad_url_in_the_configuration_is_refused_without_showing_it():
    with pytest.raises(ValidationError) as raised:
        configuration(api_url="http://secret-host.internal:8000/x")

    assert "secret-host" not in str(raised.value)
    assert "ONTOCHIMP_API_URL must start with https://" in str(raised.value)


def test_the_configuration_still_refuses_unknown_keys():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        configuration(other="value")


def test_the_configuration_repr_does_not_show_the_url():
    text = repr(configuration(api_url=URL)) + str(configuration(api_url=URL))

    assert "ontochimp.example.org" not in text


def test_terms_lookup_without_a_url_says_what_is_missing():
    lookup = terms_lookup(configuration())

    assert lookup.settings() == {"configured": False, "missing": ["ONTOCHIMP_API_URL"]}
    with pytest.raises(NotConfiguredError, match="set ONTOCHIMP_API_URL"):
        lookup.project_terms("156")


def test_terms_lookup_with_a_url_uses_the_client():
    lookup = terms_lookup(configuration(api_url=URL))

    assert lookup.settings() == {"configured": True, "missing": []}
    assert isinstance(lookup._port, OntochimpHttp)

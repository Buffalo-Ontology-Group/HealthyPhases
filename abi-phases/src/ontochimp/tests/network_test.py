"""Opt-in: read project 156 from the real OntoChimp API.

    ONTOCHIMP_NETWORK_TESTS=1 ONTOCHIMP_API_URL=… \
    uv run pytest src/ontochimp/tests/network_test.py

It calls only the read route (``POST /ontochimp_retrieve_proj``).
"""

import os

import pytest

from ontochimp.adapters.secondary.ontochimp_http import OntochimpHttp
from ontochimp.factory import normalize_api_url

pytestmark = pytest.mark.skipif(
    os.environ.get("ONTOCHIMP_NETWORK_TESTS") != "1",
    reason="Opt-in OntoChimp check (ONTOCHIMP_NETWORK_TESTS=1)",
)


@pytest.fixture
def client():
    api_url = normalize_api_url(os.environ.get("ONTOCHIMP_API_URL"))
    assert api_url, "set ONTOCHIMP_API_URL"
    return OntochimpHttp(api_url)


def test_project_156_has_six_terms_and_at_least_one_model(client):
    result = client.retrieve_project_terms(156)

    assert result.project_key == 156
    assert result.count == 6
    assert len(result.terms) == 6
    assert len(result.models) >= 1
    for term in result.terms:
        assert term.term
        assert set(term.found_by) <= set(result.models)
        assert all(isinstance(found, bool) for found in term.found_by.values())


def test_a_key_that_does_not_exist_has_no_terms(client):
    result = client.retrieve_project_terms(2_147_483_000)

    assert (result.count, result.terms) == (0, ())

from datetime import UTC, datetime
from unittest.mock import Mock
from uuid import uuid4

import pytest
import requests

from openalex.adapters.secondary.openalex_dataset_store import OpenalexDatasetStore
from openalex.adapters.secondary.openalex_pubmed_catalog import PubmedCatalog
from openalex.adapters.secondary.openalex_source import OpenalexSource
from openalex.application.openalex_cited_works import fetch_cited_works
from openalex.domain.openalex_errors import OpenalexUnavailable, RequestBudgetExceeded
from openalex.domain.openalex_work import normalize_work
from pubmed.adapters.secondary.pubmed_dataset_store import PubmedDatasetStore

NOW = datetime(2026, 12, 5, tzinfo=UTC)


def work(key, year=2010, author="Ann Smith", refs=()):
    return {
        "id": f"https://openalex.org/{key}",
        "display_name": f"Work {key}",
        "publication_year": year,
        "referenced_works": [f"https://openalex.org/{r}" for r in refs],
        "authorships": [
            {
                "author": {
                    "id": f"https://openalex.org/A{key[1:]}",
                    "display_name": author,
                    "orcid": "https://orcid.org/0000-0001-2345-6789",
                }
            }
        ],
    }


def response(status, payload=None, **headers):
    return Mock(status_code=status, headers=headers, json=Mock(return_value=payload))


# -- the batch call ----------------------------------------------------------


def test_works_asks_for_the_ids_in_one_call_and_leaves_out_a_missing_work():
    session, budget = Mock(), Mock()
    session.get.return_value = response(200, {"results": [work("W2"), work("W1")]})
    source = OpenalexSource("private-key", session=session, sleeper=lambda _: None)
    found = source.works(["W2", "https://openalex.org/W1", "W3"], budget)
    assert sorted(w["id"] for w in found) == [
        "https://openalex.org/W1",
        "https://openalex.org/W2",
    ]
    [call] = session.get.call_args_list
    assert call.args[0] == (
        "https://api.openalex.org/works?filter=openalex:W1|W2|W3&per-page=200"
    )
    assert "private-key" not in call.args[0]
    assert call.kwargs["headers"]["Authorization"] == "Bearer private-key"
    assert budget.call_count == 1
    assert source.works([], budget) == [] and session.get.call_count == 1


def test_works_retries_a_rate_limit_and_waits_at_most_30_seconds():
    session, sleeper, budget = Mock(), Mock(), Mock()
    session.get.side_effect = [
        response(429, **{"Retry-After": "500"}),
        requests.Timeout("slow"),
        response(200, {"results": [work("W1")]}),
    ]
    source = OpenalexSource(session=session, sleeper=sleeper, interval=1.0)
    assert len(source.works(["W1"], budget)) == 1
    assert budget.call_count == 3
    delays = [call.args[0] for call in sleeper.call_args_list]
    assert 30 in delays and max(delays) == 30


def test_works_failures_are_actionable_errors():
    session = Mock()
    source = OpenalexSource(session=session, sleeper=lambda _: None)
    budget = Mock()
    session.get.return_value = response(503)
    with pytest.raises(OpenalexUnavailable, match="rate limited"):
        source.works(["W1"], budget)
    assert session.get.call_count == 3
    session.get.return_value = response(403)
    with pytest.raises(OpenalexUnavailable, match="credentials"):
        source.works(["W1"], budget)
    session.get.return_value = response(400)
    with pytest.raises(OpenalexUnavailable, match="HTTP 400"):
        source.works(["W1"], budget)
    session.get.return_value = response(200, {"results": [{"id": "broken"}]})
    with pytest.raises(OpenalexUnavailable, match="invalid work list"):
        source.works(["W1"], budget)
    session.get.return_value = response(200, {"meta": {}})
    with pytest.raises(OpenalexUnavailable, match="invalid work list"):
        source.works(["W1"], budget)
    # A 404 on the list is a wrong request: no work is taken as missing.
    session.get.return_value = response(404)
    with pytest.raises(OpenalexUnavailable, match="HTTP 404"):
        source.works(["W1"], budget)
    with pytest.raises(ValueError, match="At most 50"):
        source.works([f"W{n}" for n in range(51)], budget)
    with pytest.raises(ValueError):
        source.works(["not-a-work"], budget)


def test_works_stops_when_the_budget_refuses_a_request():
    session = Mock()
    source = OpenalexSource(session=session, sleeper=lambda _: None)

    def refuse():
        raise RequestBudgetExceeded("allowance reached")

    with pytest.raises(RequestBudgetExceeded):
        source.works(["W1"], refuse)
    session.get.assert_not_called()


# -- the use case, on a real temporary catalog ------------------------------


class Source:
    """OpenAlex holds every work but the ``missing`` ones."""

    def __init__(self, missing=(), fail_after=None, error=None):
        self.calls: list[list[str]] = []
        self.missing = set(missing)
        self.fail_after = fail_after
        self.error = error or OpenalexUnavailable(
            "OpenAlex unavailable or rate limited"
        )

    def works(self, ids, before_request):
        before_request()
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise self.error
        self.calls.append(list(ids))
        return [work(i, year=2000 + int(i[1:])) for i in ids if i not in self.missing]


def seed(dataset):
    """Paper 1 (W100) cites W1..W5, paper 2 (W200) cites W4..W7 and W100;
    paper 3 was never matched. W100 and W200 are in ``works`` already."""
    store = OpenalexDatasetStore(dataset)
    store.ensure()
    store.save(
        "works",
        [
            normalize_work(work("W100", refs=[f"W{n}" for n in range(1, 6)]), "t"),
            normalize_work(
                work("W200", refs=[f"W{n}" for n in range(4, 8)] + ["W100"]), "t"
            ),
        ],
    )
    store.save(
        "paper_enrichments",
        [
            {
                "pmid": "1",
                "status": "enriched",
                "work_id": "W100",
                "contract_version": 1,
            },
            {
                "pmid": "2",
                "status": "enriched",
                "work_id": "W200",
                "contract_version": 1,
            },
            {"pmid": "3", "status": "no_match", "contract_version": 1},
        ],
    )
    return store


def snapshot(dataset):
    return dataset.describe("works", namespace="openalex").snapshot_id


def test_fetches_each_cited_work_once_and_records_the_missing_ones(dataset):
    store = seed(dataset)
    source = Source(missing={"W6"})
    report = fetch_cited_works(
        store, source, max_requests=10, batch_size=3, clock=lambda: NOW, log=Mock()
    )
    # W1..W7 are cited; W100 is cited too but is already in works.
    assert (report.referenced, report.present, report.to_fetch) == (8, 1, 7)
    assert report.calls_estimate == 3 and report.requests == 3
    assert source.calls == [["W1", "W2", "W3"], ["W4", "W5", "W6"], ["W7"]]
    assert (report.fetched, report.missing) == (6, 1)
    assert (report.works_written, report.missing_written) == (6, 1)
    stored = {row["work_id"]: row for row in store.rows("works")}
    assert set(stored) == {"W1", "W2", "W3", "W4", "W5", "W7", "W100", "W200"}
    assert stored["W4"]["publication_year"] == 2004
    assert stored["W4"]["authorships"][0]["orcid"].endswith("6789")
    assert [row["work_id"] for row in store.rows("missing_works")] == ["W6"]

    # A re-run fetches nothing and writes nothing.
    before = snapshot(dataset)
    again = fetch_cited_works(store, Source(), max_requests=10, log=Mock())
    assert (again.to_fetch, again.requests, again.works_written) == (0, 0, 0)
    assert again.known_missing == 1 and again.missing_written == 0
    assert snapshot(dataset) == before

    # --retry-missing asks for the missing work again, and only for it.
    retry = Source()
    found = fetch_cited_works(
        store, retry, max_requests=10, retry_missing=True, log=Mock()
    )
    assert retry.calls == [["W6"]] and found.works_written == 1


def test_the_papers_scope_the_cited_works(dataset):
    store = seed(dataset)
    source = Source()
    report = fetch_cited_works(store, source, max_requests=10, pmids=["2"], log=Mock())
    assert report.citing_works == 1 and report.papers == 1
    assert source.calls == [["W4", "W5", "W6", "W7"]]
    nothing = fetch_cited_works(store, Source(), max_requests=10, pmids=[], log=Mock())
    assert nothing.referenced == 0 and nothing.requests == 0


def test_a_dry_run_and_an_estimate_above_the_allowance_make_no_call(dataset):
    store = seed(dataset)
    source = Source()
    dry = fetch_cited_works(store, source, max_requests=1, dry_run=True, log=Mock())
    assert dry.to_fetch == 7 and dry.calls_estimate == 1 and source.calls == []
    with pytest.raises(RequestBudgetExceeded, match="2 calls are needed"):
        fetch_cited_works(store, source, max_requests=1, batch_size=5, log=Mock())
    assert source.calls == [] and store.rows("missing_works") == []
    with pytest.raises(ValueError):
        fetch_cited_works(store, source, max_requests=1, batch_size=51, log=Mock())


def test_an_interrupted_run_keeps_what_it_fetched_and_the_next_run_goes_on(dataset):
    store = seed(dataset)
    failing = Source(fail_after=1)
    report = fetch_cited_works(
        store, failing, max_requests=10, batch_size=3, flush_every=1000, log=Mock()
    )
    assert "unavailable" in report.stopped
    assert report.works_written == 3 and failing.calls == [["W1", "W2", "W3"]]
    rest = Source()
    after = fetch_cited_works(store, rest, max_requests=10, batch_size=3, log=Mock())
    assert after.to_fetch == 4 and rest.calls == [["W4", "W5", "W6"], ["W7"]]


def test_an_unexpected_error_keeps_the_works_fetched_before_it(dataset):
    store = seed(dataset)
    failing = Source(fail_after=1, error=KeyError("id"))
    with pytest.raises(KeyError):
        fetch_cited_works(
            store, failing, max_requests=10, batch_size=3, flush_every=1000, log=Mock()
        )
    assert {row["work_id"] for row in store.rows("works")} >= {"W1", "W2", "W3"}
    assert store.rows("missing_works") == []
    rest = Source()
    after = fetch_cited_works(store, rest, max_requests=10, batch_size=3, log=Mock())
    assert after.to_fetch == 4 and rest.calls == [["W4", "W5", "W6"], ["W7"]]


def test_a_failed_refresh_keeps_its_work_and_its_cited_works(dataset):
    store = seed(dataset)
    store.save("works", [normalize_work(work("W300", refs=["W8"]), "t")])
    store.save(
        "paper_enrichments",
        [
            # A refresh failed after a match: the work of the match stays.
            {"pmid": "4", "status": "failed", "work_id": "W300", "contract_version": 1},
            # A first lookup failed: no work.
            {"pmid": "5", "status": "failed", "contract_version": 1},
        ],
    )
    source = Source()
    report = fetch_cited_works(
        store, source, max_requests=10, pmids=["4", "5"], log=Mock()
    )
    assert report.citing_works == 1 and source.calls == [["W8"]]


def test_the_allowance_counts_retries_and_stops_the_run(dataset):
    store = seed(dataset)

    class Retrying(Source):
        def works(self, ids, before_request):
            before_request()  # a first attempt that failed and was retried
            return super().works(ids, before_request)

    source = Retrying()
    report = fetch_cited_works(store, source, max_requests=3, batch_size=3, log=Mock())
    assert report.requests == 3 and "allowance" in report.stopped
    assert report.works_written == 3


def test_catalog_members_without_the_pubmed_tables_is_a_clear_error(dataset):
    from openalex.domain.openalex_errors import EnrichmentNotFound

    with pytest.raises(EnrichmentNotFound, match="PubMed dataset is unavailable"):
        PubmedCatalog(dataset).members(str(uuid4()))


def test_catalog_members_and_the_pdf_filter(dataset):
    pubmed = PubmedDatasetStore(dataset)
    pubmed.ensure()
    query = str(uuid4())
    pubmed.save(
        "queries",
        [
            {
                "query_id": query,
                "query": "solitude",
                "created_at": "2026-12-05T00:00:00+00:00",
                "contract_version": 1,
            }
        ],
    )
    pubmed.save("papers", [{"pmid": p, "title": p} for p in ("1", "2")])
    pubmed.save("query_papers", [{"query_id": query, "pmid": p} for p in ("1", "2")])
    columns = dataset.describe("artifacts", namespace="pubmed").columns
    artifact = dict.fromkeys(c.name for c in columns) | {
        "artifact_id": "a1",
        "pmid": "2",
        "status": "ready",
        "content_sha256": "sha",
        "contract_version": 1,
    }
    dataset.write("artifacts", [artifact], namespace="pubmed", mode="upsert")
    catalog = PubmedCatalog(dataset)
    assert catalog.members(query) == ["1", "2"]
    assert catalog.members(query, with_pdf=True) == ["2"]
    from openalex.domain.openalex_errors import EnrichmentNotFound

    with pytest.raises(EnrichmentNotFound):
        catalog.members(str(uuid4()))

from copy import deepcopy
from hashlib import sha256
from typing import ClassVar

import pytest

from pubmed.application.pubmed_service import PubmedService
from pubmed.domain.pubmed_errors import (
    AcquisitionError,
    FullTextUnavailable,
    RequestAlreadyClaimed,
)


class MemoryStore:
    keys: ClassVar[dict] = {
        "queries": ("query_id",),
        "papers": ("pmid",),
        "query_papers": ("query_id", "pmid"),
        "artifacts": ("artifact_id",),
        "run_requests": ("request_id",),
        "schedules": ("schedule_id",),
        "backfills": ("backfill_id",),
    }

    def __init__(self):
        self.tables = {name: {} for name in self.keys}

    def rows(self, table, **filters):
        return [
            deepcopy(row)
            for row in self.tables[table].values()
            if all(row.get(k) == v for k, v in filters.items())
        ]

    def save(self, table, records):
        for row in records:
            self.tables[table][tuple(row[k] for k in self.keys[table])] = deepcopy(row)

    def claim(self, request_id, run_id):
        row = self.rows("run_requests", request_id=request_id)[0]
        if row["status"] != "pending":
            raise RequestAlreadyClaimed(request_id)
        row.update(status="running", run_id=run_id)
        self.save("run_requests", [row])
        return row

    def update_schedule(self, schedule_id, change):
        from pubmed.domain.pubmed_errors import PublicationNotFound

        rows = self.rows("schedules", schedule_id=schedule_id)
        if not rows:
            raise PublicationNotFound(schedule_id)
        row = change(rows[0])
        self.save("schedules", [row])
        return row

    def update_backfill(self, backfill_id, change):
        row = change(self.rows("backfills", backfill_id=backfill_id)[0])
        self.save("backfills", [row])
        return deepcopy(row)

    def create_request(self, row):
        existing = self.rows("run_requests", request_id=row["request_id"])
        if existing:
            return existing[0]
        self.save("run_requests", [row])
        return deepcopy(row)

    def recent_requests(self, limit=100):
        return sorted(
            self.rows("run_requests"), key=lambda r: r["requested_at"], reverse=True
        )[:limit]

    def members(self, query_id, pmids=None, limit=1001):
        return [
            r
            for r in self.rows("query_papers", query_id=query_id)
            if pmids is None or r["pmid"] in pmids
        ][:limit]

    def member_count(self, query_id):
        return len(self.rows("query_papers", query_id=query_id))

    def member_downloads(self, query_id):
        papers = {p["pmid"]: p for p in self.rows("papers")}
        ready = {
            a["pmid"]
            for a in self.rows("artifacts", status="ready", contract_version=1)
        }
        return [
            {
                "pmid": m["pmid"],
                "pmcid": papers.get(m["pmid"], {}).get("pmcid", ""),
                "ready": m["pmid"] in ready,
            }
            for m in sorted(
                self.rows("query_papers", query_id=query_id), key=lambda m: m["pmid"]
            )
        ]

    def rows_for_pmids(self, table, pmids):
        return [r for r in self.rows(table) if r["pmid"] in pmids]

    def delete_schedule(self, schedule_id):
        from pubmed.domain.pubmed_errors import PublicationNotFound

        if self.tables["schedules"].pop((schedule_id,), None) is None:
            raise PublicationNotFound(schedule_id)


class MemoryStorage:
    def __init__(self):
        self.files = {}

    def put_object(self, prefix, key, content):
        self.files[prefix, key] = content

    def get_object(self, prefix, key):
        if (prefix, key) not in self.files:
            raise FileNotFoundError(key)
        return self.files[prefix, key]


def fake_paper(pmid):
    return {
        "pmid": pmid,
        "pmcid": "PMC" + pmid,
        "title": "Paper " + pmid,
        "doi": "",
        "journal": "",
        "publication_date": "",
        "authors": [],
    }


class FakeSource:
    """PMC matches in sort order; pages and counts them like ESearch."""

    def __init__(self, pmids=("1", "2")):
        self.calls = []
        self.searches = []
        self.fail = set()
        self.pmids = list(pmids)
        self.error = None

    def search(self, parameters, start=0, limit=100):
        self.searches.append((dict(parameters), start, limit))
        if self.error:
            raise self.error
        return len(self.pmids), [
            fake_paper(p) for p in self.pmids[start : start + limit]
        ]

    def count(self, parameters):
        self.searches.append((dict(parameters), 0, 0))
        if self.error:
            raise self.error
        return len(self.pmids)

    def download(self, pmcid):
        self.calls.append(pmcid)
        if pmcid in self.fail:
            raise FullTextUnavailable("No PDF")
        return b"%PDF-1.7 " + pmcid.encode(), {
            "version": pmcid + ".1",
            "source_url": "https://example.test/paper.pdf",
        }


@pytest.fixture
def service():
    return PubmedService(MemoryStore(), FakeSource(), MemoryStorage())


def queue(service):
    query = service.search({"query": "solitude"})["query"]
    return service.submit({"query_id": query["query_id"]})


def test_search_only_saves_metadata_and_queue_is_durable(service):
    row = queue(service)
    assert row["status"] == "pending"
    assert not service.source.calls
    assert not service.storage.files
    assert len(service.queries()) == 1
    assert len(service.papers(row["query_id"])) == 2


@pytest.mark.parametrize(
    "payload",
    [
        {"query": " "},
        {"query": "q", "max_results": -1},
        {"query": "q", "max_results": 1001},
        {"query": "q", "start_date": "2026-02-30"},
        {"query": "q", "start_date": "2026-05-01", "end_date": "2026-01-01"},
        {"query": "q", "unknown": True},
        {"query": "q", "sort": "invalid"},
    ],
)
def test_invalid_searches_execute_protovalidate_before_acquisition(service, payload):
    with pytest.raises(ValueError):
        service.search(payload)
    assert not service.store.rows("queries")


def test_publication_is_deduplicated_across_queries(service):
    first, second = queue(service), queue(service)
    service.execute(first["request_id"], "run-1")
    service.execute(second["request_id"], "run-2")
    assert len(service.store.rows("artifacts")) == 2
    assert len(service.source.calls) == 2
    for artifact in service.store.rows("artifacts"):
        content = service.storage.get_object(
            artifact["storage_prefix"], artifact["storage_key"]
        )
        assert artifact["content_sha256"] == sha256(content).hexdigest()
    assert len(service.papers(second["query_id"])[0]["artifacts"]) == 1


def test_partial_failure_is_visible_and_retry_only_requests_remaining(service):
    service.source.fail = {"PMC2"}
    request = queue(service)
    finished = service.execute(request["request_id"], "run-1")
    assert finished["status"] == "partial"
    assert finished["outcomes"]["2"]["status"] == "unavailable"
    retry = service.retry(request["request_id"])
    assert retry["pmids"] == ["2"]
    service.source.fail.clear()
    assert service.execute(retry["request_id"], "run-2")["status"] == "succeeded"
    assert service.source.calls == ["PMC1", "PMC2", "PMC2"]


def test_storage_failure_never_publishes_ready(service):
    def fail(*args):
        raise AcquisitionError("Storage unavailable")

    service.storage.put_object = fail
    result = service.execute(queue(service)["request_id"], "run")
    assert result["status"] == "failed"
    assert not service.store.rows("artifacts")


def test_same_request_cannot_be_claimed_twice(service):
    row = queue(service)
    service.execute(row["request_id"], "run-1")
    with pytest.raises(RequestAlreadyClaimed):
        service.execute(row["request_id"], "run-2")


def test_cannot_request_papers_outside_the_query(service):
    query = service.search({"query": "q"})["query"]
    with pytest.raises(ValueError):
        service.submit({"query_id": query["query_id"], "pmids": ["999"]})


def test_failure_sensor_does_not_overwrite_another_run_or_terminal_status(service):
    row = queue(service)
    service.store.claim(row["request_id"], "owner")
    service.fail(row["request_id"], "foreign run failure", "other")
    assert (
        service.one("run_requests", request_id=row["request_id"])["status"] == "running"
    )
    service.fail(row["request_id"], "process died", "owner")
    assert (
        service.one("run_requests", request_id=row["request_id"])["status"] == "failed"
    )


def test_search_saves_the_query_as_typed_with_the_first_100_matches():
    service = PubmedService(
        MemoryStore(), FakeSource([str(i) for i in range(1, 251)]), MemoryStorage()
    )
    found = service.search({"query": "solitude", "max_results": 7})
    query = found["query"]
    # The PMC filter belongs to the source; the saved search keeps the user's text.
    assert query["query"] == "solitude" and query["max_results"] == 0
    assert query["total"] == 250 and found["loaded"] == 100 and found["truncated"]
    assert service.source.searches[-1][1:] == (0, 100)
    assert service.store.member_count(query["query_id"]) == 100


def test_show_more_adds_the_next_matches_to_the_same_search():
    service = PubmedService(
        MemoryStore(), FakeSource([str(i) for i in range(1, 251)]), MemoryStorage()
    )
    query_id = service.search({"query": "solitude"})["query"]["query_id"]
    more = service.show_more(query_id)
    assert [p["pmid"] for p in more["papers"]] == [str(i) for i in range(101, 201)]
    assert more["loaded"] == 200 and more["truncated"]
    assert service.source.searches[-1][0]["query"] == "solitude"
    last = service.show_more(query_id)
    assert last["loaded"] == 250 and not last["truncated"]
    rows = service.store.rows("query_papers", query_id=query_id)
    assert len(rows) == len({r["pmid"] for r in rows}) == 250
    assert len(service.queries()) == 1


def test_show_more_does_not_duplicate_membership_when_pubmed_shifts():
    service = PubmedService(
        MemoryStore(), FakeSource([str(i) for i in range(1, 151)]), MemoryStorage()
    )
    query_id = service.search({"query": "solitude"})["query"]["query_id"]
    # A new paper at the top moves paper 100 onto the next page.
    service.source.pmids.insert(0, "999")
    more = service.show_more(query_id)
    assert more["papers"][0]["pmid"] == "100"
    rows = service.store.rows("query_papers", query_id=query_id)
    assert len(rows) == len({r["pmid"] for r in rows}) == 150
    assert more["loaded"] == 150 and more["query"]["total"] == 151


def test_show_more_stops_at_the_preview_limit():
    service = PubmedService(
        MemoryStore(), FakeSource([str(i) for i in range(1, 1201)]), MemoryStorage()
    )
    query_id = service.search({"query": "solitude"})["query"]["query_id"]
    for _ in range(9):
        loaded = service.show_more(query_id)["loaded"]
    assert loaded == 1000
    with pytest.raises(ValueError, match="at most 1000 papers"):
        service.show_more(query_id)


def test_old_searches_load_but_cannot_show_more(service):
    old = {
        "query_id": "11111111-1111-1111-1111-111111111111",
        "query": "solitude",
        "start_date": "",
        "end_date": "",
        "sort": "relevance",
        "max_results": 100,
        "total": 890,
        "created_at": "2026-09-17T10:00:00+00:00",
        "contract_version": 1,
    }
    service.store.save("queries", [old])
    service.store.save("query_papers", [{"query_id": old["query_id"], "pmid": "1"}])
    service.store.save("papers", [fake_paper("1")])
    assert [p["pmid"] for p in service.papers(old["query_id"])] == ["1"]
    with pytest.raises(ValueError, match="Run it again"):
        service.show_more(old["query_id"])
    assert not service.source.searches


def test_count_returns_pmc_matches_and_saves_nothing(service):
    counted = service.count({"query": "solitude", "start_date": "2020-01-01"})
    assert counted == {
        "query": "solitude",
        "start_date": "2020-01-01",
        "end_date": "",
        "total": 2,
    }
    assert not service.store.rows("queries")


@pytest.mark.parametrize(
    "payload",
    [
        {"query": " "},
        {"query": "q", "max_results": 100},
        {"query": "q", "start_date": "2026-05-01", "end_date": "2026-01-01"},
    ],
)
def test_count_rejects_invalid_input_before_pubmed(service, payload):
    with pytest.raises(ValueError):
        service.count(payload)
    assert not service.source.searches

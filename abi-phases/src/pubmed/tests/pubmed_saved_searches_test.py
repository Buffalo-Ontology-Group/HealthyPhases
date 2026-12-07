import ast
import pickle
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from pubmed.adapters.secondary.pubmed_dataset_store import PubmedDatasetStore
from pubmed.application import pubmed_saved_searches
from pubmed.application.pubmed_saved_searches import PubmedSavedSearches, list_pmids
from pubmed.application.pubmed_service import PubmedService
from pubmed.domain.pubmed_errors import (
    AcquisitionError,
    MissingSummary,
    PublicationNotFound,
    RefreshIncomplete,
)
from pubmed.tests.pubmed_backfills_test import RangeSource
from pubmed.tests.pubmed_service_test import MemoryStorage, MemoryStore, fake_paper

# The last download attempt of the 65 Solitude papers with no PDF.
LAST_ATTEMPT = datetime(2026, 12, 3, 10, 0, tzinfo=UTC)


class Clock:
    def __init__(self, now=LAST_ATTEMPT + timedelta(days=2)):
        self.now = now

    def __call__(self):
        return self.now


class FlakySource(RangeSource):
    """Fails one ranged ESearch call or one ESummary call, once.

    ``missing`` PMIDs have no summary; ``down`` makes every ESummary call fail.
    """

    def __init__(self, count):
        super().__init__(count)
        self.fail_range_call = None
        self.fail_summary_call = None
        self.missing = set()
        self.down = False

    def search_ids(self, parameters, lower=None, upper=None, limit=200):
        if lower is not None and len(self.pages) == self.fail_range_call:
            self.fail_range_call = None
            raise AcquisitionError("NCBI request failed after three attempts")
        return super().search_ids(parameters, lower, upper, limit)

    def summaries(self, ids):
        if self.down:
            raise AcquisitionError("NCBI request failed after three attempts")
        if len(self.summary_calls) == self.fail_summary_call:
            self.fail_summary_call = None
            raise AcquisitionError("NCBI request failed after three attempts")
        for pmid in ids:
            if pmid in self.missing:
                self.summary_calls.append(list(ids))
                raise MissingSummary(pmid, f"Missing PubMed summary for PMID {pmid}")
        return super().summaries(ids)


def setup(count=5, clock=None, store=None):
    publisher = PubmedService(
        store or MemoryStore(), FlakySource(count), MemoryStorage()
    )
    searches = PubmedSavedSearches(publisher, clock or Clock())
    query = searches.track({"query": "solitude"})
    return publisher, searches, query


def run_all(publisher):
    for request in publisher.store.rows("run_requests", status="pending"):
        publisher.execute(request["request_id"], "run-" + request["request_id"])


def set_attempt_time(publisher, when):
    for request in publisher.store.rows("run_requests"):
        request["finished_at"] = when.isoformat()
        publisher.store.save("run_requests", [request])


def members(publisher, query_id):
    rows = publisher.store.rows("query_papers", query_id=query_id)
    assert len(rows) == len({r["pmid"] for r in rows})
    return sorted((r["pmid"] for r in rows), key=int)


def queued(publisher):
    return sorted(
        (p for r in publisher.store.rows("run_requests") for p in r["pmids"]), key=int
    )


def test_track_saves_one_search_and_calls_no_pubmed():
    publisher, _, query = setup()
    assert publisher.store.rows("queries") == [query]
    assert query["query"] == "solitude" and query["total"] == 0
    assert query["max_results"] == 0 and query["sort"] == "relevance"
    assert not publisher.source.pages and not publisher.source.summary_calls
    assert not publisher.store.rows("query_papers")


@pytest.mark.parametrize(
    "payload",
    [
        {"query": " "},
        {"query": "q", "max_results": 100},
        {"query": "q", "start_date": "2026-05-01", "end_date": "2026-01-01"},
    ],
)
def test_track_rejects_invalid_input(payload):
    publisher, searches, _ = setup()
    with pytest.raises(ValueError):
        searches.track(payload)
    assert len(publisher.store.rows("queries")) == 1


def test_track_keeps_the_dates():
    _, searches, _ = setup()
    query = searches.track(
        {"query": "q", "start_date": "2020-01-01", "end_date": "2024-12-31"}
    )
    assert (query["start_date"], query["end_date"]) == ("2020-01-01", "2024-12-31")


def test_refresh_adds_all_matches_and_queues_their_downloads():
    publisher, searches, query = setup(5)
    result = searches.refresh(query["query_id"])
    assert result == {
        "query_id": query["query_id"],
        "matches": 5,
        "members_added": 5,
        "members_skipped": [],
        "downloads_queued": 5,
        "waiting_for_retry": 0,
        "in_progress": 0,
        "request_ids": result["request_ids"],
    }
    assert len(result["request_ids"]) == 1
    assert members(publisher, query["query_id"]) == ["1", "2", "3", "4", "5"]
    assert publisher.one("queries", query_id=query["query_id"])["total"] == 5
    assert queued(publisher) == ["1", "2", "3", "4", "5"]
    # A refresh never makes a new saved search.
    assert len(publisher.store.rows("queries")) == 1


def test_second_refresh_adds_and_queues_nothing_while_downloads_wait():
    publisher, searches, query = setup(5)
    searches.refresh(query["query_id"])
    again = searches.refresh(query["query_id"])
    assert again["members_added"] == again["downloads_queued"] == 0
    assert again["request_ids"] == [] and again["matches"] == 5
    assert len(publisher.store.rows("run_requests")) == 1


def test_second_refresh_after_downloads_adds_only_the_new_paper():
    publisher, searches, query = setup(5)
    searches.refresh(query["query_id"])
    run_all(publisher)
    assert searches.refresh(query["query_id"])["downloads_queued"] == 0
    publisher.source.ids.append("6")
    result = searches.refresh(query["query_id"])
    assert (result["matches"], result["members_added"]) == (6, 1)
    assert result["downloads_queued"] == 1
    assert publisher.store.rows("run_requests", status="pending")[0]["pmids"] == ["6"]
    # Only the new paper needed a summary.
    assert publisher.source.summary_calls[-1] == ["6"]
    assert len(publisher.store.rows("queries")) == 1


def test_paper_ready_in_another_search_is_added_but_not_downloaded():
    publisher, searches, query = setup(3)
    other = publisher.search({"query": "loneliness"})["query"]
    request = publisher.submit({"query_id": other["query_id"], "pmids": ["1"]})
    publisher.execute(request["request_id"], "run-1")
    downloads = len(publisher.source.calls)
    summaries = len(publisher.source.summary_calls)
    result = searches.refresh(query["query_id"])
    assert result["members_added"] == 3 and result["downloads_queued"] == 2
    assert members(publisher, query["query_id"]) == ["1", "2", "3"]
    assert queued(publisher) == ["1", "2", "3"]  # 1 from the other search only
    run_all(publisher)
    assert len(publisher.source.calls) == downloads + 2
    # The other search saved papers 1 and 2 with a PMCID: only 3 needs a summary.
    assert publisher.source.summary_calls[summaries:] == [["3"]]


def test_paper_with_no_pdf_waits_30_days_with_a_fixed_clock():
    clock = Clock()
    publisher, searches, query = setup(3, clock)
    publisher.source.fail = {"PMC2"}
    searches.refresh(query["query_id"])
    run_all(publisher)
    set_attempt_time(publisher, LAST_ATTEMPT)
    for days in (1, 29, 30):
        clock.now = LAST_ATTEMPT + timedelta(days=days)
        result = searches.refresh(query["query_id"])
        assert result["downloads_queued"] == 0, days
        assert result["waiting_for_retry"] == 1
    clock.now = LAST_ATTEMPT + timedelta(days=30, seconds=1)
    result = searches.refresh(query["query_id"])
    assert (result["downloads_queued"], result["waiting_for_retry"]) == (1, 0)
    assert publisher.store.rows("run_requests", status="pending")[0]["pmids"] == ["2"]
    # The new attempt starts a new 30-day wait.
    run_all(publisher)
    result = searches.refresh(query["query_id"])
    assert (result["downloads_queued"], result["waiting_for_retry"]) == (0, 1)


def test_paper_in_a_pending_or_running_request_is_not_queued_twice():
    publisher, searches, query = setup(3)
    other = publisher.search({"query": "loneliness"})["query"]
    pending = publisher.submit({"query_id": other["query_id"], "pmids": ["1"]})
    running = publisher.submit({"query_id": other["query_id"], "pmids": ["2"]})
    publisher.store.claim(running["request_id"], "run-2")
    result = searches.refresh(query["query_id"])
    assert result["downloads_queued"] == 1 and result["waiting_for_retry"] == 0
    assert result["in_progress"] == 2
    request = publisher.one("run_requests", request_id=result["request_ids"][0])
    assert request["pmids"] == ["3"]
    assert pending["status"] == "pending"


def test_interrupted_request_with_no_outcome_is_queued_again():
    publisher, searches, query = setup(2)
    request_id = searches.refresh(query["query_id"])["request_ids"][0]
    publisher.store.claim(request_id, "run-1")
    publisher.fail(request_id, "Publication interrupted", "run-1")
    assert searches.refresh(query["query_id"])["downloads_queued"] == 2


def test_more_than_1000_downloads_give_several_requests():
    publisher, searches, query = setup(2500)
    result = searches.refresh(query["query_id"])
    assert result["downloads_queued"] == 2500 and len(result["request_ids"]) == 3
    sizes = [
        len(publisher.one("run_requests", request_id=r)["pmids"])
        for r in result["request_ids"]
    ]
    assert sizes == [1000, 1000, 500]
    assert queued(publisher) == [str(i) for i in range(1, 2501)]


def test_listing_splits_pmid_ranges_above_the_esearch_limit():
    source = RangeSource(10_050)
    ids = list_pmids(source, {"query": "suicide"}, batch=200)
    assert ids == [str(i) for i in range(1, 10_051)]
    assert all(lower is not None for lower, _ in source.pages[1:])
    small = RangeSource(150)
    assert list_pmids(small, {"query": "q"}, batch=200) == [
        str(i) for i in range(1, 151)
    ]
    assert small.pages == [(None, None)]


def test_refresh_lists_with_ranges_above_the_listing_batch(monkeypatch):
    monkeypatch.setattr(pubmed_saved_searches, "LISTING_BATCH", 100)
    publisher, searches, query = setup(450)
    result = searches.refresh(query["query_id"])
    assert result["matches"] == result["members_added"] == 450
    assert any(lower is not None for lower, _ in publisher.source.pages)


def test_listing_failure_raises_a_clear_error_and_changes_nothing(monkeypatch):
    monkeypatch.setattr(pubmed_saved_searches, "LISTING_BATCH", 100)
    publisher, searches, query = setup(450)
    publisher.source.fail_range_call = 3
    with pytest.raises(AcquisitionError, match="Could not list the PubMed matches"):
        searches.refresh(query["query_id"])
    assert not publisher.store.rows("query_papers")
    assert not publisher.store.rows("run_requests")
    assert publisher.one("queries", query_id=query["query_id"])["total"] == 0
    result = searches.refresh(query["query_id"])
    assert result["members_added"] == result["downloads_queued"] == 450
    assert members(publisher, query["query_id"]) == [str(i) for i in range(1, 451)]
    assert len(publisher.store.rows("queries")) == 1


def test_summary_failure_keeps_earlier_papers_and_next_refresh_continues():
    publisher, searches, query = setup(450)
    publisher.source.fail_summary_call = 1  # the second batch of 200
    with pytest.raises(RefreshIncomplete, match="200 of 450 new papers") as raised:
        searches.refresh(query["query_id"])
    assert "The next refresh adds the others" in str(raised.value)
    assert len(members(publisher, query["query_id"])) == 200
    # The members added before the error are queued in the same refresh.
    assert raised.value.result["downloads_queued"] == 200
    assert queued(publisher) == [str(i) for i in range(1, 201)]
    assert publisher.one("queries", query_id=query["query_id"])["total"] == 450
    result = searches.refresh(query["query_id"])
    assert result["members_added"] == 250 and result["downloads_queued"] == 250
    assert result["in_progress"] == 200
    assert members(publisher, query["query_id"]) == [str(i) for i in range(1, 451)]
    assert queued(publisher) == [str(i) for i in range(1, 451)]
    assert len(publisher.store.rows("papers")) == 450


def test_pubmed_down_during_summaries_still_queues_current_members():
    publisher, searches, query = setup(3)
    publisher.store.save("papers", [fake_paper("1")])
    publisher.store.save("query_papers", [{"query_id": query["query_id"], "pmid": "1"}])
    publisher.source.down = True
    with pytest.raises(RefreshIncomplete, match="0 of 2 new papers") as raised:
        searches.refresh(query["query_id"])
    result = raised.value.result
    assert (result["members_added"], result["downloads_queued"]) == (0, 1)
    assert queued(publisher) == ["1"]
    assert members(publisher, query["query_id"]) == ["1"]
    publisher.source.down = False
    result = searches.refresh(query["query_id"])
    assert (result["members_added"], result["downloads_queued"]) == (2, 2)
    assert queued(publisher) == ["1", "2", "3"]


def test_pmid_with_no_summary_is_skipped_and_the_others_continue():
    publisher, searches, query = setup(450)
    publisher.source.missing = {"2", "300"}
    result = searches.refresh(query["query_id"])
    assert result["members_skipped"] == ["2", "300"]
    assert result["members_added"] == result["downloads_queued"] == 448
    assert "2" not in members(publisher, query["query_id"])
    # The skipped PMIDs are tried again at the next refresh.
    again = searches.refresh(query["query_id"])
    assert again["members_skipped"] == ["2", "300"] and again["members_added"] == 0
    publisher.source.missing = set()
    last = searches.refresh(query["query_id"])
    assert last["members_skipped"] == [] and last["members_added"] == 2
    assert last["downloads_queued"] == 2
    assert members(publisher, query["query_id"]) == [str(i) for i in range(1, 451)]


def test_member_with_no_pmcid_that_becomes_a_pmc_match_is_downloaded():
    publisher, searches, query = setup(3)
    publisher.store.save("papers", [dict(fake_paper("2"), pmcid="")])
    publisher.store.save("query_papers", [{"query_id": query["query_id"], "pmid": "2"}])
    publisher.source.ids = ["1", "3"]
    result = searches.refresh(query["query_id"])
    assert result["downloads_queued"] == 2 and publisher.source.summary_calls == [
        ["1", "3"]
    ]
    # PubMed Central now has paper 2 (an embargo ended).
    publisher.source.ids = ["1", "2", "3"]
    result = searches.refresh(query["query_id"])
    assert result["members_added"] == 0 and result["downloads_queued"] == 1
    assert publisher.source.summary_calls[-1] == ["2"]
    assert publisher.one("papers", pmid="2")["pmcid"] == "PMC2"
    assert queued(publisher) == ["1", "2", "3"]


def test_listing_raises_when_the_ranges_miss_many_papers():
    class Shrinking(RangeSource):
        def search_ids(self, parameters, lower=None, upper=None, limit=200):
            count, ids = super().search_ids(parameters, lower, upper, limit)
            return (count, ids) if lower is None else (min(count, 5), ids[:5])

    with pytest.raises(AcquisitionError, match="ranges gave"):
        list_pmids(Shrinking(450), {"query": "q"}, batch=100)


def test_refresh_errors_survive_pickling():
    missing = pickle.loads(pickle.dumps(MissingSummary("7", "No summary for 7")))
    assert (missing.pmid, str(missing)) == ("7", "No summary for 7")
    stopped = pickle.loads(pickle.dumps(RefreshIncomplete("Stopped", {"a": 1})))
    assert (str(stopped), stopped.result) == ("Stopped", {"a": 1})


def test_summaries_for_other_papers_are_an_error():
    publisher, searches, query = setup(3)
    publisher.source.summaries = lambda ids: [fake_paper("99")]
    with pytest.raises(AcquisitionError, match="summaries"):
        searches.refresh(query["query_id"])
    assert not publisher.store.rows("query_papers")


def test_paper_saved_with_no_pmcid_gets_a_new_summary():
    publisher, searches, query = setup(2)
    publisher.store.save(
        "papers", [dict(fake_paper("1"), pmcid=""), dict(fake_paper("2"))]
    )
    searches.refresh(query["query_id"])
    assert publisher.source.summary_calls == [["1"]]
    assert publisher.one("papers", pmid="1")["pmcid"] == "PMC1"


def test_member_with_no_pmcid_is_not_queued():
    publisher, searches, query = setup(2)
    publisher.source.summaries = lambda ids: [
        dict(fake_paper(p), pmcid="") for p in ids
    ]
    result = searches.refresh(query["query_id"])
    assert result["members_added"] == 2 and result["downloads_queued"] == 0


def test_refresh_of_an_unknown_search_raises_not_found():
    publisher, searches, _ = setup()
    with pytest.raises(PublicationNotFound):
        searches.refresh("11111111-1111-1111-1111-111111111111")
    assert not publisher.source.pages


def test_refresh_on_the_real_dataset(dataset):
    store = PubmedDatasetStore(dataset)
    store.ensure()
    clock = Clock()
    publisher, searches, query = setup(4, clock, store)
    publisher.source.fail = {"PMC3"}
    other = publisher.search({"query": "loneliness"})["query"]
    publisher.execute(
        publisher.submit({"query_id": other["query_id"], "pmids": ["1"]})["request_id"],
        "run-1",
    )
    result = searches.refresh(query["query_id"])
    assert (result["members_added"], result["downloads_queued"]) == (4, 3)
    assert {
        r["pmid"]: r["ready"] for r in store.member_downloads(query["query_id"])
    } == {
        "1": True,
        "2": False,
        "3": False,
        "4": False,
    }
    run_all(publisher)
    clock.now = datetime.now(UTC) + timedelta(days=1)
    again = searches.refresh(query["query_id"])
    assert (again["members_added"], again["downloads_queued"]) == (0, 0)
    assert again["waiting_for_retry"] == 1
    clock.now = datetime.now(UTC) + timedelta(days=31)
    assert searches.refresh(query["query_id"])["downloads_queued"] == 1
    assert len(store.rows("queries")) == 2


def test_pubmed_module_does_not_import_phase_v2():
    root = Path(pubmed_saved_searches.__file__).resolve().parents[1]
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            assert not any(n.split(".")[0] == "phases_v2" for n in names), path

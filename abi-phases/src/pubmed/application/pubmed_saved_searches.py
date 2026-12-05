"""Tracked saved searches: add only the new PMC matches, then queue downloads.

A refresh keeps one saved search up to date. It lists all PubMed Central
matches of the search with no limit, adds the papers that are not members yet,
and queues downloads for the members that need one. It never makes a new saved
search, so everything that holds the saved search sees it grow.

The last download attempt of a paper comes from ``run_requests``: the outcome
of each PMID and the time that its request finished. These rows already keep
the full download history, so no other table must stay in step with them.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from pubmed.application.pubmed_backfills import MAX_UID, halves
from pubmed.application.pubmed_service import PubmedService
from pubmed.contracts.pubmed_validation import validate
from pubmed.domain.pubmed_errors import AcquisitionError

# ESearch gives at most 10,000 identifiers in one call.
LISTING_BATCH = 10_000
# Number of PMIDs in one ESummary call.
SUMMARY_BATCH = 200
# A download request holds at most this many papers (PubmedService.submit).
REQUEST_BATCH = 1000
# A paper with no PDF is tried again only after this time.
RETRY_AFTER = timedelta(days=30)
ACTIVE_REQUESTS = {"pending", "running"}


def list_pmids(source: Any, search: dict, batch: int = LISTING_BATCH) -> list[str]:
    """All PMC PMIDs of a search, with no limit.

    Above ``batch`` matches, the listing splits the PMID range in halves until
    each part fits in one ESearch call, as full ingestion does.
    """
    total, ids = source.search_ids(search, limit=batch)
    if total <= batch:
        return ids
    found: list[str] = []
    ranges = [{"lower": 1, "upper": MAX_UID}]
    while ranges:
        interval = ranges.pop()
        count, ids = source.search_ids(
            search, interval["lower"], interval["upper"], batch
        )
        if count > batch:
            # Pop the lower half first, so the listing goes in PMID order.
            ranges.extend(reversed(halves(interval)))
        else:
            found.extend(ids)
    if len(found) != len(set(found)):
        raise AcquisitionError("PubMed returned a PMID in two ranges")
    return found


def chunks(items: list[str], size: int) -> list[list[str]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


class PubmedSavedSearches:
    def __init__(
        self, publisher: PubmedService, clock: Callable[[], datetime] | None = None
    ) -> None:
        self.publisher = publisher
        self.store = publisher.store
        self.clock = clock or (lambda: datetime.now(UTC))

    def track(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Save a search for a query and optional dates, with no members yet.

        This does not call PubMed. The first refresh adds the members and sets
        the total.
        """
        command = validate("CountMatches", payload)
        self.publisher._check_dates(command)
        query = dict(
            command,
            query_id=str(uuid4()),
            sort="relevance",
            max_results=0,
            total=0,
            created_at=self.clock().isoformat(),
            contract_version=1,
        )
        self.store.save("queries", [query])
        return query

    def refresh(self, query_id: str) -> dict[str, Any]:
        """Add the new PMC matches of a saved search and queue the downloads."""
        query = self.publisher.one("queries", query_id=query_id)
        try:
            matches = list_pmids(self.publisher.source, query, LISTING_BATCH)
        except AcquisitionError as exc:
            raise AcquisitionError(
                f"Could not list the PubMed matches of the saved search: {exc}. "
                "Nothing changed. The next refresh tries again."
            ) from exc
        members = {r["pmid"] for r in self.store.member_downloads(query_id)}
        new = sorted(set(matches) - members, key=int)
        try:
            self._add_members(query_id, new)
        except AcquisitionError as exc:
            raise AcquisitionError(
                f"Could not read the PubMed summaries of the new papers: {exc}. "
                "The papers added before the error stay. "
                "The next refresh adds the others."
            ) from exc
        self.store.save("queries", [dict(query, total=len(matches))])
        pmids, waiting = self._downloads_to_queue(query_id)
        request_ids = [
            self.publisher.submit({"query_id": query_id, "pmids": chunk})["request_id"]
            for chunk in chunks(pmids, REQUEST_BATCH)
        ]
        return {
            "query_id": query_id,
            "matches": len(matches),
            "members_added": len(new),
            "downloads_queued": len(pmids),
            "waiting_for_retry": waiting,
            "request_ids": request_ids,
        }

    def _add_members(self, query_id: str, pmids: list[str]) -> None:
        """Save the papers, then their membership, one batch at a time.

        Both tables are upserts by key. If a batch fails, the batches before it
        stay, and the next refresh sees them as members.
        """
        for batch in chunks(pmids, SUMMARY_BATCH):
            known = {
                p["pmid"]: p
                for p in self.store.rows_for_pmids("papers", batch)
                if p["pmcid"]
            }
            # A paper saved by a search before the PMC filter can lack its PMCID.
            missing = [p for p in batch if p not in known]
            papers = self.publisher.source.summaries(missing) if missing else []
            if {p["pmid"] for p in papers} != set(missing):
                raise AcquisitionError("PubMed gave summaries for other papers")
            self.store.save("papers", papers)
            self.store.save(
                "query_papers", [{"query_id": query_id, "pmid": p} for p in batch]
            )

    def _downloads_to_queue(self, query_id: str) -> tuple[list[str], int]:
        """The members to download now, and the number that wait for a retry.

        A member is downloaded when it has a PMCID, no ready PDF (from any saved
        search), no pending or running request, and no attempt in the last
        RETRY_AFTER.
        """
        active: set[str] = set()
        last_attempt: dict[str, datetime] = {}
        for request in self.store.rows("run_requests"):
            if request["status"] in ACTIVE_REQUESTS:
                active.update(request["pmids"])
                continue
            stamp = (
                request.get("finished_at")
                or request.get("started_at")
                or request.get("requested_at")
            )
            if not stamp:
                continue
            finished = datetime.fromisoformat(stamp)
            if finished.tzinfo is None:
                finished = finished.replace(tzinfo=UTC)
            for pmid in request.get("outcomes") or {}:
                if pmid not in last_attempt or last_attempt[pmid] < finished:
                    last_attempt[pmid] = finished
        now = self.clock()
        queue, waiting = [], 0
        for member in self.store.member_downloads(query_id):
            pmid = member["pmid"]
            if member["ready"] or not member["pmcid"] or pmid in active:
                continue
            if pmid in last_attempt and now - last_attempt[pmid] <= RETRY_AFTER:
                waiting += 1
            else:
                queue.append(pmid)
        return sorted(queue, key=int), waiting

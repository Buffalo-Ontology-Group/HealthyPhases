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
from pubmed.domain.pubmed_errors import (
    AcquisitionError,
    MissingSummary,
    RefreshIncomplete,
)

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
    # PubMed is live, so a few papers can come or go during the listing. A
    # larger difference means that the ranges missed papers.
    if abs(len(found) - total) > max(10, total // 100):
        raise AcquisitionError(
            f"PubMed gave {total} matches but the PMID ranges gave {len(found)}"
        )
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
        """Add the new PMC matches of a saved search and queue the downloads.

        Raises ``AcquisitionError`` if PubMed fails during the listing: then
        nothing changes. Raises ``RefreshIncomplete`` if PubMed fails while it
        gives the summaries: the downloads of the current members are queued
        first, and the error holds the result.
        """
        query = self.publisher.one("queries", query_id=query_id)
        try:
            matches = list_pmids(self.publisher.source, query, LISTING_BATCH)
        except AcquisitionError as exc:
            raise AcquisitionError(
                f"Could not list the PubMed matches of the saved search: {exc}. "
                "Nothing changed. The next refresh tries again."
            ) from exc
        pmcids = {r["pmid"]: r["pmcid"] for r in self.store.member_downloads(query_id)}
        new = sorted(set(matches) - pmcids.keys(), key=int)
        # A member with no PMCID that is now a PMC match needs a new summary.
        stale = sorted((p for p in matches if p in pmcids and not pmcids[p]), key=int)
        added, skipped, error = self._add_members(query_id, new, stale)
        self.store.save("queries", [dict(query, total=len(matches))])
        pmids, waiting, in_progress = self._downloads_to_queue(query_id)
        request_ids = [
            self.publisher.submit({"query_id": query_id, "pmids": chunk})["request_id"]
            for chunk in chunks(pmids, REQUEST_BATCH)
        ]
        result = {
            "query_id": query_id,
            "matches": len(matches),
            "members_added": added,
            "members_skipped": skipped,
            "downloads_queued": len(pmids),
            "waiting_for_retry": waiting,
            "in_progress": in_progress,
            "request_ids": request_ids,
        }
        if error:
            raise RefreshIncomplete(
                f"PubMed did not give the summaries of the new papers: {error}. "
                f"{added} of {len(new)} new papers were added and "
                f"{len(pmids)} downloads were queued. "
                "The next refresh adds the others.",
                result,
            ) from error
        return result

    def _add_members(
        self, query_id: str, new: list[str], stale: list[str]
    ) -> tuple[int, list[str], AcquisitionError | None]:
        """Save the papers, then their membership, one batch at a time.

        ``stale`` members get a new summary only. A PMID with no usable summary
        is skipped: it is not a member, and the next refresh tries it again.
        If PubMed fails for another reason, the adding stops and the error is
        returned. Both tables are upserts by key, so the batches saved before
        the error stay and are never duplicated.

        Returns the number of new members, the skipped PMIDs, and the error.
        """
        added, skipped = 0, []
        for batch in chunks(new + stale, SUMMARY_BATCH):
            known = {
                p["pmid"]
                for p in self.store.rows_for_pmids("papers", batch)
                if p["pmcid"]
            }
            # A paper saved by a search before the PMC filter can lack its PMCID.
            missing = [p for p in batch if p not in known]
            try:
                papers, bad = self._summaries(missing)
            except AcquisitionError as exc:
                return added, skipped, exc
            skipped += bad
            self.store.save("papers", papers)
            batch = [p for p in batch if p not in bad]
            self.store.save(
                "query_papers", [{"query_id": query_id, "pmid": p} for p in batch]
            )
            added += len(set(batch) & set(new))
        return added, skipped, None

    def _summaries(self, pmids: list[str]) -> tuple[list[dict], list[str]]:
        """Summaries of ``pmids``, and the PMIDs that PubMed has no summary for."""
        pending, bad = list(pmids), []
        while pending:
            try:
                papers = self.publisher.source.summaries(pending)
            except MissingSummary as exc:
                if exc.pmid not in pending:
                    raise
                bad.append(exc.pmid)
                pending.remove(exc.pmid)
                continue
            if {p["pmid"] for p in papers} != set(pending):
                raise AcquisitionError("PubMed gave summaries for other papers")
            return papers, bad
        return [], bad

    def _downloads_to_queue(self, query_id: str) -> tuple[list[str], int, int]:
        """The members to download now, and the numbers that wait.

        A member is downloaded when it has a PMCID, no ready PDF (from any saved
        search), no pending or running request, and no attempt in the last
        RETRY_AFTER, whatever its outcome (unavailable or failed). Returns the
        PMIDs to queue, the number that wait for a retry, and the number in a
        pending or running request.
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
        queue, waiting, in_progress = [], 0, 0
        for member in self.store.member_downloads(query_id):
            pmid = member["pmid"]
            if member["ready"] or not member["pmcid"]:
                continue
            if pmid in active:
                # No age limit: a long queue can keep a request pending for days.
                in_progress += 1
            elif pmid in last_attempt and now - last_attempt[pmid] <= RETRY_AFTER:
                waiting += 1
            else:
                queue.append(pmid)
        return sorted(queue, key=int), waiting, in_progress

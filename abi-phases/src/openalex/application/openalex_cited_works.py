"""Fetch the works that enriched papers cite, in batches, once each.

An enriched paper's work lists the OpenAlex ids of the works it cites
(``referenced_work_ids``). This use case fetches the ones that ``works`` does
not hold yet, ``MAX_IDS_PER_CALL`` ids a call, and stores them in ``works``.
An id that OpenAlex does not return (merged, deleted, never indexed) is stored
in ``missing_works``, so a re-run asks for it no more. A re-run therefore makes
no call and writes no row when nothing new is cited.

Before any call it gives its estimate (ids to fetch, calls) and stops when the
calls are above ``max_requests``. Every HTTP attempt, retries and redirects
included, counts against the same allowance: when it is used up, the run
writes what it has fetched and stops; the next run goes on from there. Any
other error also writes what was fetched before it, then goes up.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from openalex.application.openalex_ports import MAX_IDS_PER_CALL
from openalex.domain.openalex_errors import OpenalexUnavailable, RequestBudgetExceeded
from openalex.domain.openalex_matching import work_id
from openalex.domain.openalex_work import normalize_work

#: Ids (fetched or missing) kept before one write of each table.
FLUSH_EVERY = 500


@dataclass
class CitedWorksReport:
    """What a run did. ``to_fetch`` and ``calls_estimate`` are the estimate;
    ``requests`` the HTTP attempts made; ``stopped`` why a run ended early."""

    dry_run: bool = False
    papers: int | None = None
    citing_works: int = 0
    referenced: int = 0
    present: int = 0
    known_missing: int = 0
    to_fetch: int = 0
    calls_estimate: int = 0
    max_requests: int = 0
    requests: int = 0
    fetched: int = 0
    missing: int = 0
    works_written: int = 0
    missing_written: int = 0
    stopped: str = ""


def fetch_cited_works(
    store,
    source,
    *,
    max_requests: int,
    pmids: list[str] | None = None,
    retry_missing: bool = False,
    dry_run: bool = False,
    batch_size: int = MAX_IDS_PER_CALL,
    flush_every: int = FLUSH_EVERY,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    log: Callable[[str], None] = print,
) -> CitedWorksReport:
    """``pmids``: the enriched papers whose cited works are fetched; ``None``
    is every enriched paper. ``retry_missing``: ask again for the ids in
    ``missing_works``."""
    if not 1 <= batch_size <= MAX_IDS_PER_CALL:
        raise ValueError(f"batch_size must be between 1 and {MAX_IDS_PER_CALL}")
    if max_requests < 1:
        raise ValueError("max_requests must be 1 or more")
    report = CitedWorksReport(
        dry_run=dry_run,
        papers=None if pmids is None else len(pmids),
        max_requests=max_requests,
    )
    cited = store.cited_work_ids(pmids)
    report.citing_works = len({citing for citing, _ in cited})
    referenced = {work_id(ref) for _, ref in cited}
    report.referenced = len(referenced)
    present, missing = store.known_work_ids()
    report.present = len(referenced & present)
    report.known_missing = len((referenced & missing) - present)
    skip = present if retry_missing else present | missing
    to_fetch = sorted(referenced - skip)
    report.to_fetch = len(to_fetch)
    report.calls_estimate = math.ceil(len(to_fetch) / batch_size)
    log(
        f"Cited works: {report.referenced} referenced by {report.citing_works} "
        f"works, {report.present} present, {report.known_missing} known missing; "
        f"{report.to_fetch} to fetch in {report.calls_estimate} calls "
        f"(allowance {max_requests})"
    )
    if dry_run or not to_fetch:
        return report
    if report.calls_estimate > max_requests:
        raise RequestBudgetExceeded(
            f"{report.calls_estimate} calls are needed and the allowance is "
            f"{max_requests}; raise it or narrow the papers"
        )

    def spend():
        if report.requests >= max_requests:
            raise RequestBudgetExceeded(
                "HTTP request allowance reached; run again to go on"
            )
        report.requests += 1

    works: list[dict] = []
    absent: list[dict] = []

    def flush():
        # Works first: an id that is in ``works`` is never fetched again,
        # whatever ``missing_works`` says.
        if works:
            store.save("works", works)
            report.works_written += len(works)
        if absent:
            store.save("missing_works", absent)
            report.missing_written += len(absent)
        works.clear()
        absent.clear()

    try:
        for start in range(0, len(to_fetch), batch_size):
            batch = to_fetch[start : start + batch_size]
            now = clock().isoformat()
            found = {}
            for raw in source.works(batch, spend):
                key = work_id(raw["id"])
                if key in batch:
                    found[key] = raw
            normalized = [normalize_work(raw, now) for raw in found.values()]
            works.extend(normalized)
            absent.extend(
                {"work_id": key, "checked_at": now, "contract_version": 1}
                for key in batch
                if key not in found
            )
            report.fetched += len(found)
            report.missing += len(batch) - len(found)
            if len(works) + len(absent) >= flush_every:
                flush()
    except (OpenalexUnavailable, RequestBudgetExceeded) as exc:
        report.stopped = str(exc)
    finally:
        # Any other error goes up, but only after the works fetched before
        # it are written: the next run does not ask for them again.
        flush()
    log(
        f"Cited works: {report.fetched} fetched, {report.missing} missing, "
        f"{report.requests} requests"
        + (f"; stopped: {report.stopped}" if report.stopped else "")
    )
    return report

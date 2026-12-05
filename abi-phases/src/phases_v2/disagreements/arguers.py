"""Who argues each claim: the paper's authors, or the work it cites.

The model that reads a paper is never the arguer (#1257): a claim is argued by
the authors of its paper (``this_paper``), by the source the paper cites
(``cited``), or by no one the text names (``unattributed``). This stage gives
each claim of one model one ``arguers`` row, with names where the data has
them.

**Which claims.** The pass-1 arguments (``arguments``: claim id
``claim_id("argument", argument_id)``), and the relation claims and the
conditional statements of ``claims`` that a succeeded pair judgement names.

**The kind.** A pass-1 argument keeps the arguer of its ``arguments`` row. A
relation claim takes the reported flags of its pair judgements. Each
judgement gives the arguer again from the same quote, and the answers differ
(on production, 2026-12-05, 82 of 1,348 linked claims were cited in some
links and the paper's own in others), so a claim that any succeeded judgement
calls ``cited`` is ``cited``: a claim that a paper only reports is never shown
as the paper's own. A conditional statement is ``unattributed``
(``no_quote``): the prompt states it in its own words, with no quote, so
nothing shows who argues it, and the pair judgements cannot tell either.

**The names.**

- ``this_paper``: the paper's authors. OpenAlex ``authorships`` (name, author
  id, ORCID) when the paper has an OpenAlex work (``method`` ``openalex``),
  else the PubMed author names (``pubmed``). An uploaded PDF with no record
  keeps ``this_paper`` with no names (``no_author_record``).
- ``cited``: the citation as written (the pass-1 ``citation``; for a relation
  claim, the citations its quote writes). An author-year citation that names
  exactly one reference is matched against the works the citing paper cites
  (its OpenAlex ``referenced_work_ids`` held in ``openalex.works``): the work
  whose first author has the surname and whose year is the year, only when
  exactly one work matches (``reference_match``), and only once every work the
  paper cites is fetched (or known missing in OpenAlex). Otherwise the text
  stays, with the reason. A numbered citation ("[12]") stays text.

**Incremental.** Every row is built again from the stored data at each run (no
call), and a row is written only when its ``digest`` differs from the stored
one. A re-run on the same data writes nothing.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from phases_v2.disagreements.citations import (
    AUTHOR_ONLY,
    AUTHOR_YEAR,
    EMPTY,
    NUMBERED,
    citations_in,
    matching_works,
    parse_citation,
)
from phases_v2.disagreements.interfaces import (
    SOURCE_ARGUMENT,
    SOURCE_CONDITIONAL,
    SOURCE_RELATION,
    ArguerStore,
)
from phases_v2.identity import claim_id
from phases_v2.models.catalog import resolve

RESOLVER = "arguers_1"
THIS_PAPER = "this_paper"
CITED = "cited"
UNATTRIBUTED = "unattributed"
KINDS = (THIS_PAPER, CITED, UNATTRIBUTED)

OPENALEX = "openalex"
PUBMED = "pubmed"
REFERENCE_MATCH = "reference_match"
UNRESOLVED = "unresolved"
METHODS = (OPENALEX, PUBMED, REFERENCE_MATCH, UNRESOLVED)

#: Why a claim has no names.
NO_AUTHOR_RECORD = "no_author_record"  # this_paper: no PubMed or OpenAlex authors
NOT_NAMED = "unattributed"  # no one the text names
NO_QUOTE = "no_quote"  # a conditional statement: no text shows who argues it
NO_CITATION = "no_citation"  # cited, with no citation text
NUMBERED_CITATION = "numbered"  # "[12]": needs the reference list
NO_YEAR = "no_year"  # "Smith et al." with no year
SEVERAL_REFERENCES = "several_references"  # "(Smith, 2010; Lee, 2012)"
NO_REFERENCES = "no_references"  # the citing paper has no OpenAlex references
#: Some works the paper cites are not fetched yet (neither in openalex.works
#: nor in openalex.missing_works): a match is not certain.
REFERENCES_NOT_FETCHED = "references_not_fetched"
NO_MATCH = "no_match"  # no cited work has that first author and year
AMBIGUOUS = "ambiguous"  # several cited works have them
REASONS = (
    NO_AUTHOR_RECORD,
    NOT_NAMED,
    NO_QUOTE,
    NO_CITATION,
    NUMBERED_CITATION,
    NO_YEAR,
    SEVERAL_REFERENCES,
    NO_REFERENCES,
    REFERENCES_NOT_FETCHED,
    NO_MATCH,
    AMBIGUOUS,
)
_NO_REFERENCE_REASON = {
    EMPTY: NO_CITATION,
    NUMBERED: NUMBERED_CITATION,
    AUTHOR_ONLY: NO_YEAR,
}
#: Rows in one write of ``arguers``: one DuckLake commit each.
ROWS_PER_WRITE = 10_000
#: The columns the digest covers: all but ``digest`` and ``resolved_at``.
DIGEST_COLUMNS = (
    "claim_id",
    "source",
    "source_id",
    "paper_id",
    "chunk_id",
    "model_id",
    "kind",
    "kind_from",
    "cited_votes",
    "this_paper_votes",
    "citation",
    "citation_kind",
    "references",
    "cited_work_id",
    "cited_work_title",
    "cited_work_year",
    "authors",
    "author_names",
    "method",
    "unresolved_reason",
    "pmid",
    "paper_work_id",
    "resolver",
)


@dataclass
class ArguersReport:
    """What a run found, and what it wrote (0 in a dry run).

    ``with_names``: claims with at least one author name. ``unresolved``:
    claims with no names, by reason."""

    model_id: str
    dry_run: bool = False
    resolver: str = RESOLVER
    claims: int = 0
    by_source: dict[str, int] = field(default_factory=dict)
    by_kind: dict[str, int] = field(default_factory=dict)
    by_method: dict[str, int] = field(default_factory=dict)
    with_names: int = 0
    this_paper: int = 0
    this_paper_with_names: int = 0
    cited: int = 0
    cited_resolved: int = 0
    unresolved: dict[str, int] = field(default_factory=dict)
    changed: int = 0
    written: int = 0


def _authorships(authorships: list[dict] | None) -> list[dict[str, Any]]:
    return [
        {
            "name": a.get("name") or "",
            "author_id": a.get("author_id") or None,
            "orcid": a.get("orcid") or None,
        }
        for a in authorships or []
        if a.get("name")
    ]


def _paper_authors(record: dict | None) -> tuple[str, list[dict[str, Any]]]:
    """The method and the authors of a paper's own claims."""
    if record:
        authors = _authorships(record.get("authorships"))
        if authors:
            return OPENALEX, authors
        names = [n for n in record.get("pubmed_authors") or [] if n]
        if names:
            return PUBMED, [
                {"name": n, "author_id": None, "orcid": None} for n in names
            ]
    return UNRESOLVED, []


def resolve_citation(
    citation: str | None,
    record: dict | None,
    works: dict[str, dict],
    missing: frozenset[str] | set[str] = frozenset(),
) -> dict[str, Any]:
    """The cited work of one citation, among the works the citing paper
    cites. ``works``: the cited works stored; ``missing``: the ones OpenAlex
    did not return. A citation resolves only when every work the paper cites
    is in one of them: before that, a work still to fetch could match too.
    The fields of an ``arguers`` row: ``citation_kind``, ``references``,
    ``cited_work_*``, ``authors``, ``method``, ``unresolved_reason``."""
    parsed = parse_citation(citation)
    row: dict[str, Any] = {
        "citation_kind": parsed.kind,
        "references": None,
        "cited_work_id": None,
        "cited_work_title": None,
        "cited_work_year": None,
        "authors": [],
        "method": UNRESOLVED,
        "unresolved_reason": None,
    }
    if parsed.kind != AUTHOR_YEAR:
        row["unresolved_reason"] = _NO_REFERENCE_REASON[parsed.kind]
        return row
    cited_ids = (record or {}).get("referenced_work_ids") or []
    candidates = [works[w] for w in cited_ids if w in works]
    matches = [matching_works(ref, candidates) for ref in parsed.references]
    row["references"] = [
        {
            "surname": ref.surname,
            "year": ref.year,
            "work_ids": [w["work_id"] for w in found],
        }
        for ref, found in zip(parsed.references, matches)
    ]
    if len(parsed.references) > 1:
        row["unresolved_reason"] = SEVERAL_REFERENCES
    elif not cited_ids:
        row["unresolved_reason"] = NO_REFERENCES
    elif any(w not in works and w not in missing for w in cited_ids):
        row["unresolved_reason"] = REFERENCES_NOT_FETCHED
    elif not matches[0]:
        row["unresolved_reason"] = NO_MATCH
    elif len(matches[0]) > 1:
        row["unresolved_reason"] = AMBIGUOUS
    else:
        [work] = matches[0]
        row.update(
            cited_work_id=work["work_id"],
            cited_work_title=work.get("title") or None,
            cited_work_year=work.get("publication_year") or None,
            authors=_authorships(work.get("authorships")),
            method=REFERENCE_MATCH,
        )
    return row


def digest(row: dict[str, Any]) -> str:
    """A hash of the row's content, whatever the order of its keys."""
    content = {key: row.get(key) for key in DIGEST_COLUMNS}
    return hashlib.sha256(
        json.dumps(content, sort_keys=True, default=str).encode()
    ).hexdigest()


def arguer_row(
    claim: dict[str, Any],
    *,
    kind: str,
    kind_from: str,
    citation: str | None,
    votes: tuple[int, int],
    record: dict | None,
    works: dict[str, dict],
    model_id: str,
    missing: frozenset[str] | set[str] = frozenset(),
) -> dict[str, Any]:
    """One ``arguers`` row, with its digest (``resolved_at`` is set at
    write time)."""
    row: dict[str, Any] = {
        "claim_id": claim["claim_id"],
        "source": claim["source"],
        "source_id": claim["source_id"],
        "paper_id": claim["paper_id"],
        "chunk_id": claim.get("chunk_id"),
        "model_id": model_id,
        "kind": kind,
        "kind_from": kind_from,
        "cited_votes": votes[0],
        "this_paper_votes": votes[1],
        "citation": None,
        "citation_kind": None,
        "references": None,
        "cited_work_id": None,
        "cited_work_title": None,
        "cited_work_year": None,
        "authors": [],
        "method": UNRESOLVED,
        "unresolved_reason": None,
        "pmid": (record or {}).get("pmid") or None,
        "paper_work_id": (record or {}).get("work_id") or None,
        "resolver": RESOLVER,
    }
    if kind == THIS_PAPER:
        method, authors = _paper_authors(record)
        row.update(method=method, authors=authors)
        if not authors:
            row["unresolved_reason"] = NO_AUTHOR_RECORD
    elif kind == CITED:
        # Never the citing paper's authors: only the cited work's.
        row["citation"] = citation
        row.update(resolve_citation(citation, record, works, missing))
    else:
        row["unresolved_reason"] = (
            NO_QUOTE if claim["source"] == SOURCE_CONDITIONAL else NOT_NAMED
        )
    row["author_names"] = "; ".join(a["name"] for a in row["authors"]) or None
    validate_arguer(row)
    row["digest"] = digest(row)
    return row


def validate_arguer(row: dict[str, Any]) -> None:
    """The rules every row keeps; a broken one is a bug, so it raises."""
    if row["kind"] not in KINDS:
        raise ValueError(f"unknown arguer kind {row['kind']!r}")
    if row["method"] not in METHODS:
        raise ValueError(f"unknown method {row['method']!r}")
    if (row["method"] == UNRESOLVED) != bool(row["unresolved_reason"]):
        raise ValueError("an unresolved row needs a reason, and only it")
    if row["unresolved_reason"] and row["unresolved_reason"] not in REASONS:
        raise ValueError(f"unknown reason {row['unresolved_reason']!r}")
    if row["kind"] == CITED and row["method"] in (OPENALEX, PUBMED):
        raise ValueError("a cited claim never takes its paper's authors")
    if row["kind"] != CITED and (row["citation"] or row["cited_work_id"]):
        raise ValueError("only a cited claim has a citation")
    if (row["method"] == UNRESOLVED) != (not row["authors"]):
        raise ValueError("a resolved row has authors, and only it")


def _kind_from(*sources: str) -> str:
    return "+".join(s for s in sources if s)


def find_arguers(
    store: ArguerStore,
    *,
    model_id: str,
    dry_run: bool = False,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    log: Callable[[str], None] = print,
) -> ArguersReport:
    """Build the ``arguers`` rows of one model's claims and write the ones
    that changed. Makes no call."""
    model_id = resolve(model_id).model_id
    report = ArguersReport(model_id=model_id, dry_run=dry_run)
    votes = store.votes(model_id)
    claims: list[tuple[dict, str, str, str | None]] = []
    for argument in store.argument_claims(model_id):
        key = claim_id(SOURCE_ARGUMENT, argument["argument_id"])
        kind = CITED if votes.get(key, (0, 0))[0] else argument["arguer"]
        citation = None
        if kind == CITED:
            citation = argument.get("citation") or citations_in(argument.get("quote"))
        claim = {
            "claim_id": key,
            "source": SOURCE_ARGUMENT,
            "source_id": argument["argument_id"],
            "paper_id": argument["paper_id"],
            "chunk_id": argument.get("chunk_id"),
        }
        claims.append(
            (
                claim,
                kind,
                _kind_from("arguments", "pair_judgements" if key in votes else ""),
                citation,
            )
        )
    for relation in store.relation_claims(model_id):
        kind = CITED if votes.get(relation["claim_id"], (0, 0))[0] else THIS_PAPER
        claim = {**relation, "source": SOURCE_RELATION}
        citation = citations_in(relation.get("quote")) if kind == CITED else None
        claims.append((claim, kind, "pair_judgements", citation))
    for conditional in store.conditional_claims(model_id):
        claim = {**conditional, "source": SOURCE_CONDITIONAL}
        claims.append((claim, UNATTRIBUTED, "conditional_statement", None))

    records = store.papers(sorted({c["paper_id"] for c, *_ in claims}))
    cited_ids = sorted(
        {
            work
            for claim, kind, _, _ in claims
            if kind == CITED
            for work in (records.get(claim["paper_id"]) or {}).get(
                "referenced_work_ids"
            )
            or []
        }
    )
    works = store.works(cited_ids)
    missing = store.missing_work_ids(cited_ids)
    log(
        f"Arguers of {model_id}: {len(claims)} claims, {len(records)} papers "
        f"with a record, {len(works)} of {len(cited_ids)} cited works stored, "
        f"{len(missing)} missing in OpenAlex"
    )
    rows = [
        arguer_row(
            claim,
            kind=kind,
            kind_from=kind_from,
            citation=citation,
            votes=votes.get(claim["claim_id"], (0, 0)),
            record=records.get(claim["paper_id"]),
            works=works,
            model_id=model_id,
            missing=missing,
        )
        for claim, kind, kind_from, citation in claims
    ]
    _count(report, rows)
    stored = store.digests(model_id)
    changed = [row for row in rows if stored.get(row["claim_id"]) != row["digest"]]
    report.changed = len(changed)
    if not dry_run and changed:
        now = clock()
        for start in range(0, len(changed), ROWS_PER_WRITE):
            batch = [
                {**row, "resolved_at": now}
                for row in changed[start : start + ROWS_PER_WRITE]
            ]
            store.write_arguers(batch)
            report.written += len(batch)
    log(
        f"Arguers of {model_id}: {report.with_names} of {report.claims} claims "
        f"with names; {report.cited_resolved} of {report.cited} cited claims "
        f"resolved; {report.changed} changed, {report.written} written"
    )
    return report


def _count(report: ArguersReport, rows: list[dict[str, Any]]) -> None:
    report.claims = len(rows)
    report.by_source = dict(Counter(r["source"] for r in rows))
    report.by_kind = dict(Counter(r["kind"] for r in rows))
    report.by_method = dict(Counter(r["method"] for r in rows))
    report.with_names = sum(1 for r in rows if r["authors"])
    report.this_paper = sum(1 for r in rows if r["kind"] == THIS_PAPER)
    report.this_paper_with_names = sum(
        1 for r in rows if r["kind"] == THIS_PAPER and r["authors"]
    )
    report.cited = sum(1 for r in rows if r["kind"] == CITED)
    report.cited_resolved = sum(1 for r in rows if r["method"] == REFERENCE_MATCH)
    report.unresolved = dict(
        Counter(r["unresolved_reason"] for r in rows if r["unresolved_reason"])
    )

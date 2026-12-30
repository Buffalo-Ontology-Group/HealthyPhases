"""The arguers stage against in-memory doubles."""

from datetime import UTC, datetime

import pytest

from phases_v2.disagreements.arguers import (
    AMBIGUOUS,
    CITED,
    NO_AUTHOR_RECORD,
    NO_MATCH,
    NO_REFERENCES,
    NOT_NAMED,
    NUMBERED_CITATION,
    OPENALEX,
    PUBMED,
    REFERENCE_MATCH,
    REFERENCES_NOT_FETCHED,
    SEVERAL_REFERENCES,
    THIS_PAPER,
    UNRESOLVED,
    find_arguers,
    validate_arguer,
)
from phases_v2.disagreements.fakes import FakeArguerStore
from phases_v2.identity import claim_id
from phases_v2.models.catalog import DECLARED_MODELS, UnknownModelError

MODEL = DECLARED_MODELS[0].model_id
OTHER = DECLARED_MODELS[1].model_id
NOW = datetime(2026, 12, 5, tzinfo=UTC)
#: The known case of #1257: paper f8e77278a9 reports a claim from [27][28].
CITED_QUOTE = "Being alone can of course induce loneliness[27][,][28]"


def argument(key, paper, arguer, citation=None, quote="A quote.", model=MODEL):
    return {
        "argument_id": key,
        "paper_id": paper,
        "chunk_id": f"chunk-{paper}",
        "model_id": model,
        "arguer": arguer,
        "citation": citation,
        "quote": quote,
    }


def relation_claim(key, paper, quote):
    return {
        "claim_id": key,
        "source": "relation",
        "source_id": f"relation-{key}",
        "paper_id": paper,
        "chunk_id": f"chunk-{paper}",
        "model_id": MODEL,
        "quote": quote,
    }


def judgement(a, b, arguer_a, arguer_b, status="succeeded", model=MODEL):
    return {
        "claim_a_id": a,
        "claim_b_id": b,
        "arguer_a": arguer_a,
        "arguer_b": arguer_b,
        "status": status,
        "model_id": model,
    }


def author(name, n):
    return {
        "name": name,
        "author_id": f"https://openalex.org/A{n}",
        "orcid": f"https://orcid.org/0000-0000-0000-000{n}",
        "institutions": [],
    }


def cited_work(key, year, *names, title=None):
    return {
        "work_id": key,
        "title": title or f"Work {key}",
        "publication_year": year,
        "authorships": [author(n, i) for i, n in enumerate(names)],
    }


PAPERS = {
    # PubMed and OpenAlex, with references: W1..W4 fetched, W9 not.
    "paper-oa": {
        "pmid": "101",
        "pubmed_authors": ["Doe J", "Roe R"],
        "work_id": "W100",
        "authorships": [author("Jane Doe", 1), author("Rob Roe", 2)],
        "referenced_work_ids": ["W1", "W2", "W3", "W4", "W9"],
    },
    # PubMed only.
    "paper-pm": {
        "pmid": "102",
        "pubmed_authors": ["Lin M"],
        "work_id": None,
        "authorships": [],
        "referenced_work_ids": [],
    },
    # OpenAlex record whose references are not fetched yet.
    "paper-later": {
        "pmid": "103",
        "pubmed_authors": ["Kay A"],
        "work_id": "W300",
        "authorships": [author("Ann Kay", 3)],
        "referenced_work_ids": ["W8"],
    },
}
WORKS = {
    "W1": cited_work("W1", 2010, "Ann Smith", "Bo Lee", title="Alone and well"),
    "W2": cited_work("W2", 2012, "Bo Lee"),
    "W3": cited_work("W3", 2012, "Cy Lee"),
    "W4": cited_work("W4", 2015, "Di Wong"),
}


def store():
    return FakeArguerStore(
        arguments=[
            argument("own-oa", "paper-oa", "this_paper"),
            argument("own-pm", "paper-pm", "this_paper"),
            argument("own-upload", "paper-upload", "this_paper"),
            argument("nobody", "paper-oa", "unattributed"),
            argument("smith", "paper-oa", "cited", "Smith et al., 2010"),
            argument("lee", "paper-oa", "cited", "(Lee, 2012)"),
            argument("kim", "paper-oa", "cited", "Kim, 2001"),
            argument("two", "paper-oa", "cited", "(Smith, 2010; Wong, 2015)"),
            argument("numbered", "paper-oa", "cited", "[27][,][28]"),
            argument("no-refs", "paper-pm", "cited", "Smith, 2010"),
            argument("not-fetched", "paper-later", "cited", "Smith, 2010"),
            argument(
                "voted",
                "paper-oa",
                "this_paper",
                quote="Solitude helps (Smith et al., 2010).",
            ),
            argument("other-model", "paper-oa", "this_paper", model=OTHER),
        ],
        claims=[
            relation_claim("rel-cited", "paper-oa", CITED_QUOTE),
            relation_claim("rel-own", "paper-oa", "We found it."),
            relation_claim("rel-unjudged", "paper-oa", "Never judged."),
        ],
        judgements=[
            # 17 judgements call the [27][28] claim cited, 2 its paper's own.
            *[judgement("rel-cited", "rel-own", "cited", "this_paper")] * 17,
            *[judgement("rel-cited", "rel-own", "this_paper", "this_paper")] * 2,
            judgement("rel-own", "rel-unjudged", "this_paper", "this_paper", "failed"),
            judgement(claim_id("argument", "voted"), "rel-own", "cited", "this_paper"),
        ],
        papers=PAPERS,
        works=WORKS,
        # OpenAlex did not return W9: paper-oa's references are all known.
        missing={"W9"},
    )


def rows(fake):
    return {row["source_id"]: row for row in fake.arguers.values()}


def run(fake, **options):
    return find_arguers(
        fake, model_id=MODEL, clock=lambda: NOW, log=lambda _: None, **options
    )


def test_a_cited_claim_is_never_its_papers_own_claim():
    fake = store()
    run(fake)
    cited = rows(fake)["relation-rel-cited"]
    assert cited["claim_id"] == "rel-cited" and cited["source"] == "relation"
    assert (cited["kind"], cited["cited_votes"], cited["this_paper_votes"]) == (
        CITED,
        17,
        2,
    )
    assert cited["kind_from"] == "pair_judgements"
    assert cited["citation"] == "[27][,][28]"
    assert cited["citation_kind"] == "numbered"
    assert (cited["method"], cited["unresolved_reason"]) == (
        UNRESOLVED,
        NUMBERED_CITATION,
    )
    # The paper has authors, but they do not argue this claim.
    assert cited["authors"] == [] and cited["author_names"] is None
    assert cited["pmid"] == "101" and cited["paper_work_id"] == "W100"


def test_this_paper_claims_name_the_papers_authors():
    fake = store()
    run(fake)
    found = rows(fake)
    own = found["relation-rel-own"]
    assert (own["kind"], own["method"]) == (THIS_PAPER, OPENALEX)
    assert own["author_names"] == "Jane Doe; Rob Roe"
    assert own["authors"][0] == {
        "name": "Jane Doe",
        "author_id": "https://openalex.org/A1",
        "orcid": "https://orcid.org/0000-0000-0000-0001",
    }
    oa = found["own-oa"]
    assert (oa["method"], oa["author_names"]) == (OPENALEX, "Jane Doe; Rob Roe")
    assert oa["claim_id"] == claim_id("argument", "own-oa")
    assert oa["kind_from"] == "arguments"
    pm = found["own-pm"]
    assert (pm["method"], pm["author_names"]) == (PUBMED, "Lin M")
    assert pm["authors"] == [{"name": "Lin M", "author_id": None, "orcid": None}]
    upload = found["own-upload"]
    assert (upload["kind"], upload["method"], upload["unresolved_reason"]) == (
        THIS_PAPER,
        UNRESOLVED,
        NO_AUTHOR_RECORD,
    )
    assert found["nobody"]["unresolved_reason"] == NOT_NAMED


def test_an_author_year_citation_resolves_only_to_exactly_one_cited_work():
    fake = store()
    run(fake)
    found = rows(fake)
    smith = found["smith"]
    assert (smith["method"], smith["cited_work_id"]) == (REFERENCE_MATCH, "W1")
    assert (smith["cited_work_title"], smith["cited_work_year"]) == (
        "Alone and well",
        2010,
    )
    assert smith["author_names"] == "Ann Smith; Bo Lee"
    assert smith["references"] == [
        {"surname": "Smith", "year": 2010, "work_ids": ["W1"]}
    ]
    # Two cited works of 2012 have a first author Lee.
    assert found["lee"]["unresolved_reason"] == AMBIGUOUS
    assert found["lee"]["references"][0]["work_ids"] == ["W2", "W3"]
    assert found["lee"]["authors"] == [] and found["lee"]["cited_work_id"] is None
    assert found["kim"]["unresolved_reason"] == NO_MATCH
    assert found["two"]["unresolved_reason"] == SEVERAL_REFERENCES
    assert [r["work_ids"] for r in found["two"]["references"]] == [["W1"], ["W4"]]
    assert found["numbered"]["unresolved_reason"] == NUMBERED_CITATION
    assert found["no-refs"]["unresolved_reason"] == NO_REFERENCES
    assert found["not-fetched"]["unresolved_reason"] == REFERENCES_NOT_FETCHED
    assert all(row["citation"] for row in found.values() if row["kind"] == CITED)


def test_a_citation_waits_until_every_cited_work_is_fetched():
    """W9 might match too until OpenAlex is asked for it."""
    fake = store()
    fake.missing.clear()
    run(fake)
    smith = rows(fake)["smith"]
    assert (smith["method"], smith["unresolved_reason"]) == (
        UNRESOLVED,
        REFERENCES_NOT_FETCHED,
    )
    # The match is kept in the references for when it can be decided.
    assert smith["references"][0]["work_ids"] == ["W1"]
    fake.missing.add("W9")
    assert run(fake).changed == 4  # smith, voted, kim and lee
    assert rows(fake)["smith"]["cited_work_id"] == "W1"


def test_a_judgement_that_calls_an_argument_cited_makes_it_cited():
    fake = store()
    run(fake)
    voted = rows(fake)["voted"]
    assert (voted["kind"], voted["kind_from"]) == (CITED, "arguments+pair_judgements")
    assert voted["citation"] == "(Smith et al., 2010)"
    assert voted["cited_work_id"] == "W1"


def test_the_report_gives_the_coverage():
    report = run(store())
    assert report.claims == 14  # 12 arguments of the model, 2 judged relations
    assert report.by_source == {"argument": 12, "relation": 2}
    assert report.by_kind == {THIS_PAPER: 4, CITED: 9, "unattributed": 1}
    assert (report.this_paper, report.this_paper_with_names) == (4, 3)
    assert (report.cited, report.cited_resolved) == (9, 2)
    assert report.with_names == 5
    assert report.unresolved == {
        NO_AUTHOR_RECORD: 1,
        NOT_NAMED: 1,
        NUMBERED_CITATION: 2,
        AMBIGUOUS: 1,
        NO_MATCH: 1,
        SEVERAL_REFERENCES: 1,
        NO_REFERENCES: 1,
        REFERENCES_NOT_FETCHED: 1,
    }
    assert report.changed == report.written == 14


def test_a_rerun_writes_nothing_and_a_change_rewrites_only_its_rows():
    fake = store()
    run(fake)
    writes = fake.writes
    again = run(fake)
    assert (again.changed, again.written, fake.writes) == (0, 0, writes)
    # The cited works of paper-later are fetched: only its claim changes.
    fake.stored_works["W8"] = cited_work("W8", 2010, "Eve Smith")
    later = run(fake)
    assert later.changed == later.written == 1
    assert rows(fake)["not-fetched"]["cited_work_id"] == "W8"
    assert rows(fake)["not-fetched"]["resolved_at"] == NOW


def test_a_dry_run_writes_nothing_and_an_unknown_model_is_refused():
    fake = store()
    report = run(fake, dry_run=True)
    assert report.changed == 14 and report.written == 0 and fake.writes == 0
    with pytest.raises(UnknownModelError):
        find_arguers(fake, model_id="nobody/none", log=lambda _: None)


def test_the_row_rules_refuse_a_cited_claim_with_its_papers_authors():
    fake = store()
    run(fake)
    row = dict(rows(fake)["relation-rel-cited"])
    with pytest.raises(ValueError, match="never takes its paper's authors"):
        validate_arguer(
            {
                **row,
                "method": OPENALEX,
                "unresolved_reason": None,
                "authors": [{"name": "Jane Doe"}],
            }
        )
    with pytest.raises(ValueError, match="needs a reason"):
        validate_arguer({**row, "unresolved_reason": None})
    with pytest.raises(ValueError, match="unknown arguer kind"):
        validate_arguer({**row, "kind": "model"})
    with pytest.raises(ValueError, match="only a cited claim"):
        validate_arguer(
            {**row, "kind": THIS_PAPER, "unresolved_reason": NO_AUTHOR_RECORD}
        )


def test_a_conditional_statement_is_unattributed_whatever_its_judgements_say():
    conditional = {
        **relation_claim("cond", "paper-oa", None),
        "source": "conditional",
        "source_id": "item-cond",
    }
    unjudged = {**conditional, "claim_id": "cond-2", "source_id": "item-cond-2"}
    fake = FakeArguerStore(
        claims=[conditional, unjudged],
        judgements=[judgement("cond", "other", "this_paper", "cited")],
        papers={"paper-oa": {"pmid": "1", "pubmed_authors": ["A One"]}},
    )
    report = run(fake)
    [row] = fake.arguers.values()
    assert (row["claim_id"], row["source"], row["source_id"]) == (
        "cond",
        "conditional",
        "item-cond",
    )
    assert (row["kind"], row["kind_from"]) == ("unattributed", "conditional_statement")
    assert row["unresolved_reason"] == "no_quote" and row["authors"] == []
    assert row["this_paper_votes"] == 1
    assert report.by_source == {"conditional": 1}
    assert run(fake).written == 0

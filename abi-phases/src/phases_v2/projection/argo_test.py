"""The ARGO graph and the blueprint rules, on an in-memory triple store."""

import pytest
import rdflib
from rdflib import RDF, RDFS, Literal

from phases_v2.identity import claim_id
from phases_v2.ontologies import vocabulary as v
from phases_v2.projection.argo import (
    TARGET,
    ArgoReport,
    link_triples,
    paper_links,
    project_argo,
    relation_text,
)
from phases_v2.projection.fakes import (
    ARGO_FIXTURE_PROMPT,
    ARGO_FIXTURE_SCORE,
    FakeGraphStore,
    FakeProjectionLedger,
    argo_fixture,
)

ARGO = v.ARGO
DOC = v.DOC
ARGUMENTS = str(v.ARGUMENTS_GRAPH)
INFERRED = str(v.ARGUMENTS_INFERRED_GRAPH)
PA, PB, PC = (v.paper_argument_uri(p) for p in ("pA", "pB", "pC"))
C1 = claim_id("argument", "arg-c1")


def _run(reader=None, store=None, ledger=None, **kwargs) -> tuple:
    reader = reader or argo_fixture()
    store = store or FakeGraphStore()
    ledger = ledger or FakeProjectionLedger()
    report = project_argo(
        reader=reader,
        store=store,
        ledger=ledger,
        prompt_ids=kwargs.pop("prompt_ids", (ARGO_FIXTURE_PROMPT,)),
        min_match_score=ARGO_FIXTURE_SCORE,
        **kwargs,
    )
    return report, reader, store, ledger


def _arg(claim: str) -> rdflib.URIRef:
    return v.claim_argument_uri(claim)


# --- the arguments graph ----------------------------------------------------


def test_each_claim_is_a_sentence_content_stated_in_its_chunk_and_paper():
    _report, _reader, store, _ledger = _run()
    graph = store.triples(ARGUMENTS)

    a1 = v.claim_uri("a1")
    assert (a1, RDF.type, ARGO.sentencecontent) in graph
    assert (a1, DOC.stated_in, v.chunk_uri("chA1")) in graph
    assert (a1, DOC.stated_in, v.paper_uri("pA")) in graph
    assert (a1, DOC.from_extraction, v.extraction_uri("ext-chA1")) in graph
    assert (
        a1,
        DOC.statement_text,
        Literal("spending time alone decreases loneliness"),
    ) in graph


def test_a_relation_is_an_argument_with_its_quote_as_premise_and_claim_as_conclusion():
    _report, _reader, store, _ledger = _run()
    graph = store.triples(ARGUMENTS)

    argument = _arg("a1")
    assert (argument, RDF.type, ARGO.argument) in graph
    assert (argument, ARGO.hasConclusion, v.claim_uri("a1")) in graph
    [premise] = [o for s, p, o in graph if s == argument and p == ARGO.hasPremise]
    assert (
        premise,
        DOC.statement_text,
        Literal("those who chose solitude felt less lonely"),
    ) in graph
    affirming = v.act_uri("affirming", "a1")
    assert (affirming, RDF.type, ARGO.actofaffirming) in graph
    assert (affirming, v.HAS_PARTICIPANT, premise) in graph
    assert (affirming, v.HAS_PARTICIPANT, v.claim_uri("a1")) in graph
    assert (argument, ARGO.iscreatedby, v.act_uri("creation", "a1")) in graph


def test_a_pass_1_hypothesis_has_suppositions_and_an_accepted_conclusion():
    _report, _reader, store, _ledger = _run()
    graph = store.triples(ARGUMENTS)

    argument, conclusion = _arg(C1), v.claim_uri(C1)
    [supposition] = [
        o for s, p, o in graph if s == argument and p == ARGO.hasSupposition
    ]
    [premise] = [o for s, p, o in graph if s == argument and p == ARGO.hasPremise]
    assert (premise, DOC.quote, Literal("solitude restores energy")) in graph
    accepting, affirming = v.act_uri("accepting", C1), v.act_uri("affirming", C1)
    assert (accepting, v.HAS_PARTICIPANT, supposition) in graph
    assert (accepting, v.HAS_PARTICIPANT, conclusion) in graph
    assert (affirming, v.HAS_PARTICIPANT, premise) in graph
    assert (affirming, v.HAS_PARTICIPANT, conclusion) not in graph


def test_one_quote_that_states_two_relations_is_one_premise_of_both():
    reader = argo_fixture()
    twin = dict(
        reader.claim_rows[0],
        claim_id="a1-twin",
        source_id="rel-twin",
        target_text="isolation",
    )
    reader.claim_rows.append(twin)

    _report, _reader, store, _ledger = _run(reader)
    graph = store.triples(ARGUMENTS)

    premises = {
        claim: {o for s, p, o in graph if s == _arg(claim) and p == ARGO.hasPremise}
        for claim in ("a1", "a1-twin")
    }
    assert premises["a1"] == premises["a1-twin"] and len(premises["a1"]) == 1


def test_the_arguers_are_the_agents_of_the_acts_and_the_model_is_not():
    _report, _reader, store, _ledger = _run()
    graph = store.triples(ARGUMENTS)

    lee = rdflib.URIRef("https://openalex.org/A1")
    creation = v.act_uri("creation", "a1")
    assert (creation, DOC.arguer_kind, Literal("this_paper")) in graph
    assert (creation, DOC.has_arguer, lee) in graph
    assert (v.act_uri("affirming", "a1"), DOC.has_arguer, lee) in graph
    assert (lee, RDF.type, DOC.Author) in graph
    assert (lee, RDFS.label, Literal("Ana Lee")) in graph
    assert (lee, DOC.orcid, Literal("https://orcid.org/0000-0000-0000-0001")) in graph
    kim = v.author_uri(None, "pA", "Bo Kim")
    assert (creation, DOC.has_arguer, kim) in graph
    # The model is provenance: no act names it.
    agents = {o for s, p, o in graph if p == DOC.has_arguer}
    assert all("openalex.org" in str(a) or ":author:" in str(a) for a in agents)


def test_a_cited_claim_names_its_citation_and_the_cited_work():
    _report, _reader, store, _ledger = _run()
    graph = store.triples(ARGUMENTS)

    creation = v.act_uri("creation", "a2")
    work = rdflib.URIRef("https://openalex.org/W27")
    assert (creation, DOC.arguer_kind, Literal("cited")) in graph
    assert (creation, DOC.citation, Literal("[27]")) in graph
    assert (creation, DOC.argued_in_work, work) in graph
    assert (work, RDFS.label, Literal("Being alone")) in graph
    assert (
        creation,
        DOC.has_arguer,
        rdflib.URIRef("https://openalex.org/A27"),
    ) in graph


def test_a_paper_complex_argument_holds_its_own_claims_and_never_cited_ones():
    report, _reader, store, _ledger = _run()
    graph = store.triples(ARGUMENTS)

    assert (PA, RDF.type, v.ARGO_COMPLEX_ARGUMENT) in graph
    assert (PA, DOC.argument_of_paper, v.paper_uri("pA")) in graph
    assert (_arg("a1"), ARGO.properContinuantPartOf, PA) in graph
    assert (_arg("a2"), ARGO.properContinuantPartOf, PA) not in graph
    assert (_arg(C1), ARGO.properContinuantPartOf, PC) in graph
    assert report.paper_parts == 3


def test_a_link_that_marks_a_claim_cited_wins_over_its_arguers_row():
    reader = argo_fixture()
    reader.link_rows[0]["arguer_b"] = "cited"  # b1, a this_paper row

    _report, _reader, store, _ledger = _run(reader)
    graph = store.triples(ARGUMENTS)

    assert (_arg("b1"), ARGO.properContinuantPartOf, PB) not in graph
    creation = v.act_uri("creation", "b1")
    assert (creation, DOC.arguer_kind, Literal("cited")) in graph
    # The stale this_paper row does not put the paper's authors on it.
    assert not [o for s, p, o in graph if s == creation and p == DOC.has_arguer]


def test_a_relation_claim_with_no_arguer_is_no_part_of_its_paper():
    reader = argo_fixture()
    reader.arguer_rows = [r for r in reader.arguer_rows if r["claim_id"] != "b1"]

    _report, _reader, store, _ledger = _run(reader)
    graph = store.triples(ARGUMENTS)

    assert (_arg("b1"), ARGO.properContinuantPartOf, PB) not in graph
    assert not [
        o
        for s, p, o in graph
        if s == v.act_uri("creation", "b1") and p == DOC.arguer_kind
    ]


def test_links_go_between_the_claims_with_a_judgement_that_traces_them():
    report, reader, store, _ledger = _run()
    graph = store.triples(ARGUMENTS)

    a1, b1, a2 = (v.claim_uri(c) for c in ("a1", "b1", "a2"))
    assert (a1, ARGO.contradicts, b1) in graph and (b1, ARGO.contradicts, a1) in graph
    assert (a2, ARGO.supports, b1) in graph and (b1, ARGO.supports, a2) not in graph
    assert (v.claim_uri(C1), ARGO.undermines, b1) in graph
    judgement = v.judgement_uri("j-l1")
    assert (judgement, RDF.type, DOC.LinkJudgement) in graph
    assert (judgement, DOC.claim_a, a1) in graph
    assert (judgement, DOC.judged_by_model, Literal("m")) in graph
    assert (judgement, DOC.judged_with_prompt, Literal(ARGO_FIXTURE_PROMPT)) in graph
    assert (judgement, DOC.match_score, Literal(0.9)) in graph
    assert reader.link_filters == [((ARGO_FIXTURE_PROMPT,), ARGO_FIXTURE_SCORE)]
    assert report.links == 3


def test_a_link_to_a_claim_the_graph_lacks_is_skipped():
    reader = argo_fixture()
    reader.link_rows.append(
        dict(reader.link_rows[0], link_id="lx", judgement_id="j-lx", claim_b_id="gone")
    )

    report, _reader, store, _ledger = _run(reader)

    assert report.links_skipped == 1
    assert (v.judgement_uri("j-lx"), RDF.type, DOC.LinkJudgement) not in (
        store.triples(ARGUMENTS)
    )


def test_a_conditional_is_its_sentence_with_no_premise_and_links_like_a_relation():
    reader = argo_fixture()
    conditional = dict(
        reader.claim_rows[0],
        claim_id="cond",
        source="conditional",
        source_id="item-cond",
        kind="conditional",
        statement="If adults spend time alone, then adults feel lonely.",
        subject_text="adults spend time alone",
        direction="if-then",
        target_text="adults feel lonely",
        quote=None,
    )
    reader.claim_rows.append(conditional)
    # A link of the mixed pair prompt, between the conditional and b1.
    reader.link_rows.append(
        dict(
            reader.link_rows[0],
            link_id="lm",
            judgement_id="j-lm",
            prompt_id="pair_judgement_mixed_test",
            argo_name="supports",
            claim_a_id="cond",
            claim_b_id="b1",
        )
    )

    report, reader, store, _ledger = _run(
        reader, prompt_ids=(ARGO_FIXTURE_PROMPT, "pair_judgement_mixed_test")
    )
    graph = store.triples(ARGUMENTS)

    cond = v.claim_uri("cond")
    assert (
        cond,
        DOC.statement_text,
        Literal("If adults spend time alone, then adults feel lonely."),
    ) in graph
    assert not [o for s, p, o in graph if s == cond and p == DOC.quote]
    assert not [o for s, p, o in graph if s == _arg("cond") and p == ARGO.hasPremise]
    assert (cond, ARGO.supports, v.claim_uri("b1")) in graph
    assert report.links == 4


def test_a_link_never_marks_a_conditional_cited():
    """The mixed prompt can answer ``cited`` for a conditional; the search
    ignores that vote, and so does the graph."""
    reader = argo_fixture()
    reader.claim_rows.append(
        dict(
            reader.claim_rows[0],
            claim_id="cond",
            source="conditional",
            source_id="item-cond",
            kind="conditional",
            statement="If adults spend time alone, then adults feel lonely.",
            direction="if-then",
            quote=None,
        )
    )
    reader.arguer_rows.append(
        {
            "claim_id": "cond",
            "paper_id": "pA",
            "kind": "unattributed",
            "citation": None,
            "cited_work_id": None,
            "cited_work_title": None,
            "cited_work_year": None,
            "authors": [],
        }
    )
    reader.link_rows.append(
        dict(
            reader.link_rows[0],
            link_id="lm",
            judgement_id="j-lm",
            argo_name="supports",
            claim_a_id="b1",
            claim_b_id="cond",
            arguer_a="this_paper",
            arguer_b="cited",
        )
    )

    _report, _reader, store, _ledger = _run(reader)
    graph = store.triples(ARGUMENTS)

    kinds = [
        o
        for s, p, o in graph
        if s == v.act_uri("creation", "cond") and p == DOC.arguer_kind
    ]
    assert kinds == [Literal("unattributed")]
    assert (v.claim_uri("b1"), ARGO.supports, v.claim_uri("cond")) in graph


def test_a_link_of_a_prompt_not_named_does_not_show():
    report, _reader, store, _ledger = _run(prompt_ids=("pair_judgement_other",))

    assert report.links == 0
    assert not [t for t in store.triples(ARGUMENTS) if t[1] == ARGO.contradicts]


def test_a_link_that_is_not_an_argo_link_is_refused():
    link = dict(argo_fixture().link_rows[0], argo_name="none")

    with pytest.raises(ValueError, match="not an ARGO link"):
        link_triples(link)


def test_relation_text():
    assert (
        relation_text(
            {
                "subject_text": "noise",
                "direction": "no-effect",
                "target_text": "sleep",
                "participant_text": "older adults",
            }
        )
        == "noise has no effect on sleep (in older adults)"
    )


# --- the blueprint rules ----------------------------------------------------


def test_the_rules_lift_a_link_to_the_arguments_and_up_to_the_papers():
    _report, _reader, store, _ledger = _run()
    inferred = store.triples(INFERRED)

    a1, b1 = v.claim_uri("a1"), v.claim_uri("b1")
    x, y = _arg("a1"), _arg("b1")
    # b1 contradicts a1: Y L c, e L X, Y L X ...
    for triple in (
        (y, ARGO.contradicts, a1),
        (b1, ARGO.contradicts, x),
        (y, ARGO.contradicts, x),
    ):
        assert triple in inferred
    # ... and up to the complex arguments: "the argument of paper B
    # contradicts the argument of paper A".
    for triple in (
        (PB, ARGO.contradicts, PA),
        (PA, ARGO.contradicts, PB),
        (PB, ARGO.contradicts, a1),
        (b1, ARGO.contradicts, PA),
        (y, ARGO.contradicts, PA),
        (PB, ARGO.contradicts, x),
    ):
        assert triple in inferred


def test_contradicts_and_undermines_also_give_opposes_at_every_level():
    _report, _reader, store, _ledger = _run()
    inferred = store.triples(INFERRED)

    assert (v.claim_uri("a1"), ARGO.opposes, v.claim_uri("b1")) in inferred
    assert (PB, ARGO.opposes, PA) in inferred
    assert (PC, ARGO.undermines, PB) in inferred
    assert (PC, ARGO.opposes, PB) in inferred
    assert (PB, ARGO.opposes, PC) not in inferred


def test_the_inferred_graph_holds_no_asserted_link():
    _report, _reader, store, _ledger = _run()

    assert not store.triples(INFERRED) & store.triples(ARGUMENTS)


def test_a_cited_claim_never_makes_a_paper_level_link_for_the_paper_that_cites_it():
    report, _reader, store, _ledger = _run()
    inferred = store.triples(INFERRED)

    # a2 is A's cited claim and supports b1: its argument supports B, but
    # paper A supports nothing.
    assert (_arg("a2"), ARGO.supports, PB) in inferred
    assert not [t for t in inferred if t[0] == PA and t[1] == ARGO.supports]
    assert not [t for t in inferred if t[2] == PA and t[1] == ARGO.supports]
    links = {(p["paper_b"], p["link"], p["paper_a"]) for p in paper_links(store)}
    assert links == {
        ("pA", "contradicts", "pB"),
        ("pA", "opposes", "pB"),
        ("pB", "contradicts", "pA"),
        ("pB", "opposes", "pA"),
        ("pC", "undermines", "pB"),
        ("pC", "opposes", "pB"),
    }
    assert report.rules["paper_level"] > 0


# --- re-runs and changes ----------------------------------------------------


def test_a_re_run_adds_no_triples_and_writes_nothing():
    _report, reader, store, ledger = _run()
    before = {g: store.triples(g) for g in (ARGUMENTS, INFERRED)}
    writes = (store.inserts, store.removes)

    report, *_ = _run(reader, store, ledger)

    assert {g: store.triples(g) for g in (ARGUMENTS, INFERRED)} == before
    assert (store.inserts, store.removes) == writes
    assert report.projected == 0 and report.already_projected == 4
    assert (report.changed_inserted, report.changed_removed) == (0, 0)
    assert (report.inferred_inserted, report.inferred_removed) == (0, 0)


def test_the_ledger_records_each_claim_after_its_triples():
    _report, _reader, _store, ledger = _run()

    assert ledger.projected_keys(TARGET) == {"a1", "a2", "b1", C1}


def test_a_claim_found_cited_later_leaves_its_paper_and_its_paper_links():
    _report, reader, store, ledger = _run()
    for row in reader.arguer_rows:
        if row["claim_id"] == "b1":
            row.update(kind="cited", citation="(Fox, 2020)", authors=[])

    report, *_ = _run(reader, store, ledger)
    graph, inferred = store.triples(ARGUMENTS), store.triples(INFERRED)

    assert (_arg("b1"), ARGO.properContinuantPartOf, PB) not in graph
    assert (PB, RDF.type, v.ARGO_COMPLEX_ARGUMENT) not in graph
    assert (
        v.act_uri("creation", "b1"),
        DOC.has_arguer,
        v.author_uri(None, "pB", "Di Fox"),
    ) not in graph
    assert not [t for t in inferred if PB in (t[0], t[2])]
    assert report.changed_removed > 0 and report.inferred_removed > 0
    # And a run after that is quiet again.
    again, *_ = _run(reader, store, ledger)
    assert (again.changed_inserted, again.changed_removed) == (0, 0)
    assert (again.inferred_inserted, again.inferred_removed) == (0, 0)


def test_a_link_that_no_longer_shows_is_removed_with_what_it_gave():
    _report, reader, store, ledger = _run()
    reader.link_rows[0]["match_score"] = 0.5  # under the threshold now

    _run(reader, store, ledger)
    graph, inferred = store.triples(ARGUMENTS), store.triples(INFERRED)

    assert (v.claim_uri("a1"), ARGO.contradicts, v.claim_uri("b1")) not in graph
    assert not [s for s, p, o in graph if s == v.judgement_uri("j-l1")]
    assert (PB, ARGO.contradicts, PA) not in inferred
    assert (PC, ARGO.undermines, PB) in inferred


def test_a_dry_run_writes_nothing_and_says_what_a_run_would_write():
    report, _reader, store, ledger = _run(dry_run=True)

    assert (store.inserts, store.removes) == (0, 0)
    assert ledger.projected_keys(TARGET) == set()
    assert report.projected == 4 and report.changed_inserted > 0
    assert isinstance(report, ArgoReport) and report.dry_run


def test_a_number_the_store_gives_back_in_another_form_is_not_written_again():
    _report, reader, store, ledger = _run()
    graph = store._graph(ARGUMENTS)
    judgement = v.judgement_uri("j-l1")
    graph.remove((judgement, DOC.match_score, Literal(0.9)))
    graph.add(
        (judgement, DOC.match_score, Literal("9.0E-1", datatype=rdflib.XSD.double))
    )

    report, *_ = _run(reader, store, ledger)

    assert (report.changed_inserted, report.changed_removed) == (0, 0)


def test_batches_split_the_writes():
    store = FakeGraphStore()

    _run(store=store, claim_batch=1, triple_batch=10)

    assert store.inserts > 8

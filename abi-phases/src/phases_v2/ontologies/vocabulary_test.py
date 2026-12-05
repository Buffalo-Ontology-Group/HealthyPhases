"""The vocabulary must stay the one v1 uses, and the graphs must not."""

import pathlib

import rdflib

from phases_v2.ontologies import vocabulary as v

TTL_DIR = pathlib.Path(v.__file__).parent


def test_the_namespace_is_the_one_v1_writes():
    # Hard-coded rather than imported from `phases`: this module must not
    # depend on v1's import path, but it must not drift from its vocabulary.
    assert str(v.DOC) == "http://purl.obolibrary.org/obo/phases/documents.owl#"


def test_the_graphs_are_this_modules_own():
    assert "phases/v2/" in str(v.PAPERS_GRAPH)
    assert "phases/v2/" in str(v.EXTRACTIONS_GRAPH)
    assert v.PAPERS_GRAPH != v.EXTRACTIONS_GRAPH


def test_the_graphs_are_not_the_ones_v1_writes():
    for graph in (v.PAPERS_GRAPH, v.EXTRACTIONS_GRAPH):
        assert str(graph) != "http://ontology.naas.ai/graph/phases/papers"
        assert str(graph) != "http://ontology.naas.ai/graph/phases/extractions"


def test_the_module_carries_its_own_ontology_files():
    assert (TTL_DIR / "documents.ttl").is_file()
    assert (TTL_DIR / "bfo_core.ttl").is_file()


def test_the_copied_ontology_declares_the_namespace_it_is_used_under():
    text = (TTL_DIR / "documents.ttl").read_text()

    assert "phases/documents.owl" in text


def test_the_copied_ontology_parses():
    graph = rdflib.Graph()
    graph.parse(TTL_DIR / "documents.ttl", format="turtle")

    assert len(graph) > 0


def test_instance_uris_are_stable_and_distinct_per_kind():
    # The local name is the content-addressed id, so re-projecting a row emits
    # the same URI; the kind prefix keeps a paper and a chunk sharing an id
    # from colliding.
    assert v.paper_uri("x") == v.paper_uri("x")
    assert (
        len(
            {
                v.paper_uri("x"),
                v.chunk_uri("x"),
                v.extraction_uri("x"),
                v.item_uri("x"),
            }
        )
        == 4
    )


# --- ARGO --------------------------------------------------------------------

#: ``Ontology/argo.ttl`` at commit 59dd512f58cf40a888f6ef452a4e6cab384c59f0.
ARGO_SHA256 = "854d18decc38b0e6f6d7da4faebf7ed9352e3ee6a95ecc9de1fbf6914915432f"
ARGO_COMMIT = "59dd512f58cf40a888f6ef452a4e6cab384c59f0"


def _declared(path: pathlib.Path) -> set[rdflib.URIRef]:
    graph = rdflib.Graph()
    graph.parse(path, format="turtle")
    return {s for s, _p, _o in graph.triples((None, rdflib.RDF.type, None))}


def test_the_argo_copy_is_unchanged_and_carries_its_notice():
    import hashlib

    data = (TTL_DIR / "argo.ttl").read_bytes()
    notice = (TTL_DIR / "ARGO_NOTICE.md").read_text()

    assert hashlib.sha256(data).hexdigest() == ARGO_SHA256
    for fact in (
        ARGO_COMMIT,
        ARGO_SHA256,
        "CC BY 4.0",
        "John Beverley",
        "github.com/NCOR-Organization/Argument-Ontology",
    ):
        assert fact in notice


def test_the_argo_copy_parses_and_declares_the_terms_the_module_names():
    declared = _declared(TTL_DIR / "argo.ttl")

    assert v.ARGO_COMPLEX_ARGUMENT in declared
    for name in (
        "sentencecontent",
        "argument",
        "hasPremise",
        "hasConclusion",
        "hasSupposition",
        "supports",
        "opposes",
        "contradicts",
        "undermines",
        "properContinuantPartOf",
    ):
        assert v.ARGO[name] in declared


def test_the_new_graphs_are_this_modules_own():
    assert str(v.ARGUMENTS_GRAPH) == "http://ontology.naas.ai/graph/phases/v2/arguments"
    assert (
        str(v.ARGUMENTS_INFERRED_GRAPH)
        == "http://ontology.naas.ai/graph/phases/v2/arguments-inferred"
    )


def test_every_term_the_argo_projection_writes_is_declared():
    # Run the projection on its fixture and check each predicate and class
    # it writes: ARGO's in argo.ttl (no invented ARGO IRI), ours in
    # documents.ttl, BFO's in bfo_core.ttl.
    from phases_v2.projection.argo import project_argo
    from phases_v2.projection.fakes import (
        ARGO_FIXTURE_PROMPT,
        ARGO_FIXTURE_SCORE,
        FakeGraphStore,
        FakeProjectionLedger,
        argo_fixture,
    )

    store = FakeGraphStore()
    project_argo(
        reader=argo_fixture(),
        store=store,
        ledger=FakeProjectionLedger(),
        prompt_ids=(ARGO_FIXTURE_PROMPT,),
        min_match_score=ARGO_FIXTURE_SCORE,
    )
    written = store.triples(str(v.ARGUMENTS_GRAPH)) | store.triples(
        str(v.ARGUMENTS_INFERRED_GRAPH)
    )
    terms = {p for _s, p, _o in written} | {
        o for _s, p, o in written if p == rdflib.RDF.type
    }
    declared = (
        _declared(TTL_DIR / "argo.ttl")
        | _declared(TTL_DIR / "documents.ttl")
        | _declared(TTL_DIR / "bfo_core.ttl")
    )
    standard = {rdflib.RDF.type, rdflib.RDFS.label}

    assert terms - standard - declared == set()
    assert any(str(t).startswith(str(v.DOC)) for t in terms)
    assert any(str(t).startswith("http://www.github/argumentsontology") for t in terms)

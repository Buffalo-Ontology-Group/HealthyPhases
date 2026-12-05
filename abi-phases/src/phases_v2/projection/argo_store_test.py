"""Load test: the ARGO copy, the fixture graph and the blueprint rules in a
real triple store.

Runs on an embedded Oxigraph store always, and on Apache Jena Fuseki (the
production store) when ``PHASES_V2_TEST_FUSEKI_URL`` names a dataset, for
example ``http://admin:<password>@localhost:3030/ds``. The test clears the
ARGO graphs of that dataset: never point it at production.
"""

from __future__ import annotations

import os
import pathlib

import pytest
import rdflib

from phases_v2.ontologies import vocabulary as v
from phases_v2.projection.adapters.secondary.TripleStoreSink import TripleStoreSink
from phases_v2.projection.argo import paper_links, project_argo
from phases_v2.projection.fakes import (
    ARGO_FIXTURE_PROMPT,
    ARGO_FIXTURE_SCORE,
    FakeProjectionLedger,
    argo_fixture,
)

ONTOLOGY_GRAPH = rdflib.URIRef(f"{v.GRAPH_BASE}/test-argo-ontology")
GRAPHS = (ONTOLOGY_GRAPH, v.ARGUMENTS_GRAPH, v.ARGUMENTS_INFERRED_GRAPH)
ARGO_TTL = pathlib.Path(v.__file__).parent / "argo.ttl"


def _oxigraph(tmp_path):
    pytest.importorskip("pyoxigraph")
    from naas_abi_core.services.triple_store.adaptors.secondary import (
        TripleStoreService__SecondaryAdaptor__OxigraphEmbedded as embedded,
    )

    return embedded.TripleStoreService__SecondaryAdaptor__OxigraphEmbedded(
        store_path=str(tmp_path / "oxigraph")
    )


def _fuseki(_tmp_path):
    url = os.environ.get("PHASES_V2_TEST_FUSEKI_URL")
    if not url:
        pytest.skip("PHASES_V2_TEST_FUSEKI_URL is not set")
    from naas_abi_core.services.triple_store.adaptors.secondary.ApacheJenaTDB2 import (
        ApacheJenaTDB2,
    )

    return ApacheJenaTDB2(jena_tdb2_url=url)


def _clear(adapter) -> None:
    for graph in GRAPHS:
        adapter.query(f"CLEAR SILENT GRAPH <{graph}>")


@pytest.fixture(params=[_oxigraph, _fuseki], ids=["oxigraph", "fuseki"])
def store(request, tmp_path):
    # The Oxigraph store is new and empty; the Fuseki dataset is cleared
    # before and after.
    adapter = request.param(tmp_path)
    fuseki = request.param is _fuseki
    if fuseki:
        _clear(adapter)
    yield TripleStoreSink(adapter)
    if fuseki:
        _clear(adapter)


def _project(store, reader, ledger):
    return project_argo(
        reader=reader,
        store=store,
        ledger=ledger,
        prompt_ids=(ARGO_FIXTURE_PROMPT,),
        min_match_score=ARGO_FIXTURE_SCORE,
    )


def test_argo_the_fixture_and_the_rules_give_the_paper_level_links(store):
    ontology = rdflib.Graph()
    ontology.parse(ARGO_TTL, format="turtle")
    store.insert(str(ONTOLOGY_GRAPH), list(ontology))
    # The engine's Fuseki adapter leaves out the triples with a blank node
    # (ARGO's OWL restrictions, 38 of 243): every named term loads.
    named = [t for t in ontology if not any(isinstance(x, rdflib.BNode) for x in t)]
    assert len(named) > 200
    assert store.count(str(ONTOLOGY_GRAPH)) in (len(named), len(ontology))
    declared = store.select(
        "SELECT (COUNT(*) AS ?n) WHERE { GRAPH "
        f"<{ONTOLOGY_GRAPH}> {{ <{v.ARGO_COMPLEX_ARGUMENT}> ?p ?o }} }}"
    )
    assert int(declared[0][0]) > 0

    reader, ledger = argo_fixture(), FakeProjectionLedger()
    report = _project(store, reader, ledger)

    links = {(p["paper_b"], p["link"], p["paper_a"]) for p in paper_links(store)}
    assert links == {
        ("pA", "contradicts", "pB"),
        ("pA", "opposes", "pB"),
        ("pB", "contradicts", "pA"),
        ("pB", "opposes", "pA"),
        ("pC", "undermines", "pB"),
        ("pC", "opposes", "pB"),
    }
    # Paper A's cited claim supports B: no paper-level link for A.
    assert not [link for link in links if link[0] == "pA" and link[1] == "supports"]
    counts = {g: store.count(str(g)) for g in GRAPHS[1:]}
    assert counts[v.ARGUMENTS_INFERRED_GRAPH] == report.inferred > 0

    again = _project(store, reader, ledger)

    assert {g: store.count(str(g)) for g in GRAPHS[1:]} == counts
    assert (again.projected, again.changed_inserted, again.changed_removed) == (0, 0, 0)
    assert (again.inferred_inserted, again.inferred_removed) == (0, 0)


def test_a_claim_found_cited_later_leaves_the_store_too(store):
    reader, ledger = argo_fixture(), FakeProjectionLedger()
    _project(store, reader, ledger)
    for row in reader.arguer_rows:
        if row["claim_id"] == "b1":
            row.update(kind="cited", authors=[])

    _project(store, reader, ledger)

    links = {(p["paper_b"], p["paper_a"]) for p in paper_links(store)}
    assert links == set()
    again = _project(store, reader, ledger)
    assert (again.changed_inserted, again.changed_removed) == (0, 0)

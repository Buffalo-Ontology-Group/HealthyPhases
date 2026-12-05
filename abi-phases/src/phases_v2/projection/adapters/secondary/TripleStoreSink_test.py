"""The triple-store sink.

Exists because the in-memory fake could not catch this: the fake takes a graph
uri as a string, while the real service requires a separate ``graph_name``
argument. Omitting it raised only against a live store.
"""

import rdflib

from phases_v2.ontologies import vocabulary as v
from phases_v2.projection.adapters.secondary.TripleStoreSink import TripleStoreSink


class _StubTripleStore:
    def __init__(self):
        self.calls = []

    def insert(self, triples, graph_name):
        self.calls.append((triples, graph_name))


def test_the_graph_name_is_passed_to_the_store():
    store = _StubTripleStore()
    subject = rdflib.URIRef("urn:phases:v2:item:x")

    TripleStoreSink(store).insert(
        str(v.EXTRACTIONS_GRAPH), [(subject, v.DOC.extracted_text, rdflib.Literal("x"))]
    )

    [(graph, graph_name)] = store.calls
    assert graph_name == v.EXTRACTIONS_GRAPH
    assert len(graph) == 1


def test_the_graph_carries_the_name_as_its_identifier_too():
    store = _StubTripleStore()

    TripleStoreSink(store).insert(
        str(v.PAPERS_GRAPH),
        [(rdflib.URIRef("urn:x"), rdflib.RDF.type, v.DOC.PDFPaperFile)],
    )

    [(graph, _name)] = store.calls
    assert graph.identifier == v.PAPERS_GRAPH


def test_every_triple_reaches_the_store():
    store = _StubTripleStore()
    triples = [
        (rdflib.URIRef(f"urn:x:{i}"), v.DOC.extracted_text, rdflib.Literal(str(i)))
        for i in range(5)
    ]

    TripleStoreSink(store).insert(str(v.EXTRACTIONS_GRAPH), triples)

    [(graph, _name)] = store.calls
    assert set(graph) == set(triples)


class _QueryStore(_StubTripleStore):
    def __init__(self, result):
        super().__init__()
        self.removed = []
        self.queries = []
        self._result = result

    def remove(self, triples, graph_name):
        self.removed.append((triples, graph_name))

    def query(self, query):
        self.queries.append(query)
        return self._result


def test_removed_triples_reach_the_store_with_the_graph_name():
    store = _QueryStore(None)
    triple = (rdflib.URIRef("urn:x"), v.DOC.claim_a, rdflib.URIRef("urn:y"))

    TripleStoreSink(store).remove(str(v.ARGUMENTS_GRAPH), [triple])

    [(graph, graph_name)] = store.removed
    assert graph_name == v.ARGUMENTS_GRAPH and set(graph) == {triple}


def test_construct_reads_a_graph_or_a_result_that_holds_one():
    triple = (rdflib.URIRef("urn:x"), v.DOC.claim_a, rdflib.URIRef("urn:y"))
    graph = rdflib.Graph()
    graph.add(triple)
    result = type("Result", (), {"graph": graph})()

    assert TripleStoreSink(_QueryStore(graph)).construct("CONSTRUCT ...") == {triple}
    assert TripleStoreSink(_QueryStore(result)).construct("CONSTRUCT ...") == {triple}


def test_count_asks_the_store_for_the_named_graph():
    store = _QueryStore([(rdflib.Literal(7),)])

    assert TripleStoreSink(store).count(str(v.ARGUMENTS_GRAPH)) == 7
    assert f"<{v.ARGUMENTS_GRAPH}>" in store.queries[0]

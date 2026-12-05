"""The engine's triple store, as the projectors' :class:`TripleSink` and
:class:`GraphStore`."""

from __future__ import annotations

import rdflib


class TripleStoreSink:
    def __init__(self, triple_store):
        self._triple_store = triple_store

    @staticmethod
    def _graph(graph_uri: str, triples: list[tuple]) -> rdflib.Graph:
        graph = rdflib.Graph(identifier=rdflib.URIRef(graph_uri))
        for triple in triples:
            graph.add(triple)
        return graph

    def insert(self, graph_uri: str, triples: list[tuple]) -> None:
        self._triple_store.insert(
            self._graph(graph_uri, triples), graph_name=rdflib.URIRef(graph_uri)
        )

    def remove(self, graph_uri: str, triples: list[tuple]) -> None:
        self._triple_store.remove(
            self._graph(graph_uri, triples), graph_name=rdflib.URIRef(graph_uri)
        )

    def construct(self, query: str) -> set[tuple]:
        result = self._triple_store.query(query)
        # The adapters give a Graph for CONSTRUCT; rdflib's own Result keeps
        # it in ``graph``.
        graph = getattr(result, "graph", None)
        return set(graph if graph is not None else result)

    def select(self, query: str) -> list[tuple]:
        return [tuple(row) for row in self._triple_store.query(query)]

    def count(self, graph_uri: str) -> int:
        rows = self.select(
            "SELECT (COUNT(*) AS ?n) WHERE { GRAPH "
            f"<{rdflib.URIRef(graph_uri)}> {{ ?s ?p ?o }} }}"
        )
        return int(rows[0][0]) if rows else 0

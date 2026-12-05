"""What the projectors need, stated without naming a store."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

GRAPH = "graph"
VECTOR_CHUNKS = "vector_chunks"
VECTOR_ITEMS = "vector_items"


@dataclass
class ProjectionReport:
    projected: int = 0
    already_projected: int = 0


class TripleSink(Protocol):
    def insert(self, graph_uri: str, triples: list[tuple]) -> None:
        """Add ``triples`` to the named graph. Re-adding one is a no-op."""
        ...


class ProjectionLedger(Protocol):
    def projected_keys(self, target: str) -> set[str]:
        """Keys already projected to ``target``."""
        ...

    def record(self, target: str, keys: list[str]) -> None: ...


class ExtractionReader(Protocol):
    def prompts(self) -> list[dict[str, Any]]: ...

    def papers(self) -> list[dict[str, Any]]: ...

    def chunks(self) -> list[dict[str, Any]]: ...

    def succeeded_extractions(self) -> list[dict[str, Any]]: ...

    def items_for(self, extraction_ids: list[str]) -> list[dict[str, Any]]: ...


@dataclass(frozen=True)
class VectorDoc:
    """One embeddable row, with the provenance a search hit needs."""

    id: str
    text: str
    metadata: dict[str, Any]


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[Any]:
        """One vector per text, in order."""
        ...

    @property
    def dimension(self) -> int: ...


class VectorSink(Protocol):
    def ensure_collection(self, name: str, dimension: int) -> None: ...

    def store(self, name: str, docs: list[VectorDoc], vectors: list[Any]) -> None:
        """Upsert by id, so re-storing a doc replaces rather than duplicates."""
        ...


class GraphStore(TripleSink, Protocol):
    """A triple store that the ARGO projection reads as well as writes: the
    parts of its graphs that change are compared with what the store holds,
    and the blueprint rules run in it."""

    def remove(self, graph_uri: str, triples: list[tuple]) -> None:
        """Remove ``triples`` from the named graph. Removing an absent one is
        a no-op."""
        ...

    def construct(self, query: str) -> set[tuple]:
        """The triples a SPARQL CONSTRUCT query gives."""
        ...

    def select(self, query: str) -> list[tuple]:
        """The rows a SPARQL SELECT query gives, as tuples of RDF terms."""
        ...

    def count(self, graph_uri: str) -> int:
        """The number of triples in the named graph."""
        ...


class ArgumentGraphReader(Protocol):
    """The datasets the ARGO graph is made from, at one snapshot."""

    def claims(self) -> list[dict[str, Any]]:
        """``claims`` rows of every source but ``argument`` (a pass-1
        argument is read from ``arguments``)."""
        ...

    def arguments(self) -> list[dict[str, Any]]:
        """``arguments`` rows, ``premises`` and ``suppositions`` as lists."""
        ...

    def arguers(self) -> list[dict[str, Any]]:
        """``arguers`` rows, ``authors`` as a list."""
        ...

    def links(
        self, prompt_ids: Sequence[str], min_match_score: float
    ) -> list[dict[str, Any]]:
        """The ``claim_links`` rows of the pair prompts at the score or above
        whose judgement still gives the link (succeeded, same ARGO name)."""
        ...

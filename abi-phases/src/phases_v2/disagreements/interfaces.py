"""What finding candidate pairs needs, stated without naming a store.

The domain reads relations, writes claims, ends and pairs through
:class:`ClaimStore`; it embeds through the projection's :class:`Embedder`; it
stores vectors and asks for nearest ends through :class:`EndIndex`. The dataset
and Qdrant adapters live in ``adapters/secondary``; the in-memory ones used by
the domain tests live in ``fakes``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

#: Where a claim comes from. Pass-1 arguments and conditional halves come later.
SOURCE_RELATION = "relation"
#: The Qdrant collection of the normalized ends.
ENDS_COLLECTION = "phases_v2_claim_ends"
#: The ledger target of the ends already in :data:`ENDS_COLLECTION`.
VECTOR_CLAIM_ENDS = "vector_claim_ends"
#: The embedding model of every vector in :data:`ENDS_COLLECTION`. Neither the
#: collection nor the ledger records a model, so an embedder of another model
#: is refused: its vectors would be compared with these. Another model needs
#: a collection and a ledger target of its own.
ENDS_MODEL = "text-embedding-3-large"

#: Counts the tokens the embedding model reads for these texts.
TokenCounter = Callable[[list[str]], int]


class EmbeddingModelMismatch(Exception):
    """The embedder's model is not the one of the ends collection."""


class CostCapExceeded(Exception):
    """The estimate is above the cap: the run stopped before any call."""


class ClaimStore(Protocol):
    def outstanding_relations(
        self,
        model_id: str,
        target: str,
        paper_ids: list[str] | None,
        after: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Relations of ``model_id`` with no ledger key under ``target``, in
        ``relation_id`` order, after ``after``. ``paper_ids``: ``None`` is
        every paper, ``[]`` is none."""
        ...

    def known_ends(self, end_ids: list[str]) -> set[str]:
        """The ones of ``end_ids`` that ``claim_ends`` already holds."""
        ...

    def write_ends(self, rows: list[dict[str, Any]]) -> None: ...

    def write_claims(
        self, rows: list[dict[str, Any]], target: str, keys: list[str]
    ) -> None:
        """Upsert the claims, then record ``keys`` under ``target``."""
        ...

    def claims(
        self, model_id: str, paper_ids: list[str] | None
    ) -> list[dict[str, Any]]:
        """The claims of ``model_id`` in scope."""
        ...

    def end_texts(self, end_ids: list[str]) -> dict[str, str]: ...

    def embedded_ends(self) -> set[str]:
        """End ids already in the vector collection (the ledger)."""
        ...

    def record_embedded(self, end_ids: list[str]) -> None: ...

    def known_pairs(self, rule_id: str) -> set[str]:
        """Pair ids already written under ``rule_id``."""
        ...

    def write_pairs(self, rows: list[dict[str, Any]]) -> None: ...


class EndIndex(Protocol):
    def ensure_collection(self, dimension: int) -> None: ...

    def store(self, ends: list[tuple[str, str]], vectors: list[Any]) -> None:
        """Upsert one vector per ``(end_id, text)``, keyed on the end id."""
        ...

    def missing(self, end_ids: list[str]) -> set[str]:
        """The ones of ``end_ids`` that have no vector: the ledger can list an
        end whose point is gone, for example after the collection was
        restored or emptied."""
        ...

    def nearest(
        self, end_ids: list[str], k: int, threshold: float
    ) -> dict[str, list[tuple[str, float]]]:
        """For each of ``end_ids``, up to ``k`` other ends of ``end_ids``
        with a cosine similarity of at least ``threshold``, nearest first.
        An end is never its own neighbour. Raises if an end has no vector."""
        ...

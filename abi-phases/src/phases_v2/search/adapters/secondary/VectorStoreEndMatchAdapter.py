"""The claim ends near a query, from the ``phases_v2_claim_ends`` collection.

The ``disagreements`` module embeds each normalized claim end into this
collection (``text-embedding-3-large``). The query is embedded once with the
same model, and every end at the threshold or above is read: the vector port
has no offset, so the search asks for more until it gets fewer than it asked.
"""

from __future__ import annotations

import numpy as np

from phases_v2.disagreements.interfaces import (
    ENDS_COLLECTION,
    ENDS_MODEL,
    EmbeddingModelMismatch,
)
from phases_v2.projection.interfaces import Embedder

FIRST_PAGE = 512


class VectorStoreEndMatchAdapter:
    def __init__(
        self,
        vector_store,
        embedder: Embedder,
        collection: str = ENDS_COLLECTION,
        first_page: int = FIRST_PAGE,
    ):
        model = getattr(embedder, "model", ENDS_MODEL)
        if model != ENDS_MODEL:
            raise EmbeddingModelMismatch(
                f"The ends collection holds {ENDS_MODEL} vectors; this embedder "
                f"uses {model}. A query must be embedded with {ENDS_MODEL}."
            )
        self._vector_store = vector_store
        self._embedder = embedder
        self._collection = collection
        self._first_page = first_page

    def match(self, query: str, threshold: float) -> list[tuple[str, float]]:
        if self._collection not in self._vector_store.list_collections():
            return []
        [vector] = self._embedder.embed([query])
        query_vector = np.asarray(vector, dtype=np.float32)
        size = self._first_page
        while True:
            results = self._vector_store.search_similar(
                collection_name=self._collection,
                query_vector=query_vector,
                k=size,
                score_threshold=threshold,
            )
            if len(results) < size:
                break
            size *= 2
        found: dict[str, float] = {}
        for result in results:
            end_id = _end_id(result)
            if end_id:
                found[end_id] = max(float(result.score), found.get(end_id, -1.0))
        return sorted(found.items(), key=lambda item: (-item[1], item[0]))


def _end_id(result) -> str | None:
    for source in (result.metadata, result.payload):
        if isinstance(source, dict):
            value = source.get("end_id") or source.get("document_id")
            if isinstance(value, str) and value:
                return value
    return None

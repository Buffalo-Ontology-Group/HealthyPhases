from __future__ import annotations

import pytest
from naas_abi_core.services.vector_store.IVectorStorePort import SearchResult

from phases_v2.disagreements.interfaces import (
    ENDS_COLLECTION,
    ENDS_MODEL,
    EmbeddingModelMismatch,
)
from phases_v2.search.adapters.secondary.VectorStoreEndMatchAdapter import (
    VectorStoreEndMatchAdapter,
)


class Embedder:
    def __init__(self, model=ENDS_MODEL):
        self.model = model
        self.calls: list[list[str]] = []

    def embed(self, texts):
        self.calls.append(list(texts))
        return [[1.0, 0.0] for _ in texts]


class Store:
    """Ranked results, cut at ``k`` and then at the threshold, as the
    vector service does."""

    def __init__(self, scores, collections=(ENDS_COLLECTION,)):
        self.scores = scores
        self.collections = list(collections)
        self.asked: list[int] = []

    def list_collections(self):
        return self.collections

    def search_similar(self, collection_name, query_vector, k, score_threshold=None):
        assert collection_name == ENDS_COLLECTION
        self.asked.append(k)
        ranked = sorted(self.scores, key=lambda item: -item[1])[:k]
        return [
            SearchResult(
                id=f"point-{key}",
                score=score,
                metadata={"end_id": key, "document_id": key},
                payload={"text": key},
            )
            for key, score in ranked
            if score_threshold is None or score >= score_threshold
        ]


def test_every_end_above_the_threshold_is_found_with_one_embedding():
    scores = [(f"end-{n:03}", 1 - n / 1000) for n in range(300)]
    store, embedder = Store(scores), Embedder()
    found = VectorStoreEndMatchAdapter(store, embedder, first_page=64).match(
        "loneliness", 0.7995
    )
    assert [key for key, _ in found] == [f"end-{n:03}" for n in range(201)]
    assert found[0] == ("end-000", 1.0)
    # More is asked until fewer come back than asked for.
    assert store.asked == [64, 128, 256]
    assert embedder.calls == [["loneliness"]]


def test_ties_are_ordered_by_end_id():
    store = Store([("end-b", 0.9), ("end-a", 0.9), ("end-c", 0.95)])
    found = VectorStoreEndMatchAdapter(store, Embedder()).match("q", 0.5)
    assert found == [("end-c", 0.95), ("end-a", 0.9), ("end-b", 0.9)]


def test_no_collection_finds_nothing_and_embeds_nothing():
    embedder = Embedder()
    adapter = VectorStoreEndMatchAdapter(Store([], collections=()), embedder)
    assert adapter.match("loneliness", 0.5) == []
    assert embedder.calls == []


def test_an_embedder_of_another_model_is_refused():
    with pytest.raises(EmbeddingModelMismatch, match=ENDS_MODEL):
        VectorStoreEndMatchAdapter(Store([]), Embedder("text-embedding-3-small"))


def test_a_failed_search_is_not_hidden():
    class Broken(Store):
        def search_similar(self, *args, **kwargs):
            raise ConnectionError("Qdrant is down")

    with pytest.raises(ConnectionError):
        VectorStoreEndMatchAdapter(Broken([]), Embedder()).match("q", 0.5)

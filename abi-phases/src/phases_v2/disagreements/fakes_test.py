"""The doubles behave as the real adapters do where the domain relies on it."""

import pytest

from phases_v2.disagreements.fakes import FakeClaimStore, FakeEndIndex, TableEmbedder


def test_the_fake_store_upserts_by_key():
    store = FakeClaimStore()
    store.write_ends([{"end_id": "e", "text": "a"}])
    store.write_ends([{"end_id": "e", "text": "a"}])
    assert len(store.ends) == 1
    store.write_pairs([{"pair_id": "p", "rule_id": "r"}] * 2)
    assert store.known_pairs("r") == {"p"}


def test_the_table_embedder_gives_orthogonal_vectors_to_unknown_texts():
    embedder = TableEmbedder(dimension=3)
    a, b = embedder.embed(["a", "b"])
    assert sum(x * y for x, y in zip(a, b)) == 0
    assert embedder.embed(["a"]) == [a]
    embedder.embed(["c"])
    with pytest.raises(RuntimeError):
        embedder.embed(["d"])


def test_the_fake_index_never_returns_an_end_as_its_own_neighbour():
    index = FakeEndIndex()
    index.store([("a", "a"), ("b", "b")], [[1.0, 0.0], [1.0, 0.0]])
    assert index.nearest(["a", "b"], 10, 0.5) == {"a": [("b", 1.0)], "b": [("a", 1.0)]}
    with pytest.raises(KeyError):
        index.nearest(["c"], 10, 0.5)

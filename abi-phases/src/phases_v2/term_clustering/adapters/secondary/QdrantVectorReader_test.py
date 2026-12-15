"""The vector reader, against Qdrant's own client in local (in-memory) mode,
with points written under the ids ``VectorStoreSink`` gives them."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from qdrant_client import QdrantClient
from qdrant_client import models as qm
from qdrant_client.http.exceptions import ResponseHandlingException

from phases_v2.projection.adapters.secondary.VectorStoreSink import point_id
from phases_v2.term_clustering.adapters.secondary import QdrantVectorReader as module
from phases_v2.term_clustering.adapters.secondary.QdrantVectorReader import (
    QdrantVectorReader,
)

COLLECTION = "phases_v2_term_halves"


@pytest.fixture
def client():
    client = QdrantClient(":memory:")
    client.create_collection(
        COLLECTION, vectors_config=qm.VectorParams(size=3, distance=qm.Distance.COSINE)
    )
    client.upsert(
        COLLECTION,
        points=[
            qm.PointStruct(id=point_id(COLLECTION, doc), vector=vector, payload={})
            for doc, vector in (("a", [1.0, 0.0, 0.0]), ("b", [0.0, 2.0, 0.0]))
        ],
    )
    return client


def test_vectors_come_back_in_the_order_asked_with_a_mask(client, monkeypatch):
    monkeypatch.setattr(module, "READ_BATCH", 1)

    matrix, found = QdrantVectorReader(client).read(
        COLLECTION, ["b", "missing", "a"], 3
    )

    assert matrix.dtype == np.float32
    assert found.tolist() == [True, False, True]
    # Qdrant keeps cosine vectors at unit length.
    np.testing.assert_allclose(matrix, [[0, 1, 0], [0, 0, 0], [1, 0, 0]])


def test_a_collection_that_does_not_exist_has_no_vectors(client):
    matrix, found = QdrantVectorReader(client).read("phases_v2_nothing", ["a"], 3)

    assert matrix.shape == (1, 3) and not found.any()


def test_no_ids_read_nothing(client):
    matrix, found = QdrantVectorReader(client).read(COLLECTION, [], 3)
    assert matrix.shape == (0, 3) and found.shape == (0,)


def test_vectors_of_another_dimension_are_refused(client):
    with pytest.raises(ValueError, match="3 dimensions, not 4"):
        QdrantVectorReader(client).read(COLLECTION, ["a"], 4)


class FlakyClient:
    def __init__(self, errors):
        self.errors = list(errors)
        self.calls = 0

    def collection_exists(self, name):
        return True

    def retrieve(self, collection_name, ids, with_vectors, with_payload):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return [
            SimpleNamespace(id=ids[0], vector={"": [1.0, 2.0]}),
            SimpleNamespace(id=ids[0], vector=None),
        ]


def test_a_read_that_got_no_response_is_sent_again():
    sleeps = []
    client = FlakyClient([ResponseHandlingException(OSError("closed"))])

    matrix, found = QdrantVectorReader(client, sleep=sleeps.append).read("c", ["x"], 2)

    assert client.calls == 2 and sleeps == [1]
    assert found.tolist() == [True]
    np.testing.assert_allclose(matrix, [[1.0, 2.0]])


def test_a_read_that_keeps_failing_or_fails_otherwise_raises():
    lost = [ResponseHandlingException(OSError("closed")) for _ in range(3)]
    with pytest.raises(ResponseHandlingException):
        QdrantVectorReader(FlakyClient(lost), sleep=lambda s: None).read("c", ["x"], 2)

    client = FlakyClient([RuntimeError("bad request")])
    with pytest.raises(RuntimeError, match="bad request"):
        QdrantVectorReader(client, sleep=lambda s: None).read("c", ["x"], 2)
    assert client.calls == 1

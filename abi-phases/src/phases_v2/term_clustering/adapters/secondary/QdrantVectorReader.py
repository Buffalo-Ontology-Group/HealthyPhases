"""Stored vectors, read back from Qdrant in batches.

The points are the ones ``VectorStoreSink`` wrote, so their ids come from the
same ``point_id`` rule. Each batch fills rows of one float32 matrix at once, so
no more than one batch is ever held as Python lists.

A read that got no response at all is sent again, up to ``READ_ATTEMPTS`` in
all; any other error is raised at once.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from phases_v2.projection.adapters.secondary.VectorStoreSink import (
    got_no_response,
    point_id,
)

logger = logging.getLogger(__name__)

READ_BATCH = 256
#: Ids per existence check: no vector comes back, so a batch can be larger.
PRESENT_BATCH = 2048
READ_ATTEMPTS = 3


class QdrantVectorReader:
    def __init__(self, client: Any, *, sleep: Callable[[float], None] = time.sleep):
        self._client = client
        self._sleep = sleep

    def read(
        self, collection: str, ids: list[str], dimension: int
    ) -> tuple[np.ndarray, np.ndarray]:
        matrix = np.zeros((len(ids), dimension), dtype=np.float32)
        found = np.zeros(len(ids), dtype=bool)
        if not ids or not self._client.collection_exists(collection):
            return matrix, found
        row_of = {point_id(collection, doc_id): i for i, doc_id in enumerate(ids)}
        points = list(row_of)
        for start in range(0, len(points), READ_BATCH):
            for point in self._retrieve(collection, points[start : start + READ_BATCH]):
                vector = point.vector
                if isinstance(vector, dict):  # a collection with named vectors
                    vector = next(iter(vector.values()), None)
                if vector is None:
                    continue
                if len(vector) != dimension:
                    raise ValueError(
                        f"{collection} holds vectors of {len(vector)} dimensions, "
                        f"not {dimension}."
                    )
                row = row_of[str(point.id)]
                matrix[row] = vector
                found[row] = True
        return matrix, found

    def present(self, collection: str, ids: list[str]) -> np.ndarray:
        found = np.zeros(len(ids), dtype=bool)
        if not ids or not self._client.collection_exists(collection):
            return found
        row_of = {point_id(collection, doc_id): i for i, doc_id in enumerate(ids)}
        points = list(row_of)
        for start in range(0, len(points), PRESENT_BATCH):
            batch = points[start : start + PRESENT_BATCH]
            for point in self._retrieve(collection, batch, with_vectors=False):
                found[row_of[str(point.id)]] = True
        return found

    def _retrieve(
        self, collection: str, points: list[str], *, with_vectors: bool = True
    ) -> list[Any]:
        for attempt in range(1, READ_ATTEMPTS + 1):
            try:
                return self._client.retrieve(
                    collection_name=collection,
                    ids=points,
                    with_vectors=with_vectors,
                    with_payload=False,
                )
            except Exception as error:
                if attempt == READ_ATTEMPTS or not got_no_response(error):
                    raise
                logger.warning(
                    "Vector read from %s got no response (attempt %d of %d); "
                    "sending it again: %s",
                    collection,
                    attempt,
                    READ_ATTEMPTS,
                    error,
                )
                self._sleep(attempt)
        raise AssertionError("unreachable")  # pragma: no cover

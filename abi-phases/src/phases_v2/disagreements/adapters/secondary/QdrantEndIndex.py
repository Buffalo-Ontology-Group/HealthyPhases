"""The ``phases_v2_claim_ends`` collection, as an :class:`EndIndex`.

Vectors are written through the projection's ``VectorStoreSink``: the same
point ids, payloads and retries as the other collections.

Nearest ends are exact: the vectors of the ends in scope are read back from
Qdrant and compared in blocks of rows (cosine, ``numpy``). The ends in scope
are a subset of the collection (one model, maybe one collection of papers),
and an exact search keeps the candidates the same from run to run. Memory is
the vectors in scope, 12 KiB an end at 3072 dimensions: about 170 MiB for the
14,000 ends of the GPT-4.1 mini relations, about 750 MiB for the subjects of
the relations, the pass-1 arguments and the conditional statements together
(about 60,000 ends), and one block of similarities (``block_rows`` × ends). Far
above that, change this adapter to Qdrant's own search with a payload
filter.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from phases_v2.disagreements.interfaces import ENDS_COLLECTION
from phases_v2.projection.adapters.secondary.VectorStoreSink import point_id
from phases_v2.projection.interfaces import VectorDoc, VectorSink

READ_PAGE = 256
BLOCK_ROWS = 1024


class QdrantEndIndex:
    def __init__(
        self,
        client,
        sink: VectorSink,
        *,
        collection: str = ENDS_COLLECTION,
        read_page: int = READ_PAGE,
        block_rows: int = BLOCK_ROWS,
    ):
        self._client = client
        self._sink = sink
        self._collection = collection
        self._read_page = read_page
        self._block_rows = block_rows

    def ensure_collection(self, dimension: int) -> None:
        self._sink.ensure_collection(self._collection, dimension)

    def store(self, ends: list[tuple[str, str]], vectors: list[Any]) -> None:
        self._sink.store(
            self._collection,
            [
                VectorDoc(id=key, text=text, metadata={"end_id": key})
                for key, text in ends
            ],
            vectors,
        )

    def missing(self, end_ids: list[str]) -> set[str]:
        by_point = {point_id(self._collection, key): key for key in end_ids}
        if not by_point:
            return set()
        if not self._client.collection_exists(self._collection):
            return set(end_ids)
        present: set[str] = set()
        points = list(by_point)
        for start in range(0, len(points), self._read_page):
            present.update(
                by_point[str(point.id)]
                for point in self._client.retrieve(
                    self._collection,
                    ids=points[start : start + self._read_page],
                    with_vectors=False,
                    with_payload=False,
                )
            )
        return set(end_ids) - present

    def vectors(self, end_ids: list[str]) -> np.ndarray:
        """Unit vectors of ``end_ids``, one row each, in order."""
        by_point = {point_id(self._collection, key): key for key in end_ids}
        found: dict[str, np.ndarray] = {}
        points = list(by_point)
        for start in range(0, len(points), self._read_page):
            for point in self._client.retrieve(
                self._collection,
                ids=points[start : start + self._read_page],
                with_vectors=True,
                with_payload=False,
            ):
                vector = point.vector
                if isinstance(vector, dict):  # a collection with named vectors
                    vector = next(iter(vector.values()))
                found[by_point[str(point.id)]] = np.asarray(vector, dtype=np.float32)
        missing = [key for key in end_ids if key not in found]
        if missing:
            raise KeyError(
                f"{len(missing)} ends have no vector in {self._collection}, "
                f"for example {missing[0]}. Run the stage again: it embeds the "
                "ends that the ledger lists but the collection lacks, after its "
                "estimate."
            )
        if not end_ids:
            return np.zeros((0, 0), dtype=np.float32)
        matrix = np.vstack([found[key] for key in end_ids])
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.where(norms == 0, 1.0, norms)

    def nearest(
        self,
        end_ids: list[str],
        k: int,
        threshold: float,
        among: list[list[str]] | None = None,
    ) -> dict[str, list[tuple[str, float]]]:
        groups = [list(end_ids)] if among is None else [list(g) for g in among]
        # The queries first, so that their rows are the first rows.
        keys = list(dict.fromkeys([*end_ids, *(key for g in groups for key in g)]))
        if len(set(end_ids)) != len(end_ids):
            raise ValueError("end_ids must not repeat an end")
        matrix = self.vectors(keys)
        row_of = {key: row for row, key in enumerate(keys)}
        columns = [np.array([row_of[key] for key in g], dtype=np.int64) for g in groups]
        best: dict[str, dict[str, float]] = {key: {} for key in end_ids}
        for start in range(0, len(end_ids), self._block_rows):
            # One product per block of queries, against every end; then the
            # columns of each group.
            stop = min(start + self._block_rows, len(end_ids))
            full = matrix[start:stop] @ matrix.T
            for group, cols in zip(groups, columns):
                if not group:
                    continue
                block = full[:, cols]
                # The query of row r is the end of matrix row start + r.
                own = np.nonzero(cols[None, :] == np.arange(start, stop)[:, None])
                block[own] = -np.inf  # never its own neighbour
                take = min(k, len(group))
                top = np.argpartition(-block, take - 1, axis=1)[:, :take]
                for row in range(block.shape[0]):
                    found = best[end_ids[start + row]]
                    for column in top[row]:
                        similarity = float(block[row, column])
                        if similarity >= threshold:
                            other = group[column]
                            if similarity > found.get(other, -np.inf):
                                found[other] = similarity
        return {
            key: sorted(found.items(), key=lambda item: (-item[1], item[0]))
            for key, found in best.items()
        }

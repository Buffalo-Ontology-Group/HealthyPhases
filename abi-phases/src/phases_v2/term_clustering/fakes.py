"""In-memory doubles for the term clustering tests.

The embedding ledger is the projection's ``FakeProjectionLedger``. The result
store keeps its rows in the module's ``InMemoryRowStore``, so its writes are
upserts on the real primary keys, as in the datasets.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import numpy as np

from phases_v2.fakes import InMemoryRowStore
from phases_v2.term_clustering.decisions import latest_per_user, newest_first
from phases_v2.term_clustering.interfaces import (
    PENDING,
    RUNNING,
    ClusteringRequest,
    Decision,
    RequestNotFound,
    Selection,
    SelectionError,
    Statement,
)


class FakeStatementSource:
    def __init__(
        self,
        statements: list[Statement],
        *,
        snapshot: int = 7,
        collection_papers: int | None = None,
        error: str | None = None,
    ):
        self.statements = list(statements)
        self.current = snapshot
        self.collection_papers = collection_papers
        self.error = error
        self.calls: list[tuple] = []

    def select(self, collection_id, model_id, prompt_id, chunker_id, snapshot):
        self.calls.append((collection_id, model_id, prompt_id, chunker_id, snapshot))
        if self.error:
            raise SelectionError(self.error)
        papers = len({s.paper_id for s in self.statements})
        return Selection(
            snapshot=self.current if snapshot is None else snapshot,
            collection_id=collection_id,
            model_id=model_id,
            prompt_id=prompt_id,
            chunker_id=chunker_id,
            collection_papers=self.collection_papers or papers,
            ingested_papers=papers,
            statements=sorted(self.statements, key=lambda s: s.item_id),
        )


class FakeTokenCounter:
    """One token per word."""

    def __init__(self) -> None:
        self.counted: list[str] = []

    def count(self, texts: list[str]) -> int:
        self.counted.extend(texts)
        return sum(len(t.split()) for t in texts)


def hashed_vector(text: str, dimension: int) -> list[float]:
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
    return np.random.default_rng(seed).standard_normal(dimension).tolist()


class FakeEmbedder:
    """Vectors from ``vector_of``; by default a fixed random vector per text."""

    def __init__(
        self,
        dimension: int = 8,
        vector_of: Callable[[str], list[float]] | None = None,
    ):
        self._dimension = dimension
        self._vector_of = vector_of or (lambda t: hashed_vector(t, dimension))
        self.embedded: list[str] = []

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.embedded.extend(texts)
        return [list(self._vector_of(t)) for t in texts]


class FakeVectorStore:
    """A vector sink and reader over one dictionary per collection."""

    def __init__(self) -> None:
        self.collections: dict[str, dict[str, list[float]]] = {}
        self.texts: dict[str, dict[str, str]] = {}

    def ensure_collection(self, name: str, dimension: int) -> None:
        self.collections.setdefault(name, {})
        self.texts.setdefault(name, {})

    def store(self, name, docs, vectors) -> None:
        for doc, vector in zip(docs, vectors):
            self.collections.setdefault(name, {})[doc.id] = list(vector)
            self.texts.setdefault(name, {})[doc.id] = doc.text

    def put(self, name: str, vectors: dict[str, list[float]]) -> None:
        self.collections.setdefault(name, {}).update(vectors)

    def read(self, collection, ids, dimension):
        stored = self.collections.get(collection, {})
        matrix = np.zeros((len(ids), dimension), dtype=np.float32)
        found = np.zeros(len(ids), dtype=bool)
        for i, doc_id in enumerate(ids):
            if doc_id in stored:
                matrix[i] = stored[doc_id]
                found[i] = True
        return matrix, found

    def present(self, collection, ids):
        stored = self.collections.get(collection, {})
        return np.array([doc_id in stored for doc_id in ids], dtype=bool)

    def lose(self, name: str, ids) -> None:
        """Forget stored vectors, as a lost or restored collection would."""
        for doc_id in ids:
            self.collections.get(name, {}).pop(doc_id, None)

    def count(self, name: str) -> int:
        return len(self.collections.get(name, {}))


class FakeClusterer:
    """Plain numerics in place of UMAP and HDBSCAN.

    ``reduce`` keeps the vectors (and their first two columns for a map);
    ``discover`` puts each point with the first earlier leader at cosine
    ``threshold`` or more, and calls clusters under ``min_cluster_size``
    noise. ``noise_for_seed`` makes some points noise at one seed only, to
    test stability.
    """

    def __init__(
        self,
        threshold: float = 0.9,
        noise_for_seed: dict[int, set[int]] | None = None,
    ):
        self.threshold = threshold
        self.noise_for_seed = noise_for_seed or {}
        self.reductions: list[tuple[int, int, float]] = []
        self._seed = 0

    def reduce(self, vectors, *, dimensions, neighbours, min_dist, seed):
        self.reductions.append((dimensions, seed, min_dist))
        self._seed = seed
        if dimensions == 2:
            return np.asarray(vectors)[:, :2].astype(float)
        return np.asarray(vectors, dtype=float)

    def discover(self, points, min_cluster_size):
        unit = points / np.maximum(np.linalg.norm(points, axis=1, keepdims=True), 1e-12)
        leaders: list[int] = []
        labels = np.full(len(points), -1)
        for i in range(len(points)):
            for k, leader in enumerate(leaders):
                if unit[i] @ unit[leader] >= self.threshold:
                    labels[i] = k
                    break
            else:
                leaders.append(i)
                labels[i] = len(leaders) - 1
        sizes = np.bincount(labels, minlength=len(leaders))
        labels = np.where(sizes[labels] >= min_cluster_size, labels, -1)
        for i in self.noise_for_seed.get(self._seed, set()):
            labels[i] = -1
        # Number the clusters 0, 1, ... in order of first point, as HDBSCAN does.
        kept = sorted(set(labels.tolist()) - {-1})
        renumber = {old: new for new, old in enumerate(kept)}
        labels = np.array([renumber.get(int(lab), -1) for lab in labels])
        return labels, np.where(labels >= 0, 1.0, 0.0)


class FakeResultStore:
    def __init__(self, rows: InMemoryRowStore | None = None) -> None:
        self.rows = rows or InMemoryRowStore()

    def run(self, run_id: str) -> dict[str, Any] | None:
        for row in self.rows.rows("term_cluster_runs"):
            if row["run_id"] == run_id:
                return dict(row)
        return None

    def write_run(self, row: dict[str, Any]) -> None:
        self.rows.write_rows("term_cluster_runs", [row])

    def clear(self, run_id: str) -> None:
        for name in ("term_clusters", "term_cluster_members", "term_cluster_relations"):
            self.rows.delete_rows(name, "run_id", [run_id])

    def write_clusters(self, rows: list[dict[str, Any]]) -> None:
        self.rows.write_rows("term_clusters", rows)

    def write_members(self, rows: list[dict[str, Any]]) -> None:
        self.rows.write_rows("term_cluster_members", rows)

    def write_relations(self, rows: list[dict[str, Any]]) -> None:
        self.rows.write_rows("term_cluster_relations", rows)

    def running(self) -> list[dict[str, Any]]:
        return [
            dict(row)
            for row in self.rows.rows("term_cluster_runs")
            if row["status"] == RUNNING
        ]


class FakeRequestStore:
    def __init__(self, broken: bool = False) -> None:
        self.requests: dict[str, ClusteringRequest] = {}
        self._broken = broken

    def save(self, request: ClusteringRequest) -> None:
        if self._broken:
            raise RuntimeError("request store unreachable")
        self.requests[request.request_id] = request

    def get(self, request_id: str) -> ClusteringRequest:
        try:
            return self.requests[request_id]
        except KeyError as missing:
            raise RequestNotFound(request_id) from missing

    def _sorted(self, found, newest_first: bool = False):
        return sorted(
            found,
            key=lambda r: r.requested_at or datetime.min.replace(tzinfo=UTC),
            reverse=newest_first,
        )

    def pending(self) -> list[ClusteringRequest]:
        return self._sorted(r for r in self.requests.values() if r.status == PENDING)

    def active(self) -> list[ClusteringRequest]:
        return self._sorted(
            r for r in self.requests.values() if r.status in (PENDING, RUNNING)
        )

    def recent(self, limit: int = 50, requested_by=None) -> list[ClusteringRequest]:
        found = list(self.requests.values())
        if requested_by is not None:
            found = [r for r in found if r.requested_by in set(requested_by)]
        return self._sorted(found, newest_first=True)[:limit]

    def for_run(self, run_id: str) -> list[ClusteringRequest]:
        return self._sorted(
            (
                r
                for r in self.requests.values()
                if run_id in (r.planned_run_id, r.run_id)
            ),
            newest_first=True,
        )


class FakeHostResources:
    """Free memory and disk as set; 64 GB of each by default."""

    def __init__(self, memory: int = 64 * 10**9, disk: int = 64 * 10**9) -> None:
        self.memory = memory
        self.disk = disk

    def free_memory(self) -> int:
        return self.memory

    def free_disk(self) -> int:
        return self.disk


class FakeDecisionStore:
    """Keeps every decision, as the dataset does; ``broken`` fails every call."""

    def __init__(self, broken: bool = False) -> None:
        self.decisions: dict[str, Decision] = {}
        self.broken = broken

    def _check(self) -> None:
        if self.broken:
            raise RuntimeError("decision store unreachable")

    def add(self, decision: Decision) -> None:
        self._check()
        self.decisions[decision.decision_id] = decision

    def current(self, run_id: str, node: str | None = None) -> list[Decision]:
        self._check()
        return latest_per_user(
            d
            for d in self.decisions.values()
            if d.run_id == run_id and (node is None or d.node == node)
        )

    def history(self, run_id: str, node: str, limit: int = 100) -> list[Decision]:
        self._check()
        found = (
            d for d in self.decisions.values() if d.run_id == run_id and d.node == node
        )
        return newest_first(found)[:limit]

"""In-memory doubles for the disagreements domain tests."""

from __future__ import annotations

import math
from typing import Any

from phases_v2.disagreements.interfaces import ENDS_MODEL, VECTOR_CLAIM_ENDS


class FakeClaimStore:
    """The claim datasets and the ledger as dictionaries, keyed as the real
    schemas are, so a write of the same key replaces the row."""

    def __init__(self, relations: list[dict[str, Any]] | None = None) -> None:
        self.relations = list(relations or [])
        self.claims_by_id: dict[str, dict[str, Any]] = {}
        self.ends: dict[str, dict[str, Any]] = {}
        self.pairs: dict[str, dict[str, Any]] = {}
        self.ledger: dict[str, set[str]] = {}
        self.writes: list[str] = []

    def outstanding_relations(self, model_id, target, paper_ids, after, limit):
        done = self.ledger.get(target, set())
        rows = sorted(
            (
                r
                for r in self.relations
                if r["model_id"] == model_id
                and r["relation_id"] > after
                and r["relation_id"] not in done
                and (paper_ids is None or r["paper_id"] in paper_ids)
            ),
            key=lambda r: r["relation_id"],
        )
        return rows[:limit]

    def known_ends(self, end_ids):
        return {key for key in end_ids if key in self.ends}

    def write_ends(self, rows):
        if rows:
            self.writes.append("claim_ends")
        for row in rows:
            self.ends[row["end_id"]] = dict(row)

    def write_claims(self, rows, target, keys):
        if rows:
            self.writes.append("claims")
        for row in rows:
            self.claims_by_id[row["claim_id"]] = dict(row)
        self.record(target, keys)

    def record(self, target, keys):
        if keys:
            self.writes.append("projections")
        self.ledger.setdefault(target, set()).update(keys)

    def claims(self, model_id, paper_ids):
        return [
            dict(c)
            for c in self.claims_by_id.values()
            if c["model_id"] == model_id
            and (paper_ids is None or c["paper_id"] in paper_ids)
        ]

    def end_texts(self, end_ids):
        return {key: self.ends[key]["text"] for key in end_ids if key in self.ends}

    def embedded_ends(self):
        return set(self.ledger.get(VECTOR_CLAIM_ENDS, set()))

    def record_embedded(self, end_ids):
        self.record(VECTOR_CLAIM_ENDS, end_ids)

    def known_pairs(self, rule_id):
        return {key for key, row in self.pairs.items() if row["rule_id"] == rule_id}

    def write_pairs(self, rows):
        if rows:
            self.writes.append("claim_pairs")
        for row in rows:
            self.pairs[row["pair_id"]] = dict(row)


class TableEmbedder:
    """Vectors from a table by text. A text not in the table gets a one-hot
    vector of its own, from the last dimension down: cosine 0 with every other
    such text. Counts what it embedded."""

    def __init__(
        self,
        table: dict[str, list[float]] | None = None,
        dimension: int = 16,
        model: str = ENDS_MODEL,
    ):
        self.model = model
        self.table = {text: list(v) for text, v in (table or {}).items()}
        self._dimension = dimension
        self._spare = dimension - 1
        self.embedded: list[str] = []
        self.calls = 0

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        self.embedded.extend(texts)
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        if text not in self.table:
            if self._spare < 0:
                raise RuntimeError("TableEmbedder has no dimension left")
            vector = [0.0] * self._dimension
            vector[self._spare] = 1.0
            self._spare -= 1
            self.table[text] = vector
        return self.table[text]


class FakeEndIndex:
    """Exact cosine neighbours over the stored vectors."""

    def __init__(self) -> None:
        self.vectors: dict[str, list[float]] = {}
        self.dimension: int | None = None
        self.stores = 0

    def ensure_collection(self, dimension: int) -> None:
        self.dimension = dimension

    def store(self, ends, vectors) -> None:
        self.stores += 1
        for (key, _text), vector in zip(ends, vectors):
            self.vectors[key] = list(vector)

    def missing(self, end_ids):
        return {key for key in end_ids if key not in self.vectors}

    def nearest(self, end_ids, k, threshold):
        missing = [key for key in end_ids if key not in self.vectors]
        if missing:
            raise KeyError(f"{len(missing)} ends have no vector")
        out = {}
        for key in end_ids:
            scored = [
                (other, _cosine(self.vectors[key], self.vectors[other]))
                for other in end_ids
                if other != key
            ]
            scored = [item for item in scored if item[1] >= threshold]
            scored.sort(key=lambda item: (-item[1], item[0]))
            out[key] = scored[:k]
        return out


def _cosine(a: list[float], b: list[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0

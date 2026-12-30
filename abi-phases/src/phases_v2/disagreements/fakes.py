"""In-memory doubles for the disagreements domain tests."""

from __future__ import annotations

import math
from typing import Any

from phases_v2.disagreements.interfaces import (
    ENDS_MODEL,
    SOURCE_ARGUMENT,
    SOURCE_CONDITIONAL,
    SOURCE_KEYS,
    SOURCE_RELATION,
    VECTOR_CLAIM_ENDS,
)


class FakeClaimStore:
    """The claim datasets and the ledger as dictionaries, keyed as the real
    schemas are, so a write of the same key replaces the row."""

    def __init__(
        self,
        relations: list[dict[str, Any]] | None = None,
        arguments: list[dict[str, Any]] | None = None,
        conditionals: list[dict[str, Any]] | None = None,
    ) -> None:
        self.rows: dict[str, list[dict[str, Any]]] = {
            SOURCE_RELATION: list(relations or []),
            SOURCE_ARGUMENT: list(arguments or []),
            SOURCE_CONDITIONAL: list(conditionals or []),
        }
        self.claims_by_id: dict[str, dict[str, Any]] = {}
        self.ends: dict[str, dict[str, Any]] = {}
        self.pairs: dict[str, dict[str, Any]] = {}
        self.ledger: dict[str, set[str]] = {}
        self.writes: list[str] = []

    @property
    def relations(self) -> list[dict[str, Any]]:
        return self.rows[SOURCE_RELATION]

    def outstanding(self, source, model_id, prompt_id, target, paper_ids, after, limit):
        done = self.ledger.get(target, set())
        key = SOURCE_KEYS[source]
        rows = sorted(
            (
                r
                for r in self.rows[source]
                if r["model_id"] == model_id
                and (prompt_id is None or r["prompt_id"] == prompt_id)
                and r[key] > after
                and r[key] not in done
                and (paper_ids is None or r["paper_id"] in paper_ids)
            ),
            key=lambda r: r[key],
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

    def claims(self, model_id, paper_ids, sources):
        return [
            dict(c)
            for c in self.claims_by_id.values()
            if c["model_id"] == model_id
            and (paper_ids is None or c["paper_id"] in paper_ids)
            and c["source"] in sources
            and (sources[c["source"]] is None or c["prompt_id"] == sources[c["source"]])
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
        #: ``(end_ids, groups)`` of each ``nearest`` call.
        self.calls: list[tuple[list[str], list[list[str]]]] = []

    def ensure_collection(self, dimension: int) -> None:
        self.dimension = dimension

    def store(self, ends, vectors) -> None:
        self.stores += 1
        for (key, _text), vector in zip(ends, vectors):
            self.vectors[key] = list(vector)

    def missing(self, end_ids):
        return {key for key in end_ids if key not in self.vectors}

    def nearest(self, end_ids, k, threshold, among=None):
        groups = [list(end_ids)] if among is None else among
        everything = set(end_ids).union(*map(set, groups))
        missing = [key for key in everything if key not in self.vectors]
        if missing:
            raise KeyError(f"{len(missing)} ends have no vector")
        self.calls.append((list(end_ids), [list(g) for g in groups]))
        out = {}
        for key in end_ids:
            best: dict[str, float] = {}
            for group in groups:
                scored = [
                    (other, _cosine(self.vectors[key], self.vectors[other]))
                    for other in group
                    if other != key
                ]
                scored = [item for item in scored if item[1] >= threshold]
                scored.sort(key=lambda item: (-item[1], item[0]))
                for other, similarity in scored[:k]:
                    best[other] = max(similarity, best.get(other, -1.0))
            out[key] = sorted(best.items(), key=lambda item: (-item[1], item[0]))
        return out


def _cosine(a: list[float], b: list[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


class FakeJudgementStore:
    """Candidate pairs, the judgements and the links as dictionaries, keyed
    as the real schemas are. ``fail_on_write``: the write of that number
    (1 for the first) raises, as a crash between two batches would;
    ``fail_between_writes``: it stores its judgements and raises before its
    links, as a crash between the two writes of a batch would."""

    def __init__(self, pairs: list[dict[str, Any]] | None = None) -> None:
        self.pairs = list(pairs or [])
        self.judgements: dict[str, dict[str, Any]] = {}
        self.links: dict[str, dict[str, Any]] = {}
        self.prompts: dict[str, Any] = {}
        self.writes: list[tuple[int, int]] = []
        self.fail_on_write: int | None = None
        #: The write of that number stores its judgements, then raises
        #: before its links.
        self.fail_between_writes: int | None = None
        #: ``a_``/``b_`` + paper, chunk and quote of each pair's claims.
        self.claims = {
            (p["claim_a_id"], p["claim_b_id"]): {
                f"{side}_{key}": p[f"{side}_{key}"]
                for side in ("a", "b")
                for key in ("paper_id", "chunk_id", "quote")
            }
            for p in self.pairs
        }

    def _in_scope(self, pair, rule_id, model_id, paper_ids, pairs="effect") -> bool:
        effects = all(
            (pair.get(f"{side}_kind") or "effect") == "effect" for side in ("a", "b")
        )
        return (
            effects == (pairs == "effect")
            and pair["rule_id"] == rule_id
            and pair["model_id"] == model_id
            and (
                paper_ids is None
                or (pair["a_paper_id"] in paper_ids and pair["b_paper_id"] in paper_ids)
            )
        )

    def outstanding_pairs(
        self, rule_id, model_id, prompt_id, paper_ids, limit, pairs="effect"
    ):
        done = {
            (j["claim_a_id"], j["claim_b_id"])
            for j in self.judgements.values()
            if j["model_id"] == model_id
            and j["prompt_id"] == prompt_id
            and j["status"] == "succeeded"
        }
        rows = sorted(
            (
                dict(p)
                for p in self.pairs
                if self._in_scope(p, rule_id, model_id, paper_ids, pairs)
                and (p["claim_a_id"], p["claim_b_id"]) not in done
            ),
            key=lambda p: p["pair_id"],
        )
        return rows if limit is None else rows[:limit]

    def count_pairs(self, rule_id, model_id, paper_ids, pairs="effect"):
        return sum(
            self._in_scope(p, rule_id, model_id, paper_ids, pairs) for p in self.pairs
        )

    def is_registered(self, prompt_id):
        return prompt_id in self.prompts

    def register_prompt(self, prompt):
        self.prompts[prompt.prompt_id] = prompt

    def write_batch(self, judgements, links):
        if self.fail_on_write == len(self.writes) + 1:
            self.fail_on_write = None
            raise OSError("the store went away")
        for row in judgements:
            self.judgements[row["judgement_id"]] = dict(row)
        if self.fail_between_writes == len(self.writes) + 1:
            self.fail_between_writes = None
            raise OSError("the store went away after the judgements")
        self.writes.append((len(judgements), len(links)))
        self.write_links(links)

    def judgements_without_link(self, model_id, prompt_id):
        linked = {row["judgement_id"] for row in self.links.values()}
        rows = []
        for key in sorted(self.judgements):
            j = self.judgements[key]
            if (
                j["model_id"] == model_id
                and j["prompt_id"] == prompt_id
                and j["status"] == "succeeded"
                and j["link"] in ("supports", "contradicts", "undermines")
                and key not in linked
            ):
                pair = self.claims[(j["claim_a_id"], j["claim_b_id"])]
                rows.append({**j, **pair})
        return rows

    def write_links(self, links):
        for row in links:
            self.links[row["link_id"]] = dict(row)


class ScriptedPairModel:
    """Answers each rendered prompt from ``answer(prompt, call_number)``,
    which returns the raw answer or raises a ``ModelFailed``. Thread-safe;
    reports ``input_tokens`` and ``output_tokens`` per answered call."""

    def __init__(self, answer, input_tokens: int = 1000, output_tokens: int = 100):
        import threading

        from phases_v2.extraction.adapters.secondary.LangchainExtractionModel import (
            Usage,
        )

        self._answer = answer
        self._lock = threading.Lock()
        self._usage = Usage()
        self._make = Usage
        self._tokens = (input_tokens, output_tokens)
        self.prompts: list[str] = []
        self.tool = {"type": "function", "function": {"name": "submit_judgement"}}

    @property
    def calls(self) -> int:
        return len(self.prompts)

    def usage(self):
        with self._lock:
            return self._usage

    def complete(self, prompt: str) -> str:
        from phases_v2.extraction.interfaces import InvalidAnswer, ModelFailed

        with self._lock:
            self.prompts.append(prompt)
            number = len(self.prompts)
        try:
            raw = self._answer(prompt, number)
        except InvalidAnswer:
            self._count()
            raise
        except ModelFailed:
            raise
        self._count()
        return raw

    def _count(self) -> None:
        with self._lock:
            self._usage = self._make(
                self._usage.calls + 1,
                self._usage.input_tokens + self._tokens[0],
                self._usage.output_tokens + self._tokens[1],
            )


class FakeArguerStore:
    """The inputs of the arguers stage as lists, and ``arguers`` as a
    dictionary keyed by claim id. ``judgements``: rows with ``claim_a_id``,
    ``claim_b_id``, ``arguer_a``, ``arguer_b``, ``model_id``, ``status``."""

    def __init__(
        self,
        arguments: list[dict[str, Any]] | None = None,
        claims: list[dict[str, Any]] | None = None,
        judgements: list[dict[str, Any]] | None = None,
        papers: dict[str, dict[str, Any]] | None = None,
        works: dict[str, dict[str, Any]] | None = None,
        missing: set[str] | None = None,
    ) -> None:
        self.arguments = list(arguments or [])
        self.claims = list(claims or [])
        self.judgements = list(judgements or [])
        self.records = dict(papers or {})
        self.stored_works = dict(works or {})
        self.missing = set(missing or ())
        self.arguers: dict[str, dict[str, Any]] = {}
        self.writes = 0

    def _sides(self, model_id):
        for j in self.judgements:
            if j["status"] == "succeeded" and j["model_id"] == model_id:
                yield j["claim_a_id"], j["arguer_a"]
                yield j["claim_b_id"], j["arguer_b"]

    def argument_claims(self, model_id):
        return [a for a in self.arguments if a["model_id"] == model_id]

    def relation_claims(self, model_id):
        return self._judged_claims(model_id, "relation")

    def conditional_claims(self, model_id):
        return self._judged_claims(model_id, "conditional")

    def _judged_claims(self, model_id, source):
        judged = {claim for claim, _ in self._sides(model_id)}
        return [
            {
                k: c.get(k)
                for k in ("claim_id", "source_id", "paper_id", "chunk_id", "quote")
            }
            for c in self.claims
            if c["model_id"] == model_id
            and c["source"] == source
            and c["claim_id"] in judged
        ]

    def votes(self, model_id):
        found: dict[str, tuple[int, int]] = {}
        for claim, arguer in self._sides(model_id):
            cited, own = found.get(claim, (0, 0))
            found[claim] = (cited + (arguer == "cited"), own + (arguer == "this_paper"))
        return found

    def papers(self, paper_ids):
        return {p: self.records[p] for p in paper_ids if p in self.records}

    def works(self, work_ids):
        return {w: self.stored_works[w] for w in work_ids if w in self.stored_works}

    def missing_work_ids(self, work_ids):
        return self.missing & set(work_ids)

    def digests(self, model_id):
        return {
            key: row["digest"]
            for key, row in self.arguers.items()
            if row["model_id"] == model_id
        }

    def write_arguers(self, rows):
        self.writes += 1
        for row in rows:
            self.arguers[row["claim_id"]] = dict(row)

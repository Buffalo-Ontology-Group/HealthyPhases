"""In-memory doubles for the projection domain tests."""

from __future__ import annotations

from typing import Any


class FakeTripleSink:
    """A triple store as a set per graph — RDF semantics, which is the point."""

    def __init__(self) -> None:
        self.graphs: dict[str, set[tuple]] = {}
        self.inserts = 0

    def insert(self, graph_uri: str, triples: list[tuple]) -> None:
        self.inserts += 1
        self.graphs.setdefault(graph_uri, set()).update(triples)

    def count(self, graph_uri: str) -> int:
        return len(self.graphs.get(graph_uri, set()))


class FakeProjectionLedger:
    def __init__(self) -> None:
        self.keys: dict[str, set[str]] = {}

    def projected_keys(self, target: str) -> set[str]:
        return set(self.keys.get(target, set()))

    def record(self, target: str, keys: list[str]) -> None:
        self.keys.setdefault(target, set()).update(keys)


class FakeExtractionReader:
    """Reads from lists, and can be frozen to simulate a pinned snapshot."""

    def __init__(
        self, papers=None, chunks=None, extractions=None, items=None, prompts=None
    ):
        self._prompts = list(prompts or [])
        self._papers = list(papers or [])
        self._chunks = list(chunks or [])
        self._extractions = list(extractions or [])
        self._items = list(items or [])

    def add_extraction(self, extraction: dict[str, Any], items=None) -> None:
        self._extractions.append(extraction)
        self._items.extend(items or [])

    def prompts(self):
        return list(self._prompts)

    def papers(self):
        return list(self._papers)

    def chunks(self):
        return list(self._chunks)

    def succeeded_extractions(self):
        return list(self._extractions)

    def items_for(self, extraction_ids):
        wanted = set(extraction_ids)
        return [item for item in self._items if item["extraction_id"] in wanted]


class FakeEmbedder:
    """Deterministic pseudo-embeddings, and a count of how many were computed."""

    def __init__(self, dimension: int = 4):
        self._dimension = dimension
        self.embedded: list[str] = []

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.embedded.extend(texts)
        return [
            [float(len(text) + i) for i in range(self._dimension)] for text in texts
        ]


class FakeVectorSink:
    def __init__(self) -> None:
        self.collections: dict[str, dict[str, Any]] = {}

    def ensure_collection(self, name: str, dimension: int) -> None:
        self.collections.setdefault(name, {})

    def store(self, name, docs, vectors) -> None:
        target = self.collections.setdefault(name, {})
        for doc, vector in zip(docs, vectors):
            target[doc.id] = (doc, vector)

    def count(self, name: str) -> int:
        return len(self.collections.get(name, {}))


class FakeGraphStore:
    """An in-memory triple store (rdflib), which runs SPARQL as a real one
    does: the blueprint rules and the reads of the ARGO projection run in it."""

    def __init__(self) -> None:
        import rdflib

        self.dataset = rdflib.Dataset()
        self.inserts = 0
        self.removes = 0

    def _graph(self, graph_uri: str):
        import rdflib

        return self.dataset.graph(rdflib.URIRef(graph_uri))

    def insert(self, graph_uri: str, triples: list[tuple]) -> None:
        self.inserts += 1
        graph = self._graph(graph_uri)
        for triple in triples:
            graph.add(triple)

    def remove(self, graph_uri: str, triples: list[tuple]) -> None:
        self.removes += 1
        graph = self._graph(graph_uri)
        for triple in triples:
            graph.remove(triple)

    def construct(self, query: str) -> set[tuple]:
        return set(self.dataset.query(query))

    def select(self, query: str) -> list[tuple]:
        return [tuple(row) for row in self.dataset.query(query)]

    def count(self, graph_uri: str) -> int:
        return len(self._graph(graph_uri))

    def triples(self, graph_uri: str) -> set[tuple]:
        return set(self._graph(graph_uri))


class FakeArgumentReader:
    """The datasets of the ARGO graph, as lists a test can change."""

    def __init__(self, claims=None, arguments=None, arguers=None, links=None):
        self.claim_rows = list(claims or [])
        self.argument_rows = list(arguments or [])
        self.arguer_rows = list(arguers or [])
        self.link_rows = list(links or [])
        self.link_filters: list[tuple[tuple[str, ...], float]] = []

    def claims(self):
        return [dict(row) for row in self.claim_rows]

    def arguments(self):
        return [dict(row) for row in self.argument_rows]

    def arguers(self):
        return [dict(row) for row in self.arguer_rows]

    def links(self, prompt_ids, min_match_score):
        self.link_filters.append((tuple(prompt_ids), min_match_score))
        return [
            dict(row)
            for row in self.link_rows
            if row["prompt_id"] in prompt_ids and row["match_score"] >= min_match_score
        ]


#: The pair prompt and score of :func:`argo_fixture`'s links.
ARGO_FIXTURE_PROMPT = "pair_judgement_test"
ARGO_FIXTURE_SCORE = 0.75


def argo_fixture() -> FakeArgumentReader:
    """Three papers: A makes claim ``a1`` and reports (cites) ``a2``; B makes
    ``b1``; C makes a pass-1 hypothesis. B and A contradict each other; A's
    cited claim supports B's; C's hypothesis undermines B's claim."""

    def relation(claim_id, paper, chunk, subject, direction, target, quote):
        return {
            "claim_id": claim_id,
            "source": "relation",
            "source_id": f"rel-{claim_id}",
            "paper_id": paper,
            "chunk_id": chunk,
            "extraction_id": f"ext-{chunk}",
            "model_id": "m",
            "prompt_id": "relations",
            "subject_text": subject,
            "participant_text": None,
            "target_text": target,
            "direction": direction,
            "quote": quote,
        }

    def link(
        link_id,
        a,
        b,
        name,
        direction,
        paper_a,
        paper_b,
        arguer_a="this_paper",
        arguer_b="this_paper",
        score=0.9,
    ):
        return {
            "link_id": link_id,
            "judgement_id": f"j-{link_id}",
            "argo_name": name,
            "direction": direction,
            "match_method": "embedding_knn",
            "match_score": score,
            "model_id": "m",
            "prompt_id": ARGO_FIXTURE_PROMPT,
            "claim_a_id": a,
            "claim_b_id": b,
            "paper_a_id": paper_a,
            "paper_b_id": paper_b,
            "arguer_a": arguer_a,
            "arguer_b": arguer_b,
            "subject_match": "same",
            "target_match": "same",
        }

    from phases_v2.identity import claim_id

    c1 = claim_id("argument", "arg-c1")
    return FakeArgumentReader(
        claims=[
            relation(
                "a1",
                "pA",
                "chA1",
                "spending time alone",
                "decreases",
                "loneliness",
                "those who chose solitude felt less lonely",
            ),
            relation(
                "a2",
                "pA",
                "chA2",
                "being alone",
                "increases",
                "loneliness",
                "Being alone can of course induce loneliness[27]",
            ),
            relation(
                "b1",
                "pB",
                "chB1",
                "spending time alone",
                "increases",
                "loneliness",
                "time alone predicted more loneliness",
            ),
        ],
        arguments=[
            {
                "argument_id": "arg-c1",
                "item_id": "item-c1",
                "extraction_id": "ext-chC1",
                "chunk_id": "chC1",
                "paper_id": "pC",
                "model_id": "m",
                "prompt_id": "arguments",
                "arguer": "this_paper",
                "citation": None,
                "conclusion": "Solitude chosen freely does not increase loneliness",
                "quote": "we expect chosen solitude to leave loneliness unchanged",
                "status": "hypothesis",
                "premises": [
                    {
                        "statement": "Chosen solitude restores energy",
                        "quote": "solitude restores energy",
                    }
                ],
                "suppositions": ["People choose their time alone"],
            }
        ],
        arguers=[
            {
                "claim_id": "a1",
                "paper_id": "pA",
                "kind": "this_paper",
                "citation": None,
                "cited_work_id": None,
                "cited_work_title": None,
                "cited_work_year": None,
                "authors": [
                    {
                        "name": "Ana Lee",
                        "author_id": "https://openalex.org/A1",
                        "orcid": "https://orcid.org/0000-0000-0000-0001",
                    },
                    {"name": "Bo Kim", "author_id": None, "orcid": None},
                ],
            },
            {
                "claim_id": "a2",
                "paper_id": "pA",
                "kind": "cited",
                "citation": "[27]",
                "cited_work_id": "W27",
                "cited_work_title": "Being alone",
                "cited_work_year": 2019,
                "authors": [
                    {
                        "name": "Cy Ray",
                        "author_id": "https://openalex.org/A27",
                        "orcid": None,
                    }
                ],
            },
            {
                "claim_id": "b1",
                "paper_id": "pB",
                "kind": "this_paper",
                "citation": None,
                "cited_work_id": None,
                "cited_work_title": None,
                "cited_work_year": None,
                "authors": [{"name": "Di Fox"}],
            },
        ],
        links=[
            link("l1", "a1", "b1", "contradicts", "both", "pA", "pB"),
            link("l2", "a2", "b1", "supports", "a_to_b", "pA", "pB", arguer_a="cited"),
            link(
                "l3",
                *sorted(("b1", c1)),
                "undermines",
                "b_to_a" if c1 > "b1" else "a_to_b",
                *(("pB", "pC") if c1 > "b1" else ("pC", "pB")),
            ),
        ],
    )

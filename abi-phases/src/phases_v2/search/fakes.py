"""In-memory fakes implementing the search ports.

Used by the domain tests and by the generic port-contract checks in
``contracts.py`` so any real adapter can be validated against the same
expectations.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from phases_v2.search.models import ItemLocation, LinkHit, LinkQuery, SemanticMatch
from phases_v2.search.paths import matches_path, parent_paths
from phases_v2.search.search_keywords import matches_term


@dataclass
class FakeItem:
    item_id: str
    text: str
    location: ItemLocation
    # Higher = more similar to any query, for deterministic semantic ordering.
    similarity: float = 0.5


@dataclass
class FakeSemanticIndex:
    items: list[FakeItem] = field(default_factory=list)

    def search_all(self, query, score_threshold=None, models=None, paper_ids=None):
        return sorted(
            self.search(query, len(self.items), score_threshold, models, paper_ids),
            key=lambda hit: (-hit.score, hit.item_id),
        )

    def search(
        self,
        query: str,
        k: int,
        score_threshold: float | None = None,
        models: list[str] | None = None,
        paper_ids: list[str] | None = None,
    ) -> list[SemanticMatch]:
        ranked = sorted(self.items, key=lambda i: i.similarity, reverse=True)
        out = [
            SemanticMatch(item_id=i.item_id, text=i.text, score=i.similarity)
            for i in ranked
            if paper_ids is None or i.location.paper_id in paper_ids
            if not models or i.location.model_id in models
            if score_threshold is None or i.similarity >= score_threshold
        ]
        return out[:k]


@dataclass
class FakeExtractedItems:
    items: list[FakeItem] = field(default_factory=list)

    def download_paper(self, item_id):
        raise FileNotFoundError(item_id)

    def download_paper_by_id(self, paper_id):
        raise FileNotFoundError(paper_id)

    def snapshot(self):
        return None

    def at_snapshot(self, snapshot):
        from copy import deepcopy

        return deepcopy(self)

    def keyword_count(self, tokens, prompts=None, models=None, paths=None, papers=None):
        return len(
            self.keyword_search(
                tokens, prompts, len(self.items), models, paths, papers=papers
            )
        )

    def matching_item_ids(self, prompts=None, models=None, paths=None, papers=None):
        return {
            i.item_id
            for i in self.items
            if not prompts or i.location.prompt_name in prompts
            if not models or i.location.model_id in models
            if not paths or matches_path(i.location.source_path, paths)
            if papers is None or i.location.paper_id in papers
        }

    def resolve_locations(self, item_ids: list[str]) -> dict[str, ItemLocation]:
        by_id = {i.item_id: i.location for i in self.items}
        return {i: by_id[i] for i in item_ids if i in by_id}

    def keyword_search(
        self,
        tokens: list[str],
        prompts: list[str] | None,
        limit: int,
        models: list[str] | None = None,
        paths: list[str] | None = None,
        offset: int = 0,
        papers: list[str] | None = None,
    ) -> list[tuple[str, str, ItemLocation]]:
        if not tokens:
            return []
        wanted = set(prompts) if prompts else None
        rows: list[tuple[str, str, ItemLocation]] = []
        for item in self.items:
            if paths and not matches_path(item.location.source_path, paths):
                continue
            if papers is not None and item.location.paper_id not in papers:
                continue
            if models and item.location.model_id not in models:
                continue
            text = item.text.lower()
            if not all(matches_term(text, tok) for tok in tokens):
                continue
            if wanted is not None and item.location.prompt_name not in wanted:
                continue
            rows.append((item.item_id, item.text, item.location))
        rows.sort(
            key=lambda row: (row[2].paper_name or "", row[2].chunk_seq or 0, row[0])
        )
        return rows[offset : offset + limit]

    def list_prompts(self) -> list[str]:
        return sorted(
            {i.location.prompt_name for i in self.items if i.location.prompt_name}
        )

    def list_models(self) -> list[str]:
        return sorted({i.location.model_id for i in self.items if i.location.model_id})

    def list_paths(self) -> list[str]:
        return parent_paths(
            [i.location.source_path for i in self.items if i.location.source_path]
        )

    def paper_ids_for_paths(self, paths: list[str]) -> list[str]:
        return sorted(
            {
                i.location.paper_id
                for i in self.items
                if i.location.paper_id and matches_path(i.location.source_path, paths)
            }
        )


@dataclass
class FakeLink:
    """A link and the four ends of its claims (end id -> text)."""

    hit: LinkHit
    ends: dict[str, str] = field(default_factory=dict)


def _query_match(words: bool, score: float | None) -> str | None:
    if words and score is not None:
        return "words and meaning"
    if words:
        return "words"
    return None if score is None else "meaning"


@dataclass
class FakeClaimLinks:
    """The links port, with the matching and order the adapter promises."""

    links: list[FakeLink] = field(default_factory=list)
    queries: list[LinkQuery] = field(default_factory=list)

    def at_snapshot(self, snapshot):
        return self

    def links_page(self, query: LinkQuery, limit: int, offset: int):
        self.queries.append(query)
        scores = dict(query.end_scores)
        found = []
        for link in self.links:
            hit = link.hit
            if query.links and hit.link not in query.links:
                continue
            if query.models and hit.model_id not in query.models:
                continue
            if query.arguers and any(
                (arguer or "unattributed") not in query.arguers
                for arguer in (hit.a_arguer, hit.b_arguer)
            ):
                continue
            if query.papers is not None and not (
                hit.a_paper_id in query.papers and hit.b_paper_id in query.papers
            ):
                continue
            if query.matches_all:
                found.append((False, None, hit))
                continue
            words = bool(query.tokens) and any(
                all(matches_term(text, token) for token in query.tokens)
                for text in link.ends.values()
            )
            near = [scores[end] for end in link.ends if end in scores]
            if not words and not near:
                continue
            score = max(near) if near else None
            found.append(
                (
                    words,
                    score,
                    replace(
                        hit, query_score=score, query_match=_query_match(words, score)
                    ),
                )
            )
        found.sort(
            key=lambda row: (
                not row[0],
                row[1] is None,
                -(row[1] or 0.0),
                row[2].match_score is None,
                -(row[2].match_score or 0.0),
                row[2].link_id,
            )
        )
        return [row[2] for row in found[offset : offset + limit]], len(found)


@dataclass
class FakeEndMatch:
    """Ends near any query, with fixed scores; counts the queries embedded."""

    scores: dict[str, float] = field(default_factory=dict)
    calls: list[tuple[str, float]] = field(default_factory=list)

    def match(self, query: str, threshold: float) -> list[tuple[str, float]]:
        self.calls.append((query, threshold))
        return sorted(
            ((end, score) for end, score in self.scores.items() if score >= threshold),
            key=lambda item: (-item[1], item[0]),
        )

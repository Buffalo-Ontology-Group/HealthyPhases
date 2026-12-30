"""SearchService — business logic for reverse search.

Orchestrates the semantic index and the extracted-items ports into ranked,
fully-located :class:`SearchHit` results. Knows nothing about Qdrant, DuckDB or
OpenAI. Ported from ``phases.app.domain.SearchService``.
"""

from __future__ import annotations

from collections.abc import Iterator

from phases_v2.search.interfaces import (
    IClaimLinksPort,
    IEndMatchPort,
    IExtractedItemsPort,
    INativeSemanticIndexPort,
    ISemanticIndexPort,
)
from phases_v2.search.models import LinkHit, LinkQuery, SearchHit
from phases_v2.search.paths import matches_path
from phases_v2.search.result_cache import SearchResultCache
from phases_v2.search.search_keywords import tokenize

# Semantic search over-fetches before optional prompt filtering so a tight
# facet doesn't starve the result set.
_SEMANTIC_OVERFETCH = 4
_MAX_K = 100
#: The Disagreements search matches the query to a claim end by embedding at
#: this cosine similarity or above, unless the request gives its own minimum
#: score. Provisional, like the candidate threshold of the pairs: checked on
#: the known case ("loneliness", "spending time alone"), see the README.
DEFAULT_END_THRESHOLD = 0.6
#: The lowest minimum score a Disagreements search accepts. Below it, a query
#: is near most of the claim ends (on production, 2026-12-05: "loneliness" is
#: at 0.4 or above from 1,926 of 14,151 ends, and at 0.3 or above from 4,408),
#: and every page would read them all.
MIN_END_THRESHOLD = 0.4
_EXPORT_PAGE = 500


class DisagreementsUnavailable(RuntimeError):
    """This deployment has no claim links to search."""


class EndMatchUnavailable(RuntimeError):
    """The query could not be matched to the claim ends by meaning."""


class InvalidLinkSearch(ValueError):
    """A Disagreements search that is not accepted, such as a minimum score
    below :data:`MIN_END_THRESHOLD`."""


class SearchService:
    def __init__(
        self,
        semantic_index: ISemanticIndexPort,
        extracted_items: IExtractedItemsPort,
        cache: SearchResultCache | None = None,
        snapshot: int | None = None,
        native_index: INativeSemanticIndexPort | None = None,
        claim_links: IClaimLinksPort | None = None,
        end_match: IEndMatchPort | None = None,
        end_threshold: float = DEFAULT_END_THRESHOLD,
    ):
        self._index = semantic_index
        self._items = extracted_items
        self._cache = cache if cache is not None else SearchResultCache()
        self._snapshot = snapshot
        self._native_index = native_index
        self._links = claim_links
        self._end_match = end_match
        self._end_threshold = end_threshold

    def download_paper(self, item_id: str) -> tuple[str, bytes]:
        return self._items.download_paper(item_id)

    def download_paper_by_id(self, paper_id: str) -> tuple[str, bytes]:
        return self._items.download_paper_by_id(paper_id)

    def semantic_search(
        self,
        query: str,
        k: int = 10,
        score_threshold: float | None = None,
        prompts: list[str] | None = None,
        models: list[str] | None = None,
        paths: list[str] | None = None,
    ) -> list[SearchHit]:
        query = (query or "").strip()
        if not query:
            return []
        k = max(1, min(k, _MAX_K))

        fetch = k * _SEMANTIC_OVERFETCH if prompts else k
        paper_ids = self._items.paper_ids_for_paths(paths) if paths else None
        if paper_ids == []:
            return []
        matches = self._index.search(
            query,
            k=fetch,
            score_threshold=score_threshold,
            models=models,
            paper_ids=paper_ids,
        )
        if not matches:
            return []

        locations = self._items.resolve_locations([m.item_id for m in matches])
        wanted = {p for p in prompts} if prompts else None

        hits: list[SearchHit] = []
        for match in matches:
            location = locations.get(match.item_id)
            if paths and (
                location is None or not matches_path(location.source_path, paths)
            ):
                continue
            if models and (location is None or location.model_id not in models):
                continue
            if wanted is not None and (
                location is None or location.prompt_name not in wanted
            ):
                continue
            hits.append(
                SearchHit.build(
                    item_id=match.item_id,
                    extracted_text=match.text,
                    location=location,
                    score=match.score,
                )
            )
            if len(hits) >= k:
                break
        return hits

    def keyword_search(
        self,
        query: str,
        limit: int = 25,
        prompts: list[str] | None = None,
        models: list[str] | None = None,
        paths: list[str] | None = None,
    ) -> list[SearchHit]:
        tokens = tokenize(query)
        if not tokens:
            return []
        limit = max(1, min(limit, _MAX_K))

        rows = self._items.keyword_search(
            tokens, prompts=prompts, limit=limit, models=models, paths=paths
        )
        return [
            SearchHit.build(
                item_id=item_id,
                extracted_text=text,
                location=location,
                score=None,
            )
            for item_id, text, location in rows
        ]

    def read_view(self, snapshot: int | None = None):
        version = self._items.snapshot() if snapshot is None else snapshot
        return SearchService(
            self._index,
            self._items.at_snapshot(version),
            self._cache,
            version,
            self._native_index,
            None if self._links is None else self._links.at_snapshot(version),
            self._end_match,
            self._end_threshold,
        ), version

    def _link_query(
        self, query, score_threshold, links, arguers, models, paths, papers
    ) -> tuple[IClaimLinksPort, LinkQuery] | None:
        """The links port and what it needs, or ``None`` when no paper is in
        scope.

        The query is embedded once per query and minimum score, then reused
        by every page and the export while the cache keeps it.
        """
        port = self._links
        if port is None:
            raise DisagreementsUnavailable(
                "Disagreements search needs the claim links datasets."
            )
        if score_threshold is not None and score_threshold < MIN_END_THRESHOLD:
            raise InvalidLinkSearch(
                f"The minimum score of a Disagreements search is "
                f"{MIN_END_THRESHOLD} or more; leave it empty for "
                f"{self._end_threshold}."
            )
        query = (query or "").strip()
        scope = _scope(
            self._items.paper_ids_for_paths(paths) if paths else None, papers
        )
        if scope == []:
            return None
        ends: tuple[tuple[str, float], ...] = ()
        if query and self._end_match is not None:
            threshold = (
                self._end_threshold if score_threshold is None else score_threshold
            )
            matcher = self._end_match

            def match() -> tuple[tuple[str, float], ...]:
                try:
                    return tuple(matcher.match(query, threshold))
                except Exception as error:
                    raise EndMatchUnavailable(
                        "Matching by meaning is unavailable: the query could "
                        "not be embedded, or the claim ends could not be "
                        "searched. Please retry."
                    ) from error

            ends = self._cache.get_or_compute(
                ("claim_ends", self._snapshot, query, threshold), match
            )
        return port, LinkQuery(
            tokens=tuple(tokenize(query)),
            end_scores=ends,
            matches_all=not query,
            links=tuple(sorted(set(links or []))),
            arguers=tuple(sorted(set(arguers or []))),
            models=tuple(sorted(set(models or []))),
            papers=None if scope is None else tuple(scope),
        )

    def _links_page(
        self,
        query,
        limit,
        offset,
        score_threshold,
        links,
        arguers,
        models,
        paths,
        papers,
    ) -> tuple[list[LinkHit], int]:
        found = self._link_query(
            query, score_threshold, links, arguers, models, paths, papers
        )
        if found is None:
            return [], 0
        port, link_query = found
        return port.links_page(link_query, limit, offset)

    def _key(self, mode, query, threshold, prompts, models, paths, papers=None):
        return (
            mode,
            self._snapshot,
            query.strip(),
            threshold,
            tuple(sorted(set(prompts or []))),
            tuple(sorted(set(models or []))),
            tuple(sorted(set(paths or []))),
            None if papers is None else tuple(sorted(set(papers))),
        )

    def _semantic_matches(
        self,
        query,
        score_threshold=None,
        prompts=None,
        models=None,
        paths=None,
        papers=None,
    ):
        def compute():
            if not query.strip():
                return ()
            allowed = (
                self._items.matching_item_ids(prompts, models, paths, papers)
                if prompts or models or paths or papers is not None
                else None
            )
            if allowed == set():
                return ()
            paper_ids = _scope(
                self._items.paper_ids_for_paths(paths) if paths else None, papers
            )
            matches = self._index.search_all(
                query.strip(), score_threshold, models, paper_ids
            )
            seen = set()
            result = []
            for match in matches:
                if match.item_id in seen or (
                    allowed is not None and match.item_id not in allowed
                ):
                    continue
                seen.add(match.item_id)
                result.append(match)
            return tuple(result)

        return self._cache.get_or_compute(
            self._key(
                "semantic", query, score_threshold, prompts, models, paths, papers
            ),
            compute,
        )

    def _located_hits(self, matches):
        for start in range(0, len(matches), 500):
            batch = matches[start : start + 500]
            locations = self._items.resolve_locations([m.item_id for m in batch])
            for match in batch:
                yield SearchHit.build(
                    item_id=match.item_id,
                    extracted_text=match.text,
                    location=locations.get(match.item_id),
                    score=match.score,
                )

    def page(
        self,
        mode: str,
        query: str,
        limit: int = 25,
        offset: int = 0,
        score_threshold=None,
        prompts=None,
        models=None,
        paths=None,
        direction="",
        subject="",
        participant="",
        papers=None,
        links=None,
        arguers=None,
    ) -> tuple[list[SearchHit] | list[LinkHit], int]:
        """One page of results. ``papers`` limits them to those paper ids.

        ``None`` means every paper; an empty list means none, so a collection
        with no ingested papers finds nothing rather than everything.
        ``links`` and ``arguers`` filter the ``disagreements`` mode only.
        """
        if papers is not None and not papers:
            return [], 0
        if mode == "disagreements":
            return self._links_page(
                query,
                limit,
                offset,
                score_threshold,
                links,
                arguers,
                models,
                paths,
                papers,
            )
        if mode == "effects":
            return self._items.effects_page(
                query,
                direction,
                subject,
                participant,
                limit,
                offset,
                prompts,
                models,
                paths,
                papers=papers,
            )
        if mode == "keyword":
            tokens = tokenize(query)
            total = self._cache.get_or_compute(
                self._key("keyword", query, None, prompts, models, paths, papers),
                lambda: self._items.keyword_count(
                    tokens, prompts, models, paths, papers=papers
                ),
            )
            rows = self._items.keyword_search(
                tokens, prompts, limit, models, paths, offset, papers=papers
            )
            return [
                SearchHit.build(item_id=item_id, extracted_text=text, location=location)
                for item_id, text, location in rows
            ], total
        # A paper scope goes through the per-paper vector metadata path.
        if (
            papers is None
            and self._native_index is not None
            and self._native_index.ready()
        ):
            matches, total = self._native_index.page(
                query,
                limit,
                offset,
                score_threshold,
                prompts,
                models,
                paths,
                snapshot=self._snapshot,
            )
            return list(self._located_hits(matches)), total
        matches = self._semantic_matches(
            query, score_threshold, prompts, models, paths, papers
        )
        return list(self._located_hits(matches[offset : offset + limit])), len(matches)

    def all_hits(
        self,
        mode: str,
        query: str,
        score_threshold=None,
        prompts=None,
        models=None,
        paths=None,
        direction="",
        subject="",
        participant="",
        papers=None,
        links=None,
        arguers=None,
    ) -> Iterator[SearchHit] | Iterator[LinkHit]:
        if papers is not None and not papers:
            return
        if mode == "disagreements":
            yield from self._all_links(
                query, score_threshold, links, arguers, models, paths, papers
            )
            return
        if mode == "effects":
            offset = 0
            while True:
                hits, total = self._items.effects_page(
                    query,
                    direction,
                    subject,
                    participant,
                    500,
                    offset,
                    prompts,
                    models,
                    paths,
                    papers=papers,
                )
                yield from hits
                offset += len(hits)
                if offset >= total:
                    return
                if not hits:
                    raise RuntimeError(
                        "Effects results changed during export; please retry"
                    )
        if (
            mode == "semantic"
            and papers is None
            and self._native_index is not None
            and self._native_index.ready()
        ):
            offset = 0
            while True:
                matches, total = self._native_index.page(
                    query,
                    500,
                    offset,
                    score_threshold,
                    prompts,
                    models,
                    paths,
                    snapshot=self._snapshot,
                )
                yield from self._located_hits(matches)
                offset += len(matches)
                if offset >= total:
                    return
                if not matches:
                    raise RuntimeError(
                        "Vector results changed during export; please retry"
                    )
        if mode == "semantic":
            yield from self._located_hits(
                self._semantic_matches(
                    query, score_threshold, prompts, models, paths, papers
                )
            )
            return
        tokens, offset = tokenize(query), 0
        while True:
            rows = self._items.keyword_search(
                tokens, prompts, 500, models, paths, offset, papers=papers
            )
            for item_id, text, location in rows:
                yield SearchHit.build(
                    item_id=item_id, extracted_text=text, location=location
                )
            if len(rows) < 500:
                break
            offset += len(rows)

    def _all_links(
        self, query, score_threshold, links, arguers, models, paths, papers
    ) -> Iterator[LinkHit]:
        found = self._link_query(
            query, score_threshold, links, arguers, models, paths, papers
        )
        if found is None:
            return
        port, link_query = found
        offset = 0
        while True:
            hits, total = port.links_page(link_query, _EXPORT_PAGE, offset)
            yield from hits
            offset += len(hits)
            if offset >= total:
                return
            if not hits:
                raise RuntimeError("Links changed during export; please retry")

    def list_prompts(self) -> list[str]:
        return self._items.list_prompts()

    def list_models(self) -> list[str]:
        return self._items.list_models()

    def list_paths(self) -> list[str]:
        return self._items.list_paths()


def _scope(path_ids: list[str] | None, papers: list[str] | None) -> list[str] | None:
    """Paper ids allowed by both a folder and a paper scope; None if neither."""
    if papers is None:
        return path_ids
    if path_ids is None:
        return sorted(set(papers))
    return sorted(set(path_ids) & set(papers))

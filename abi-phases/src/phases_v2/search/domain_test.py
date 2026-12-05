from __future__ import annotations

from phases_v2.search.domain import SearchService, tokenize
from phases_v2.search.fakes import FakeExtractedItems, FakeItem, FakeSemanticIndex
from phases_v2.search.models import ItemLocation


def _loc(prompt_name: str, seq: int = 0, paper_name: str = "a.pdf") -> ItemLocation:
    return ItemLocation(
        prompt_id=f"prompt-{prompt_name}-hash",
        prompt_name=prompt_name,
        model_id="openai/gpt-5-mini",
        chunk_id=f"c{seq}",
        chunk_seq=seq,
        chunk_text=f"context for {prompt_name} {seq}",
        paper_id="paper-a",
        paper_name=paper_name,
    )


def _items() -> list[FakeItem]:
    return [
        FakeItem(
            "a", "Solitude reduces stress.", _loc("solitude_effects", 1), similarity=0.9
        ),
        FakeItem(
            "b",
            "Loneliness raises cortisol.",
            _loc("solitude_causes", 2),
            similarity=0.7,
        ),
        FakeItem(
            "c", "Older adults seek solitude.", _loc("solitude_when", 3), similarity=0.5
        ),
    ]


def test_tokenize_dedups_and_lowercases():
    assert tokenize("Solitude SOLITUDE stress!") == ["solitude", "stress"]
    assert tokenize("   ") == []


def test_semantic_search_enriches_and_orders_by_score():
    items = _items()
    svc = SearchService(FakeSemanticIndex(items), FakeExtractedItems(items))

    hits = svc.semantic_search("stress", k=2)

    assert [h.item_id for h in hits] == ["a", "b"]
    top = hits[0]
    assert top.score == 0.9
    assert top.prompt_name == "solitude_effects"
    assert top.paper_name == "a.pdf"
    assert top.chunk_seq == 1
    assert top.chunk_text.startswith("context for solitude_effects")


def test_semantic_search_respects_prompt_facet():
    items = _items()
    svc = SearchService(FakeSemanticIndex(items), FakeExtractedItems(items))

    hits = svc.semantic_search("stress", k=10, prompts=["solitude_causes"])

    assert [h.item_id for h in hits] == ["b"]


def test_semantic_search_score_threshold():
    items = _items()
    svc = SearchService(FakeSemanticIndex(items), FakeExtractedItems(items))

    hits = svc.semantic_search("stress", k=10, score_threshold=0.75)

    assert [h.item_id for h in hits] == ["a"]


def test_semantic_search_empty_query_returns_nothing():
    svc = SearchService(FakeSemanticIndex(_items()), FakeExtractedItems(_items()))
    assert svc.semantic_search("   ") == []


def test_keyword_search_requires_all_tokens():
    items = _items()
    svc = SearchService(FakeSemanticIndex(items), FakeExtractedItems(items))

    assert [h.item_id for h in svc.keyword_search("solitude")] == ["a", "c"]
    assert [h.item_id for h in svc.keyword_search("solitude stress")] == ["a"]
    assert svc.keyword_search("nonexistentword") == []


def test_keyword_search_prompt_filter_and_no_score():
    items = _items()
    svc = SearchService(FakeSemanticIndex(items), FakeExtractedItems(items))

    hits = svc.keyword_search("solitude", prompts=["solitude_when"])
    assert [h.item_id for h in hits] == ["c"]
    assert hits[0].score is None
    assert hits[0].paper_name == "a.pdf"


def test_list_prompts_sorted_distinct():
    items = _items()
    svc = SearchService(FakeSemanticIndex(items), FakeExtractedItems(items))
    assert svc.list_prompts() == [
        "solitude_causes",
        "solitude_effects",
        "solitude_when",
    ]


def _two_papers() -> list[FakeItem]:
    from dataclasses import replace

    items = _items()
    items[1].location = replace(items[1].location, paper_id="paper-b")
    return items


def test_a_paper_scope_limits_every_mode_and_an_empty_scope_finds_nothing():
    items = _two_papers()
    svc = SearchService(FakeSemanticIndex(items), FakeExtractedItems(items))

    hits, total = svc.page("semantic", "anything", papers=["paper-b"])
    assert ([h.item_id for h in hits], total) == (["b"], 1)
    hits, total = svc.page("keyword", "cortisol", papers=["paper-a"])
    assert (hits, total) == ([], 0)
    for mode in ("semantic", "keyword", "effects"):
        assert svc.page(mode, "solitude", papers=[]) == ([], 0)
        assert list(svc.all_hits(mode, "solitude", papers=[])) == []
    assert [
        h.item_id for h in svc.all_hits("keyword", "solitude", papers=["paper-a"])
    ] == [
        "a",
        "c",
    ]


def test_a_paper_scope_skips_the_native_index_for_the_per_paper_path():
    class Native:
        def ready(self):
            return True

        def page(self, *args, **kwargs):
            raise AssertionError("a paper scope must not use the native index")

    items = _two_papers()
    svc = SearchService(
        FakeSemanticIndex(items), FakeExtractedItems(items), native_index=Native()
    )

    hits, total = svc.page("semantic", "anything", papers=["paper-b"])

    assert [h.item_id for h in hits] == ["b"]
    assert total == 1


# -- the Disagreements search ---------------------------------------------


def _disagreements(**options):
    from phases_v2.search.contracts import canonical_link_rows, fake_claim_links
    from phases_v2.search.fakes import FakeEndMatch

    links = fake_claim_links(canonical_link_rows())
    ends = FakeEndMatch({"end-wellbeing": 0.7, "end-quiet": 0.55})
    items = [
        FakeItem(
            "i1",
            "x",
            ItemLocation(paper_id="paper-1", source_path="phases_v2/solitude"),
        ),
        FakeItem(
            "i2",
            "x",
            ItemLocation(paper_id="paper-2", source_path="pubmed/papers/PMC2"),
        ),
        FakeItem(
            "i3", "x", ItemLocation(paper_id="paper-3", source_path="phases_v2/gero")
        ),
    ]
    service = SearchService(
        FakeSemanticIndex(items),
        FakeExtractedItems(items),
        claim_links=links,
        end_match=ends,
        **options,
    )
    return service, links, ends


def test_an_empty_disagreements_query_lists_every_link_and_embeds_nothing():
    service, _, ends = _disagreements()
    hits, total = service.page("disagreements", "  ")
    assert [h.link_id for h in hits] == [
        "link-undermines",
        "link-cited",
        "link-stress",
        "link-echo",
    ]
    assert total == 4
    assert ends.calls == []


def test_the_query_matches_ends_by_words_and_by_meaning():
    service, links, ends = _disagreements(end_threshold=0.6)
    hits, total = service.page("disagreements", "stress")
    # "stress" by words; "well-being" (0.7) by meaning; "quiet" (0.55) is
    # under the threshold.
    assert [(h.link_id, h.query_match) for h in hits] == [
        ("link-stress", "words and meaning"),
        ("link-echo", "words and meaning"),
    ]
    assert total == 2
    assert ends.calls == [("stress", 0.6)]
    assert links.queries[-1].tokens == ("stress",)
    # A minimum score of the request replaces the default.
    hits, _ = service.page("disagreements", "stress", score_threshold=0.5)
    assert [h.link_id for h in hits] == ["link-stress", "link-echo", "link-undermines"]


def test_a_minimum_score_under_the_floor_is_refused_before_any_embedding():
    import pytest

    from phases_v2.search.domain import MIN_END_THRESHOLD, InvalidLinkSearch

    service, links, ends = _disagreements()
    with pytest.raises(InvalidLinkSearch, match=str(MIN_END_THRESHOLD)):
        service.page("disagreements", "stress", score_threshold=0.39)
    with pytest.raises(InvalidLinkSearch):
        list(service.all_hits("disagreements", "", score_threshold=0))
    assert (ends.calls, links.queries) == ([], [])
    # At the floor: accepted.
    service.page("disagreements", "stress", score_threshold=MIN_END_THRESHOLD)
    assert ends.calls == [("stress", MIN_END_THRESHOLD)]


def test_a_failed_match_by_meaning_says_so_and_is_tried_again():
    import pytest

    from phases_v2.search.domain import EndMatchUnavailable

    service, _, ends = _disagreements()

    def down(query, threshold):
        ends.calls.append((query, threshold))
        raise ConnectionError("embedding service is down")

    ends.match = down
    for _ in range(2):
        with pytest.raises(EndMatchUnavailable, match="meaning") as raised:
            service.page("disagreements", "stress")
        assert isinstance(raised.value.__cause__, ConnectionError)
    # A failure is not kept: each search tries again.
    assert len(ends.calls) == 2


def test_the_embedding_is_kept_per_snapshot():
    service, _, ends = _disagreements()
    for snapshot in (7, 7, 8):
        scoped, _ = service.read_view(snapshot)
        scoped.page("disagreements", "stress")
    assert ends.calls == [("stress", 0.6), ("stress", 0.6)]


def test_the_query_is_embedded_once_for_every_page_and_the_export():
    service, _, ends = _disagreements()
    first, total = service.page("disagreements", "well being", limit=1)
    second, _ = service.page("disagreements", "well being", limit=1, offset=1)
    exported = list(service.all_hits("disagreements", "well being"))
    assert total == 2
    assert [h.link_id for h in first + second] == [h.link_id for h in exported]
    assert ends.calls == [("well being", 0.6)]


def test_pages_and_the_export_give_the_same_links():
    service, _, _ = _disagreements()
    paged = []
    offset = 0
    while True:
        hits, total = service.page("disagreements", "", limit=2, offset=offset)
        paged += hits
        offset += len(hits)
        if offset >= total:
            break
    assert paged == list(service.all_hits("disagreements", ""))
    assert len(paged) == 4


def test_disagreements_filters_reach_the_links_port():
    service, links, _ = _disagreements()
    hits, total = service.page(
        "disagreements",
        "",
        links=["undermines", "supports", "supports"],
        arguers=["this_paper"],
        models=["openai/gpt-4.1-mini"],
    )
    assert ([h.link_id for h in hits], total) == (["link-undermines"], 1)
    query = links.queries[-1]
    assert query.links == ("supports", "undermines")
    assert query.arguers == ("this_paper",)
    assert query.models == ("openai/gpt-4.1-mini",)
    assert query.papers is None


def test_folders_and_collections_keep_links_whose_two_papers_are_in_scope():
    service, links, _ = _disagreements()
    hits, _ = service.page(
        "disagreements", "", paths=["phases_v2/solitude", "pubmed/papers"]
    )
    assert [h.link_id for h in hits] == ["link-undermines", "link-cited"]
    assert links.queries[-1].papers == ("paper-1", "paper-2")
    hits, _ = service.page(
        "disagreements",
        "",
        paths=["phases_v2"],
        papers=["paper-1", "paper-2"],
    )
    # Folder: papers 1 and 3; collection: papers 1 and 2; both: paper 1 only.
    assert hits == []
    assert links.queries[-1].papers == ("paper-1",)
    assert service.page("disagreements", "", papers=[]) == ([], 0)
    assert service.page("disagreements", "", paths=["nowhere"]) == ([], 0)
    assert list(service.all_hits("disagreements", "", papers=[])) == []


def test_a_cited_claim_stays_cited():
    service, _, _ = _disagreements()
    cited, echo = service.page("disagreements", "", links=["supports"])[0]
    assert (cited.a_arguer, cited.b_arguer) == ("this_paper", "cited")
    assert cited.b_quote == "Being alone can of course induce loneliness[27][,][28]"
    # The judgement of link-echo calls the same claim this_paper: still cited.
    assert (echo.a_claim_id, echo.a_arguer) == (cited.b_claim_id, "cited")


def test_a_read_view_reads_the_links_at_its_snapshot():
    service, links, _ = _disagreements()

    class Pinned:
        def __init__(self):
            self.at = []

        def at_snapshot(self, snapshot):
            self.at.append(snapshot)
            return links

    pinned = Pinned()
    service._links = pinned
    scoped, version = service.read_view(42)
    assert version == 42
    assert pinned.at == [42]
    assert scoped.page("disagreements", "")[1] == 4


def test_disagreements_without_links_say_so():
    import pytest

    from phases_v2.search.domain import DisagreementsUnavailable

    items = _items()
    service = SearchService(FakeSemanticIndex(items), FakeExtractedItems(items))
    with pytest.raises(DisagreementsUnavailable):
        service.page("disagreements", "loneliness")


def test_without_an_end_index_the_query_matches_by_words_only():
    from phases_v2.search.contracts import canonical_link_rows, fake_claim_links

    items = _items()
    service = SearchService(
        FakeSemanticIndex(items),
        FakeExtractedItems(items),
        claim_links=fake_claim_links(canonical_link_rows()),
    )
    hits, total = service.page("disagreements", "loneliness")
    assert ([h.query_match for h in hits], total) == (["words"] * 3, 3)

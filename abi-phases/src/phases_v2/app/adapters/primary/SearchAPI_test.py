from __future__ import annotations

from dataclasses import replace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from phases_v2.app.adapters.primary.SearchAPI import PREFIX, register
from phases_v2.search.contracts import canonical_items
from phases_v2.search.domain import SearchService
from phases_v2.search.fakes import FakeExtractedItems, FakeSemanticIndex


def _client() -> TestClient:
    items = canonical_items()
    items[1].location = replace(
        items[1].location, model_id="openrouter/claude-sonnet-4.6"
    )
    items[0].location = replace(
        items[0].location,
        source_path="phases_v2/solitude/paid",
        prompt_template="Stored instructions\n{chunk_text}",
    )
    items[1].location = replace(
        items[1].location, source_path="phases_v2/solitude-other"
    )
    service = SearchService(FakeSemanticIndex(items), FakeExtractedItems(items))
    app = FastAPI()
    register(app, service)
    return TestClient(app)


def test_semantic_endpoint_returns_located_hits():
    res = _client().get(f"{PREFIX}/semantic", params={"q": "stress", "k": 5})
    assert res.status_code == 200
    body = res.json()
    assert body["mode"] == "semantic"
    assert body["count"] >= 1
    top = body["hits"][0]
    assert top["item_id"] == "item-effects"
    assert top["paper_name"] == "a.pdf"
    assert top["prompt_name"] == "solitude_effects"
    assert top["score"] is not None


def test_keyword_endpoint_requires_all_words():
    client = _client()
    one = client.get(f"{PREFIX}/keyword", params={"q": "solitude stress"})
    assert one.status_code == 200
    assert [h["item_id"] for h in one.json()["hits"]] == ["item-effects"]

    none = client.get(f"{PREFIX}/keyword", params={"q": "loneliness stress"})
    assert none.json()["count"] == 0


def test_keyword_endpoint_prompt_facet():
    res = _client().get(
        f"{PREFIX}/keyword", params=[("q", "isolation"), ("prompt", "solitude_causes")]
    )
    assert [h["item_id"] for h in res.json()["hits"]] == ["item-causes"]


def test_prompts_endpoint():
    res = _client().get(f"{PREFIX}/prompts")
    assert res.status_code == 200
    assert set(res.json()["prompts"]) >= {"solitude_causes", "solitude_effects"}


@pytest.mark.parametrize("mode", ["semantic", "keyword"])
def test_model_filter_combines_with_prompt_filter(mode):
    client = _client()
    params = [("q", "isolation"), ("model", "openrouter/claude-sonnet-4.6")]
    response = client.get(f"{PREFIX}/{mode}", params=params)
    assert response.status_code == 200
    assert [h["item_id"] for h in response.json()["hits"]] == ["item-causes"]
    assert response.json()["hits"][0]["model_id"] == "openrouter/claude-sonnet-4.6"
    assert (
        client.get(
            f"{PREFIX}/{mode}", params=params + [("prompt", "solitude_effects")]
        ).json()["count"]
        == 0
    )
    both = client.get(
        f"{PREFIX}/{mode}", params=params + [("model", "openai/gpt-5-mini")]
    )
    assert both.status_code == 200
    assert both.json()["count"] >= 1
    assert (
        client.get(
            f"{PREFIX}/{mode}", params={"q": "isolation", "model": "unknown"}
        ).json()["count"]
        == 0
    )


def test_model_facets_only_include_models_present_in_results():
    response = _client().get(f"{PREFIX}/models")
    assert response.status_code == 200
    assert response.json()["models"] == [
        "openai/gpt-5-mini",
        "openrouter/claude-sonnet-4.6",
    ]


@pytest.mark.parametrize("mode", ["semantic", "keyword"])
def test_source_paths_and_prompt_text_in_search_results(mode):
    client = _client()
    params = [
        ("q", "solitude"),
        ("path", "phases_v2/solitude"),
        ("model", "openai/gpt-5-mini"),
        ("prompt", "solitude_effects"),
    ]
    result = client.get(f"{PREFIX}/{mode}", params=params)
    assert result.status_code == 200
    assert [hit["item_id"] for hit in result.json()["hits"]] == ["item-effects"]
    hit = result.json()["hits"][0]
    assert hit["source_path"] == "phases_v2/solitude/paid"
    assert hit["prompt_template"] == "Stored instructions\n{chunk_text}"
    assert (
        client.get(
            f"{PREFIX}/{mode}", params={"q": "solitude", "path": "unknown"}
        ).json()["count"]
        == 0
    )


def test_path_options_include_parent_folders():
    response = _client().get(f"{PREFIX}/paths")
    assert response.status_code == 200
    assert response.json()["paths"] == [
        "phases_v2",
        "phases_v2/solitude",
        "phases_v2/solitude-other",
        "phases_v2/solitude/paid",
    ]


def _large_client(size=523):
    from phases_v2.search.fakes import FakeItem
    from phases_v2.search.models import ItemLocation

    items = [
        FakeItem(
            f"item-{i:04d}",
            f'=claim "quoted", line\n{i}',
            ItemLocation(
                prompt_name="claims",
                model_id="m",
                source_path="root/a",
                paper_name="a.pdf",
                chunk_seq=0,
                paper_id="a",
                prompt_template="instructions\n{chunk_text}",
            ),
            similarity=0.9 if i < 200 else 0.5,
        )
        for i in range(size)
    ]
    service = SearchService(FakeSemanticIndex(items), FakeExtractedItems(items))
    app = FastAPI()
    register(app, service)
    return TestClient(app), service


@pytest.mark.parametrize("mode", ["keyword", "semantic"])
def test_pages_expose_total_and_reach_every_match_without_duplicates(mode):
    client, _ = _large_client()
    offset, ids = 0, []
    while True:
        response = client.get(
            f"{PREFIX}/{mode}",
            params={
                "q": "claim",
                "k" if mode == "semantic" else "limit": 100,
                "offset": offset,
                "prompt": "claims",
                "model": "m",
                "path": "root",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["count"] == data["total"] == 523
        assert data["page_count"] == len(data["hits"]) <= 100
        ids.extend(hit["item_id"] for hit in data["hits"])
        if not data["has_more"]:
            assert data["next_offset"] is None
            break
        offset = data["next_offset"]
    assert len(ids) == len(set(ids)) == 523
    assert ids == sorted(ids)
    beyond = client.get(f"{PREFIX}/{mode}", params={"q": "claim", "offset": 999}).json()
    assert beyond["hits"] == [] and beyond["total"] == 523


@pytest.mark.parametrize("mode", ["keyword", "semantic"])
def test_export_reads_all_matches_independently_of_visible_page_and_escapes_cells(mode):
    import csv
    import io

    client, _ = _large_client()
    visible = client.get(
        f"{PREFIX}/{mode}", params={"q": "claim", "k": 10, "limit": 10}
    )
    assert len(visible.json()["hits"]) == 10
    response = client.get(
        f"{PREFIX}/export",
        params={
            "q": "claim",
            "mode": mode,
            "prompt": "claims",
            "model": "m",
            "path": "root/a",
        },
    )
    assert response.status_code == 200
    assert "attachment" in response.headers["content-disposition"]
    rows = list(csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))))
    assert len(rows) == 523
    assert len({row["item_id"] for row in rows}) == 523
    assert rows[0]["extracted_text"] == '\'=claim "quoted", line\n0'
    assert rows[0]["prompt_template"] == "instructions\n{chunk_text}"
    assert all(row["query"] == "claim" and row["mode"] == mode for row in rows)
    no_matches = client.get(
        f"{PREFIX}/export", params={"q": "claim", "mode": mode, "model": "missing"}
    )
    assert (
        list(csv.DictReader(io.StringIO(no_matches.content.decode("utf-8-sig")))) == []
    )


def test_semantic_total_and_export_respect_score_threshold_and_late_prompt_matches():
    import csv
    import io

    client, service = _large_client()
    for item in service._items.items[:200]:
        item.location = replace(item.location, prompt_name="other")
    response = client.get(
        f"{PREFIX}/semantic", params={"q": "claim", "prompt": "claims", "k": 10}
    )
    assert response.json()["total"] == 323
    assert response.json()["hits"][0]["item_id"] == "item-0200"
    high = client.get(
        f"{PREFIX}/semantic", params={"q": "claim", "score_threshold": 0.8}
    )
    assert high.json()["total"] == 200
    export = client.get(
        f"{PREFIX}/export",
        params={"q": "claim", "mode": "semantic", "score_threshold": 0.8},
    )
    assert (
        len(list(csv.DictReader(io.StringIO(export.content.decode("utf-8-sig")))))
        == 200
    )


@pytest.mark.parametrize(
    "params",
    [
        {"offset": -1},
        {"limit": 101},
        {"limit": 0},
        {"score_threshold": 2},
        {"snapshot": -1},
    ],
)
def test_search_contract_rejects_invalid_pagination(params):
    response = _client().get(f"{PREFIX}/keyword", params={"q": "claim", **params})
    assert response.status_code == 422


def test_failed_search_or_export_returns_error_not_false_zero_or_partial_csv():
    client, service = _large_client()

    def broken(*args, **kwargs):
        raise RuntimeError("database unavailable")

    service._items.keyword_count = broken
    assert client.get(f"{PREFIX}/keyword", params={"q": "claim"}).status_code == 503
    original = service._items.keyword_search

    def fail_second_batch(*args, **kwargs):
        if args[-1] >= 500:
            raise RuntimeError("second batch failed")
        return original(*args, **kwargs)

    service._items.keyword_search = fail_second_batch
    response = client.get(f"{PREFIX}/export", params={"q": "claim", "mode": "keyword"})
    assert response.status_code == 503
    assert "text/csv" not in response.headers["content-type"]


# -- limiting search to a collection ------------------------------------

COLLECTION = "00000000-0000-4000-8000-00000000000a"


def _collection_client(resolve) -> TestClient:
    items = canonical_items()
    service = SearchService(FakeSemanticIndex(items), FakeExtractedItems(items))
    app = FastAPI()
    register(app, service, collection_papers=resolve)
    return TestClient(app)


def _papers(by_collection):
    def resolve(collection_id):
        if collection_id not in by_collection:
            raise KeyError(collection_id)
        return by_collection[collection_id]

    return resolve


@pytest.mark.parametrize(
    "mode, params",
    [
        ("semantic", {"q": "stress", "k": 10}),
        ("keyword", {"q": "isolation"}),
    ],
)
def test_a_collection_limits_results_to_its_papers(mode, params):
    client = _collection_client(_papers({COLLECTION: ["paper-b"]}))

    res = client.get(f"{PREFIX}/{mode}", params={**params, "collection": COLLECTION})

    assert res.status_code == 200, res.text
    assert [h["item_id"] for h in res.json()["hits"]] == ["item-causes"]


def test_a_collection_combines_with_the_other_filters():
    client = _collection_client(_papers({COLLECTION: ["paper-a", "paper-b"]}))

    res = client.get(
        f"{PREFIX}/semantic",
        params=[
            ("q", "stress"),
            ("collection", COLLECTION),
            ("prompt", "solitude_causes"),
        ],
    )

    assert [h["item_id"] for h in res.json()["hits"]] == ["item-causes"]


def test_a_collection_without_ingested_papers_finds_nothing_rather_than_everything():
    client = _collection_client(_papers({COLLECTION: []}))

    for mode in ("semantic", "keyword"):
        res = client.get(
            f"{PREFIX}/{mode}", params={"q": "solitude", "collection": COLLECTION}
        )
        assert res.json()["count"] == 0


def test_the_export_is_limited_to_the_collection_too():
    client = _collection_client(_papers({COLLECTION: ["paper-b"]}))

    res = client.get(
        f"{PREFIX}/export",
        params={"mode": "semantic", "q": "stress", "collection": COLLECTION},
    )

    assert res.status_code == 200
    assert "item-causes" in res.text
    assert "item-effects" not in res.text


def test_collection_filter_failures_say_why():
    def unreadable(_collection_id):
        raise ValueError("Some members of this collection could not be read: timeout")

    missing = _collection_client(_papers({})).get(
        f"{PREFIX}/semantic", params={"q": "x", "collection": COLLECTION}
    )
    assert missing.status_code == 404
    assert "archived" in missing.json()["detail"]

    malformed = _collection_client(_papers({})).get(
        f"{PREFIX}/keyword", params={"q": "x", "collection": "../../etc"}
    )
    assert malformed.status_code == 422

    partial = _collection_client(unreadable).get(
        f"{PREFIX}/keyword", params={"q": "x", "collection": COLLECTION}
    )
    assert partial.status_code == 503
    assert "could not be read" in partial.json()["detail"]

    def unconfigured(_collection_id):
        from phases_v2.app.pipeline_management import ManagementUnavailable

        raise ManagementUnavailable(
            "Collection contents are unavailable in this deployment."
        )

    no_sources = _collection_client(unconfigured).get(
        f"{PREFIX}/keyword", params={"q": "x", "collection": COLLECTION}
    )
    assert no_sources.status_code == 503
    assert no_sources.json()["detail"] == (
        "Collection contents are unavailable in this deployment."
    )

    unwired = _client().get(
        f"{PREFIX}/keyword", params={"q": "x", "collection": COLLECTION}
    )
    assert unwired.status_code == 503


# -- the Disagreements search -------------------------------------------


def _disagreements_client(resolve=None, quote=None):
    from phases_v2.search.contracts import canonical_link_rows, fake_claim_links
    from phases_v2.search.fakes import FakeEndMatch, FakeItem
    from phases_v2.search.models import ItemLocation

    rows = canonical_link_rows()
    if quote is not None:
        for link in rows["claim_links"]:
            link["quote_a"] = quote
    items = [
        FakeItem(f"i{n}", "x", ItemLocation(paper_id=f"paper-{n}", source_path=path))
        for n, path in (
            (1, "phases_v2/solitude"),
            (2, "pubmed/papers/PMC2"),
            (3, "phases_v2/gero"),
        )
    ]
    links = fake_claim_links(rows)
    ends = FakeEndMatch({"end-wellbeing": 0.7})
    service = SearchService(
        FakeSemanticIndex(items),
        FakeExtractedItems(items),
        claim_links=links,
        end_match=ends,
    )
    app = FastAPI()
    register(app, service, collection_papers=resolve)
    return TestClient(app), links, ends


def test_disagreements_endpoint_returns_links_with_both_claims():
    client, _, _ = _disagreements_client()
    response = client.get(f"{PREFIX}/disagreements", params={"q": "loneliness"})
    assert response.status_code == 200
    body = response.json()
    assert (body["mode"], body["total"], body["count"]) == ("disagreements", 4, 4)
    # By words first, then by meaning (the fake finds "well-being" near
    # every query); in each, the higher query score first.
    assert [(hit["link_id"], hit["query_match"]) for hit in body["hits"]] == [
        ("link-echo", "words and meaning"),
        ("link-undermines", "words"),
        ("link-cited", "words"),
        ("link-stress", "meaning"),
    ]
    assert body["hits"][3]["query_score"] == 0.7
    cited = body["hits"][2]
    assert cited["link"] == "supports"
    assert (cited["a_arguer"], cited["b_arguer"]) == ("this_paper", "cited")
    assert cited["a_subject"] == "spending time alone"
    assert cited["b_paper_id"] == "paper-2"
    assert cited["query_match"] == "words"
    assert cited["model_id"] == "openai/gpt-4.1-mini"
    assert cited["prompt_id"] == "pair_judgement_current"


def test_an_empty_disagreements_query_lists_every_link():
    client, _, ends = _disagreements_client()
    body = client.get(f"{PREFIX}/disagreements").json()
    assert body["total"] == 4
    assert ends.calls == []


@pytest.mark.parametrize(
    "params, expected",
    [
        (
            [("link", "supports"), ("link", "undermines")],
            ["link-undermines", "link-cited", "link-echo"],
        ),
        ([("link", "contradicts")], ["link-stress"]),
        ([("arguer", "this_paper")], ["link-undermines", "link-stress"]),
        ([("arguer", "cited")], []),
        (
            [("model", "openai/gpt-4.1-mini")],
            ["link-undermines", "link-cited", "link-stress", "link-echo"],
        ),
        ([("model", "openai/gpt-5-mini")], []),
        (
            [("path", "phases_v2/solitude"), ("path", "pubmed")],
            ["link-undermines", "link-cited"],
        ),
        ([("q", "well being")], ["link-stress", "link-echo"]),
        (
            [("q", "well being"), ("score_threshold", "0.9")],
            ["link-stress", "link-echo"],
        ),
        ([("q", "zzz"), ("score_threshold", "0.9")], []),
        ([("q", "zzz")], ["link-stress", "link-echo"]),
    ],
)
def test_disagreements_filters(params, expected):
    client, _, _ = _disagreements_client()
    response = client.get(f"{PREFIX}/disagreements", params=params)
    assert response.status_code == 200
    assert [hit["link_id"] for hit in response.json()["hits"]] == expected


@pytest.mark.parametrize(
    "params",
    [
        {"link": "opposes"},
        {"arguer": "the_model"},
        {"limit": 0},
        {"limit": 101},
        {"offset": -1},
        {"collection": "../../etc"},
    ],
)
def test_the_disagreements_contract_rejects_unknown_values(params):
    client, _, _ = _disagreements_client()
    assert client.get(f"{PREFIX}/disagreements", params=params).status_code == 422


def test_each_link_and_arguer_counts_once():
    client, links, _ = _disagreements_client()
    response = client.get(
        f"{PREFIX}/disagreements",
        params=[
            ("link", "supports"),
            ("link", "supports"),
            ("link", "contradicts"),
            ("link", "undermines"),
            ("arguer", "cited"),
            ("arguer", "cited"),
            ("arguer", "this_paper"),
            ("arguer", "unattributed"),
        ],
    )
    assert response.status_code == 200
    assert response.json()["total"] == 4
    assert links.queries[-1].links == ("contradicts", "supports", "undermines")


def test_a_minimum_score_under_the_floor_is_refused():
    from phases_v2.search.domain import MIN_END_THRESHOLD

    client, _, ends = _disagreements_client()
    low = {"q": "stress", "score_threshold": MIN_END_THRESHOLD - 0.05}
    response = client.get(f"{PREFIX}/disagreements", params=low)
    assert response.status_code == 422
    assert str(MIN_END_THRESHOLD) in response.json()["detail"]
    export = client.get(f"{PREFIX}/export", params=low | {"mode": "disagreements"})
    assert export.status_code == 422
    assert ends.calls == []
    at_floor = {"q": "stress", "score_threshold": MIN_END_THRESHOLD}
    assert client.get(f"{PREFIX}/disagreements", params=at_floor).status_code == 200


def test_a_failed_match_by_meaning_is_a_clear_error():
    client, _, ends = _disagreements_client()

    def down(query, threshold):
        raise ConnectionError("embedding service is down")

    ends.match = down
    for path, params in (
        ("disagreements", {"q": "stress"}),
        ("export", {"q": "stress", "mode": "disagreements"}),
    ):
        response = client.get(f"{PREFIX}/{path}", params=params)
        assert response.status_code == 503
        assert "Matching by meaning is unavailable" in response.json()["detail"]
    # Browsing needs no embedding.
    assert client.get(f"{PREFIX}/disagreements").status_code == 200


def test_an_unknown_collection_is_not_found_and_a_known_one_limits_links():
    client, _, _ = _disagreements_client(_papers({COLLECTION: ["paper-1", "paper-2"]}))
    missing = client.get(
        f"{PREFIX}/disagreements",
        params={"collection": "00000000-0000-4000-8000-00000000000b"},
    )
    assert missing.status_code == 404
    assert "Collection not found" in missing.json()["detail"]
    found = client.get(f"{PREFIX}/disagreements", params={"collection": COLLECTION})
    assert [hit["link_id"] for hit in found.json()["hits"]] == [
        "link-undermines",
        "link-cited",
    ]
    empty, _, _ = _disagreements_client(_papers({COLLECTION: []}))
    assert (
        empty.get(f"{PREFIX}/disagreements", params={"collection": COLLECTION}).json()[
            "total"
        ]
        == 0
    )


def test_disagreements_pages_snapshot_and_export_give_the_same_rows():
    import csv
    import io

    client, _, ends = _disagreements_client()
    first = client.get(f"{PREFIX}/disagreements", params={"limit": 2}).json()
    assert (first["page_count"], first["has_more"], first["next_offset"]) == (
        2,
        True,
        2,
    )
    pinned = {} if first["snapshot"] is None else {"snapshot": first["snapshot"]}
    second = client.get(
        f"{PREFIX}/disagreements", params={"limit": 2, "offset": 2, **pinned}
    ).json()
    assert (second["page_count"], second["has_more"], second["next_offset"]) == (
        2,
        False,
        None,
    )
    paged = [hit["link_id"] for hit in first["hits"] + second["hits"]]
    export = client.get(f"{PREFIX}/export", params={"mode": "disagreements", **pinned})
    assert export.status_code == 200
    assert export.content.startswith(b"\xef\xbb\xbf")
    rows = list(csv.DictReader(io.StringIO(export.content.decode("utf-8-sig"))))
    assert [row["link_id"] for row in rows] == paged
    assert rows[1]["b_arguer"] == "cited"
    assert rows[1]["mode"] == "disagreements"
    assert (
        rows[1]["b_quote"] == "Being alone can of course induce loneliness[27][,][28]"
    )
    assert ends.calls == []


def test_the_disagreements_export_quotes_every_cell_and_guards_formulas():
    from phases_v2.app.adapters.primary.SearchAPI import LINK_CSV_COLUMNS

    client, _, _ = _disagreements_client(quote='=HYPERLINK("http://x")')
    export = client.get(
        f"{PREFIX}/export", params={"mode": "disagreements", "q": "loneliness"}
    )
    text = export.content.decode("utf-8-sig")
    header, first = text.splitlines()[:2]
    assert header == ",".join(f'"{column}"' for column in LINK_CSV_COLUMNS)
    assert '"\'=HYPERLINK(""http://x"")"' in first
    assert first.startswith('"loneliness","disagreements","link-echo"')


def test_a_failed_disagreements_search_or_export_is_an_error():
    client, links, _ = _disagreements_client()

    def broken(*args, **kwargs):
        raise RuntimeError("database unavailable")

    links.links_page = broken
    assert client.get(f"{PREFIX}/disagreements").status_code == 503
    response = client.get(f"{PREFIX}/export", params={"mode": "disagreements"})
    assert response.status_code == 503
    assert "text/csv" not in response.headers["content-type"]


def test_disagreements_without_links_datasets_say_why():
    response = _client().get(f"{PREFIX}/disagreements", params={"q": "x"})
    assert response.status_code == 503
    assert "claim links" in response.json()["detail"]

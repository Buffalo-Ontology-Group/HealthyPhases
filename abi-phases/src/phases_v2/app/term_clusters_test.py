"""The Terms section's reads, on a real local DuckLake store.

The statements are made up. Two papers, four statements, six halves: three
clusters, two halves of noise, one tree parent and a baseline of sentences.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from naas_abi_core.services.dataset.adapters.secondary.DatasetSecondaryAdapterDuckLake import (
    DatasetSecondaryAdapterDuckLake,
)
from naas_abi_core.services.dataset.DatasetService import DatasetService

from phases_v2 import identity
from phases_v2.app.papers_catalog import PapersCatalog
from phases_v2.app.term_clusters import (
    TermClusters,
    TermQueryInvalid,
    TermRunNotFound,
    _iso,
)
from phases_v2.datasets.row_store import DatasetRowStore
from phases_v2.datasets.store import ensure_datasets
from phases_v2.term_clustering.split import normalize_part

RUN = "terms_test"
OTHER = "terms_older"
P1 = "a" * 64
P2 = "b" * 64
CHUNKER = "window_1_test"
MODEL = "openai/gpt-4.1-mini"
PROMPT = "conditional_statement_test"
STATEMENTS = {
    "i1": (P1, 0, "If people sleep less, then they feel tired."),
    "i2": (P1, 1, "If people sleep less, then they eat more."),
    "i3": (P2, 0, "If people sleep badly, then they feel tired."),
    "i4": (P2, 0, "If people walk daily, then they sleep better."),
}
#: Each half's cluster (None: noise) and the statements that use it.
HALVES = {
    "people sleep less": ("C0", ["i1", "i2"]),
    "people sleep badly": ("C0", ["i3"]),
    "they feel tired": ("C1", ["i1", "i3"]),
    "they eat more": (None, ["i2"]),
    "people walk daily": (None, ["i4"]),
    "they sleep better": ("C2", ["i4"]),
}


def half(text: str) -> str:
    return identity.term_half_id(normalize_part(text))


def chunk(paper: str, seq: int) -> str:
    return identity.chunk_id(paper, CHUNKER, seq)


def at(hour: int) -> datetime:
    return datetime(2026, 12, 15, hour, tzinfo=UTC)


def counts(skipped: str | None = None) -> dict:
    sentences = (
        {"skipped": skipped, "without_vector": 4}
        if skipped
        else {"clusters": 1, "clustered_share": 0.5, "points": 4, "without_vector": 0}
    )
    return {
        "statements": 4,
        "papers": 2,
        "halves": 6,
        "variants": {
            "halves": {
                "clusters": 3,
                "clustered_share": 0.6667,
                "paper_spread": {"1": 1, "2": 2, "3-5": 0, "6+": 0},
            },
            "sentences": sentences,
        },
    }


def cluster(node: str, **values) -> dict:
    return {
        "run_id": RUN,
        "variant": "halves",
        "node": node,
        "level": 0,
        "size": 1,
        "statement_count": 1,
        "paper_count": 1,
        "keywords": ["sleep"],
        "handle": f"{node} handle",
        "central_members": [],
        "term": node,
        "term_similarity": 1.0,
        "kind": "domain",
        "stability": 1.0,
    } | values


def seed(rows: DatasetRowStore) -> None:
    rows.write_rows(
        "papers",
        [
            {
                "paper_id": paper,
                "content_sha256": paper,
                "file_name": name,
                "storage_prefix": "phases_v2/test",
                "storage_key": name,
                "text_key": f"{paper}.md",
                "discovered_at": at(1),
            }
            for paper, name in ((P1, "Sleep study.pdf"), (P2, "Walking study.pdf"))
        ],
    )
    rows.write_rows(
        "chunks",
        [
            {
                "chunk_id": chunk(paper, seq),
                "paper_id": paper,
                "chunker_id": CHUNKER,
                "seq": seq,
                "text": "chunk text",
            }
            for paper, seq in ((P1, 0), (P1, 1), (P2, 0))
        ],
    )
    rows.write_rows(
        "extracted_items",
        [
            {
                "item_id": item,
                "extraction_id": f"e-{item}",
                "chunk_id": chunk(paper, seq),
                "paper_id": paper,
                "prompt_id": PROMPT,
                "seq": 0,
                "text": text,
            }
            for item, (paper, seq, text) in STATEMENTS.items()
        ],
    )
    base = {
        "collection_id": "solitude",
        "model_id": MODEL,
        "prompt_id": PROMPT,
        "parameters": {"min_cluster_size": 2, "seeds": [42, 1, 2]},
        "requested_by": "user-1",
    }
    rows.write_rows(
        "term_cluster_runs",
        [
            base
            | {
                "run_id": RUN,
                "snapshot_id": 7,
                "status": "succeeded",
                "started_at": at(2),
                "finished_at": at(3),
                "counts": counts(),
                "embedding": {"embedded": 6, "usd": 0.01},
                "cost_usd": 0.01,
            },
            base
            | {
                "run_id": OTHER,
                "snapshot_id": 5,
                "status": "succeeded",
                "started_at": at(0),
                "finished_at": at(1),
                "counts": counts("too few sentence vectors"),
            },
            base | {"run_id": "terms_failed", "status": "failed", "started_at": at(4)},
        ],
    )
    papers_of = {item: STATEMENTS[item][0] for item in STATEMENTS}
    rows.write_rows(
        "term_cluster_members",
        [
            {
                "run_id": RUN,
                "variant": "halves",
                "member_id": half(text),
                "text": text,
                "cluster": node,
                "probability": 0.9 if node else 0.0,
                "x": float(i),
                "y": float(-i),
                "as_antecedent": 1,
                "as_consequent": 0,
                "statement_count": len(items),
                "paper_count": len({papers_of[i] for i in items}),
                "statement_ids": items,
                "paper_ids": sorted({papers_of[i] for i in items}),
                "seeds_clustered": 3 if node else 0,
            }
            for i, (text, (node, items)) in enumerate(HALVES.items())
        ]
        + [
            {
                "run_id": RUN,
                "variant": "sentences",
                "member_id": item,
                "text": text,
                "cluster": "C0" if item != "i4" else None,
                "x": 1.0,
                "y": 1.0,
                "statement_count": 1,
                "paper_count": 1,
                "statement_ids": [item],
                "paper_ids": [paper],
                "seeds_clustered": 3,
            }
            for item, (paper, _, text) in STATEMENTS.items()
        ],
    )
    rows.write_rows(
        "term_clusters",
        [
            cluster(
                "C0",
                size=2,
                statement_count=3,
                paper_count=2,
                central_members=[half("people sleep less"), half("people sleep badly")],
                parent="L1:0",
            ),
            cluster(
                "C1",
                size=1,
                statement_count=2,
                paper_count=2,
                central_members=[half("they feel tired")],
                parent="L1:0",
            ),
            cluster(
                "C2",
                term="C0",
                term_similarity=0.93,
                central_members=[half("they sleep better")],
            ),
            cluster(
                "L1:0",
                level=1,
                size=3,
                statement_count=3,
                paper_count=2,
                term=None,
                children=["C0", "C1"],
            ),
            cluster(
                "C0",
                variant="sentences",
                size=3,
                statement_count=3,
                paper_count=2,
                central_members=["i1"],
            ),
        ],
    )
    rows.write_rows(
        "term_cluster_relations",
        [
            {
                "run_id": RUN,
                "source": "C0",
                "target": "C1",
                "rank": 1,
                "statement_count": 2,
                "paper_count": 2,
                "self_loop": False,
                "statement_ids": ["i1", "i3"],
            },
            {
                "run_id": RUN,
                "source": "C2",
                "target": "C2",
                "rank": 2,
                "statement_count": 1,
                "paper_count": 1,
                "self_loop": True,
                "statement_ids": ["i4"],
            },
        ],
    )


@pytest.fixture(scope="module")
def rows(tmp_path_factory):
    path = tmp_path_factory.mktemp("terms")
    dataset = DatasetService(
        adapter=DatasetSecondaryAdapterDuckLake(
            catalog=f"sqlite:{path / 'catalog.sqlite'}",
            data_path=str(path / "warehouse") + "/",
        )
    )
    ensure_datasets(dataset)
    store = DatasetRowStore(dataset)
    seed(store)
    return store


class Users:
    def names(self):
        return {"user-1": "Ada Expert"}


class Collections:
    def collections(self, include_archived=False):
        assert include_archived, "an archived collection still names its runs"
        return [{"collection_id": "solitude", "name": "Solitude"}]


@pytest.fixture
def terms(rows):
    return TermClusters(
        rows, users=Users(), collections=Collections(), papers=PapersCatalog(rows)
    )


def test_runs_are_listed_newest_first_with_the_latest_succeeded_one(terms):
    listed = terms.runs("user-1")

    assert [r["run_id"] for r in listed["runs"]] == ["terms_failed", RUN, OTHER]
    assert listed["latest"] == RUN
    first = listed["runs"][1]
    assert first["collection_name"] == "Solitude"
    assert first["requested_by_name"] == "Ada Expert"
    assert first["requested_by_you"] is True
    assert first["clusters"] == 3 and first["min_cluster_size"] == 2
    assert terms.runs("someone-else")["runs"][1]["requested_by_you"] is False


def test_a_run_has_its_counts_parameters_and_snapshot(terms):
    run = terms.run(RUN)

    assert run["snapshot_id"] == 7
    assert run["parameters"]["seeds"] == [42, 1, 2]
    assert run["counts"]["variants"]["halves"]["clusters"] == 3
    assert run["embedding"] == {"embedded": 6, "usd": 0.01}
    assert run["baseline_skipped"] is None
    assert terms.run(OTHER)["baseline_skipped"] == "too few sentence vectors"


def test_a_run_gives_its_times_in_utc_with_the_zone(terms):
    run = terms.run(RUN)

    assert run["started_at"] == "2026-12-15T02:00:00+00:00"
    assert run["finished_at"] == "2026-12-15T03:00:00+00:00"
    failed = next(r for r in terms.runs("user-1")["runs"] if r["status"] == "failed")
    assert failed["finished_at"] is None


def test_zone_less_text_from_the_store_is_read_as_utc():
    assert _iso("2026-12-15 23:30:00") == "2026-12-15T23:30:00+00:00"
    assert _iso("2026-12-15T23:30:00.250000") == "2026-12-15T23:30:00.250000+00:00"
    assert _iso(datetime(2026, 12, 15, 23, 30)) == "2026-12-15T23:30:00+00:00"
    assert _iso(None) is None and _iso("") is None


def test_an_unknown_run_is_not_found(terms):
    for read in (
        terms.run,
        terms.clusters,
        terms.map_points,
        terms.noise,
        terms.baseline,
        terms.relations,
    ):
        with pytest.raises(TermRunNotFound, match="does not exist"):
            read("terms_nowhere")


def test_clusters_come_with_their_most_central_member(terms):
    listed = terms.clusters(RUN)["clusters"]

    assert [c["node"] for c in listed] == ["C0", "C1", "C2", "L1:0"]
    c0 = listed[0]
    assert c0["example"] == "people sleep less"
    assert c0["keywords"] == ["sleep"] and c0["parent"] == "L1:0"
    assert listed[3]["children"] == ["C0", "C1"]
    assert [c["node"] for c in terms.clusters(RUN, "sentences")["clusters"]] == ["C0"]
    with pytest.raises(TermQueryInvalid, match="variant"):
        terms.clusters(RUN, "words")


def test_a_cluster_has_its_members_papers_relations_merges_and_parents(terms):
    page = terms.cluster(RUN, "C0")

    assert [m["text"] for m in page["members"]] == [
        "people sleep less",
        "people sleep badly",
    ]
    assert page["member_total"] == 2
    assert [c["text"] for c in page["central"]] == [
        "people sleep less",
        "people sleep badly",
    ]
    assert page["seeds"] == {"3": 2}
    assert [
        (p["paper_id"], p["statement_count"], p["chunk_count"]) for p in page["papers"]
    ] == [
        (P1, 2, 2),
        (P2, 1, 1),
    ]
    assert page["papers"][0]["title"] == "Sleep study.pdf"
    assert page["chunk_count"] == 3
    assert [(r["source"], r["target"]) for r in page["relations"]] == [("C0", "C1")]
    assert page["relations"][0]["target_cluster"]["handle"] == "C1 handle"
    assert [m["node"] for m in page["merged_with"]] == ["C2"]
    assert page["merged_with"][0]["term_similarity"] == pytest.approx(0.93)
    assert [p["node"] for p in page["parents"]] == ["L1:0"]
    assert page["model_id"] == MODEL and page["prompt_id"] == PROMPT
    assert page["statements"]["total"] == 3


def test_a_tree_parent_holds_the_members_of_its_children(terms):
    # The tree names the term C0 only; C2 is merged into C0, and its members
    # keep the name C2. The parent holds them too.
    page = terms.cluster(RUN, "L1:0")

    assert page["leaves"] == ["C0", "C1", "C2"]
    assert page["member_total"] == 4
    assert [c["node"] for c in page["children"]] == ["C0", "C1", "C2"]
    assert page["seeds"] == {"3": 4}
    assert page["merged_with"] == [] and page["parents"] == []
    assert page["statements"]["total"] == 4
    assert terms.statements(RUN, "L1:0")["total"] == 4
    assert {(r["source"], r["target"]) for r in page["relations"]} >= {("C0", "C1")}
    here = [
        s["consequent"]["here"]
        for s in terms.statements(RUN, "L1:0")["items"]
        if s["item_id"] == "i4"
    ]
    assert here == [True], "a half of an absorbed cluster is here"


def test_a_sentence_cluster_marks_no_half_as_here(terms):
    # The baseline names its clusters C0, C1... like the halves do: the
    # sentence cluster C0 is not the half cluster C0.
    for page in (
        terms.statements(RUN, "C0", "sentences"),
        terms.cluster(RUN, "C0", "sentences")["statements"],
        terms.member(RUN, "i1", "sentences")["statements"],
    ):
        assert page["items"]
        for s in page["items"]:
            assert s["antecedent"]["here"] is False
            assert s["consequent"]["here"] is False
    assert terms.statements(RUN, "C0")["items"][0]["antecedent"]["here"] is True


def test_an_unknown_cluster_is_not_found(terms):
    with pytest.raises(TermRunNotFound, match="cluster"):
        terms.cluster(RUN, "C99")
    with pytest.raises(TermRunNotFound, match="cluster"):
        terms.statements(RUN, "C99")
    with pytest.raises(TermRunNotFound, match="cluster"):
        terms.cluster(RUN, "C2", "sentences")


def test_statements_link_to_their_paper_and_chunk_and_place_both_halves(terms):
    page = terms.statements(RUN, "C0")

    assert page["total"] == 3
    first = page["items"][0]
    assert first["paper_id"] == P1 and first["paper_title"] == "Sleep study.pdf"
    assert first["chunk_id"] == chunk(P1, 0) and first["chunk_seq"] == 0
    assert first["antecedent"]["text"] == "people sleep less"
    assert first["antecedent"]["cluster"] == "C0" and first["antecedent"]["here"]
    assert first["consequent"]["cluster"] == "C1"
    assert first["consequent"]["handle"] == "C1 handle"
    assert not first["consequent"]["here"]
    # i2's consequent is noise.
    second = page["items"][1]
    assert second["item_id"] == "i2" and second["consequent"]["cluster"] is None


def test_statements_page_and_keep_one_paper(terms):
    one = terms.statements(RUN, "C0", limit=1, offset=1)
    assert one["total"] == 3 and [s["item_id"] for s in one["items"]] == ["i2"]
    past = terms.statements(RUN, "C0", limit=1, offset=10)
    assert past["total"] == 3 and past["items"] == []
    only = terms.statements(RUN, "C0", paper_id=P2)
    assert [s["item_id"] for s in only["items"]] == ["i3"]


def test_a_baseline_cluster_lists_its_statements(terms):
    page = terms.cluster(RUN, "C0", "sentences")

    assert page["variant"] == "sentences"
    assert page["relations"] == []
    assert page["statements"]["total"] == 3
    assert page["central"][0]["text"] == STATEMENTS["i1"][2]


def test_a_half_lists_the_statements_that_use_it(terms):
    page = terms.member(RUN, half("they feel tired"))

    assert page["cluster"] == "C1"
    assert [s["item_id"] for s in page["statements"]["items"]] == ["i1", "i3"]
    assert all(s["consequent"]["here"] for s in page["statements"]["items"])
    with pytest.raises(TermRunNotFound, match="half"):
        terms.member(RUN, "nothing")


def test_relations_keep_self_loops_apart_and_filter_by_papers(terms):
    strong = terms.relations(RUN)
    assert [(r["source"], r["target"]) for r in strong["relations"]] == [("C0", "C1")]
    assert strong["total_edges"] == 2 and strong["total_self_loops"] == 1
    every = terms.relations(RUN, min_papers=1, self_loops=True)
    assert [r["self_loop"] for r in every["relations"]] == [False, True]
    assert (
        terms.relations(RUN, min_papers=1)["relations"][0]["source_cluster"]["handle"]
        == "C0 handle"
    )


def test_a_relation_lists_its_statements(terms):
    edge = terms.relation(RUN, "C0", "C1")

    assert edge["paper_count"] == 2
    assert [s["item_id"] for s in edge["statements"]["items"]] == ["i1", "i3"]
    with pytest.raises(TermRunNotFound, match="relation"):
        terms.relation(RUN, "C1", "C0")


def test_the_map_gives_every_point_in_columns_with_noise_first(terms):
    points = terms.map_points(RUN)

    assert points["points"] == 6
    assert points["cluster"][:2] == [-1, -1]
    assert sorted(points["nodes"]) == ["C0", "C1", "C2"]
    assert len(points["x"]) == len(points["y"]) == 6
    c0 = points["nodes"].index("C0")
    assert points["cluster"].count(c0) == 2


def test_the_noise_sample_is_repeatable(terms):
    sample = terms.noise(RUN)

    assert sample["total"] == 2
    assert sorted(m["text"] for m in sample["members"]) == [
        "people walk daily",
        "they eat more",
    ]
    assert terms.noise(RUN)["members"] == sample["members"]
    assert len(terms.noise(RUN, limit=1, sample=3)["members"]) == 1


def test_the_baseline_has_both_variants_or_says_why_it_was_skipped(terms):
    made = terms.baseline(RUN)
    assert made["made"] is True
    assert made["sentences"]["clusters"] == 1 and made["halves"]["clusters"] == 3
    assert [c["node"] for c in made["clusters"]] == ["C0"]
    assert made["clusters"][0]["example"] == STATEMENTS["i1"][2]

    skipped = terms.baseline(OTHER)
    assert skipped["made"] is False
    assert skipped["skipped"] == "too few sentence vectors"
    assert skipped["clusters"] == []


def test_without_a_store_nothing_is_found():
    with pytest.raises(TermRunNotFound, match="not set up"):
        TermClusters(None).runs()


def test_names_and_titles_are_optional(rows):
    plain = TermClusters(rows)

    assert plain.runs()["runs"][1]["collection_name"] is None
    assert plain.cluster(RUN, "C0")["papers"][0]["title"] is None


def test_a_collection_list_that_fails_leaves_the_name_out(rows):
    class Broken:
        def collections(self, include_archived=False):
            raise RuntimeError("catalog is gone")

    assert TermClusters(rows, collections=Broken()).run(RUN)["collection_name"] is None


def test_the_catalog_titles_only_ingested_papers_it_knows(rows):
    titles = PapersCatalog(rows).titles([P1, P2, "c" * 64])

    assert titles == {
        P1: {"title": "Sleep study.pdf", "pmid": None},
        P2: {"title": "Walking study.pdf", "pmid": None},
    }
    assert PapersCatalog(rows).titles([]) == {}
    assert PapersCatalog(None).titles([P1]) == {}

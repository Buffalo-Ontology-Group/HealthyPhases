"""The links adapter's SQL against a real dataset (DuckLake in a temporary
folder), seeded with the canonical rows; the fake passes the same contract."""

from __future__ import annotations

import pytest
from naas_abi_core.services.dataset.adapters.secondary.DatasetSecondaryAdapterDuckLake import (
    DatasetSecondaryAdapterDuckLake,
)
from naas_abi_core.services.dataset.DatasetService import DatasetService

from phases_v2.datasets.row_store import DatasetRowStore
from phases_v2.datasets.store import ensure_datasets
from phases_v2.search.adapters.secondary.DatasetClaimLinksAdapter import (
    DatasetClaimLinksAdapter,
    query_match,
)
from phases_v2.search.contracts import (
    LINKS_PROMPT,
    OLD_LINKS_PROMPT,
    assert_claim_links_contract,
    canonical_link_rows,
    fake_claim_links,
)
from phases_v2.search.models import LinkQuery
from pubmed.adapters.secondary.pubmed_dataset_store import PubmedDatasetStore


def _dataset(tmp_path) -> DatasetService:
    dataset = DatasetService(
        adapter=DatasetSecondaryAdapterDuckLake(
            catalog=f"sqlite:{tmp_path / 'catalog.sqlite'}",
            data_path=str(tmp_path / "warehouse") + "/",
        )
    )
    ensure_datasets(dataset)
    rows = DatasetRowStore(dataset)
    for name, table in canonical_link_rows().items():
        rows.write_rows(name, table)
    return dataset


@pytest.fixture
def dataset(tmp_path):
    return _dataset(tmp_path)


def test_the_adapter_meets_the_links_contract(dataset):
    assert_claim_links_contract(
        DatasetClaimLinksAdapter(DatasetRowStore(dataset), LINKS_PROMPT)
    )


def test_the_fake_meets_the_same_contract():
    assert_claim_links_contract(fake_claim_links(canonical_link_rows()))


def test_only_the_links_of_the_chosen_pair_prompt_show(dataset):
    older = DatasetClaimLinksAdapter(DatasetRowStore(dataset), OLD_LINKS_PROMPT)
    hits, total = older.links_page(LinkQuery(matches_all=True), 10, 0)
    assert ([h.link_id for h in hits], total) == (["link-old"], 1)
    assert hits[0].link == "contradicts"


def test_a_pinned_snapshot_does_not_see_later_links(dataset):
    rows = DatasetRowStore(dataset)
    pinned = DatasetClaimLinksAdapter(rows, LINKS_PROMPT).at_snapshot(rows.snapshot())
    later = canonical_link_rows()["claim_links"][0] | {
        "link_id": "link-later",
        "match_score": 0.5,
    }
    rows.write_rows("claim_links", [later])
    assert pinned.links_page(LinkQuery(matches_all=True), 10, 0)[1] == 4
    live = DatasetClaimLinksAdapter(rows, LINKS_PROMPT)
    assert live.links_page(LinkQuery(matches_all=True), 10, 0)[1] == 5


def test_a_link_with_no_arguer_recorded_is_unattributed(dataset):
    rows = DatasetRowStore(dataset)
    [first] = [
        row
        for row in canonical_link_rows()["claim_links"]
        if row["link_id"] == "link-stress"
    ]
    # Claim 5 is in this link only.
    rows.write_rows("claim_links", [first | {"arguer_b": None}])
    adapter = DatasetClaimLinksAdapter(rows, LINKS_PROMPT)
    hits, total = adapter.links_page(
        LinkQuery(matches_all=True, arguers=("unattributed", "this_paper")), 10, 0
    )
    assert "link-stress" in [h.link_id for h in hits]
    [stress] = [h for h in hits if h.link_id == "link-stress"]
    assert (stress.a_arguer, stress.b_arguer) == ("this_paper", "unattributed")
    assert (
        adapter.links_page(LinkQuery(matches_all=True, arguers=("this_paper",)), 10, 0)[
            1
        ]
        == 1
    )


def test_papers_show_their_pubmed_title_and_pmid_where_known(dataset):
    sha = "2" * 64
    [paper] = [p for p in canonical_link_rows()["papers"] if p["paper_id"] == "paper-2"]
    DatasetRowStore(dataset).write_rows(
        "papers",
        [paper | {"content_sha256": sha, "storage_key": f"PMC2/{sha}.pdf"}],
    )
    store = PubmedDatasetStore(dataset)
    store.ensure()
    store.save(
        "papers",
        [
            {
                "pmid": "222",
                "pmcid": "PMC2",
                "title": " Quiet time alone ",
                "authors": [],
            }
        ],
    )
    store.save(
        "artifacts",
        [
            {
                "artifact_id": f"222:{sha}",
                "pmid": "222",
                "pmcid": "PMC2",
                "version": "1",
                "status": "ready",
                "storage_prefix": "pubmed/papers",
                "storage_key": f"PMC2/{sha}.pdf",
                "content_sha256": sha,
                "size_bytes": 10,
                "source_url": "https://example.org/a.pdf",
                "contract_version": 1,
            }
        ],
    )
    adapter = DatasetClaimLinksAdapter(DatasetRowStore(dataset), LINKS_PROMPT)
    [hit] = adapter.links_page(LinkQuery(tokens=("quiet",)), 10, 0)[0]
    assert (hit.b_paper_title, hit.b_pmid) == ("Quiet time alone", "222")
    # No PubMed record: no title, no PMID; the file name stays.
    assert (hit.a_paper_title, hit.a_pmid, hit.a_paper_name) == (
        None,
        None,
        "alone.pdf",
    )


def test_how_the_query_matched_is_said_in_words():
    assert query_match(True, 0.8) == "words and meaning"
    assert query_match(True, None) == "words"
    assert query_match(False, 0.8) == "meaning"
    assert query_match(None, None) is None

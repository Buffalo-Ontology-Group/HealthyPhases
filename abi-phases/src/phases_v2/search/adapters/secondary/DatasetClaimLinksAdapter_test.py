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
    LINKS_MIN_MATCH_SCORE,
    LINKS_PROMPT,
    MIXED_LINKS_PROMPT,
    OLD_LINKS_PROMPT,
    assert_claim_links_contract,
    assert_source_links_contract,
    canonical_link_rows,
    fake_claim_links,
    source_link_rows,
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


def _adapter(rows, prompt_id=LINKS_PROMPT, minimum=LINKS_MIN_MATCH_SCORE):
    return DatasetClaimLinksAdapter(rows, prompt_id, minimum)


def _every(port) -> tuple[list[str], int]:
    hits, total = port.links_page(LinkQuery(matches_all=True), 10, 0)
    return [h.link_id for h in hits], total


def test_the_adapter_meets_the_links_contract(dataset):
    assert_claim_links_contract(_adapter(DatasetRowStore(dataset)))


def test_the_fake_meets_the_same_contract():
    assert_claim_links_contract(fake_claim_links(canonical_link_rows()))


def test_only_the_links_of_the_chosen_pair_prompt_show(dataset):
    older = _adapter(DatasetRowStore(dataset), OLD_LINKS_PROMPT)
    hits, total = older.links_page(LinkQuery(matches_all=True), 10, 0)
    assert ([h.link_id for h in hits], total) == (["link-old"], 1)
    assert hits[0].link == "contradicts"


@pytest.mark.parametrize("make", ["dataset", "fake"])
def test_only_links_at_the_minimum_match_score_or_above_show(dataset, make):
    port = (
        _adapter(DatasetRowStore(dataset), minimum=0.85)
        if make == "dataset"
        else fake_claim_links(canonical_link_rows(), min_match_score=0.85)
    )
    assert _every(port) == (["link-undermines", "link-cited"], 2)
    port = (
        _adapter(DatasetRowStore(dataset), minimum=0.92)
        if make == "dataset"
        else fake_claim_links(canonical_link_rows(), min_match_score=0.92)
    )
    assert _every(port) == (["link-undermines"], 1)


def test_a_link_whose_judgement_no_longer_gives_it_is_hidden(dataset):
    """As after a recheck of the stored answers: the link row stays, the
    judgement now says ``none``."""
    rows = DatasetRowStore(dataset)
    [judgement] = [
        row
        for row in canonical_link_rows()["pair_judgements"]
        if row["judgement_id"] == "judgement-cited"
    ]
    rows.write_rows("pair_judgements", [judgement | {"link": "none"}])
    adapter = _adapter(rows)
    assert _every(adapter) == (["link-undermines", "link-stress", "link-echo"], 3)

    def echo():
        [hit] = [
            h
            for h in adapter.links_page(LinkQuery(tokens=("stress",)), 10, 0)[0]
            if h.link_id == "link-echo"
        ]
        return hit

    # Claim 3 was cited only in link-cited, but its arguers row says cited.
    assert echo().a_arguer == "cited"
    # With a this_paper row, link-echo and the row agree.
    [row] = [r for r in canonical_link_rows()["arguers"] if r["claim_id"] == "claim-3"]
    rows.write_rows(
        "arguers",
        [row | {"kind": "this_paper", "citation": None, "author_names": "Bo Two"}],
    )
    assert (echo().a_arguer, echo().a_authors) == ("this_paper", "Bo Two")
    # A failed judgement hides its link too.
    rows.write_rows("pair_judgements", [judgement | {"status": "failed", "link": None}])
    assert _every(adapter)[1] == 3


def test_a_pinned_snapshot_does_not_see_later_links(dataset):
    rows = DatasetRowStore(dataset)
    pinned = _adapter(rows).at_snapshot(rows.snapshot())
    later = canonical_link_rows()["claim_links"][0] | {
        "link_id": "link-later",
        "match_score": 0.5,
    }
    rows.write_rows("claim_links", [later])
    assert pinned.links_page(LinkQuery(matches_all=True), 10, 0)[1] == 4
    live = _adapter(rows)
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
    adapter = _adapter(rows)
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


def test_a_stale_arguers_row_never_names_the_paper_on_a_cited_claim(dataset):
    """The row was made before a judgement that calls the claim cited: the
    claim shows as cited, with neither the paper's authors nor a citation."""
    rows = DatasetRowStore(dataset)
    [row] = [r for r in canonical_link_rows()["arguers"] if r["claim_id"] == "claim-3"]
    rows.write_rows(
        "arguers",
        [
            row
            | {
                "kind": "this_paper",
                "method": "pubmed",
                "author_names": "Paper Two Author",
                "citation": None,
                "unresolved_reason": None,
            }
        ],
    )
    hits, _ = _adapter(rows).links_page(
        LinkQuery(matches_all=True, links=("supports",)), 10, 0
    )
    cited = {h.link_id: h for h in hits}["link-cited"]
    assert (cited.b_arguer, cited.b_authors, cited.b_arguer_method) == (
        "cited",
        None,
        None,
    )
    assert (
        _adapter(rows).links_page(
            LinkQuery(matches_all=True, arguers=("this_paper",)), 10, 0
        )[1]
        == 2
    )


def test_a_resolved_cited_work_shows_with_its_authors(dataset):
    rows = DatasetRowStore(dataset)
    [row] = [r for r in canonical_link_rows()["arguers"] if r["claim_id"] == "claim-3"]
    rows.write_rows(
        "arguers",
        [
            row
            | {
                "citation": "Smith et al., 2010",
                "cited_work_id": "W1",
                "cited_work_title": "Alone and well",
                "cited_work_year": 2010,
                "author_names": "Ann Smith; Bo Lee",
                "method": "reference_match",
                "unresolved_reason": None,
            }
        ],
    )
    hits, _ = _adapter(rows).links_page(
        LinkQuery(matches_all=True, links=("supports",)), 10, 0
    )
    cited = {h.link_id: h for h in hits}["link-cited"]
    assert (cited.b_arguer, cited.b_citation) == ("cited", "Smith et al., 2010")
    assert (
        cited.b_cited_work_id,
        cited.b_cited_work_title,
        cited.b_cited_work_year,
    ) == (
        "W1",
        "Alone and well",
        2010,
    )
    assert (cited.b_authors, cited.b_arguer_method) == (
        "Ann Smith; Bo Lee",
        "reference_match",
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
    adapter = _adapter(DatasetRowStore(dataset))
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


# -- claims of the other sources (#1265) -------------------------------------

_BOTH_PROMPTS = (LINKS_PROMPT, MIXED_LINKS_PROMPT)


def test_the_adapter_shows_the_claims_of_every_source(tmp_path):
    dataset = DatasetService(
        adapter=DatasetSecondaryAdapterDuckLake(
            catalog=f"sqlite:{tmp_path / 'catalog.sqlite'}",
            data_path=str(tmp_path / "warehouse") + "/",
        )
    )
    ensure_datasets(dataset)
    rows = DatasetRowStore(dataset)
    for name, table in source_link_rows().items():
        rows.write_rows(name, table)
    adapter = _adapter(rows, _BOTH_PROMPTS)
    assert_source_links_contract(adapter)
    # The links of one prompt only.
    effects, _ = _every(_adapter(rows, LINKS_PROMPT))
    assert "link-argument" in effects and "link-conditional" not in effects
    assert _every(_adapter(rows, ()))[1] == 0


def test_the_fake_shows_the_claims_of_every_source():
    assert_source_links_contract(fake_claim_links(source_link_rows(), _BOTH_PROMPTS))


def test_the_search_reads_the_links_of_every_current_pair_prompt():
    from types import SimpleNamespace

    from phases_v2.prompts.pair import current_pair_prompts
    from phases_v2.search.factory import search_service

    service = search_service(
        SimpleNamespace(services=SimpleNamespace(dataset=None)),
        semantic_index=object(),
        extracted_items=object(),
        end_match=object(),
    )
    assert service._links._prompt_ids == tuple(
        p.prompt_id for p in current_pair_prompts()
    )

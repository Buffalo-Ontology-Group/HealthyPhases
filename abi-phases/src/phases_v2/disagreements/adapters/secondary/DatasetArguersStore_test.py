"""The arguers stage against the real dataset service (DuckLake in a temporary
folder), with the PubMed and OpenAlex tables of their own modules."""

from datetime import UTC, datetime

import pytest
from naas_abi_core.services.dataset.adapters.secondary.DatasetSecondaryAdapterDuckLake import (
    DatasetSecondaryAdapterDuckLake,
)
from naas_abi_core.services.dataset.DatasetService import DatasetService

from openalex.adapters.secondary.openalex_dataset_store import OpenalexDatasetStore
from openalex.domain.openalex_work import normalize_work
from phases_v2.datasets.row_store import DatasetRowStore
from phases_v2.datasets.store import ensure_datasets
from phases_v2.disagreements.adapters.secondary.DatasetArguersStore import (
    DatasetArguersStore,
)
from phases_v2.disagreements.arguers import find_arguers
from phases_v2.identity import claim_id
from phases_v2.models.catalog import DECLARED_MODELS
from pubmed.adapters.secondary.pubmed_dataset_store import PubmedDatasetStore

MODEL = DECLARED_MODELS[0].model_id
NOW = datetime(2026, 12, 5, tzinfo=UTC)
SHA = "1" * 64
CITED_QUOTE = "Being alone can of course induce loneliness[27][,][28]"


def raw_work(key, year, names, refs=()):
    return {
        "id": f"https://openalex.org/{key}",
        "display_name": f"Work {key}",
        "publication_year": year,
        "referenced_works": [f"https://openalex.org/{r}" for r in refs],
        "authorships": [
            {
                "author": {
                    "id": f"https://openalex.org/A{i}",
                    "display_name": name,
                    "orcid": "https://orcid.org/0000-0000-0000-0001"
                    if i == 0
                    else None,
                }
            }
            for i, name in enumerate(names)
        ],
    }


@pytest.fixture
def dataset(tmp_path):
    dataset = DatasetService(
        adapter=DatasetSecondaryAdapterDuckLake(
            catalog=f"sqlite:{tmp_path / 'catalog.sqlite'}",
            data_path=str(tmp_path / "data") + "/",
        )
    )
    ensure_datasets(dataset)
    live = DatasetRowStore(dataset)
    live.write_rows(
        "papers",
        [
            {
                "paper_id": "paper-pubmed",
                "content_sha256": SHA,
                "file_name": "a.pdf",
            },
            {
                "paper_id": "paper-upload",
                "content_sha256": "sha-2",
                "file_name": "b.pdf",
            },
        ],
    )
    live.write_rows(
        "arguments",
        [
            {
                "argument_id": "arg-own",
                "paper_id": "paper-pubmed",
                "chunk_id": "chunk-1",
                "model_id": MODEL,
                "arguer": "this_paper",
                "quote": "We found it.",
            },
            {
                "argument_id": "arg-smith",
                "paper_id": "paper-pubmed",
                "chunk_id": "chunk-1",
                "model_id": MODEL,
                "arguer": "cited",
                "citation": "(Smith et al., 2010)",
                "quote": "Solitude helps.",
            },
            {
                "argument_id": "arg-upload",
                "paper_id": "paper-upload",
                "chunk_id": "chunk-2",
                "model_id": MODEL,
                "arguer": "this_paper",
                "quote": "Ours.",
            },
        ],
    )
    live.write_rows(
        "claims",
        [
            {
                "claim_id": "rel-cited",
                "source": "relation",
                "source_id": "relation-1",
                "paper_id": "paper-pubmed",
                "chunk_id": "chunk-1",
                "model_id": MODEL,
                "quote": CITED_QUOTE,
            },
            {
                "claim_id": "rel-upload",
                "source": "relation",
                "source_id": "relation-2",
                "paper_id": "paper-upload",
                "chunk_id": "chunk-2",
                "model_id": MODEL,
                "quote": "Ours too.",
            },
        ],
    )
    live.write_rows(
        "pair_judgements",
        [
            {
                "judgement_id": f"j{n}",
                "claim_a_id": "rel-cited",
                "claim_b_id": "rel-upload",
                "model_id": MODEL,
                "prompt_id": f"pair_judgement_{n % 2}",
                "status": "succeeded",
                "arguer_a": arguer,
                "arguer_b": "this_paper",
            }
            for n, arguer in enumerate(["cited", "cited", "this_paper"])
        ]
        + [
            {
                "judgement_id": "j-failed",
                "claim_a_id": "rel-cited",
                "claim_b_id": "rel-upload",
                "model_id": MODEL,
                "prompt_id": "pair_judgement_0",
                "status": "failed",
            }
        ],
    )
    return dataset


def with_libraries(dataset):
    """PubMed knows paper-pubmed (PMID 11); OpenAlex matched it to W100,
    which cites W1 (Smith 2010) and W2 (OpenAlex did not return it)."""
    pubmed = PubmedDatasetStore(dataset)
    pubmed.ensure()
    pubmed.save("papers", [{"pmid": "11", "title": "T", "authors": ["Doe J", "Roe R"]}])
    pubmed.save(
        "artifacts",
        [
            {
                "artifact_id": f"11:{SHA}",
                "pmid": "11",
                "pmcid": "PMC11",
                "version": "1",
                "status": "ready",
                "storage_prefix": "pubmed/papers",
                "storage_key": f"PMC11/{SHA}.pdf",
                "content_sha256": SHA,
                "size_bytes": 10,
                "source_url": "https://example.org/a.pdf",
                "contract_version": 1,
            }
        ],
    )
    openalex = OpenalexDatasetStore(dataset)
    openalex.ensure()
    openalex.save(
        "works",
        [
            normalize_work(
                raw_work("W100", 2020, ["Jane Doe", "Rob Roe"], ["W1", "W2"]), "t"
            ),
            normalize_work(raw_work("W1", 2010, ["Ann Smith"]), "t"),
        ],
    )
    openalex.save(
        "missing_works",
        [{"work_id": "W2", "checked_at": "t", "contract_version": 1}],
    )
    openalex.save(
        "paper_enrichments",
        [
            {
                "pmid": "11",
                "status": "enriched",
                "work_id": "W100",
                "contract_version": 1,
            }
        ],
    )


def run(dataset, **options):
    live = DatasetRowStore(dataset)
    return find_arguers(
        DatasetArguersStore(live, live.at_snapshot(live.snapshot())),
        model_id=MODEL,
        clock=lambda: NOW,
        log=lambda _: None,
        **options,
    )


def stored(dataset):
    return {
        row["source_id"]: row
        for row in DatasetRowStore(dataset).query("SELECT * FROM arguers")
    }


def test_without_the_library_tables_no_claim_has_names(dataset):
    report = run(dataset)
    assert report.claims == 5 and report.with_names == 0
    rows = stored(dataset)
    assert rows["relation-1"]["kind"] == "cited"
    assert rows["arg-own"]["unresolved_reason"] == "no_author_record"
    assert rows["arg-smith"]["unresolved_reason"] == "no_references"


def test_names_come_from_openalex_pubmed_and_the_cited_works(dataset):
    with_libraries(dataset)
    report = run(dataset)
    assert report.by_source == {"argument": 3, "relation": 2}
    rows = stored(dataset)
    own = rows["arg-own"]
    assert own["claim_id"] == claim_id("argument", "arg-own")
    assert (own["method"], own["author_names"]) == ("openalex", "Jane Doe; Rob Roe")
    assert (own["pmid"], own["paper_work_id"]) == ("11", "W100")
    smith = rows["arg-smith"]
    assert (smith["method"], smith["cited_work_id"]) == ("reference_match", "W1")
    assert smith["author_names"] == "Ann Smith"
    assert smith["cited_work_year"] == 2010
    # Two of three succeeded judgements, of two pair prompts, call it cited.
    cited = rows["relation-1"]
    assert (cited["kind"], cited["cited_votes"], cited["this_paper_votes"]) == (
        "cited",
        2,
        1,
    )
    assert cited["citation"] == "[27][,][28]" and cited["author_names"] is None
    assert cited["unresolved_reason"] == "numbered"
    upload = rows["relation-2"]
    assert (upload["kind"], upload["this_paper_votes"]) == ("this_paper", 3)
    assert upload["unresolved_reason"] == "no_author_record"
    assert rows["arg-upload"]["pmid"] is None


def test_a_cited_work_still_to_fetch_holds_the_resolution(dataset):
    with_libraries(dataset)
    OpenalexDatasetStore(dataset).save(
        "works",
        [normalize_work(raw_work("W100", 2020, ["Jane Doe"], ["W1", "W2", "W3"]), "t")],
    )
    run(dataset)
    assert stored(dataset)["arg-smith"]["unresolved_reason"] == "references_not_fetched"


def test_a_rerun_writes_no_row(dataset):
    with_libraries(dataset)
    run(dataset)
    snapshot = dataset.describe("arguers", namespace="phases_v2").snapshot_id
    again = run(dataset)
    assert again.changed == again.written == 0
    assert dataset.describe("arguers", namespace="phases_v2").snapshot_id == snapshot


def test_a_pubmed_record_with_no_openalex_work_gives_pubmed_names(dataset):
    with_libraries(dataset)
    OpenalexDatasetStore(dataset).save(
        "paper_enrichments",
        [{"pmid": "11", "status": "no_match", "contract_version": 1}],
    )
    run(dataset)
    own = stored(dataset)["arg-own"]
    assert (own["method"], own["author_names"]) == ("pubmed", "Doe J; Roe R")


def test_a_failed_refresh_keeps_the_matched_work_as_the_cited_works_fetch_does(
    dataset,
):
    with_libraries(dataset)
    OpenalexDatasetStore(dataset).save(
        "paper_enrichments",
        [{"pmid": "11", "status": "failed", "work_id": "W100", "contract_version": 1}],
    )
    # The cited-works fetch reads the same paper: W100 cites W1 and W2.
    assert {ref for _, ref in OpenalexDatasetStore(dataset).cited_work_ids(["11"])} == {
        "W1",
        "W2",
    }
    run(dataset)
    rows = stored(dataset)
    assert rows["arg-own"]["method"] == "openalex"
    assert rows["arg-smith"]["cited_work_id"] == "W1"

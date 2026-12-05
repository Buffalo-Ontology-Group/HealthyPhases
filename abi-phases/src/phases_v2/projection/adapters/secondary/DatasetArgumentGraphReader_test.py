"""The datasets of the ARGO graph, read from the real dataset service (DuckLake
in a temporary folder), and the whole projection on them."""

import pytest
from naas_abi_core.services.dataset.adapters.secondary.DatasetSecondaryAdapterDuckLake import (
    DatasetSecondaryAdapterDuckLake,
)
from naas_abi_core.services.dataset.DatasetService import DatasetService

from phases_v2.datasets.row_store import DatasetRowStore
from phases_v2.datasets.store import ensure_datasets
from phases_v2.ontologies import vocabulary as v
from phases_v2.projection.adapters.secondary.DatasetArgumentGraphReader import (
    DatasetArgumentGraphReader,
)
from phases_v2.projection.adapters.secondary.DatasetProjectionLedger import (
    DatasetProjectionLedger,
)
from phases_v2.projection.argo import TARGET, project_argo
from phases_v2.projection.fakes import FakeGraphStore

PROMPT = "pair_judgement_current"
MIXED = "pair_judgement_mixed_current"


def _link(n, prompt=PROMPT, score=0.9, name="contradicts"):
    return {
        "link_id": f"l{n}",
        "judgement_id": f"j{n}",
        "argo_name": name,
        "direction": "both",
        "match_method": "embedding_knn",
        "match_score": score,
        "model_id": "m",
        "prompt_id": prompt,
        "claim_a_id": "a",
        "claim_b_id": "b",
        "paper_a_id": "pA",
        "paper_b_id": "pB",
        "arguer_a": "this_paper",
        "arguer_b": "this_paper",
    }


def _judgement(n, prompt=PROMPT, status="succeeded", link="contradicts"):
    return {
        "judgement_id": f"j{n}",
        "claim_a_id": "a",
        "claim_b_id": "b",
        "model_id": "m",
        "prompt_id": prompt,
        "status": status,
        "link": link,
    }


@pytest.fixture
def rows(tmp_path):
    dataset = DatasetService(
        adapter=DatasetSecondaryAdapterDuckLake(
            catalog=f"sqlite:{tmp_path / 'catalog.sqlite'}",
            data_path=str(tmp_path / "data") + "/",
        )
    )
    ensure_datasets(dataset)
    live = DatasetRowStore(dataset)
    claim = {
        "source": "relation",
        "model_id": "m",
        "subject_text": "time alone",
        "direction": "increases",
        "target_text": "loneliness",
    }
    live.write_rows(
        "claims",
        [
            {
                **claim,
                "claim_id": "a",
                "source_id": "r1",
                "paper_id": "pA",
                "chunk_id": "cA",
                "extraction_id": "eA",
                "quote": "more lonely",
            },
            {
                **claim,
                "claim_id": "b",
                "source_id": "r2",
                "paper_id": "pB",
                "chunk_id": "cB",
                "extraction_id": "eB",
                "quote": "less lonely",
                "direction": "decreases",
            },
            # A conditional statement: read from ``claims``, with its sentence.
            {
                **claim,
                "claim_id": "c",
                "source": "conditional",
                "source_id": "item-c",
                "kind": "conditional",
                "statement": "If time alone, then loneliness.",
                "direction": "if-then",
                "paper_id": "pB",
                "chunk_id": "cB",
                "extraction_id": "eB",
            },
            # A pass-1 claim of ``claims``: read from ``arguments``.
            {
                **claim,
                "claim_id": "arg-claim",
                "source": "argument",
                "source_id": "arg-1",
                "paper_id": "pA",
                "chunk_id": "cA",
            },
        ],
    )
    live.write_rows(
        "arguments",
        [
            {
                "argument_id": "arg-1",
                "item_id": "item-1",
                "extraction_id": "eA2",
                "chunk_id": "cA",
                "paper_id": "pA",
                "model_id": "m",
                "prompt_id": "arguments",
                "arguer": "this_paper",
                "conclusion": "Solitude helps",
                "quote": "solitude helps",
                "status": "finding",
                "premises": [{"statement": "Rest restores", "quote": "rest"}],
                "suppositions": [],
            }
        ],
    )
    live.write_rows(
        "arguers",
        [
            {
                "claim_id": cid,
                "paper_id": paper,
                "kind": "this_paper",
                "authors": [{"name": "Ana Lee", "author_id": None, "orcid": None}],
            }
            for cid, paper in (("a", "pA"), ("b", "pB"))
        ],
    )
    live.write_rows(
        "pair_judgements",
        [
            _judgement(1),
            _judgement(2, prompt="pair_judgement_old"),
            _judgement(3),
            _judgement(4, link="supports"),
            _judgement(5, status="failed", link=None),
            _judgement(6, prompt=MIXED),
        ],
    )
    live.write_rows(
        "claim_links",
        [
            _link(1),
            _link(2, prompt="pair_judgement_old"),
            _link(3, score=0.5),
            # Its judgement now gives another link.
            _link(4),
            _link(5),
            _link(6, prompt=MIXED),
        ],
    )
    return live


def test_only_the_links_that_show_are_read(rows):
    reader = DatasetArgumentGraphReader(rows)

    links = reader.links([PROMPT], 0.75)

    assert [link["link_id"] for link in links] == ["l1"]
    assert links[0]["match_score"] == 0.9
    both = reader.links([PROMPT, MIXED], 0.75)
    assert [link["link_id"] for link in both] == ["l1", "l6"]
    assert reader.links([], 0.75) == []


def test_claims_skip_the_pass_1_ones_which_come_from_arguments(rows):
    reader = DatasetArgumentGraphReader(rows)

    claims = reader.claims()
    assert [row["claim_id"] for row in claims] == ["a", "b", "c"]
    assert claims[2]["kind"] == "conditional"
    assert claims[2]["statement"] == "If time alone, then loneliness."
    [argument] = reader.arguments()
    assert argument["premises"] == [{"statement": "Rest restores", "quote": "rest"}]
    assert argument["suppositions"] == []
    arguers = {row["claim_id"]: row for row in reader.arguers()}
    assert arguers["a"]["authors"][0]["name"] == "Ana Lee"


def test_the_projection_on_the_datasets_gives_the_paper_level_link(rows):
    store = FakeGraphStore()
    ledger = DatasetProjectionLedger(rows)
    reader = DatasetArgumentGraphReader(rows.at_snapshot(rows.snapshot()))

    report = project_argo(
        reader=reader,
        store=store,
        ledger=ledger,
        prompt_ids=[PROMPT],
        min_match_score=0.75,
    )
    again = project_argo(
        reader=reader,
        store=store,
        ledger=ledger,
        prompt_ids=[PROMPT],
        min_match_score=0.75,
    )

    pa, pb = v.paper_argument_uri("pA"), v.paper_argument_uri("pB")
    inferred = store.triples(str(v.ARGUMENTS_INFERRED_GRAPH))
    assert (pb, v.ARGO.contradicts, pa) in inferred
    assert report.claims == 4 and report.links == 1
    assert len(ledger.projected_keys(TARGET)) == 4
    assert (again.projected, again.changed_inserted, again.inferred_inserted) == (
        0,
        0,
        0,
    )

"""The arguments projection against the real dataset service."""

import json
import re
from types import SimpleNamespace

import pytest
from naas_abi_core.services.dataset.adapters.secondary.DatasetSecondaryAdapterDuckLake import (
    DatasetSecondaryAdapterDuckLake,
)
from naas_abi_core.services.dataset.DatasetService import DatasetService

from phases_v2.datasets.row_store import DatasetRowStore
from phases_v2.datasets.store import ensure_datasets
from phases_v2.projection.adapters.secondary.ArgumentsContractValidator import (
    validate_argument,
)
from phases_v2.projection.arguments import (
    TARGET,
    argument_id,
    argument_row,
    project_arguments,
)
from phases_v2.projection.factory import project_to_arguments
from phases_v2.projection.probabilistic import REJECTED as REJECTED_ERRORS

OWN = {
    "arguer": "this_paper",
    "citation": "",
    "conclusion": "Time alone has no effect on loneliness in adults.",
    "quote": "In our sample, time alone had no effect on loneliness (r = .02).",
    "status": "finding",
    "premises": [
        {"statement": "No correlation in 300 adults.", "quote": "(r = .02)"},
    ],
    "suppositions": [],
    "subject": "spending time alone",
    "direction": "no-effect",
    "target": "experiencing loneliness",
    "opposes": [
        {
            "claim": "Being alone induces loneliness.",
            "link": "contradicts",
            "quote": "Being alone can of course induce loneliness[27][,][28]",
        }
    ],
}
CITED = {
    "arguer": "cited",
    "citation": "[27][,][28]",
    "conclusion": "Being alone induces loneliness.",
    "quote": "Being alone can of course induce loneliness[27][,][28]",
    "status": "finding",
    "premises": [],
    "suppositions": [],
    "subject": "spending time alone",
    "direction": "increases",
    "target": "experiencing loneliness",
    "opposes": [],
}
HYPOTHESIS = {
    **OWN,
    "arguer": "unattributed",
    "status": "hypothesis",
    "subject": "",
    "direction": "",
    "target": "",
    "opposes": [],
    "suppositions": ["Solitude is chosen."],
}
# What the row contract rejects: a cited claim with no citation.
REJECTED = {**CITED, "citation": ""}
# A subject with no direction names a topic: the row keeps no effect.
TOPIC = {**OWN, "direction": "", "citation": "(Smith et al., 2010)"}


@pytest.fixture
def corpus(tmp_path):
    dataset = DatasetService(
        adapter=DatasetSecondaryAdapterDuckLake(
            catalog=f"sqlite:{tmp_path / 'catalog.sqlite'}",
            data_path=str(tmp_path / "data") + "/",
        )
    )
    ensure_datasets(dataset)
    rows = DatasetRowStore(dataset)
    rows.write_rows(
        "prompts",
        [
            {"prompt_id": "args", "name": "arguments", "output_key": "arguments"},
            {"prompt_id": "rel", "name": "relations", "output_key": "relations"},
        ],
    )
    # (item, extraction status, prompt, text)
    items = [
        ("i0", "succeeded", "args", json.dumps(OWN)),
        ("i1", "succeeded", "args", json.dumps(CITED)),
        ("i2", "succeeded", "args", json.dumps(HYPOTHESIS)),
        ("i3", "succeeded", "args", json.dumps(REJECTED)),
        ("i4", "failed", "args", json.dumps(OWN)),
        ("i5", "succeeded", "rel", json.dumps(OWN)),
        ("i6", "succeeded", "args", json.dumps(TOPIC)),
    ]
    rows.write_rows(
        "extractions",
        [
            {"extraction_id": f"e{item}", "model_id": "model", "status": status}
            for item, status, _, _ in items
        ],
    )
    rows.write_rows(
        "extracted_items",
        [
            {
                "item_id": item,
                "extraction_id": f"e{item}",
                "chunk_id": "c",
                "paper_id": "p",
                "prompt_id": prompt,
                "text": text,
            }
            for item, _, prompt, text in items
        ],
    )
    return SimpleNamespace(services=SimpleNamespace(dataset=dataset)), rows


def test_valid_items_project_once_with_their_provenance(corpus):
    engine, rows = corpus

    dry = project_to_arguments(engine, dry_run=True)
    assert (dry.examined, dry.projected, dry.invalid) == (5, 4, 1)
    assert rows.query("SELECT count(*) AS n FROM arguments")[0]["n"] == 0

    report = project_arguments(
        rows.at_snapshot(rows.snapshot()), rows, validate_argument, batch_size=2
    )
    assert (report.examined, report.projected, report.invalid) == (5, 4, 1)

    found = {r["item_id"]: r for r in rows.query("SELECT * FROM arguments")}
    assert set(found) == {"i0", "i1", "i2", "i6"}
    own, cited, hypothesis = found["i0"], found["i1"], found["i2"]
    assert own["argument_id"] == argument_id("i0")
    assert (own["extraction_id"], own["chunk_id"], own["paper_id"]) == ("ei0", "c", "p")
    assert (own["prompt_id"], own["model_id"]) == ("args", "model")
    assert (own["arguer"], own["citation"], own["status"]) == (
        "this_paper",
        None,
        "finding",
    )
    assert (own["subject"], own["direction"], own["target"]) == (
        "spending time alone",
        "no-effect",
        "experiencing loneliness",
    )
    assert _json(own["premises"]) == OWN["premises"]
    assert _json(own["opposes"]) == OWN["opposes"]
    assert _json(own["suppositions"]) == []
    # A claim the chunk only reports keeps its citation as written.
    assert (cited["arguer"], cited["citation"]) == ("cited", "[27][,][28]")
    # An empty effect is stored as absent.
    assert (hypothesis["subject"], hypothesis["direction"]) == (None, None)
    assert _json(hypothesis["suppositions"]) == ["Solitude is chosen."]
    # A claim of this paper keeps the source it names; a topic is no effect.
    topic = found["i6"]
    assert (topic["arguer"], topic["citation"]) == (
        "this_paper",
        "(Smith et al., 2010)",
    )
    assert (topic["subject"], topic["direction"], topic["target"]) == (None, None, None)
    ledger = rows.query(f"SELECT key FROM projections WHERE target = '{TARGET}'")
    assert {r["key"] for r in ledger} == {"i0", "i1", "i2", "i6"}


def test_a_rerun_writes_nothing_and_a_rejected_item_stays_outstanding(corpus):
    engine, rows = corpus
    project_to_arguments(engine)
    snapshot = rows.snapshot()

    rerun = project_to_arguments(engine)

    assert (rerun.examined, rerun.projected, rerun.invalid) == (1, 0, 1)
    assert "citation is required" in rerun.errors["i3"]
    assert rows.snapshot() == snapshot
    assert rows.query("SELECT count(*) AS n FROM arguments")[0]["n"] == 4


def test_a_scoped_run_reads_only_its_papers(corpus):
    engine, rows = corpus

    assert project_to_arguments(engine, paper_ids=[]).examined == 0
    assert project_to_arguments(engine, paper_ids=["other"]).examined == 0
    assert project_to_arguments(engine, paper_ids=["p"]).projected == 4


def test_retry_after_ledger_failure_does_not_duplicate_arguments(corpus):
    engine, rows = corpus

    class FailingLedger:
        def write_rows(self, name, values):
            if name == "projections":
                raise RuntimeError("ledger failure")
            rows.write_rows(name, values)

    with pytest.raises(RuntimeError, match="ledger failure"):
        project_arguments(
            rows.at_snapshot(rows.snapshot()), FailingLedger(), validate_argument
        )

    assert project_to_arguments(engine).projected == 4
    assert rows.query("SELECT count(*) AS n FROM arguments")[0]["n"] == 4


def _item(payload) -> dict:
    return {
        "item_id": "i",
        "extraction_id": "e",
        "chunk_id": "c",
        "paper_id": "p",
        "prompt_id": "args",
        "model_id": "model",
        "text": payload if isinstance(payload, str) else json.dumps(payload),
    }


@pytest.mark.parametrize(
    "payload, reason",
    [
        ("not json", "Expecting value"),
        ([OWN], "not an object"),
        ({**OWN, "speaker": "x"}, "Unexpected field(s) speaker"),
        ({**OWN, "premises": "none"}, "premises is not a list"),
        ({**OWN, "arguer": "model"}, "arguer"),
        ({**OWN, "arguer": "cited"}, "citation is required"),
        ({**OWN, "direction": "lowers"}, "direction"),
        ({**OWN, "conclusion": ""}, "conclusion"),
        (
            {**OWN, "opposes": [{"claim": "x", "link": "supports", "quote": "q"}]},
            "link",
        ),
        ({**OWN, "premises": [{"statement": "x"}]}, "quote"),
    ],
)
def test_the_row_contract_rejects_what_it_cannot_store(payload, reason):
    with pytest.raises(REJECTED_ERRORS, match=re.escape(reason)):
        argument_row(_item(payload), validate_argument)


def test_the_row_contract_requires_every_source_id():
    with pytest.raises(ValueError, match="model_id"):
        argument_row({**_item(OWN), "model_id": ""}, validate_argument)


def _json(value):
    return json.loads(value) if isinstance(value, str) else value

"""The stage against the real dataset service (DuckLake in a temporary folder)."""

import pytest
from naas_abi_core.services.dataset.adapters.secondary.DatasetSecondaryAdapterDuckLake import (
    DatasetSecondaryAdapterDuckLake,
)
from naas_abi_core.services.dataset.DatasetService import DatasetService

from phases_v2.datasets.row_store import DatasetRowStore
from phases_v2.datasets.store import ensure_datasets
from phases_v2.disagreements.adapters.secondary.DatasetClaimStore import (
    DatasetClaimStore,
)
from phases_v2.disagreements.domain import (
    CandidateRule,
    claims_target,
    find_claim_pairs,
)
from phases_v2.disagreements.domain_test import KNOWN_CASE, OTHER_MODEL, relation
from phases_v2.disagreements.fakes import FakeEndIndex, TableEmbedder
from phases_v2.disagreements.interfaces import VECTOR_CLAIM_ENDS
from phases_v2.models.catalog import DECLARED_MODELS

MODEL = DECLARED_MODELS[0].model_id


def relation_row(values: dict) -> dict:
    return {**values, "item_id": f"i-{values['relation_id']}", "relation_index": 0}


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
    live.write_rows(
        "probabilistic_relations",
        [
            relation_row(r)
            for r in [
                *KNOWN_CASE,
                relation("o1", "p9", "solitude", "loneliness", model=OTHER_MODEL),
            ]
        ],
    )
    return live


def run(live, index, embedder, **options):
    return find_claim_pairs(
        DatasetClaimStore(live, live.at_snapshot(live.snapshot())),
        index,
        embedder,
        lambda texts: sum(len(t.split()) for t in texts),
        model_id=MODEL,
        usd_per_million=0.13,
        **{"rule": CandidateRule(sources=("relation",)), **options},
    )


def test_a_run_writes_claims_ends_pairs_and_ledger_and_a_second_writes_nothing(rows):
    index, embedder = FakeEndIndex(), TableEmbedder()
    report = run(rows, index, embedder)
    assert (report.claims_written, report.ends_written, report.embedded) == (7, 2, 2)
    assert report.pairs_written == 18
    count = lambda sql: rows.query(sql)[0]["n"]  # noqa: E731
    assert count("SELECT count(*) AS n FROM claims") == 7
    assert count("SELECT count(DISTINCT claim_id) AS n FROM claims") == 7
    assert count("SELECT count(*) AS n FROM claim_ends") == 2
    assert count("SELECT count(*) AS n FROM claim_pairs") == 18
    assert (
        count("SELECT count(*) AS n FROM claim_pairs WHERE claim_a_id >= claim_b_id")
        == 0
    )
    assert (
        count("SELECT count(*) AS n FROM claim_pairs WHERE paper_a_id = paper_b_id")
        == 0
    )
    assert (
        count(
            f"SELECT count(*) AS n FROM projections WHERE target = '{claims_target()}'"
        )
        == 7
    )
    assert (
        count(
            f"SELECT count(*) AS n FROM projections WHERE target = '{VECTOR_CLAIM_ENDS}'"
        )
        == 2
    )
    [claim] = rows.query("SELECT * FROM claims WHERE source_id = 'k1'")
    assert (
        claim["quote"] == "quote k1" and claim["subject_text"] == "spending time alone"
    )
    assert claim["direction"] == claim["normalized_direction"] == "decreases"

    before, calls = rows.snapshot(), embedder.calls
    second = run(rows, index, embedder)
    assert rows.snapshot() == before, "a second run must write no rows"
    assert embedder.calls == calls
    assert second.candidates == 18 and second.pairs_written == 0


def test_a_dry_run_writes_no_rows(rows):
    before = rows.snapshot()
    report = run(rows, FakeEndIndex(), TableEmbedder(), dry_run=True)
    assert report.claims_new == 7 and report.claims_written == 0
    assert report.estimate.to_embed == 2
    assert rows.snapshot() == before


def test_relations_are_read_by_model_and_scope_and_a_hostile_id_matches_nothing(rows):
    store = DatasetClaimStore(rows)

    def read(papers):
        return store.outstanding("relation", MODEL, None, "t", papers, "", 100)

    assert len(read(None)) == 7
    assert [r["relation_id"] for r in read(["5155662e56"])] == ["k1"]
    assert read([]) == []
    assert read(["x' OR '1'='1"]) == []
    assert [
        r["relation_id"]
        for r in store.outstanding("relation", MODEL, None, "t", None, "k5", 100)
    ] == [
        "k6",
        "k7",
    ]
    assert [
        r["relation_id"]
        for r in store.outstanding("relation", OTHER_MODEL, None, "t", None, "", 100)
    ] == ["o1"]


def test_ends_texts_and_pairs_round_trip(rows):
    store = DatasetClaimStore(rows)
    store.write_ends([{"end_id": "e1", "text": "loneliness"}])
    assert store.known_ends(["e1", "e2"]) == {"e1"}
    assert store.end_texts(["e1", "e2"]) == {"e1": "loneliness"}
    store.record_embedded(["e1"])
    assert store.embedded_ends() == {"e1"}
    store.write_pairs([{"pair_id": "p", "rule_id": "r", "score": 0.9}])
    store.write_pairs([{"pair_id": "p", "rule_id": "r", "score": 0.9}])
    assert store.known_pairs("r") == {"p"} and store.known_pairs("other") == set()
    assert rows.query("SELECT count(*) AS n FROM claim_pairs")[0]["n"] == 1


def _write_sources(live):
    from phases_v2.disagreements.domain_test import (
        ARGUMENTS_PROMPT,
        CONDITIONAL_PROMPT,
        argument,
        conditional,
    )

    live.write_rows(
        "arguments",
        [
            {**argument("a1", "p2", "Time alone increases loneliness.",
                        "spending time alone", "increases", "loneliness"),
             "item_id": "ai1", "arguer": "this_paper", "status": "finding"},
            {**argument("a2", "p2", "Solitude can be restorative."),
             "item_id": "ai2", "arguer": "cited", "status": "finding"},
            {**argument("a3", "p3", "Solitude can be restorative.",
                        prompt="arguments_old"),
             "item_id": "ai3", "arguer": "this_paper", "status": "finding"},
        ],
    )  # fmt: skip
    items = [
        conditional("i1", "p3", "If spending time alone, then loneliness."),
        conditional("i2", "p4", "If spending time alone, then loneliness."),
        conditional("i3", "p5", "If time alone, then loneliness.", model=OTHER_MODEL),
        conditional("i4", "p6", "If being alone, then loneliness.",
                    prompt="conditional_statement_old"),
    ]  # fmt: skip
    live.write_rows(
        "extracted_items",
        [
            {key: item[key] for key in ("item_id", "extraction_id", "chunk_id",
                                        "paper_id", "prompt_id", "text")} | {"seq": 0}
            for item in items
        ],
    )  # fmt: skip
    live.write_rows(
        "extractions",
        [
            {
                "extraction_id": item["extraction_id"],
                "chunk_id": item["chunk_id"],
                "model_id": item["model_id"],
                "prompt_id": item["prompt_id"],
                # The extraction of i2 failed since: its item is not read.
                "status": "failed" if item["item_id"] == "i2" else "succeeded",
            }
            for item in items
        ],
    )
    return ARGUMENTS_PROMPT, CONDITIONAL_PROMPT


def test_arguments_and_conditionals_are_read_by_model_prompt_and_status(rows):
    arguments_prompt, conditional_prompt = _write_sources(rows)
    store = DatasetClaimStore(rows)

    def read(source, prompt, model=MODEL, after=""):
        key = {"argument": "argument_id", "conditional": "item_id"}[source]
        return [
            r[key]
            for r in store.outstanding(source, model, prompt, "t", None, after, 100)
        ]

    assert read("argument", arguments_prompt) == ["a1", "a2"]
    assert read("argument", arguments_prompt, after="a1") == ["a2"]
    assert read("argument", None) == ["a1", "a2", "a3"]
    assert read("conditional", conditional_prompt) == ["i1"]
    assert read("conditional", conditional_prompt, model=OTHER_MODEL) == ["i3"]
    [item] = store.outstanding(
        "conditional", MODEL, conditional_prompt, "t", None, "", 9
    )
    assert item["model_id"] == MODEL and item["text"].startswith("If spending")


def test_every_source_is_written_and_read_back_by_its_prompt(rows):
    prompts = dict(zip(("argument", "conditional"), _write_sources(rows)))
    index, embedder = FakeEndIndex(), TableEmbedder(dimension=32)
    report = run(rows, index, embedder, rule=CandidateRule(), prompts=prompts)
    assert report.claims_new_by_source == {
        "relation": 7,
        "argument": 2,
        "conditional": 1,
    }
    kinds = {
        r["source_id"]: (r["source"], r["kind"], r["statement"])
        for r in rows.query("SELECT source_id, source, kind, statement FROM claims")
    }
    assert kinds["k1"] == ("relation", "effect", None)
    assert kinds["a1"] == ("argument", "effect", "Time alone increases loneliness.")
    assert kinds["a2"] == ("argument", "statement", "Solitude can be restorative.")
    assert kinds["i1"][:2] == ("conditional", "conditional")
    store = DatasetClaimStore(rows)
    assert len(store.claims(MODEL, None, {"relation": None})) == 7
    assert len(store.claims(MODEL, None, {"argument": prompts["argument"]})) == 2
    assert store.claims(MODEL, None, {"argument": "arguments_old"}) == []
    assert store.claims(MODEL, None, {}) == []
    # The relation claims pair with the argument and the conditional.
    sources = {
        frozenset((a["source"], b["source"]))
        for p in rows.query("SELECT claim_a_id, claim_b_id FROM claim_pairs")
        for a in rows.query(f"SELECT source FROM claims WHERE claim_id = '{p['claim_a_id']}'")
        for b in rows.query(f"SELECT source FROM claims WHERE claim_id = '{p['claim_b_id']}'")
    }  # fmt: skip
    assert frozenset(("relation", "argument")) in sources
    assert frozenset(("relation", "conditional")) in sources

    before, calls = rows.snapshot(), embedder.calls
    second = run(rows, index, embedder, rule=CandidateRule(), prompts=prompts)
    assert rows.snapshot() == before, "a second run must write no rows"
    assert embedder.calls == calls and second.pairs_written == 0

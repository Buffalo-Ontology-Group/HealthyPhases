"""The pair judgements against the real dataset service (DuckLake in a
temporary folder): the outstanding query, the writes, the wired stage and the
re-check of stored answers."""

import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from naas_abi_core.services.dataset.adapters.secondary.DatasetSecondaryAdapterDuckLake import (
    DatasetSecondaryAdapterDuckLake,
)
from naas_abi_core.services.dataset.DatasetService import DatasetService

from phases_v2.datasets.row_store import DatasetRowStore
from phases_v2.datasets.store import ensure_datasets
from phases_v2.disagreements.adapters.secondary.DatasetJudgementStore import (
    DatasetJudgementStore,
)
from phases_v2.disagreements.adapters.secondary.pair_judgement_schema import (
    TOOL_NAME,
    pair_judgement_schema,
)
from phases_v2.disagreements.domain import CandidateRule
from phases_v2.disagreements.fakes import ScriptedPairModel
from phases_v2.disagreements.judgement_factory import judge
from phases_v2.extraction.adapters.secondary.LangchainExtractionModel import (
    LangchainExtractionModel,
    NotAToolCallMessage,
)
from phases_v2.identity import judgement_id, link_id
from phases_v2.migrations.recheck_pair_judgements import (
    ACCEPTED,
    LINK_UNCHANGED,
    NO_ANSWER,
    NOT_A_MESSAGE,
    UNCHANGED,
    recheck,
)
from phases_v2.prompts.domain import PAIR_JUDGEMENT_OUTPUT_KEY
from phases_v2.prompts.pair import pair_prompt

MODEL = "openai/gpt-4.1-mini"
RULE = CandidateRule().rule_id
OTHER_RULE = "claim_pairs_1_other"
PROMPT = pair_prompt()
LINK = {
    "reason": "Opposite directions for the same ends.",
    "subject_match": "same",
    "target_match": "same",
    "link": "contradicts",
    "direction": "both",
    "arguer_a": "this_paper",
    "arguer_b": "cited",
}


def claim(key: str, paper: str, direction: str = "increases") -> dict:
    return {
        "claim_id": key,
        "source": "relation",
        "source_id": f"r-{key}",
        "paper_id": paper,
        "chunk_id": f"chunk-{key}",
        "extraction_id": f"extraction-{key}",
        "model_id": MODEL,
        "prompt_id": "probabilistic_processes_x",
        "subject_text": "spending time alone",
        "participant_text": "person",
        "target_text": "experiencing loneliness",
        "direction": direction,
        "subject_end_id": "e1",
        "target_end_id": "e2",
        "normalized_direction": direction,
        "quote": f"Quote of {key}.",
        "normalizer_id": "n",
    }


def candidate(a: str, b: str, pa: str, pb: str, rule: str = RULE) -> dict:
    return {
        "pair_id": f"{rule}-{a}-{b}",
        "rule_id": rule,
        "model_id": MODEL,
        "claim_a_id": a,
        "claim_b_id": b,
        "paper_a_id": pa,
        "paper_b_id": pb,
        "subject_similarity": 1.0,
        "target_similarity": 0.8,
        "score": 0.8,
        "k": 10,
        "subject_threshold": 0.75,
        "target_threshold": 0.75,
        "normalizer_id": "n",
        "embedding_model": "text-embedding-3-large",
        "found_at": None,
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
    live.write_rows(
        "papers",
        [
            {"paper_id": "p1", "file_name": "alone.pdf", "content_sha256": "h1"},
            {"paper_id": "p2", "file_name": "", "content_sha256": "h2"},
        ],
    )
    live.write_rows(
        "claims",
        [
            claim("c1", "p1"),
            claim("c2", "p2", "decreases"),
            claim("c3", "p3"),
        ],
    )
    live.write_rows(
        "claim_pairs",
        [
            candidate("c1", "c2", "p1", "p2"),
            candidate("c1", "c3", "p1", "p3"),
            candidate("c1", "c2", "p1", "p2", OTHER_RULE),
        ],
    )
    return live


def test_outstanding_pairs_carry_both_claims_and_their_papers(rows):
    store = DatasetJudgementStore(rows)
    found = store.outstanding_pairs(RULE, MODEL, PROMPT.prompt_id, None, None)
    assert [p["pair_id"] for p in found] == [f"{RULE}-c1-c2", f"{RULE}-c1-c3"]
    first = found[0]
    assert first["score"] == 0.8
    assert first["a_paper"] == "alone.pdf"
    # No title and no file name: the paper id.
    assert first["b_paper"] == "p2"
    assert first["b_direction"] == "decreases"
    assert first["a_quote"] == "Quote of c1."
    assert first["b_chunk_id"] == "chunk-c2"
    assert store.count_pairs(RULE, MODEL, None) == 2
    assert store.count_pairs(RULE, MODEL, ["p1", "p2"]) == 1
    assert store.count_pairs(RULE, MODEL, []) == 0
    assert store.outstanding_pairs(RULE, MODEL, PROMPT.prompt_id, None, 1) == found[:1]
    assert store.outstanding_pairs(RULE, "openai/gpt-5-mini", "x", None, None) == []


def test_a_succeeded_judgement_ends_the_work_under_every_rule(rows):
    store = DatasetJudgementStore(rows)
    key = judgement_id("c1", "c2", MODEL, PROMPT.prompt_id)
    base = {
        "judgement_id": key,
        "claim_a_id": "c1",
        "claim_b_id": "c2",
        "model_id": MODEL,
        "prompt_id": PROMPT.prompt_id,
    }
    store.write_batch([base | {"status": "failed"}], [])
    assert len(store.outstanding_pairs(RULE, MODEL, PROMPT.prompt_id, None, None)) == 2
    store.write_batch([base | {"status": "succeeded"}], [])
    assert [
        p["pair_id"]
        for p in store.outstanding_pairs(RULE, MODEL, PROMPT.prompt_id, None, None)
    ] == [f"{RULE}-c1-c3"]
    assert (
        store.outstanding_pairs(OTHER_RULE, MODEL, PROMPT.prompt_id, None, None) == []
    )
    assert len(store.outstanding_pairs(RULE, MODEL, "other_prompt", None, None)) == 2
    assert len(rows.query("SELECT * FROM pair_judgements")) == 1


def test_the_pair_prompt_is_stored_with_its_text_and_output_key(rows):
    store = DatasetJudgementStore(rows)
    assert not store.is_registered(PROMPT.prompt_id)
    store.register_prompt(PROMPT)
    assert store.is_registered(PROMPT.prompt_id)
    [row] = rows.query("SELECT name, template, output_key, owner_id FROM prompts")
    assert row == {
        "name": "pair_judgement",
        "template": PROMPT.template,
        "output_key": PAIR_JUDGEMENT_OUTPUT_KEY,
        "owner_id": None,
    }


def engine_for(live):
    return SimpleNamespace(services=SimpleNamespace(dataset=live._dataset))


def test_the_wired_stage_judges_once_and_a_second_run_writes_nothing(rows):
    model = ScriptedPairModel(lambda _p, _n: json.dumps(LINK))
    messages = []
    report = judge(
        engine_for(rows),
        model_id=MODEL,
        model=model,
        count_tokens=lambda texts: 100 * len(texts),
        log=messages.append,
    )
    assert report.rule_id == RULE
    assert model.calls == 2 and report.succeeded == 2
    assert messages[0].startswith("Pair judgement estimate: 2 calls")
    links = rows.query("SELECT * FROM claim_links ORDER BY claim_b_id")
    assert [link["argo_name"] for link in links] == ["contradicts", "contradicts"]
    first = links[0]
    key = judgement_id("c1", "c2", MODEL, PROMPT.prompt_id)
    assert first["link_id"] == link_id(key)
    assert (first["paper_a_id"], first["paper_b_id"]) == ("p1", "p2")
    assert (first["chunk_a_id"], first["chunk_b_id"]) == ("chunk-c1", "chunk-c2")
    assert first["prompt_id"] == PROMPT.prompt_id and first["model_id"] == MODEL
    judged = rows.query("SELECT status, link, response FROM pair_judgements")
    assert {j["status"] for j in judged} == {"succeeded"}

    snapshot = rows.snapshot()
    again = ScriptedPairModel(lambda _p, _n: json.dumps(LINK))
    report = judge(
        engine_for(rows),
        model_id=MODEL,
        model=again,
        count_tokens=lambda texts: 100 * len(texts),
    )
    assert again.calls == 0 and report.judgements_written == 0
    assert rows.snapshot() == snapshot


def test_a_dry_run_needs_no_model(rows):
    report = judge(
        engine_for(rows),
        model_id=MODEL,
        dry_run=True,
        count_tokens=lambda texts: 100 * len(texts),
    )
    assert report.outstanding == 2 and report.estimate.calls == 2
    # The tool is counted in the estimate.
    assert report.estimate.input_tokens == 2 * (100 + 100 + 20)
    assert rows.query("SELECT * FROM pair_judgements") == []


def _ai(args) -> str:
    return AIMessage(
        content="", tool_calls=[{"name": TOOL_NAME, "args": args, "id": "c"}]
    ).model_dump_json()


def _failed(a: str, b: str, raw, error: str) -> dict:
    return {
        "judgement_id": judgement_id(a, b, MODEL, PROMPT.prompt_id),
        "claim_a_id": a,
        "claim_b_id": b,
        "model_id": MODEL,
        "prompt_id": PROMPT.prompt_id,
        "pair_id": f"{RULE}-{a}-{b}",
        "rule_id": RULE,
        "match_score": 0.8,
        "paper_a_id": "p1",
        "paper_b_id": "p2",
        "run_id": "run-1",
        "status": "failed",
        "raw_response": raw,
        "error": error,
    }


def _reader(raw: str) -> str:
    return LangchainExtractionModel.reread(
        raw, PAIR_JUDGEMENT_OUTPUT_KEY, pair_judgement_schema()
    )


def test_the_recheck_reads_stored_answers_again_with_no_call(rows):
    store = DatasetJudgementStore(rows)
    still_bad = LINK | {"target_match": "different"}
    rows.write_rows(
        "pair_judgements",
        [
            # Rejected by an earlier contract; passes now.
            _failed("c1", "c2", _ai(LINK), "invalid PairJudgementOutput: old rule"),
            _failed(
                "c1",
                "c3",
                _ai(still_bad),
                "invalid PairJudgementOutput: answer: a link other than none "
                "needs subjects and targets that are not different "
                "(pair_judgement.link_with_different_end)",
            ),
            _failed("c2", "c3", None, "provider failure: 503"),
            _failed("c0", "c3", "not a message", "response was not JSON"),
        ],
    )
    dry = recheck(store, _reader, dry_run=True, not_a_message=NotAToolCallMessage)
    assert dry.outcomes[ACCEPTED] == 1 and dry.judgements_written == 0
    report = recheck(store, _reader, not_a_message=NotAToolCallMessage)
    assert report.outcomes == {
        ACCEPTED: 1,
        UNCHANGED: 1,
        NO_ANSWER: 1,
        NOT_A_MESSAGE: 1,
    }
    assert report.links == {"contradicts": 1}
    [accepted] = rows.query("SELECT * FROM pair_judgements WHERE status = 'succeeded'")
    assert accepted["claim_b_id"] == "c2" and accepted["error"] is None
    assert accepted["run_id"] == "run-1" and accepted["link"] == "contradicts"
    [link] = rows.query("SELECT * FROM claim_links")
    assert link["judgement_id"] == accepted["judgement_id"]
    assert link["quote_b"] == "Quote of c2."

    snapshot = rows.snapshot()
    again = recheck(store, _reader, not_a_message=NotAToolCallMessage)
    assert again.judgements_written == 0 and again.links_written == 0
    assert rows.snapshot() == snapshot

    # The links can be made again from the stored answers alone: an
    # unchanged link is not written again.
    rebuilt = recheck(store, _reader, links=True)
    assert rebuilt.links_written == 0 and rebuilt.outcomes == {LINK_UNCHANGED: 1}
    assert json.loads(accepted["raw_response"]) == LINK
    # A link whose rules changed (here: a row that differs) is written once.
    rows.write_rows("claim_links", [{**link, "argo_name": "supports"}])
    rebuilt = recheck(store, _reader, links=True)
    assert rebuilt.links_written == 1
    [link] = rows.query("SELECT argo_name FROM claim_links")
    assert link["argo_name"] == "contradicts"
    snapshot = rows.snapshot()
    assert recheck(store, _reader, links=True).links_written == 0
    assert rows.snapshot() == snapshot


def test_judgements_are_written_before_their_links_and_a_missing_link_is_found(rows):
    from datetime import UTC, datetime

    from phases_v2.disagreements.judgement import link_row

    store = DatasetJudgementStore(rows)
    judged = _failed("c1", "c2", json.dumps(LINK), None) | {"status": "succeeded"}
    judged |= {key: LINK[key] for key in LINK}
    # As if the run stopped between the two writes of the batch.
    store.write_batch([judged], [])
    [missing] = store.judgements_without_link(MODEL, PROMPT.prompt_id)
    assert missing["judgement_id"] == judged["judgement_id"]
    assert (missing["a_quote"], missing["b_chunk_id"]) == ("Quote of c1.", "chunk-c2")
    assert store.judgements_without_link(MODEL, "other_prompt") == []
    store.write_links([link_row(missing, missing, datetime.now(UTC))])
    assert store.judgements_without_link(MODEL, PROMPT.prompt_id) == []
    [link] = rows.query("SELECT judgement_id, argo_name FROM claim_links")
    assert link == {"judgement_id": judged["judgement_id"], "argo_name": "contradicts"}


def test_each_class_of_pairs_reads_its_own_pairs(rows):
    from phases_v2.prompts.pair import mixed_pair_prompt

    rows.write_rows(
        "claims",
        [
            claim("c4", "p4") | {"kind": "statement", "statement": "Solitude helps.",
                                 "source": "argument", "target_text": None,
                                 "direction": None},
            claim("c5", "p5") | {"kind": "effect", "source": "argument"},
        ],
    )  # fmt: skip
    rows.write_rows(
        "claim_pairs",
        [candidate("c1", "c4", "p1", "p4"), candidate("c1", "c5", "p1", "p5")],
    )
    store = DatasetJudgementStore(rows)
    prompt = mixed_pair_prompt()
    effects = store.outstanding_pairs(RULE, MODEL, PROMPT.prompt_id, None, None)
    # c1 has no kind (written before the column): an effect.
    assert {p["claim_b_id"] for p in effects} == {"c2", "c3", "c5"}
    assert {p["a_kind"] for p in effects} == {"effect"}
    [mixed] = store.outstanding_pairs(
        RULE, MODEL, prompt.prompt_id, None, None, prompt.pairs
    )
    assert (mixed["claim_b_id"], mixed["b_kind"], mixed["b_source"]) == (
        "c4",
        "statement",
        "argument",
    )
    assert mixed["b_statement"] == "Solitude helps."
    assert store.count_pairs(RULE, MODEL, None) == 3
    assert store.count_pairs(RULE, MODEL, None, "mixed") == 1
    with pytest.raises(ValueError, match="class of pairs"):
        store.count_pairs(RULE, MODEL, None, "other")


def test_judge_all_estimates_every_prompt_then_runs_each_under_one_cap(rows):
    from phases_v2.disagreements.interfaces import CostCapExceeded
    from phases_v2.disagreements.judgement_factory import judge_all

    rows.write_rows(
        "claims",
        [claim("c4", "p4") | {"kind": "conditional", "direction": "if-then"}],
    )
    rows.write_rows("claim_pairs", [candidate("c1", "c4", "p1", "p4")])
    engine = SimpleNamespace(services=SimpleNamespace(dataset=rows._dataset))
    model = ScriptedPairModel(lambda prompt, n: json.dumps(LINK))
    common = dict(
        model_id=MODEL, model=model, count_tokens=lambda texts: 1000 * len(texts),
        log=lambda _m: None, workers=1,
    )  # fmt: skip
    estimates = judge_all(engine, estimate_only=True, **common)
    assert [r.estimate.calls for r in estimates] == [2, 1]
    with pytest.raises(CostCapExceeded, match="every pair prompt"):
        judge_all(engine, max_usd=estimates[0].estimate.usd, **common)
    assert model.calls == 0
    reports = judge_all(engine, **common)
    assert [r.succeeded for r in reports] == [2, 1]
    assert model.calls == 3
    again = judge_all(engine, **common)
    assert [r.estimate.calls for r in again] == [0, 0] and model.calls == 3
    only = judge_all(engine, pairs="mixed", estimate_only=True, **common)
    assert [r.prompt_id for r in only] == [reports[1].prompt_id]


def test_judge_all_stops_a_later_prompt_with_a_report_when_the_cap_left_is_short(
    rows,
):
    """The effect prompt spends more than its estimate (each pair is asked
    again after an invalid answer), so the cap left is below the estimate of
    the mixed prompt: that prompt stops before any call, with a report, and
    the rows of the effect prompt stay written."""
    from phases_v2.disagreements.judgement_factory import judge_all

    rows.write_rows(
        "claims",
        [claim("c4", "p4") | {"kind": "conditional", "direction": "if-then"}],
    )
    rows.write_rows("claim_pairs", [candidate("c1", "c4", "p1", "p4")])
    engine = SimpleNamespace(services=SimpleNamespace(dataset=rows._dataset))
    invalid = json.dumps(LINK | {"link": "maybe"})
    model = ScriptedPairModel(lambda prompt, n: invalid if n <= 2 else json.dumps(LINK))
    common = dict(
        model_id=MODEL, model=model, count_tokens=lambda texts: 1000 * len(texts),
        log=lambda _m: None, workers=1,
    )  # fmt: skip
    estimates = judge_all(engine, estimate_only=True, **common)
    # Room for both estimates, but not for the answers asked again.
    cap = sum(r.estimate.usd for r in estimates) * 1.01

    reports = judge_all(engine, max_usd=cap, **common)

    effect, mixed = reports
    assert effect.succeeded == 2 and effect.usd > estimates[0].estimate.usd
    assert mixed.stopped == "estimate above the cap"
    assert mixed.calls == 0 and mixed.judgements_written == 0
    assert model.calls == 4
    left = judge_all(engine, estimate_only=True, **common)
    assert [r.estimate.calls for r in left] == [0, 1]

"""The pair judgements, with in-memory doubles: units, calls, batches, cost."""

import json

import pytest

from phases_v2.disagreements.fakes import FakeJudgementStore, ScriptedPairModel
from phases_v2.disagreements.interfaces import CostCapExceeded
from phases_v2.disagreements.judgement import (
    ARGO_LINKS,
    OUTPUT_TOKENS_PER_CALL,
    failure_reason,
    judge_claim_pairs,
    parse_judgement,
    units_of,
)
from phases_v2.extraction.domain import RetryPolicy, UnusableResponse
from phases_v2.extraction.interfaces import InvalidAnswer, ModelFailed
from phases_v2.identity import judgement_id, link_id
from phases_v2.models.catalog import UnknownModelError, resolve
from phases_v2.prompts.pair import pair_prompt

MODEL = "openai/gpt-4.1-mini"
RULE = "claim_pairs_1_rule"
OTHER_RULE = "claim_pairs_1_other"
PROMPT = pair_prompt()
NO_WAIT = RetryPolicy(max_attempts=3, base_delay=0.0, max_delay=0.0)


def answer(**changes) -> str:
    values = {
        "reason": "Same subject and target, opposite directions.",
        "subject_match": "same",
        "target_match": "same",
        "link": "contradicts",
        "direction": "both",
        "arguer_a": "this_paper",
        "arguer_b": "cited",
    }
    return json.dumps({**values, **changes})


def pair(n: int, rule: str = RULE, *, a: str | None = None, b: str | None = None):
    claim_a, claim_b = a or f"c{n:03d}a", b or f"c{n:03d}b"
    row = {
        "pair_id": f"{rule}-{n:03d}",
        "rule_id": rule,
        "model_id": MODEL,
        "score": 0.9,
        "claim_a_id": claim_a,
        "claim_b_id": claim_b,
    }
    for side, paper in (("a", f"paper-{n}-a"), ("b", f"paper-{n}-b")):
        row |= {
            f"{side}_paper_id": paper,
            f"{side}_chunk_id": f"chunk-{n}-{side}",
            f"{side}_extraction_id": f"extraction-{n}-{side}",
            f"{side}_subject": f"spending time alone ({side}{n})",
            f"{side}_participant": "person",
            f"{side}_direction": "increases" if side == "a" else "decreases",
            f"{side}_target": "experiencing loneliness",
            f"{side}_quote": f"Quote {side} of pair {n}.",
            f"{side}_paper": f"Paper {side} {n}",
        }
    return row


def run(store, model, **options):
    options = {
        "model_id": MODEL,
        "prompt": PROMPT,
        "rule_id": RULE,
        "retry": NO_WAIT,
        "sleep": lambda _seconds: None,
        "workers": 4,
        **options,
    }
    return judge_claim_pairs(store, model, lambda texts: 1000 * len(texts), **options)


def always(raw: str):
    return ScriptedPairModel(lambda _prompt, _number: raw)


# --------------------------------------------------------------------------
# Units of work
# --------------------------------------------------------------------------


def test_the_same_two_claims_are_one_unit_whatever_rule_found_them():
    units = units_of([pair(1), pair(1, OTHER_RULE), pair(2)], MODEL, PROMPT)
    assert [u.judgement_id for u in units] == [
        judgement_id("c001a", "c001b", MODEL, PROMPT.prompt_id),
        judgement_id("c002a", "c002b", MODEL, PROMPT.prompt_id),
    ]
    assert units[0].pair["rule_id"] == RULE


def test_b_a_is_the_unit_of_a_b_and_is_rendered_the_same_way():
    forward = pair(1)
    assert judgement_id("c001b", "c001a", MODEL, PROMPT.prompt_id) == judgement_id(
        "c001a", "c001b", MODEL, PROMPT.prompt_id
    )
    (unit,) = units_of([forward], MODEL, PROMPT)
    assert unit.rendered.index("(a1)") < unit.rendered.index("(b1)")
    assert "Quote a of pair 1." in unit.rendered and "Paper b 1" in unit.rendered


def test_a_pair_whose_claims_are_not_sorted_is_refused():
    with pytest.raises(ValueError, match="below"):
        units_of([pair(1, a="z", b="a")], MODEL, PROMPT)


# --------------------------------------------------------------------------
# The answer
# --------------------------------------------------------------------------


def test_a_valid_answer_is_parsed_into_its_fields():
    response, fields = parse_judgement(answer())
    assert response["link"] == fields["link"] == "contradicts"
    assert fields["arguer_b"] == "cited"


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        "[]",
        json.dumps({"link": "supports"}),
        answer(link="opposes"),
        answer(reason="  "),
        answer(target_match="different"),
        answer(subject_match="different", link="supports"),
        answer(direction="none"),
    ],
)
def test_an_answer_the_contract_rejects_is_unusable(raw):
    with pytest.raises(UnusableResponse):
        parse_judgement(raw)


def test_no_link_may_go_with_ends_that_differ():
    _, fields = parse_judgement(
        answer(link="none", direction="none", target_match="different")
    )
    assert fields["link"] == "none"


def test_failure_reasons_drop_attempt_counts_and_sizes():
    assert failure_reason(
        "invalid PairJudgementOutput: reason: length 612 exceeds 500 (gave up after 3 attempts)"
    ) == failure_reason("invalid PairJudgementOutput: reason: length 590 exceeds 500")
    assert failure_reason(
        "provider failure: extraction tool call failed: 503"
    ).startswith("provider failure: ")


# --------------------------------------------------------------------------
# Judging and storing
# --------------------------------------------------------------------------


def test_links_trace_to_both_claims_their_chunks_papers_model_and_prompt():
    store = FakeJudgementStore([pair(1), pair(2)])
    report = run(store, always(answer()))
    assert report.succeeded == 2 and report.failed == 0
    assert report.links == {"contradicts": 2}
    key = judgement_id("c001a", "c001b", MODEL, PROMPT.prompt_id)
    judgement = store.judgements[key]
    assert judgement["status"] == "succeeded"
    assert judgement["raw_response"] == answer()
    assert judgement["response"]["link"] == "contradicts"
    assert judgement["run_id"] == report.run_id
    assert judgement["started_at"] <= judgement["completed_at"]
    link = store.links[link_id(key)]
    assert link == {
        **link,
        "judgement_id": key,
        "argo_name": "contradicts",
        "direction": "both",
        "match_method": "embedding_knn",
        "match_score": 0.9,
        "pair_id": f"{RULE}-001",
        "model_id": MODEL,
        "prompt_id": PROMPT.prompt_id,
        "claim_a_id": "c001a",
        "claim_b_id": "c001b",
        "paper_a_id": "paper-1-a",
        "paper_b_id": "paper-1-b",
        "chunk_a_id": "chunk-1-a",
        "chunk_b_id": "chunk-1-b",
        "quote_a": "Quote a of pair 1.",
        "quote_b": "Quote b of pair 1.",
        "arguer_a": "this_paper",
        "arguer_b": "cited",
    }
    assert set(ARGO_LINKS) == {"supports", "contradicts", "undermines"}
    assert PROMPT.prompt_id in store.prompts
    assert report.prompt_registered


def test_a_judgement_with_no_link_gives_no_link_row():
    store = FakeJudgementStore([pair(1)])
    report = run(
        store, always(answer(link="none", direction="none", target_match="different"))
    )
    assert report.links == {"none": 1}
    assert store.links == {} and len(store.judgements) == 1


def test_a_second_run_makes_no_call_and_writes_no_row():
    store = FakeJudgementStore([pair(1), pair(2), pair(3)])
    run(store, always(answer()))
    writes = list(store.writes)
    model = always(answer())
    report = run(store, model)
    assert model.calls == 0
    assert store.writes == writes
    assert report.outstanding == 0 and report.candidates == 3
    assert not report.prompt_registered


def test_pairs_judged_under_another_rule_are_not_judged_again():
    store = FakeJudgementStore([pair(1), pair(2), pair(1, OTHER_RULE)])
    run(store, always(answer()))
    model = always(answer())
    report = run(store, model, rule_id=OTHER_RULE)
    assert model.calls == 0 and report.outstanding == 0


def test_another_model_or_prompt_judges_the_pairs_again():
    store = FakeJudgementStore([pair(1)])
    run(store, always(answer()))
    other = dict(pair(1), model_id="openai/gpt-5-mini")
    store.pairs.append(other)
    model = always(answer())
    run(store, model, model_id="openai/gpt-5-mini")
    assert model.calls == 1
    assert len(store.judgements) == 2


def test_failed_judgements_are_judged_again_by_the_next_run():
    store = FakeJudgementStore([pair(1)])
    run(store, always("not json"), answer_attempts=1)
    (failed,) = store.judgements.values()
    assert failed["status"] == "failed" and failed["raw_response"] == "not json"
    model = always(answer())
    report = run(store, model)
    assert model.calls == 1 and report.succeeded == 1
    (judged,) = store.judgements.values()
    assert judged["status"] == "succeeded" and judged["error"] is None


def test_writes_are_batched_with_links_in_the_same_write():
    store = FakeJudgementStore([pair(n) for n in range(5)])
    report = run(store, always(answer()), batch_size=2, workers=1)
    assert store.writes == [(2, 2), (2, 2), (1, 1)]
    assert report.batches == 3 and report.judgements_written == 5


def test_a_batch_is_written_when_its_time_is_up():
    ticks = iter(range(0, 1000, 6))
    store = FakeJudgementStore([pair(n) for n in range(4)])
    run(
        store,
        always(answer()),
        batch_size=100,
        batch_seconds=10,
        workers=1,
        clock=lambda: next(ticks),
    )
    # The clock moves 6 s at each look: every second judgement is late.
    assert [count for count, _ in store.writes] == [2, 2]


def test_a_crash_between_batches_loses_one_batch_that_the_next_run_sends_again():
    store = FakeJudgementStore([pair(n) for n in range(6)])
    store.fail_on_write = 2
    first = always(answer())
    with pytest.raises(OSError):
        run(store, first, batch_size=2, workers=1)
    assert len(store.judgements) == 2 and len(store.links) == 2
    second = always(answer())
    report = run(store, second, batch_size=2, workers=1)
    assert second.calls == 4
    assert report.succeeded == 4
    assert len(store.judgements) == 6 and len(store.links) == 6


def test_transient_failures_are_retried_with_a_wait():
    waits = []

    def flaky(_prompt, number):
        if number == 1:
            raise ModelFailed("upstream 503", transient=True)
        return answer()

    store = FakeJudgementStore([pair(1)])
    model = ScriptedPairModel(flaky)
    report = run(store, model, sleep=waits.append)
    assert model.calls == 2 and len(waits) == 1
    assert report.succeeded == 1


def test_a_transient_failure_that_lasts_fails_the_judgement_and_is_counted():
    def down(_prompt, _number):
        raise ModelFailed("upstream 503", transient=True)

    store = FakeJudgementStore([pair(1)])
    model = ScriptedPairModel(down)
    report = run(store, model)
    assert model.calls == NO_WAIT.max_attempts
    assert report.failed == 1
    (reason,) = report.failures
    assert reason.startswith("provider failure: ")
    (failed,) = store.judgements.values()
    assert "gave up after 3 attempts" in failed["error"]


def test_an_invalid_answer_is_asked_for_again_then_kept():
    def late(_prompt, number):
        if number < 3:
            raise InvalidAnswer(
                "invalid PairJudgementOutput: link: 'x'", raw_response="{}"
            )
        return answer(link="supports")

    store = FakeJudgementStore([pair(1)])
    model = ScriptedPairModel(late)
    report = run(store, model, answer_attempts=3)
    assert model.calls == 3 and report.links == {"supports": 1}

    def never(_prompt, _number):
        raise InvalidAnswer(
            "invalid PairJudgementOutput: answer: a link other than none needs ...",
            raw_response='{"answer": "kept"}',
        )

    store = FakeJudgementStore([pair(2)])
    model = ScriptedPairModel(never)
    report = run(store, model, answer_attempts=3)
    assert model.calls == 3 and report.failed == 1
    (failed,) = store.judgements.values()
    assert failed["raw_response"] == '{"answer": "kept"}'
    assert failed["link"] is None
    assert store.links == {}


# --------------------------------------------------------------------------
# Estimate and cap
# --------------------------------------------------------------------------


def test_the_estimate_counts_calls_tokens_and_cost_and_makes_no_call():
    store = FakeJudgementStore([pair(n) for n in range(10)])
    model = always(answer())
    report = run(store, model, estimate_only=True)
    price = resolve(MODEL).price
    per_call_input = 1000 + 1000 + 20  # prompt, tool, framing
    assert report.estimate.calls == 10
    assert report.estimate.input_tokens == 10 * per_call_input
    assert report.estimate.output_tokens == 10 * OUTPUT_TOKENS_PER_CALL
    assert report.estimate.usd == pytest.approx(
        price.usd(10 * per_call_input, 10 * OUTPUT_TOKENS_PER_CALL)
    )
    assert model.calls == 0 and store.writes == [] and store.prompts == {}
    assert report.stopped == "estimate only"


def test_a_dry_run_writes_nothing_and_makes_no_call():
    store = FakeJudgementStore([pair(1)])
    model = always(answer())
    report = run(store, model, dry_run=True)
    assert report.dry_run and report.outstanding == 1
    assert model.calls == 0 and store.writes == [] and store.prompts == {}


def test_a_run_above_the_cap_stops_before_any_call():
    store = FakeJudgementStore([pair(n) for n in range(10)])
    model = always(answer())
    with pytest.raises(CostCapExceeded, match="no pair was judged"):
        run(store, model, max_usd=0.001)
    assert model.calls == 0 and store.writes == [] and store.prompts == {}
    report = run(store, model, max_usd=0.001, dry_run=True)
    assert report.stopped == "estimate above the cap"


def test_the_run_starts_no_call_once_the_real_cost_reaches_the_cap():
    store = FakeJudgementStore([pair(n) for n in range(10)])
    # Each call really costs 10 times the estimate.
    model = ScriptedPairModel(
        lambda _p, _n: answer(), input_tokens=21_000, output_tokens=1_500
    )
    estimate = run(store, model, estimate_only=True).estimate
    report = run(store, model, max_usd=estimate.usd * 1.05, workers=1)
    assert model.calls == 1
    assert report.succeeded == 1 and "cost cap" in report.stopped
    assert report.usd == pytest.approx(resolve(MODEL).price.usd(21_000, 1_500))
    assert report.calls == 1 and report.input_tokens == 21_000


def test_the_model_must_be_declared_and_priced(monkeypatch):
    store = FakeJudgementStore([pair(1)])
    with pytest.raises(UnknownModelError):
        run(store, always(answer()), model_id="openai/gpt-0")
    from dataclasses import replace

    from phases_v2.disagreements import judgement

    unpriced = replace(resolve(MODEL), price=None)
    monkeypatch.setattr(judgement, "resolve", lambda _model_id: unpriced)
    with pytest.raises(ValueError, match="no price"):
        run(store, always(answer()))


def test_a_scope_judges_only_pairs_with_both_papers_in_it():
    store = FakeJudgementStore([pair(1), pair(2)])
    model = always(answer())
    report = run(store, model, paper_ids=["paper-1-a", "paper-1-b", "paper-2-a"])
    assert model.calls == 1 and report.candidates == 1
    report = run(store, always(answer()), limit=1)
    assert report.outstanding == 1


# --------------------------------------------------------------------------
# Review round 1
# --------------------------------------------------------------------------


def _links_agree_with_judgements(store) -> None:
    """Every link has a succeeded judgement that gives it, and every
    succeeded judgement with a link has its link."""
    for link in store.links.values():
        judgement = store.judgements[link["judgement_id"]]
        assert judgement["status"] == "succeeded"
        assert judgement["link"] == link["argo_name"]
        assert judgement["direction"] == link["direction"]
    for key, judgement in store.judgements.items():
        if judgement["status"] == "succeeded" and judgement["link"] != "none":
            assert link_id(key) in store.links


def test_a_crash_between_the_two_writes_leaves_no_link_without_its_judgement():
    store = FakeJudgementStore([pair(n) for n in range(4)])
    store.fail_between_writes = 1
    with pytest.raises(OSError, match="after the judgements"):
        run(store, always(answer()), batch_size=2, workers=1)
    # The judgements of the batch are stored; their links are not.
    assert len(store.judgements) == 2 and store.links == {}

    # The next run gives other answers: the stored judgements stay the truth.
    model = always(answer(link="none", direction="none"))
    report = run(store, model, batch_size=2, workers=1)
    assert report.links_missing == 2 and report.links_repaired == 2
    assert model.calls == 2
    _links_agree_with_judgements(store)
    assert len(store.links) == 2

    # Nothing is missing any more: a third run writes nothing.
    writes = list(store.writes)
    report = run(store, always(answer()))
    assert report.links_missing == 0 and store.writes == writes


def test_a_dry_run_counts_the_missing_links_and_writes_none():
    store = FakeJudgementStore([pair(1)])
    store.fail_between_writes = 1
    with pytest.raises(OSError):
        run(store, always(answer()))
    report = run(store, always(answer()), dry_run=True)
    assert report.links_missing == 1 and report.links_repaired == 0
    assert store.links == {}


def test_a_model_with_no_candidate_pairs_says_so():
    messages = []
    store = FakeJudgementStore([pair(1)])
    model = always(answer())
    report = run(store, model, model_id="openai/gpt-5-mini", log=messages.append)
    assert report.candidates == 0 and model.calls == 0
    assert report.stopped == (
        "no candidate pairs (effect) of claims of openai/gpt-5-mini under rule "
        f"{RULE}: the judging model is the model of the claims"
    )
    assert messages[0] == report.stopped


def test_the_limit_counts_the_pairs_it_leaves_apart_from_the_judged_ones():
    messages = []
    store = FakeJudgementStore([pair(n) for n in range(5)])
    run(store, always(answer()), limit=1)
    report = run(store, always(answer()), limit=2, log=messages.append)
    assert (report.candidates, report.outstanding, report.left_by_limit) == (5, 4, 2)
    assert report.estimate.calls == 2
    assert (
        "(5 candidates, 1 judged already or named twice, 2 left for a later "
        in (messages[0])
    )


def test_workers_are_checked_before_anything_is_written():
    store = FakeJudgementStore([pair(1)])
    with pytest.raises(ValueError, match="workers"):
        run(store, always(answer()), workers=0)
    assert store.prompts == {} and store.writes == []


class FirstCallCostsSix(ScriptedPairModel):
    """The first call costs six estimated calls and returns once four calls
    are in flight. The others cost one estimated call each, and wait until
    the first batch is written: they are in flight when the pool asks for a
    new unit."""

    def __init__(self):
        import threading

        self.four_started = threading.Event()
        self.written = threading.Event()

        def reply(_prompt, number):
            if number == 4:
                self.four_started.set()
            if number == 1:
                assert self.four_started.wait(5), "four calls never started"
            else:
                assert self.written.wait(5), "the first batch was never written"
            return answer()

        super().__init__(reply, input_tokens=2020, output_tokens=OUTPUT_TOKENS_PER_CALL)

    def _count(self) -> None:
        with self._lock:
            times = 6 if self._usage.calls == 0 else 1
            self._usage = self._make(
                self._usage.calls + 1,
                self._usage.input_tokens + times * self._tokens[0],
                self._usage.output_tokens + times * self._tokens[1],
            )


def test_the_cap_counts_the_units_in_flight():
    store = FakeJudgementStore([pair(n) for n in range(8)])
    model = FirstCallCostsSix()
    per_call = run(store, model, estimate_only=True).estimate.usd / 8

    def log(message: str) -> None:
        if message.startswith("Wrote"):
            model.written.set()

    report = run(store, model, max_usd=per_call * 8.5, workers=4, batch_size=1, log=log)
    # Spent 6 calls, 3 in flight, 1 to start: 10 > 8.5, so no 5th call.
    # Without the units in flight (6 + 1 = 7), a 5th call would start.
    assert model.calls == 4 and report.succeeded == 4
    assert report.usd == pytest.approx(per_call * 9)
    assert "cost cap" in report.stopped


def test_a_provider_failure_keeps_the_providers_words():
    assert (
        failure_reason(
            "provider failure: pair judgement tool call failed: Error code: 429 - "
            "{'error': {'message': 'Rate limit'}} (gave up after 5 attempts)"
        )
        == "provider failure: Error code: 429"
    )
    assert (
        failure_reason(
            "provider failure: pair judgement tool call failed: Connection error."
        )
        == "provider failure: Connection error."
    )


# -- the pairs of each pair prompt (#1265) -----------------------------------


def test_each_pair_prompt_judges_only_its_own_pairs_and_never_twice():
    from phases_v2.prompts.pair import mixed_pair_prompt

    effects = pair(1)
    mixed = pair(2) | {
        "a_kind": "conditional",
        "a_direction": "if-then",
        "a_quote": None,
        "a_statement": "If adults spend time alone, then adults feel lonely.",
        "b_kind": "effect",
    }
    statements = pair(3) | {
        "a_kind": "statement",
        "b_kind": "statement",
        "a_statement": "Solitude can be restorative.",
    }
    store = FakeJudgementStore([effects, mixed, statements])
    model = ScriptedPairModel(lambda prompt, n: answer())

    first = run(store, model)
    assert (first.candidates, first.succeeded) == (1, 1)
    assert {j["pair_id"] for j in store.judgements.values()} == {effects["pair_id"]}

    second = run(store, model, prompt=mixed_pair_prompt())
    assert (second.candidates, second.succeeded) == (2, 2)
    assert second.prompt_id.startswith("pair_judgement_mixed_")
    rendered = "\n".join(model.prompts[1:])
    assert "- Kind: conditional" in rendered and "- Kind: statement" in rendered
    assert "- Claim: If adults spend time alone, then adults feel lonely." in rendered
    assert '- Quote: "(not stated)"' in rendered

    calls = model.calls
    for prompt in (PROMPT, mixed_pair_prompt()):
        again = run(store, model, prompt=prompt)
        assert again.outstanding == 0 and again.judgements_written == 0
    assert model.calls == calls, "a re-run makes no call"


def test_the_effect_prompt_renders_as_before_the_other_kinds():
    # The fields kind and statement are not in its text: the rendered text,
    # and so the estimate, of a pair of two effects does not change.
    rendered = PROMPT.rendered_for(
        {"subject": "x", "kind": "kind-zq1", "statement": "statement-zq1"},
        {"subject": "y"},
    )
    assert "zq1" not in rendered
    assert rendered == PROMPT.rendered_for({"subject": "x"}, {"subject": "y"})
    assert "{claim_a_kind}" not in PROMPT.template

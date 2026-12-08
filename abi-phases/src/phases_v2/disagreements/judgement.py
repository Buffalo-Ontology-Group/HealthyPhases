"""Pair judgements: a short prompt judges each candidate pair of claims.

The unit of work is "claim A + claim B + model + prompt" (``judgement_id``,
from the sorted claim ids), not "chunk + model + prompt". Claim A is always
the claim with the lower id, so (B, A) is the same unit as (A, B), and is
rendered the same way. The candidate rule that found the pair is not part of
the unit: the outstanding query skips every pair whose two claims already have
a ``succeeded`` judgement for this model and prompt, whatever rule found them.

The calls follow the rules of the extraction stage, with its code:
:class:`~phases_v2.extraction.domain.RetryPolicy` for transient failures,
:func:`~phases_v2.extraction.domain.ask` for the invalid-answer retries, and
:func:`~phases_v2.extraction.domain.pooled` for the workers. Only the calls
run in workers. The coordinating thread writes in batches (every
:data:`BATCH_SIZE` judgements or :data:`BATCH_SECONDS`): the judgements of the
batch, then their links. A crash loses at most one batch, which the next run
sends again.

The judgement is the source of truth. Each succeeded judgement whose link is
not ``none`` gives one ``claim_links`` row, a typed projection with the ARGO
local name of the link, made from stored data only. A link is never written
before its judgement, so no link can stay behind a judgement that a new answer
changed. A crash between the two writes of a batch leaves judgements with no
link: each run (not a dry run) first writes the links that succeeded
judgements give and ``claim_links`` lacks, with no call. Failed judgements
keep the model's raw answer, which ``migrations/recheck_pair_judgements.py``
reads again with no calls.

The pairs judged are the candidate pairs of claims of the judging model: the
model that judges is the model of the claims (#1257, "claims of the same
model").

Before any call, the stage estimates the calls, the tokens and the cost from
the declared model's price, and stops when the estimate is above the cap.
While it runs, it starts a unit only while the real cost (the tokens the
provider reports) and one call for each unit in flight, this one included,
stay within the cap. A unit can make more than one call (invalid answers are
asked for again, transient failures retried), so a run can pass the cap by at
most the extra calls of the units in flight: ``workers`` × (answers − 1 +
transient retries) calls.

The domain imports no adapter: it gets its store, model and token counter as
arguments.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from phases_v2.disagreements.interfaces import (
    MATCH_METHOD_EMBEDDING_KNN,
    CostCapExceeded,
    JudgementStore,
    TokenCounter,
)
from phases_v2.extraction.domain import (
    ANSWER_ATTEMPTS,
    DEFAULT_RETRY,
    Answer,
    RetryPolicy,
    UnusableResponse,
    ask,
    check_workers,
    pooled,
)
from phases_v2.extraction.interfaces import (
    FAILED,
    PROVIDER_FAILURE,
    SUCCEEDED,
    ExtractionModel,
)
from phases_v2.identity import judgement_id, link_id
from phases_v2.models.catalog import ModelPrice, resolve
from phases_v2.prompts.pair import RENDERED_FIELDS, PairPrompt

#: The ARGO local names a link can have (``argo:supports``, ...).
ARGO_LINKS = ("supports", "contradicts", "undermines")
NO_LINK = "none"
LINKS = (*ARGO_LINKS, NO_LINK)
MATCHES = ("same", "broader", "narrower", "different")
DIRECTIONS = ("a_to_b", "b_to_a", "both", "none")
ARGUERS = ("this_paper", "cited")
#: The answer's fields, in the order the tool asks for them.
ANSWER_FIELDS = (
    "reason",
    "subject_match",
    "target_match",
    "link",
    "direction",
    "arguer_a",
    "arguer_b",
)
_ALLOWED = {
    "subject_match": MATCHES,
    "target_match": MATCHES,
    "link": LINKS,
    "direction": DIRECTIONS,
    "arguer_a": ARGUERS,
    "arguer_b": ARGUERS,
}

#: USD; a run whose estimate is above it stops before any call.
DEFAULT_MAX_USD = 10.0
DEFAULT_WORKERS = 10
#: Judgements per write, and the longest wait between two writes.
BATCH_SIZE = 100
BATCH_SECONDS = 10.0
#: Output tokens assumed per call in the estimate: the reason (at most 300
#: characters, about 70 tokens) and six short values in the tool's JSON.
OUTPUT_TOKENS_PER_CALL = 150
#: Input tokens a chat request adds to the prompt and the tool (roles, tool
#: framing), assumed per call in the estimate.
REQUEST_OVERHEAD_TOKENS = 20
#: Error texts kept in the report.
REPORTED_ERRORS = 20


@dataclass
class Estimate:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0
    max_usd: float = DEFAULT_MAX_USD

    @property
    def over_cap(self) -> bool:
        return self.usd > self.max_usd


@dataclass
class Report:
    """What a run did. ``judgements_written`` and ``links_written`` are 0 in
    a dry run or an estimate."""

    run_id: str
    model_id: str
    prompt_id: str
    rule_id: str
    dry_run: bool = False
    #: Candidate pairs in scope, judged or not.
    candidates: int = 0
    #: Distinct units of work not judged yet (a pair two rules found is one).
    outstanding: int = 0
    #: Outstanding units that ``limit`` leaves for a later run.
    left_by_limit: int = 0
    #: Succeeded judgements with a link and no ``claim_links`` row (a crash
    #: between the two writes of a batch), and how many of these links this
    #: run wrote (0 in a dry run).
    links_missing: int = 0
    links_repaired: int = 0
    estimate: Estimate = field(default_factory=Estimate)
    prompt_registered: bool = False
    #: Answers the provider returned, and the tokens and cost it reported.
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0
    succeeded: int = 0
    failed: int = 0
    #: Failed judgements by reason (see :func:`failure_reason`).
    failures: dict[str, int] = field(default_factory=dict)
    #: Succeeded judgements by link, ``none`` included.
    links: dict[str, int] = field(default_factory=dict)
    judgements_written: int = 0
    links_written: int = 0
    batches: int = 0
    errors: dict[str, str] = field(default_factory=dict)
    stopped: str = ""


@dataclass(frozen=True)
class Unit:
    """One pair of claims to judge, and the text the model gets."""

    judgement_id: str
    pair: Mapping[str, Any]
    rendered: str


# --------------------------------------------------------------------------
# The answer
# --------------------------------------------------------------------------


def parse_judgement(raw: str) -> tuple[dict[str, Any], dict[str, str]]:
    """``(response, fields)`` of a validated answer, or :class:`UnusableResponse`.

    The model adapter checks the answer against the proto contract; this
    repeats the rules the projection depends on, so an answer read again
    later (or given by another adapter) cannot give a link the contract
    rejects.
    """
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError) as failure:
        raise UnusableResponse(f"response was not JSON: {failure}") from failure
    if not isinstance(parsed, dict):
        raise UnusableResponse("response was not a JSON object")
    missing = [key for key in ANSWER_FIELDS if not isinstance(parsed.get(key), str)]
    if missing:
        raise UnusableResponse(f"response lacks text field(s) {', '.join(missing)}")
    fields = {key: parsed[key] for key in ANSWER_FIELDS}
    for key, allowed in _ALLOWED.items():
        if fields[key] not in allowed:
            raise UnusableResponse(
                f"{key}: {fields[key]!r} is not one of {', '.join(allowed)}"
            )
    if not fields["reason"].strip():
        raise UnusableResponse("reason: is empty")
    if fields["link"] != NO_LINK:
        if "different" in (fields["subject_match"], fields["target_match"]):
            raise UnusableResponse(
                "a link other than none needs subjects and targets that are "
                "not different"
            )
        if fields["direction"] == "none":
            raise UnusableResponse(
                "a link other than none needs a direction a_to_b, b_to_a or both"
            )
    return parsed, fields


_GAVE_UP = re.compile(r" \(gave up after \d+ attempts\)$")
_TOOL_CALL_FAILED = re.compile(r"^[\w ]*tool call failed: ")


def failure_reason(error: str | None) -> str:
    """``error`` reduced to its kind, to count failures: no positions, sizes
    or attempt counts."""
    if not error:
        return "(no error)"
    text = _GAVE_UP.sub("", error)
    if text.startswith(PROVIDER_FAILURE):
        # "<tool> tool call failed: Error code: 429 - {...}" gives
        # "Error code: 429": the provider's own words, not the adapter's.
        detail = _TOOL_CALL_FAILED.sub("", text[len(PROVIDER_FAILURE) :])
        detail = re.split(r" - |\{|\n", detail)[0].strip()
        return PROVIDER_FAILURE + (detail[:80] or "(no detail)")
    head, _, rest = text.partition(": ")
    text = f"{head}: {rest.split('; ')[0]}" if rest else head
    text = re.sub(r"length \d+", "length N", text)
    return text[:160]


# --------------------------------------------------------------------------
# Rows
# --------------------------------------------------------------------------


def claim_fields(pair: Mapping[str, Any], side: str) -> dict[str, Any]:
    """The values one claim shows in the prompt: ``side`` is ``a`` or ``b``."""
    return {name: pair.get(f"{side}_{name}") for name in RENDERED_FIELDS}


def judgement_row(
    unit: Unit,
    answer: Answer,
    *,
    model_id: str,
    prompt_id: str,
    run_id: str,
    started_at: datetime,
    completed_at: datetime,
) -> dict[str, Any]:
    pair = unit.pair
    fields = (
        answer.value
        if answer.status == SUCCEEDED and isinstance(answer.value, dict)
        else {}
    )
    return {
        "judgement_id": unit.judgement_id,
        "claim_a_id": pair["claim_a_id"],
        "claim_b_id": pair["claim_b_id"],
        "model_id": model_id,
        "prompt_id": prompt_id,
        "pair_id": pair["pair_id"],
        "rule_id": pair["rule_id"],
        "match_score": pair["score"],
        "paper_a_id": pair["a_paper_id"],
        "paper_b_id": pair["b_paper_id"],
        "run_id": run_id,
        "status": answer.status,
        "response": answer.response,
        "raw_response": answer.raw,
        "error": answer.error,
        **{key: fields.get(key) for key in ANSWER_FIELDS},
        "started_at": started_at,
        "completed_at": completed_at,
    }


def link_row(
    judgement: Mapping[str, Any],
    claims: Mapping[str, Any],
    linked_at: datetime,
) -> dict[str, Any] | None:
    """The ``claim_links`` row of one judgement, or ``None`` when it is not
    a succeeded judgement with a link.

    ``claims`` holds ``a_``/``b_`` + ``paper_id``, ``chunk_id`` and
    ``quote`` of the judgement's two claims.
    """
    if judgement["status"] != SUCCEEDED or judgement["link"] not in ARGO_LINKS:
        return None
    return {
        "link_id": link_id(judgement["judgement_id"]),
        "judgement_id": judgement["judgement_id"],
        "argo_name": judgement["link"],
        "direction": judgement["direction"],
        "match_method": MATCH_METHOD_EMBEDDING_KNN,
        "match_score": judgement["match_score"],
        "pair_id": judgement["pair_id"],
        "rule_id": judgement["rule_id"],
        "model_id": judgement["model_id"],
        "prompt_id": judgement["prompt_id"],
        "claim_a_id": judgement["claim_a_id"],
        "claim_b_id": judgement["claim_b_id"],
        "paper_a_id": claims["a_paper_id"],
        "paper_b_id": claims["b_paper_id"],
        "chunk_a_id": claims["a_chunk_id"],
        "chunk_b_id": claims["b_chunk_id"],
        "quote_a": claims["a_quote"],
        "quote_b": claims["b_quote"],
        "arguer_a": judgement["arguer_a"],
        "arguer_b": judgement["arguer_b"],
        "subject_match": judgement["subject_match"],
        "target_match": judgement["target_match"],
        "linked_at": linked_at,
    }


# --------------------------------------------------------------------------
# The estimate
# --------------------------------------------------------------------------


def units_of(
    pairs: list[Mapping[str, Any]], model_id: str, prompt: PairPrompt
) -> list[Unit]:
    """One unit per distinct judgement id, in the order of ``pairs``: the
    first pair that names two claims is the one the judgement records."""
    units: dict[str, Unit] = {}
    for pair in pairs:
        if pair["claim_a_id"] >= pair["claim_b_id"]:
            raise ValueError(
                f"pair {pair['pair_id']}: claim_a_id must be below claim_b_id"
            )
        key = judgement_id(
            pair["claim_a_id"], pair["claim_b_id"], model_id, prompt.prompt_id
        )
        if key not in units:
            units[key] = Unit(
                key,
                pair,
                prompt.rendered_for(claim_fields(pair, "a"), claim_fields(pair, "b")),
            )
    return list(units.values())


def estimate_calls(
    units: list[Unit],
    count_tokens: TokenCounter,
    price: ModelPrice,
    max_usd: float,
    tool: Mapping[str, Any] | None = None,
) -> Estimate:
    """One call per unit: the rendered prompt, the tool and the request's
    framing as input, :data:`OUTPUT_TOKENS_PER_CALL` as output. Answers asked
    again (invalid or failed) cost more; the cap during the run covers them."""
    calls = len(units)
    if not calls:
        return Estimate(max_usd=max_usd)
    per_call = REQUEST_OVERHEAD_TOKENS + (
        count_tokens([json.dumps(tool)]) if tool is not None else 0
    )
    input_tokens = count_tokens([unit.rendered for unit in units]) + calls * per_call
    output_tokens = calls * OUTPUT_TOKENS_PER_CALL
    return Estimate(
        calls=calls,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        usd=price.usd(input_tokens, output_tokens),
        max_usd=max_usd,
    )


# --------------------------------------------------------------------------
# The stage
# --------------------------------------------------------------------------


def judge_claim_pairs(
    store: JudgementStore,
    model: ExtractionModel,
    count_tokens: TokenCounter,
    *,
    model_id: str,
    prompt: PairPrompt,
    rule_id: str,
    max_usd: float = DEFAULT_MAX_USD,
    paper_ids: list[str] | None = None,
    limit: int | None = None,
    dry_run: bool = False,
    estimate_only: bool = False,
    stop_over_cap: bool = False,
    workers: int = DEFAULT_WORKERS,
    retry: RetryPolicy = DEFAULT_RETRY,
    answer_attempts: int = ANSWER_ATTEMPTS,
    batch_size: int = BATCH_SIZE,
    batch_seconds: float = BATCH_SECONDS,
    run_id: str | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    log: Callable[[str], None] = lambda _message: None,
) -> Report:
    """Judge the candidate pairs of ``rule_id`` not judged yet by this model
    and prompt.

    ``model_id`` must be a declared model with a price. ``model`` makes the
    calls: an extraction model whose tool is the pair contract; when it
    has ``usage()`` (calls and tokens the provider reported) and ``tool``,
    they give the real cost and the tool's share of the estimate.
    ``estimate_only`` stops after the estimate; ``dry_run`` writes nothing
    and makes no call. ``limit``: at most this many pairs, for a first try.
    An estimate above ``max_usd`` raises :class:`CostCapExceeded`, or, with
    ``stop_over_cap``, gives a report stopped before any call.
    The pairs are those of claims of ``model_id``: the judging model is the
    model of the claims.
    """
    check_workers(workers)
    if not 1 <= batch_size <= 1000:
        raise ValueError("batch_size must be between 1 and 1000")
    if max_usd < 0:
        raise ValueError("max_usd must not be negative")
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")
    declaration = resolve(model_id)
    if declaration.price is None:
        raise ValueError(
            f"{model_id} has no price in models/catalog.py: its cost cannot be "
            "estimated, so it cannot judge pairs"
        )
    price = declaration.price
    model_id = declaration.model_id
    report = Report(
        run_id=run_id or str(uuid.uuid4()),
        model_id=model_id,
        prompt_id=prompt.prompt_id,
        rule_id=rule_id,
        dry_run=dry_run or estimate_only,
    )
    report.candidates = store.count_pairs(rule_id, model_id, paper_ids, prompt.pairs)
    if not report.candidates:
        report.stopped = (
            f"no candidate pairs ({prompt.pairs}) of claims of {model_id} under "
            f"rule {rule_id}"
            + (" in this scope" if paper_ids is not None else "")
            + ": the judging model is the model of the claims"
        )
        log(report.stopped)
    pairs = store.outstanding_pairs(
        rule_id, model_id, prompt.prompt_id, paper_ids, None, prompt.pairs
    )
    units = units_of(pairs, model_id, prompt)
    report.outstanding = len(units)
    if limit is not None and len(units) > limit:
        report.left_by_limit = len(units) - limit
        units = units[:limit]
    report.estimate = estimate_calls(
        units, count_tokens, price, max_usd, getattr(model, "tool", None)
    )
    left = (
        f", {report.left_by_limit} left for a later run by the limit"
        if report.left_by_limit
        else ""
    )
    log(
        f"Pair judgement estimate: {report.estimate.calls} calls of {model_id} "
        f"({report.candidates} candidates, "
        f"{report.candidates - report.outstanding} judged already or named "
        f"twice{left}), {report.estimate.input_tokens} input "
        f"and {report.estimate.output_tokens} output tokens, USD "
        f"{report.estimate.usd:.4f} (cap USD {max_usd:.2f})"
    )
    if estimate_only:
        report.stopped = report.stopped or "estimate only"
        return report
    _repair_links(store, report, model_id, prompt.prompt_id, log)
    if report.estimate.over_cap:
        if stop_over_cap and not report.dry_run:
            # A later prompt of ``judge_all``: the prompts before it wrote
            # their judgements, so give a report, not an error.
            report.stopped = "estimate above the cap"
            log(
                f"Pair judgement of {prompt.prompt_id} stopped: the estimate, "
                f"USD {report.estimate.usd:.4f}, is above the cap left, USD "
                f"{max_usd:.2f}. No pair of this prompt was judged."
            )
            return report
        if not report.dry_run:
            raise CostCapExceeded(
                f"The estimate, USD {report.estimate.usd:.4f}, is above the cap "
                f"USD {max_usd:.2f}: no pair was judged. Raise the cap, or "
                "judge part of the pairs with a limit or a scope."
            )
        report.stopped = "estimate above the cap"
    if report.dry_run or not units:
        return report

    if not store.is_registered(prompt.prompt_id):
        store.register_prompt(prompt)
        report.prompt_registered = True
    _run(
        store,
        model,
        units,
        report,
        price=price,
        max_usd=max_usd,
        workers=workers,
        retry=retry,
        answer_attempts=answer_attempts,
        batch_size=batch_size,
        batch_seconds=batch_seconds,
        sleep=sleep,
        clock=clock,
        log=log,
    )
    log(
        f"Pair judgements: {report.succeeded} succeeded, {report.failed} failed, "
        f"links {report.links}; {report.calls} calls, {report.input_tokens} "
        f"input and {report.output_tokens} output tokens, USD {report.usd:.4f}"
    )
    return report


def _repair_links(
    store: JudgementStore,
    report: Report,
    model_id: str,
    prompt_id: str,
    log: Callable[[str], None],
) -> None:
    """Write the links that succeeded judgements give and ``claim_links``
    lacks: the second write of a batch that a crash stopped. No call."""
    now = datetime.now(UTC)
    links = [
        link
        for row in store.judgements_without_link(model_id, prompt_id)
        if (link := link_row(row, row, now)) is not None
    ]
    report.links_missing = len(links)
    if not links:
        return
    log(f"{len(links)} succeeded judgements have no link row: written again")
    if not report.dry_run:
        store.write_links(links)
        report.links_repaired = len(links)


def _run(
    store: JudgementStore,
    model: ExtractionModel,
    units: list[Unit],
    report: Report,
    *,
    price: ModelPrice,
    max_usd: float,
    workers: int,
    retry: RetryPolicy,
    answer_attempts: int,
    batch_size: int,
    batch_seconds: float,
    sleep: Callable[[float], None],
    clock: Callable[[], float],
    log: Callable[[str], None],
) -> None:
    per_call = report.estimate.usd / report.estimate.calls
    usage = getattr(model, "usage", None)
    done = 0
    started = 0

    def spent() -> float:
        if usage is None:
            # No reported tokens: count the estimate of each unit judged.
            return per_call * done
        current = usage()
        return price.usd(current.input_tokens, current.output_tokens)

    def keep_going() -> bool:
        # One call for each unit in flight, and one for the unit to start.
        nonlocal started
        if spent() + (started - done + 1) * per_call > max_usd:
            return False
        started += 1
        return True

    def judge(unit: Unit) -> tuple[Unit, Answer, datetime, datetime]:
        started_at = datetime.now(UTC)
        answer = ask(
            model,
            unit.rendered,
            lambda raw: parse_judgement(raw),
            retry=retry,
            answer_attempts=answer_attempts,
            sleep=sleep,
        )
        return unit, answer, started_at, datetime.now(UTC)

    judgements: list[dict[str, Any]] = []
    links: list[dict[str, Any]] = []
    last_write = clock()

    def flush() -> None:
        nonlocal judgements, links, last_write
        if judgements:
            store.write_batch(judgements, links)
            report.judgements_written += len(judgements)
            report.links_written += len(links)
            report.batches += 1
            log(
                f"Wrote {report.judgements_written} of {len(units)} judgements "
                f"({report.links_written} links)"
            )
        judgements, links, last_write = [], [], clock()

    for unit, answer, started_at, completed_at in pooled(
        judge, units, workers, keep_going=keep_going
    ):
        done += 1
        row = judgement_row(
            unit,
            answer,
            model_id=report.model_id,
            prompt_id=report.prompt_id,
            run_id=report.run_id,
            started_at=started_at,
            completed_at=completed_at,
        )
        judgements.append(row)
        if answer.status == FAILED:
            report.failed += 1
            reason = failure_reason(answer.error)
            report.failures[reason] = report.failures.get(reason, 0) + 1
            if len(report.errors) < REPORTED_ERRORS:
                report.errors[unit.judgement_id] = answer.error or "failed"
        else:
            report.succeeded += 1
            report.links[row["link"]] = report.links.get(row["link"], 0) + 1
            link = link_row(row, unit.pair, completed_at)
            if link is not None:
                links.append(link)
        if len(judgements) >= batch_size or clock() - last_write >= batch_seconds:
            flush()
    flush()
    report.links = dict(Counter(report.links).most_common())
    if usage is not None:
        current = usage()
        report.calls = current.calls
        report.input_tokens = current.input_tokens
        report.output_tokens = current.output_tokens
    else:
        report.calls = done
    report.usd = round(spent(), 6)
    if done < len(units):
        report.stopped = (
            f"cost cap: USD {report.usd:.4f} spent of USD {max_usd:.2f}; "
            f"{len(units) - done} pairs not judged, for the next run"
        )

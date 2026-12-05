"""Wiring for the pair judgements: the one place that names their adapters.

:func:`judge_all` judges the pairs of every current pair prompt (two effects;
pairs with a conditional or a statement in them) under one cap.

The chat model comes from the engine's model registry, as for extraction
(``extraction.factory.model_for``), with the pair contract as its tool.
"""

from __future__ import annotations

from collections.abc import Callable

from phases_v2 import PhasesV2Configuration
from phases_v2.datasets.row_store import DatasetRowStore
from phases_v2.disagreements.adapters.secondary.DatasetJudgementStore import (
    DatasetJudgementStore,
)
from phases_v2.disagreements.domain import CandidateRule
from phases_v2.disagreements.factory import scope_paper_ids
from phases_v2.disagreements.interfaces import CostCapExceeded, TokenCounter
from phases_v2.disagreements.judgement import (
    DEFAULT_MAX_USD,
    DEFAULT_WORKERS,
    Report,
    judge_claim_pairs,
)
from phases_v2.extraction.interfaces import ExtractionModel
from phases_v2.models.catalog import resolve
from phases_v2.prompts.domain import PAIR_JUDGEMENT_OUTPUT_KEY
from phases_v2.prompts.pair import (
    PAIR_CLASSES,
    PairPrompt,
    current_pair_prompts,
    pair_prompt,
)


def pair_model(engine, model_id: str) -> ExtractionModel:
    """The declared model, asked through one forced ``submit_judgement`` call."""
    from phases_v2.disagreements.adapters.secondary.pair_judgement_schema import (
        pair_judgement_schema,
    )
    from phases_v2.extraction.adapters.secondary.LangchainExtractionModel import (
        LangchainExtractionModel,
    )

    declaration = resolve(model_id)
    registered = engine.services.model_registry.get(
        declaration.provider_model_id, provider=declaration.provider
    )
    return LangchainExtractionModel(
        registered.model, PAIR_JUDGEMENT_OUTPUT_KEY, schema=pair_judgement_schema()
    )


def token_counter(model_id: str) -> TokenCounter:
    """Tiktoken's encoding of the provider's model, or ``o200k_base`` (the
    encoding of the current OpenAI models) for one tiktoken does not know:
    an estimate either way."""
    import tiktoken

    from phases_v2.disagreements.adapters.secondary.TiktokenCounter import (
        TiktokenCounter,
    )

    name = resolve(model_id).provider_model_id
    try:
        tiktoken.encoding_for_model(name)
    except KeyError:
        name = "gpt-4o"
    return TiktokenCounter(name)


def judge(
    engine,
    *,
    model_id: str,
    rule_id: str | None = None,
    max_usd: float = DEFAULT_MAX_USD,
    paper_ids: list[str] | None = None,
    collection_id: str | None = None,
    limit: int | None = None,
    dry_run: bool = False,
    estimate_only: bool = False,
    workers: int = DEFAULT_WORKERS,
    log: Callable[[str], None] = print,
    model: ExtractionModel | None = None,
    count_tokens: TokenCounter | None = None,
    configuration: PhasesV2Configuration | None = None,
    prompt: PairPrompt | None = None,
    stop_over_cap: bool = False,
) -> Report:
    """Judge the pairs of one pair prompt (by default ``pair_judgement``,
    the pairs of two effects); :func:`judge_all` judges the pairs of every
    current pair prompt. ``rule_id``: the candidate rule whose pairs are
    judged; by default the current rule of ``disagreements.domain``.
    ``model`` is built only when a call is to be made."""
    resolve(model_id)
    rows = DatasetRowStore(engine.services.dataset)
    calls = not (dry_run or estimate_only)
    return judge_claim_pairs(
        DatasetJudgementStore(rows),
        model
        if model is not None
        else (pair_model(engine, model_id) if calls else _EstimateOnly()),
        count_tokens if count_tokens is not None else token_counter(model_id),
        model_id=model_id,
        prompt=prompt or pair_prompt(),
        rule_id=rule_id or CandidateRule().rule_id,
        max_usd=max_usd,
        paper_ids=scope_paper_ids(engine, paper_ids, collection_id, configuration),
        limit=limit,
        dry_run=dry_run,
        estimate_only=estimate_only,
        stop_over_cap=stop_over_cap,
        workers=workers,
        log=log,
    )


def judge_all(
    engine,
    *,
    model_id: str,
    pairs: str | None = None,
    max_usd: float = DEFAULT_MAX_USD,
    paper_ids: list[str] | None = None,
    collection_id: str | None = None,
    dry_run: bool = False,
    estimate_only: bool = False,
    log: Callable[[str], None] = print,
    model: ExtractionModel | None = None,
    count_tokens: TokenCounter | None = None,
    configuration: PhasesV2Configuration | None = None,
    **options,
) -> list[Report]:
    """Judge the pairs of every current pair prompt, one after the other,
    under one cap: one report per prompt. ``pairs``: only the prompt of that
    class (``effect`` or ``mixed``).

    First the estimate of every prompt, with no call; above the cap, the run
    stops before any call. Then each prompt runs with the part of the cap the
    prompts before it left. A prompt can spend more than its estimate
    (answers asked again, more tokens): when the estimate of a later prompt
    is then above what is left, that prompt stops before any call, with
    ``stopped = "estimate above the cap"`` in its report, and every report is
    still returned. ``options`` go to :func:`judge` (``rule_id``,
    ``limit``, ``workers``): ``limit`` holds for each prompt.
    """
    if pairs is not None and pairs not in PAIR_CLASSES:
        raise ValueError(f"pairs must be one of {', '.join(PAIR_CLASSES)}")
    prompts = [p for p in current_pair_prompts() if pairs in (None, p.pairs)]
    paper_ids = scope_paper_ids(engine, paper_ids, collection_id, configuration)
    count_tokens = count_tokens if count_tokens is not None else token_counter(model_id)
    shared = dict(
        model_id=model_id,
        paper_ids=paper_ids,
        log=log,
        count_tokens=count_tokens,
        configuration=configuration,
        **options,
    )
    estimates = [
        judge(engine, prompt=prompt, estimate_only=True, max_usd=max_usd, **shared)
        for prompt in prompts
    ]
    total = sum(report.estimate.usd for report in estimates)
    log(
        f"Pair judgement estimate, every prompt: "
        f"{sum(r.estimate.calls for r in estimates)} calls, USD {total:.4f} "
        f"(cap USD {max_usd:.2f})"
    )
    if estimate_only:
        return estimates
    if total > max_usd and not dry_run:
        raise CostCapExceeded(
            f"The estimate of every pair prompt, USD {total:.4f}, is above the "
            f"cap USD {max_usd:.2f}: no pair was judged. Raise the cap, or "
            "judge part of the pairs with a limit, a scope or one class of pairs."
        )
    reports: list[Report] = []
    spent = 0.0
    for prompt in prompts:
        report = judge(
            engine,
            prompt=prompt,
            dry_run=dry_run,
            max_usd=max(max_usd - spent, 0.0),
            model=model,
            stop_over_cap=True,
            **shared,
        )
        spent += report.usd
        reports.append(report)
    return reports


class _EstimateOnly:
    """The model of a dry run or an estimate: it has the tool (for the
    estimate) and refuses every call."""

    @property
    def tool(self) -> dict:
        from phases_v2.disagreements.adapters.secondary.pair_judgement_schema import (
            pair_judgement_schema,
        )

        return pair_judgement_schema().tool

    def complete(self, prompt: str) -> str:
        raise RuntimeError("a dry run or an estimate makes no call")

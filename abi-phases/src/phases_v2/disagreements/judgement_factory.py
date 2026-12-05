"""Wiring for the pair judgements: the one place that names their adapters.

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
from phases_v2.disagreements.interfaces import TokenCounter
from phases_v2.disagreements.judgement import (
    DEFAULT_MAX_USD,
    DEFAULT_WORKERS,
    Report,
    judge_claim_pairs,
)
from phases_v2.extraction.interfaces import ExtractionModel
from phases_v2.models.catalog import resolve
from phases_v2.prompts.domain import PAIR_JUDGEMENT_OUTPUT_KEY
from phases_v2.prompts.pair import pair_prompt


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
) -> Report:
    """``rule_id``: the candidate rule whose pairs are judged; by default
    the current rule of ``disagreements.domain``. ``model`` is built only
    when a call is to be made."""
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
        prompt=pair_prompt(),
        rule_id=rule_id or CandidateRule().rule_id,
        max_usd=max_usd,
        paper_ids=scope_paper_ids(engine, paper_ids, collection_id, configuration),
        limit=limit,
        dry_run=dry_run,
        estimate_only=estimate_only,
        workers=workers,
        log=log,
    )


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

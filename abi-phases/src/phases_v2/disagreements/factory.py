"""Wiring for finding claim pairs: the one place that names the adapters.

Relations are read at one pinned snapshot; the claims, the ends, the pairs and
the ledger are written through the live store. The embedder is the shared one
(``projection.embedding_factory``), so the ends are in the same vector space
as the chunks and items.
"""

from __future__ import annotations

from collections.abc import Callable

from phases_v2 import PhasesV2Configuration
from phases_v2.datasets.row_store import DatasetRowStore
from phases_v2.disagreements.adapters.secondary.DatasetClaimStore import (
    DatasetClaimStore,
)
from phases_v2.disagreements.domain import (
    DEFAULT_K,
    DEFAULT_MAX_USD,
    DEFAULT_THRESHOLD,
    CandidateRule,
    Report,
    find_claim_pairs,
    source_prompts,
)
from phases_v2.disagreements.interfaces import SOURCES, EndIndex, TokenCounter
from phases_v2.projection.interfaces import Embedder


def scope_paper_ids(
    engine,
    paper_ids: list[str] | None,
    collection_id: str | None,
    configuration: PhasesV2Configuration | None = None,
) -> list[str] | None:
    """The papers in scope: the ones named, or a collection's, or ``None``
    for every paper."""
    if paper_ids is not None and collection_id:
        raise ValueError("Give paper ids or a collection, not both.")
    if not collection_id:
        return paper_ids
    from phases_v2.app.factory import app_service

    if configuration is None:
        configuration = engine.modules["phases_v2"].configuration
    papers_root = configuration.papers_root
    return app_service(engine, papers_root=papers_root).resources.paper_ids(
        collection_id
    )


def current_prompt_id(name: str) -> str:
    """The id of the current version of a declared chunk prompt."""
    from phases_v2.prompts.templates import current_prompts

    for prompt in current_prompts():
        if prompt.name == name:
            return prompt.prompt_id
    raise LookupError(f"No declared prompt is named {name!r}")


def end_index(engine) -> EndIndex:
    """The Qdrant collection of the ends. Other vector stores are refused: the
    nearest ends are read back from Qdrant."""
    from naas_abi_core.services.vector_store.adapters.QdrantAdapter import QdrantAdapter

    from phases_v2.disagreements.adapters.secondary.QdrantEndIndex import (
        QdrantEndIndex,
    )
    from phases_v2.projection.adapters.secondary.VectorStoreSink import VectorStoreSink

    store = engine.services.vector_store
    if not isinstance(getattr(store, "adapter", None), QdrantAdapter):
        raise TypeError("Finding claim pairs requires the Qdrant vector store")
    store.initialize()
    return QdrantEndIndex(store.adapter.client, VectorStoreSink(store))


def find_pairs(
    engine,
    *,
    model_id: str,
    k: int = DEFAULT_K,
    subject_threshold: float = DEFAULT_THRESHOLD,
    target_threshold: float = DEFAULT_THRESHOLD,
    statement_threshold: float = DEFAULT_THRESHOLD,
    sources: tuple[str, ...] = SOURCES,
    max_usd: float = DEFAULT_MAX_USD,
    paper_ids: list[str] | None = None,
    collection_id: str | None = None,
    dry_run: bool = False,
    estimate_only: bool = False,
    ends_only: bool = False,
    log: Callable[[str], None] = print,
    embedder: Embedder | None = None,
    index: EndIndex | None = None,
    count_tokens: TokenCounter | None = None,
    configuration: PhasesV2Configuration | None = None,
) -> Report:
    """``sources``: the claims the rule pairs; the arguments and the
    conditional statements come from the current version of their prompt.
    ``configuration``: the module's, for callers whose engine is the
    module's proxy, which cannot look the module up (scripts)."""
    from phases_v2.disagreements.adapters.secondary.TiktokenCounter import (
        TiktokenCounter,
    )
    from phases_v2.projection.adapters.secondary.OpenAIEmbedder import (
        MODEL,
        USD_PER_MILLION_TOKENS,
    )
    from phases_v2.projection.embedding_factory import embedder_for

    embedder = (
        embedder
        if embedder is not None
        else embedder_for(engine, configuration=configuration)
    )
    model = getattr(embedder, "model", MODEL)
    rule = CandidateRule(
        k=k,
        subject_threshold=subject_threshold,
        target_threshold=target_threshold,
        statement_threshold=statement_threshold,
        sources=tuple(sources),
    )
    live = DatasetRowStore(engine.services.dataset)
    return find_claim_pairs(
        DatasetClaimStore(live, live.at_snapshot(live.snapshot())),
        index if index is not None else end_index(engine),
        embedder,
        count_tokens if count_tokens is not None else TiktokenCounter(model),
        model_id=model_id,
        rule=rule,
        prompts=source_prompts(rule.sources, current_prompt_id),
        usd_per_million=USD_PER_MILLION_TOKENS,
        max_usd=max_usd,
        paper_ids=scope_paper_ids(engine, paper_ids, collection_id, configuration),
        dry_run=dry_run,
        estimate_only=estimate_only,
        ends_only=ends_only,
        log=log,
    )


def arguers(
    engine,
    *,
    model_id: str,
    dry_run: bool = False,
    log: Callable[[str], None] = print,
):
    """Who argues each claim of ``model_id``: reads one pinned snapshot,
    writes ``arguers`` through the live store. Makes no call."""
    from phases_v2.disagreements.adapters.secondary.DatasetArguersStore import (
        DatasetArguersStore,
    )
    from phases_v2.disagreements.arguers import find_arguers

    live = DatasetRowStore(engine.services.dataset)
    return find_arguers(
        DatasetArguersStore(live, live.at_snapshot(live.snapshot())),
        model_id=model_id,
        dry_run=dry_run,
        log=log,
    )

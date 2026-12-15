"""Wiring for term clustering: the real adapters, from the engine's services.

Statements are read at one pinned snapshot; the embedder, the vector sink and
the ledger are the projection's own; results go to the module's datasets.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

from phases_v2.term_clustering import domain
from phases_v2.term_clustering.interfaces import (
    CONDITIONAL_PROMPT,
    DEFAULT_CHUNKER,
    DEFAULT_MAX_COST_USD,
    Parameters,
    RunInputs,
)

if TYPE_CHECKING:
    from phases_v2 import PhasesV2Configuration


def current_conditional_prompt() -> str:
    """The prompt id a new conditional statement extraction uses."""
    from phases_v2.prompts.templates import current_prompts

    for prompt in current_prompts():
        if prompt.name == CONDITIONAL_PROMPT:
            return prompt.prompt_id
    raise LookupError(f"No prompt named {CONDITIONAL_PROMPT!r} is declared.")


def run_inputs(
    collection_id: str,
    *,
    model_id: str | None = None,
    prompt_id: str | None = None,
    min_cluster_size: int | None = None,
    snapshot: int | None = None,
    max_cost_usd: float | None = None,
    requested_by: str | None = None,
    chunker_id: str | None = None,
) -> RunInputs:
    """A run's inputs; what is not given (None or empty) takes the default:
    the coverage default model, the current conditional prompt, the declared
    chunker, the default parameters. A given ``min_cluster_size`` is checked,
    even 0."""
    from phases_v2.coverage.interfaces import DEFAULT_MODEL

    if not collection_id:
        raise ValueError("Give the collection to cluster.")
    parameters = (
        Parameters()
        if min_cluster_size is None
        else Parameters(min_cluster_size=min_cluster_size)
    )
    return RunInputs(
        collection_id=collection_id,
        model_id=model_id or DEFAULT_MODEL,
        prompt_id=prompt_id or current_conditional_prompt(),
        parameters=parameters,
        snapshot=snapshot,
        max_cost_usd=DEFAULT_MAX_COST_USD if max_cost_usd is None else max_cost_usd,
        requested_by=requested_by or None,
        chunker_id=chunker_id or DEFAULT_CHUNKER,
    )


def _vector_store(engine) -> Any:
    from naas_abi_core.services.vector_store.adapters.QdrantAdapter import (
        QdrantAdapter,
    )

    vector_store = engine.services.vector_store
    if not isinstance(vector_store.adapter, QdrantAdapter):
        raise TypeError("Term clustering reads its vectors back from Qdrant.")
    vector_store.initialize()
    return vector_store


def _reading_ports(engine) -> dict[str, Any]:
    """What a plan needs: it reads which statements have a vector, but
    embeds nothing and writes nothing."""
    from phases_v2.coverage.adapters.secondary.DatasetCoverageReader import (
        PinnedDataset,
    )
    from phases_v2.datasets.row_store import DatasetRowStore
    from phases_v2.papers.adapters.secondary.PdfTextRenderer import PdfTextRenderer
    from phases_v2.projection.adapters.secondary.DatasetProjectionLedger import (
        DatasetProjectionLedger,
    )
    from phases_v2.term_clustering.adapters.secondary.DatasetResultStore import (
        DatasetResultStore,
    )
    from phases_v2.term_clustering.adapters.secondary.DatasetStatementSource import (
        DatasetStatementSource,
    )
    from phases_v2.term_clustering.adapters.secondary.QdrantVectorReader import (
        QdrantVectorReader,
    )
    from phases_v2.term_clustering.adapters.secondary.TiktokenCounter import (
        TiktokenCounter,
    )

    vector_store = _vector_store(engine)
    dataset = engine.services.dataset
    live = DatasetRowStore(dataset)
    return dict(
        source=DatasetStatementSource(
            live,
            pinned_dataset=lambda snapshot: PinnedDataset(dataset, snapshot),
            storage=engine.services.object_storage,
            supported=PdfTextRenderer().handles,
        ),
        counter=TiktokenCounter(),
        # The ledger records the present, so it is not pinned.
        ledger=DatasetProjectionLedger(live),
        store=DatasetResultStore(live, dataset),
        reader=QdrantVectorReader(vector_store.adapter.client),
    )


def _ports(engine, configuration=None) -> dict[str, Any]:
    from phases_v2.projection.adapters.secondary.VectorStoreSink import (
        VectorStoreSink,
    )
    from phases_v2.projection.embedding_factory import embedder_for
    from phases_v2.term_clustering.adapters.secondary.UmapHdbscan import UmapHdbscan

    return _reading_ports(engine) | dict(
        embedder=embedder_for(engine, configuration=configuration),
        sink=VectorStoreSink(_vector_store(engine)),
        clusterer=UmapHdbscan(),
    )


def plan(engine, inputs: RunInputs) -> domain.Plan:
    """What a run would read and cost. Writes nothing and calls no provider;
    it reads from Qdrant which statements have a vector."""
    return domain.plan_run(inputs, **_reading_ports(engine))


def run(
    engine,
    inputs: RunInputs,
    log: Callable[[str], None] = print,
    *,
    configuration: PhasesV2Configuration | None = None,
) -> domain.RunReport:
    """Make the run. A script passes the module ``configuration``: the engine
    it gets from the module cannot look the module up."""
    return domain.run_clustering(inputs, log=log, **_ports(engine, configuration))


def sweep(
    engine,
    inputs: RunInputs,
    sizes: Iterable[int],
    log: Callable[[str], None] = print,
    *,
    configuration: PhasesV2Configuration | None = None,
) -> tuple[domain.Plan, list[dict[str, Any]]]:
    return domain.sweep(inputs, sizes, log=log, **_ports(engine, configuration))


def request_store(engine) -> Any:
    """The ``term_cluster_requests`` dataset."""
    from phases_v2.datasets.row_store import DatasetRowStore
    from phases_v2.term_clustering.adapters.secondary.DatasetRequestStore import (
        DatasetRequestStore,
    )

    return DatasetRequestStore(DatasetRowStore(engine.services.dataset))


def result_store(engine) -> Any:
    """The term clustering result datasets, for reads (the run rows)."""
    from phases_v2.datasets.row_store import DatasetRowStore
    from phases_v2.term_clustering.adapters.secondary.DatasetResultStore import (
        DatasetResultStore,
    )

    dataset = engine.services.dataset
    return DatasetResultStore(DatasetRowStore(dataset), dataset)


def launcher(engine, *, disk_path: str = ".") -> Any:
    """What the app starts runs with: plans kept for the start after their
    estimate, the request and run datasets, and this machine's free memory
    and disk (``disk_path`` is on the disk the datasets and vectors use)."""
    from phases_v2.term_clustering.adapters.secondary.ProcHostResources import (
        ProcHostResources,
    )
    from phases_v2.term_clustering.launch import Launcher, PlanCache

    return Launcher(
        PlanCache(lambda inputs: plan(engine, inputs)),
        request_store(engine),
        result_store(engine),
        ProcHostResources(disk_path),
    )

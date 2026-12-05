"""Wiring for the projectors.

The run pins one catalog snapshot and reads everything at it. Snapshots are
catalog-wide, so this gives a coherent view across every dataset the projection
touches — which is what stops a run seeing an extraction whose items have not
landed yet.
"""

from __future__ import annotations

from phases_v2.datasets.row_store import DatasetRowStore
from phases_v2.projection.adapters.secondary.DatasetExtractionReader import (
    DatasetExtractionReader,
)
from phases_v2.projection.adapters.secondary.DatasetProjectionLedger import (
    DatasetProjectionLedger,
)
from phases_v2.projection.adapters.secondary.TripleStoreSink import TripleStoreSink
from phases_v2.projection.graph import project_graph
from phases_v2.projection.interfaces import ProjectionReport, TripleSink


def project_to_graph(
    engine, sink: TripleSink | None = None, paper_ids=None
) -> ProjectionReport:
    live = DatasetRowStore(engine.services.dataset)
    pinned = live.at_snapshot(live.snapshot())

    return project_graph(
        reader=DatasetExtractionReader(pinned, paper_ids=paper_ids),
        sink=sink
        if sink is not None
        else TripleStoreSink(engine.services.triple_store),
        # The ledger records the present, so it is not pinned.
        ledger=DatasetProjectionLedger(live),
    )


def project_to_vectors(
    engine, sink=None, embedder=None, paper_ids=None
) -> ProjectionReport:
    """Embed outstanding chunks and items, reading at one pinned snapshot."""
    from phases_v2.projection.adapters.secondary.VectorStoreSink import VectorStoreSink
    from phases_v2.projection.embedding_factory import embedder_for
    from phases_v2.projection.vectors import project_vectors

    live = DatasetRowStore(engine.services.dataset)
    pinned = live.at_snapshot(live.snapshot())

    return project_vectors(
        reader=DatasetExtractionReader(pinned, paper_ids=paper_ids),
        embedder=embedder if embedder is not None else embedder_for(engine),
        sink=sink
        if sink is not None
        else VectorStoreSink(engine.services.vector_store),
        ledger=DatasetProjectionLedger(live),
    )


def refresh_vector_metadata(engine) -> int:
    from naas_abi_core.services.vector_store.adapters.QdrantAdapter import QdrantAdapter

    from phases_v2.projection.adapters.secondary.QdrantMetadataSink import (
        QdrantMetadataSink,
    )
    from phases_v2.projection.metadata_refresh import refresh_metadata

    store = engine.services.vector_store
    if not isinstance(store.adapter, QdrantAdapter):
        raise TypeError("Vector metadata refresh requires Qdrant")
    store.initialize()
    live = DatasetRowStore(engine.services.dataset)
    return refresh_metadata(
        DatasetExtractionReader(live.at_snapshot(live.snapshot())),
        QdrantMetadataSink(store.adapter.client),
    )


def project_to_relations(engine, *, dry_run: bool = False, paper_ids=None):
    from phases_v2.projection.adapters.secondary.ProbabilisticContractValidator import (
        validate_relation,
    )
    from phases_v2.projection.probabilistic import project_relations

    live = DatasetRowStore(engine.services.dataset)
    return project_relations(
        live.at_snapshot(live.snapshot()),
        live,
        validate_relation,
        dry_run=dry_run,
        paper_ids=paper_ids,
    )


def project_to_arguments(engine, *, dry_run: bool = False, paper_ids=None):
    from phases_v2.projection.adapters.secondary.ArgumentsContractValidator import (
        validate_argument,
    )
    from phases_v2.projection.arguments import project_arguments

    live = DatasetRowStore(engine.services.dataset)
    return project_arguments(
        live.at_snapshot(live.snapshot()),
        live,
        validate_argument,
        dry_run=dry_run,
        paper_ids=paper_ids,
    )


def project_to_argo(engine, *, store=None, dry_run: bool = False, log=print):
    """Claims, arguments, arguers and links into the ARGO graph, then the
    blueprint rules into the inferred graph. Reads one pinned snapshot; the
    links that show are the Disagreements search's: the current pair prompts,
    at :data:`~phases_v2.disagreements.domain.LINK_MIN_MATCH_SCORE` or more."""
    from phases_v2.disagreements.domain import LINK_MIN_MATCH_SCORE
    from phases_v2.projection.adapters.secondary.DatasetArgumentGraphReader import (
        DatasetArgumentGraphReader,
    )
    from phases_v2.projection.argo import project_argo
    from phases_v2.prompts.pair import current_pair_prompts

    live = DatasetRowStore(engine.services.dataset)
    return project_argo(
        reader=DatasetArgumentGraphReader(live.at_snapshot(live.snapshot())),
        store=store
        if store is not None
        else TripleStoreSink(engine.services.triple_store),
        ledger=DatasetProjectionLedger(live),
        prompt_ids=[prompt.prompt_id for prompt in current_pair_prompts()],
        min_match_score=LINK_MIN_MATCH_SCORE,
        dry_run=dry_run,
        log=log,
    )


def argo_paper_links(engine, store=None) -> list[dict[str, str]]:
    """The paper-level links of the inferred graph."""
    from phases_v2.projection.argo import paper_links

    return paper_links(
        store if store is not None else TripleStoreSink(engine.services.triple_store)
    )

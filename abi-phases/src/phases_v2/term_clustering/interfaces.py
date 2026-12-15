"""What a term clustering run needs, stated without naming a store.

The embedding side is the projection's own: its ``Embedder``, ``VectorSink``
and ``ProjectionLedger``. This package adds what reads statements and vectors,
counts tokens, reduces and clusters points, and keeps the results.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from typing import Any, Protocol

import numpy as np

from phases_v2.chunking.chunkers import DECLARED_CHUNKERS
from phases_v2.projection.adapters.secondary.OpenAIEmbedder import DIMENSION, MODEL
from phases_v2.projection.interfaces import Embedder, ProjectionLedger, VectorSink

__all__ = [
    "Embedder",
    "ProjectionLedger",
    "VectorSink",
]

#: The prompt whose items are "If X, then Y." statements.
CONDITIONAL_PROMPT = "conditional_statement"

#: The two variants of a run: the distinct halves of the statements, and the
#: whole statements (the baseline, with the vectors search already uses).
HALVES = "halves"
SENTENCES = "sentences"

RUNNING = "running"
SUCCEEDED = "succeeded"
FAILED = "failed"
#: A request recorded by the app that no job has taken yet.
PENDING = "pending"

#: Where the halves' vectors are kept, and the ledger target that records them.
HALVES_COLLECTION = "phases_v2_term_halves"
HALVES_LEDGER = "vector_term_halves"
#: The statements' own vectors, written by the projection.
SENTENCES_COLLECTION = "phases_v2_extracted_items"

#: USD per million input tokens for the embedding model.
PRICE_PER_MILLION_TOKENS = 0.13
#: A run whose embedding is estimated above this stops before any call.
DEFAULT_MAX_COST_USD = 20.0
#: The chunks whose statements a run reads, when no chunker is given.
DEFAULT_CHUNKER = DECLARED_CHUNKERS[0].chunker_id
#: A run with the same id that started less than this ago is taken to be
#: still working: a second start is refused. After it, a run that stopped
#: without a status (its process was killed) can be started again.
RUNNING_TIMEOUT = timedelta(hours=2)

DOMAIN = "domain"
METHODOLOGICAL = "methodological"
MEASUREMENT = "measurement"


@dataclass(frozen=True)
class Parameters:
    """Everything that changes a run's result. All of it goes into its id."""

    min_cluster_size: int = 40
    umap_dimensions: int = 10
    neighbours: int = 15
    min_dist: float = 0.0
    map_min_dist: float = 0.1
    #: The first seed makes the result; the others only score its stability.
    seeds: tuple[int, ...] = (42, 1, 2)
    merge_threshold: float = 0.90
    tree_cuts: tuple[float, ...] = (0.25, 0.40)
    keywords: int = 8
    central_members: int = 6
    kind_share: float = 0.5
    embedding_model: str = MODEL
    embedding_dimension: int = DIMENSION

    def __post_init__(self) -> None:
        if self.min_cluster_size < 2:
            raise ValueError("min_cluster_size must be 2 or more")
        if not self.seeds:
            raise ValueError("give at least one seed")
        if not 0 < self.merge_threshold <= 1:
            raise ValueError("merge_threshold is a cosine similarity in (0, 1]")

    def as_dict(self) -> dict[str, Any]:
        values = asdict(self)
        return {k: list(v) if isinstance(v, tuple) else v for k, v in values.items()}


@dataclass(frozen=True)
class RunInputs:
    collection_id: str
    model_id: str
    prompt_id: str
    parameters: Parameters = field(default_factory=Parameters)
    #: The DuckLake snapshot to read at; None reads at the current one.
    snapshot: int | None = None
    max_cost_usd: float = DEFAULT_MAX_COST_USD
    requested_by: str | None = None
    #: Only statements of chunks cut by this chunker: a paper chunked a
    #: second way and extracted again would otherwise count two times.
    chunker_id: str = DEFAULT_CHUNKER


@dataclass(frozen=True)
class Statement:
    item_id: str
    paper_id: str
    chunk_id: str
    text: str


@dataclass
class Selection:
    """The statements of one collection, model and prompt version, at one snapshot."""

    snapshot: int
    collection_id: str
    model_id: str
    prompt_id: str
    chunker_id: str
    #: Papers the collection resolves to, and those among them that are ingested.
    collection_papers: int
    ingested_papers: int
    statements: list[Statement]


@dataclass(frozen=True)
class Estimate:
    """What embedding the halves will cost, before any call."""

    halves: int
    already_embedded: int
    to_embed: int
    tokens: int
    usd: float
    max_usd: float

    @property
    def above_limit(self) -> bool:
        return self.usd > self.max_usd


class SelectionError(Exception):
    """The collection cannot be read as an exact list of papers."""


class CostAboveLimit(Exception):
    """The embedding estimate is above the run's limit; nothing was embedded."""

    def __init__(self, estimate: Estimate):
        self.estimate = estimate
        super().__init__(
            f"Embedding {estimate.to_embed} halves ({estimate.tokens} tokens) "
            f"would cost USD {estimate.usd:.2f}, above the limit of USD "
            f"{estimate.max_usd:.2f}. Nothing was embedded; raise the limit "
            "to go on."
        )


class RunInProgress(Exception):
    """A run with the same id started recently and has no end status yet."""

    def __init__(self, run_id: str, started_at: datetime):
        self.run_id = run_id
        self.started_at = started_at
        hours = RUNNING_TIMEOUT.total_seconds() / 3600
        super().__init__(
            f"Run {run_id} has been running since {started_at.isoformat()}. "
            "Wait for it to end and read its result. If its process stopped "
            f"without a status, start it again {hours:g} hours after its start."
        )


class StatementSource(Protocol):
    def select(
        self,
        collection_id: str,
        model_id: str,
        prompt_id: str,
        chunker_id: str,
        snapshot: int | None,
    ) -> Selection:
        """The succeeded statements of the collection's papers, from chunks
        cut by ``chunker_id``, read at one snapshot (the current one when
        ``snapshot`` is None), in item id order.

        Raises :class:`SelectionError` when the collection is unknown or one
        of its members cannot be read.
        """
        ...


class TokenCounter(Protocol):
    def count(self, texts: list[str]) -> int:
        """The embedding model's input tokens for ``texts``."""
        ...


class VectorReader(Protocol):
    def read(
        self, collection: str, ids: list[str], dimension: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """The stored vectors of ``ids`` as one float32 matrix, a row per id,
        and a boolean mask of the ids that have one (the other rows are 0).

        A matrix, not a list per id: 64,000 vectors of 3,072 Python floats
        would take several GB.
        """
        ...

    def present(self, collection: str, ids: list[str]) -> np.ndarray:
        """A boolean mask of the ``ids`` that have a stored vector. Reads no
        vector, so a plan can use it."""
        ...


class Clusterer(Protocol):
    def reduce(
        self,
        vectors: np.ndarray,
        *,
        dimensions: int,
        neighbours: int,
        min_dist: float,
        seed: int,
    ) -> np.ndarray:
        """``vectors`` (unit length) in ``dimensions`` dimensions, cosine metric."""
        ...

    def discover(
        self, points: np.ndarray, min_cluster_size: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """A cluster label per point (-1: noise) and its membership probability."""
        ...


class ResultStore(Protocol):
    def run(self, run_id: str) -> dict[str, Any] | None:
        """The run's row, or None if there is none."""
        ...

    def write_run(self, row: dict[str, Any]) -> None: ...

    def clear(self, run_id: str) -> None:
        """Delete the run's clusters, members and relations (not its run row),
        so a retry does not keep rows of an earlier attempt."""
        ...

    def write_clusters(self, rows: list[dict[str, Any]]) -> None: ...

    def write_members(self, rows: list[dict[str, Any]]) -> None: ...

    def write_relations(self, rows: list[dict[str, Any]]) -> None: ...

    def running(self) -> list[dict[str, Any]]:
        """The rows of the runs whose status is ``running``."""
        ...


# --------------------------------------------------------------------------
# Runs started from the app
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ClusteringRequest:
    """A run that a member asked for in the app. A Dagster sensor starts the
    job for each pending request; the job moves it to running, then to
    succeeded or failed."""

    request_id: str
    status: str
    collection_id: str
    model_id: str
    prompt_id: str
    chunker_id: str
    min_cluster_size: int
    max_cost_usd: float
    #: The DuckLake snapshot of the estimate: the job reads at it.
    snapshot: int | None
    #: The run id of the estimate. The job reports the id it wrote in
    #: ``run_id``: it differs when more statements got a sentence vector.
    planned_run_id: str
    #: What the member saw before the start: counts, cost and resources.
    estimate: dict[str, Any] = field(default_factory=dict)
    requested_by: str | None = None
    requested_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    run_id: str | None = None
    dagster_run_id: str | None = None
    error: str | None = None


class RequestNotFound(KeyError):
    """No clustering request has this id."""


class InvalidTransition(Exception):
    """A request was moved to a state it cannot reach from where it is."""


class RequestStore(Protocol):
    def save(self, request: ClusteringRequest) -> None: ...

    def get(self, request_id: str) -> ClusteringRequest:
        """The request, or :class:`RequestNotFound`."""
        ...

    def pending(self) -> list[ClusteringRequest]:
        """Requests no job has taken yet, oldest first."""
        ...

    def active(self) -> list[ClusteringRequest]:
        """Requests that are pending or running, oldest first."""
        ...

    def recent(
        self, limit: int = 50, requested_by: Collection[str | None] | None = None
    ) -> list[ClusteringRequest]:
        """The latest requests, newest first. With ``requested_by``, only the
        requests of those requesters (None: no requester), before the
        limit."""
        ...

    def for_run(self, run_id: str) -> list[ClusteringRequest]:
        """The requests planned as ``run_id`` or that wrote it, newest first."""
        ...


class HostResources(Protocol):
    """What the machine has free now. The API and Dagster containers share
    the host's memory and disk, so the API can check for the job."""

    def free_memory(self) -> int:
        """Bytes of memory available to a new process."""
        ...

    def free_disk(self) -> int:
        """Bytes free on the disk that holds the datasets and the vectors."""
        ...


class ClusteringBusy(Exception):
    """Another clustering run is active: one run at a time."""


class CostRefused(Exception):
    """The estimate is above the limit; no request was recorded."""


class ResourcesTooLow(Exception):
    """The machine has too little free memory or disk for the run now."""


class EstimateBusy(Exception):
    """Another estimate is being made: one at a time, as each reads a whole
    collection."""


class NothingToCluster(Exception):
    """The collection has too few statements in the form for a run."""


# --------------------------------------------------------------------------
# Expert decisions on the clusters of a run
# --------------------------------------------------------------------------

#: What an expert decides about a half cluster.
TERM = "term"
NOT_TERM = "not_term"
#: The cluster is the same term as another cluster of the run: ``merge_into``.
MERGE = "merge"
UNSURE = "unsure"
DECISIONS = (TERM, NOT_TERM, MERGE, UNSURE)


@dataclass(frozen=True)
class Decision:
    """One expert's decision on one cluster of one run, at one time.

    A decision is kept with its run: a new run has its own clusters and its
    own decisions. A new decision of the same expert on the same cluster
    becomes the current one; the earlier ones stay as its history.
    """

    decision_id: str
    run_id: str
    #: A half cluster ("C<label>") or a tree parent ("L<level>:<n>").
    node: str
    #: The Nexus user id of the expert.
    user_id: str
    decided_at: datetime
    #: One of :data:`DECISIONS`.
    decision: str
    #: Only with :data:`MERGE`: the other cluster of the run.
    merge_into: str | None = None
    #: The proposed name of the term.
    label: str = ""
    definition: str = ""
    comment: str = ""


class InvalidDecision(ValueError):
    """A decision the expert must correct: an unknown value, a merge target
    that is not another cluster of the run, a text that is too long."""


class DecisionStore(Protocol):
    def add(self, decision: Decision) -> None:
        """Keep the decision. It never replaces an earlier one."""
        ...

    def current(self, run_id: str, node: str | None = None) -> list[Decision]:
        """The latest decision of each expert on each cluster of the run (on
        ``node`` only, when given), newest first."""
        ...

    def history(self, run_id: str, node: str, limit: int = 100) -> list[Decision]:
        """The decisions on one cluster, all experts, newest first."""
        ...

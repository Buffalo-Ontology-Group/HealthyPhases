"""The module's dataset schemas.

Every dataset declares a ``primary_key`` and is written with ``mode="upsert"``
(see ``store.write_rows``). The store treats the key as advisory — it matches
upserts against it but enforces no uniqueness — so an ``append`` anywhere would
silently duplicate rows. That is why nothing here is ever appended.

Partitioning follows the column each scoped run filters on, never a per-row id:
partitioning on ``chunk_id`` or ``paper_id`` would put one row in every
partition.
"""

from naas_abi_core.services.dataset.DatasetPort import (
    ColumnSpec,
    DatasetSpec,
    PartitionSpec,
)

NAMESPACE = "phases_v2"


def _spec(
    name: str,
    columns: tuple[tuple[str, str], ...],
    primary_key: tuple[str, ...],
    partitions: tuple[str, ...] = (),
) -> DatasetSpec:
    return DatasetSpec(
        name=name,
        namespace=NAMESPACE,
        columns=tuple(ColumnSpec(name=n, type=t) for n, t in columns),  # type: ignore[arg-type]
        primary_key=primary_key,
        partitions=tuple(PartitionSpec(column=c) for c in partitions),
    )


PAPERS = _spec(
    "papers",
    (
        ("paper_id", "string"),
        ("storage_prefix", "string"),
        ("storage_key", "string"),
        ("file_name", "string"),
        ("content_sha256", "string"),
        ("size_bytes", "bigint"),
        ("mime_type", "string"),
        ("text_key", "string"),
        ("discovered_at", "timestamp"),
    ),
    primary_key=("paper_id",),
)

CHUNKERS = _spec(
    "chunkers",
    (
        ("chunker_id", "string"),
        ("name", "string"),
        ("version", "string"),
        ("params", "json"),
        ("registered_at", "timestamp"),
    ),
    primary_key=("chunker_id",),
)

CHUNKS = _spec(
    "chunks",
    (
        ("chunk_id", "string"),
        ("paper_id", "string"),
        ("chunker_id", "string"),
        ("seq", "integer"),
        ("text", "string"),
        ("char_start", "integer"),
        ("char_end", "integer"),
        ("token_count", "integer"),
    ),
    primary_key=("chunk_id",),
    partitions=("chunker_id",),
)

PROMPTS = _spec(
    "prompts",
    (
        ("prompt_id", "string"),
        ("name", "string"),
        ("prompt_sha256", "string"),
        ("template", "string"),
        ("output_key", "string"),
        ("registered_at", "timestamp"),
        # The Nexus user who created the prompt's name; NULL: shared. Every
        # version under one name carries the same owner. Added after the
        # table existed: see ``store.ADDED_COLUMNS``.
        ("owner_id", "string"),
    ),
    primary_key=("prompt_id",),
)

MODELS = _spec(
    "models",
    (
        ("model_id", "string"),
        ("provider", "string"),
        ("provider_model_id", "string"),
        ("display_name", "string"),
        ("registered_at", "timestamp"),
    ),
    primary_key=("model_id",),
)

EXTRACTION_RUNS = _spec(
    "extraction_runs",
    (
        ("run_id", "string"),
        ("chunker_id", "string"),
        ("model_id", "string"),
        ("prompt_id", "string"),
        ("started_at", "timestamp"),
        ("finished_at", "timestamp"),
        ("succeeded", "integer"),
        ("failed", "integer"),
        ("skipped", "integer"),
    ),
    primary_key=("run_id",),
)

EXTRACTIONS = _spec(
    "extractions",
    (
        ("extraction_id", "string"),
        ("chunk_id", "string"),
        ("model_id", "string"),
        ("prompt_id", "string"),
        ("run_id", "string"),
        ("status", "string"),
        # The model's output, kept twice on purpose. `response` is the parsed
        # object, queryable with json_extract and friends — NULL when the model
        # returned something unparseable. `raw_response` is always exactly what
        # came back, which is what makes a failed extraction re-parseable later
        # without paying for the call again.
        ("response", "json"),
        ("raw_response", "string"),
        ("error", "string"),
        ("item_count", "integer"),
        ("completed_at", "timestamp"),
    ),
    primary_key=("extraction_id",),
    partitions=("prompt_id",),
)

EXTRACTED_ITEMS = _spec(
    "extracted_items",
    (
        ("item_id", "string"),
        ("extraction_id", "string"),
        ("chunk_id", "string"),
        ("paper_id", "string"),
        ("prompt_id", "string"),
        ("seq", "integer"),
        ("text", "string"),
    ),
    primary_key=("item_id",),
    partitions=("prompt_id",),
)

PROBABILISTIC_RELATIONS = _spec(
    "probabilistic_relations",
    (
        ("relation_id", "string"),
        ("item_id", "string"),
        ("relation_index", "integer"),
        ("extraction_id", "string"),
        ("chunk_id", "string"),
        ("paper_id", "string"),
        ("prompt_id", "string"),
        ("model_id", "string"),
        ("subject_process", "string"),
        ("subject_participant", "string"),
        ("target_process", "string"),
        ("direction", "string"),
        ("evidence_text", "string"),
    ),
    primary_key=("relation_id",),
    partitions=("direction",),
)

PROJECTIONS = _spec(
    "projections",
    (
        # "graph" | "vector_chunks" | "vector_items"
        ("target", "string"),
        ("key", "string"),
        ("projected_at", "timestamp"),
    ),
    primary_key=("target", "key"),
)

RUN_REQUESTS = _spec(
    "run_requests",
    (
        ("request_id", "string"),
        # "pending" | "running" | "succeeded" | "failed"
        ("status", "string"),
        ("locations", "json"),
        ("chunker_id", "string"),
        # A run covers several prompts — extracting only one dimension of a
        # corpus at a time is the exception, not the default.
        ("prompt_ids", "json"),
        ("model_id", "string"),
        ("requested_by", "string"),
        ("requested_at", "timestamp"),
        ("started_at", "timestamp"),
        ("finished_at", "timestamp"),
        ("run_id", "string"),
        ("error", "string"),
    ),
    primary_key=("request_id",),
)

INPUT_LOCATIONS = _spec(
    "input_locations",
    (("prefix", "string"), ("name", "string"), ("created_at", "timestamp")),
    primary_key=("prefix",),
)

PIPELINES = _spec(
    "pipelines",
    (
        ("pipeline_id", "string"),
        ("name", "string"),
        ("inputs", "json"),
        ("created_at", "timestamp"),
        # Who saved the configuration; NULL: shared.
        ("owner_id", "string"),
    ),
    primary_key=("pipeline_id",),
)

# Collections as they were first stored: named groups of storage folders. Kept
# read-only. ``ensure_datasets`` never alters an existing table, so the richer
# collections below live in a dataset of their own; a legacy row is read as a
# collection of folder members until its first edit writes it there under the
# same id, which then takes precedence.
INPUT_COLLECTIONS = _spec(
    "input_collections",
    (
        ("collection_id", "string"),
        ("name", "string"),
        ("locations", "json"),
        ("archived", "boolean"),
    ),
    primary_key=("collection_id",),
)

PAPER_COLLECTIONS = _spec(
    "paper_collections",
    (
        ("collection_id", "string"),
        ("name", "string"),
        ("description", "string"),
        # Folders, saved PubMed searches and single papers; see
        # ``phases_v2.paper_collections.domain``. Resolved to papers on every use.
        ("members", "json"),
        ("archived", "boolean"),
        ("created_at", "timestamp"),
        ("updated_at", "timestamp"),
        # Who created the collection; NULL: shared, editable by everyone.
        ("owner_id", "string"),
    ),
    primary_key=("collection_id",),
)

# Every path a paper has been read from. `papers` keeps the first path only:
# ingestion skips content it already knows, so a copy at a second path would
# otherwise never be recognised as that paper.
PAPER_PATHS = _spec(
    "paper_paths",
    (("path", "string"), ("paper_id", "string"), ("seen_at", "timestamp")),
    primary_key=("path",),
)

# The exact artifacts a request was submitted with. ``source_query_id`` names
# where they came from: the PubMed query, or the collection.
SOURCE_MANIFESTS = _spec(
    "source_manifests",
    (("request_id", "string"), ("source_query_id", "string"), ("artifacts", "json")),
    primary_key=("request_id",),
)

# The people who used the app, as Nexus names them, so lists can name the owner
# of an item and the requester of a run. Recorded when they use the app.
APP_USERS = _spec(
    "app_users",
    (
        ("user_id", "string"),
        ("name", "string"),
        ("email", "string"),
        ("seen_at", "timestamp"),
    ),
    primary_key=("user_id",),
)

# A collection's schedules: what the user chose. Only the API writes here. A
# deleted schedule keeps its row, with ``deleted_at`` set.
COLLECTION_SCHEDULES = _spec(
    "collection_schedules",
    (
        ("schedule_id", "string"),
        ("collection_id", "string"),
        # Who added the schedule; its Phase v2 runs name them as requester.
        ("owner_id", "string"),
        ("query", "string"),
        ("start_date", "string"),
        ("end_date", "string"),
        # The tracked PubMed saved search that each run refreshes.
        ("query_id", "string"),
        ("interval_hours", "integer"),
        ("chunker_id", "string"),
        # Prompt versions, pinned until the user changes them.
        ("prompt_ids", "json"),
        ("model_id", "string"),
        ("enabled", "boolean"),
        ("created_at", "timestamp"),
        ("updated_at", "timestamp"),
        ("process_changed_at", "timestamp"),
        ("deleted_at", "timestamp"),
    ),
    primary_key=("schedule_id",),
)

# Where each schedule is in its run cycle, and what its last run did. Only the
# run cycle (the Dagster sensor and the refresh job) writes here, so an edit of
# the schedule never writes over it. See ``phases_v2.collection_schedules``.
COLLECTION_SCHEDULE_STATES = _spec(
    "collection_schedule_states",
    (
        ("schedule_id", "string"),
        ("status", "string"),
        ("cycle_id", "string"),
        ("started_at", "timestamp"),
        ("finished_at", "timestamp"),
        ("matches", "integer"),
        ("members_added", "integer"),
        ("downloads_queued", "integer"),
        ("waiting_for_retry", "integer"),
        ("in_progress", "integer"),
        ("download_request_ids", "json"),
        ("work_reason", "string"),
        ("request_id", "string"),
        ("request_status", "string"),
        ("submitted_at", "timestamp"),
        ("error", "string"),
        ("completed_request_id", "string"),
        ("completed_at", "timestamp"),
    ),
    primary_key=("schedule_id",),
)

# Term clustering of a collection's conditional statements: see
# ``phases_v2.term_clustering``. A run is fixed to one collection, model,
# prompt version and set of parameters, and to the statements it read at its
# snapshot; its id comes from these, so the same inputs write nothing new.
TERM_CLUSTER_RUNS = _spec(
    "term_cluster_runs",
    (
        ("run_id", "string"),
        ("collection_id", "string"),
        # The DuckLake snapshot the statements were read at.
        ("snapshot_id", "bigint"),
        ("model_id", "string"),
        ("prompt_id", "string"),
        ("parameters", "json"),
        # sha256 of the statements read (item id and text), in id order.
        ("selection_sha256", "string"),
        # "running" | "succeeded" | "failed"
        ("status", "string"),
        ("error", "string"),
        ("requested_by", "string"),
        ("started_at", "timestamp"),
        ("finished_at", "timestamp"),
        # Statements, papers, halves, clusters, relations, merges, tree,
        # kinds and stability, per variant.
        ("counts", "json"),
        # Halves embedded by this run, their tokens and their price.
        ("embedding", "json"),
        ("cost_usd", "double"),
        # Only statements of chunks cut by this chunker are read. Added after
        # the table existed: see ``store.ADDED_COLUMNS``.
        ("chunker_id", "string"),
    ),
    primary_key=("run_id",),
)

# The clusters of a run, and the parents of the tree above them. ``variant``
# is "halves" (the split statements) or "sentences" (the whole-statement
# baseline). ``node`` is "C<label>" at level 0 and "L<level>:<n>" above.
TERM_CLUSTERS = _spec(
    "term_clusters",
    (
        ("run_id", "string"),
        ("variant", "string"),
        ("node", "string"),
        ("level", "integer"),
        ("label", "integer"),
        ("size", "integer"),
        ("statement_count", "integer"),
        ("paper_count", "integer"),
        ("keywords", "json"),
        ("handle", "string"),
        # Member ids nearest the centroid, nearest first.
        ("central_members", "json"),
        # The centroid on the 2-D map.
        ("x", "double"),
        ("y", "double"),
        # Level 0: the merged term this cluster belongs to, and the cosine
        # similarity of their centroids.
        ("term", "string"),
        ("term_similarity", "double"),
        ("parent", "string"),
        # Above level 0: the level-0 clusters under this node.
        ("children", "json"),
        # "domain" | "methodological" | "measurement", from word lists.
        ("kind", "string"),
        ("method_share", "double"),
        ("measurement_share", "double"),
        # Share of the members that the other seeds put in one cluster too.
        ("stability", "double"),
    ),
    primary_key=("run_id", "variant", "node"),
)

# One row per clustered point: a distinct half, or a whole statement. The
# cluster is NULL for noise.
TERM_CLUSTER_MEMBERS = _spec(
    "term_cluster_members",
    (
        ("run_id", "string"),
        ("variant", "string"),
        # A half's id (``identity.term_half_id``) or a statement's item id.
        ("member_id", "string"),
        ("text", "string"),
        ("cluster", "string"),
        ("probability", "double"),
        ("x", "double"),
        ("y", "double"),
        ("as_antecedent", "integer"),
        ("as_consequent", "integer"),
        ("statement_count", "integer"),
        ("paper_count", "integer"),
        # The item ids and paper ids behind the member.
        ("statement_ids", "json"),
        ("paper_ids", "json"),
        # How many of the run's seeds put the member in a cluster.
        ("seeds_clustered", "integer"),
    ),
    primary_key=("run_id", "variant", "member_id"),
)

# Statements as edges from the antecedent's cluster to the consequent's, for
# the "halves" variant. Ranked by papers, then statements.
TERM_CLUSTER_RELATIONS = _spec(
    "term_cluster_relations",
    (
        ("run_id", "string"),
        ("source", "string"),
        ("target", "string"),
        ("rank", "integer"),
        ("statement_count", "integer"),
        ("paper_count", "integer"),
        ("self_loop", "boolean"),
        ("statement_ids", "json"),
    ),
    primary_key=("run_id", "source", "target"),
)

# A clustering run that a member asked for in the app. Kept apart from
# ``run_requests``: those rows are extraction runs, which prompt history,
# coverage and collection schedules read.
TERM_CLUSTER_REQUESTS = _spec(
    "term_cluster_requests",
    (
        ("request_id", "string"),
        # "pending" | "running" | "succeeded" | "failed"
        ("status", "string"),
        ("collection_id", "string"),
        ("model_id", "string"),
        ("prompt_id", "string"),
        ("chunker_id", "string"),
        ("min_cluster_size", "integer"),
        ("max_cost_usd", "double"),
        # The DuckLake snapshot of the estimate; the job reads at it.
        ("snapshot_id", "bigint"),
        # The run id of the estimate, and the one the job wrote.
        ("planned_run_id", "string"),
        ("run_id", "string"),
        ("dagster_run_id", "string"),
        # Counts, cost and resources shown before the start.
        ("estimate", "json"),
        ("requested_by", "string"),
        ("requested_at", "timestamp"),
        ("started_at", "timestamp"),
        ("finished_at", "timestamp"),
        ("error", "string"),
    ),
    primary_key=("request_id",),
)

# An expert's decision on a half cluster of a run: term, not a term, merge into
# another cluster, or unsure, with a label, a definition and a comment. Each
# save is a new row, so the history stays; the latest row of each expert on a
# cluster is the current decision. Kept with its run: a new run has new ids.
TERM_CLUSTER_DECISIONS = _spec(
    "term_cluster_decisions",
    (
        ("decision_id", "string"),
        ("run_id", "string"),
        ("node", "string"),
        # The Nexus user id of the expert.
        ("user_id", "string"),
        ("decided_at", "timestamp"),
        # "term" | "not_term" | "merge" | "unsure"
        ("decision", "string"),
        # With "merge" only: the other cluster of the run.
        ("merge_into", "string"),
        ("label", "string"),
        ("definition", "string"),
        ("comment", "string"),
    ),
    primary_key=("decision_id",),
)

DATASETS: tuple[DatasetSpec, ...] = (
    SOURCE_MANIFESTS,
    INPUT_COLLECTIONS,
    PAPER_COLLECTIONS,
    PAPER_PATHS,
    PAPERS,
    CHUNKERS,
    CHUNKS,
    PROMPTS,
    MODELS,
    EXTRACTION_RUNS,
    EXTRACTIONS,
    EXTRACTED_ITEMS,
    PROBABILISTIC_RELATIONS,
    PROJECTIONS,
    RUN_REQUESTS,
    INPUT_LOCATIONS,
    PIPELINES,
    APP_USERS,
    COLLECTION_SCHEDULES,
    COLLECTION_SCHEDULE_STATES,
    TERM_CLUSTER_RUNS,
    TERM_CLUSTERS,
    TERM_CLUSTER_MEMBERS,
    TERM_CLUSTER_RELATIONS,
    TERM_CLUSTER_REQUESTS,
    TERM_CLUSTER_DECISIONS,
)

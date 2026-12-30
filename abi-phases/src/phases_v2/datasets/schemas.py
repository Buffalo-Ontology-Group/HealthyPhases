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

# The input of the pair judgements (``disagreements``). A claim is one row of a
# source the pairing reads: a relation, a pass-1 argument or a conditional
# statement. Its ends are the normalized subject and target; a statement has
# one end, its subject, and no target.
CLAIMS = _spec(
    "claims",
    (
        ("claim_id", "string"),
        # "relation" | "argument" | "conditional"; the id of the row in that
        # source (``relation_id``, ``argument_id``, the item's ``item_id``)
        ("source", "string"),
        ("source_id", "string"),
        ("paper_id", "string"),
        ("chunk_id", "string"),
        ("extraction_id", "string"),
        ("model_id", "string"),
        ("prompt_id", "string"),
        # As the source states them
        ("subject_text", "string"),
        ("participant_text", "string"),
        ("target_text", "string"),
        ("direction", "string"),
        # After the normalizer: ends in ``claim_ends``, and the direction once
        # the negative words of the ends are removed
        ("subject_end_id", "string"),
        ("target_end_id", "string"),
        ("normalized_direction", "string"),
        ("quote", "string"),
        ("normalizer_id", "string"),
        # Added by #1265 (``store.ADDED_COLUMNS``): "effect" (subject,
        # direction, target), "conditional" ("If X, then Y.": X, "if-then",
        # Y) or "statement" (one end). NULL on the relation claims written
        # before: they are effects.
        ("kind", "string"),
        # The claim as one sentence: the argument's conclusion, or the
        # conditional statement. NULL for a relation.
        ("statement", "string"),
    ),
    primary_key=("claim_id",),
)

CLAIM_ENDS = _spec(
    "claim_ends",
    (
        ("end_id", "string"),
        ("text", "string"),
        ("registered_at", "timestamp"),
    ),
    primary_key=("end_id",),
)

# Two claims of one model from two papers whose subjects and targets are near.
# ``claim_a_id`` < ``claim_b_id``; the other columns are the rule that found it.
CLAIM_PAIRS = _spec(
    "claim_pairs",
    (
        ("pair_id", "string"),
        ("rule_id", "string"),
        ("model_id", "string"),
        ("claim_a_id", "string"),
        ("claim_b_id", "string"),
        ("paper_a_id", "string"),
        ("paper_b_id", "string"),
        ("subject_similarity", "double"),
        ("target_similarity", "double"),
        ("score", "double"),
        ("k", "integer"),
        ("subject_threshold", "double"),
        ("target_threshold", "double"),
        ("normalizer_id", "string"),
        ("embedding_model", "string"),
        ("found_at", "timestamp"),
    ),
    primary_key=("pair_id",),
)

# The unit of work of the pair judgements: claim A + claim B + model + prompt
# (``claim_a_id`` < ``claim_b_id``). Kept twice, as for extractions: the parsed
# answer (``response`` and its fields) and the raw one, so a failed answer can
# be read again later with no call.
PAIR_JUDGEMENTS = _spec(
    "pair_judgements",
    (
        ("judgement_id", "string"),
        ("claim_a_id", "string"),
        ("claim_b_id", "string"),
        ("model_id", "string"),
        ("prompt_id", "string"),
        # The candidate pair that asked for it, and its rule and score. Another
        # rule that finds the same claims asks for no new judgement.
        ("pair_id", "string"),
        ("rule_id", "string"),
        ("match_score", "double"),
        ("paper_a_id", "string"),
        ("paper_b_id", "string"),
        ("run_id", "string"),
        # "succeeded" | "failed"
        ("status", "string"),
        ("response", "json"),
        ("raw_response", "string"),
        ("error", "string"),
        # The answer's fields; NULL when it failed
        ("reason", "string"),
        ("subject_match", "string"),
        ("target_match", "string"),
        ("link", "string"),
        ("direction", "string"),
        ("arguer_a", "string"),
        ("arguer_b", "string"),
        ("started_at", "timestamp"),
        ("completed_at", "timestamp"),
    ),
    primary_key=("judgement_id",),
)

# A typed projection of the succeeded judgements whose link is not "none": one
# row per judgement, with the ARGO local name of the link ("supports",
# "contradicts", "undermines") and all it traces to.
CLAIM_LINKS = _spec(
    "claim_links",
    (
        ("link_id", "string"),
        ("judgement_id", "string"),
        ("argo_name", "string"),
        # "a_to_b" | "b_to_a" | "both"
        ("direction", "string"),
        # "embedding_knn": a candidate of ``claim_pairs``
        ("match_method", "string"),
        ("match_score", "double"),
        ("pair_id", "string"),
        ("rule_id", "string"),
        ("model_id", "string"),
        ("prompt_id", "string"),
        ("claim_a_id", "string"),
        ("claim_b_id", "string"),
        ("paper_a_id", "string"),
        ("paper_b_id", "string"),
        ("chunk_a_id", "string"),
        ("chunk_b_id", "string"),
        ("quote_a", "string"),
        ("quote_b", "string"),
        # "this_paper" | "cited": who argues each claim, as the quote shows
        ("arguer_a", "string"),
        ("arguer_b", "string"),
        ("subject_match", "string"),
        ("target_match", "string"),
        ("linked_at", "timestamp"),
    ),
    primary_key=("link_id",),
)

# One row per claim the `arguments` prompt found in a chunk: who argues it
# (`this_paper`, `cited` with its citation as written, or `unattributed`), the
# argument (conclusion, premises, suppositions, status), the effect it states,
# and the claims it opposes. A typed projection of `extracted_items`; see
# `projection/arguments.py`. An empty `citation` is NULL, and so are `subject`,
# `direction` and `target` unless all three are given.
ARGUMENTS = _spec(
    "arguments",
    (
        ("argument_id", "string"),
        ("item_id", "string"),
        ("extraction_id", "string"),
        ("chunk_id", "string"),
        ("paper_id", "string"),
        ("prompt_id", "string"),
        ("model_id", "string"),
        ("arguer", "string"),
        ("citation", "string"),
        ("conclusion", "string"),
        ("quote", "string"),
        ("status", "string"),
        ("subject", "string"),
        ("direction", "string"),
        ("target", "string"),
        # [{"statement", "quote"}]
        ("premises", "json"),
        # ["..."]
        ("suppositions", "json"),
        # [{"claim", "link": "contradicts" | "undermines", "quote"}]
        ("opposes", "json"),
    ),
    primary_key=("argument_id",),
)

# Who argues a claim (#1263): one row per claim the pairing reads or will read,
# keyed by ``claim_id`` (``identity.claim_id``: a relation claim or a
# conditional statement of ``claims``, or a pass-1 argument). ``kind``: ``this_paper`` (the paper's authors),
# ``cited`` (the source the paper cites) or ``unattributed``. ``authors`` are
# the arguers when known: the paper's authors (``method`` ``openalex`` or
# ``pubmed``) or the cited work's (``reference_match``); else ``method`` is
# ``unresolved`` and ``unresolved_reason`` says why. ``digest`` is a hash of
# every other column but ``resolved_at``: a row is written again only when it
# changes. See ``disagreements/arguers.py``.
ARGUERS = _spec(
    "arguers",
    (
        ("claim_id", "string"),
        # "relation" | "argument" | "conditional"; the id of the row in that
        # source
        ("source", "string"),
        ("source_id", "string"),
        ("paper_id", "string"),
        ("chunk_id", "string"),
        ("model_id", "string"),
        ("kind", "string"),
        # Where the kind comes from: "arguments", "pair_judgements", or both
        ("kind_from", "string"),
        # How many succeeded pair judgements call the claim cited, and its
        # paper's own
        ("cited_votes", "integer"),
        ("this_paper_votes", "integer"),
        # For "cited": the citation as written, and how it is written
        # ("author_year", "numbered", "author_only", "empty")
        ("citation", "string"),
        ("citation_kind", "string"),
        # [{"surname", "year", "work_ids"}]: the works each reference matches
        ("references", "json"),
        ("cited_work_id", "string"),
        ("cited_work_title", "string"),
        ("cited_work_year", "integer"),
        # [{"name", "author_id", "orcid"}], in the source's order
        ("authors", "json"),
        # The names of ``authors``, joined with "; "
        ("author_names", "string"),
        # "openalex" | "pubmed" | "reference_match" | "unresolved"
        ("method", "string"),
        ("unresolved_reason", "string"),
        # The paper's PubMed PMID and OpenAlex work, when it has them
        ("pmid", "string"),
        ("paper_work_id", "string"),
        ("resolver", "string"),
        ("digest", "string"),
        ("resolved_at", "timestamp"),
    ),
    primary_key=("claim_id",),
)

PROJECTIONS = _spec(
    "projections",
    (
        # "graph" | "vector_chunks" | "vector_items" | "vector_claim_ends" |
        # "probabilistic_relations_v1" | "claims_<source>_<normalizer_id>" |
        # "arguments_v1" | "argo_claims_v1"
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
    CLAIMS,
    CLAIM_ENDS,
    CLAIM_PAIRS,
    PAIR_JUDGEMENTS,
    CLAIM_LINKS,
    ARGUMENTS,
    ARGUERS,
    PROJECTIONS,
    RUN_REQUESTS,
    INPUT_LOCATIONS,
    PIPELINES,
    APP_USERS,
    COLLECTION_SCHEDULES,
    COLLECTION_SCHEDULE_STATES,
)

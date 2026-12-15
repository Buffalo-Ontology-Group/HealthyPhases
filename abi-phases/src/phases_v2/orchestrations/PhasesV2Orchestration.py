"""Dagster jobs for the pipeline, and the sensor that picks up run requests.

Each stage is its own job so it can be run alone, plus a ``full_pipeline`` that
chains them in order. Every stage is idempotent, so re-running any of them —
alone or as part of the whole chain — is safe.

The sensor is what connects the app to the orchestrator. The app records a
pending ``run_requests`` row and stops; the sensor turns each pending row into
a ``RunRequest`` keyed on the request id. Dagster will not start a second run
for a run key it has already seen, so the sensor observing the same row twice
before the run appears cannot double-launch it — which is exactly why the
request id is the run key.

Note what the sensor does *not* do: it never marks a request running. The job
does that, so a sensor that crashes mid-evaluation cannot strand a request in a
state no run is working on.
"""

import dagster as dg
from naas_abi_core.orchestrations.DagsterOrchestration import DagsterOrchestration

SENSOR_INTERVAL_SECONDS = 30
REQUEST_TAG = "phases_v2/request_id"
#: Locations a request can only be run from with its source manifest.
MANIFEST_SOURCE = "dataset:"


def extraction_run_id(request_id: str, prompt_id: str) -> str:
    """The `extraction_runs.run_id` for one prompt of one request.

    A request covers several prompts and each produces its own extraction run,
    so the request id alone would collide on the run's primary key.
    """
    return f"{request_id}:{prompt_id}"


def _engine():
    """Reuse the engine loaded by ABI's Dagster entry point in this process."""
    # Import at execution time: the entry point also loads these definitions.
    from naas_abi_core.apps.dagster.dagster import engine

    return engine


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------


class RunConfig(dg.Config):
    """What a run is scoped to. Every field has a usable default."""

    locations: list[str] = ["papers"]
    chunker_id: str = ""
    prompt_ids: list[str] = []
    model_id: str = ""
    request_id: str = ""
    max_chunks: int | None = None


def _chunker(chunker_id: str):
    from phases_v2.chunking.chunkers import WINDOW_512_128
    from phases_v2.chunking.factory import resolve_chunker

    return resolve_chunker(chunker_id) if chunker_id else WINDOW_512_128


@dg.op
def ingest_papers_op(
    context: dg.OpExecutionContext, config: RunConfig, after: dict | None = None
) -> dict:
    from phases_v2.papers.factory import ingest_papers

    engine = _engine()
    artifacts = None
    if config.request_id:
        from phases_v2.datasets.row_store import DatasetRowStore
        from phases_v2.sources.phases_v2_sources import manifest_for

        artifacts = manifest_for(
            DatasetRowStore(engine.services.dataset), config.request_id
        )
    # A `dataset:` location (a PubMed search, a collection) names no storage
    # to scan: its request reads exactly the artifacts submitted with it.
    is_manifest_source = any(
        location.startswith(MANIFEST_SOURCE) for location in config.locations
    )
    if is_manifest_source and artifacts is None:
        raise dg.Failure(
            "The submitted source manifest is missing; refusing a storage scan"
        )
    report = (
        ingest_papers(
            engine,
            sorted({a["storage_prefix"] for a in artifacts}),
            artifacts=artifacts,
        )
        if artifacts is not None
        else ingest_papers(engine, config.locations)
    )
    context.log.info(
        f"ingested={report.ingested} skipped={report.skipped} failed={report.failed}"
    )
    for location, error in report.failed_locations.items():
        context.log.warning(f"Could not read ingestion location {location}: {error}")
    for paper, error in report.failed_papers.items():
        context.log.warning(f"Could not ingest paper {paper}: {error}")
    if report.failed:
        raise dg.Failure(
            f"Paper ingestion failed: {report.failed_locations} {report.failed_papers}"
        )
    return {
        "ingested": report.ingested,
        "skipped": report.skipped,
        "paper_ids": report.paper_ids,
    }


@dg.op
def chunk_papers_op(
    context: dg.OpExecutionContext, config: RunConfig, after: dict
) -> dict:
    from phases_v2.chunking.factory import chunk_corpus

    paper_ids = after.get("paper_ids")
    if config.request_id and paper_ids is None:
        raise ValueError("The request is missing its ingested document scope")
    report = chunk_corpus(
        _engine(), chunker=_chunker(config.chunker_id), paper_ids=paper_ids
    )
    context.log.info(
        f"papers_chunked={report.papers_chunked} chunks={report.chunks_written}"
    )
    return {"chunks_written": report.chunks_written, "paper_ids": paper_ids}


@dg.op
def run_extraction_op(
    context: dg.OpExecutionContext, config: RunConfig, after: dict
) -> dict:
    """Run every selected prompt over the corpus.

    One extraction run per prompt, so each is recorded and retried
    independently — a prompt whose model output cannot be parsed does not cost
    the others their results.
    """
    from phases_v2.extraction.factory import extract

    engine = _engine()
    workers = engine.modules["phases_v2"].configuration.extraction_workers
    context.log.info(f"Extraction worker pool size: {workers}")
    paper_ids = after.get("paper_ids")
    if config.request_id and paper_ids is None:
        raise ValueError("The request is missing its ingested document scope")
    totals = {"succeeded": 0, "failed": 0, "skipped": 0}
    for prompt_id in config.prompt_ids:
        report = extract(
            engine,
            workers=workers,
            model_id=config.model_id,
            prompt_id=prompt_id,
            chunker=_chunker(config.chunker_id),
            max_chunks=config.max_chunks,
            paper_ids=paper_ids,
            run_id=(
                extraction_run_id(config.request_id, prompt_id)
                if config.request_id
                else None
            ),
        )
        context.log.info(
            f"{prompt_id}: succeeded={report.succeeded} failed={report.failed} "
            f"skipped={report.skipped}"
        )
        totals["succeeded"] += report.succeeded
        totals["failed"] += report.failed
        totals["skipped"] += report.skipped

    context.log.info(f"{len(config.prompt_ids)} prompt(s): {totals}")
    return {**totals, "paper_ids": paper_ids}


@dg.op
def project_relations_op(context: dg.OpExecutionContext, after: dict) -> dict:
    from dataclasses import asdict

    from phases_v2.projection.factory import project_to_relations

    report = project_to_relations(_engine(), paper_ids=after.get("paper_ids"))
    context.log.info(f"Structured relations: {asdict(report)}")
    return {**asdict(report), "paper_ids": after.get("paper_ids")}


@dg.op
def project_graph_op(context: dg.OpExecutionContext, after: dict) -> dict:
    from phases_v2.projection.factory import project_to_graph

    report = project_to_graph(_engine(), paper_ids=after.get("paper_ids"))
    context.log.info(f"projected={report.projected}")
    return {"projected": report.projected, "paper_ids": after.get("paper_ids")}


@dg.op
def project_vectors_op(context: dg.OpExecutionContext, after: dict) -> dict:
    from phases_v2.projection.factory import project_to_vectors

    report = project_to_vectors(_engine(), paper_ids=after.get("paper_ids"))
    context.log.info(f"embedded={report.projected}")
    return {"embedded": report.projected, "paper_ids": after.get("paper_ids")}


@dg.op
def start_op() -> dict:
    """A no-op so a single-stage job can satisfy an ordering input."""
    return {}


@dg.job(name="phases_v2_backfill_probabilistic_relations")
def backfill_relations_job():
    project_relations_op(after=start_op())


@dg.job(name="phases_v2_ingest_papers")
def ingest_papers_job():
    ingest_papers_op(after=start_op())


@dg.job(name="phases_v2_chunk_papers")
def chunk_papers_job():
    chunk_papers_op(after=start_op())


@dg.job(
    name="phases_v2_run_extraction",
    # One extraction at a time per scope: concurrent runs over the same
    # chunk x model x prompt would both find the work outstanding and both
    # pay for it.
    tags={"dagster/concurrency_key": "phases_v2_extraction"},
)
def run_extraction_job():
    project_relations_op(after=run_extraction_op(after=start_op()))


@dg.job(name="phases_v2_project_graph")
def project_graph_job():
    project_graph_op(after=start_op())


@dg.job(name="phases_v2_project_vectors")
def project_vectors_job():
    project_vectors_op(after=start_op())


@dg.op
def complete_request_op(
    context: dg.OpExecutionContext, config: RunConfig, after: dict
) -> None:
    """Close out the request this run was started for, if there was one."""
    if not config.request_id:
        return
    from phases_v2.requests.domain import finish
    from phases_v2.requests.factory import request_store

    finish(request_store(_engine()), config.request_id)
    context.log.info(f"request {config.request_id} completed")


@dg.op
def claim_request_op(context: dg.OpExecutionContext, config: RunConfig) -> dict:
    """Mark the request running. The job owns this, not the sensor."""
    if config.request_id:
        from phases_v2.requests.domain import start
        from phases_v2.requests.factory import request_store

        start(request_store(_engine()), config.request_id, run_id=context.run_id)
    return {"claimed": bool(config.request_id)}


@dg.job(
    name="phases_v2_full_pipeline",
    tags={"dagster/concurrency_key": "phases_v2_extraction"},
)
def full_pipeline_job():
    """The stages, in order.

    Each op takes the previous one's output purely to establish the
    dependency. Without it Dagster sees five independent ops and runs them
    concurrently — which chunked a corpus before it was ingested, and had five
    processes contending for the same SQLite catalog.
    """
    claimed = claim_request_op()
    ingested = ingest_papers_op(after=claimed)
    chunked = chunk_papers_op(after=ingested)
    extracted = run_extraction_op(after=chunked)
    relations = project_relations_op(after=extracted)
    projected = project_graph_op(after=relations)
    embedded = project_vectors_op(after=projected)
    complete_request_op(after=embedded)


# --------------------------------------------------------------------------
# The sensor
# --------------------------------------------------------------------------


def build_run_requests(pending) -> list[dg.RunRequest]:
    """Turn pending request rows into Dagster run requests.

    Pure, so the mapping can be tested without an engine or a Dagster context.
    The run key is the request id: that is what makes a request produce exactly
    one run however often it is observed while pending.
    """
    return [
        dg.RunRequest(
            run_key=request.request_id,
            # Also a tag: a failed run is traced back through this without
            # having to parse its config.
            tags={REQUEST_TAG: request.request_id},
            run_config={
                "ops": {
                    op: {
                        "config": {
                            "locations": list(request.locations),
                            "chunker_id": request.chunker_id,
                            "prompt_ids": list(request.prompt_ids),
                            "model_id": request.model_id,
                            "request_id": request.request_id,
                        }
                    }
                    for op in (
                        "claim_request_op",
                        "ingest_papers_op",
                        "chunk_papers_op",
                        "run_extraction_op",
                        "complete_request_op",
                    )
                }
            },
        )
        for request in pending
    ]


@dg.sensor(
    name="phases_v2_run_request_sensor",
    job=full_pipeline_job,
    minimum_interval_seconds=SENSOR_INTERVAL_SECONDS,
    # On by default. Dagster leaves sensors stopped unless told otherwise, and
    # a stopped sensor makes the app look broken: a request is recorded, the
    # UI says pending, and nothing ever picks it up. This one only acts on
    # requests a user explicitly submitted, so it is not a schedule firing on
    # its own.
    default_status=dg.DefaultSensorStatus.RUNNING,
)
def run_request_sensor(context: dg.SensorEvaluationContext):
    from phases_v2.requests.factory import request_store

    engine = _engine()
    if not engine.services.dataset_available():
        return dg.SkipReason("no dataset service is configured")

    pending = request_store(engine).pending()
    if not pending:
        return dg.SkipReason("no pending run requests")

    context.log.info(f"{len(pending)} pending run request(s)")
    return build_run_requests(pending)


def request_id_of(tags: dict) -> str | None:
    """The request a run was started for, if any."""
    return tags.get(REQUEST_TAG) or None


@dg.run_failure_sensor(
    name="phases_v2_run_failure_sensor",
    monitored_jobs=[full_pipeline_job],
    default_status=dg.DefaultSensorStatus.RUNNING,
)
def run_failure_sensor(context: dg.RunFailureSensorContext):
    """Mark a request failed when its run does.

    Without this a failed run leaves its request `running` forever: the sensor
    will not re-emit it (the run key is spent) and nothing else would move it.
    A failed request is deliberately not made pending again — retrying is a new
    request, so a permanently broken configuration cannot loop.
    """
    request_id = request_id_of(dict(context.dagster_run.tags))
    if not request_id:
        return

    from phases_v2.requests.factory import request_store

    engine = _engine()
    if not engine.services.dataset_available():
        return
    record_failure(
        request_store(engine),
        request_id,
        context.failure_event.message or "the run failed",
    )


def record_failure(store, request_id: str, error: str) -> bool:
    """Mark the request failed. False when it had already ended.

    Something can record the end of the request first, for example a
    collection schedule that found its run lost: that end stands, and the
    failure sensor's tick does not fail on it.
    """
    from phases_v2.requests.domain import mark_failed
    from phases_v2.requests.interfaces import InvalidTransition

    try:
        mark_failed(store, request_id, error)
    except InvalidTransition:
        return False
    return True


# --------------------------------------------------------------------------
# Collection schedules
# --------------------------------------------------------------------------

#: Names the run of a schedule that a refresh job works for.
SCHEDULE_CYCLE_TAG = "phases_v2/schedule_cycle"
SCHEDULE_TAG = "phases_v2/schedule_id"


class ScheduleRefreshConfig(dg.Config):
    schedule_id: str
    cycle_id: str


@dg.op
def refresh_schedule_op(
    context: dg.OpExecutionContext, config: ScheduleRefreshConfig
) -> None:
    """Add the new PMC papers of the schedule's search and queue their downloads."""
    from phases_v2.collection_schedules.factory import schedule_cycle

    state = schedule_cycle(_engine()).refresh(config.schedule_id, config.cycle_id)
    if state is None:
        context.log.info("The run is no longer at its refresh step: nothing to do")
        return
    context.log.info(
        f"Schedule {config.schedule_id}: {state.status}; matches={state.matches} "
        f"added={state.members_added} downloads={state.downloads_queued} "
        f"waiting_for_retry={state.waiting_for_retry} {state.error}"
    )


@dg.job(name="phases_v2_collection_schedule_refresh")
def schedule_refresh_job():
    refresh_schedule_op()


def build_schedule_run_requests(launches) -> list[dg.RunRequest]:
    """One refresh job per run of a schedule: the cycle id is the run key."""
    return [
        dg.RunRequest(
            run_key=launch.cycle_id,
            tags={
                SCHEDULE_CYCLE_TAG: launch.cycle_id,
                SCHEDULE_TAG: launch.schedule_id,
            },
            run_config={
                "ops": {
                    "refresh_schedule_op": {
                        "config": {
                            "schedule_id": launch.schedule_id,
                            "cycle_id": launch.cycle_id,
                        }
                    }
                }
            },
        )
        for launch in launches
    ]


@dg.sensor(
    name="phases_v2_collection_schedule_sensor",
    job=schedule_refresh_job,
    minimum_interval_seconds=SENSOR_INTERVAL_SECONDS,
    # On by default, like the request sensor: it acts only on schedules that
    # users added, and a stopped sensor leaves them due for ever.
    default_status=dg.DefaultSensorStatus.RUNNING,
)
def collection_schedule_sensor(context: dg.SensorEvaluationContext):
    """Move one collection schedule on by one step; see ``collection_schedules``."""
    from phases_v2.collection_schedules.factory import schedule_cycle

    engine = _engine()
    if not engine.services.dataset_available():
        return dg.SkipReason("no dataset service is configured")
    launches = schedule_cycle(engine, context.instance).tick()
    if not launches:
        return dg.SkipReason("no schedule refresh to start")
    return build_schedule_run_requests(launches)


@dg.op
def refresh_vector_metadata_op(context: dg.OpExecutionContext):
    from phases_v2.projection.factory import refresh_vector_metadata

    updated = refresh_vector_metadata(_engine())
    context.log.info(f"Updated search metadata on {updated} existing vectors")
    context.add_output_metadata({"vectors_updated": updated})


@dg.job(name="phases_v2_refresh_vector_metadata")
def refresh_vector_metadata_job():
    refresh_vector_metadata_op()


#: Dagster's run queue starts one run with this tag at a time (see
#: ``.deploy/docker/dagster/dagster.yaml``): a clustering run holds a few GB
#: and uses a CPU for most of an hour.
TERM_CLUSTERING_TAG = "phases_v2/term_clustering"
#: The ``term_cluster_requests`` row a clustering run was started for.
TERM_REQUEST_TAG = "phases_v2/term_clustering_request"


class TermClusteringConfig(dg.Config):
    """One clustering run. Empty or None fields take the defaults of
    ``phases_v2.term_clustering.factory.run_inputs``."""

    collection_id: str
    model_id: str = ""
    prompt_id: str = ""
    chunker_id: str = ""
    min_cluster_size: int | None = None
    snapshot: int | None = None
    max_cost_usd: float = 20.0
    requested_by: str = ""
    #: The app's request this run is for; empty for a run started by hand.
    request_id: str = ""


@dg.op
def term_clustering_op(
    context: dg.OpExecutionContext, config: TermClusteringConfig
) -> dict:
    """Make the run. For a request of the app, move the request to running
    first, then to succeeded with the run id written, or to failed with the
    error."""
    from phases_v2.term_clustering import factory, launch

    engine = _engine()
    requests = factory.request_store(engine) if config.request_id else None
    if requests is not None:
        # Outside the try: a request another job took is not this job's to fail.
        launch.start(requests, config.request_id, dagster_run_id=context.run_id)
    try:
        inputs = factory.run_inputs(
            config.collection_id,
            model_id=config.model_id or None,
            prompt_id=config.prompt_id or None,
            min_cluster_size=config.min_cluster_size,
            snapshot=config.snapshot,
            max_cost_usd=config.max_cost_usd,
            requested_by=config.requested_by or None,
            chunker_id=config.chunker_id or None,
        )
        report = factory.run(engine, inputs, log=context.log.info)
    except Exception as error:
        if requests is not None:
            record_term_failure(requests, config.request_id, failure_message(error))
        raise
    if requests is not None:
        launch.finish(requests, config.request_id, run_id=report.run_id)
    context.add_output_metadata(
        {
            "run_id": report.run_id,
            "written": report.written,
            "embedded": report.embedded,
            "snapshot": report.plan.snapshot,
        }
    )
    return {"run_id": report.run_id, "written": report.written}


@dg.job(name="phases_v2_term_clustering", tags={TERM_CLUSTERING_TAG: "run"})
def term_clustering_job():
    term_clustering_op()


def failure_message(error: Exception) -> str:
    """What a failed request shows. The refusals of a run explain
    themselves; any other error keeps its type."""
    from phases_v2.term_clustering.interfaces import (
        CostAboveLimit,
        RunInProgress,
        SelectionError,
    )

    if isinstance(error, (CostAboveLimit, RunInProgress, SelectionError)):
        return str(error)
    return f"{type(error).__name__}: {error}"


def record_term_failure(store, request_id: str, error: str) -> bool:
    """Mark the clustering request failed. False when it had already ended."""
    from phases_v2.term_clustering.interfaces import InvalidTransition
    from phases_v2.term_clustering.launch import mark_failed

    try:
        mark_failed(store, request_id, error)
    except InvalidTransition:
        return False
    return True


def build_term_clustering_run_requests(pending) -> list[dg.RunRequest]:
    """One clustering job per pending request; the request id is the run key,
    so a request seen two times starts one run."""
    return [
        dg.RunRequest(
            run_key=request.request_id,
            tags={TERM_REQUEST_TAG: request.request_id},
            run_config={
                "ops": {
                    "term_clustering_op": {
                        "config": {
                            "collection_id": request.collection_id,
                            "model_id": request.model_id,
                            "prompt_id": request.prompt_id,
                            "chunker_id": request.chunker_id,
                            "min_cluster_size": request.min_cluster_size,
                            # The run reads what the estimate read.
                            "snapshot": request.snapshot,
                            "max_cost_usd": request.max_cost_usd,
                            "requested_by": request.requested_by or "",
                            "request_id": request.request_id,
                        }
                    }
                }
            },
        )
        for request in pending
    ]


@dg.sensor(
    name="phases_v2_term_clustering_request_sensor",
    job=term_clustering_job,
    minimum_interval_seconds=SENSOR_INTERVAL_SECONDS,
    # On by default, like the run request sensor: it acts only on runs a
    # member started from the Terms section.
    default_status=dg.DefaultSensorStatus.RUNNING,
)
def term_clustering_request_sensor(context: dg.SensorEvaluationContext):
    from phases_v2.term_clustering.factory import request_store, result_store
    from phases_v2.term_clustering.launch import expire_stale

    engine = _engine()
    if not engine.services.dataset_available():
        return dg.SkipReason("no dataset service is configured")
    requests = request_store(engine)
    # A deploy stops a job with no end status, and no sensor sees it: end
    # its request here, so Runs and the Terms form stop showing it running.
    for request_id in expire_stale(requests, result_store(engine)):
        context.log.warning(
            f"term clustering request {request_id} had no end status after "
            "the timeout; marked stopped"
        )
    pending = requests.pending()
    if not pending:
        return dg.SkipReason("no pending term clustering requests")
    context.log.info(f"{len(pending)} pending term clustering request(s)")
    return build_term_clustering_run_requests(pending)


@dg.run_failure_sensor(
    name="phases_v2_term_clustering_failure_sensor",
    monitored_jobs=[term_clustering_job],
    default_status=dg.DefaultSensorStatus.RUNNING,
)
def term_clustering_failure_sensor(context: dg.RunFailureSensorContext):
    """Mark a clustering request failed when its run fails outside the op
    (the op marks the failures it sees itself)."""
    settle_term_request(
        context.dagster_run,
        context.failure_event.message or "the run failed",
        context.log,
    )


@dg.run_status_sensor(
    name="phases_v2_term_clustering_cancel_sensor",
    run_status=dg.DagsterRunStatus.CANCELED,
    monitored_jobs=[term_clustering_job],
    default_status=dg.DefaultSensorStatus.RUNNING,
)
def term_clustering_cancel_sensor(context: dg.RunStatusSensorContext):
    """Mark a clustering request failed when its run is cancelled: the op
    does not get to record it."""
    from phases_v2.term_clustering.launch import CANCELED_MESSAGE

    settle_term_request(context.dagster_run, CANCELED_MESSAGE, context.log)


def settle_term_request(dagster_run, error: str, log=None, engine=None) -> str:
    """End the request of a clustering job that failed or was cancelled, if
    it is that job's request (see ``launch.settle``)."""
    from phases_v2.term_clustering.launch import SETTLED_IGNORED, settle

    request_id = dict(dagster_run.tags).get(TERM_REQUEST_TAG)
    if not request_id:
        return SETTLED_IGNORED
    from phases_v2.term_clustering.factory import request_store, result_store

    engine = engine or _engine()
    if not engine.services.dataset_available():
        return SETTLED_IGNORED
    done = settle(
        request_store(engine),
        result_store(engine),
        request_id,
        dagster_run_id=dagster_run.run_id,
        error=error,
    )
    if log is not None:
        log.info(f"term clustering request {request_id}: {done}")
    return done


class PhasesV2Orchestration(DagsterOrchestration):
    @classmethod
    def New(cls) -> "PhasesV2Orchestration":
        return cls(
            definitions=dg.Definitions(
                jobs=[
                    ingest_papers_job,
                    chunk_papers_job,
                    run_extraction_job,
                    project_graph_job,
                    backfill_relations_job,
                    project_vectors_job,
                    refresh_vector_metadata_job,
                    full_pipeline_job,
                    schedule_refresh_job,
                    term_clustering_job,
                ],
                sensors=[
                    run_request_sensor,
                    run_failure_sensor,
                    collection_schedule_sensor,
                    term_clustering_request_sensor,
                    term_clustering_failure_sensor,
                    term_clustering_cancel_sensor,
                ],
            )
        )

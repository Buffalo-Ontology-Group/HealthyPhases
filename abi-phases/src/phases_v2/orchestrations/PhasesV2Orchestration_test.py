"""The Dagster definitions and the sensor's request mapping.

The mapping is tested as a pure function: it is the part that carries the
exactly-once guarantee, and it should not need a running Dagster to check.
"""

import sys
from datetime import UTC, datetime
from importlib import import_module
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import dagster as dg
import pytest

from phases_v2.orchestrations.PhasesV2Orchestration import (
    PhasesV2Orchestration,
    build_run_requests,
    full_pipeline_job,
)
from phases_v2.requests.interfaces import PENDING, RunRequest


def _request(request_id="req-1"):
    return RunRequest(
        request_id=request_id,
        status=PENDING,
        locations=["papers"],
        chunker_id="window_1_abc",
        prompt_ids=["claims_abc", "other_prompt"],
        model_id="openai/gpt-4.1-mini",
        requested_at=datetime.now(UTC),
    )


def test_engine_access_reuses_the_bootstrapped_instance(monkeypatch):
    from phases_v2.orchestrations.PhasesV2Orchestration import _engine

    entrypoint = ModuleType("naas_abi_core.apps.dagster.dagster")
    entrypoint.engine = object()
    monkeypatch.setitem(sys.modules, entrypoint.__name__, entrypoint)
    constructor = Mock(side_effect=AssertionError("Engine must not be rebuilt"))
    monkeypatch.setattr(
        import_module("naas_abi_core.engine.Engine"), "Engine", constructor
    )

    assert _engine() is entrypoint.engine
    assert _engine() is entrypoint.engine
    constructor.assert_not_called()


def test_prompts_and_sensor_ticks_share_the_bootstrapped_engine(monkeypatch):
    from phases_v2.orchestrations.PhasesV2Orchestration import (
        RunConfig,
        run_extraction_op,
        run_request_sensor,
    )

    entrypoint = ModuleType("naas_abi_core.apps.dagster.dagster")
    available = Mock(return_value=False)
    entrypoint.engine = SimpleNamespace(
        services=SimpleNamespace(dataset_available=available),
        modules={
            "phases_v2": SimpleNamespace(
                configuration=SimpleNamespace(extraction_workers=7)
            )
        },
    )
    monkeypatch.setitem(sys.modules, entrypoint.__name__, entrypoint)
    extract = Mock(return_value=SimpleNamespace(succeeded=1, failed=0, skipped=0))
    monkeypatch.setattr("phases_v2.extraction.factory.extract", extract)

    with dg.build_op_context() as context:
        totals = run_extraction_op(
            context, RunConfig(prompt_ids=["first", "second"]), after={}
        )
    with dg.build_sensor_context() as context:
        assert isinstance(run_request_sensor(context), dg.SkipReason)
        assert isinstance(run_request_sensor(context), dg.SkipReason)

    assert totals == {"succeeded": 2, "failed": 0, "skipped": 0, "paper_ids": None}
    assert [call.args[0] for call in extract.call_args_list] == [
        entrypoint.engine,
        entrypoint.engine,
    ]
    assert [call.kwargs["prompt_id"] for call in extract.call_args_list] == [
        "first",
        "second",
    ]
    assert all(call.kwargs["workers"] == 7 for call in extract.call_args_list)
    assert available.call_count == 2


def test_the_definitions_expose_every_stage_and_the_pipeline():
    definitions = PhasesV2Orchestration.New().definitions

    names = {job.name for job in definitions.jobs}
    assert names == {
        "phases_v2_ingest_papers",
        "phases_v2_chunk_papers",
        "phases_v2_run_extraction",
        "phases_v2_project_graph",
        "phases_v2_backfill_probabilistic_relations",
        "phases_v2_project_vectors",
        "phases_v2_refresh_vector_metadata",
        "phases_v2_full_pipeline",
        "phases_v2_collection_schedule_refresh",
        "phases_v2_term_clustering",
    }


def test_the_sensor_is_registered_against_the_full_pipeline():
    definitions = PhasesV2Orchestration.New().definitions

    names = {sensor.name for sensor in definitions.sensors}
    assert "phases_v2_run_request_sensor" in names


def test_the_run_key_is_the_request_id():
    # This is the exactly-once guarantee: Dagster will not start a second run
    # for a run key it has already seen.
    [run_request] = build_run_requests([_request("req-1")])

    assert run_request.run_key == "req-1"


def test_observing_the_same_request_twice_yields_the_same_run_key():
    request = _request("req-1")

    first = build_run_requests([request])[0]
    second = build_run_requests([request])[0]

    assert first.run_key == second.run_key


def test_several_pending_requests_each_get_their_own_run():
    requests = build_run_requests([_request("a"), _request("b")])

    assert [r.run_key for r in requests] == ["a", "b"]


def test_the_selected_inputs_reach_every_op_that_needs_them():
    [run_request] = build_run_requests([_request()])

    ops = run_request.run_config["ops"]
    for op in ("ingest_papers_op", "chunk_papers_op", "run_extraction_op"):
        assert ops[op]["config"]["locations"] == ["papers"]
        assert ops[op]["config"]["model_id"] == "openai/gpt-4.1-mini"
        assert ops[op]["config"]["prompt_ids"] == ["claims_abc", "other_prompt"]
        assert ops[op]["config"]["chunker_id"] == "window_1_abc"


def test_the_request_id_is_carried_so_the_job_can_close_it_out():
    [run_request] = build_run_requests([_request("req-9")])

    ops = run_request.run_config["ops"]
    assert ops["claim_request_op"]["config"]["request_id"] == "req-9"
    assert ops["complete_request_op"]["config"]["request_id"] == "req-9"


def test_no_pending_requests_produce_no_runs():
    assert build_run_requests([]) == []


def test_extraction_and_the_pipeline_share_a_concurrency_key():
    # Two runs over the same scope would both find the work outstanding and
    # both pay a model for it.
    assert full_pipeline_job.tags["dagster/concurrency_key"] == "phases_v2_extraction"


def test_the_run_config_is_accepted_by_the_job():
    # A config the job rejects would fail at launch, after the sensor has
    # already consumed the run key.
    [run_request] = build_run_requests([_request()])

    result = dg.validate_run_config(full_pipeline_job, run_request.run_config)

    # Validate without starting the engine or contacting production services.
    assert result is not None


def test_the_request_id_travels_as_a_run_tag_too():
    from phases_v2.orchestrations.PhasesV2Orchestration import REQUEST_TAG

    [run_request] = build_run_requests([_request("req-7")])

    assert run_request.tags[REQUEST_TAG] == "req-7"


def test_a_failed_run_can_be_traced_back_to_its_request():
    from phases_v2.orchestrations.PhasesV2Orchestration import (
        REQUEST_TAG,
        request_id_of,
    )

    assert request_id_of({REQUEST_TAG: "req-7"}) == "req-7"


def test_a_run_started_by_hand_has_no_request_to_fail():
    from phases_v2.orchestrations.PhasesV2Orchestration import request_id_of

    assert request_id_of({}) is None
    assert request_id_of({"other": "tag"}) is None


def test_the_failure_sensor_is_registered():
    definitions = PhasesV2Orchestration.New().definitions

    assert {s.name for s in definitions.sensors} == {
        "phases_v2_run_request_sensor",
        "phases_v2_run_failure_sensor",
        "phases_v2_collection_schedule_sensor",
        "phases_v2_term_clustering_request_sensor",
        "phases_v2_term_clustering_failure_sensor",
        "phases_v2_term_clustering_cancel_sensor",
    }


def test_each_prompt_of_a_request_gets_its_own_extraction_run_id():
    # `extraction_runs.run_id` is the primary key, so the request id alone
    # would make several prompts collide onto one row.
    from phases_v2.orchestrations.PhasesV2Orchestration import extraction_run_id

    first = extraction_run_id("req-1", "solitude_what_aaa")
    second = extraction_run_id("req-1", "solitude_causes_bbb")

    assert first != second
    assert first.startswith("req-1")


def test_the_run_carries_every_selected_prompt():
    [run_request] = build_run_requests([_request()])

    config = run_request.run_config["ops"]["run_extraction_op"]["config"]
    assert config["prompt_ids"] == ["claims_abc", "other_prompt"]


def test_the_sensors_are_running_by_default():
    # Dagster leaves sensors stopped unless told otherwise. A stopped request
    # sensor makes the app look broken: the request is recorded, the UI says
    # pending, and nothing ever picks it up.
    import dagster as dg

    definitions = PhasesV2Orchestration.New().definitions

    for sensor in definitions.sensors:
        assert sensor.default_status == dg.DefaultSensorStatus.RUNNING, sensor.name


def test_the_pipeline_stages_run_in_order_not_in_parallel():
    # Dagster infers concurrency from the dependency graph. Without an explicit
    # chain it ran all five stages at once: chunking found no papers because
    # ingestion had not finished, and five processes contended for one SQLite
    # catalog.
    deps = full_pipeline_job.graph.dependencies

    def upstream(node_name):
        for node, inputs in deps.items():
            if node.name == node_name:
                return {dep.node for dep in inputs.values()}
        return set()

    assert upstream("ingest_papers_op") == {"claim_request_op"}
    assert upstream("chunk_papers_op") == {"ingest_papers_op"}
    assert upstream("run_extraction_op") == {"chunk_papers_op"}
    assert upstream("project_relations_op") == {"run_extraction_op"}
    assert upstream("project_graph_op") == {"project_relations_op"}
    assert upstream("project_vectors_op") == {"project_graph_op"}
    assert upstream("complete_request_op") == {"project_vectors_op"}


def test_no_stage_is_left_without_an_upstream_dependency():
    # A stage with no upstream would run immediately, in parallel with the rest.
    graph = full_pipeline_job.graph
    nodes = {n.name for n in graph.nodes}
    with_upstream = {node.name for node, inputs in graph.dependencies.items() if inputs}

    assert nodes - with_upstream == {"claim_request_op"}


def test_requested_pipeline_carries_empty_scope_without_falling_back_to_corpus(
    monkeypatch,
):
    from phases_v2.orchestrations.PhasesV2Orchestration import (
        RunConfig,
        chunk_papers_op,
        run_extraction_op,
    )

    module = import_module("phases_v2.orchestrations.PhasesV2Orchestration")
    engine = SimpleNamespace(
        modules={
            "phases_v2": SimpleNamespace(
                configuration=SimpleNamespace(extraction_workers=1)
            )
        }
    )
    monkeypatch.setattr(module, "_engine", lambda: engine)
    chunk = Mock(return_value=SimpleNamespace(papers_chunked=0, chunks_written=0))
    extract = Mock(return_value=SimpleNamespace(succeeded=0, failed=0, skipped=0))
    monkeypatch.setattr("phases_v2.chunking.factory.chunk_corpus", chunk)
    monkeypatch.setattr("phases_v2.extraction.factory.extract", extract)
    config = RunConfig(request_id="requested", prompt_ids=["custom"])
    with dg.build_op_context() as context:
        chunked = chunk_papers_op(context, config, after={"paper_ids": []})
        run_extraction_op(context, config, after=chunked)
    assert chunk.call_args.kwargs["paper_ids"] == []
    assert extract.call_args.kwargs["paper_ids"] == []


def test_requested_pipeline_refuses_missing_document_scope(monkeypatch):
    import pytest

    from phases_v2.orchestrations.PhasesV2Orchestration import (
        RunConfig,
        chunk_papers_op,
    )

    chunk = Mock()
    monkeypatch.setattr("phases_v2.chunking.factory.chunk_corpus", chunk)
    with dg.build_op_context() as context, pytest.raises(ValueError, match="scope"):
        chunk_papers_op(context, RunConfig(request_id="requested"), after={})
    chunk.assert_not_called()


def test_pipeline_carries_selected_paper_ids_to_each_stage(monkeypatch):
    from phases_v2.orchestrations.PhasesV2Orchestration import (
        RunConfig,
        chunk_papers_op,
        project_graph_op,
        project_relations_op,
        project_vectors_op,
        run_extraction_op,
    )

    monkeypatch.setattr(
        "phases_v2.orchestrations.PhasesV2Orchestration._engine",
        lambda: SimpleNamespace(
            modules={
                "phases_v2": SimpleNamespace(
                    configuration=SimpleNamespace(extraction_workers=1)
                )
            }
        ),
    )
    chunk = Mock(return_value=SimpleNamespace(papers_chunked=1, chunks_written=1))
    extract = Mock(return_value=SimpleNamespace(succeeded=1, failed=0, skipped=0))
    from phases_v2.projection.probabilistic import BackfillReport

    relations = Mock(return_value=BackfillReport(projected=1))
    monkeypatch.setattr("phases_v2.projection.factory.project_to_relations", relations)
    graph = Mock(return_value=SimpleNamespace(projected=1))
    vectors = Mock(return_value=SimpleNamespace(projected=1))
    monkeypatch.setattr("phases_v2.chunking.factory.chunk_corpus", chunk)
    monkeypatch.setattr("phases_v2.extraction.factory.extract", extract)
    monkeypatch.setattr("phases_v2.projection.factory.project_to_graph", graph)
    monkeypatch.setattr("phases_v2.projection.factory.project_to_vectors", vectors)
    config = RunConfig(prompt_ids=["prompt"])
    with dg.build_op_context() as context:
        after = chunk_papers_op(context, config, after={"paper_ids": ["selected"]})
        after = run_extraction_op(context, config, after=after)
        after = project_relations_op(context, after=after)
        after = project_graph_op(context, after=after)
        project_vectors_op(context, after=after)
    for operation in (chunk, extract, relations, graph, vectors):
        assert operation.call_args.kwargs["paper_ids"] == ["selected"]


@pytest.mark.parametrize(
    "location", ["dataset:pubmed:query", "dataset:collection:collection-id"]
)
def test_missing_source_manifest_cannot_fall_back_to_a_storage_scan(
    monkeypatch, location
):
    from phases_v2.orchestrations.PhasesV2Orchestration import (
        RunConfig,
        ingest_papers_op,
    )

    engine = SimpleNamespace(services=SimpleNamespace(dataset=object()))
    monkeypatch.setattr(
        "phases_v2.orchestrations.PhasesV2Orchestration._engine", lambda: engine
    )
    monkeypatch.setattr(
        "phases_v2.sources.phases_v2_sources.manifest_for", lambda *args: None
    )
    ingest = Mock()
    monkeypatch.setattr("phases_v2.papers.factory.ingest_papers", ingest)
    with (
        dg.build_op_context() as context,
        pytest.raises(dg.Failure, match="manifest is missing"),
    ):
        ingest_papers_op(context, RunConfig(request_id="request", locations=[location]))
    ingest.assert_not_called()


def test_a_collection_request_ingests_only_its_manifest(monkeypatch):
    from phases_v2.orchestrations.PhasesV2Orchestration import (
        RunConfig,
        ingest_papers_op,
    )

    engine = SimpleNamespace(services=SimpleNamespace(dataset=object()))
    manifest = [
        {"storage_prefix": "phases_v2/mine", "storage_key": "a.pdf"},
        {"storage_prefix": "pubmed/papers", "storage_key": "1.pdf"},
    ]
    monkeypatch.setattr(
        "phases_v2.orchestrations.PhasesV2Orchestration._engine", lambda: engine
    )
    monkeypatch.setattr(
        "phases_v2.sources.phases_v2_sources.manifest_for", lambda *args: manifest
    )
    ingest = Mock(
        return_value=SimpleNamespace(
            ingested=2,
            skipped=0,
            failed=0,
            paper_ids=["a", "b"],
            failed_locations={},
            failed_papers={},
        )
    )
    monkeypatch.setattr("phases_v2.papers.factory.ingest_papers", ingest)
    with dg.build_op_context() as context:
        result = ingest_papers_op(
            context,
            RunConfig(request_id="request", locations=["dataset:collection:c"]),
        )
    assert ingest.call_args.args[1] == ["phases_v2/mine", "pubmed/papers"]
    assert ingest.call_args.kwargs["artifacts"] == manifest
    assert result["paper_ids"] == ["a", "b"]


# -- collection schedules ------------------------------------------------------


def test_a_schedule_refresh_is_keyed_and_tagged_by_its_run():
    from phases_v2.collection_schedules.interfaces import Launch
    from phases_v2.orchestrations.PhasesV2Orchestration import (
        SCHEDULE_CYCLE_TAG,
        SCHEDULE_TAG,
        build_schedule_run_requests,
        schedule_refresh_job,
    )

    [run_request] = build_schedule_run_requests([Launch("sched-1", "cycle-1")])

    # Asked again at each tick, the refresh starts once per run.
    assert run_request.run_key == "cycle-1"
    assert run_request.tags == {SCHEDULE_CYCLE_TAG: "cycle-1", SCHEDULE_TAG: "sched-1"}
    assert dg.validate_run_config(schedule_refresh_job, run_request.run_config)


def test_the_schedule_sensor_moves_the_cycle_on_with_the_dagster_instance(
    monkeypatch,
):
    from phases_v2.collection_schedules.interfaces import Launch
    from phases_v2.orchestrations.PhasesV2Orchestration import (
        ScheduleRefreshConfig,
        collection_schedule_sensor,
        refresh_schedule_op,
    )

    entrypoint = ModuleType("naas_abi_core.apps.dagster.dagster")
    entrypoint.engine = SimpleNamespace(
        services=SimpleNamespace(dataset_available=lambda: True)
    )
    monkeypatch.setitem(sys.modules, entrypoint.__name__, entrypoint)
    built = []
    cycle = Mock()
    cycle.tick.side_effect = [[Launch("sched-1", "cycle-1")], []]
    cycle.refresh.return_value = None

    def schedule_cycle(engine, instance=None):
        built.append((engine, instance))
        return cycle

    monkeypatch.setattr(
        "phases_v2.collection_schedules.factory.schedule_cycle", schedule_cycle
    )

    with dg.build_sensor_context(instance=dg.DagsterInstance.ephemeral()) as context:
        [run_request] = collection_schedule_sensor(context)
        assert isinstance(collection_schedule_sensor(context), dg.SkipReason)
        assert built[0] == (entrypoint.engine, context.instance)
    assert run_request.run_key == "cycle-1"

    with dg.build_op_context() as context:
        refresh_schedule_op(
            context, ScheduleRefreshConfig(schedule_id="sched-1", cycle_id="cycle-1")
        )
    cycle.refresh.assert_called_once_with("sched-1", "cycle-1")
    assert built[-1] == (entrypoint.engine, None)


def test_the_failure_sensor_accepts_a_request_that_already_ended():
    from phases_v2.orchestrations.PhasesV2Orchestration import record_failure
    from phases_v2.requests.domain import mark_failed, submit
    from phases_v2.requests.fakes import FakeRequestStore

    store = FakeRequestStore()
    request = submit(
        store,
        locations=["dataset:collection:c1"],
        chunker_id="window_1_abc",
        prompt_ids=["claims_abc"],
        model_id="openai/gpt-4.1-mini",
    )
    mark_failed(store, request.request_id, "lost during a deploy")

    assert record_failure(store, request.request_id, "the run failed") is False
    assert store.get(request.request_id).error == "lost during a deploy"

    other = submit(
        store,
        locations=["dataset:collection:c1"],
        chunker_id="window_1_abc",
        prompt_ids=["claims_abc"],
        model_id="openai/gpt-4.1-mini",
    )
    assert record_failure(store, other.request_id, "the run failed") is True
    assert store.get(other.request_id).error == "the run failed"


def test_one_term_clustering_run_at_a_time():
    import pathlib

    import yaml

    from phases_v2.orchestrations.PhasesV2Orchestration import (
        TERM_CLUSTERING_TAG,
        term_clustering_job,
    )

    assert term_clustering_job.tags[TERM_CLUSTERING_TAG]
    config = pathlib.Path(__file__).parents[3] / ".deploy/docker/dagster/dagster.yaml"
    limits = yaml.safe_load(config.read_text())["run_queue"]["tag_concurrency_limits"]
    assert {"key": TERM_CLUSTERING_TAG, "limit": 1} in limits


def test_the_term_clustering_job_runs_the_inputs_it_is_given(monkeypatch):
    from phases_v2.orchestrations import PhasesV2Orchestration as orchestration
    from phases_v2.term_clustering import factory

    engine = object()
    seen = {}

    def run(given_engine, inputs, log):
        seen["engine"], seen["inputs"] = given_engine, inputs
        log("running")
        return SimpleNamespace(
            run_id="terms_x", written=True, embedded=3, plan=SimpleNamespace(snapshot=9)
        )

    monkeypatch.setattr(orchestration, "_engine", lambda: engine)
    monkeypatch.setattr(factory, "run", run)
    monkeypatch.setattr(factory, "current_conditional_prompt", lambda: "cond_1")

    result = orchestration.term_clustering_job.execute_in_process(
        run_config={
            "ops": {
                "term_clustering_op": {
                    "config": {"collection_id": "solitude", "min_cluster_size": 25}
                }
            }
        }
    )

    assert result.success
    assert result.output_for_node("term_clustering_op") == {
        "run_id": "terms_x",
        "written": True,
    }
    inputs = seen["inputs"]
    assert seen["engine"] is engine
    assert (inputs.collection_id, inputs.prompt_id) == ("solitude", "cond_1")
    assert inputs.model_id == "openai/gpt-4.1-mini"
    assert inputs.parameters.min_cluster_size == 25
    assert inputs.snapshot is None and inputs.max_cost_usd == 20.0


def _clustering_request(**changes):
    from phases_v2.term_clustering.interfaces import PENDING, ClusteringRequest

    values = dict(
        request_id="req-1",
        status=PENDING,
        collection_id="solitude",
        model_id="openai/gpt-4.1-mini",
        prompt_id="cond_1",
        chunker_id="window_1_abc",
        min_cluster_size=25,
        max_cost_usd=20.0,
        snapshot=217591,
        planned_run_id="terms_planned",
        requested_by="user-1",
        requested_at=datetime(2026, 12, 15, tzinfo=UTC),
    )
    values.update(changes)
    return ClusteringRequest(**values)


def test_a_pending_clustering_request_becomes_one_run_at_its_snapshot():
    from phases_v2.orchestrations.PhasesV2Orchestration import (
        TERM_REQUEST_TAG,
        TermClusteringConfig,
        build_term_clustering_run_requests,
    )

    [run_request] = build_term_clustering_run_requests([_clustering_request()])

    assert run_request.run_key == "req-1"
    assert run_request.tags[TERM_REQUEST_TAG] == "req-1"
    config = run_request.run_config["ops"]["term_clustering_op"]["config"]
    assert config["snapshot"] == 217591 and config["min_cluster_size"] == 25
    assert config["request_id"] == "req-1" and config["requested_by"] == "user-1"
    # The job accepts the config the sensor builds.
    TermClusteringConfig(**config)


def _run_requested_job(monkeypatch, store, run):
    from phases_v2.orchestrations import PhasesV2Orchestration as orchestration
    from phases_v2.term_clustering import factory

    monkeypatch.setattr(orchestration, "_engine", lambda: object())
    monkeypatch.setattr(factory, "run", run)
    monkeypatch.setattr(factory, "request_store", lambda engine: store)
    return orchestration.term_clustering_job.execute_in_process(
        run_config={
            "ops": {
                "term_clustering_op": {
                    "config": {
                        "collection_id": "solitude",
                        "prompt_id": "cond_1",
                        "request_id": "req-1",
                    }
                }
            }
        },
        raise_on_error=False,
    )


def test_the_clustering_job_moves_its_request_to_succeeded_with_the_run_written(
    monkeypatch,
):
    from phases_v2.term_clustering.fakes import FakeRequestStore
    from phases_v2.term_clustering.interfaces import SUCCEEDED

    store = FakeRequestStore()
    store.save(_clustering_request())
    seen = {}

    def run(engine, inputs, log):
        seen["status"] = store.get("req-1").status
        return SimpleNamespace(
            run_id="terms_written",
            written=True,
            embedded=0,
            plan=SimpleNamespace(snapshot=217591),
        )

    result = _run_requested_job(monkeypatch, store, run)

    assert result.success
    assert seen["status"] == "running"
    request = store.get("req-1")
    assert request.status == SUCCEEDED and request.run_id == "terms_written"
    assert request.dagster_run_id and request.finished_at


def test_a_failed_clustering_run_marks_its_request_failed_with_the_reason(
    monkeypatch,
):
    from phases_v2.term_clustering.fakes import FakeRequestStore
    from phases_v2.term_clustering.interfaces import (
        FAILED,
        CostAboveLimit,
        Estimate,
    )

    store = FakeRequestStore()
    store.save(_clustering_request())

    def run(engine, inputs, log):
        raise CostAboveLimit(Estimate(10, 0, 10, 100, 25.0, 20.0))

    result = _run_requested_job(monkeypatch, store, run)

    assert not result.success
    request = store.get("req-1")
    assert request.status == FAILED
    assert request.error.startswith("Embedding 10 halves")


def test_a_clustering_request_another_job_took_is_left_alone(monkeypatch):
    from phases_v2.term_clustering.fakes import FakeRequestStore
    from phases_v2.term_clustering.interfaces import RUNNING

    store = FakeRequestStore()
    store.save(_clustering_request(status=RUNNING, dagster_run_id="other"))
    ran = []

    result = _run_requested_job(monkeypatch, store, lambda *a, **k: ran.append(1))

    assert not result.success and not ran
    assert store.get("req-1").status == RUNNING
    assert store.get("req-1").dagster_run_id == "other"


def test_the_clustering_failure_sensor_accepts_a_request_that_already_ended():
    from phases_v2.orchestrations.PhasesV2Orchestration import (
        failure_message,
        record_term_failure,
    )
    from phases_v2.term_clustering.fakes import FakeRequestStore
    from phases_v2.term_clustering.interfaces import FAILED, SUCCEEDED

    store = FakeRequestStore()
    store.save(_clustering_request(request_id="done", status=SUCCEEDED))
    store.save(_clustering_request(request_id="lost", status="running"))

    assert record_term_failure(store, "done", "the run failed") is False
    assert store.get("done").status == SUCCEEDED
    assert record_term_failure(store, "lost", "the run failed") is True
    assert store.get("lost").status == FAILED
    assert failure_message(KeyError("x")) == "KeyError: 'x'"


class _ClusteringEngine:
    """An engine whose dataset service is there; the stores are patched."""

    services = SimpleNamespace(dataset_available=lambda: True)


def _patch_term_stores(monkeypatch, requests, runs):
    from phases_v2.term_clustering import factory

    monkeypatch.setattr(factory, "request_store", lambda engine: requests)
    monkeypatch.setattr(factory, "result_store", lambda engine: runs)


def test_a_failed_or_cancelled_clustering_job_ends_only_its_own_request(
    monkeypatch,
):
    from phases_v2.orchestrations.PhasesV2Orchestration import (
        TERM_REQUEST_TAG,
        settle_term_request,
    )
    from phases_v2.term_clustering.fakes import FakeRequestStore, FakeResultStore
    from phases_v2.term_clustering.interfaces import FAILED, RUNNING
    from phases_v2.term_clustering.launch import CANCELED_MESSAGE

    requests, runs = FakeRequestStore(), FakeResultStore()
    requests.save(_clustering_request(status=RUNNING, dagster_run_id="dg-1"))
    _patch_term_stores(monkeypatch, requests, runs)
    engine = _ClusteringEngine()

    def job(run_id):
        return SimpleNamespace(run_id=run_id, tags={TERM_REQUEST_TAG: "req-1"})

    # A re-executed job (same tags) failed at start: the first job's request
    # stays running.
    assert settle_term_request(job("dg-2"), "taken", engine=engine) == "ignored"
    assert requests.get("req-1").status == RUNNING
    # Its own job is cancelled: the request says so.
    assert settle_term_request(job("dg-1"), CANCELED_MESSAGE, engine=engine) == (
        "failed"
    )
    request = requests.get("req-1")
    assert request.status == FAILED and request.error == CANCELED_MESSAGE
    # A job of no request is not looked at.
    other = SimpleNamespace(run_id="dg-3", tags={})
    assert settle_term_request(other, "x", engine=engine) == "ignored"


def test_a_clustering_job_that_failed_after_its_run_succeeded_ends_succeeded(
    monkeypatch,
):
    from phases_v2.orchestrations.PhasesV2Orchestration import (
        TERM_REQUEST_TAG,
        settle_term_request,
    )
    from phases_v2.term_clustering.fakes import FakeRequestStore, FakeResultStore
    from phases_v2.term_clustering.interfaces import RUNNING, SUCCEEDED

    requests, runs = FakeRequestStore(), FakeResultStore()
    requests.save(_clustering_request(status=RUNNING, dagster_run_id="dg-1"))
    runs.write_run({"run_id": "terms_planned", "status": SUCCEEDED})
    _patch_term_stores(monkeypatch, requests, runs)
    job = SimpleNamespace(run_id="dg-1", tags={TERM_REQUEST_TAG: "req-1"})

    assert settle_term_request(job, "IO", engine=_ClusteringEngine()) == "succeeded"
    request = requests.get("req-1")
    assert request.status == SUCCEEDED and request.run_id == "terms_planned"


def test_the_cancel_sensor_watches_cancelled_clustering_runs():
    from dagster import DagsterRunStatus

    from phases_v2.orchestrations.PhasesV2Orchestration import (
        term_clustering_cancel_sensor,
    )

    # Dagster gives the watched status only as a private field; the sensor's
    # work is tested above through settle_term_request.
    assert term_clustering_cancel_sensor._run_status == DagsterRunStatus.CANCELED
    assert [j.name for j in term_clustering_cancel_sensor._monitored_jobs] == [
        "phases_v2_term_clustering"
    ]
    assert term_clustering_cancel_sensor.name == (
        "phases_v2_term_clustering_cancel_sensor"
    )


def test_the_request_sensor_marks_stale_requests_stopped(monkeypatch):
    import dagster as dg

    from phases_v2.orchestrations import PhasesV2Orchestration as orchestration
    from phases_v2.term_clustering.fakes import FakeRequestStore, FakeResultStore
    from phases_v2.term_clustering.interfaces import FAILED, RUNNING
    from phases_v2.term_clustering.launch import STOPPED_MESSAGE

    requests, runs = FakeRequestStore(), FakeResultStore()
    # Started long ago, with no end status: a deploy stopped its job.
    requests.save(
        _clustering_request(
            status=RUNNING,
            dagster_run_id="dg-1",
            started_at=datetime(2026, 1, 1, tzinfo=UTC),
        )
    )
    _patch_term_stores(monkeypatch, requests, runs)
    monkeypatch.setattr(orchestration, "_engine", lambda: _ClusteringEngine())

    result = orchestration.term_clustering_request_sensor(dg.build_sensor_context())

    assert isinstance(result, dg.SkipReason)
    request = requests.get("req-1")
    assert request.status == FAILED and request.error == STOPPED_MESSAGE

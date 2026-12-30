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
        "phases_v2_backfill_arguments",
        "phases_v2_project_vectors",
        "phases_v2_refresh_vector_metadata",
        "phases_v2_find_claim_pairs",
        "phases_v2_judge_claim_pairs",
        "phases_v2_find_arguers",
        "phases_v2_project_argo_graph",
        "phases_v2_full_pipeline",
        "phases_v2_collection_schedule_refresh",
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
    assert upstream("project_arguments_op") == {"project_relations_op"}
    assert upstream("project_graph_op") == {"project_arguments_op"}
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
        project_arguments_op,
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
    arguments = Mock(return_value=BackfillReport(projected=1))
    monkeypatch.setattr("phases_v2.projection.factory.project_to_arguments", arguments)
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
        after = project_arguments_op(context, after=after)
        after = project_graph_op(context, after=after)
        project_vectors_op(context, after=after)
    for operation in (chunk, extract, relations, arguments, graph, vectors):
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


def test_claim_pairs_are_found_by_hand_only_and_need_a_model():
    from phases_v2.orchestrations.PhasesV2Orchestration import find_claim_pairs_job

    assert "find_claim_pairs_op" not in {
        node.name for node in full_pipeline_job.graph.node_defs
    }
    config = {
        "ops": {"find_claim_pairs_op": {"config": {"model_id": "openai/gpt-4.1-mini"}}}
    }
    assert dg.validate_run_config(find_claim_pairs_job, config)
    with pytest.raises(dg.DagsterInvalidConfigError):
        dg.validate_run_config(
            find_claim_pairs_job, {"ops": {"find_claim_pairs_op": {"config": {}}}}
        )


def test_claim_pairs_config_refuses_a_dry_run_that_embeds():
    from pydantic import ValidationError

    from phases_v2.orchestrations.PhasesV2Orchestration import ClaimPairsConfig

    assert ClaimPairsConfig(model_id="m", ends_only=True).ends_only
    with pytest.raises(ValidationError, match="cannot be combined"):
        ClaimPairsConfig(model_id="m", dry_run=True, ends_only=True)


def test_claim_pairs_are_judged_by_hand_only_and_need_a_model():
    from phases_v2.orchestrations.PhasesV2Orchestration import judge_claim_pairs_job

    assert "judge_claim_pairs_op" not in {
        node.name for node in full_pipeline_job.graph.node_defs
    }
    assert judge_claim_pairs_job.tags["dagster/concurrency_key"] == (
        "phases_v2_extraction"
    )
    config = {
        "ops": {
            "judge_claim_pairs_op": {
                "config": {"model_id": "openai/gpt-4.1-mini", "max_usd": 8.0}
            }
        }
    }
    assert dg.validate_run_config(judge_claim_pairs_job, config)
    with pytest.raises(dg.DagsterInvalidConfigError):
        dg.validate_run_config(
            judge_claim_pairs_job, {"ops": {"judge_claim_pairs_op": {"config": {}}}}
        )


def test_the_judge_op_passes_its_config_to_the_stage(monkeypatch):
    from types import SimpleNamespace

    from phases_v2.disagreements import judgement_factory
    from phases_v2.disagreements.judgement import Report
    from phases_v2.orchestrations import PhasesV2Orchestration as orchestration

    seen = {}

    def judge_all(engine, **kwargs):
        seen.update(kwargs)
        return [Report(run_id="r", model_id="m", prompt_id="p", rule_id="x")]

    monkeypatch.setattr(judgement_factory, "judge_all", judge_all)
    monkeypatch.setattr(orchestration, "_engine", lambda: SimpleNamespace())
    result = orchestration.judge_claim_pairs_job.execute_in_process(
        run_config={
            "ops": {
                "judge_claim_pairs_op": {
                    "config": {"model_id": "openai/gpt-4.1-mini", "limit": 5}
                }
            }
        }
    )
    assert result.success
    assert seen["model_id"] == "openai/gpt-4.1-mini"
    assert seen["limit"] == 5
    assert seen["rule_id"] is None and seen["dry_run"] is False
    assert seen["pairs"] is None
    assert "max_usd" not in seen


def test_the_arguers_run_by_hand_only_and_the_op_passes_its_config(monkeypatch):
    from types import SimpleNamespace

    from phases_v2.disagreements import factory
    from phases_v2.disagreements.arguers import ArguersReport
    from phases_v2.orchestrations import PhasesV2Orchestration as orchestration

    job = orchestration.find_arguers_job
    assert "find_arguers_op" not in {
        node.name for node in full_pipeline_job.graph.node_defs
    }
    assert job.tags["dagster/concurrency_key"] == "phases_v2_extraction"
    with pytest.raises(dg.DagsterInvalidConfigError):
        dg.validate_run_config(job, {"ops": {"find_arguers_op": {"config": {}}}})
    seen = {}

    def arguers(engine, **kwargs):
        seen.update(kwargs)
        return ArguersReport(model_id=kwargs["model_id"])

    monkeypatch.setattr(factory, "arguers", arguers)
    monkeypatch.setattr(orchestration, "_engine", lambda: SimpleNamespace())
    result = job.execute_in_process(
        run_config={
            "ops": {
                "find_arguers_op": {
                    "config": {"model_id": "openai/gpt-4.1-mini", "dry_run": True}
                }
            }
        }
    )
    assert result.success
    assert seen["model_id"] == "openai/gpt-4.1-mini" and seen["dry_run"] is True


def test_the_argo_graph_runs_by_hand_only_and_the_op_passes_its_config(monkeypatch):
    from types import SimpleNamespace

    from phases_v2.orchestrations import PhasesV2Orchestration as orchestration
    from phases_v2.projection import factory
    from phases_v2.projection.argo import ArgoReport

    job = orchestration.project_argo_job
    assert "project_argo_op" not in {
        node.name for node in full_pipeline_job.graph.node_defs
    }
    assert job.tags["dagster/concurrency_key"] == "phases_v2_extraction"
    seen = {}

    def project_to_argo(engine, **kwargs):
        seen.update(kwargs)
        return ArgoReport(dry_run=kwargs["dry_run"])

    monkeypatch.setattr(factory, "project_to_argo", project_to_argo)
    monkeypatch.setattr(orchestration, "_engine", lambda: SimpleNamespace())
    result = job.execute_in_process(
        run_config={"ops": {"project_argo_op": {"config": {"dry_run": True}}}}
    )
    assert result.success
    assert seen["dry_run"] is True

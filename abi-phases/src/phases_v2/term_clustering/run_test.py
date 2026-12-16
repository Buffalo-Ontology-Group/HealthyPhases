"""The hand-run script, on a fake factory."""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime

import pytest

from phases_v2.term_clustering import domain, run
from phases_v2.term_clustering.interfaces import (
    CostAboveLimit,
    Estimate,
    RunInProgress,
    RunInputs,
    SelectionError,
)

ESTIMATE = Estimate(10, 4, 6, 60, 0.0001, 20.0)
PLAN = domain.Plan("terms_x", 7, 3, 3, 12, 1, 3, 5, 10, ESTIMATE, None)


class Factory:
    def __init__(self, error=None):
        self.error = error
        self.calls = []

    def run_inputs(self, collection_id, **given):
        self.calls.append(("inputs", collection_id, given))
        if given["min_cluster_size"] == 0:
            raise ValueError("min_cluster_size must be 2 or more")
        return RunInputs(
            collection_id, given["model_id"] or "m", given["prompt_id"] or "p"
        )

    def plan(self, engine, inputs):
        self.calls.append(("plan", engine))
        if self.error:
            raise self.error
        return PLAN

    def sweep(self, engine, inputs, sizes, log, configuration=None):
        self.calls.append(("sweep", sizes, configuration))
        log("sweeping")
        return PLAN, [{"min_cluster_size": s, "clusters": 1} for s in sizes]

    def run(self, engine, inputs, log, configuration=None):
        self.calls.append(("run", inputs, configuration))
        if self.error:
            raise self.error
        return domain.RunReport("terms_x", "succeeded", True, PLAN, {"halves": 10}, 6)


def _main(argv, factory):
    out, err = io.StringIO(), io.StringIO()
    code = run.main(argv, engine="engine", factory=factory, out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def test_the_estimate_prints_the_plan_and_runs_nothing():
    factory = Factory()

    code, out, _ = _main(["--", "--collection", "solitude", "--estimate"], factory)

    assert code == 0
    assert "run terms_x at snapshot 7" in out
    assert "to embed 6 halves, 60 tokens" in out
    assert [c[0] for c in factory.calls] == ["inputs", "plan"]


def test_flags_reach_the_inputs():
    factory = Factory()

    _main(
        [
            "--collection", "c", "--min-cluster-size", "25", "--snapshot", "9",
            "--model", "m2", "--prompt-id", "p2", "--max-cost", "1.5",
            "--requested-by", "u", "--chunker", "k2", "--estimate",
        ],
        factory,
    )  # fmt: skip

    _, collection, given = factory.calls[0]
    assert collection == "c"
    assert given == {
        "model_id": "m2",
        "prompt_id": "p2",
        "min_cluster_size": 25,
        "snapshot": 9,
        "max_cost_usd": 1.5,
        "requested_by": "u",
        "chunker_id": "k2",
    }


def test_a_sweep_prints_each_size_as_json():
    code, out, err = _main(
        ["--collection", "c", "--sweep", "25", "40", "--json"], Factory()
    )

    assert code == 0 and "sweeping" in err
    result = json.loads(out)
    assert [r["min_cluster_size"] for r in result["sweep"]] == [25, 40]
    assert result["plan"]["run_id"] == "terms_x"


def test_a_run_prints_its_status_and_counts():
    code, out, _ = _main(["--collection", "c"], Factory())

    assert code == 0
    assert "status succeeded; written: True; embedded 6" in out
    assert '"halves": 10' in out


def test_a_refused_selection_exits_2_and_a_cost_above_the_limit_exits_3():
    code, _, err = _main(["--collection", "c"], Factory(SelectionError("not found")))
    assert code == 2 and "not found" in err

    above = CostAboveLimit(Estimate(10, 0, 10, 10**9, 130.0, 20.0))
    code, _, err = _main(["--collection", "c"], Factory(above))
    assert code == 3 and "USD 130.00" in err


def test_the_module_configuration_reaches_the_run_and_the_sweep():
    factory = Factory()
    out, err = io.StringIO(), io.StringIO()
    for argv in (["--collection", "c"], ["--collection", "c", "--sweep", "25"]):
        run.main(
            argv,
            engine="engine",
            configuration="config",
            factory=factory,
            out=out,
            err=err,
        )

    assert [c[-1] for c in factory.calls if c[0] in ("run", "sweep")] == [
        "config",
        "config",
    ]


def test_a_bad_flag_exits_2_but_an_error_of_the_run_is_raised():
    factory = Factory(ValueError("the embedder gives 4 dimensions"))

    code, _, err = _main(["--collection", "c", "--min-cluster-size", "0"], factory)
    assert code == 2 and "2 or more" in err

    with pytest.raises(ValueError, match="4 dimensions"):
        _main(["--collection", "c"], factory)


def test_a_run_still_in_progress_exits_4():
    running = RunInProgress("terms_x", datetime(2026, 12, 15, 11, 0, tzinfo=UTC))

    code, _, err = _main(["--collection", "c"], Factory(running))

    assert code == 4 and "terms_x" in err and "Wait for it" in err

"""The value types of a run."""

from __future__ import annotations

import json

import pytest

from phases_v2.term_clustering.interfaces import (
    DEFAULT_MAX_COST_USD,
    CostAboveLimit,
    Estimate,
    Parameters,
    RunInputs,
)


def test_the_default_parameters_are_the_study_method():
    p = Parameters()

    assert (p.umap_dimensions, p.neighbours, p.min_dist, p.map_min_dist) == (
        10,
        15,
        0.0,
        0.1,
    )
    assert p.seeds == (42, 1, 2)
    assert (p.merge_threshold, p.tree_cuts) == (0.90, (0.25, 0.40))
    assert (p.embedding_model, p.embedding_dimension) == (
        "text-embedding-3-large",
        3072,
    )


def test_parameters_as_a_dict_are_plain_json():
    values = Parameters(min_cluster_size=25).as_dict()

    assert values["seeds"] == [42, 1, 2] and values["tree_cuts"] == [0.25, 0.4]
    assert json.loads(json.dumps(values)) == values


def test_a_run_has_a_cost_limit_by_default():
    inputs = RunInputs("c", "m", "p")

    assert inputs.max_cost_usd == DEFAULT_MAX_COST_USD == 20.0
    assert inputs.snapshot is None and inputs.parameters == Parameters()


def test_the_estimate_is_above_the_limit_only_when_it_is_more():
    at = Estimate(10, 0, 10, 100, 20.0, 20.0)

    assert not at.above_limit
    assert Estimate(10, 0, 10, 100, 20.01, 20.0).above_limit


def test_the_refusal_says_what_it_would_cost():
    error = CostAboveLimit(Estimate(10, 2, 8, 1234, 25.5, 20.0))

    assert "8 halves (1234 tokens)" in str(error)
    assert "USD 25.50" in str(error) and "USD 20.00" in str(error)


@pytest.mark.parametrize(
    "bad", [{"min_cluster_size": 1}, {"seeds": ()}, {"merge_threshold": 0}]
)
def test_parameters_refuse_nonsense(bad):
    with pytest.raises(ValueError):
        Parameters(**bad)

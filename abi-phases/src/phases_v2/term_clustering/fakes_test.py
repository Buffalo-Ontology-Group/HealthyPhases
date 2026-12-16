"""The fakes keep the rules the real adapters keep."""

from __future__ import annotations

import numpy as np
import pytest

from phases_v2.projection.interfaces import VectorDoc
from phases_v2.term_clustering.fakes import (
    FakeClusterer,
    FakeEmbedder,
    FakeHostResources,
    FakeRequestStore,
    FakeResultStore,
    FakeStatementSource,
    FakeTokenCounter,
    FakeVectorStore,
)
from phases_v2.term_clustering.interfaces import SelectionError, Statement


def test_the_source_reads_at_the_snapshot_asked_or_the_current_one():
    source = FakeStatementSource(
        [Statement("i2", "p1", "c", "b"), Statement("i1", "p2", "c", "a")], snapshot=5
    )

    assert source.select("c", "m", "p", "k", None).snapshot == 5
    selection = source.select("c", "m", "p", "k", 3)
    assert selection.snapshot == 3
    assert [s.item_id for s in selection.statements] == ["i1", "i2"]
    assert selection.ingested_papers == 2


def test_the_source_can_refuse():
    with pytest.raises(SelectionError):
        FakeStatementSource([], error="nope").select("c", "m", "p", "k", None)


def test_the_counter_counts_words():
    assert FakeTokenCounter().count(["a b", "c"]) == 3


def test_the_embedder_is_deterministic_per_text():
    embedder = FakeEmbedder(4)

    first, second = embedder.embed(["a", "a"])
    assert first == second and len(first) == 4
    assert embedder.embedded == ["a", "a"]


def test_the_vector_store_reads_back_what_it_stored_with_a_mask():
    store = FakeVectorStore()
    store.ensure_collection("c", 2)
    store.store("c", [VectorDoc("x", "text", {})], [[1.0, 2.0]])

    matrix, found = store.read("c", ["x", "y"], 2)

    assert found.tolist() == [True, False]
    np.testing.assert_allclose(matrix, [[1, 2], [0, 0]])
    assert store.count("c") == 1


def test_the_clusterer_groups_near_points_and_calls_small_groups_noise():
    points = np.array([[1, 0], [0.99, 0.1], [0, 1], [0.05, 1], [0.1, 0.99], [-1, 0]])

    labels, probabilities = FakeClusterer(0.95).discover(points, 3)

    assert labels.tolist() == [-1, -1, 0, 0, 0, -1]
    assert probabilities.tolist() == [0, 0, 1, 1, 1, 0]


def test_the_clusterer_can_drop_points_at_one_seed():
    clusterer = FakeClusterer(0.9, noise_for_seed={1: {0}})
    points = np.ones((3, 2))

    clusterer.reduce(points, dimensions=10, neighbours=15, min_dist=0, seed=1)
    assert clusterer.discover(points, 2)[0].tolist() == [-1, 0, 0]
    clusterer.reduce(points, dimensions=10, neighbours=15, min_dist=0, seed=42)
    assert clusterer.discover(points, 2)[0].tolist() == [0, 0, 0]


def test_the_result_store_upserts_on_the_real_keys():
    store = FakeResultStore()
    store.write_run({"run_id": "r", "status": "running"})
    store.write_run({"run_id": "r", "status": "succeeded"})

    assert store.run("r")["status"] == "succeeded"
    assert store.run("other") is None
    assert store.rows.count("term_cluster_runs") == 1
    with pytest.raises(KeyError):
        store.write_members([{"run_id": "r", "surprise": 1}])


def test_the_vector_store_says_which_ids_it_holds_and_can_lose_them():
    store = FakeVectorStore()
    store.put("c", {"x": [1.0], "y": [2.0]})

    assert store.present("c", ["x", "y", "z"]).tolist() == [True, True, False]
    store.lose("c", ["x"])
    assert store.present("c", ["x", "y"]).tolist() == [False, True]
    assert store.present("missing", ["x"]).tolist() == [False]


def test_the_result_store_clears_one_run_and_keeps_its_run_row():
    store = FakeResultStore()
    store.write_run({"run_id": "r", "status": "running"})
    for run_id in ("r", "s"):
        store.write_clusters([{"run_id": run_id, "variant": "halves", "node": "C0"}])
        store.write_members([{"run_id": run_id, "variant": "halves", "member_id": "h"}])
        store.write_relations([{"run_id": run_id, "source": "C0", "target": "C1"}])

    store.clear("r")

    for name in ("term_clusters", "term_cluster_members", "term_cluster_relations"):
        assert [row["run_id"] for row in store.rows.rows(name)] == ["s"]
    assert store.run("r") is not None
    with pytest.raises(KeyError):
        store.rows.delete_rows("term_clusters", "surprise", ["r"])


def test_the_request_store_keeps_the_dataset_s_order_and_can_break():
    from datetime import UTC, datetime

    from phases_v2.term_clustering.interfaces import (
        ClusteringRequest,
        RequestNotFound,
    )

    def request(request_id, minute, status="pending", run_id=None):
        return ClusteringRequest(
            request_id,
            status,
            "c",
            "m",
            "p",
            "k",
            40,
            20.0,
            1,
            "terms_a",
            requested_at=datetime(2026, 12, 15, 12, minute, tzinfo=UTC),
            run_id=run_id,
        )

    store = FakeRequestStore()
    store.save(request("b", 2))
    store.save(request("a", 1, "running"))
    store.save(request("c", 3, "succeeded", "terms_b"))

    assert [r.request_id for r in store.pending()] == ["b"]
    assert [r.request_id for r in store.active()] == ["a", "b"]
    assert [r.request_id for r in store.recent(2)] == ["c", "b"]
    assert [r.request_id for r in store.for_run("terms_b")] == ["c"]
    with pytest.raises(RequestNotFound):
        store.get("nope")
    with pytest.raises(RuntimeError):
        FakeRequestStore(broken=True).save(request("x", 1))


def test_the_host_resources_are_what_the_test_sets():
    host = FakeHostResources(memory=5, disk=6)

    assert (host.free_memory(), host.free_disk()) == (5, 6)


def test_the_decision_store_keeps_every_decision_and_the_latest_is_current():
    from datetime import UTC, datetime, timedelta

    from phases_v2.term_clustering.fakes import FakeDecisionStore
    from phases_v2.term_clustering.interfaces import NOT_TERM, TERM, Decision

    at = datetime(2026, 12, 15, tzinfo=UTC)
    store = FakeDecisionStore()
    for i, value in enumerate([TERM, NOT_TERM]):
        store.add(Decision(f"d{i}", "terms_a", "C0", "u1", at + timedelta(i), value))

    assert [d.decision for d in store.current("terms_a")] == [NOT_TERM]
    assert [d.decision_id for d in store.history("terms_a", "C0")] == ["d1", "d0"]
    assert store.current("terms_a", "C1") == []

    with pytest.raises(RuntimeError):
        FakeDecisionStore(broken=True).current("terms_a")

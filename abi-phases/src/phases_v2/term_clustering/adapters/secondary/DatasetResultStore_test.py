"""The result store, against a real local dataset catalog: the declared
schemas take the rows the domain writes, and a second write is an upsert."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from naas_abi_core.services.dataset.adapters.secondary.DatasetSecondaryAdapterDuckLake import (
    DatasetSecondaryAdapterDuckLake,
)
from naas_abi_core.services.dataset.DatasetService import DatasetService

from phases_v2.datasets.row_store import DatasetRowStore
from phases_v2.datasets.store import ensure_datasets
from phases_v2.term_clustering.adapters.secondary import DatasetResultStore as module
from phases_v2.term_clustering.adapters.secondary.DatasetResultStore import (
    DatasetResultStore,
)

RUN = {
    "run_id": "terms_1",
    "collection_id": "solitude",
    "snapshot_id": 12345678901,
    "model_id": "openai/gpt-4.1-mini",
    "prompt_id": "conditional_statement_x",
    "parameters": {"min_cluster_size": 40, "seeds": [42, 1, 2]},
    "selection_sha256": "ab" * 32,
    "status": "running",
    "started_at": datetime(2026, 12, 15, tzinfo=UTC),
}
CLUSTER = {
    "run_id": "terms_1",
    "variant": "halves",
    "node": "C0",
    "level": 0,
    "label": 0,
    "size": 3,
    "statement_count": 4,
    "paper_count": 2,
    "keywords": ["cats", "sleep"],
    "handle": "cats / sleep",
    "central_members": ["h1", "h2"],
    "x": 1.5,
    "y": -0.5,
    "term": "C0",
    "term_similarity": 1.0,
    "parent": "L1:3",
    "kind": "domain",
    "method_share": 0.0,
    "measurement_share": 0.0,
    "stability": 0.97,
}


def _member(i: int) -> dict:
    return {
        "run_id": "terms_1",
        "variant": "halves",
        "member_id": f"h{i}",
        "text": f"half {i}",
        "cluster": "C0" if i % 2 else None,
        "probability": 0.5,
        "x": 0.1,
        "y": 0.2,
        "as_antecedent": 1,
        "as_consequent": 0,
        "statement_count": 1,
        "paper_count": 1,
        "statement_ids": [f"i{i}"],
        "paper_ids": ["p1"],
        "seeds_clustered": 3,
    }


RELATION = {
    "run_id": "terms_1",
    "source": "C0",
    "target": "C1",
    "rank": 1,
    "statement_count": 2,
    "paper_count": 2,
    "self_loop": False,
    "statement_ids": ["i1", "i2"],
}


@pytest.fixture
def dataset(tmp_path):
    dataset = DatasetService(
        adapter=DatasetSecondaryAdapterDuckLake(
            catalog=f"sqlite:{tmp_path / 'catalog.sqlite'}",
            data_path=str(tmp_path / "warehouse") + "/",
        )
    )
    ensure_datasets(dataset)
    return dataset


@pytest.fixture
def rows(dataset):
    return DatasetRowStore(dataset)


def _count(rows, name):
    return rows.query(f"SELECT count(*) AS n FROM {name}")[0]["n"]  # nosec B608


def test_a_run_is_written_and_read_back(rows, dataset):
    store = DatasetResultStore(rows, dataset)

    assert store.run("terms_1") is None
    store.write_run(RUN)
    store.write_run(
        RUN | {"status": "succeeded", "counts": {"halves": 3}, "cost_usd": 0.1}
    )

    run = store.run("terms_1")
    assert run["status"] == "succeeded"
    assert run["snapshot_id"] == 12345678901
    assert run["parameters"] == {"min_cluster_size": 40, "seeds": [42, 1, 2]}
    assert run["counts"] == {"halves": 3}
    assert _count(rows, "term_cluster_runs") == 1


def test_results_written_two_times_are_one_set_of_rows(rows, dataset, monkeypatch):
    monkeypatch.setattr(module, "WRITE_BATCH", 2)
    store = DatasetResultStore(rows, dataset)
    members = [_member(i) for i in range(5)]

    for _ in range(2):
        store.write_clusters(
            [
                CLUSTER,
                CLUSTER
                | {"node": "L1:3", "level": 1, "label": None, "children": ["C0"]},
            ]
        )
        store.write_members(members)
        store.write_relations([RELATION])

    assert _count(rows, "term_clusters") == 2
    assert _count(rows, "term_cluster_members") == 5
    assert _count(rows, "term_cluster_relations") == 1
    (cluster,) = rows.query("SELECT * FROM term_clusters WHERE node = 'C0'")
    assert cluster["keywords"] == ["cats", "sleep"]
    assert cluster["stability"] == pytest.approx(0.97)
    noise = rows.query("SELECT * FROM term_cluster_members WHERE cluster IS NULL")
    assert sorted(m["member_id"] for m in noise) == ["h0", "h2", "h4"]
    (relation,) = rows.query("SELECT * FROM term_cluster_relations")
    assert relation["statement_ids"] == ["i1", "i2"] and relation["self_loop"] is False


def test_a_row_with_an_unknown_column_is_refused(rows, dataset):
    with pytest.raises(KeyError, match="no column"):
        DatasetResultStore(rows, dataset).write_members([_member(1) | {"surprise": 1}])
    assert _count(rows, "term_cluster_members") == 0


def test_nothing_to_write_writes_nothing(rows, dataset):
    DatasetResultStore(rows, dataset).write_relations([])
    assert _count(rows, "term_cluster_relations") == 0


def test_clear_deletes_one_run_and_keeps_the_others_and_the_run_row(rows, dataset):
    store = DatasetResultStore(rows, dataset)
    other = {"run_id": "terms_2"}
    store.write_run(RUN)
    store.write_clusters([CLUSTER, CLUSTER | other])
    store.write_members([_member(1), _member(1) | other])
    store.write_relations([RELATION, RELATION | other])

    store.clear("terms_1")
    store.clear("terms_unknown")

    for name in ("term_clusters", "term_cluster_members", "term_cluster_relations"):
        assert [r["run_id"] for r in rows.query(f"SELECT run_id FROM {name}")] == [  # nosec B608
            "terms_2"
        ]
    assert store.run("terms_1")["status"] == "running"


def test_clear_through_a_dataset_that_fails_raises(rows, dataset):
    class Broken:
        def query(self, *args, **kwargs):
            raise RuntimeError("catalog is gone")

    with pytest.raises(RuntimeError, match="catalog is gone"):
        DatasetResultStore(rows, Broken()).clear("terms_1")


def test_the_running_runs_are_listed_oldest_first(rows, dataset):
    store = DatasetResultStore(rows, dataset)
    store.write_run(
        RUN | {"run_id": "late", "started_at": datetime(2026, 12, 16, tzinfo=UTC)}
    )
    store.write_run(RUN)
    store.write_run(RUN | {"run_id": "done", "status": "succeeded"})

    running = store.running()
    assert [r["run_id"] for r in running] == ["terms_1", "late"]
    # Times come back as datetime in UTC, for the running guard.
    assert running[0]["started_at"] == datetime(2026, 12, 15, tzinfo=UTC)
    assert store.run("terms_1")["started_at"] == datetime(2026, 12, 15, tzinfo=UTC)

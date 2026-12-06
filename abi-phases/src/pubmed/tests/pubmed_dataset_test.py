from concurrent.futures import ThreadPoolExecutor

import pytest
from naas_abi_core.services.dataset.adapters.secondary.DatasetSecondaryAdapterDuckLake import (
    DatasetSecondaryAdapterDuckLake,
)
from naas_abi_core.services.dataset.DatasetService import DatasetService

from pubmed.adapters.secondary.pubmed_dataset_store import PubmedDatasetStore
from pubmed.application.pubmed_service import PubmedService
from pubmed.domain.pubmed_errors import RequestAlreadyClaimed
from pubmed.tests.pubmed_service_test import FakeSource, MemoryStorage, queue


@pytest.fixture
def dataset(tmp_path):
    return DatasetService(
        DatasetSecondaryAdapterDuckLake(
            catalog=f"sqlite:{tmp_path}/catalog.sqlite",
            data_path=f"{tmp_path}/data/",
        )
    )


def test_real_dataset_publication_roundtrip_and_idempotent_startup(dataset):
    store = PubmedDatasetStore(dataset)
    store.ensure()
    publisher = PubmedService(store, FakeSource(), MemoryStorage())
    row = queue(publisher)
    result = publisher.execute(row["request_id"], "dagster-run")
    assert result["status"] == "succeeded"
    assert len(store.rows("artifacts")) == 2
    assert isinstance(store.rows("artifacts")[0]["size_bytes"], int)
    store.ensure()
    assert len(store.rows("artifacts")) == 2
    assert publisher.requests()[0]["outcomes"]["1"]["status"] == "ready"


def test_concurrent_claims_have_one_owner(dataset):
    store = PubmedDatasetStore(dataset)
    store.ensure()
    row = queue(PubmedService(store, FakeSource(), MemoryStorage()))

    def claim(run):
        try:
            return store.claim(row["request_id"], run)["run_id"]
        except RequestAlreadyClaimed:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(claim, ["one", "two"]))
    assert sum(result is not None for result in results) == 1


def test_startup_keeps_the_old_schedules_table_and_its_rows(dataset):
    from naas_abi_core.services.dataset.DatasetPort import ColumnSpec, DatasetSpec

    dataset.create(
        DatasetSpec(
            name="schedules",
            namespace="pubmed",
            columns=(
                ColumnSpec(name="schedule_id", type="string"),
                ColumnSpec(name="name", type="string"),
            ),
            primary_key=("schedule_id",),
        )
    )
    old = {"schedule_id": "5df970c1", "name": "Daily solitude from PubMed"}
    dataset.write("schedules", [old], namespace="pubmed", mode="upsert")
    store = PubmedDatasetStore(dataset)
    store.ensure()
    store.ensure()
    rows = dataset.query("SELECT * FROM schedules", namespace="pubmed").rows
    assert rows == [old]


def test_backfill_checkpoint_roundtrip_and_concurrent_claims(dataset):
    from pubmed.application.pubmed_backfills import PubmedBackfills
    from pubmed.tests.pubmed_backfills_test import RangeSource

    store = PubmedDatasetStore(dataset)
    store.ensure()
    publisher = PubmedService(store, RangeSource(3), MemoryStorage())
    query = publisher.search({"query": "solitude"})["query"]
    backfills = PubmedBackfills(publisher)
    created = backfills.create({"query_id": query["query_id"]})
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda run: backfills.execute(created["backfill_id"], 0, run),
                ["one", "two"],
            )
        )
    assert sum(row is not None for row in results) == 1
    row = store.rows("backfills")[0]
    assert row["status"] == "waiting" and row["discovered"] == 3
    assert len(store.rows("run_requests")) == 1
    publisher.execute(row["current_request_id"], "download")
    row = backfills.execute(row["backfill_id"], row["generation"], "finish")
    assert row["status"] == "succeeded" and row["published"] == 3
    assert store.member_count(row["query_id"]) == 3
    assert len(publisher.papers(row["query_id"])) == 3
    store.ensure()
    assert store.rows("backfills")[0]["completed"] == 3


def test_conditional_request_insert_never_resets_an_existing_worker(dataset):
    store = PubmedDatasetStore(dataset)
    store.ensure()
    publisher = PubmedService(store, FakeSource(), MemoryStorage())
    query = publisher.search({"query": "solitude"})["query"]
    from uuid import uuid4

    request_id = str(uuid4())
    payload = {"query_id": query["query_id"], "pmids": ["1"]}
    first = publisher.submit(payload, request_id=request_id)
    publisher.execute(first["request_id"], "owner")
    again = publisher.submit(payload, request_id=request_id)
    assert again["status"] == "succeeded" and again["run_id"] == "owner"
    assert len(store.rows("run_requests")) == 1

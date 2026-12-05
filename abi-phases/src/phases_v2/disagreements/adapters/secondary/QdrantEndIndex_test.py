"""The end index against a real Qdrant client (in memory) and the service the
engine hands out."""

import math
from contextlib import closing

import pytest
from naas_abi_core.services.vector_store.adapters.QdrantAdapter import QdrantAdapter
from naas_abi_core.services.vector_store.VectorStoreService import VectorStoreService
from qdrant_client import QdrantClient

from phases_v2.disagreements.adapters.secondary.QdrantEndIndex import QdrantEndIndex
from phases_v2.disagreements.interfaces import ENDS_COLLECTION
from phases_v2.projection.adapters.secondary.VectorStoreSink import VectorStoreSink


@pytest.fixture
def client():
    with closing(QdrantClient(":memory:")) as client:
        yield client


def index_for(client, **options):
    adapter = QdrantAdapter()
    adapter.client = client
    return QdrantEndIndex(
        client, VectorStoreSink(VectorStoreService(adapter)), **options
    )


def at(angle: float) -> list[float]:
    return [math.cos(angle), math.sin(angle), 0.0]


ENDS = [
    ("solitude", 0.0),
    ("being alone", math.acos(0.98)),
    ("time alone", -math.acos(0.9)),
    ("noise", 3.0),
]


def stored(client, **options):
    index = index_for(client, **options)
    index.ensure_collection(3)
    index.store([(key, key) for key, _ in ENDS], [at(a) for _, a in ENDS])
    return index


def test_vectors_go_to_the_ends_collection_keyed_on_the_end_id(client):
    stored(client)
    points, _ = client.scroll(ENDS_COLLECTION, limit=10, with_payload=True)
    assert len(points) == 4
    assert {p.payload["end_id"] for p in points} == {key for key, _ in ENDS}
    stored(client)  # storing again upserts
    assert client.count(ENDS_COLLECTION).count == 4


@pytest.mark.parametrize("block_rows", [1, 2, 1024])
def test_nearest_is_exact_sorted_and_never_the_end_itself(client, block_rows):
    index = stored(client, read_page=3, block_rows=block_rows)
    near = index.nearest([key for key, _ in ENDS], k=10, threshold=0.7)
    assert [key for key, _ in near["solitude"]] == ["being alone", "time alone"]
    assert near["solitude"][0][1] == pytest.approx(0.98, abs=1e-5)
    assert [key for key, _ in near["being alone"]] == ["solitude", "time alone"]
    assert near["noise"] == []
    assert all(key not in [n for n, _ in near[key]] for key, _ in ENDS)


def test_k_and_threshold_limit_the_neighbours(client):
    index = stored(client)
    keys = [key for key, _ in ENDS]
    assert [n for n, _ in index.nearest(keys, k=1, threshold=0.0)["solitude"]] == [
        "being alone"
    ]
    assert [n for n, _ in index.nearest(keys, k=10, threshold=0.95)["solitude"]] == [
        "being alone"
    ]
    assert index.nearest(["solitude"], k=10, threshold=0.0) == {"solitude": []}


def test_only_the_ends_asked_for_are_compared(client):
    index = stored(client)
    near = index.nearest(["solitude", "time alone"], k=10, threshold=0.5)
    assert [n for n, _ in near["solitude"]] == ["time alone"]


def test_an_end_with_no_vector_is_an_error(client):
    index = stored(client)
    with pytest.raises(KeyError, match="1 ends have no vector"):
        index.nearest(["solitude", "never embedded"], k=10, threshold=0.5)


def test_a_qdrant_failure_is_raised(client):
    index = stored(client)

    def down(*_args, **_kwargs):
        raise ConnectionError("qdrant is down")

    client.retrieve = down
    with pytest.raises(ConnectionError):
        index.nearest(["solitude"], k=10, threshold=0.5)


def test_missing_names_the_ends_without_a_point(client):
    index = stored(client, read_page=2)
    assert index.missing(["solitude", "noise", "never embedded"]) == {"never embedded"}
    assert index.missing([]) == set()


def test_with_no_collection_every_end_is_missing(client):
    index = index_for(client)
    assert index.missing(["solitude", "noise"]) == {"solitude", "noise"}


def test_the_no_vector_error_says_how_to_recover(client):
    index = stored(client)
    with pytest.raises(KeyError, match="Run the stage again"):
        index.nearest(["solitude", "never embedded"], k=10, threshold=0.5)


@pytest.mark.parametrize("block_rows", [1, 3, 1024])
def test_each_group_gives_its_own_k_nearest(client, block_rows):
    index = stored(client, block_rows=block_rows)
    keys = [key for key, _ in ENDS]
    # k = 1 in each group: "solitude" gets its nearest of each group.
    near = index.nearest(
        keys,
        k=1,
        threshold=0.0,
        among=[["solitude", "being alone"], ["time alone", "noise"]],
    )
    assert [n for n, _ in near["solitude"]] == ["being alone", "time alone"]
    # An end of a group is never its own neighbour; one found in two groups
    # is listed once.
    near = index.nearest(
        ["solitude"], k=1, threshold=0.0, among=[["solitude"], ["time alone"]]
    )
    assert [n for n, _ in near["solitude"]] == ["time alone"]
    near = index.nearest(
        ["solitude"],
        k=2,
        threshold=0.0,
        among=[["being alone", "time alone"], ["being alone"]],
    )
    assert [n for n, _ in near["solitude"]] == ["being alone", "time alone"]


def test_a_group_of_ends_not_asked_for_is_read_too(client):
    index = stored(client)
    near = index.nearest(["solitude"], k=10, threshold=0.5, among=[["time alone"]])
    assert [n for n, _ in near["solitude"]] == ["time alone"]
    assert index.nearest(["solitude"], k=10, threshold=0.5, among=[]) == {
        "solitude": []
    }


@pytest.mark.parametrize("among", [None, [["solitude", "time alone"]]])
def test_a_repeated_end_is_refused_also_with_groups(client, among):
    index = stored(client)
    with pytest.raises(ValueError, match="repeat"):
        index.nearest(["solitude", "solitude"], k=1, threshold=0.0, among=among)

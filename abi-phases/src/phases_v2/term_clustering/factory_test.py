"""The wiring: defaults, the real adapters, and a plan against a real catalog."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from naas_abi_core.services.dataset.adapters.secondary.DatasetSecondaryAdapterDuckLake import (
    DatasetSecondaryAdapterDuckLake,
)
from naas_abi_core.services.dataset.DatasetService import DatasetService
from naas_abi_core.services.vector_store.adapters.QdrantAdapter import QdrantAdapter
from qdrant_client import QdrantClient

from phases_v2.coverage.interfaces import DEFAULT_MODEL
from phases_v2.datasets.row_store import DatasetRowStore
from phases_v2.datasets.store import ensure_datasets
from phases_v2.paper_collections.domain import member_from_command
from phases_v2.projection.adapters.secondary.OpenAIEmbedder import OpenAIEmbedder
from phases_v2.projection.adapters.secondary.VectorStoreSink import VectorStoreSink
from phases_v2.prompts.templates import current_prompts
from phases_v2.term_clustering import domain, factory
from phases_v2.term_clustering.adapters.secondary.DatasetResultStore import (
    DatasetResultStore,
)
from phases_v2.term_clustering.adapters.secondary.QdrantVectorReader import (
    QdrantVectorReader,
)
from phases_v2.term_clustering.adapters.secondary.TiktokenCounter import TiktokenCounter
from phases_v2.term_clustering.adapters.secondary.UmapHdbscan import UmapHdbscan
from phases_v2.term_clustering.interfaces import (
    DEFAULT_CHUNKER,
    Parameters,
    SelectionError,
)

PAPER = "a" * 64


def test_the_defaults_are_the_default_model_and_the_current_conditional_prompt():
    inputs = factory.run_inputs("solitude")

    (current,) = [p for p in current_prompts() if p.name == "conditional_statement"]
    assert inputs.prompt_id == current.prompt_id == factory.current_conditional_prompt()
    assert inputs.model_id == DEFAULT_MODEL
    assert inputs.parameters == Parameters()
    assert inputs.max_cost_usd == 20.0 and inputs.requested_by is None
    assert inputs.chunker_id == DEFAULT_CHUNKER


def test_a_given_min_cluster_size_is_checked_even_0():
    with pytest.raises(ValueError, match="2 or more"):
        factory.run_inputs("c", min_cluster_size=0)


def test_given_inputs_are_kept():
    inputs = factory.run_inputs(
        "c",
        model_id="m",
        prompt_id="p",
        min_cluster_size=25,
        snapshot=9,
        max_cost_usd=1.5,
        requested_by="u1",
        chunker_id="k",
    )

    assert (inputs.model_id, inputs.prompt_id, inputs.snapshot) == ("m", "p", 9)
    assert inputs.chunker_id == "k"
    assert inputs.parameters.min_cluster_size == 25
    assert (inputs.max_cost_usd, inputs.requested_by) == (1.5, "u1")


def test_a_run_needs_a_collection():
    with pytest.raises(ValueError, match="collection"):
        factory.run_inputs("")


def _qdrant():
    adapter = QdrantAdapter.__new__(QdrantAdapter)
    adapter.client = QdrantClient(":memory:")
    return SimpleNamespace(adapter=adapter, initialize=lambda: None)


def _engine(dataset, vector_store=None):
    if vector_store is None:
        vector_store = _qdrant()
    configuration = SimpleNamespace(openai_api_key=None)
    return SimpleNamespace(
        services=SimpleNamespace(
            dataset=dataset, object_storage=None, vector_store=vector_store
        ),
        modules={"phases_v2": SimpleNamespace(configuration=configuration)},
    )


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("factory")
    dataset = DatasetService(
        adapter=DatasetSecondaryAdapterDuckLake(
            catalog=f"sqlite:{tmp_path / 'catalog.sqlite'}",
            data_path=str(tmp_path / "warehouse") + "/",
        )
    )
    ensure_datasets(dataset)
    rows = DatasetRowStore(dataset)
    rows.write_rows(
        "papers",
        [
            {
                "paper_id": PAPER,
                "storage_prefix": "papers",
                "storage_key": "a.pdf",
                "content_sha256": PAPER,
                "text_key": "a.md",
            }
        ],
    )
    rows.write_rows(
        "paper_collections",
        [
            {
                "collection_id": "one",
                "name": "One",
                "members": [member_from_command({"paper": {"paper_id": PAPER}})],
                "archived": False,
            }
        ],
    )
    rows.write_rows(
        "chunks",
        [
            {
                "chunk_id": "c1",
                "paper_id": PAPER,
                "chunker_id": DEFAULT_CHUNKER,
                "seq": 0,
                "text": "",
                "char_start": 0,
                "char_end": 0,
                "token_count": 0,
            }
        ],
    )
    rows.write_rows(
        "extractions",
        [
            {
                "extraction_id": "e1",
                "chunk_id": "c1",
                "model_id": DEFAULT_MODEL,
                "prompt_id": "cond",
                "status": "succeeded",
            }
        ],
    )
    rows.write_rows(
        "extracted_items",
        [
            {
                "item_id": f"i{n}",
                "extraction_id": "e1",
                "chunk_id": "c1",
                "paper_id": PAPER,
                "prompt_id": "cond",
                "seq": n,
                "text": text,
            }
            for n, text in enumerate(["If cats nap, then dogs rest.", "Not a rule."])
        ],
    )
    return dataset


def test_a_plan_reads_the_datasets_and_writes_nothing(dataset, monkeypatch):
    monkeypatch.setattr(TiktokenCounter, "count", lambda self, texts: 3 * len(texts))
    rows = DatasetRowStore(dataset)
    before = rows.snapshot()

    plan = factory.plan(_engine(dataset), factory.run_inputs("one", prompt_id="cond"))

    assert (plan.statements, plan.unparsed, plan.halves) == (2, 1, 2)
    assert plan.sentences_with_vector == 0
    assert plan.estimate.to_embed == 2 and plan.estimate.tokens == 6
    assert plan.snapshot == before and plan.existing_status is None
    assert rows.snapshot() == before


def test_a_plan_needs_qdrant(dataset):
    with pytest.raises(TypeError, match="Qdrant"):
        factory.plan(
            _engine(dataset, SimpleNamespace(adapter=object())),
            factory.run_inputs("one", prompt_id="cond"),
        )


def test_a_plan_of_an_unknown_collection_is_refused(dataset):
    with pytest.raises(SelectionError):
        factory.plan(_engine(dataset), factory.run_inputs("missing", prompt_id="cond"))


def test_a_run_needs_qdrant(dataset):
    vector_store = SimpleNamespace(adapter=object())

    with pytest.raises(TypeError, match="Qdrant"):
        factory.run(_engine(dataset, vector_store), factory.run_inputs("one"))


def test_a_run_and_a_sweep_get_the_real_adapters(dataset, monkeypatch):
    adapter = QdrantAdapter.__new__(QdrantAdapter)
    adapter.client = QdrantClient(":memory:")
    vector_store = SimpleNamespace(adapter=adapter, initialize=lambda: None)
    seen = {}
    monkeypatch.setattr(
        domain, "run_clustering", lambda inputs, **ports: seen.setdefault("run", ports)
    )
    monkeypatch.setattr(
        domain, "sweep", lambda inputs, sizes, **ports: seen.setdefault("sweep", ports)
    )
    engine = _engine(dataset, vector_store)

    factory.run(engine, factory.run_inputs("one"))
    factory.sweep(engine, factory.run_inputs("one"), [10, 20])

    for ports in seen.values():
        assert isinstance(ports["embedder"], OpenAIEmbedder)
        assert isinstance(ports["sink"], VectorStoreSink)
        assert isinstance(ports["reader"], QdrantVectorReader)
        assert isinstance(ports["clusterer"], UmapHdbscan)
        assert isinstance(ports["store"], DatasetResultStore)
        assert isinstance(ports["counter"], TiktokenCounter)


def test_a_script_run_uses_the_configuration_it_is_given(dataset, monkeypatch):
    adapter = QdrantAdapter.__new__(QdrantAdapter)
    adapter.client = QdrantClient(":memory:")
    vector_store = SimpleNamespace(adapter=adapter, initialize=lambda: None)
    seen = {}
    monkeypatch.setattr(
        domain, "run_clustering", lambda inputs, **ports: seen.setdefault("run", ports)
    )
    monkeypatch.setattr(
        domain, "sweep", lambda inputs, sizes, **ports: seen.setdefault("sweep", ports)
    )
    # The engine a script gets from its module has no ``modules``.
    engine = SimpleNamespace(services=_engine(dataset, vector_store).services)
    configuration = SimpleNamespace(openai_api_key=None)

    factory.run(engine, factory.run_inputs("one"), configuration=configuration)
    factory.sweep(engine, factory.run_inputs("one"), [10], configuration=configuration)

    assert {key: type(ports["embedder"]) for key, ports in seen.items()} == {
        "run": OpenAIEmbedder,
        "sweep": OpenAIEmbedder,
    }

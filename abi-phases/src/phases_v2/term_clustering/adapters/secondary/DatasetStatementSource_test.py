"""The statement source, against a real local dataset catalog.

The PubMed publisher runs for real against the same catalog, so a saved
search resolves exactly as it does deployed.
"""

from __future__ import annotations

import pytest
from naas_abi_core.services.dataset.adapters.secondary.DatasetSecondaryAdapterDuckLake import (
    DatasetSecondaryAdapterDuckLake,
)
from naas_abi_core.services.dataset.DatasetService import DatasetService

from phases_v2.coverage.adapters.secondary.DatasetCoverageReader import PinnedDataset
from phases_v2.datasets.row_store import DatasetRowStore
from phases_v2.datasets.store import ensure_datasets
from phases_v2.paper_collections.domain import folder_member, member_from_command
from phases_v2.sources.adapters.secondary.phases_v2_pubmed_catalog import PubmedCatalog
from phases_v2.term_clustering.adapters.secondary.DatasetStatementSource import (
    DatasetStatementSource,
)
from phases_v2.term_clustering.interfaces import SelectionError
from pubmed.adapters.secondary.pubmed_dataset_store import PubmedDatasetStore
from pubmed.application.pubmed_service import PubmedService
from pubmed.tests.pubmed_service_test import FakeSource, MemoryStorage

GPT = "openai/gpt-4.1-mini"
OTHER_MODEL = "anthropic/other"
COND = "conditional_statement_abc"
OTHER_PROMPT = "other_prompt_abc"
OUTSIDE = "f" * 64
CHUNKER = "window_1_test"
SECOND_CHUNKER = "window_2_test"


class Storage(MemoryStorage):
    """Object storage that lists, and fails for one folder."""

    def list_objects_recursive(self, prefix):
        if prefix.startswith("broken"):
            raise RuntimeError("storage is down")
        return [f"{p}/{k}" for p, k in self.files if p == prefix]


def _extraction(extraction_id, chunk, model, prompt, status="succeeded"):
    return {
        "extraction_id": extraction_id,
        "chunk_id": chunk,
        "model_id": model,
        "prompt_id": prompt,
        "status": status,
    }


def _chunk(chunk_id, paper, chunker=CHUNKER):
    return {
        "chunk_id": chunk_id,
        "paper_id": paper,
        "chunker_id": chunker,
        "seq": 0,
        "text": "",
        "char_start": 0,
        "char_end": 0,
        "token_count": 0,
    }


def _item(item_id, extraction_id, chunk, paper, prompt, text):
    return {
        "item_id": item_id,
        "extraction_id": extraction_id,
        "chunk_id": chunk,
        "paper_id": paper,
        "prompt_id": prompt,
        "seq": 0,
        "text": text,
    }


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("statements")
    dataset = DatasetService(
        adapter=DatasetSecondaryAdapterDuckLake(
            catalog=f"sqlite:{tmp_path / 'catalog.sqlite'}",
            data_path=str(tmp_path / "warehouse") + "/",
        )
    )
    PubmedDatasetStore(dataset).ensure()
    ensure_datasets(dataset)
    storage = Storage()
    publisher = PubmedService(
        PubmedDatasetStore(dataset), FakeSource(pmids=("1", "2", "3")), storage
    )
    query_id = publisher.search({"query": "solitude"})["query"]["query_id"]
    request = publisher.submit({"query_id": query_id})
    publisher.execute(request["request_id"], "run")
    artifacts = PubmedCatalog(dataset).artifacts(query_id)
    one, two = artifacts[0]["content_sha256"], artifacts[1]["content_sha256"]

    rows = DatasetRowStore(dataset)
    rows.write_rows(
        "papers",
        [
            {
                "paper_id": paper,
                "storage_prefix": "papers",
                "storage_key": f"{paper}.pdf",
                "file_name": f"{paper}.pdf",
                "content_sha256": paper,
                "text_key": f"{paper}.md",
            }
            for paper in (one, two, OUTSIDE)
        ],
    )
    rows.write_rows(
        "paper_collections",
        [
            {
                "collection_id": "solitude",
                "name": "Solitude",
                "members": [
                    member_from_command({"pubmed_query": {"query_id": query_id}})
                ],
                "archived": False,
            },
            {
                "collection_id": "single",
                "name": "One paper",
                "members": [member_from_command({"paper": {"paper_id": OUTSIDE}})],
                "archived": False,
            },
            {
                "collection_id": "gone",
                "name": "Archived",
                "members": [member_from_command({"paper": {"paper_id": OUTSIDE}})],
                "archived": True,
            },
            {
                "collection_id": "broken",
                "name": "Unreadable folder",
                "members": [folder_member("broken/folder")],
                "archived": False,
            },
        ],
    )
    rows.write_rows(
        "chunks",
        [
            _chunk("c1", one),
            _chunk("c2", two),
            _chunk("c2b", two),
            _chunk("c9", OUTSIDE),
            # The same paper cut a second way and extracted again.
            _chunk("c1w2", one, SECOND_CHUNKER),
        ],
    )
    rows.write_rows(
        "extractions",
        [
            _extraction("e1", "c1", GPT, COND),
            _extraction("e2", "c2", GPT, COND),
            _extraction("e3", "c2b", GPT, COND, status="failed"),
            _extraction("e4", "c1", OTHER_MODEL, COND),
            _extraction("e5", "c1", GPT, OTHER_PROMPT),
            _extraction("e6", "c9", GPT, COND),
            _extraction("e7", "c1w2", GPT, COND),
        ],
    )
    rows.write_rows(
        "extracted_items",
        [
            _item("i2", "e1", "c1", one, COND, "If b, then c."),
            _item("i1", "e1", "c1", one, COND, "If a, then b."),
            _item("i3", "e2", "c2", two, COND, "If c, then d."),
            _item("i4", "e3", "c2b", two, COND, "If failed, then out."),
            _item("i5", "e4", "c1", one, COND, "If other model, then out."),
            _item("i6", "e5", "c1", one, OTHER_PROMPT, "If other prompt, then out."),
            _item("i7", "e6", "c9", OUTSIDE, COND, "If outside, then out."),
            _item("i9", "e7", "c1w2", one, COND, "If a, then b."),
        ],
    )
    snapshot = rows.snapshot()
    rows.write_rows(
        "extracted_items", [_item("i8", "e1", "c1", one, COND, "If later, then new.")]
    )
    source = DatasetStatementSource(
        rows,
        pinned_dataset=lambda s: PinnedDataset(dataset, s),
        storage=storage,
        supported=lambda name: name.endswith(".pdf"),
    )
    return {"source": source, "snapshot": snapshot, "papers": (one, two)}


def test_a_collection_gives_its_succeeded_statements_of_one_model_and_prompt(env):
    selection = env["source"].select("solitude", GPT, COND, CHUNKER, env["snapshot"])

    assert [s.item_id for s in selection.statements] == ["i1", "i2", "i3"]
    assert selection.statements[0].text == "If a, then b."
    assert selection.statements[0].paper_id == env["papers"][0]
    assert selection.statements[0].chunk_id == "c1"
    assert selection.snapshot == env["snapshot"]
    assert selection.collection_papers == 3
    assert selection.ingested_papers == 2
    assert (selection.model_id, selection.prompt_id) == (GPT, COND)
    assert selection.chunker_id == CHUNKER


def test_only_the_statements_of_one_chunker_are_read(env):
    second = env["source"].select("solitude", GPT, COND, SECOND_CHUNKER, None)
    none = env["source"].select("solitude", GPT, COND, "no_such_chunker", None)

    assert [s.item_id for s in second.statements] == ["i9"]
    assert none.statements == []


def test_the_pinned_snapshot_hides_later_statements(env):
    pinned = env["source"].select("solitude", GPT, COND, CHUNKER, env["snapshot"])
    current = env["source"].select("solitude", GPT, COND, CHUNKER, None)

    assert "i8" not in [s.item_id for s in pinned.statements]
    assert "i8" in [s.item_id for s in current.statements]
    assert current.snapshot > env["snapshot"]


def test_a_paper_member_selects_that_paper_only(env):
    selection = env["source"].select("single", GPT, COND, CHUNKER, None)

    assert [s.item_id for s in selection.statements] == ["i7"]


def test_another_model_or_prompt_selects_its_own_statements(env):
    other = env["source"].select(
        "solitude", OTHER_MODEL, COND, CHUNKER, env["snapshot"]
    )
    none = env["source"].select(
        "solitude", GPT, "missing_prompt", CHUNKER, env["snapshot"]
    )

    assert [s.item_id for s in other.statements] == ["i5"]
    assert none.statements == []


def test_an_unknown_or_archived_collection_is_refused(env):
    for collection in ("missing", "gone"):
        with pytest.raises(SelectionError, match="not found"):
            env["source"].select(collection, GPT, COND, CHUNKER, None)


def test_a_member_that_cannot_be_read_is_refused(env):
    with pytest.raises(SelectionError, match="could not be read"):
        env["source"].select("broken", GPT, COND, CHUNKER, None)


def test_a_store_without_a_snapshot_is_refused():
    class NoSnapshot:
        def snapshot(self):
            return None

    source = DatasetStatementSource(NoSnapshot(), pinned_dataset=lambda s: None)

    with pytest.raises(SelectionError, match="no snapshot"):
        source.select("solitude", GPT, COND, CHUNKER, None)

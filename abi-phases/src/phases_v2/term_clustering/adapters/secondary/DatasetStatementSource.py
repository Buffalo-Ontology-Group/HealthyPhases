"""A collection's conditional statements, read from the datasets at one snapshot.

The collection resolves to papers the way a collection run does (its members:
folders, saved PubMed searches, single papers), with every dataset read at the
same pinned snapshot. Snapshots are catalog-wide, so the ``pubmed`` tables are
read at the same instant as ``phases_v2``'s. Folders are listed in object
storage, which has no snapshot.

The resolved documents map to this module's papers by content hash; their
statements are the items of succeeded extractions with the model and prompt
version asked for, from chunks cut by the chunker asked for: a paper chunked a
second way and extracted again would otherwise count two times. Nothing here writes: the store is pinned, which refuses
writes.
"""

from __future__ import annotations

from typing import Any

from phases_v2.ports import RowStore
from phases_v2.sql import batches, in_list, literal
from phases_v2.term_clustering.interfaces import Selection, SelectionError, Statement


class DatasetStatementSource:
    def __init__(
        self,
        rows: RowStore,
        *,
        pinned_dataset: Any,
        storage: Any = None,
        supported=None,
    ):
        """``rows`` is the live store; ``pinned_dataset(snapshot)`` gives the
        dataset service reading at ``snapshot`` (the PubMed catalog reads
        through it); ``supported`` says whether a file name is a document a
        run can read."""
        self._rows = rows
        self._pinned_dataset = pinned_dataset
        self._storage = storage
        self._supported = supported

    def select(
        self,
        collection_id: str,
        model_id: str,
        prompt_id: str,
        chunker_id: str,
        snapshot: int | None,
    ) -> Selection:
        from phases_v2.app.app_resources import AppResources, ResourceNotFound
        from phases_v2.paper_collections.adapters.secondary.StoredMemberSources import (
            StoredMemberSources,
        )
        from phases_v2.sources.adapters.secondary.phases_v2_pubmed_catalog import (
            PubmedCatalog,
        )

        if snapshot is None:
            snapshot = self._rows.snapshot()
        if snapshot is None:
            raise SelectionError("The dataset store has no snapshot to read at.")
        pinned = self._rows.at_snapshot(snapshot)
        sources = StoredMemberSources(
            pinned, self._storage, PubmedCatalog(self._pinned_dataset(snapshot))
        )
        resources = AppResources(
            pinned, papers_root="", sources=sources, supported=self._supported
        )
        try:
            collection = resources.collection(collection_id)
        except ResourceNotFound as missing:
            raise SelectionError(
                f"Collection {collection_id} is not found at snapshot {snapshot}, "
                "or it is archived."
            ) from missing
        resolution = resources.resolve(collection)
        if resolution.failed:
            raise SelectionError(
                "Some members of the collection could not be read: "
                + "; ".join(sorted(resolution.failed.values()))
            )
        hashes = sorted(
            {
                p.artifact.content_sha256
                for p in resolution.papers
                if p.artifact.content_sha256
            }
        )
        paper_ids = self._paper_ids(pinned, hashes)
        statements = self._statements(
            pinned, paper_ids, model_id, prompt_id, chunker_id
        )
        return Selection(
            snapshot=snapshot,
            collection_id=collection_id,
            model_id=model_id,
            prompt_id=prompt_id,
            chunker_id=chunker_id,
            collection_papers=len(resolution.papers),
            ingested_papers=len(paper_ids),
            statements=statements,
        )

    @staticmethod
    def _paper_ids(rows: RowStore, hashes: list[str]) -> list[str]:
        found: set[str] = set()
        for batch in batches(hashes):
            found.update(
                row["paper_id"]
                for row in rows.query(
                    "SELECT paper_id FROM papers "  # nosec B608 - values go through sql.literal
                    f"WHERE content_sha256 IN {in_list(list(batch))}"
                )
            )
        return sorted(found)

    @staticmethod
    def _statements(
        rows: RowStore,
        paper_ids: list[str],
        model_id: str,
        prompt_id: str,
        chunker_id: str,
    ) -> list[Statement]:
        out: list[Statement] = []
        for batch in batches(paper_ids):
            out.extend(
                Statement(r["item_id"], r["paper_id"], r["chunk_id"], r["text"] or "")
                for r in rows.query(
                    "SELECT ei.item_id, ei.paper_id, ei.chunk_id, ei.text "  # nosec B608 - values go through sql.literal
                    "FROM extracted_items ei JOIN extractions e "
                    "ON e.extraction_id = ei.extraction_id AND e.status = 'succeeded' "
                    "JOIN chunks c ON c.chunk_id = ei.chunk_id "
                    f"AND c.chunker_id = {literal(chunker_id)} "
                    f"WHERE ei.prompt_id = {literal(prompt_id)} "
                    f"AND e.model_id = {literal(model_id)} "
                    f"AND ei.paper_id IN {in_list(list(batch))}"
                )
            )
        return sorted(out, key=lambda s: s.item_id)

"""Read the published PubMed dataset contract; no PubMed code dependency.

Reads ``queries``, ``query_papers`` and ``papers``, and ``artifacts`` (a ready
PDF) to scope the cited works to the members that have one."""

from naas_abi_core.services.dataset.DatasetPort import DatasetNotFoundError

from openalex.adapters.secondary.openalex_dataset_store import literal
from openalex.domain.openalex_errors import EnrichmentNotFound


class PubmedCatalog:
    def __init__(self, dataset):
        self.dataset = dataset

    def queries(self):
        try:
            self.dataset.describe("queries", namespace="pubmed")
        except DatasetNotFoundError:
            return []
        return self.dataset.query(
            "SELECT * FROM queries ORDER BY created_at DESC", namespace="pubmed"
        ).rows

    def capture(self, query_id):
        try:
            snapshot = self.dataset.describe(
                "query_papers", namespace="pubmed"
            ).snapshot_id
        except DatasetNotFoundError as exc:
            raise EnrichmentNotFound("PubMed dataset is unavailable") from exc
        query = self.dataset.query(
            f"SELECT * FROM queries WHERE query_id = {literal(query_id)}",
            namespace="pubmed",
            snapshot_id=snapshot,
        ).rows
        if not query:
            raise EnrichmentNotFound(query_id)
        total = self.dataset.query(
            f"SELECT count(*) AS n FROM query_papers m JOIN papers p ON p.pmid=m.pmid WHERE m.query_id={literal(query_id)}",
            namespace="pubmed",
            snapshot_id=snapshot,
        ).rows[0]["n"]
        return query[0], snapshot, total

    def page(self, query_id, snapshot, cursor, limit):
        return self.dataset.query(
            f"SELECT p.* FROM query_papers m JOIN papers p ON p.pmid=m.pmid WHERE m.query_id={literal(query_id)} AND p.pmid > {literal(cursor)} ORDER BY p.pmid LIMIT {int(limit)}",
            namespace="pubmed",
            snapshot_id=int(snapshot),
        ).rows

    def members(self, query_id, with_pdf=False):
        """The PMIDs of a saved query; ``with_pdf``: only the ones with a
        ready PDF (``artifacts``, contract version 1)."""
        pdf = (
            " AND EXISTS (SELECT 1 FROM artifacts a WHERE a.pmid = m.pmid "
            "AND a.status = 'ready' AND a.contract_version = 1)"
            if with_pdf
            else ""
        )
        try:
            for table in ("queries", "query_papers", "artifacts"):
                self.dataset.describe(table, namespace="pubmed")
        except DatasetNotFoundError as exc:
            raise EnrichmentNotFound("PubMed dataset is unavailable") from exc
        if not self.dataset.query(
            f"SELECT 1 FROM queries WHERE query_id = {literal(query_id)}",
            namespace="pubmed",
        ).rows:
            raise EnrichmentNotFound(query_id)
        return [
            row["pmid"]
            for row in self.dataset.query(
                f"SELECT DISTINCT m.pmid FROM query_papers m WHERE m.query_id = {literal(query_id)}{pdf} ORDER BY m.pmid",
                namespace="pubmed",
            ).rows
        ]

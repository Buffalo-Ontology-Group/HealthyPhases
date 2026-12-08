"""The port to OntoChimp."""

from typing import Protocol

from ontochimp.domain.models import ProjectTerms


class OntochimpPort(Protocol):
    def retrieve_project_terms(self, project_key: int) -> ProjectTerms:
        """The terms that OntoChimp keeps for ``project_key``.

        Raises ``UpstreamRejectedError``, ``UpstreamTimeoutError`` or
        ``UpstreamError`` (``ontochimp.domain.errors``).
        """
        ...

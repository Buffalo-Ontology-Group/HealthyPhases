"""Look up the terms of a project key, or say what is missing."""

from collections.abc import Sequence
from typing import Any

from ontochimp.application.ports import OntochimpPort
from ontochimp.domain.errors import NotConfiguredError
from ontochimp.domain.models import ProjectTerms, parse_project_key


class TermsLookup:
    """``port`` is ``None`` when a required setting is missing; ``missing``
    gives the names of the missing settings."""

    def __init__(self, port: OntochimpPort | None, missing: Sequence[str] = ()):
        if port is None and not missing:
            raise ValueError("TermsLookup: give a port or the missing settings")
        self._port = port
        self._missing = [] if port is not None else list(missing)

    def settings(self) -> dict[str, Any]:
        return {"configured": self._port is not None, "missing": list(self._missing)}

    def project_terms(self, raw_key: object) -> ProjectTerms:
        """The terms of ``raw_key``. Raises ``InvalidKeyError`` for a bad key,
        then ``NotConfiguredError`` when a setting is missing."""
        project_key = parse_project_key(raw_key)
        if self._port is None:
            raise NotConfiguredError(self._missing)
        return self._port.retrieve_project_terms(project_key)

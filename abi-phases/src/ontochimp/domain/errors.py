"""Errors of the ontochimp module.

Each message is shown to users as the API's ``detail``. No message contains
the OntoChimp URL: the messages use our own words, the status code and, for
a 422, the detail that OntoChimp sent (the client removes the URL from it).
"""

from collections.abc import Sequence


class OntochimpError(Exception):
    """The base of every error of this module."""


class NotConfiguredError(OntochimpError):
    """A required setting is missing; ``missing`` gives the names."""

    def __init__(self, missing: Sequence[str]):
        self.missing = list(missing)
        super().__init__(
            "OntoChimp is not configured on this deployment: set "
            + ", ".join(self.missing)
            + " in the deployment's environment."
        )


class InvalidKeyError(OntochimpError, ValueError):
    """A project key that is not a whole number in the accepted range."""


class UpstreamRejectedError(OntochimpError):
    """OntoChimp refused the request (422); ``detail`` is its reason."""

    def __init__(self, detail: str):
        self.detail = detail
        super().__init__(f"OntoChimp refused the request: {detail}")


class UpstreamTimeoutError(OntochimpError):
    """OntoChimp did not answer in time."""


class UpstreamError(OntochimpError):
    """OntoChimp could not be reached, or its answer is not usable."""

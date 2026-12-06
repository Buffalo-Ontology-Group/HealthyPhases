class PublicationNotFound(LookupError):
    """A query, paper or request does not exist."""


class AcquisitionError(RuntimeError):
    """Remote content could not be retrieved or validated."""


class FullTextUnavailable(AcquisitionError):
    """No distributed PDF is available for this paper."""


class RequestAlreadyClaimed(RuntimeError):
    """Another run already owns this request."""


class MissingSummary(AcquisitionError):
    """PubMed gave no usable summary for one PMID."""

    def __init__(self, pmid: str, message: str) -> None:
        super().__init__(message)
        self.pmid = pmid

    def __reduce__(self):
        return type(self), (self.pmid, str(self))


class RefreshIncomplete(AcquisitionError):
    """A refresh stopped early. ``result`` holds what it did before it stopped."""

    def __init__(self, message: str, result: dict) -> None:
        super().__init__(message)
        self.result = result

    def __reduce__(self):
        return type(self), (str(self), self.result)

"""The OntoChimp client: ``POST /ontochimp_retrieve_proj``, and nothing else.

The OntoChimp API has no authentication, and some of its routes write to
OntoChimp's database. This client knows one route only, which reads. It
does not follow redirects: a redirect could send the request to another host
or to another route.

No error message and no log line contains the OntoChimp URL. The exceptions
of ``requests`` contain it, so only their type name is logged.
"""

import json
import time
from typing import Any
from urllib.parse import urlsplit

import requests
from naas_abi_core import logger
from urllib3.exceptions import ReadTimeoutError

from ontochimp.domain.errors import (
    UpstreamError,
    UpstreamRejectedError,
    UpstreamTimeoutError,
)
from ontochimp.domain.models import ProjectTerms
from ontochimp.domain.parse import parse_project_terms

#: The only OntoChimp route that this module calls.
RETRIEVE_PROJECT_ROUTE = "/ontochimp_retrieve_proj"
CONNECT_TIMEOUT = 10.0
READ_TIMEOUT = 30.0
MAX_RESPONSE_BYTES = 1024 * 1024
#: The longest 422 detail that is passed on to users.
MAX_DETAIL_CHARS = 500


class OntochimpHttp:
    """``api_url`` is a normalized URL (``factory.normalize_api_url``)."""

    def __init__(
        self,
        api_url: str,
        *,
        session: requests.Session | None = None,
        connect_timeout: float = CONNECT_TIMEOUT,
        read_timeout: float = READ_TIMEOUT,
        max_bytes: int = MAX_RESPONSE_BYTES,
    ):
        self._url = api_url.rstrip("/") + RETRIEVE_PROJECT_ROUTE
        self._hidden = (api_url.rstrip("/"), urlsplit(api_url).netloc)
        self._session = session or requests.Session()
        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout
        self._max_bytes = max_bytes

    def __repr__(self) -> str:
        return "OntochimpHttp()"

    def retrieve_project_terms(self, project_key: int) -> ProjectTerms:
        status, body = self._post({"analysis_run_keys": [project_key]})
        if 300 <= status < 400:
            logger.warning(f"ontochimp: redirect {status} not followed")
            raise UpstreamError(
                f"OntoChimp answered with a redirect ({status}), which is not followed."
            )
        if status == 422:
            raise UpstreamRejectedError(self._detail(body))
        if status != 200:
            raise UpstreamError(f"OntoChimp answered with status {status}.")
        return parse_project_terms(self._json(body), project_key)

    def _post(self, body: dict[str, Any]) -> tuple[int, bytes]:
        started = time.monotonic()
        budget = self._connect_timeout + self._read_timeout
        try:
            with self._session.post(
                self._url,
                json=body,
                headers={"Accept": "application/json"},
                timeout=(self._connect_timeout, self._read_timeout),
                allow_redirects=False,
                stream=True,
            ) as response:
                declared = response.headers.get("Content-Length", "")
                if declared.isdigit() and int(declared) > self._max_bytes:
                    raise self._too_large()
                chunks, size = [], 0
                for chunk in response.iter_content(chunk_size=65536):
                    size += len(chunk)
                    if size > self._max_bytes:
                        raise self._too_large()
                    # The read timeout is for each read: a server that sends
                    # a few bytes at a time must not hold the request longer.
                    if time.monotonic() - started > budget:
                        raise requests.Timeout()
                    chunks.append(chunk)
                return response.status_code, b"".join(chunks)
        except requests.Timeout as exc:
            raise self._timeout(exc) from None
        except requests.ConnectionError as exc:
            # requests gives a timeout during the body read as a ConnectionError.
            if exc.args and isinstance(exc.args[0], ReadTimeoutError):
                raise self._timeout(exc) from None
            logger.warning(f"ontochimp: no connection ({type(exc).__name__})")
            raise UpstreamError(
                "Could not connect to OntoChimp. Try again in a moment."
            ) from None
        except requests.RequestException as exc:
            logger.warning(f"ontochimp: request failed ({type(exc).__name__})")
            raise UpstreamError("The request to OntoChimp failed.") from None

    def _timeout(self, exc: Exception) -> UpstreamTimeoutError:
        logger.warning(f"ontochimp: timeout ({type(exc).__name__})")
        return UpstreamTimeoutError(
            f"OntoChimp did not answer within {self._read_timeout:g} seconds. "
            "Try again in a moment."
        )

    def _too_large(self) -> UpstreamError:
        return UpstreamError(
            f"OntoChimp sent an answer larger than {self._max_bytes // 1024} KiB."
        )

    @staticmethod
    def _json(body: bytes) -> Any:
        try:
            return json.loads(body)
        except (UnicodeDecodeError, ValueError):
            raise UpstreamError("OntoChimp sent an answer that is not JSON.") from None

    def _detail(self, body: bytes) -> str:
        """OntoChimp's reason for a 422, without the OntoChimp URL."""
        try:
            detail = json.loads(body).get("detail")
        except (UnicodeDecodeError, ValueError, AttributeError):
            detail = None
        if not isinstance(detail, str) or not detail.strip():
            return "OntoChimp gave no reason."
        text = detail.strip()
        for hidden in self._hidden:
            if hidden:
                text = text.replace(hidden, "OntoChimp")
        if len(text) > MAX_DETAIL_CHARS:
            text = text[: MAX_DETAIL_CHARS - 1] + "…"
        return text

"""The OntoChimp client: ``POST /ontochimp_retrieve_proj``, and nothing else.

The OntoChimp API has no authentication, and some of its routes write to
OntoChimp's database. This client knows one route only, which reads. It
does not follow redirects: a redirect could send the request to another host
or to another route.

Time limits: 10 s to connect, 30 s for each read, and 40 s from the start of
the request to the end of the body. The body is read with ``read1``, which
gives the bytes that are there now, and before each read the socket timeout
is set to the time that is left, so a server that sends a few bytes at a
time cannot hold the request past the 40 s. (The status line and the headers
have the 30 s limit for each read only: ``requests`` reads them.)

No error message and no log line contains the OntoChimp URL. The exceptions
of ``requests`` and ``urllib3`` contain it, so only their type name is logged.
"""

import json
import re
import time
from typing import Any
from urllib.parse import urlsplit

import requests
from naas_abi_core import logger
from urllib3.exceptions import HTTPError as Urllib3Error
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
_READ_SIZE = 65536


class _FullAnswerTimeout(Exception):
    """The body did not end before the limit for the full answer."""


class OntochimpHttp:
    """``api_url`` is a normalized URL (``factory.normalize_api_url``).

    Each request uses a new ``requests.Session`` (a session is not safe to
    share between the threads of the API); ``session`` is for tests.
    """

    def __init__(
        self,
        api_url: str,
        *,
        session: requests.Session | None = None,
        connect_timeout: float = CONNECT_TIMEOUT,
        read_timeout: float = READ_TIMEOUT,
        max_bytes: int = MAX_RESPONSE_BYTES,
    ):
        base = api_url.rstrip("/")
        parts = urlsplit(base)
        self._url = base + RETRIEVE_PROJECT_ROUTE
        # Longest first, so that the base URL goes before its host name.
        self._hidden = tuple(
            dict.fromkeys(text for text in (base, parts.netloc, parts.hostname) if text)
        )
        self._session = session
        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout
        self._full_answer_timeout = connect_timeout + read_timeout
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
        deadline = time.monotonic() + self._full_answer_timeout
        session = self._session or requests.Session()
        try:
            with session.post(
                self._url,
                json=body,
                # No compression: the size limit is then on the bytes received.
                headers={"Accept": "application/json", "Accept-Encoding": "identity"},
                timeout=(self._connect_timeout, self._read_timeout),
                allow_redirects=False,
                stream=True,
            ) as response:
                return response.status_code, self._read_body(response, deadline)
        except _FullAnswerTimeout:
            raise self._timeout(
                "_FullAnswerTimeout",
                "OntoChimp did not send its full answer within "
                f"{self._full_answer_timeout:g} seconds. Try again in a moment.",
            ) from None
        except requests.ConnectTimeout:
            raise self._timeout(
                "ConnectTimeout",
                "OntoChimp did not accept the connection within "
                f"{self._connect_timeout:g} seconds. Try again in a moment.",
            ) from None
        except (requests.Timeout, ReadTimeoutError) as exc:
            raise self._read_timed_out(exc) from None
        except requests.ConnectionError as exc:
            # requests gives a timeout during the body read as a ConnectionError.
            if exc.args and isinstance(exc.args[0], ReadTimeoutError):
                raise self._read_timed_out(exc) from None
            logger.warning(f"ontochimp: no connection ({type(exc).__name__})")
            raise UpstreamError(
                "Could not connect to OntoChimp. Try again in a moment."
            ) from None
        except (requests.RequestException, Urllib3Error, OSError) as exc:
            logger.warning(f"ontochimp: request failed ({type(exc).__name__})")
            raise UpstreamError("The request to OntoChimp failed.") from None
        finally:
            if self._session is None:
                session.close()

    def _read_body(self, response: requests.Response, deadline: float) -> bytes:
        declared = response.headers.get("Content-Length", "")
        if declared.isdigit() and int(declared) > self._max_bytes:
            raise self._too_large()
        raw = response.raw
        sock = getattr(getattr(raw, "connection", None), "sock", None)
        chunks, size = [], 0
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise _FullAnswerTimeout()
            if sock is not None:
                # A read that waits past the deadline stops at the deadline.
                sock.settimeout(min(self._read_timeout, left))
            try:
                chunk = raw.read1(_READ_SIZE, decode_content=True)
            except ReadTimeoutError:
                # The socket timeout was the time left: the deadline stopped it.
                if deadline - time.monotonic() < 0.05:
                    raise _FullAnswerTimeout() from None
                raise
            if not chunk:
                return b"".join(chunks)
            size += len(chunk)
            if size > self._max_bytes:
                raise self._too_large()
            chunks.append(chunk)

    def _read_timed_out(self, exc: Exception) -> UpstreamTimeoutError:
        return self._timeout(
            type(exc).__name__,
            f"OntoChimp did not answer within {self._read_timeout:g} seconds. "
            "Try again in a moment.",
        )

    @staticmethod
    def _timeout(cause: str, message: str) -> UpstreamTimeoutError:
        logger.warning(f"ontochimp: timeout ({cause})")
        return UpstreamTimeoutError(message)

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
        if isinstance(detail, list):
            # FastAPI's validation errors: [{"loc": [...], "msg": "..."}, ...]
            messages = [
                item["msg"].strip()
                for item in detail
                if isinstance(item, dict)
                and isinstance(item.get("msg"), str)
                and item["msg"].strip()
            ]
            detail = "; ".join(messages)
        if not isinstance(detail, str) or not detail.strip():
            return "OntoChimp gave no reason."
        text = detail.strip()
        for hidden in self._hidden:
            text = re.sub(re.escape(hidden), "OntoChimp", text, flags=re.IGNORECASE)
        if len(text) > MAX_DETAIL_CHARS:
            text = text[: MAX_DETAIL_CHARS - 1] + "…"
        return text

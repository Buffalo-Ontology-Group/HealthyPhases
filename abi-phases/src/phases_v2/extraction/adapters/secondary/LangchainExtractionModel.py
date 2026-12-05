"""Extract validated arguments from one forced LangChain tool call."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Any

from phases_v2.extraction.adapters.secondary.extraction_tool_schema import (
    ExtractionToolSchema,
    InvalidArguments,
    ToolSchema,
)
from phases_v2.extraction.interfaces import (
    LEGACY_OUTPUT_KEYS,
    InvalidAnswer,
    ModelFailed,
)

# Provider SDKs and HTTP clients name the same few conditions differently, so
# these are matched by class name down the MRO rather than importing every
# vendor's exception types into an adapter that is meant to be vendor-neutral.
_TRANSIENT_ERROR_NAMES = frozenset(
    {
        "APIConnectionError",
        "APITimeoutError",
        "ConnectError",
        "ConnectTimeout",
        "ReadTimeout",
        "ReadError",
        "WriteTimeout",
        "PoolTimeout",
        "RemoteProtocolError",
        "RateLimitError",
        "InternalServerError",
        "OverloadedError",
    }
)
# 408 request timeout, 409 provider-side conflict, 429 rate limit.
_TRANSIENT_STATUSES = frozenset({408, 409, 429})


def is_transient(failure: BaseException) -> bool:
    """Whether the same call could succeed if it were simply made again."""
    if isinstance(failure, (ConnectionError, TimeoutError)):
        return True
    status = getattr(failure, "status_code", None)
    if isinstance(status, int):
        return status in _TRANSIENT_STATUSES or status >= 500
    return any(cls.__name__ in _TRANSIENT_ERROR_NAMES for cls in type(failure).__mro__)


class NotAToolCallMessage(ValueError):
    """A stored answer is not a serialized tool-call message, so it cannot be
    read the way a live call is."""


@dataclass(frozen=True)
class Usage:
    """Calls answered by the provider, and the tokens it reported for them."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class LangchainExtractionModel:
    """One forced tool call per request.

    ``schema``: the tool and its check; by default the extraction contract
    of ``output_key``. Every answer the provider returns, valid or not, adds
    the tokens it reports to :meth:`usage`, so a stage can print its real
    cost.
    """

    def __init__(
        self,
        chat_model: Any,
        output_key: str = "results",
        schema: ToolSchema | None = None,
    ):
        self._output_key = output_key
        self._schema = (
            schema if schema is not None else ExtractionToolSchema(output_key)
        )
        self._chat_model = chat_model.bind_tools(
            [self._schema.tool],
            tool_choice=self._schema.tool_name,
            parallel_tool_calls=False,
        )
        self._lock = threading.Lock()
        self._usage = Usage()

    @property
    def tool(self) -> dict:
        """The tool sent with every request (it counts as input tokens)."""
        return self._schema.tool

    def usage(self) -> Usage:
        with self._lock:
            return self._usage

    def _count(self, response: Any) -> None:
        metadata = getattr(response, "usage_metadata", None) or {}
        with self._lock:
            self._usage = Usage(
                self._usage.calls + 1,
                self._usage.input_tokens + int(metadata.get("input_tokens") or 0),
                self._usage.output_tokens + int(metadata.get("output_tokens") or 0),
            )

    def complete(self, prompt: str) -> str:
        if not prompt.strip():
            raise ModelFailed("refusing to send an empty prompt")

        try:
            response = self._chat_model.invoke(prompt)
        except Exception as failure:  # One provider failure costs one chunk.
            raise ModelFailed(
                f"{self._schema.label} tool call failed: {failure}",
                transient=is_transient(failure),
            ) from failure

        self._count(response)
        return _read_answer(response, self._schema, self._output_key)

    @staticmethod
    def reread(
        raw_response: str, output_key: str, schema: ToolSchema | None = None
    ) -> str:
        """Read a stored failed answer again, exactly as a live call reads one.

        ``raw_response`` is the message a failed call kept. Nothing is sent to
        the model. Raises :class:`InvalidAnswer` as a live call would,
        :class:`NotAToolCallMessage` when there is no message to read, and
        :class:`UnknownOutput` when ``output_key`` has no output contract.
        """
        from langchain_core.messages import AIMessage

        schema = schema if schema is not None else ExtractionToolSchema(output_key)
        try:
            decoded = json.loads(raw_response)
        except (TypeError, ValueError) as failure:
            raise NotAToolCallMessage("stored answer is not JSON") from failure
        # A failed call stores ``AIMessage.model_dump_json()``, which always
        # carries ``"type": "ai"``, the type tag of a model reply. Anything else
        # is not such a reply, whatever keys it happens to have.
        if not isinstance(decoded, dict) or decoded.get("type") != "ai":
            raise NotAToolCallMessage("stored answer is not a tool-call message")
        try:
            response = AIMessage.model_validate(decoded)
        except Exception as failure:  # noqa: BLE001 - any rebuild failure means the same
            raise NotAToolCallMessage(
                f"stored answer is not a tool-call message: {failure}"
            ) from failure
        return _read_answer(response, schema, output_key)


def _read_answer(response: Any, schema: ToolSchema, output_key: str) -> str:
    """The validated tool arguments of ``response``, serialized.

    Raises :class:`InvalidAnswer`, carrying the whole message as its raw
    response, when the answer breaks the output contract.
    """
    raw = None
    try:
        raw = response.model_dump_json()
        calls = response.tool_calls
        if response.invalid_tool_calls or len(calls) != 1:
            raise ValueError(f"expected exactly one valid {schema.label} tool call")
        call = calls[0]
        if call["name"] != schema.tool_name:
            raise ValueError("model called an unexpected tool")
        arguments = _current_key(call["args"], output_key)
        schema.validate(arguments)
        # Keep the existing string port and stored response shape. The body
        # comes only from validated tool arguments, never message prose.
        return json.dumps(arguments, ensure_ascii=False)
    except InvalidArguments as failure:
        raise InvalidAnswer(str(failure), raw_response=raw) from failure
    except Exception as failure:  # One unreadable answer costs one chunk.
        raise InvalidAnswer(
            f"{schema.label} tool call failed: {failure}", raw_response=raw
        ) from failure


def _current_key(arguments: Any, output_key: str) -> Any:
    """Accept the answer under a key this output used to be returned as.

    A renamed prompt keeps its earlier wording, which asks for the earlier
    key; a model that follows the wording rather than the tool schema is
    still giving the right answer.
    """
    if not isinstance(arguments, dict) or output_key in arguments:
        return arguments
    for legacy in LEGACY_OUTPUT_KEYS.get(output_key, ()):
        if set(arguments) == {legacy}:
            return {output_key: arguments[legacy]}
    return arguments

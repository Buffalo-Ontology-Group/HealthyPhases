"""Input tokens of the embedding model, counted locally with tiktoken.

The count is exact for OpenAI's embedding models, so the estimate shown
before a run is the price the run pays.
"""

from __future__ import annotations

from typing import Any

from phases_v2.projection.adapters.secondary.OpenAIEmbedder import MODEL


class TiktokenCounter:
    def __init__(self, model: str = MODEL):
        self._model = model
        self._encoding: Any = None

    def count(self, texts: list[str]) -> int:
        if not texts:
            return 0
        if self._encoding is None:
            import tiktoken

            try:
                self._encoding = tiktoken.encoding_for_model(self._model)
            except Exception as error:
                # The first use downloads the encoding; without it there is no
                # estimate, and a run must not start without one.
                raise RuntimeError(
                    f"Could not load the token encoding of {self._model} to "
                    f"estimate the embedding cost: {error}"
                ) from error
        return sum(
            len(tokens)
            for tokens in self._encoding.encode_batch(texts, disallowed_special=())
        )

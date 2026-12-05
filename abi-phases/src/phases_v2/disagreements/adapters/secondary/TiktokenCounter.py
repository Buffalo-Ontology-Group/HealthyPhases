"""Counts the tokens the embedding model reads, for the estimate before a run.

The same tokenizer the embedding client uses to split long inputs, so the
estimate is the number of tokens the provider bills.
"""

from __future__ import annotations

from phases_v2.projection.adapters.secondary.OpenAIEmbedder import MODEL


class TiktokenCounter:
    def __init__(self, model: str = MODEL):
        self._model = model
        self._encoding = None

    def __call__(self, texts: list[str]) -> int:
        if not texts:
            return 0
        if self._encoding is None:
            import tiktoken

            self._encoding = tiktoken.encoding_for_model(self._model)
        return sum(
            len(tokens) for tokens in self._encoding.encode_ordinary_batch(texts)
        )

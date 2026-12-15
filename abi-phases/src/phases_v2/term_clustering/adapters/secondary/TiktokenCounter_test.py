"""The token counter. tiktoken downloads an encoding on first use, so the tests
give it a local one instead of reaching the network."""

from __future__ import annotations

import pytest
import tiktoken

from phases_v2.term_clustering.adapters.secondary.TiktokenCounter import TiktokenCounter


class WordEncoding:
    def __init__(self):
        self.calls = 0

    def encode_batch(self, texts, disallowed_special=()):
        self.calls += 1
        return [text.split() for text in texts]


def test_tokens_are_counted_over_every_text(monkeypatch):
    encoding = WordEncoding()
    asked = []
    monkeypatch.setattr(
        tiktoken, "encoding_for_model", lambda model: asked.append(model) or encoding
    )
    counter = TiktokenCounter()

    assert counter.count(["older adults live alone", "they rest"]) == 6
    assert counter.count(["one more"]) == 2
    assert asked == ["text-embedding-3-large"]


def test_no_texts_need_no_encoding(monkeypatch):
    monkeypatch.setattr(tiktoken, "encoding_for_model", pytest.fail)

    assert TiktokenCounter().count([]) == 0


def test_an_encoding_that_cannot_load_stops_the_estimate(monkeypatch):
    def offline(model):
        raise OSError("no network")

    monkeypatch.setattr(tiktoken, "encoding_for_model", offline)

    with pytest.raises(RuntimeError, match="estimate the embedding cost: no network"):
        TiktokenCounter().count(["a"])

from types import SimpleNamespace

from phases_v2.disagreements.adapters.secondary.TiktokenCounter import TiktokenCounter


def test_tokens_are_counted_with_the_embedding_models_encoding(monkeypatch):
    import tiktoken

    asked = []

    def encoding_for_model(model):
        asked.append(model)
        return SimpleNamespace(
            encode_ordinary_batch=lambda texts: [t.split() for t in texts]
        )

    monkeypatch.setattr(tiktoken, "encoding_for_model", encoding_for_model)
    counter = TiktokenCounter()
    assert counter(["spending time alone", "loneliness"]) == 4
    assert counter(["solitude"]) == 1
    assert asked == ["text-embedding-3-large"]


def test_no_text_loads_no_encoding(monkeypatch):
    import tiktoken

    def refuse(_model):
        raise AssertionError("must not load an encoding")

    monkeypatch.setattr(tiktoken, "encoding_for_model", refuse)
    assert TiktokenCounter()([]) == 0

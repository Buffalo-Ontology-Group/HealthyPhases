from types import SimpleNamespace

import pytest

from phases_v2.disagreements import factory
from phases_v2.disagreements.adapters.secondary.DatasetClaimStore_test import (
    rows,  # noqa: F401 - the fixture
)
from phases_v2.disagreements.domain import CandidateRule
from phases_v2.disagreements.fakes import FakeEndIndex, TableEmbedder
from phases_v2.models.catalog import DECLARED_MODELS

MODEL = DECLARED_MODELS[0].model_id


def engine_for(live):
    return SimpleNamespace(
        services=SimpleNamespace(dataset=live._dataset),
        modules={
            "phases_v2": SimpleNamespace(
                configuration=SimpleNamespace(papers_root="phases_v2")
            )
        },
    )


def test_the_wired_stage_uses_the_shared_embedding_model_in_its_rule(rows):  # noqa: F811
    messages = []
    report = factory.find_pairs(
        engine_for(rows),
        model_id=MODEL,
        embedder=TableEmbedder(),
        index=FakeEndIndex(),
        count_tokens=lambda texts: len(texts),
        log=messages.append,
    )
    assert report.rule_id == CandidateRule("text-embedding-3-large").rule_id
    assert report.pairs_written == 18
    assert report.estimate.usd == pytest.approx(2 / 1e6 * 0.13)
    assert messages and messages[0].startswith("Embedding estimate")
    [rule] = rows.query("SELECT DISTINCT embedding_model, k FROM claim_pairs")
    assert rule == {"embedding_model": "text-embedding-3-large", "k": 10}


def test_the_scope_is_the_papers_named_or_a_collections():
    engine = SimpleNamespace()
    assert factory.scope_paper_ids(engine, None, None) is None
    assert factory.scope_paper_ids(engine, ["p1"], None) == ["p1"]
    with pytest.raises(ValueError, match="not both"):
        factory.scope_paper_ids(engine, ["p1"], "c1")


def test_a_collection_is_resolved_to_its_papers(monkeypatch):
    import phases_v2.app.factory as app_factory

    asked = []
    service = SimpleNamespace(
        resources=SimpleNamespace(
            paper_ids=lambda cid: asked.append(cid) or ["p1", "p2"]
        )
    )
    monkeypatch.setattr(app_factory, "app_service", lambda engine, papers_root: service)
    engine = SimpleNamespace(
        modules={
            "phases_v2": SimpleNamespace(configuration=SimpleNamespace(papers_root="x"))
        }
    )
    assert factory.scope_paper_ids(engine, None, "c1") == ["p1", "p2"]
    assert asked == ["c1"]


def test_a_vector_store_other_than_qdrant_is_refused():
    engine = SimpleNamespace(
        services=SimpleNamespace(vector_store=SimpleNamespace(adapter=object()))
    )
    with pytest.raises(TypeError, match="Qdrant"):
        factory.end_index(engine)

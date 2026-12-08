"""The doubles and the adapters have every method the ports name."""

import inspect

import pytest

from phases_v2.disagreements import interfaces
from phases_v2.disagreements.adapters.secondary.DatasetArguersStore import (
    DatasetArguersStore,
)
from phases_v2.disagreements.adapters.secondary.DatasetClaimStore import (
    DatasetClaimStore,
)
from phases_v2.disagreements.adapters.secondary.DatasetJudgementStore import (
    DatasetJudgementStore,
)
from phases_v2.disagreements.adapters.secondary.QdrantEndIndex import QdrantEndIndex
from phases_v2.disagreements.fakes import (
    FakeArguerStore,
    FakeClaimStore,
    FakeEndIndex,
    FakeJudgementStore,
)


def methods(protocol) -> set[str]:
    return {
        name
        for name, value in vars(protocol).items()
        if inspect.isfunction(value) and not name.startswith("_")
    }


@pytest.mark.parametrize(
    ("protocol", "implementations"),
    [
        (interfaces.ClaimStore, (DatasetClaimStore, FakeClaimStore)),
        (interfaces.EndIndex, (QdrantEndIndex, FakeEndIndex)),
        (interfaces.JudgementStore, (DatasetJudgementStore, FakeJudgementStore)),
        (interfaces.ArguerStore, (DatasetArguersStore, FakeArguerStore)),
    ],
)
def test_every_port_method_is_implemented(protocol, implementations):
    for implementation in implementations:
        missing = methods(protocol) - set(dir(implementation))
        assert not missing, f"{implementation.__name__} lacks {sorted(missing)}"


def test_the_collection_and_ledger_names_are_the_modules():
    assert interfaces.ENDS_COLLECTION.startswith("phases_v2_")
    assert interfaces.VECTOR_CLAIM_ENDS.startswith("vector_")


def test_the_ends_collection_model_is_the_shared_embedders():
    from phases_v2.projection.adapters.secondary.OpenAIEmbedder import MODEL

    assert interfaces.ENDS_MODEL == MODEL

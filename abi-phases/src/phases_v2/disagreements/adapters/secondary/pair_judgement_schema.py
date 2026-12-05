"""The tool of the pair prompt, from ``contracts/pair_judgement.proto``.

As for extraction (``extraction_tool_schema``), the proto states what we ask
for, and the tool schema sent with every call is derived from it; answers are
checked by Protovalidate under the accepted limits (every ``max_len`` raised to
``ACCEPTED_MAX_LEN``). The rules between fields (a link other than ``none``
with an end ``different`` is rejected) are CEL rules of the message, run
unchanged.
"""

from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

from phases_v2.disagreements import contracts
from phases_v2.extraction.adapters.secondary.extraction_tool_schema import (
    ToolSchema,
    contract_pools,
)

PACKAGE = "phases_v2.disagreements.v1"
MESSAGE = f"{PACKAGE}.PairJudgementOutput"
TOOL_NAME = "submit_judgement"


@lru_cache(maxsize=1)
def _pools():
    return contract_pools(
        files(contracts).joinpath("pair_judgement.pb").read_bytes(), PACKAGE
    )


def pair_judgement_schema() -> ToolSchema:
    ask, accept = _pools()
    return ToolSchema(
        ask,
        accept,
        MESSAGE,
        tool_name=TOOL_NAME,
        description="Submit the judgement of the two claims.",
        label="pair judgement",
    )

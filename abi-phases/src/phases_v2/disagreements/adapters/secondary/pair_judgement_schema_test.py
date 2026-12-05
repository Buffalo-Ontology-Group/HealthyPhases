"""The pair contract: what the model is asked for, and what is accepted."""

import json

import pytest
from langchain_core.messages import AIMessage

from phases_v2.disagreements import judgement
from phases_v2.disagreements.adapters.secondary.pair_judgement_schema import (
    TOOL_NAME,
    pair_judgement_schema,
)
from phases_v2.extraction.adapters.secondary.extraction_tool_schema import (
    ACCEPTED_MAX_LEN,
    InvalidArguments,
)
from phases_v2.extraction.adapters.secondary.LangchainExtractionModel import (
    LangchainExtractionModel,
    Usage,
)
from phases_v2.extraction.interfaces import InvalidAnswer
from phases_v2.prompts.domain import PAIR_JUDGEMENT_OUTPUT_KEY

VALID = {
    "reason": "Same ends, same direction.",
    "subject_match": "same",
    "target_match": "narrower",
    "link": "supports",
    "direction": "a_to_b",
    "arguer_a": "this_paper",
    "arguer_b": "cited",
}


def _enum(values):
    return {"type": "string", "enum": list(values)}


def test_the_tool_sent_to_the_model_is_pinned():
    assert pair_judgement_schema().tool == {
        "type": "function",
        "function": {
            "name": "submit_judgement",
            "description": "Submit the judgement of the two claims.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "minLength": 1, "maxLength": 300},
                    "subject_match": _enum(judgement.MATCHES),
                    "target_match": _enum(judgement.MATCHES),
                    "link": _enum(judgement.LINKS),
                    "direction": _enum(judgement.DIRECTIONS),
                    "arguer_a": _enum(judgement.ARGUERS),
                    "arguer_b": _enum(judgement.ARGUERS),
                },
                "required": list(judgement.ANSWER_FIELDS),
                "additionalProperties": False,
            },
        },
    }


def test_a_valid_answer_is_accepted():
    pair_judgement_schema().validate(VALID)
    pair_judgement_schema().validate(
        VALID | {"link": "none", "direction": "none", "subject_match": "different"}
    )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"link": "opposes"}, "link: 'opposes' is not one of"),
        ({"arguer_a": "unattributed"}, "arguer_a: 'unattributed' is not one of"),
        ({"reason": ""}, "reason: is empty"),
        ({"extra": "x"}, "unexpected field(s) extra"),
        ({"direction": 3}, "direction: must be a string"),
    ],
)
def test_an_answer_that_breaks_a_field_rule_is_rejected(changes, message):
    with pytest.raises(
        InvalidArguments, match=message.replace("(", r"\(").replace(")", r"\)")
    ):
        pair_judgement_schema().validate(VALID | changes)


@pytest.mark.parametrize(
    "changes", [{"subject_match": "different"}, {"target_match": "different"}]
)
def test_a_link_with_an_end_different_is_rejected(changes):
    with pytest.raises(InvalidArguments, match="link_with_different_end"):
        pair_judgement_schema().validate(VALID | changes)


def test_a_link_without_a_direction_is_rejected():
    with pytest.raises(InvalidArguments, match="link_without_direction"):
        pair_judgement_schema().validate(VALID | {"direction": "none"})


def test_a_reason_past_the_asked_length_is_accepted_up_to_the_accepted_one():
    pair_judgement_schema().validate(VALID | {"reason": "x" * ACCEPTED_MAX_LEN})
    with pytest.raises(InvalidArguments, match="length 501 exceeds 500"):
        pair_judgement_schema().validate(VALID | {"reason": "x" * 501})


def test_every_answer_the_contract_accepts_the_domain_accepts():
    for link in judgement.LINKS:
        for direction in judgement.DIRECTIONS:
            for match in judgement.MATCHES:
                answer = VALID | {
                    "link": link,
                    "direction": direction,
                    "target_match": match,
                }
                try:
                    pair_judgement_schema().validate(answer)
                except InvalidArguments:
                    with pytest.raises(Exception):
                        judgement.parse_judgement(json.dumps(answer))
                else:
                    judgement.parse_judgement(json.dumps(answer))


class _Chat:
    def __init__(self, message):
        self.message = message

    def bind_tools(self, tools, **kwargs):
        self.tools, self.options = tools, kwargs
        return self

    def invoke(self, prompt):
        return self.message


def _message(args, tokens=(900, 80)):
    return AIMessage(
        content="",
        tool_calls=[{"name": TOOL_NAME, "args": args, "id": "call-1"}],
        usage_metadata={
            "input_tokens": tokens[0],
            "output_tokens": tokens[1],
            "total_tokens": sum(tokens),
        },
    )


def test_the_model_adapter_forces_the_pair_tool_and_counts_tokens():
    chat = _Chat(_message(VALID))
    model = LangchainExtractionModel(
        chat, PAIR_JUDGEMENT_OUTPUT_KEY, schema=pair_judgement_schema()
    )
    assert json.loads(model.complete("Judge the pair")) == VALID
    assert chat.options["tool_choice"] == TOOL_NAME
    assert model.tool["function"]["name"] == TOOL_NAME
    assert model.usage() == Usage(1, 900, 80)


def test_an_invalid_answer_keeps_the_message_and_still_counts_its_tokens():
    chat = _Chat(_message(VALID | {"target_match": "different"}))
    model = LangchainExtractionModel(
        chat, PAIR_JUDGEMENT_OUTPUT_KEY, schema=pair_judgement_schema()
    )
    with pytest.raises(InvalidAnswer) as failure:
        model.complete("Judge the pair")
    assert json.loads(failure.value.raw_response)["type"] == "ai"
    assert model.usage() == Usage(1, 900, 80)
    # Read again with no call, under the same contract.
    with pytest.raises(InvalidAnswer, match="link_with_different_end"):
        LangchainExtractionModel.reread(
            failure.value.raw_response,
            PAIR_JUDGEMENT_OUTPUT_KEY,
            pair_judgement_schema(),
        )


def test_a_provider_failure_names_the_pair_tool():
    from phases_v2.extraction.interfaces import ModelFailed

    class _Down(_Chat):
        def invoke(self, prompt):
            raise TimeoutError("read timed out")

    model = LangchainExtractionModel(
        _Down(None), PAIR_JUDGEMENT_OUTPUT_KEY, schema=pair_judgement_schema()
    )
    with pytest.raises(
        ModelFailed, match="^pair judgement tool call failed: read"
    ) as failure:
        model.complete("Judge the pair")
    assert failure.value.transient

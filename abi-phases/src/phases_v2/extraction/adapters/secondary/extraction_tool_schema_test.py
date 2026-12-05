"""What the model is asked for is pinned; what is accepted is wider.

Accepting longer answers must not change what any model receives: the tool
schema sent with every call, and the prompt texts (whose hash is the prompt id,
so a change would make every chunk outstanding again).
"""

import json
import re

import pytest

from phases_v2.extraction.adapters.secondary.extraction_tool_schema import (
    _ACCEPT_POOL,
    _ASK_POOL,
    _PACKAGE,
    ACCEPTED_MAX_ITEMS,
    ACCEPTED_MAX_LEN,
    ExtractionToolSchema,
    InvalidArguments,
    _field_rules,
)
from phases_v2.prompts.templates import declared_prompts

_TOOL = (
    '{"type": "function", "function": {"name": "submit_extraction", '
    '"description": "Submit the claims extracted from the provided text.", '
    '"parameters": PARAMETERS}}'
)


def _listed(key: str) -> str:
    return (
        '{"type": "object", "properties": {"KEY": {"type": "array", "items": '
        '{"type": "string", "minLength": 1}, "maxItems": 10}}, "required": '
        '["KEY"], "additionalProperties": false}'
    ).replace("KEY", key)


_RELATIONS = (
    '{"type": "object", "properties": {"relations": {"type": "array", "items": '
    '{"type": "object", "properties": {'
    '"subject_process": {"type": "string", "minLength": 1}, '
    '"subject_participant": {"type": "string", "minLength": 1}, '
    '"target_process": {"type": "string", "minLength": 1}, '
    '"direction": {"type": "string", "enum": ["increases", "decreases", "no-effect"]}, '
    '"evidence_text": {"type": "string", "minLength": 1, "maxLength": 200}}, '
    '"required": ["subject_process", "subject_participant", "target_process", '
    '"direction", "evidence_text"], "additionalProperties": false}, "maxItems": 8}}, '
    '"required": ["relations"], "additionalProperties": false}'
)


def _text(min_len=None, max_len=None):
    schema = {"type": "string"}
    if min_len is not None:
        schema["minLength"] = min_len
    if max_len is not None:
        schema["maxLength"] = max_len
    return schema


def _object(properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _array(items, max_items):
    return {"type": "array", "items": items, "maxItems": max_items}


def _enum(*values):
    return {"type": "string", "enum": list(values)}


_ARGUMENTS = _object(
    {
        "arguments": _array(
            _object(
                {
                    "arguer": _enum("this_paper", "cited", "unattributed"),
                    "citation": _text(max_len=100),
                    "conclusion": _text(1, 300),
                    "quote": _text(1, 200),
                    "status": _enum("finding", "hypothesis"),
                    "premises": _array(
                        _object({"statement": _text(1, 300), "quote": _text(1, 200)}),
                        4,
                    ),
                    "suppositions": _array(_text(1, 300), 4),
                    "subject": _text(max_len=200),
                    "direction": _enum("", "increases", "decreases", "no-effect"),
                    "target": _text(max_len=200),
                    "opposes": _array(
                        _object(
                            {
                                "claim": _text(1, 300),
                                "link": _enum("contradicts", "undermines"),
                                "quote": _text(1, 200),
                            }
                        ),
                        4,
                    ),
                }
            ),
            8,
        )
    }
)

SENT_TO_THE_MODEL = {
    key: _TOOL.replace("PARAMETERS", _listed(key))
    for key in (
        "results",
        "what",
        "causes",
        "how",
        "when",
        "where",
        "effects",
        "conditional_statement",
    )
} | {
    "relations": _TOOL.replace("PARAMETERS", _RELATIONS),
    "arguments": _TOOL.replace("PARAMETERS", json.dumps(_ARGUMENTS)),
}

# The current version of every declared prompt, and the earlier versions that
# are still declared. Their results are found by these ids.
PROMPT_IDS = {
    "solitude_what_bd3c4b6de030",
    "solitude_causes_f240dcd5f927",
    "solitude_how_defd55d659be",
    "solitude_when_dffb22ac3cdc",
    "solitude_where_eadbe78f900c",
    "solitude_effects_03b778eb43f1",
    "conditional_statement_06c299d1b873",
    "conditional_statement_1624d6b1d2f8",
    "probabilistic_processes_023d15a2ea4a",
    "arguments_a43291b3d4a0",
}


@pytest.mark.parametrize("output_key", sorted(SENT_TO_THE_MODEL))
def test_the_tool_schema_sent_to_the_model_is_unchanged(output_key):
    tool = ExtractionToolSchema(output_key).tool
    assert json.dumps(tool) == SENT_TO_THE_MODEL[output_key]


def test_every_declared_prompt_has_a_pinned_tool_schema():
    assert {prompt.output_key for prompt in declared_prompts()} <= set(
        SENT_TO_THE_MODEL
    )


def test_prompt_ids_are_unchanged():
    assert {prompt.prompt_id for prompt in declared_prompts()} == PROMPT_IDS


def test_prompts_still_ask_for_the_stricter_limits():
    texts = {prompt.name: prompt.template for prompt in declared_prompts()}
    assert "<= 200 characters" in texts["probabilistic_processes"]
    assert "0 to 8" in texts["probabilistic_processes"]
    assert "0 to 10" in texts["conditional_statement"]
    assert "0 to 8 claims" in texts["arguments"]


def test_the_accepted_limits_are_wider_than_the_asked_ones():
    assert ACCEPTED_MAX_LEN == 500
    assert ACCEPTED_MAX_ITEMS == 30
    schema = ExtractionToolSchema("relations")
    relation = {
        "subject_process": "a",
        "subject_participant": "b",
        "target_process": "c",
        "direction": "no-effect",
        "evidence_text": "x" * 500,
    }
    schema.validate({"relations": [relation] * 30})
    with pytest.raises(InvalidArguments, match="length 501 exceeds 500"):
        schema.validate({"relations": [relation | {"evidence_text": "x" * 501}]})


def _limits(pool):
    """Every (message.field, rule, limit) of the output package in ``pool``."""
    found = []

    def walk(message):
        for field in message.fields:
            rules = _field_rules(field)
            for kind, string in (
                ("max_len", rules.string),
                ("max_len", rules.repeated.items.string),
            ):
                if string.HasField("max_len"):
                    found.append((f"{message.name}.{field.name}", kind, string.max_len))
            if rules.repeated.HasField("max_items"):
                found.append(
                    (
                        f"{message.name}.{field.name}",
                        "max_items",
                        rules.repeated.max_items,
                    )
                )
        for nested in message.nested_types:
            walk(nested)

    file = pool.FindFileContainingSymbol(f"{_PACKAGE}.RelationsOutput")
    for message in file.message_types_by_name.values():
        walk(message)
    return found


def test_every_accepted_limit_is_at_least_the_accepted_value():
    asked = _limits(_ASK_POOL)
    accepted = _limits(_ACCEPT_POOL)
    assert [(name, kind) for name, kind, _ in accepted] == [
        (name, kind) for name, kind, _ in asked
    ]
    # 9 list limits and the evidence length, then the arguments: 5 list
    # limits and 9 text lengths.
    assert len(accepted) == 24
    floor = {"max_len": ACCEPTED_MAX_LEN, "max_items": ACCEPTED_MAX_ITEMS}
    for (name, kind, limit), (_, _, ask) in zip(accepted, asked):
        assert limit >= max(floor[kind], ask), name


# --- The arguments output -------------------------------------------------


def _argument(**changes):
    argument = {
        "arguer": "this_paper",
        "citation": "",
        "conclusion": "Time alone has no effect on loneliness in adults.",
        "quote": "time alone had no effect on loneliness (r = .02)",
        "status": "finding",
        "premises": [
            {"statement": "No correlation in 300 adults.", "quote": "r = .02"}
        ],
        "suppositions": [],
        "subject": "spending time alone",
        "direction": "no-effect",
        "target": "experiencing loneliness",
        "opposes": [
            {
                "claim": "Time alone increases loneliness.",
                "link": "contradicts",
                "quote": "Earlier work reported that time alone increases loneliness",
            }
        ],
    }
    return argument | changes


def test_a_valid_arguments_answer_is_accepted():
    schema = ExtractionToolSchema("arguments")
    schema.validate({"arguments": []})
    schema.validate(
        {
            "arguments": [
                _argument(),
                _argument(arguer="cited", citation="Smith et al., 2010", opposes=[]),
                # A source named by a claim of this paper, and an effect with
                # a part missing, are accepted; the projection drops the
                # incomplete effect.
                _argument(citation="(Smith et al., 2010)", direction=""),
                _argument(
                    arguer="unattributed",
                    status="hypothesis",
                    subject="",
                    direction="",
                    target="",
                    premises=[],
                    suppositions=["Loneliness is measured the same way."],
                ),
            ]
        }
    )


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"arguer": "the_model"}, "arguer: 'the_model' is not one of"),
        ({"arguer": "cited"}, "citation is required when arguer is cited"),
        ({"direction": "weakly increases"}, "direction: 'weakly increases' is not"),
        ({"status": "accepted"}, "status: 'accepted' is not one of"),
        ({"conclusion": ""}, "conclusion: is empty"),
        ({"premises": [{"statement": "x"}]}, "missing field(s) quote"),
        (
            {"opposes": [{"claim": "x", "link": "supports", "quote": "y"}]},
            "opposes[0].link: 'supports' is not one of",
        ),
        ({"speaker": "authors"}, "unexpected field(s) speaker"),
    ],
)
def test_an_invalid_argument_is_rejected_with_its_reason(changes, reason):
    with pytest.raises(InvalidArguments, match=re.escape(reason)):
        ExtractionToolSchema("arguments").validate(
            {"arguments": [_argument(**changes)]}
        )


def test_arguments_are_accepted_up_to_the_accepted_limits_only():
    schema = ExtractionToolSchema("arguments")
    long = _argument(
        quote="x" * 500,
        premises=[{"statement": "s", "quote": "q"}] * 30,
        opposes=[{"claim": "c", "link": "undermines", "quote": "q"}] * 30,
    )
    schema.validate({"arguments": [long] * 30})
    with pytest.raises(InvalidArguments, match="length 501 exceeds 500"):
        schema.validate({"arguments": [_argument(conclusion="x" * 501)]})
    with pytest.raises(InvalidArguments, match="31 items exceed 30"):
        schema.validate({"arguments": [_argument()] * 31})

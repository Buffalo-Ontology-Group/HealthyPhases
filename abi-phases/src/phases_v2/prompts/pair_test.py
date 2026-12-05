"""The pair prompt: its placeholders, its rendering, and that nothing that runs
chunk prompts ever offers it."""

import pytest
from naas_abi_core.services.dataset.adapters.secondary.DatasetSecondaryAdapterDuckLake import (
    DatasetSecondaryAdapterDuckLake,
)
from naas_abi_core.services.dataset.DatasetService import DatasetService

from phases_v2.datasets.row_store import DatasetRowStore
from phases_v2.datasets.store import ensure_datasets
from phases_v2.prompts.domain import (
    NOT_CHUNK_OUTPUT_KEYS,
    PAIR_JUDGEMENT_OUTPUT_KEY,
    PromptTemplate,
    chunk_prompt_sql,
    is_chunk_prompt,
    register_prompts,
)
from phases_v2.prompts.pair import (
    FIELDS,
    PLACEHOLDERS,
    PairPrompt,
    pair_prompt,
    register_pair_prompt,
)
from phases_v2.prompts.templates import declared_prompts

CLAIM = {
    "subject": "spending time alone",
    "participant": "adolescent",
    "direction": "increases",
    "target": "experiencing loneliness",
    "quote": "Being alone can of course induce loneliness[27][,][28]",
    "paper": "Solitude in adolescence",
}


def test_the_pair_prompt_has_a_placeholder_per_field_of_each_claim():
    prompt = pair_prompt()
    assert len(PLACEHOLDERS) == 2 * len(FIELDS) == 12
    for placeholder in PLACEHOLDERS:
        assert placeholder in prompt.template
    assert "{chunk_text}" not in prompt.template
    assert prompt.output_key == PAIR_JUDGEMENT_OUTPUT_KEY
    assert prompt.prompt_id.startswith("pair_judgement_")


def test_it_asks_for_every_value_the_contract_allows():
    from phases_v2.disagreements import judgement

    text = pair_prompt().template
    for value in (
        *judgement.MATCHES,
        *judgement.LINKS,
        *judgement.DIRECTIONS,
        *judgement.ARGUERS,
    ):
        assert f'"{value}"' in text, value
    for name in judgement.ANSWER_FIELDS:
        assert f"{name}:" in text, name
    assert "submit_judgement" in text


def test_rendering_fills_each_placeholder_once():
    tricky = dict(CLAIM, quote="It says {claim_b_subject} and {chunk_text}.")
    text = pair_prompt().rendered_for(
        tricky, dict(CLAIM, subject="solitude", paper=None)
    )
    assert "{claim_b_subject} and {chunk_text}" in text
    assert "- Subject: solitude" in text
    assert "(not stated)" in text  # claim B's paper
    assert "{claim_a_" not in text.replace("{claim_b_subject}", "")


def test_a_pair_prompt_without_both_claims_or_with_a_chunk_is_refused():
    with pytest.raises(ValueError, match="lacks"):
        PairPrompt("p", "Only {claim_a_subject}")
    with pytest.raises(ValueError, match="chunk"):
        PairPrompt("p", " ".join(PLACEHOLDERS) + " {chunk_text}")
    with pytest.raises(ValueError, match="answers with"):
        PairPrompt("p", " ".join(PLACEHOLDERS), output_key="results")


def test_the_pair_output_key_is_not_a_chunk_prompts():
    assert not is_chunk_prompt(PAIR_JUDGEMENT_OUTPUT_KEY)
    assert all(is_chunk_prompt(p.output_key) for p in declared_prompts())
    assert NOT_CHUNK_OUTPUT_KEYS == {"pair_judgement"}
    assert chunk_prompt_sql("p.output_key") == (
        "coalesce(p.output_key, '') NOT IN ('pair_judgement')"
    )


@pytest.fixture
def rows(tmp_path):
    dataset = DatasetService(
        adapter=DatasetSecondaryAdapterDuckLake(
            catalog=f"sqlite:{tmp_path / 'catalog.sqlite'}",
            data_path=str(tmp_path / "data") + "/",
        )
    )
    ensure_datasets(dataset)
    live = DatasetRowStore(dataset)
    register_prompts(live, list(declared_prompts()))
    assert register_pair_prompt(live, pair_prompt())
    assert not register_pair_prompt(
        live, pair_prompt(), already_registered={pair_prompt().prompt_id}
    )
    return live


def test_the_pair_prompt_is_never_offered_as_a_chunk_prompt(rows):
    from phases_v2.app.app_resources import ResourceNotFound
    from phases_v2.app.pipeline_management import PipelineManagement, prompt_catalog
    from phases_v2.app.prompt_versions import PromptVersions
    from phases_v2.extraction.factory import resolve_prompt
    from phases_v2.playground.adapters.secondary.DatasetPlaygroundStore import (
        DatasetPlaygroundStore,
    )

    pair = pair_prompt()
    [stored] = rows.query(
        f"SELECT output_key FROM prompts WHERE prompt_id = '{pair.prompt_id}'"
    )
    assert stored["output_key"] == PAIR_JUDGEMENT_OUTPUT_KEY

    # Prompts and Runs (and the Assistant, which lists the same catalog).
    listed = {p["prompt_id"] for p in prompt_catalog(rows)}
    assert pair.prompt_id not in listed
    assert {p.prompt_id for p in declared_prompts()} <= listed
    management = PipelineManagement(rows, None, "phases_v2")
    assert pair.prompt_id not in {p["prompt_id"] for p in management.prompts()}
    inputs = {
        "chunker_id": "window_1_f3393a06007a",
        "model_id": "openai/gpt-4.1-mini",
        "prompt_ids": [pair.prompt_id],
    }
    from phases_v2.chunking.chunkers import DECLARED_CHUNKERS

    inputs["chunker_id"] = DECLARED_CHUNKERS[0].chunker_id
    with pytest.raises(ValueError, match="Unknown prompt_ids"):
        management.validate_choices(inputs)
    with pytest.raises(ValueError):
        management.save_prompt(
            {
                "name": "my pair",
                "template": "{chunk_text}",
                "output_key": PAIR_JUDGEMENT_OUTPUT_KEY,
            }
        )
    with pytest.raises(ResourceNotFound):
        PromptVersions(rows).versions(pair.name)

    # The extraction stage and the playground.
    with pytest.raises(ValueError, match="not a declared prompt"):
        resolve_prompt(pair.prompt_id, rows)
    assert DatasetPlaygroundStore(rows).prompt(pair.prompt_id) is None
    # The coverage report's list of prompt versions.
    from phases_v2.coverage.adapters.secondary.DatasetCoverageReader import (
        DatasetCoverageReader,
    )

    reader = DatasetCoverageReader.__new__(DatasetCoverageReader)
    reader._rows = rows
    assert pair.prompt_id not in {v.prompt_id for v in reader.prompt_versions()}


def test_the_extraction_stage_refuses_a_prompt_that_is_not_run_on_chunks():
    from phases_v2.extraction.domain import run_extraction

    prompt = PromptTemplate(
        "pair", "{chunk_text}", output_key=PAIR_JUDGEMENT_OUTPUT_KEY
    )
    with pytest.raises(ValueError, match="not run on chunks"):
        run_extraction(
            store=None,
            model=None,
            prompt=prompt,
            model_id="openai/gpt-4.1-mini",
            chunker_id="c",
        )


def test_the_mixed_prompt_asks_for_every_value_and_shows_kind_and_statement():
    from phases_v2.disagreements import judgement
    from phases_v2.prompts.pair import (
        MIXED_PAIRS,
        current_pair_prompts,
        mixed_pair_prompt,
    )

    prompt = mixed_pair_prompt()
    assert prompt.pairs == MIXED_PAIRS
    assert prompt.prompt_id.startswith("pair_judgement_mixed_")
    assert prompt.output_key == PAIR_JUDGEMENT_OUTPUT_KEY
    for placeholder in (*PLACEHOLDERS, "{claim_a_kind}", "{claim_b_statement}"):
        assert placeholder in prompt.template
    for value in (
        *judgement.MATCHES,
        *judgement.LINKS,
        *judgement.DIRECTIONS,
        *judgement.ARGUERS,
        "effect",
        "conditional",
        "statement",
        "if-then",
    ):
        assert f'"{value}"' in prompt.template, value
    assert [p.pairs for p in current_pair_prompts()] == ["effect", "mixed"]
    # The pairs the effect prompt judged before #1265 keep their prompt id.
    assert pair_prompt().prompt_id == "pair_judgement_4643b4e1c2ef"


def test_a_pair_prompt_of_an_unknown_class_is_refused():
    with pytest.raises(ValueError, match="pairs"):
        PairPrompt("p", " ".join(PLACEHOLDERS), pairs="other")

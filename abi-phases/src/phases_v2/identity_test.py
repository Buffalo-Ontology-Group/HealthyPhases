"""Ids are content-addressed so that every stage is idempotent for free.

One id serves four purposes: the dataset primary key, the vector id, the local
name of the RDF URI, and (for a run request) the Dagster run key. So two
properties matter everywhere: the same inputs always give the same id, and any
differing input gives a different one.
"""

from phases_v2 import identity


def test_paper_id_is_derived_from_content_not_location():
    assert identity.paper_id(b"same bytes") == identity.paper_id(b"same bytes")
    assert identity.paper_id(b"a") != identity.paper_id(b"b")


def test_chunker_id_changes_with_name_version_or_params():
    base = identity.chunker_id("window", "1", {"size": 512, "overlap": 128})

    assert base == identity.chunker_id("window", "1", {"size": 512, "overlap": 128})
    assert base != identity.chunker_id("window", "2", {"size": 512, "overlap": 128})
    assert base != identity.chunker_id("other", "1", {"size": 512, "overlap": 128})
    assert base != identity.chunker_id("window", "1", {"size": 256, "overlap": 128})


def test_chunker_id_does_not_depend_on_param_ordering():
    assert identity.chunker_id("w", "1", {"a": 1, "b": 2}) == identity.chunker_id(
        "w", "1", {"b": 2, "a": 1}
    )


def test_chunker_id_carries_a_readable_prefix():
    # The id ends up in dataset rows and partition values a human will read.
    assert identity.chunker_id("window", "1", {}).startswith("window_1_")


def test_chunk_id_changes_with_paper_chunker_or_position():
    base = identity.chunk_id("paper", "chunker", 0)

    assert base == identity.chunk_id("paper", "chunker", 0)
    assert base != identity.chunk_id("other", "chunker", 0)
    assert base != identity.chunk_id("paper", "other", 0)
    assert base != identity.chunk_id("paper", "chunker", 1)


def test_prompt_id_changes_only_when_the_template_text_changes():
    base = identity.prompt_id("solitude", "Extract from {chunk_text}")

    assert base == identity.prompt_id("solitude", "Extract from {chunk_text}")
    assert base != identity.prompt_id("solitude", "Extract ALL from {chunk_text}")
    assert base != identity.prompt_id("other", "Extract from {chunk_text}")


def test_prompt_id_carries_a_readable_prefix():
    assert identity.prompt_id("solitude", "x").startswith("solitude_")


def test_extraction_id_changes_with_chunk_model_or_prompt():
    base = identity.extraction_id("chunk", "model", "prompt")

    assert base == identity.extraction_id("chunk", "model", "prompt")
    assert base != identity.extraction_id("other", "model", "prompt")
    assert base != identity.extraction_id("chunk", "other", "prompt")
    assert base != identity.extraction_id("chunk", "model", "other")


def test_extraction_id_components_cannot_be_confused_for_one_another():
    # A naive concatenation would make ("ab", "c", "d") and ("a", "bc", "d")
    # collide. The separator has to be one the components cannot contain, or
    # the components have to be length-delimited.
    assert identity.extraction_id("ab", "c", "d") != identity.extraction_id(
        "a", "bc", "d"
    )


def test_item_id_changes_with_extraction_or_position():
    base = identity.item_id("extraction", 0)

    assert base == identity.item_id("extraction", 0)
    assert base != identity.item_id("extraction", 1)
    assert base != identity.item_id("other", 0)


def test_ids_are_safe_as_uri_local_names_and_vector_ids():
    ids = [
        identity.paper_id(b"x"),
        identity.chunk_id("p", "c", 0),
        identity.extraction_id("c", "m", "p"),
        identity.item_id("e", 0),
        identity.chunker_id("window", "1", {}),
        identity.prompt_id("solitude", "x"),
    ]
    for value in ids:
        assert value
        assert all(ch.isalnum() or ch in "_-" for ch in value), value


def test_claim_id_is_stable_and_depends_on_source_and_source_id():
    assert identity.claim_id("relation", "r1") == identity.claim_id("relation", "r1")
    assert identity.claim_id("relation", "r1") != identity.claim_id("relation", "r2")
    assert identity.claim_id("relation", "r1") != identity.claim_id("argument", "r1")


def test_end_id_is_derived_from_the_text_alone():
    assert identity.end_id("loneliness") == identity.end_id("loneliness")
    assert identity.end_id("loneliness") != identity.end_id("solitude")
    assert identity.end_id("loneliness") != identity.claim_id("relation", "loneliness")


def test_pair_id_does_not_depend_on_claim_order_but_on_the_rule():
    assert identity.pair_id("a", "b", "rule") == identity.pair_id("b", "a", "rule")
    assert identity.pair_id("a", "b", "rule") != identity.pair_id("a", "b", "other")
    assert identity.pair_id("a", "b", "rule") != identity.pair_id("a", "c", "rule")


def test_rule_and_normalizer_ids_change_with_their_parameters():
    rule = identity.candidate_rule_id("claim_pairs", "1", {"k": 10, "t": 0.8})
    assert rule == identity.candidate_rule_id("claim_pairs", "1", {"t": 0.8, "k": 10})
    assert rule != identity.candidate_rule_id("claim_pairs", "1", {"k": 5, "t": 0.8})
    assert rule.startswith("claim_pairs_1_")
    assert identity.normalizer_id("claim_end", "1", {}) != identity.normalizer_id(
        "claim_end", "2", {}
    )


def test_judgement_id_is_one_unit_whatever_the_claim_order():
    unit = identity.judgement_id("a", "b", "openai/gpt-4.1-mini", "pair_judgement_1")
    assert unit == identity.judgement_id(
        "b", "a", "openai/gpt-4.1-mini", "pair_judgement_1"
    )
    assert unit != identity.judgement_id(
        "a", "b", "openai/gpt-5-mini", "pair_judgement_1"
    )
    assert unit != identity.judgement_id(
        "a", "b", "openai/gpt-4.1-mini", "pair_judgement_2"
    )
    assert unit != identity.judgement_id(
        "a", "c", "openai/gpt-4.1-mini", "pair_judgement_1"
    )
    assert unit != identity.pair_id("a", "b", "openai/gpt-4.1-mini")


def test_link_id_comes_from_its_judgement():
    assert identity.link_id("j1") == identity.link_id("j1")
    assert identity.link_id("j1") != identity.link_id("j2")
    assert identity.link_id("j1") != identity.end_id("j1")


def test_a_content_is_its_chunk_and_its_text_whatever_the_spaces():
    from phases_v2.identity import content_id

    assert content_id("c1", "being  alone\n helps") == content_id(
        "c1", "being alone helps"
    )
    assert content_id("c1", "x") != content_id("c2", "x")


def test_an_author_known_by_name_only_is_named_within_a_scope():
    from phases_v2.identity import named_author_id

    assert named_author_id("p1", "J Smith") != named_author_id("p2", "J Smith")

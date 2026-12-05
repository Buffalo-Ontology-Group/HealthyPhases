"""The stage against in-memory doubles: claims, estimate and cap, embedding,
candidates, and what a second run does."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import pytest

from phases_v2.disagreements.domain import (
    CandidateRule,
    claim_from_argument,
    claim_from_conditional,
    claim_from_relation,
    claims_target,
    find_candidates,
    find_claim_pairs,
    score_band,
)
from phases_v2.disagreements.fakes import FakeClaimStore, FakeEndIndex, TableEmbedder
from phases_v2.disagreements.interfaces import (
    ENDS_MODEL,
    SOURCE_ARGUMENT,
    SOURCE_CONDITIONAL,
    SOURCE_RELATION,
    CostCapExceeded,
    EmbeddingModelMismatch,
)
from phases_v2.disagreements.normalizer import NORMALIZER_ID
from phases_v2.identity import claim_id, end_id, pair_id
from phases_v2.models.catalog import DECLARED_MODELS, UnknownModelError

MODEL = DECLARED_MODELS[0].model_id
OTHER_MODEL = DECLARED_MODELS[1].model_id
#: The rule of the relations alone: the rule before #1265, same id.
RULE = CandidateRule(sources=(SOURCE_RELATION,))
ARGUMENTS_PROMPT = "arguments_current"
CONDITIONAL_PROMPT = "conditional_statement_current"
PROMPTS = {
    SOURCE_ARGUMENT: ARGUMENTS_PROMPT,
    SOURCE_CONDITIONAL: CONDITIONAL_PROMPT,
}


def relation(rid, paper, subject, target, direction="increases", model=MODEL):
    return {
        "relation_id": rid,
        "extraction_id": f"e-{rid}",
        "chunk_id": f"c-{paper}",
        "paper_id": paper,
        "prompt_id": "probabilistic_processes_x",
        "model_id": model,
        "subject_process": subject,
        "subject_participant": "adults",
        "target_process": target,
        "direction": direction,
        "evidence_text": f"quote {rid}",
    }


def words(*tokens: str) -> int:
    return sum(len(token.split()) for token in tokens)


def run(store, index=None, embedder=None, **options):
    options.setdefault("model_id", MODEL)
    options.setdefault("rule", RULE)
    options.setdefault("prompts", PROMPTS)
    return find_claim_pairs(
        store,
        index if index is not None else FakeEndIndex(),
        embedder if embedder is not None else TableEmbedder(),
        lambda texts: words(*texts),
        usd_per_million=0.13,
        **options,
    )


#: The known case of #1257: "spending time alone" and loneliness, 5 papers.
KNOWN_CASE = [
    relation("k1", "5155662e56", "spending time alone", "experiencing loneliness", "decreases"),
    relation("k2", "5b7e18b70a", "spending time alone", "experiencing loneliness"),
    relation("k3", "7f217ced12", "spending time alone", "experiencing loneliness"),
    relation("k4", "ee6ec31b24", "spending time alone", "experiencing loneliness"),
    relation("k5", "f8e77278a9", "spending time alone", "experiencing loneliness", "decreases"),
    relation("k6", "f8e77278a9", "spending time alone", "experiencing loneliness"),
    relation("k7", "f8e77278a9", "spending time alone", "onset of loneliness"),
]  # fmt: skip


# -- claims -----------------------------------------------------------------


def test_a_claim_keeps_the_relation_and_adds_its_normalized_ends():
    row, ends = claim_from_relation(
        relation("r1", "p1", "Being alone", "experiencing lower positive affect.")
    )
    assert row["claim_id"] == claim_id(SOURCE_RELATION, "r1")
    assert (row["source"], row["source_id"]) == (SOURCE_RELATION, "r1")
    assert row["subject_text"] == "Being alone"
    assert row["target_text"] == "experiencing lower positive affect."
    assert row["participant_text"] == "adults"
    assert row["direction"] == "increases"
    assert row["normalized_direction"] == "decreases"
    assert row["subject_end_id"] == end_id("being alone")
    assert row["target_end_id"] == end_id("positive affect")
    assert row["quote"] == "quote r1"
    assert row["normalizer_id"] == NORMALIZER_ID
    assert ends == {
        end_id("being alone"): "being alone",
        end_id("positive affect"): "positive affect",
    }


def test_claims_ends_and_ledger_are_written_once_per_relation():
    store = FakeClaimStore(KNOWN_CASE)
    report = run(store)
    assert report.claims_written == 7 and report.examined == {SOURCE_RELATION: 7}
    assert len(store.claims_by_id) == 7
    # Two ends only: the wrappers are removed.
    assert {e["text"] for e in store.ends.values()} == {
        "spending time alone",
        "loneliness",
    }
    assert store.ledger[claims_target()] == {r["relation_id"] for r in KNOWN_CASE}


def test_only_the_named_model_is_read_and_an_unknown_one_is_refused():
    store = FakeClaimStore(
        [*KNOWN_CASE, relation("o1", "p9", "solitude", "loneliness", model=OTHER_MODEL)]
    )
    run(store)
    assert claim_id(SOURCE_RELATION, "o1") not in store.claims_by_id
    with pytest.raises(UnknownModelError):
        run(FakeClaimStore(KNOWN_CASE), model_id="unknown/model")


def test_an_invalid_relation_is_reported_and_left_outstanding():
    store = FakeClaimStore(
        [relation("bad", "p1", "a", "b", "uncertain"), *KNOWN_CASE[:2]]
    )
    index = FakeEndIndex()
    report = run(store, index)
    assert report.invalid == 1 and "bad" in report.errors
    assert "bad" not in store.ledger[claims_target()]
    assert run(store, index).invalid == 1


# -- estimate and cap ---------------------------------------------------------


def test_the_estimate_counts_only_ends_not_embedded_and_writes_nothing():
    store, embedder = FakeClaimStore(KNOWN_CASE), TableEmbedder()
    messages = []
    report = run(store, embedder=embedder, estimate_only=True, log=messages.append)
    assert (report.estimate.ends, report.estimate.to_embed) == (2, 2)
    assert report.estimate.tokens == words("spending time alone", "loneliness")
    assert math.isclose(report.estimate.usd, 4 / 1e6 * 0.13)
    assert report.stopped == "estimate only"
    assert embedder.calls == 0 and store.writes == []
    assert "4 tokens" in messages[0]


def test_above_the_cap_the_run_stops_before_any_embedding_call():
    store, embedder, index = FakeClaimStore(KNOWN_CASE), TableEmbedder(), FakeEndIndex()
    with pytest.raises(CostCapExceeded, match="no end was embedded"):
        run(store, index, embedder, max_usd=1e-9)
    assert embedder.calls == 0 and index.stores == 0
    assert store.embedded_ends() == set() and store.pairs == {}


def test_a_dry_run_writes_nothing_and_makes_no_call():
    store, embedder = FakeClaimStore(KNOWN_CASE), TableEmbedder()
    report = run(store, embedder=embedder, dry_run=True)
    assert report.dry_run and report.claims_new == 7 and report.ends_new == 2
    assert (report.claims_written, report.ends_written, report.pairs_written) == (
        0,
        0,
        0,
    )
    assert report.estimate.to_embed == 2
    assert "not embedded" in report.stopped
    assert embedder.calls == 0 and store.writes == []


def test_an_end_is_counted_once_across_batches_in_a_dry_run_too(monkeypatch):
    monkeypatch.setattr("phases_v2.disagreements.domain.CLAIMS_BATCH", 2)
    assert run(FakeClaimStore(KNOWN_CASE), dry_run=True).ends_new == 2
    assert run(FakeClaimStore(KNOWN_CASE)).ends_written == 2


def test_ends_only_embeds_and_writes_no_pair():
    store, index = FakeClaimStore(KNOWN_CASE), FakeEndIndex()
    report = run(store, index, ends_only=True)
    assert report.embedded == 2 and report.stopped == "ends only"
    assert store.pairs == {} and report.candidates == 0
    assert run(store, index, dry_run=True).candidates == 18


def test_a_dry_run_after_a_run_finds_the_same_candidates_and_writes_nothing():
    store, index = FakeClaimStore(KNOWN_CASE), FakeEndIndex()
    first = run(store, index)
    writes = list(store.writes)
    again = run(store, index, dry_run=True)
    assert again.candidates == first.candidates and again.pairs_written == 0
    assert store.writes == writes


# -- the known case -----------------------------------------------------------


def test_the_known_case_pairs_every_two_papers_and_never_one_paper_with_itself():
    store = FakeClaimStore(KNOWN_CASE)
    report = run(store)
    pairs = list(store.pairs.values())
    papers = {r["relation_id"]: r["paper_id"] for r in KNOWN_CASE}
    claim_paper = {claim_id(SOURCE_RELATION, k): p for k, p in papers.items()}
    # 7 claims: 21 pairs, less the 3 inside f8e77278a9.
    assert report.candidates == len(pairs) == 18
    assert all(
        claim_paper[p["claim_a_id"]] != claim_paper[p["claim_b_id"]] for p in pairs
    )
    assert {
        frozenset((claim_paper[p["claim_a_id"]], claim_paper[p["claim_b_id"]]))
        for p in pairs
    } == {
        frozenset((a, b))
        for a in set(papers.values())
        for b in set(papers.values())
        if a < b
    }
    assert all(p["score"] == 1.0 for p in pairs)
    assert report.score_bands == {"1.00": 18}


# -- candidates -----------------------------------------------------------------


def claim(cid, paper, subject, target, model=MODEL):
    return {"claim_id": cid, "paper_id": paper, "model_id": model,
            "subject_end_id": subject, "target_end_id": target}  # fmt: skip


def test_candidates_are_only_from_different_papers_and_the_same_model():
    claims = [
        claim("c1", "p1", "s", "t"),
        claim("c2", "p1", "s", "t"),  # same paper as c1
        claim("c3", "p2", "s", "t", model=OTHER_MODEL),
        claim("c4", "p3", "s", "t"),
    ]
    pairs = find_candidates(claims, {}, {}, RULE)
    assert {(p["claim_a_id"], p["claim_b_id"]) for p in pairs} == {
        ("c1", "c4"),
        ("c2", "c4"),
    }


def test_ids_are_sorted_and_no_claim_is_paired_with_itself():
    claims = [claim("z", "p1", "s", "t"), claim("a", "p2", "s", "t")]
    [pair] = find_candidates(claims, {}, {}, RULE)
    assert (pair["claim_a_id"], pair["claim_b_id"]) == ("a", "z")
    assert (pair["paper_a_id"], pair["paper_b_id"]) == ("p2", "p1")
    assert pair["pair_id"] == pair_id("z", "a", RULE.rule_id)
    assert find_candidates([claim("a", "p1", "s", "t")], {}, {}, RULE) == []


def test_near_subjects_and_targets_make_a_candidate_scored_by_the_lower_similarity():
    claims = [
        claim("a", "p1", "s1", "t1"),
        claim("b", "p2", "s2", "t2"),
        claim("c", "p3", "s3", "t1"),
    ]
    near_subjects = {"s1": [("s2", 0.9)], "s2": [("s1", 0.9)]}
    near_targets = {"t1": [("t2", 0.85)], "t2": [("t1", 0.85)]}
    pairs = find_candidates(
        claims, near_subjects, near_targets, RULE, datetime(2026, 12, 4, tzinfo=UTC)
    )
    [pair] = pairs  # c's subject is near nothing
    assert (pair["claim_a_id"], pair["claim_b_id"]) == ("a", "b")
    assert (pair["subject_similarity"], pair["target_similarity"], pair["score"]) == (
        0.9,
        0.85,
        0.85,
    )
    assert pair["k"] == RULE.k and pair["normalizer_id"] == NORMALIZER_ID
    assert pair["rule_id"] == RULE.rule_id and pair["model_id"] == MODEL


def test_a_neighbour_found_from_one_side_only_still_makes_the_pair():
    claims = [claim("a", "p1", "s1", "t"), claim("b", "p2", "s2", "t")]
    pairs = find_candidates(claims, {"s1": [("s2", 0.9)]}, {}, RULE)
    assert [(p["claim_a_id"], p["claim_b_id"]) for p in pairs] == [("a", "b")]


def vectors(**angles: float) -> dict[str, list[float]]:
    """Unit vectors in a plane: cosine between two is cos(angle difference)."""
    return {text: [math.cos(a), math.sin(a)] + [0.0] * 14 for text, a in angles.items()}


def test_k_and_the_threshold_limit_the_neighbours():
    # "being alone" and "time alone" at cosines 0.98 and 0.90 from
    # "solitude", on either side of it: 0.795 from each other.
    table = vectors(
        solitude=0.0,
        **{"being alone": math.acos(0.98), "time alone": -math.acos(0.90)},
        loneliness=math.pi / 2,
    )
    relations = [
        relation("r1", "p1", "solitude", "loneliness"),
        relation("r2", "p2", "being alone", "loneliness"),
        relation("r3", "p3", "time alone", "loneliness"),
    ]
    pairs = lambda rule: {  # noqa: E731
        (p["claim_a_id"], p["claim_b_id"])
        for p in FakeClaimStore_run(relations, table, rule).pairs.values()
    }
    c = {
        r["relation_id"]: claim_id(SOURCE_RELATION, r["relation_id"]) for r in relations
    }
    everything = {
        tuple(sorted((c[a], c[b])))
        for a, b in (("r1", "r2"), ("r1", "r3"), ("r2", "r3"))
    }
    assert pairs(CandidateRule(k=10, subject_threshold=0.75)) == everything
    # 0.85 drops "time alone" ~ "being alone" (cosine 0.795) only.
    assert pairs(CandidateRule(k=10, subject_threshold=0.85)) == {
        tuple(sorted((c["r1"], c["r2"]))),
        tuple(sorted((c["r1"], c["r3"]))),
    }
    # k = 1: each subject keeps its nearest only; time alone's is solitude.
    assert pairs(CandidateRule(k=1, subject_threshold=0.5)) == {
        tuple(sorted((c["r1"], c["r2"]))),
        tuple(sorted((c["r1"], c["r3"]))),
    }
    assert pairs(CandidateRule(k=10, subject_threshold=0.99)) == set()


def FakeClaimStore_run(relations, table, rule):
    store = FakeClaimStore(relations)
    run(store, embedder=TableEmbedder(table), rule=rule)
    return store


def test_a_scope_keeps_pairs_whose_two_claims_are_in_it():
    store = FakeClaimStore(KNOWN_CASE)
    report = run(store, paper_ids=["5155662e56", "5b7e18b70a"])
    assert report.claims_in_scope == 2 and report.candidates == 1
    # Claims and ends cover the whole model; the scope only filters pairs.
    assert report.claims == len(store.claims_by_id) == 7
    [pair] = store.pairs.values()
    assert {pair["paper_a_id"], pair["paper_b_id"]} == {"5155662e56", "5b7e18b70a"}


def test_a_scoped_run_finds_the_unscoped_pairs_of_its_claims():
    # Subject "b" is the nearest of "a" and of "c" (cosine 0.955); "a" and
    # "c" are near too (0.825) but are not in each other's top 1. Among the
    # ends in scope only, "a" and "c" would be each other's nearest, and a
    # scoped run would pair claims that the same rule never pairs.
    table = vectors(a=0.3, b=0.0, c=-0.3, loneliness=math.pi / 2)
    relations = [
        relation("ra", "p1", "a", "loneliness"),
        relation("rb", "p2", "b", "loneliness"),
        relation("rc", "p3", "c", "loneliness"),
    ]
    rule = CandidateRule(k=1, subject_threshold=0.5)
    unscoped = FakeClaimStore_run(relations, table, rule)
    scoped = FakeClaimStore(relations)
    run(scoped, embedder=TableEmbedder(table), rule=rule, paper_ids=["p1", "p3"])
    in_scope = {claim_id(SOURCE_RELATION, r) for r in ("ra", "rc")}
    expected = {
        key
        for key, p in unscoped.pairs.items()
        if {p["claim_a_id"], p["claim_b_id"]} <= in_scope
    }
    assert set(scoped.pairs) == expected == set()
    assert len(unscoped.pairs) == 2


def test_the_rule_id_changes_with_every_part_of_the_rule():
    ids = {
        CandidateRule().rule_id,
        CandidateRule(k=5).rule_id,
        CandidateRule(subject_threshold=0.7).rule_id,
        CandidateRule(target_threshold=0.7).rule_id,
    }
    assert len(ids) == 4
    assert CandidateRule().rule_id == CandidateRule().rule_id


def test_the_rule_of_the_relations_is_the_one_of_the_production_pairs():
    # The 3,141 production pairs of 2026-12-04 were written under this id,
    # before the rule had sources.
    assert RULE.rule_id == "claim_pairs_1_2c2eea10fbfa"
    assert RULE.embedding_model == ENDS_MODEL
    assert RULE.normalizer_id == NORMALIZER_ID
    # A statement threshold does not matter without statements.
    assert CandidateRule(sources=("relation",), statement_threshold=0.5).rule_id == (
        RULE.rule_id
    )


def test_the_default_rule_pairs_every_source_and_names_them_in_its_id():
    rule = CandidateRule()
    assert rule.sources == (SOURCE_RELATION, SOURCE_ARGUMENT, SOURCE_CONDITIONAL)
    assert rule.rule_id != RULE.rule_id
    # The order of the sources does not change the id.
    assert (
        CandidateRule(sources=(SOURCE_CONDITIONAL, SOURCE_RELATION)).rule_id
        == CandidateRule(sources=(SOURCE_RELATION, SOURCE_CONDITIONAL)).rule_id
    )
    assert CandidateRule(statement_threshold=0.8).rule_id != rule.rule_id
    with pytest.raises(ValueError, match="sources"):
        CandidateRule(sources=("chunk",))
    with pytest.raises(ValueError, match="sources"):
        CandidateRule(sources=())


@pytest.mark.parametrize("fixed", ["normalizer_id", "embedding_model"])
def test_the_normalizer_and_the_embedding_model_cannot_be_chosen(fixed):
    with pytest.raises(TypeError):
        CandidateRule(**{fixed: "other"})


@pytest.mark.parametrize(
    "options", [{"k": 0}, {"subject_threshold": 0.0}, {"target_threshold": 1.5}]
)
def test_a_rule_out_of_range_is_refused(options):
    with pytest.raises(ValueError):
        CandidateRule(**options)


@pytest.mark.parametrize(
    ("score", "band"),
    [
        (1.0, "1.00"),
        (0.97, "0.95-1.00"),
        (0.95, "0.95-1.00"),
        (0.81, "0.80-0.85"),
        (0.5, "<0.70"),
    ],
)
def test_score_bands(score, band):
    assert score_band(score) == band


# -- a second run -----------------------------------------------------------------


def test_a_second_run_makes_no_embedding_call_and_writes_no_rows():
    store, index, embedder = FakeClaimStore(KNOWN_CASE), FakeEndIndex(), TableEmbedder()
    first = run(store, index, embedder)
    assert first.embedded == 2 and first.pairs_written == 18
    writes, calls = list(store.writes), embedder.calls
    second = run(store, index, embedder)
    assert embedder.calls == calls and store.writes == writes
    assert (second.claims_new, second.ends_new, second.pairs_new) == (0, 0, 0)
    assert (
        second.claims_written,
        second.ends_written,
        second.embedded,
        second.pairs_written,
    ) == (0, 0, 0, 0)
    assert second.candidates == 18 and second.estimate.to_embed == 0


def test_new_relations_embed_only_their_new_ends():
    store, index, embedder = (
        FakeClaimStore(KNOWN_CASE[:2]),
        FakeEndIndex(),
        TableEmbedder(),
    )
    run(store, index, embedder)
    store.relations.append(relation("n1", "p9", "solitude", "experiencing loneliness"))
    report = run(store, index, embedder)
    assert report.claims_written == 1 and report.ends_written == 1
    assert sorted(embedder.embedded[:2]) == ["loneliness", "spending time alone"]
    assert embedder.embedded[2:] == ["solitude"]


# -- failures -----------------------------------------------------------------------


class FailingEmbedder(TableEmbedder):
    def __init__(self, fail_on_call: int, **kwargs):
        super().__init__(**kwargs)
        self.fail_on_call = fail_on_call

    def embed(self, texts):
        if self.calls + 1 == self.fail_on_call:
            self.calls += 1
            raise RuntimeError("provider unavailable")
        return super().embed(texts)


def many_relations(count: int) -> list[dict]:
    return [
        relation(f"r{i:03}", f"p{i % 3}", f"subject {i}", "loneliness")
        for i in range(count)
    ]


def test_an_embedder_failure_keeps_earlier_batches_and_the_next_run_embeds_the_rest(
    monkeypatch,
):
    monkeypatch.setattr("phases_v2.disagreements.domain.EMBED_BATCH", 4)
    store, index = FakeClaimStore(many_relations(6)), FakeEndIndex()  # 7 ends: 4 + 3
    with pytest.raises(RuntimeError, match="provider unavailable"):
        run(store, index, FailingEmbedder(fail_on_call=2))
    assert len(store.embedded_ends()) == 4 and store.pairs == {}
    retry = TableEmbedder()
    report = run(store, index, retry)
    assert len(retry.embedded) == 3 and report.embedded == 3
    assert len(store.embedded_ends()) == 7


def test_an_embedder_that_returns_too_few_vectors_records_nothing():
    class Short(TableEmbedder):
        def embed(self, texts):
            return super().embed(texts)[:-1]

    store = FakeClaimStore(KNOWN_CASE)
    with pytest.raises(ValueError, match="vectors for"):
        run(store, embedder=Short())
    assert store.embedded_ends() == set()


def test_a_vector_store_failure_records_nothing_in_the_ledger():
    class Down(FakeEndIndex):
        def store(self, ends, vectors):
            raise ConnectionError("qdrant is down")

    store = FakeClaimStore(KNOWN_CASE)
    with pytest.raises(ConnectionError):
        run(store, Down())
    assert store.embedded_ends() == set() and store.pairs == {}


def test_a_neighbour_search_failure_writes_no_pairs():
    class Down(FakeEndIndex):
        def nearest(self, end_ids, k, threshold, among=None):
            raise ConnectionError("qdrant is down")

    store = FakeClaimStore(KNOWN_CASE)
    with pytest.raises(ConnectionError):
        run(store, Down())
    assert store.pairs == {} and len(store.embedded_ends()) == 2


# -- empty ends, lost vectors, the embedder's model, modes ----------------------


@pytest.mark.parametrize(
    ("subject", "target"),
    [
        ("   ", "loneliness"),
        (".", "loneliness"),
        (None, "loneliness"),
        ("solitude", " . "),
    ],
)
def test_a_relation_with_an_empty_end_is_invalid(subject, target):
    store = FakeClaimStore([relation("empty", "p1", subject, target), *KNOWN_CASE])
    embedder = TableEmbedder()
    report = run(store, embedder=embedder)
    assert report.invalid == 1 and "empty once normalized" in report.errors["empty"]
    assert claim_id(SOURCE_RELATION, "empty") not in store.claims_by_id
    assert "" not in embedder.embedded and "" not in {
        e["text"] for e in store.ends.values()
    }
    assert report.candidates == 18


def test_ends_the_ledger_lists_but_the_collection_lacks_are_embedded_again():
    store, index, embedder = FakeClaimStore(KNOWN_CASE), FakeEndIndex(), TableEmbedder()
    run(store, index, embedder)
    index.vectors.clear()  # the collection was emptied or restored
    messages = []
    report = run(store, index, embedder, log=messages.append)
    assert report.ends_without_vector == 2 and report.estimate.to_embed == 2
    assert report.embedded == 2 and report.candidates == 18
    assert "2 listed in the ledger but without a vector" in messages[0]
    assert sorted(embedder.embedded[2:]) == ["loneliness", "spending time alone"]


def test_ends_without_a_vector_stay_under_the_cap():
    store, index = FakeClaimStore(KNOWN_CASE), FakeEndIndex()
    run(store, index)
    index.vectors.clear()
    embedder = TableEmbedder()
    with pytest.raises(CostCapExceeded):
        run(store, index, embedder, max_usd=1e-9)
    assert embedder.calls == 0


def test_an_embedder_of_another_model_is_refused_before_any_work():
    store, embedder = FakeClaimStore(KNOWN_CASE), TableEmbedder(model="other-model")
    with pytest.raises(EmbeddingModelMismatch, match="text-embedding-3-large"):
        run(store, embedder=embedder)
    assert embedder.calls == 0 and store.writes == []


@pytest.mark.parametrize("mode", [{"dry_run": True}, {"estimate_only": True}])
def test_ends_only_cannot_be_a_dry_run_or_an_estimate(mode):
    store = FakeClaimStore(KNOWN_CASE)
    with pytest.raises(ValueError, match="ends_only"):
        run(store, ends_only=True, **mode)
    assert store.writes == []


# -- pass-1 arguments and conditional statements (#1265) ---------------------


def argument(
    aid,
    paper,
    conclusion,
    subject=None,
    direction=None,
    target=None,
    prompt=ARGUMENTS_PROMPT,
    model=MODEL,
):
    return {
        "argument_id": aid,
        "extraction_id": f"e-{aid}",
        "chunk_id": f"c-{paper}",
        "paper_id": paper,
        "prompt_id": prompt,
        "model_id": model,
        "conclusion": conclusion,
        "quote": f"quote {aid}",
        "subject": subject,
        "direction": direction,
        "target": target,
    }


def conditional(iid, paper, text, prompt=CONDITIONAL_PROMPT, model=MODEL):
    return {
        "item_id": iid,
        "extraction_id": f"e-{iid}",
        "chunk_id": f"c-{paper}",
        "paper_id": paper,
        "prompt_id": prompt,
        "model_id": model,
        "text": text,
    }


def test_an_argument_with_an_effect_is_an_effect_claim():
    row, ends = claim_from_argument(
        argument(
            "a1",
            "p1",
            "Time alone increases loneliness in adolescents.",
            "spending time alone",
            "increases",
            "experiencing loneliness",
        )
    )
    assert row["claim_id"] == claim_id(SOURCE_ARGUMENT, "a1")
    assert (row["source"], row["source_id"], row["kind"]) == (
        SOURCE_ARGUMENT,
        "a1",
        "effect",
    )
    assert row["subject_end_id"] == end_id("spending time alone")
    assert row["target_end_id"] == end_id("loneliness")
    assert row["direction"] == row["normalized_direction"] == "increases"
    assert row["statement"] == "Time alone increases loneliness in adolescents."
    assert row["quote"] == "quote a1" and row["participant_text"] is None
    assert row["prompt_id"] == ARGUMENTS_PROMPT
    assert set(ends.values()) == {"spending time alone", "loneliness"}


def test_an_argument_without_an_effect_is_a_statement_with_one_end():
    row, ends = claim_from_argument(
        argument("a2", "p1", "  No gender differences were found in loneliness. ")
    )
    assert row["kind"] == "statement"
    # Only cleaned: the word rules are for process names, so "no" stays.
    assert ends == {
        end_id("no gender differences were found in loneliness"): (
            "no gender differences were found in loneliness"
        )
    }
    assert row["subject_end_id"] == end_id(
        "no gender differences were found in loneliness"
    )
    assert row["target_end_id"] is None and row["target_text"] is None
    assert row["direction"] is None and row["normalized_direction"] is None
    assert row["subject_text"] == "No gender differences were found in loneliness."


def test_an_argument_with_only_part_of_an_effect_is_a_statement():
    row, _ = claim_from_argument(
        argument("a3", "p1", "Solitude matters.", "solitude", None, None)
    )
    assert row["kind"] == "statement"


@pytest.mark.parametrize(
    "values, message",
    [
        ({"conclusion": "  "}, "no conclusion"),
        ({"subject": "x", "direction": "influences", "target": "y"}, "direction"),
        ({"subject": "x", "direction": "if-then", "target": "y"}, "direction"),
    ],
)
def test_an_argument_the_claims_cannot_read_is_refused(values, message):
    with pytest.raises(ValueError, match=message):
        claim_from_argument({**argument("a4", "p1", "A claim."), **values})


def test_a_conditional_statement_is_split_into_subject_and_target():
    row, ends = claim_from_conditional(
        conditional(
            "i1",
            "p2",
            "If older adults spend time alone, then older adults experience loneliness.",
        )
    )
    assert row["claim_id"] == claim_id(SOURCE_CONDITIONAL, "i1")
    assert (row["source"], row["source_id"], row["kind"]) == (
        SOURCE_CONDITIONAL,
        "i1",
        "conditional",
    )
    assert row["subject_text"] == "older adults spend time alone"
    assert row["target_text"] == "older adults experience loneliness"
    assert row["direction"] == row["normalized_direction"] == "if-then"
    # No quote: the prompt states the claim in its own words.
    assert row["quote"] is None
    assert row["statement"].startswith("If older adults spend time alone")
    assert set(ends.values()) == {
        "older adults spend time alone",
        "older adults experience loneliness",
    }


def test_a_reversed_half_reverses_a_conditional():
    row, ends = claim_from_conditional(
        conditional("i2", "p2", "If lower social support, then loneliness.")
    )
    assert row["normalized_direction"] == "if-then-reversed"
    assert row["subject_end_id"] == end_id("social support")


def test_a_conditional_not_in_the_form_is_refused():
    with pytest.raises(ValueError, match="If X, then Y"):
        claim_from_conditional(conditional("i3", "p2", "Solitude allows reflection."))


#: Relations, arguments and conditionals of three papers about one effect,
#: and two statements.
SOURCES_CASE = {
    "relations": [
        relation("r1", "p1", "spending time alone", "experiencing loneliness"),
    ],
    "arguments": [
        argument(
            "a1",
            "p2",
            "Time alone increases loneliness.",
            "spending time alone",
            "increases",
            "loneliness",
        ),
        argument("a2", "p2", "Solitude can be restorative."),
        argument("a3", "p1", "Solitude can be restorative."),
        # Another version of the prompt: not read.
        argument("a9", "p3", "Old.", "spending time alone", "increases",
                 "loneliness", prompt="arguments_old"),
    ],
    "conditionals": [
        conditional("i1", "p3", "If spending time alone, then loneliness."),
        conditional("i2", "p3", "Solitude allows reflection."),
        # Another version of the prompt: not read.
        conditional("i9", "p4", "If spending time alone, then loneliness.",
                    prompt="conditional_statement_old"),
    ],
}  # fmt: skip


def sources_store():
    return FakeClaimStore(**SOURCES_CASE)


def test_every_source_gives_claims_with_a_ledger_of_its_own():
    store = sources_store()
    report = run(store, rule=CandidateRule())
    assert report.examined == {
        SOURCE_RELATION: 1,
        SOURCE_ARGUMENT: 3,
        SOURCE_CONDITIONAL: 2,
    }
    assert report.claims_new_by_source == {
        SOURCE_RELATION: 1,
        SOURCE_ARGUMENT: 3,
        SOURCE_CONDITIONAL: 1,
    }
    assert report.invalid_by_source == {SOURCE_CONDITIONAL: 1}
    assert "i2" in report.errors
    assert store.ledger[claims_target(SOURCE_RELATION)] == {"r1"}
    assert store.ledger[claims_target(SOURCE_ARGUMENT)] == {"a1", "a2", "a3"}
    assert store.ledger[claims_target(SOURCE_CONDITIONAL)] == {"i1"}
    # One end per distinct text, whatever its source.
    assert {e["text"] for e in store.ends.values()} == {
        "spending time alone",
        "loneliness",
        "solitude can be restorative",
    }


def test_claims_of_different_sources_pair_and_statements_pair_only_together():
    store, index, embedder = sources_store(), FakeEndIndex(), TableEmbedder()
    report = run(store, index, embedder, rule=CandidateRule())
    pairs = {
        frozenset((p["claim_a_id"], p["claim_b_id"])): p for p in store.pairs.values()
    }
    r1, a1 = claim_id(SOURCE_RELATION, "r1"), claim_id(SOURCE_ARGUMENT, "a1")
    i1 = claim_id(SOURCE_CONDITIONAL, "i1")
    a2, a3 = claim_id(SOURCE_ARGUMENT, "a2"), claim_id(SOURCE_ARGUMENT, "a3")
    assert set(pairs) == {
        frozenset((r1, a1)),
        frozenset((r1, i1)),
        frozenset((a1, i1)),
        frozenset((a2, a3)),
    }
    statements = pairs[frozenset((a2, a3))]
    assert statements["subject_similarity"] == statements["score"] == 1.0
    assert statements["target_similarity"] is None
    assert statements["subject_threshold"] == CandidateRule().statement_threshold
    assert statements["target_threshold"] is None
    effects = pairs[frozenset((r1, a1))]
    assert effects["subject_threshold"] == CandidateRule().subject_threshold
    assert effects["target_threshold"] == CandidateRule().target_threshold
    assert report.candidates == 4 and report.pairs_written == 4

    writes, calls = len(store.writes), embedder.calls
    second = run(store, index, embedder, rule=CandidateRule())
    assert len(store.writes) == writes, "a second run must write no rows"
    assert embedder.calls == calls, "a second run must embed nothing"
    assert second.claims_new == 0 and second.pairs_new == 0
    assert second.candidates == 4


def test_two_statements_store_the_statement_threshold_that_found_them():
    store = FakeClaimStore(
        arguments=[
            argument("a1", "p1", "Solitude helps."),
            argument("a2", "p2", "Solitude helps."),
        ]
    )
    rule = CandidateRule(sources=(SOURCE_ARGUMENT,), statement_threshold=0.9)
    run(store, rule=rule)
    [pair] = store.pairs.values()
    assert pair["subject_threshold"] == 0.9 and pair["target_threshold"] is None


def test_a_statement_never_pairs_with_an_effect_of_the_same_text():
    store = FakeClaimStore(
        relations=[relation("r1", "p1", "solitude", "solitude")],
        arguments=[argument("a1", "p2", "Solitude.")],
    )
    run(store, rule=CandidateRule(sources=(SOURCE_RELATION, SOURCE_ARGUMENT)))
    assert store.pairs == {}


def test_a_rule_without_a_source_reads_none_of_its_rows():
    store = sources_store()
    run(store, rule=CandidateRule(sources=(SOURCE_RELATION, SOURCE_CONDITIONAL)))
    assert claims_target(SOURCE_ARGUMENT) not in store.ledger
    assert {c["source"] for c in store.claims_by_id.values()} == {
        SOURCE_RELATION,
        SOURCE_CONDITIONAL,
    }


def test_the_arguments_and_conditionals_need_their_current_prompt():
    with pytest.raises(ValueError, match="arguments"):
        run(sources_store(), rule=CandidateRule(), prompts={})


def test_each_source_has_its_own_nearest_ends():
    # The relation subject "being alone" has one relation neighbour, at 0.8,
    # and 3 conditional halves nearer than it. With k = 1 among all ends,
    # the relation pair would be lost; each source has its own k.
    def unit(*xs):
        norm = math.sqrt(sum(x * x for x in xs))
        return [x / norm for x in xs] + [0.0] * (16 - len(xs))

    table = {
        "being alone": unit(1, 0, 0),
        "time alone": unit(0.8, 0.6, 0),
        "alone a": unit(0.95, 0, 0.312),
        "alone b": unit(0.94, 0, 0.341),
        "alone c": unit(0.93, 0, 0.368),
        "loneliness": unit(0, 0, 0, 1),
    }
    store = FakeClaimStore(
        relations=[
            relation("r1", "p1", "being alone", "loneliness"),
            relation("r2", "p2", "time alone", "loneliness"),
        ],
        conditionals=[
            conditional(f"i{n}", f"p{n + 3}", f"If alone {x}, then loneliness.")
            for n, x in enumerate("abc")
        ],
    )
    index = FakeEndIndex()
    rule = CandidateRule(k=1, sources=(SOURCE_RELATION, SOURCE_CONDITIONAL))
    run(store, index, TableEmbedder(table), rule=rule)
    pairs = {
        frozenset((p["claim_a_id"], p["claim_b_id"])) for p in store.pairs.values()
    }
    assert (
        frozenset((claim_id(SOURCE_RELATION, "r1"), claim_id(SOURCE_RELATION, "r2")))
        in pairs
    )
    subjects_call = next(
        groups for ends, groups in index.calls if end_id("being alone") in ends
    )
    assert sorted(map(len, subjects_call)) == [2, 3]


def test_a_rule_of_the_relations_finds_the_pairs_it_found_before_other_sources():
    # The relations alone, then with the other sources: the relation pairs
    # of the first rule are found again, under the new rule's id.
    store = FakeClaimStore(KNOWN_CASE)
    run(store)
    before = {
        frozenset((p["claim_a_id"], p["claim_b_id"])) for p in store.pairs.values()
    }
    store.rows[SOURCE_CONDITIONAL] = list(SOURCES_CASE["conditionals"])
    run(store, rule=CandidateRule(sources=(SOURCE_RELATION, SOURCE_CONDITIONAL)))
    after = {
        frozenset((p["claim_a_id"], p["claim_b_id"]))
        for p in store.pairs.values()
        if p["rule_id"] != RULE.rule_id
    }
    assert before <= after

"""The stage against in-memory doubles: claims, estimate and cap, embedding,
candidates, and what a second run does."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import pytest

from phases_v2.disagreements.domain import (
    CandidateRule,
    claim_from_relation,
    claims_target,
    find_candidates,
    find_claim_pairs,
    score_band,
)
from phases_v2.disagreements.fakes import FakeClaimStore, FakeEndIndex, TableEmbedder
from phases_v2.disagreements.interfaces import SOURCE_RELATION, CostCapExceeded
from phases_v2.disagreements.normalizer import NORMALIZER_ID
from phases_v2.identity import claim_id, end_id, pair_id
from phases_v2.models.catalog import DECLARED_MODELS, UnknownModelError

MODEL = DECLARED_MODELS[0].model_id
OTHER_MODEL = DECLARED_MODELS[1].model_id
RULE = CandidateRule(embedding_model="test-embedding")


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
    assert report.claims_written == 7 and report.relations_examined == 7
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
    assert report.dry_run and report.claims_written == 7
    assert report.estimate.to_embed == 2
    assert "not embedded" in report.stopped
    assert embedder.calls == 0 and store.writes == []


def test_an_end_is_counted_once_across_batches_in_a_dry_run_too(monkeypatch):
    monkeypatch.setattr("phases_v2.disagreements.domain.CLAIMS_BATCH", 2)
    assert run(FakeClaimStore(KNOWN_CASE), dry_run=True).ends_written == 2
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
    assert pairs(CandidateRule("m", k=10, subject_threshold=0.75)) == everything
    # 0.85 drops "time alone" ~ "being alone" (cosine 0.795) only.
    assert pairs(CandidateRule("m", k=10, subject_threshold=0.85)) == {
        tuple(sorted((c["r1"], c["r2"]))),
        tuple(sorted((c["r1"], c["r3"]))),
    }
    # k = 1: each subject keeps its nearest only; time alone's is solitude.
    assert pairs(CandidateRule("m", k=1, subject_threshold=0.5)) == {
        tuple(sorted((c["r1"], c["r2"]))),
        tuple(sorted((c["r1"], c["r3"]))),
    }
    assert pairs(CandidateRule("m", k=10, subject_threshold=0.99)) == set()


def FakeClaimStore_run(relations, table, rule):
    store = FakeClaimStore(relations)
    run(store, embedder=TableEmbedder(table), rule=rule)
    return store


def test_a_scope_keeps_pairs_whose_two_claims_are_in_it():
    store = FakeClaimStore(KNOWN_CASE)
    report = run(store, paper_ids=["5155662e56", "5b7e18b70a"])
    assert report.claims_in_scope == 2 and report.candidates == 1
    assert len(store.claims_by_id) == 2


def test_the_rule_id_changes_with_every_part_of_the_rule():
    ids = {
        CandidateRule("m").rule_id,
        CandidateRule("m2").rule_id,
        CandidateRule("m", k=5).rule_id,
        CandidateRule("m", subject_threshold=0.7).rule_id,
        CandidateRule("m", target_threshold=0.7).rule_id,
        CandidateRule("m", normalizer_id="other").rule_id,
    }
    assert len(ids) == 6
    assert CandidateRule("m").rule_id == CandidateRule("m").rule_id


@pytest.mark.parametrize(
    "options", [{"k": 0}, {"subject_threshold": 0.0}, {"target_threshold": 1.5}]
)
def test_a_rule_out_of_range_is_refused(options):
    with pytest.raises(ValueError):
        CandidateRule("m", **options)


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
        def nearest(self, end_ids, k, threshold):
            raise ConnectionError("qdrant is down")

    store = FakeClaimStore(KNOWN_CASE)
    with pytest.raises(ConnectionError):
        run(store, Down())
    assert store.pairs == {} and len(store.embedded_ends()) == 2

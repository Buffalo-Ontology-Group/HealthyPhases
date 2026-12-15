"""The term clustering domain, on fakes.

Every sentence here is made up for the test; none comes from a paper.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest

from phases_v2 import identity
from phases_v2.projection.fakes import FakeProjectionLedger
from phases_v2.term_clustering import domain
from phases_v2.term_clustering.domain import (
    Conditional,
    aggregate_relations,
    build_tree,
    central_members,
    class_tfidf,
    cluster_stability,
    compare,
    distinct_halves,
    fingerprint,
    handle,
    mapped_agreement,
    merge_groups,
    normalize_part,
    paper_spread,
    parse,
    relabel,
    split_sentence,
    term_kind,
)
from phases_v2.term_clustering.fakes import (
    FakeClusterer,
    FakeEmbedder,
    FakeResultStore,
    FakeStatementSource,
    FakeTokenCounter,
    FakeVectorStore,
)
from phases_v2.term_clustering.interfaces import (
    DEFAULT_CHUNKER,
    DOMAIN,
    FAILED,
    HALVES,
    HALVES_COLLECTION,
    HALVES_LEDGER,
    MEASUREMENT,
    METHODOLOGICAL,
    RUNNING,
    SENTENCES,
    SENTENCES_COLLECTION,
    SUCCEEDED,
    CostAboveLimit,
    Parameters,
    RunInProgress,
    RunInputs,
    SelectionError,
    Statement,
)

# ---- the split -----------------------------------------------------------


def test_the_split_is_at_the_last_then_so_commas_stay_in_the_antecedent():
    assert split_sentence("If A, B and C, then D.") == ("A, B and C", "D")


def test_the_split_accepts_a_dash_and_a_comma_after_then():
    assert split_sentence("If a deadline is near—then plans change.") == (
        "a deadline is near",
        "plans change",
    )
    assert split_sentence("If pets rest, then, in time, owners rest.") == (
        "pets rest",
        "in time, owners rest",
    )


def test_the_split_ignores_case_and_spans_lines():
    assert split_sentence("if cats\nsleep long, THEN they eat less.") == (
        "cats\nsleep long",
        "they eat less",
    )


def test_the_split_keeps_a_closing_quote_that_holds_the_comma():
    assert split_sentence("If a word is 'odd,' then readers stop.") == (
        "a word is 'odd'",
        "readers stop",
    )


def test_without_a_comma_the_split_is_at_the_first_then():
    assert split_sentence("If X (45+) then Y and then Z.") == (
        "X (45+)",
        "Y and then Z",
    )


def test_a_comma_before_a_then_without_one_is_not_split():
    # The no-comma form applies only when no comma comes before any "then":
    # here it would give the antecedent "A, B, and".
    assert split_sentence("If A, B, and then C.") is None


def test_a_sentence_not_in_the_form_is_not_split():
    assert split_sentence("Cats sleep a lot.") is None
    assert split_sentence("If , then .") is None


def test_the_key_folds_case_spacing_and_the_final_period():
    assert normalize_part("  Older   Cats. ") == "older cats"


# ---- selection and halves ---------------------------------------------------


def _s(item_id: str, text: str, paper: str = "p1", chunk: str = "c1") -> Statement:
    return Statement(item_id, paper, chunk, text)


def test_parse_keeps_the_statements_in_the_form_and_counts_the_others():
    parsed, unparsed = parse(
        [_s("i1", "If cats sleep, then dogs bark."), _s("i2", "Cats sleep.")]
    )

    assert unparsed == 1
    assert [(c.antecedent_key, c.consequent_key) for c in parsed] == [
        ("cats sleep", "dogs bark")
    ]


def test_distinct_halves_count_roles_statements_and_papers():
    parsed, _ = parse(
        [
            _s("i1", "If cats sleep, then dogs bark.", "p1"),
            _s("i2", "If Cats  sleep., then birds sing.", "p2"),
            _s("i3", "If dogs bark, then cats sleep.", "p2"),
        ]
    )
    halves = {h.key: h for h in distinct_halves(parsed)}

    assert list(halves) == sorted(halves)
    cats = halves["cats sleep"]
    assert (cats.as_antecedent, cats.as_consequent) == (2, 1)
    assert cats.statement_ids == ["i1", "i2", "i3"]
    assert cats.paper_ids == ["p1", "p2"]
    assert cats.text == "cats sleep"
    assert cats.half_id == identity.term_half_id("cats sleep")
    assert halves["dogs bark"].as_antecedent == 1


def test_the_fingerprint_follows_ids_and_texts_not_their_order():
    a, b = _s("i1", "If a, then b."), _s("i2", "If c, then d.")

    assert fingerprint([a, b]) == fingerprint([b, a])
    assert fingerprint([a, b]) != fingerprint([a])
    assert fingerprint([a]) != fingerprint([_s("i1", "If a, then e.")])


# ---- keywords, central members, merges, tree, kinds -------------------------


def test_class_tfidf_finds_each_clusters_own_words_without_hedges():
    texts = [
        "cats may sleep long",
        "cats sleep often",
        "dogs bark loudly",
        "dogs might bark",
        "noise",
    ]
    labels = np.array([0, 0, 1, 1, -1])

    keywords = class_tfidf(texts, labels)

    assert "cats" in keywords[0] and "dogs" not in keywords[0]
    assert "dogs" in keywords[1]
    assert not {"may", "might", "often"} & set(keywords[0] + keywords[1])
    assert class_tfidf(["x"], np.array([-1])) == {}


def test_class_tfidf_of_stop_words_only_gives_empty_keywords():
    assert class_tfidf(["the and", "of the"], np.array([0, 1])) == {0: [], 1: []}


def test_handle_skips_words_a_bigram_already_shows():
    assert handle(["cats sleep", "cats", "sleep", "dogs", "birds"]) == (
        "cats sleep / dogs / birds"
    )


def test_central_members_are_nearest_the_centroid_first():
    unit = np.array([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]], dtype=np.float32)

    assert central_members(unit, np.array([0, 1, 2]), 2).tolist() == [1, 0]


def test_merges_are_closed_under_transitivity_and_keep_the_smallest_id():
    C = domain.normalise(np.array([[1, 0], [0.95, 0.31], [0.85, 0.53], [0, 1]], float))

    group = merge_groups([0, 1, 2, 3], C, 0.94)

    assert group == {0: 0, 1: 0, 2: 0, 3: 3}
    assert relabel(np.array([2, 3, -1]), group).tolist() == [0, 3, -1]


def test_the_tree_groups_near_terms_under_a_parent():
    unit = domain.normalise(
        np.array(
            [
                [1, 0, 0],
                [1, 0.05, 0],
                [0.9, 0.3, 0],
                [0.9, 0.32, 0],
                [0, 0, 1],
                [0, 0.02, 1],
            ],
            float,
        )
    )
    merged = np.array([0, 0, 1, 1, 2, 2])
    texts = ["cats nap", "cats doze", "cats rest", "cats lie", "dogs bark", "dogs howl"]

    nodes = build_tree(unit, merged, texts, [0.1, 1.5])
    by_name = {n.node: n for n in nodes}

    assert [n.node for n in nodes if n.level == 0] == ["C0", "C1", "C2"]
    (level1,) = [n for n in nodes if n.level == 1]
    assert sorted(level1.terms) == [0, 1]
    assert by_name["C0"].parent == level1.node == by_name["C1"].parent
    (level2,) = [n for n in nodes if n.level == 2]
    assert level1.parent == level2.node == by_name["C2"].parent
    assert len(level2.members) == 6


def test_a_tree_over_one_term_is_that_term():
    unit = domain.normalise(np.array([[1.0, 0.0], [1.0, 0.1]]))
    nodes = build_tree(unit, np.array([0, 0]), ["a b", "a c"], [0.25])
    assert [n.node for n in nodes] == ["C0"]


def test_the_kind_flags_method_then_measurement_words():
    assert (
        term_kind(["the regression model fit well", "cats sleep"])[0] == METHODOLOGICAL
    )
    assert term_kind(["higher scores on the scale", "cats sleep"])[0] == MEASUREMENT
    assert term_kind(["cats sleep", "dogs bark"]) == (DOMAIN, 0.0, 0.0)
    assert term_kind([]) == (DOMAIN, 0.0, 0.0)


# ---- stability ----------------------------------------------------------


def test_agreement_maps_each_cluster_to_its_majority():
    a = np.array([0, 0, 0, 1, 1, -1])
    b = np.array([5, 5, 6, 7, 7, 7])

    assert mapped_agreement(a, b) == pytest.approx(5 / 5)
    assert mapped_agreement(b, a) == pytest.approx(4 / 5)
    scores = compare(a, b)
    assert scores["clustered_in_both"] == pytest.approx(5 / 6)
    assert -1 <= scores["ari"] <= 1


def test_agreement_without_shared_points_is_not_a_number():
    a, b = np.array([0, -1]), np.array([-1, 0])
    assert np.isnan(mapped_agreement(a, b))
    assert np.isnan(compare(a, b)["ari"])


def test_cluster_stability_is_the_majority_share_over_the_other_seeds():
    labels = np.array([0, 0, 0, 0, 1, 1])
    other_1 = np.array([3, 3, 3, 4, 2, 2])
    other_2 = np.array([1, 1, -1, -1, -1, -1])

    stability = cluster_stability(labels, [other_1, other_2])

    assert stability[0] == pytest.approx((3 / 4 + 1.0) / 2)
    assert stability[1] == pytest.approx((1.0 + 0.0) / 2)
    assert cluster_stability(labels, []) == {}


# ---- relations ----------------------------------------------------------


def _c(item: str, paper: str, a: str, b: str) -> Conditional:
    return Conditional(Statement(item, paper, "c", f"If {a}, then {b}."), a, b, a, b)


def test_relations_rank_by_papers_then_statements_and_mark_self_loops():
    conditionals = [
        _c("i1", "p1", "a", "b"),
        _c("i2", "p1", "a", "b"),
        _c("i3", "p1", "a", "b"),
        _c("i4", "p1", "c", "d"),
        _c("i5", "p2", "c", "d"),
        _c("i6", "p1", "a", "a"),
        _c("i7", "p1", "a", "noise"),
    ]
    label_of = {"a": 0, "b": 1, "c": 2, "d": 3, "noise": -1}

    relations = aggregate_relations(conditionals, label_of)

    assert [(r.source, r.target) for r in relations] == [(2, 3), (0, 1), (0, 0)]
    assert relations[0].paper_count == 2
    assert relations[1].statement_ids == ["i1", "i2", "i3"]
    assert [r.self_loop for r in relations] == [False, False, True]


def test_paper_spread_bins_clusters_by_their_papers():
    assert paper_spread([1, 1, 2, 3, 5, 6, 40]) == {"1": 2, "2": 1, "3-5": 2, "6+": 2}


# ---- the run ------------------------------------------------------------

TOPICS = {"sleep": 0, "tired": 1, "exercise": 2, "mood": 3, "diet": 4}
DIMENSION = 8
#: The world is small: a run and its baseline need more points than this.
NEIGHBOURS = 3


def topic_vector(text: str) -> list[float]:
    """A unit axis per topic word, so halves on one topic cluster together."""
    vector = np.full(DIMENSION, 0.01)
    for word, axis in TOPICS.items():
        if word in text.casefold():
            vector[axis] += 1.0
    vector[7] += len(text) % 7 * 0.01
    return vector.tolist()


SENTENCES_TEXT = [
    ("If people sleep less, then they feel tired.", "p1"),
    ("If adults sleep poorly, then they report feeling tired.", "p1"),
    ("If students sleep late, then they are tired in class.", "p2"),
    ("If workers sleep five hours, then they feel tired at work.", "p2"),
    ("If people exercise daily, then their mood improves.", "p3"),
    ("If adults exercise often, then they report better mood.", "p3"),
    ("If students exercise, then their mood rises.", "p1"),
    ("If older adults exercise weekly, then mood is higher.", "p2"),
    ("If people eat a varied diet, then nothing changes.", "p3"),
    ("Sleep is good.", "p1"),
]


def statements() -> list[Statement]:
    return [
        Statement(f"item{i:02d}", paper, f"{paper}-chunk", text)
        for i, (text, paper) in enumerate(SENTENCES_TEXT)
    ]


class World:
    def __init__(self, *, max_cost=20.0, statements_list=None, min_cluster_size=3):
        self.source = FakeStatementSource(
            statements() if statements_list is None else statements_list
        )
        self.counter = FakeTokenCounter()
        self.embedder = FakeEmbedder(DIMENSION, topic_vector)
        self.vectors = FakeVectorStore()
        self.vectors.put(
            SENTENCES_COLLECTION,
            {s.item_id: topic_vector(s.text) for s in statements()[:-2]},
        )
        self.ledger = FakeProjectionLedger()
        self.clusterer = FakeClusterer(threshold=0.9)
        self.store = FakeResultStore()
        self.inputs = RunInputs(
            "solitude",
            "openai/gpt-4.1-mini",
            "conditional_statement_x",
            Parameters(
                min_cluster_size=min_cluster_size,
                neighbours=NEIGHBOURS,
                embedding_dimension=DIMENSION,
            ),
            max_cost_usd=max_cost,
        )
        self.messages: list[str] = []
        self.ticks = 0

    def now(self):
        self.ticks += 1
        return datetime(2026, 12, 15, 12, 0, self.ticks, tzinfo=UTC)

    def ports(self):
        return dict(
            source=self.source,
            counter=self.counter,
            embedder=self.embedder,
            sink=self.vectors,
            ledger=self.ledger,
            reader=self.vectors,
            clusterer=self.clusterer,
            store=self.store,
            log=self.messages.append,
        )

    def run(self, inputs=None):
        return domain.run_clustering(
            inputs or self.inputs, now=self.now, **self.ports()
        )

    def rows(self, name):
        return self.store.rows.rows(name)


def test_a_run_writes_its_run_clusters_members_and_relations():
    world = World()

    report = world.run()

    assert report.status == SUCCEEDED and report.written
    (run,) = world.rows("term_cluster_runs")
    assert run["run_id"] == report.run_id
    assert run["status"] == SUCCEEDED
    assert run["snapshot_id"] == 7
    assert run["parameters"]["min_cluster_size"] == 3
    assert run["counts"]["statements"] == 10
    assert run["counts"]["unparsed"] == 1
    assert run["counts"]["halves"] == 18
    assert run["counts"]["papers"] == 3
    assert run["embedding"]["embedded"] == 18
    assert run["cost_usd"] == run["embedding"]["usd"] > 0
    assert run["finished_at"] > run["started_at"]

    halves = [m for m in world.rows("term_cluster_members") if m["variant"] == HALVES]
    assert len(halves) == 18
    sleep = [m for m in halves if "sleep" in m["text"]]
    assert len({m["cluster"] for m in sleep}) == 1 and sleep[0]["cluster"]
    diet = [m for m in halves if "diet" in m["text"]]
    assert diet[0]["cluster"] is None
    assert all(m["seeds_clustered"] in (0, 3) for m in halves)

    clusters = {
        c["node"]: c
        for c in world.rows("term_clusters")
        if c["variant"] == HALVES and c["level"] == 0
    }
    assert len(clusters) == run["counts"]["variants"][HALVES]["clusters"] == 4
    sleep_cluster = clusters[sleep[0]["cluster"]]
    assert sleep_cluster["size"] == 4
    assert sleep_cluster["paper_count"] == 2
    assert "sleep" in sleep_cluster["keywords"]
    assert len(sleep_cluster["central_members"]) == 4
    assert sleep_cluster["stability"] == 1.0
    assert sleep_cluster["term"] == sleep_cluster["node"]

    def cluster_of(word):
        return next(m for m in halves if word in m["text"])["cluster"]

    relations = sorted(world.rows("term_cluster_relations"), key=lambda r: r["rank"])
    assert [
        (r["source"], r["target"], r["statement_count"], r["paper_count"])
        for r in relations
    ] == [
        (cluster_of("exercise"), cluster_of("mood"), 4, 3),
        (cluster_of("sleep"), cluster_of("tired"), 4, 2),
    ]
    assert run["counts"]["variants"][HALVES]["relations"]["edges_2_papers"] == 2
    assert run["counts"]["variants"][HALVES]["relations"]["edges_3_papers"] == 1


def test_the_baseline_clusters_the_statements_that_have_a_vector():
    world = World()

    report = world.run()

    sentences = [
        m for m in world.rows("term_cluster_members") if m["variant"] == SENTENCES
    ]
    assert len(sentences) == 8
    assert report.counts["variants"][SENTENCES]["without_vector"] == 1
    assert {m["statement_ids"][0] for m in sentences} == {
        m["member_id"] for m in sentences
    }
    assert any(c["variant"] == SENTENCES for c in world.rows("term_clusters"))


def test_a_second_run_with_the_same_inputs_writes_and_embeds_nothing():
    world = World()
    first = world.run()
    writes = list(world.store.rows.writes)
    embedded = list(world.embedder.embedded)

    second = world.run()

    assert second.run_id == first.run_id
    assert second.status == SUCCEEDED and not second.written
    assert world.store.rows.writes == writes
    assert world.embedder.embedded == embedded
    assert world.clusterer.reductions.count((10, 42, 0.0)) == 2


def test_a_later_snapshot_with_the_same_statements_is_the_same_run():
    world = World()
    first = world.run()
    world.source.current = 99

    second = world.run()

    assert second.run_id == first.run_id and not second.written


def test_other_parameters_make_another_run_but_embed_nothing_again():
    world = World()
    first = world.run()

    second = world.run(
        RunInputs(
            world.inputs.collection_id,
            world.inputs.model_id,
            world.inputs.prompt_id,
            Parameters(
                min_cluster_size=2, neighbours=NEIGHBOURS, embedding_dimension=DIMENSION
            ),
        )
    )

    assert second.run_id != first.run_id and second.written
    assert second.embedded == 0
    assert second.plan.estimate.to_embed == 0
    assert len(world.rows("term_cluster_runs")) == 2


def test_a_run_above_the_cost_limit_stops_before_any_write_or_call():
    world = World(max_cost=0.0)

    with pytest.raises(CostAboveLimit) as raised:
        world.run()

    assert raised.value.estimate.to_embed == 18
    assert "USD" in str(raised.value)
    assert world.embedder.embedded == []
    assert world.store.rows.writes == []


def test_a_collection_without_statements_is_refused_before_any_write():
    world = World(statements_list=[])

    with pytest.raises(SelectionError, match="no statements"):
        world.run()

    assert world.store.rows.writes == []


def test_a_failure_marks_the_run_failed_and_a_new_call_finishes_it():
    world = World()
    world.vectors.read = _broken(world.vectors.read)

    with pytest.raises(RuntimeError, match="still have no vector"):
        world.run()

    (run,) = world.rows("term_cluster_runs")
    assert run["status"] == FAILED
    assert "still have no vector" in run["error"]
    assert world.rows("term_clusters") == []

    del world.vectors.read
    report = world.run()

    assert report.written and report.embedded == 0
    (run,) = world.rows("term_cluster_runs")
    assert run["status"] == SUCCEEDED and run["error"] is None


def _broken(read):
    def without_halves(collection, ids, dimension):
        matrix, found = read(collection, ids, dimension)
        if collection == HALVES_COLLECTION:
            found[:] = False
        return matrix, found

    return without_halves


def test_a_selection_error_reaches_the_caller():
    world = World()
    world.source.error = "Collection not found."

    with pytest.raises(SelectionError, match="not found"):
        world.run()


def test_the_running_row_is_written_before_the_embedding():
    world = World()
    seen = []
    embed = world.embedder.embed

    def watching(texts):
        seen.append([r["status"] for r in world.rows("term_cluster_runs")])
        return embed(texts)

    world.embedder.embed = watching

    world.run()

    assert seen[0] == [RUNNING]


def test_an_embedder_of_another_dimension_is_refused():
    world = World()
    world.embedder = FakeEmbedder(4)

    with pytest.raises(ValueError, match="4 dimensions"):
        world.run()


def test_the_plan_gives_the_estimate_and_writes_nothing():
    world = World()

    plan = domain.plan_run(
        world.inputs,
        source=world.source,
        counter=world.counter,
        ledger=world.ledger,
        reader=world.vectors,
        store=world.store,
    )

    assert plan.halves == 18 and plan.estimate.to_embed == 18
    assert plan.sentences_with_vector == 8
    assert plan.estimate.tokens == sum(len(t.split()) for t in world.counter.counted)
    assert plan.papers == 3 and plan.chunks == 3 and plan.unparsed == 1
    assert plan.existing_status is None
    assert world.store.rows.writes == []
    world.run()
    again = domain.plan_run(
        world.inputs,
        source=world.source,
        counter=world.counter,
        ledger=world.ledger,
        reader=world.vectors,
        store=world.store,
    )
    assert again.existing_status == SUCCEEDED and again.estimate.to_embed == 0
    assert again.halves_lost == 0
    assert again.estimate.usd == 0


def test_the_plan_counts_the_halves_the_store_lost_in_the_estimate():
    world = World()
    world.run()
    lost = list(world.vectors.collections[HALVES_COLLECTION])[:5]
    world.vectors.lose(HALVES_COLLECTION, lost)

    plan = domain.plan_run(
        world.inputs,
        source=world.source,
        counter=world.counter,
        ledger=world.ledger,
        reader=world.vectors,
        store=world.store,
    )

    assert plan.halves_lost == 5
    assert plan.estimate.to_embed == 5 and plan.estimate.already_embedded == 13
    assert plan.estimate.usd > 0


def test_the_embedding_goes_through_the_ledger_and_the_halves_collection():
    world = World()

    world.run()

    assert world.vectors.count(HALVES_COLLECTION) == 18
    assert len(world.ledger.projected_keys(HALVES_LEDGER)) == 18


def test_unstable_points_lower_the_stability():
    world = World()
    world.clusterer.noise_for_seed = {1: {0, 1}}

    world.run()

    halves = [m for m in world.rows("term_cluster_members") if m["variant"] == HALVES]
    assert sorted(m["seeds_clustered"] for m in halves).count(2) >= 1
    stability = world.rows("term_cluster_runs")[0]["counts"]["variants"][HALVES][
        "stability"
    ]
    assert stability["clustered_in_every_seed"] < 1
    assert [(p["a"], p["b"]) for p in stability["pairs"]] == [(42, 1), (42, 2), (1, 2)]


def test_the_sweep_reduces_once_and_writes_no_result():
    world = World()

    plan, rows = domain.sweep(world.inputs, [2, 3, 5], **world.ports())

    assert [r["min_cluster_size"] for r in rows] == [2, 3, 5]
    assert rows[1]["clusters"] == 4 and rows[2]["clusters"] == 0
    assert world.clusterer.reductions == [(10, 42, 0.0)]
    assert world.store.rows.writes == []
    assert plan.estimate.to_embed == 18 and len(world.embedder.embedded) == 18


def test_the_sweep_respects_the_cost_limit():
    world = World(max_cost=0.0)

    with pytest.raises(CostAboveLimit):
        domain.sweep(world.inputs, [3], **world.ports())

    assert world.embedder.embedded == []


def test_parameters_refuse_nonsense():
    with pytest.raises(ValueError):
        Parameters(min_cluster_size=1)
    with pytest.raises(ValueError):
        Parameters(seeds=())
    with pytest.raises(ValueError):
        Parameters(merge_threshold=1.5)


def test_halves_go_to_the_vector_store_in_projection_batches():
    from phases_v2.projection.vectors import PROJECTION_BATCH_SIZE

    class CountingStore(FakeVectorStore):
        def __init__(self):
            super().__init__()
            self.batches = []

        def store(self, name, docs, vectors):
            self.batches.append(len(docs))
            super().store(name, docs, vectors)

    halves = [
        domain.Half(f"h{i}", f"made up half {i}", f"made up half {i}")
        for i in range(PROJECTION_BATCH_SIZE * 2 + 1)
    ]
    sink = CountingStore()

    embedded = domain.embed_halves(
        halves,
        embedder=FakeEmbedder(DIMENSION),
        sink=sink,
        ledger=FakeProjectionLedger(),
        dimension=DIMENSION,
    )

    assert embedded == len(halves)
    # One Qdrant upsert per batch: a large batch of 3,072-dimension vectors
    # goes above the Qdrant request limit (32 MiB).
    assert sink.batches == [PROJECTION_BATCH_SIZE, PROJECTION_BATCH_SIZE, 1]


# ---- recovery paths -----------------------------------------------------


def _other(world, **changes):
    """The world's inputs with other parameters: another run id."""
    values = dict(
        min_cluster_size=2, neighbours=NEIGHBOURS, embedding_dimension=DIMENSION
    )
    values.update(changes)
    return RunInputs(
        world.inputs.collection_id,
        world.inputs.model_id,
        world.inputs.prompt_id,
        Parameters(**values),
        max_cost_usd=world.inputs.max_cost_usd,
    )


def test_halves_the_store_lost_are_embedded_again():
    world = World()
    world.run()
    world.vectors.lose(
        HALVES_COLLECTION, list(world.vectors.collections[HALVES_COLLECTION])
    )
    before = len(world.embedder.embedded)

    report = world.run(_other(world))

    assert report.status == SUCCEEDED and report.embedded == 18
    assert len(world.embedder.embedded) == before + 18
    assert world.vectors.count(HALVES_COLLECTION) == 18
    run = next(
        r for r in world.rows("term_cluster_runs") if r["run_id"] == report.run_id
    )
    assert run["embedding"]["embedded"] == 0
    assert run["embedding"]["embedded_again"] == 18
    assert run["cost_usd"] > 0
    assert any("embedding them again" in m for m in world.messages)


def test_embedding_lost_halves_again_keeps_the_cost_limit():
    world = World()
    world.run()
    world.vectors.lose(
        HALVES_COLLECTION, list(world.vectors.collections[HALVES_COLLECTION])
    )
    inputs = _other(world)
    inputs = RunInputs(
        inputs.collection_id,
        inputs.model_id,
        inputs.prompt_id,
        inputs.parameters,
        max_cost_usd=0.0,
    )
    before = len(world.embedder.embedded)
    runs = len(world.rows("term_cluster_runs"))

    # The estimate counts the lost halves, so the run stops before any write.
    with pytest.raises(CostAboveLimit):
        world.run(inputs)

    assert len(world.embedder.embedded) == before
    assert len(world.rows("term_cluster_runs")) == runs


def test_halves_lost_after_the_plan_are_embedded_again_within_the_limit():
    world = World()
    world.run()
    inputs = _other(world)
    inputs = RunInputs(
        inputs.collection_id,
        inputs.model_id,
        inputs.prompt_id,
        inputs.parameters,
        max_cost_usd=0.0,
    )
    ids = list(world.vectors.collections[HALVES_COLLECTION])
    read = world.vectors.read
    calls = []

    def lose_then_read(collection, wanted, dimension):
        # Qdrant loses the halves between the plan and the read.
        if collection == HALVES_COLLECTION and not calls:
            calls.append(1)
            world.vectors.lose(HALVES_COLLECTION, ids)
        return read(collection, wanted, dimension)

    world.vectors.read = lose_then_read

    with pytest.raises(CostAboveLimit):
        world.run(inputs)

    failed = [r for r in world.rows("term_cluster_runs") if r["status"] == FAILED]
    assert len(failed) == 1 and "CostAboveLimit" in failed[0]["error"]


class _CostlyCounter(FakeTokenCounter):
    """100,000 tokens per word: USD 0.013 a word, so the costs do not round
    to zero."""

    def count(self, texts):
        return super().count(texts) * 100_000


def test_missing_and_lost_halves_are_each_paid_for_one_time():
    world = World(statements_list=statements()[:6])
    world.counter = _CostlyCounter()
    world.run()
    # New statements give halves the ledger lacks; Qdrant loses some others.
    world.source.statements = statements()
    world.vectors.lose(
        HALVES_COLLECTION, list(world.vectors.collections[HALVES_COLLECTION])[:4]
    )
    inputs = _other(world)
    plan = domain.plan_run(
        inputs,
        source=world.source,
        counter=world.counter,
        ledger=world.ledger,
        reader=world.vectors,
        store=world.store,
    )
    missing = plan.missing_estimate
    lost_usd = plan.estimate.usd - missing.usd
    assert plan.halves_lost == 4 and missing.to_embed > 0 and lost_usd > 0
    assert plan.estimate.to_embed == missing.to_embed + 4
    # The limit is above the whole estimate, but below it plus the lost
    # halves a second time: counting them two times stops the run.
    limit = plan.estimate.usd + lost_usd / 2
    inputs = RunInputs(
        inputs.collection_id,
        inputs.model_id,
        inputs.prompt_id,
        inputs.parameters,
        max_cost_usd=limit,
    )

    report = world.run(inputs)

    assert report.status == SUCCEEDED
    run = next(
        r for r in world.rows("term_cluster_runs") if r["run_id"] == report.run_id
    )
    assert run["embedding"]["embedded_again"] == 4
    assert run["embedding"]["tokens"] == plan.estimate.tokens
    assert run["embedding"]["usd"] == pytest.approx(plan.estimate.usd)
    assert run["cost_usd"] == pytest.approx(plan.estimate.usd)


def test_the_sweep_pays_for_missing_and_lost_halves_one_time():
    world = World(statements_list=statements()[:6])
    world.counter = _CostlyCounter()
    world.run()
    world.source.statements = statements()
    world.vectors.lose(
        HALVES_COLLECTION, list(world.vectors.collections[HALVES_COLLECTION])[:4]
    )
    plan = domain.plan_run(
        world.inputs,
        source=world.source,
        counter=world.counter,
        ledger=world.ledger,
        reader=world.vectors,
        store=world.store,
    )
    lost_usd = plan.estimate.usd - plan.missing_estimate.usd
    inputs = RunInputs(
        world.inputs.collection_id,
        world.inputs.model_id,
        world.inputs.prompt_id,
        world.inputs.parameters,
        max_cost_usd=plan.estimate.usd + lost_usd / 2,
    )
    ports = world.ports()
    del ports["log"]

    _plan, rows = domain.sweep(inputs, [2, 3], **ports)

    assert [r["min_cluster_size"] for r in rows] == [2, 3]
    assert world.vectors.count(HALVES_COLLECTION) == plan.halves


def test_a_baseline_with_too_few_vectors_is_skipped_and_the_halves_succeed():
    world = World()
    world.vectors.collections[SENTENCES_COLLECTION] = {}
    world.vectors.put(
        SENTENCES_COLLECTION,
        {s.item_id: topic_vector(s.text) for s in statements()[:2]},
    )

    report = world.run()

    assert report.status == SUCCEEDED
    baseline = report.counts["variants"][SENTENCES]
    assert baseline["points"] == 2 and baseline["without_vector"] == 7
    assert "needs more than 3" in baseline["skipped"]
    assert {m["variant"] for m in world.rows("term_cluster_members")} == {HALVES}
    assert report.counts["variants"][HALVES]["clusters"] > 0


def test_more_sentence_vectors_make_a_new_run():
    world = World()
    first = world.run()
    assert first.counts["variants"][SENTENCES]["without_vector"] == 1

    world.vectors.put(
        SENTENCES_COLLECTION, {s.item_id: topic_vector(s.text) for s in statements()}
    )
    second = world.run()

    assert second.run_id != first.run_id and second.written
    assert second.embedded == 0
    assert second.counts["variants"][SENTENCES]["without_vector"] == 0
    assert second.plan.sentences_with_vector == 9


def test_a_retry_deletes_the_rows_of_an_earlier_attempt():
    world = World()
    run_id = domain.plan_run(
        world.inputs,
        source=world.source,
        counter=world.counter,
        ledger=world.ledger,
        reader=world.vectors,
        store=world.store,
    ).run_id
    stale = {"run_id": run_id, "variant": HALVES}
    world.store.write_clusters([stale | {"node": "C99", "level": 0, "size": 1}])
    world.store.write_members([stale | {"member_id": "gone", "text": "x"}])
    world.store.write_relations([{"run_id": run_id, "source": "C98", "target": "C99"}])

    world.run()

    assert "C99" not in {c["node"] for c in world.rows("term_clusters")}
    assert "gone" not in {m["member_id"] for m in world.rows("term_cluster_members")}
    assert ("C98", "C99") not in {
        (r["source"], r["target"]) for r in world.rows("term_cluster_relations")
    }
    assert world.rows("term_clusters")


def _running(world, started_at):
    run_id = domain.plan_run(
        world.inputs,
        source=world.source,
        counter=world.counter,
        ledger=world.ledger,
        reader=world.vectors,
        store=world.store,
    ).run_id
    world.store.write_run(
        {"run_id": run_id, "status": RUNNING, "started_at": started_at}
    )
    return run_id


def test_a_run_that_is_still_running_is_not_started_again():
    world = World()
    # Naive, as a timestamp column gives it back.
    run_id = _running(world, datetime(2026, 12, 15, 11, 0))
    writes = list(world.store.rows.writes)

    with pytest.raises(RunInProgress, match=run_id) as raised:
        world.run()

    assert "2 hours after its start" in str(raised.value)
    assert world.store.rows.writes == writes
    assert world.embedder.embedded == []


def test_a_run_that_stopped_without_a_status_can_start_again_later():
    world = World()
    _running(world, datetime(2026, 12, 15, 9, 0, tzinfo=UTC))

    report = world.run()

    assert report.status == SUCCEEDED and report.written


def test_a_run_needs_more_halves_than_neighbours():
    world = World(statements_list=statements()[:1])

    with pytest.raises(SelectionError, match="2 distinct halves"):
        world.run()

    assert world.store.rows.writes == []


def test_the_chunker_reaches_the_source_and_the_run_id():
    world = World()
    first = world.run()
    assert world.source.calls[0][3] == DEFAULT_CHUNKER

    other = RunInputs(
        world.inputs.collection_id,
        world.inputs.model_id,
        world.inputs.prompt_id,
        world.inputs.parameters,
        chunker_id="window_2_x",
    )
    second = world.run(other)

    assert world.source.calls[-1][3] == "window_2_x"
    assert second.run_id != first.run_id
    run = next(
        r for r in world.rows("term_cluster_runs") if r["run_id"] == second.run_id
    )
    assert run["chunker_id"] == "window_2_x"

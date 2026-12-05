"""The precision sample and the precision figures, on small fixtures."""

import csv
import random

import pytest

from phases_v2.disagreements.precision import (
    ANSWER_COLUMNS,
    LABELS,
    SHEET_COLUMNS,
    Share,
    SheetError,
    ThresholdRow,
    allocate,
    answers_file,
    check_answers,
    draw_sample,
    estimate,
    propose_threshold,
    read_labels,
    report,
    sheet_rows,
    threshold_rows,
    wilson,
    write_sheet,
)

SCORES = {"1.00": 1.0, "0.95-1.00": 0.97, "0.90-0.95": 0.92, "0.75-0.80": 0.77}


def judged(key: str, score: float, link: str, **overrides) -> dict:
    row = {
        "judgement_id": f"j-{key}",
        "pair_id": f"p-{key}",
        "claim_a_id": f"ca-{key}",
        "claim_b_id": f"cb-{key}",
        "match_score": score,
        "link": link,
        "direction": "none" if link == "none" else "both",
        "subject_match": "same",
        "target_match": "same",
        "arguer_a": "this_paper",
        "arguer_b": "cited",
        "reason": f"Reason of {key}.",
        "a_paper": "Paper A",
        "a_subject": "spending time alone",
        "a_participant": "adults",
        "a_direction": "increases",
        "a_target": "loneliness",
        "a_quote": "Alone, we feel lonely.",
        "b_paper": "Paper B",
        "b_subject": "solitude",
        "b_participant": None,
        "b_direction": "decreases",
        "b_target": "loneliness",
        "b_quote": "Solitude eases loneliness.",
    }
    row.update(overrides)
    return row


def population() -> list[dict]:
    rows = []
    for band, count, link in (
        ("1.00", 40, "supports"),
        ("1.00", 5, "contradicts"),
        ("0.75-0.80", 30, "supports"),
        ("0.75-0.80", 2, "undermines"),
        ("0.75-0.80", 20, "none"),
    ):
        rows += [judged(f"{band}-{link}-{i}", SCORES[band], link) for i in range(count)]
    return rows


# -- the sample ------------------------------------------------------------


def test_allocate_takes_the_same_number_from_each_stratum():
    assert allocate({"a": 50, "b": 50, "c": 50}, 30) == {"a": 10, "b": 10, "c": 10}


def test_allocate_shares_what_a_small_stratum_cannot_give():
    taken = allocate({"a": 2, "b": 50, "c": 50}, 30)

    assert taken == {"a": 2, "b": 14, "c": 14}


def test_allocate_gives_the_extra_ones_in_sorted_order_and_stops_at_the_population():
    assert allocate({"b": 9, "a": 9}, 5) == {"a": 3, "b": 2}
    assert allocate({"a": 3, "b": 4}, 150) == {"a": 3, "b": 4}
    assert allocate({"a": 3}, 0) == {"a": 0}


def test_allocate_refuses_a_negative_size():
    with pytest.raises(ValueError):
        allocate({"a": 3}, -1)


def test_the_sample_covers_every_stratum_and_has_the_size():
    sample = draw_sample(population(), seed=7, size=20)

    assert len(sample.pairs) == 20
    assert [(s.band, s.link, s.population, s.sampled) for s in sample.strata] == [
        ("1.00", "supports", 40, 4),
        ("1.00", "contradicts", 5, 4),
        ("0.75-0.80", "supports", 30, 5),
        ("0.75-0.80", "undermines", 2, 2),
        ("0.75-0.80", "none", 20, 5),
    ]


def test_the_same_seed_and_rows_give_the_same_sample_in_any_input_order():
    rows = population()
    shuffled = rows[:]
    random.Random(3).shuffle(shuffled)

    first = draw_sample(rows, seed=11, size=20)
    second = draw_sample(shuffled, seed=11, size=20)

    assert [p["judgement_id"] for p in first.pairs] == [
        p["judgement_id"] for p in second.pairs
    ]
    assert first.strata == second.strata


def test_another_seed_gives_another_sample():
    rows = population()

    first = {p["judgement_id"] for p in draw_sample(rows, seed=1, size=20).pairs}
    other = {p["judgement_id"] for p in draw_sample(rows, seed=2, size=20).pairs}

    assert first != other


def test_a_new_judgement_does_not_move_the_rest_of_its_stratum():
    # The rank is a hash of the seed and the judgement id, not a position.
    rows = population()
    before = {p["judgement_id"] for p in draw_sample(rows, seed=5, size=200).pairs}

    assert before == {r["judgement_id"] for r in rows}


def test_the_sample_refuses_an_unknown_link_and_a_judgement_twice():
    with pytest.raises(ValueError, match="link"):
        draw_sample([judged("x", 1.0, "opposes")], seed=1)
    with pytest.raises(ValueError, match="twice"):
        draw_sample([judged("x", 1.0, "none"), judged("x", 1.0, "none")], seed=1)


def test_the_sheet_gives_a_conditional_as_its_sentence_and_a_statement_as_itself():
    pair = judged("x", 0.97, "supports") | {
        "a_kind": "conditional",
        "a_statement": "If adults spend time alone, then adults feel lonely.",
        "a_subject": "adults spend time alone",
        "a_direction": "if-then",
        "a_target": "adults feel lonely",
        "b_kind": "statement",
        "b_statement": "Solitude eases loneliness.",
        "b_subject": "Solitude eases loneliness.",
        "b_direction": None,
        "b_target": None,
    }

    [row] = sheet_rows(draw_sample([pair], seed=1))

    assert row["claim_a"] == "If adults spend time alone, then adults feel lonely."
    assert row["claim_b"] == "Solitude eases loneliness."


def test_the_sheet_has_the_claims_and_empty_labels_but_none_of_the_answers(tmp_path):
    sample = draw_sample([judged("x", 0.97, "contradicts")], seed=1)
    rows = sheet_rows(sample)

    assert rows == [
        {
            "row": 1,
            "pair_id": "p-x",
            "paper_a": "Paper A",
            "claim_a": "spending time alone increases loneliness",
            "participant_a": "adults",
            "quote_a": "Alone, we feel lonely.",
            "paper_b": "Paper B",
            "claim_b": "solitude decreases loneliness",
            "participant_b": "",
            "quote_b": "Solitude eases loneliness.",
            "score": "0.9700",
            "ends_same": "",
            "link": "",
            "a_only_reported": "",
            "b_only_reported": "",
            "notes": "",
        }
    ]
    path = tmp_path / "sheet.csv"
    write_sheet(path, rows)
    text = path.read_text(encoding="utf-8-sig")
    assert text.splitlines()[0] == ",".join(SHEET_COLUMNS)
    for answer in ("contradicts", "Reason of x", "this_paper", "cited", "j-x"):
        assert answer not in text


def test_the_answers_file_has_the_answers_strata_and_provenance():
    sample = draw_sample([judged("x", 0.97, "contradicts")], seed=4)
    answers = answers_file(sample, {"snapshot": 12, "sheet": "s.csv"})

    assert answers["snapshot"] == 12
    assert answers["seed"] == 4
    assert answers["strata"] == [
        {"band": "0.95-1.00", "link": "contradicts", "population": 1, "sampled": 1}
    ]
    (pair,) = answers["pairs"]
    assert pair["row"] == 1
    assert pair["band"] == "0.95-1.00"
    assert {c: pair[c] for c in ANSWER_COLUMNS} == {
        "link": "contradicts",
        "direction": "both",
        "subject_match": "same",
        "target_match": "same",
        "arguer_a": "this_paper",
        "arguer_b": "cited",
        "reason": "Reason of x.",
    }


# -- the labels ------------------------------------------------------------


def write_labels(path, rows, columns=("row", "pair_id", *LABELS, "notes")):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def test_labels_keep_valid_cells_and_list_empty_and_bad_ones(tmp_path):
    path = tmp_path / "labelled.csv"
    write_labels(
        path,
        [
            {"row": 1, "pair_id": "p1", "ends_same": " Yes ", "link": "SUPPORTS"},
            {"row": 2, "pair_id": "p2"},
            {"row": 3, "pair_id": "p3", "link": "opposes", "ends_same": "no"},
            {"row": 4, "pair_id": "p9", "link": "none"},
            {"row": 5, "pair_id": "p1", "link": "none"},
            {"row": 6, "pair_id": "p4", "a_only_reported": "maybe",
             "b_only_reported": "no"},
        ],
    )  # fmt: skip

    labels = read_labels(path, ["p1", "p2", "p3", "p4"])

    assert labels.by_pair == {
        "p1": {"ends_same": "yes", "link": "supports"},
        "p2": {},
        "p3": {"ends_same": "no"},
        "p4": {"b_only_reported": "no"},
    }
    assert [(b.line, b.row, b.pair_id, b.column, b.value) for b in labels.bad] == [
        (4, "3", "p3", "link", "opposes"),
        (5, "4", "p9", "pair_id", "p9"),
        (6, "5", "p1", "pair_id", "p1"),
        (7, "6", "p4", "a_only_reported", "maybe"),
    ]
    assert "not in the answers file" in labels.bad[1].problem
    assert "second row" in labels.bad[2].problem


def test_labels_give_the_sheet_row_of_a_sorted_sheet(tmp_path):
    path = tmp_path / "labelled.csv"
    write_labels(
        path,
        [
            {"row": 12, "pair_id": "p2", "link": "maybe"},
            {"row": 3, "pair_id": "p1", "link": "none"},
        ],
    )

    (bad,) = read_labels(path, ["p1", "p2"]).bad

    assert (bad.line, bad.row) == (2, "12")


def test_labels_ignore_rows_whose_cells_are_all_empty(tmp_path):
    path = tmp_path / "labelled.csv"
    header = ",".join(("row", "pair_id", *LABELS, "notes"))
    path.write_text(
        f"{header}\n1,p1,yes,none,,,\n,,,,,,\n , ,,,,,\n,,,,,,,,\n\n",
        encoding="utf-8-sig",
    )

    labels = read_labels(path, ["p1"])

    assert labels.bad == []
    assert labels.by_pair == {"p1": {"ends_same": "yes", "link": "none"}}


def test_labels_refuse_a_sheet_without_a_label_column(tmp_path):
    path = tmp_path / "labelled.csv"
    write_labels(path, [{"pair_id": "p1"}], columns=("pair_id", "ends_same"))

    with pytest.raises(SheetError, match="link"):
        read_labels(path, ["p1"])


# -- the figures -----------------------------------------------------------


def test_wilson_interval():
    assert wilson(0, 0) is None
    low, high = wilson(8, 10)
    assert low == pytest.approx(0.4902, abs=1e-4)
    assert high == pytest.approx(0.9433, abs=1e-4)
    assert wilson(10, 10)[1] == pytest.approx(1.0)


def test_estimate_weights_each_stratum_by_its_size():
    shares = {("b", "x"): Share(4, 4), ("b", "y"): Share(4, 0)}
    population = {("b", "x"): 90, ("b", "y"): 10, ("b", "z"): 50}

    found = estimate(population, population, shares)

    # The plain share of the sample would be 4 / 8.
    assert found.value == pytest.approx(0.9)
    assert (found.population, found.estimated, found.labelled) == (150, 100, 8)
    assert not found.complete
    assert estimate([("b", "x")], population, shares).complete
    assert estimate([("b", "z")], population, shares).value is None


def pair(key, band, link, arguer_a="this_paper", arguer_b="this_paper"):
    return {
        "pair_id": key,
        "band": band,
        "link": link,
        "arguer_a": arguer_a,
        "arguer_b": arguer_b,
    }


def labels_of(tmp_path, rows, pair_ids):
    path = tmp_path / "labelled.csv"
    write_labels(path, rows)
    return read_labels(path, pair_ids)


PAIRS = [
    pair("h1", "1.00", "supports", arguer_b="cited"),
    pair("h2", "1.00", "supports"),
    pair("h3", "1.00", "contradicts"),
    pair("l1", "0.75-0.80", "supports"),
    pair("l2", "0.75-0.80", "supports"),
    pair("l3", "0.75-0.80", "undermines"),
    pair("n1", "0.75-0.80", "none"),
    pair("n2", "0.75-0.80", "none"),
    pair("u1", "1.00", "supports"),
]
STRATA = [
    {"band": "1.00", "link": "supports", "population": 90},
    {"band": "1.00", "link": "contradicts", "population": 10},
    {"band": "0.75-0.80", "link": "supports", "population": 200},
    {"band": "0.75-0.80", "link": "undermines", "population": 20},
    {"band": "0.75-0.80", "link": "none", "population": 100},
]
LABELLED = [
    {"pair_id": "h1", "link": "supports", "ends_same": "yes",
     "a_only_reported": "no", "b_only_reported": "yes"},
    {"pair_id": "h2", "link": "supports", "ends_same": "yes"},
    {"pair_id": "h3", "link": "undermines", "ends_same": "yes"},
    {"pair_id": "l1", "link": "supports", "ends_same": "no",
     "a_only_reported": "yes"},
    {"pair_id": "l2", "link": "none", "ends_same": "no"},
    {"pair_id": "l3", "link": "bogus"},
    {"pair_id": "n1", "link": "none"},
    {"pair_id": "n2", "link": "supports"},
    {"pair_id": "u1"},
]  # fmt: skip


@pytest.fixture
def labelled(tmp_path):
    answers = {"pairs": PAIRS, "strata": STRATA}
    return answers, labels_of(tmp_path, LABELLED, [p["pair_id"] for p in PAIRS])


def figures(found):
    return (
        None if found.value is None else round(found.value, 4),
        found.labelled,
        found.estimated,
        found.population,
    )


def test_report_weights_the_strata_of_a_band_and_of_a_link_type(labelled):
    answers, labels = labelled

    result = report(answers, labels, target=0.6, min_labelled=2)

    assert result.labelled_pairs == 7
    assert result.unlabelled_pairs == 2  # u1 empty, l3 only a bad label
    assert [(b.pair_id, b.column) for b in result.bad] == [("l3", "link")]
    # 1.00: supports 2/2 (90 links), contradicts 0/1 (10): 0.9, not 2/3.
    # 0.75-0.80: supports 1/2 (200); undermines (20) has no valid label.
    assert {k: figures(v) for k, v in result.links_by_band.items()} == {
        "1.00": (0.9, 3, 100, 100),
        "0.75-0.80": (0.5, 2, 200, 220),
    }
    assert {k: figures(v) for k, v in result.links_by_type.items()} == {
        "supports": (round(190 / 290, 4), 4, 290, 290),
        "contradicts": (0.0, 1, 10, 10),
        "undermines": (None, 0, 0, 20),
    }
    assert figures(result.none_agreed) == (0.5, 2, 100, 100)
    assert {k: figures(v) for k, v in result.ends_same_by_band.items()} == {
        "1.00": (1.0, 3, 100, 100),
        "0.75-0.80": (0.0, 2, 200, 320),
    }
    # h1: a this_paper / no, b cited / yes: both agree (90); l1: a this_paper /
    # yes: no (200).
    assert figures(result.arguer_agreed) == (round(90 / 290, 4), 3, 290, 420)
    assert result.confusion == {
        "supports": {"supports": 3, "none": 1},
        "contradicts": {"undermines": 1},
        "none": {"none": 1, "supports": 1},
    }
    strata = {(s.band, s.link): (s.population, s.agreed) for s in result.strata}
    assert strata[("1.00", "supports")] == (90, Share(2, 2))
    assert strata[("0.75-0.80", "undermines")] == (20, Share())
    assert [(s.band, s.link) for s in result.strata][0] == ("1.00", "supports")


def test_a_threshold_with_unlabelled_strata_is_not_proposed(labelled):
    answers, labels = labelled

    result = report(answers, labels, target=0.6, min_labelled=2)

    rows = {r.threshold: r for r in result.thresholds}
    assert sorted(rows) == [0.75, 1.0]
    assert (rows[1.0].links, rows[1.0].links_estimated, rows[1.0].labelled) == (
        100,
        100,
        3,
    )
    assert rows[1.0].precision == pytest.approx(0.9)
    assert (rows[0.75].links, rows[0.75].links_estimated, rows[0.75].labelled) == (
        320,
        300,
        5,
    )
    assert rows[0.75].precision == pytest.approx((90 + 100) / 300)
    # 0.75 reaches 0.6 over the strata with labels, but the undermines of
    # 0.75-0.80 (20 links) were not measured.
    assert rows[0.75].status == "20 links in strata with no label"
    assert rows[1.0].status == "proposed"
    assert result.proposed == 1.0


def test_report_proposes_the_lowest_threshold_that_reaches_the_target(tmp_path):
    rows = [
        r if r["pair_id"] != "l3" else {**r, "link": "undermines"} for r in LABELLED
    ]
    labels = labels_of(tmp_path, rows, [p["pair_id"] for p in PAIRS])
    answers = {"pairs": PAIRS, "strata": STRATA}

    result = report(answers, labels, target=0.6, min_labelled=2)

    assert result.thresholds[0].precision == pytest.approx((90 + 100 + 20) / 320)
    assert [r.status for r in result.thresholds] == ["proposed", "reaches the target"]
    assert result.proposed == 0.75


def test_report_says_why_no_threshold_is_proposed(labelled):
    answers, labels = labelled

    high = report(answers, labels, target=0.95, min_labelled=2)
    few = report(answers, labels, target=0.85, min_labelled=4)

    assert high.proposed is None
    assert high.thresholds[-1].status == "precision below the target"
    assert few.proposed is None
    assert few.thresholds[-1].status == "only 3 labelled links, fewer than 4"


def test_report_with_no_label_at_all(tmp_path, labelled):
    answers, _ = labelled
    labels = labels_of(tmp_path, [], [p["pair_id"] for p in answers["pairs"]])

    result = report(answers, labels)

    assert result.labelled_pairs == 0
    assert all(v.value is None for v in result.links_by_band.values())
    assert result.none_agreed.value is None
    assert all(row.precision is None for row in result.thresholds)
    assert {row.status for row in result.thresholds} == {"no labels"}
    assert result.proposed is None


def test_report_refuses_a_bad_target(labelled):
    answers, labels = labelled

    with pytest.raises(ValueError):
        report(answers, labels, target=0)
    with pytest.raises(ValueError):
        report(answers, labels, min_labelled=0)


@pytest.mark.parametrize(
    ("answers", "message"),
    [
        ([], "not a JSON object"),
        ({"pairs": []}, "no list 'strata'"),
        ({"pairs": [{"pair_id": "p"}], "strata": []}, "no band, link"),
        ({"pairs": [], "strata": [{"band": "1.00", "link": "none"}]}, "population"),
        (
            {"pairs": [], "strata": [{"band": "1.00", "link": "none",
                                      "population": "9"}]},
            "not valid",
        ),
        (
            {"pairs": [pair("p", "1.00", "none")], "strata": []},
            "in no stratum",
        ),
    ],
)  # fmt: skip
def test_check_answers_refuses_a_bad_answers_file(answers, message):
    with pytest.raises(ValueError, match=message):
        check_answers(answers)


def test_propose_threshold_needs_labels_in_all_strata_and_precision():
    rows = [
        ThresholdRow(0.75, 100, 100, 30, 0.7),
        ThresholdRow(0.8, 80, 80, 20, 0.92),
        ThresholdRow(0.85, 50, 40, 15, 0.99),
        ThresholdRow(0.9, 30, 30, 12, 0.95),
    ]

    assert propose_threshold(rows, 0.9, 10) == 0.8
    assert [r.status for r in rows] == [
        "precision below the target",
        "proposed",
        "10 links in strata with no label",
        "reaches the target",
    ]
    assert propose_threshold(rows, 0.95, 10) == 0.9
    assert propose_threshold(rows, 0.9, 25) is None


def test_threshold_rows_skip_none_and_count_unlabelled_strata():
    population = {("0.80-0.85", "supports"): 40, ("0.80-0.85", "none"): 400}

    (row,) = threshold_rows(population, {})

    assert (row.threshold, row.links, row.links_estimated, row.precision) == (
        0.8,
        40,
        0,
        None,
    )
    assert Share().as_dict()["value"] is None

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
    draw_sample,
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


def write_labels(path, rows, columns=("pair_id", *LABELS, "notes")):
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
            {"pair_id": "p1", "ends_same": " Yes ", "link": "SUPPORTS"},
            {"pair_id": "p2"},
            {"pair_id": "p3", "link": "opposes", "ends_same": "no"},
            {"pair_id": "p9", "link": "none"},
            {"pair_id": "p1", "link": "none"},
            {"pair_id": "p4", "a_only_reported": "maybe", "b_only_reported": "no"},
        ],
    )

    labels = read_labels(path, ["p1", "p2", "p3", "p4"])

    assert labels.by_pair == {
        "p1": {"ends_same": "yes", "link": "supports"},
        "p2": {},
        "p3": {"ends_same": "no"},
        "p4": {"b_only_reported": "no"},
    }
    assert [(b.row, b.pair_id, b.column, b.value) for b in labels.bad] == [
        (4, "p3", "link", "opposes"),
        (5, "p9", "pair_id", "p9"),
        (6, "p1", "pair_id", "p1"),
        (7, "p4", "a_only_reported", "maybe"),
    ]
    assert "not in the answers file" in labels.bad[1].problem
    assert "second row" in labels.bad[2].problem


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


def answers_of(pairs, strata):
    return {"pairs": pairs, "strata": strata}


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


@pytest.fixture
def labelled(tmp_path):
    pairs = [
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
    strata = [
        {"band": "1.00", "link": "supports", "population": 90},
        {"band": "1.00", "link": "contradicts", "population": 10},
        {"band": "0.75-0.80", "link": "supports", "population": 200},
        {"band": "0.75-0.80", "link": "undermines", "population": 20},
        {"band": "0.75-0.80", "link": "none", "population": 100},
    ]
    rows = [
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
    return answers_of(pairs, strata), labels_of(
        tmp_path, rows, [p["pair_id"] for p in pairs]
    )


def test_report_gives_precision_per_band_and_per_link(labelled):
    answers, labels = labelled

    result = report(answers, labels, target=0.6, min_labelled=2)

    assert result.labelled_pairs == 7
    assert result.unlabelled_pairs == 2  # u1 empty, l3 only a bad label
    assert [(b.pair_id, b.column) for b in result.bad] == [("l3", "link")]
    by_band = {k: (s.hits, s.labelled) for k, s in result.links_by_band.items()}
    assert by_band == {"1.00": (2, 3), "0.75-0.80": (1, 2)}
    by_type = {k: (s.hits, s.labelled) for k, s in result.links_by_type.items()}
    assert by_type == {"supports": (3, 4), "contradicts": (0, 1)}
    assert (result.none_agreed.hits, result.none_agreed.labelled) == (1, 2)
    ends = {k: (s.hits, s.labelled) for k, s in result.ends_same_by_band.items()}
    assert ends == {"1.00": (3, 3), "0.75-0.80": (0, 2)}
    # h1: a this_paper / no, b cited / yes: both agree; l1: a this_paper / yes.
    assert (result.arguer_agreed.hits, result.arguer_agreed.labelled) == (2, 3)
    assert result.confusion == {
        "supports": {"supports": 3, "none": 1},
        "contradicts": {"undermines": 1},
        "none": {"none": 1, "supports": 1},
    }


def test_report_weights_each_stratum_by_its_size_for_a_threshold(labelled):
    answers, labels = labelled

    result = report(answers, labels, target=0.6, min_labelled=2)

    rows = {r.threshold: r for r in result.thresholds}
    assert sorted(rows) == [0.75, 1.0]
    # At 1.00: supports 2/2 (90 links), contradicts 0/1 (10 links).
    assert rows[1.0].links == 100
    assert rows[1.0].labelled == 3
    assert rows[1.0].precision == pytest.approx(0.9)
    # At 0.75 also: supports 1/2 (200 links); undermines has no valid label.
    assert rows[0.75].links == 320
    assert rows[0.75].links_estimated == 300
    assert rows[0.75].labelled == 5
    assert rows[0.75].precision == pytest.approx((90 + 100) / 300)
    assert result.proposed == 0.75


def test_report_proposes_the_lowest_threshold_that_reaches_the_target(labelled):
    answers, labels = labelled

    assert report(answers, labels, target=0.85, min_labelled=2).proposed == 1.0
    assert report(answers, labels, target=0.95, min_labelled=2).proposed is None
    # Too few labelled links at 1.00 (3) for a minimum of 4; 0.75 is below 0.85.
    assert report(answers, labels, target=0.85, min_labelled=4).proposed is None


def test_report_with_no_label_at_all(tmp_path, labelled):
    answers, _ = labelled
    labels = labels_of(tmp_path, [], [p["pair_id"] for p in answers["pairs"]])

    result = report(answers, labels)

    assert result.labelled_pairs == 0
    assert result.links_by_band == {}
    assert result.none_agreed.value is None
    assert all(row.precision is None for row in result.thresholds)
    assert result.proposed is None


def test_report_refuses_a_bad_target(labelled):
    answers, labels = labelled

    with pytest.raises(ValueError):
        report(answers, labels, target=0)
    with pytest.raises(ValueError):
        report(answers, labels, min_labelled=0)


def test_propose_threshold_needs_precision_and_labels():
    rows = [
        ThresholdRow(0.75, 100, 100, 30, 0.7),
        ThresholdRow(0.8, 80, 80, 20, 0.92),
        ThresholdRow(0.85, 50, 0, 0, None),
    ]

    assert propose_threshold(rows, 0.9, 10) == 0.8
    assert propose_threshold(rows, 0.9, 25) is None


def test_threshold_rows_skip_none_and_count_unlabelled_strata():
    strata = [
        {"band": "0.80-0.85", "link": "supports", "population": 40},
        {"band": "0.80-0.85", "link": "none", "population": 400},
    ]

    (row,) = threshold_rows(strata, {})

    assert (row.threshold, row.links, row.links_estimated, row.precision) == (
        0.8,
        40,
        0,
        None,
    )
    assert Share().as_dict()["value"] is None

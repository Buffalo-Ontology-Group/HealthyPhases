"""The precision sample against a real DuckLake catalog in a temporary folder,
read through :class:`ReadOnlyLake` at a pinned snapshot, and the report
script on the files it writes."""

import csv
import json

import pytest
from naas_abi_core.services.dataset.adapters.secondary.DatasetSecondaryAdapterDuckLake import (
    DatasetSecondaryAdapterDuckLake,
)
from naas_abi_core.services.dataset.DatasetService import DatasetService

from phases_v2.datasets.row_store import DatasetRowStore
from phases_v2.datasets.store import ensure_datasets
from phases_v2.disagreements import precision_report, precision_sample
from phases_v2.disagreements.adapters.secondary.ReadOnlyLake import (
    ReadOnlyLake,
    check_catalog,
)
from phases_v2.disagreements.domain import CandidateRule
from phases_v2.disagreements.precision import SHEET_COLUMNS, draw_sample
from phases_v2.models.catalog import UnknownModelError
from phases_v2.prompts.pair import pair_prompt

MODEL = "openai/gpt-4.1-mini"
RULE = CandidateRule().rule_id
PROMPT = pair_prompt().prompt_id
LINKS = ("supports", "contradicts", "undermines", "none")
SCORES = (1.0, 0.97, 0.92, 0.87, 0.82, 0.77)


def claim(key: str, paper: str) -> dict:
    return {
        "claim_id": key,
        "source": "relation",
        "source_id": f"r-{key}",
        "paper_id": paper,
        "chunk_id": f"chunk-{key}",
        "extraction_id": f"extraction-{key}",
        "model_id": MODEL,
        "prompt_id": "probabilistic_processes_x",
        "subject_text": f"subject {key}",
        "participant_text": "adults",
        "target_text": f"target {key}",
        "direction": "increases",
        "quote": f"Quote of {key}.",
        "normalizer_id": "n",
    }


def judgement(n: int, *, model=MODEL, prompt=PROMPT, status="succeeded") -> dict:
    link = LINKS[n % len(LINKS)]
    return {
        "judgement_id": f"j{n:03d}-{model}-{prompt}-{status}",
        "claim_a_id": f"a{n}",
        "claim_b_id": f"b{n}",
        "model_id": model,
        "prompt_id": prompt,
        "pair_id": f"pair{n:03d}",
        "rule_id": RULE,
        "match_score": score_of(n),
        "paper_a_id": "p1",
        "paper_b_id": "p2",
        "status": status,
        "reason": f"Model reason {n}.",
        "subject_match": "same",
        "target_match": "same",
        "link": link if status == "succeeded" else None,
        "direction": "none" if link == "none" else "both",
        "arguer_a": "this_paper",
        "arguer_b": "cited" if n % 3 == 0 else "this_paper",
    }


def score_of(n: int) -> float:
    return SCORES[(n // len(LINKS)) % len(SCORES)]


def candidate(n: int, *, rule=RULE, score=None, pair_id=None) -> dict:
    """The ``claim_pairs`` row of claims a<n> and b<n> under ``rule``."""
    score = score_of(n) if score is None else score
    return {
        "pair_id": pair_id or f"pair{n:03d}",
        "rule_id": rule,
        "model_id": MODEL,
        "claim_a_id": f"a{n}",
        "claim_b_id": f"b{n}",
        "paper_a_id": "p1",
        "paper_b_id": "p2",
        "subject_similarity": score,
        "target_similarity": score,
        "score": score,
        "k": 10,
        "subject_threshold": 0.75,
        "target_threshold": 0.75,
        "normalizer_id": "n",
        "embedding_model": "text-embedding-3-large",
    }


@pytest.fixture
def lake(tmp_path):
    catalog = f"sqlite:{tmp_path / 'catalog.sqlite'}"
    data_path = str(tmp_path / "data") + "/"
    dataset = DatasetService(
        adapter=DatasetSecondaryAdapterDuckLake(catalog=catalog, data_path=data_path)
    )
    ensure_datasets(dataset)
    live = DatasetRowStore(dataset)
    live.write_rows(
        "papers",
        [
            {"paper_id": "p1", "file_name": "alone.pdf", "content_sha256": "h1"},
            {"paper_id": "p2", "file_name": "", "content_sha256": "h2"},
        ],
    )
    live.write_rows(
        "claims",
        [claim(f"{side}{n}", paper) for n in range(80) for side, paper in
         (("a", "p1"), ("b", "p2"))],
    )  # fmt: skip
    live.write_rows("claim_pairs", [candidate(n) for n in range(80)])
    live.write_rows(
        "pair_judgements",
        [judgement(n) for n in range(60)]
        + [
            judgement(1, model="anthropic/other"),
            judgement(2, prompt="pair_judgement_old"),
            judgement(3, status="failed"),
        ],
    )
    return live, catalog, data_path


def test_a_snapshot_from_before_the_new_claim_columns_still_gives_its_pairs(
    tmp_path,
):
    """``claims`` as it was before #1265, with no ``kind`` and ``statement``:
    the pairs read as effects with no statement."""
    from phases_v2.datasets.store import ADDED_COLUMNS, NAMESPACE

    catalog = f"sqlite:{tmp_path / 'catalog.sqlite'}"
    data_path = str(tmp_path / "data") + "/"
    dataset = DatasetService(
        adapter=DatasetSecondaryAdapterDuckLake(catalog=catalog, data_path=data_path)
    )
    ensure_datasets(dataset)
    live = DatasetRowStore(dataset)
    live.write_rows(
        "claims",
        [claim(f"{side}{n}", paper) for n in range(4) for side, paper in
         (("a", "p1"), ("b", "p2"))],
    )  # fmt: skip
    live.write_rows("claim_pairs", [candidate(n) for n in range(4)])
    live.write_rows("pair_judgements", [judgement(n) for n in range(4)])
    # The snapshot read below has the table as it was before the columns.
    for column in ADDED_COLUMNS["claims"]:
        dataset.query(f"ALTER TABLE claims DROP COLUMN {column}", namespace=NAMESPACE)

    with ReadOnlyLake(catalog, data_path) as reader:
        assert "kind" not in {r["column_name"] for r in reader.query("DESCRIBE claims")}
        rows = precision_sample.judged_pairs(reader, MODEL, PROMPT, RULE)

    assert len(rows) == 4
    assert {r["a_kind"] for r in rows} == {"effect"}
    assert {r["b_statement"] for r in rows} == {None}
    assert rows[0]["a_subject"] == "subject a0"


def make(catalog, data_path, out_dir, snapshot=None, **overrides):
    with ReadOnlyLake(catalog, data_path, snapshot) as reader:
        options = {
            "snapshot": reader.snapshot_id,
            "model_id": MODEL,
            "prompt_id": PROMPT,
            "rule_id": RULE,
            "seed": 3,
            "size": 30,
            "out_dir": out_dir,
            **overrides,
        }
        return precision_sample.make_sheet(reader, **options)


def test_judged_pairs_read_only_the_model_prompt_rule_and_successes(lake):
    _, catalog, data_path = lake

    with ReadOnlyLake(catalog, data_path) as reader:
        rows = precision_sample.judged_pairs(reader, MODEL, PROMPT, RULE)

    assert len(rows) == 60
    first = rows[0]
    assert first["a_paper"] == "alone.pdf"
    assert first["b_paper"] == "p2"  # no file name, no PubMed title: the id
    assert first["a_subject"] == "subject a0"
    assert first["b_quote"] == "Quote of b0."


def test_judged_pairs_of_another_rule_take_that_rules_pairs_and_scores(lake):
    # The judgements were asked for by RULE and keep its pair and score; a
    # second rule finds half of the same claims again, with other scores.
    live, catalog, data_path = lake
    other = "claim_pairs_1_other"
    live.write_rows(
        "claim_pairs",
        [candidate(n, rule=other, score=0.99, pair_id=f"other{n:03d}")
         for n in range(0, 60, 2)],
    )  # fmt: skip

    with ReadOnlyLake(catalog, data_path) as reader:
        found = precision_sample.judged_pairs(reader, MODEL, PROMPT, other)
        current = precision_sample.judged_pairs(reader, MODEL, PROMPT, RULE)

    assert len(found) == 30
    assert {r["rule_id"] for r in found} == {other}
    assert all(r["pair_id"].startswith("other") for r in found)
    assert {r["match_score"] for r in found} == {0.99}
    assert found[0]["a_subject"] == "subject a0"
    assert len(current) == 60
    assert {r["pair_id"] for r in current} == {f"pair{n:03d}" for n in range(60)}


def test_the_sheet_of_another_rule_has_that_rules_strata(lake, tmp_path):
    live, catalog, data_path = lake
    other = "claim_pairs_1_other"
    live.write_rows(
        "claim_pairs",
        [candidate(n, rule=other, score=0.99, pair_id=f"other{n:03d}")
         for n in range(0, 60, 2)],
    )  # fmt: skip

    summary = make(catalog, data_path, tmp_path, rule_id=other)

    answers = json.loads((tmp_path / summary["answers"]).read_text())
    assert summary["judged_pairs"] == 30
    assert answers["strata"] == [
        {"band": "0.95-1.00", "link": "supports", "population": 15, "sampled": 15},
        {"band": "0.95-1.00", "link": "undermines", "population": 15, "sampled": 15},
    ]


def test_a_reader_without_snapshot_stays_at_the_snapshot_it_names(lake):
    live, catalog, data_path = lake

    with ReadOnlyLake(catalog, data_path) as reader:
        named = reader.snapshot_id
        # A write lands after the snapshot is read, before the queries.
        live.write_rows("pair_judgements", [judgement(n) for n in range(60, 80)])
        assert live.snapshot() > named
        rows = precision_sample.judged_pairs(reader, MODEL, PROMPT, RULE)
        sample = draw_sample(rows, seed=3, size=30)

    with ReadOnlyLake(catalog, data_path, named) as pinned:
        again = draw_sample(
            precision_sample.judged_pairs(pinned, MODEL, PROMPT, RULE), seed=3, size=30
        )
    assert len(rows) == 60
    assert sample.pairs == again.pairs


def test_a_failed_write_leaves_no_file(lake, tmp_path, monkeypatch):
    _, catalog, data_path = lake

    def broken(path, rows):
        path.write_text("half a sheet")
        raise OSError("disk full")

    monkeypatch.setattr(precision_sample, "write_sheet", broken)
    with pytest.raises(OSError, match="disk full"):
        make(catalog, data_path, tmp_path)

    assert list(tmp_path.glob("precision_*")) == []


def test_an_answers_file_alone_stops_the_run_and_stays(lake, tmp_path):
    _, catalog, data_path = lake
    with ReadOnlyLake(catalog, data_path) as reader:
        snapshot = reader.snapshot_id
    _, answers_name = precision_sample.file_names(snapshot, 3)
    (tmp_path / answers_name).write_text("{}")

    with pytest.raises(FileExistsError):
        make(catalog, data_path, tmp_path, snapshot=snapshot)

    assert (tmp_path / answers_name).read_text() == "{}"
    assert len(list(tmp_path.glob("precision_*"))) == 1


def test_the_sheet_and_the_answers_file(lake, tmp_path):
    _, catalog, data_path = lake

    summary = make(catalog, data_path, tmp_path / "out")

    sheet = tmp_path / "out" / summary["sheet"]
    answers = json.loads((tmp_path / "out" / summary["answers"]).read_text())
    assert summary["sheet"] == f"precision_sheet_s{summary['snapshot']}_seed3.csv"
    assert summary["judged_pairs"] == 60
    assert summary["sampled"] == 30
    with sheet.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == list(SHEET_COLUMNS)
    assert len(rows) == 30
    assert all(row["link"] == "" and row["ends_same"] == "" for row in rows)
    assert "Model reason" not in sheet.read_text(encoding="utf-8-sig")
    # Every band and every link of the population is in the sample.
    assert {(s["band"], s["link"]) for s in answers["strata"]} == {
        (p["band"], p["link"]) for p in answers["pairs"]
    }
    assert len(answers["strata"]) == 24
    assert {p["pair_id"] for p in answers["pairs"]} == {r["pair_id"] for r in rows}
    assert answers["model_id"] == MODEL
    assert answers["prompt_id"] == PROMPT
    assert answers["rule_id"] == RULE


def test_the_same_seed_and_snapshot_give_the_same_sheet(lake, tmp_path):
    live, catalog, data_path = lake
    first = make(catalog, data_path, tmp_path / "first")
    snapshot = first["snapshot"]
    # More judgements land after the snapshot.
    live.write_rows("pair_judgements", [judgement(n) for n in range(60, 80)])

    again = make(catalog, data_path, tmp_path / "again", snapshot=snapshot)
    current = make(catalog, data_path, tmp_path / "current")

    def sheet(summary, folder):
        return (tmp_path / folder / summary["sheet"]).read_text(encoding="utf-8-sig")

    def answers(summary, folder):
        data = json.loads((tmp_path / folder / summary["answers"]).read_text())
        data.pop("made_at")
        return data

    assert again["snapshot"] == snapshot
    assert sheet(again, "again") == sheet(first, "first")
    assert answers(again, "again") == answers(first, "first")
    assert current["snapshot"] > snapshot
    assert current["judged_pairs"] == 80


def test_it_refuses_to_replace_a_sheet(lake, tmp_path):
    _, catalog, data_path = lake
    summary = make(catalog, data_path, tmp_path)

    with pytest.raises(FileExistsError, match="labels"):
        make(catalog, data_path, tmp_path, snapshot=summary["snapshot"])


def test_it_refuses_an_undeclared_model_and_an_empty_selection(lake, tmp_path):
    _, catalog, data_path = lake

    with pytest.raises(UnknownModelError):
        make(catalog, data_path, tmp_path, model_id="nobody/model")
    with pytest.raises(LookupError, match="no succeeded judgement"):
        make(catalog, data_path, tmp_path, rule_id="claim_pairs_1_other")
    assert list(tmp_path.glob("precision_*")) == []


def test_the_reader_refuses_a_password_and_writes(lake):
    _, catalog, data_path = lake
    for bad in (
        "postgres:postgresql://abi:secret@postgres:5432/ducklake",
        "postgres:host=postgres password=secret dbname=ducklake",
    ):
        with pytest.raises(ValueError, match="PGPASSWORD"):
            check_catalog(bad)
    check_catalog("postgres:postgresql://abi@postgres:5432/ducklake")

    with ReadOnlyLake(catalog, data_path) as reader:
        with pytest.raises(Exception, match="read-only|read only|READ_ONLY"):
            reader.query("CREATE TABLE nope (x INTEGER)")


def test_the_cli_writes_the_files_and_the_report_reads_them(lake, tmp_path, capsys):
    _, catalog, data_path = lake
    out = tmp_path / "cli"

    precision_sample.main(
        ["--catalog", catalog, "--data-path", data_path, "--model", MODEL,
         "--seed", "9", "--size", "24", "--out-dir", str(out)]
    )  # fmt: skip
    summary = json.loads(capsys.readouterr().out)
    sheet, answers = out / summary["sheet"], out / summary["answers"]
    assert summary["prompt_id"] == PROMPT and summary["rule_id"] == RULE

    # Label every row as the model judged it, but one bad value.
    data = json.loads(answers.read_text())
    truth = {p["pair_id"]: p["link"] for p in data["pairs"]}
    with sheet.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["link"] = truth[row["pair_id"]]
        row["ends_same"] = "yes"
    rows[0]["ends_same"] = "perhaps"
    with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SHEET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    args = ["--sheet", str(sheet), "--answers", str(answers), "--min-labelled", "3"]
    assert precision_report.main(args) == 0
    text = capsys.readouterr().out
    assert "Labelled pairs: 24 of 24." in text
    assert "(line 2), ends_same = 'perhaps'" in text
    assert "row 1 (line 2)" in text
    assert "Proposed threshold: 0.75" in text
    assert precision_report.main([*args, "--strict"]) == 1
    capsys.readouterr()

    assert precision_report.main([*args, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["proposed"] == 0.75
    assert report["links_by_type"]["supports"]["value"] == 1.0
    assert report["none_agreed"]["value"] == 1.0


def test_the_report_cli_stops_on_files_it_cannot_read(tmp_path, capsys):
    answers = tmp_path / "answers.json"
    sheet = tmp_path / "sheet.csv"
    sheet.write_text("pair_id,link\np1,none\n")
    valid = {
        "pairs": [
            {"pair_id": "p1", "band": "1.00", "link": "none",
             "arguer_a": "this_paper", "arguer_b": "cited"}
        ],
        "strata": [{"band": "1.00", "link": "none", "population": 4}],
    }  # fmt: skip
    answers.write_text(json.dumps(valid))

    assert (
        precision_report.main(["--sheet", str(sheet), "--answers", str(answers)]) == 2
    )
    assert "no column ends_same" in capsys.readouterr().err

    # An answers file that lacks what the report reads: exit 2, no traceback.
    sheet.write_text(",".join(("row", *SHEET_COLUMNS[1:])) + "\n")
    answers.write_text(json.dumps({"pairs": [{"pair_id": "p1"}], "strata": []}))
    assert (
        precision_report.main(["--sheet", str(sheet), "--answers", str(answers)]) == 2
    )
    assert "has no band" in capsys.readouterr().err
    answers.write_text(json.dumps({**valid, "strata": []}))
    assert (
        precision_report.main(["--sheet", str(sheet), "--answers", str(answers)]) == 2
    )
    assert "in no stratum" in capsys.readouterr().err

    answers.write_text("{not json")
    assert (
        precision_report.main(["--sheet", str(sheet), "--answers", str(answers)]) == 2
    )
    missing = tmp_path / "missing.csv"
    assert (
        precision_report.main(["--sheet", str(missing), "--answers", str(answers)]) == 2
    )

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
from phases_v2.disagreements.precision import SHEET_COLUMNS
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
        "match_score": SCORES[(n // len(LINKS)) % len(SCORES)],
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
    assert "ends_same = 'perhaps'" in text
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
    answers.write_text(json.dumps({"pairs": [{"pair_id": "p1"}], "strata": []}))

    assert (
        precision_report.main(["--sheet", str(sheet), "--answers", str(answers)]) == 2
    )
    assert "no column ends_same" in capsys.readouterr().err

    answers.write_text("{not json")
    assert (
        precision_report.main(["--sheet", str(sheet), "--answers", str(answers)]) == 2
    )
    missing = tmp_path / "missing.csv"
    assert (
        precision_report.main(["--sheet", str(missing), "--answers", str(answers)]) == 2
    )

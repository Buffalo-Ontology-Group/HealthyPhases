"""Make the precision sample sheet: about 150 judged pairs for the team to label.

Read-only, with no engine (an engine start writes declaration rows) and no
call. It attaches the DuckLake catalog ``READ_ONLY`` at one snapshot, reads
the succeeded judgements of one model, pair prompt and candidate rule, and
draws a sample stratified by score band and judged link
(:mod:`phases_v2.disagreements.precision`). Run it where the catalog and the
data path are reachable, with the password in ``PGPASSWORD``, for example in
the API container:

    cd /app && .venv/bin/python -m phases_v2.disagreements.precision_sample \\
        --catalog postgres:postgresql://abi@postgres:5432/ducklake \\
        --data-path storage/datasets/ --model openai/gpt-4.1-mini \\
        --out-dir /tmp/precision [--snapshot N] [--seed 1] [--size 150]

and locally ``uv run python -m phases_v2.disagreements.precision_sample``
with the same options. ``--catalog`` defaults to ``$DUCKLAKE_CATALOG``.
``--prompt`` defaults to the effect pair prompt (``pair_judgement``, the
pairs of two effects); give ``pair_judgement_mixed_<id>`` for the pairs with
a conditional or a statement: one sheet per prompt. ``--rule`` defaults to
the current candidate rule, the rule of every source; the sheet of #1261 used
the relation-only rule ``claim_pairs_1_2c2eea10fbfa``. Without ``--snapshot``
it reads the current snapshot and names it: the same snapshot, rule, prompt
and seed give the same sheet, also at a snapshot from before #1265.

It writes two files in ``--out-dir`` and refuses to replace them (a sheet may
hold labels already):

- ``precision_sheet_s<snapshot>_seed<seed>.csv``: the sheet, for the team.
- ``precision_answers_s<snapshot>_seed<seed>.json``: the model's answers and
  each stratum's size, for ``precision_report.py``. Keep it away from the
  people who label.

The summary is one JSON line on stdout.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from phases_v2.disagreements.adapters.secondary.DatasetJudgementStore import (
    ADDED_CLAIM_COLUMNS,
    CLAIM_COLUMNS,
)
from phases_v2.disagreements.domain import CandidateRule
from phases_v2.disagreements.precision import (
    DEFAULT_SIZE,
    answers_file,
    draw_sample,
    sheet_rows,
    write_sheet,
)
from phases_v2.extraction.interfaces import SUCCEEDED
from phases_v2.models.catalog import resolve
from phases_v2.ports import RowStore
from phases_v2.prompts.pair import pair_prompt
from phases_v2.sources.library_links import linked_schemas, pubmed_by_hash
from phases_v2.sql import literal

DEFAULT_SEED = 1


def claim_columns(rows: RowStore) -> dict[str, str]:
    """:data:`CLAIM_COLUMNS` as the ``claims`` table of ``rows`` can give
    them: a column it does not have yet (a snapshot from before it was
    added) reads as its :data:`ADDED_CLAIM_COLUMNS` value. So a sheet of an
    old snapshot can be made again."""
    present = {
        row["column_name"]
        for row in rows.query("SELECT column_name FROM (DESCRIBE claims)")
    }
    return {
        name: ADDED_CLAIM_COLUMNS[name]
        if name in ADDED_CLAIM_COLUMNS and name not in present
        else column
        for name, column in CLAIM_COLUMNS.items()
    }


def judged_pairs(
    rows: RowStore, model_id: str, prompt_id: str, rule_id: str
) -> list[dict[str, Any]]:
    """The candidate pairs of the rule that have a succeeded judgement of the
    model and prompt, with both claims and the title of each paper (the
    PubMed title, or the file name).

    A pair is judged once per claims, model and prompt, whatever rule found
    it, and the judgement keeps the pair and score of the rule that asked
    first. So the judgements are found through the rule's ``claim_pairs``
    (same claims, same model), and ``pair_id`` and the score are the rule's.
    """
    titles = pubmed_by_hash(linked_schemas(rows))
    columns = claim_columns(rows)
    sides, joins = [], []
    for side in ("a", "b"):
        sides += [
            f"{column.format(s=side)} AS {side}_{name}"
            for name, column in columns.items()
        ]
        sides.append(
            f"coalesce(nullif(trim(t{side}.title), ''), "
            f"nullif(f{side}.file_name, ''), {side}.paper_id) AS {side}_paper"
        )
        joins.append(
            f"JOIN claims {side} ON {side}.claim_id = p.claim_{side}_id "
            f"LEFT JOIN papers f{side} ON f{side}.paper_id = {side}.paper_id "
            f"LEFT JOIN ({titles}) t{side} "
            f"ON t{side}.content_sha256 = f{side}.content_sha256 "
        )
    return rows.query(
        "SELECT j.judgement_id, p.pair_id, p.rule_id, p.score AS match_score, "  # nosec B608 - every value goes through sql.literal
        "p.claim_a_id, p.claim_b_id, j.link, j.direction, j.subject_match, "
        "j.target_match, j.arguer_a, j.arguer_b, j.reason, "
        f"{', '.join(sides)} "
        "FROM claim_pairs p "
        "JOIN pair_judgements j ON j.claim_a_id = p.claim_a_id "
        "AND j.claim_b_id = p.claim_b_id AND j.model_id = p.model_id "
        f"{''.join(joins)}"
        f"WHERE p.rule_id = {literal(rule_id)} "
        f"AND p.model_id = {literal(model_id)} "
        f"AND j.prompt_id = {literal(prompt_id)} "
        f"AND j.status = {literal(SUCCEEDED)} "
        "ORDER BY j.judgement_id"
    )


def file_names(snapshot: int, seed: int) -> tuple[str, str]:
    stem = f"s{snapshot}_seed{seed}"
    return f"precision_sheet_{stem}.csv", f"precision_answers_{stem}.json"


def make_sheet(
    rows: RowStore,
    *,
    snapshot: int,
    model_id: str,
    prompt_id: str,
    rule_id: str,
    seed: int,
    size: int,
    out_dir: Path,
) -> dict[str, Any]:
    """Draw the sample from ``rows`` (read at ``snapshot``) and write the
    sheet and the answers file in ``out_dir``. Returns the summary."""
    resolve(model_id)
    sheet_name, answers_name = file_names(snapshot, seed)
    sheet_path, answers_path = out_dir / sheet_name, out_dir / answers_name
    for path in (sheet_path, answers_path):
        if path.exists():
            raise FileExistsError(f"{path} exists; it may hold labels")
    judged = judged_pairs(rows, model_id, prompt_id, rule_id)
    if not judged:
        raise LookupError(
            f"no succeeded judgement of model {model_id}, prompt {prompt_id} "
            f"and rule {rule_id} at snapshot {snapshot}"
        )
    sample = draw_sample(judged, seed=seed, size=size)
    provenance = {
        "snapshot": snapshot,
        "model_id": model_id,
        "prompt_id": prompt_id,
        "rule_id": rule_id,
        "sheet": sheet_name,
        "judged_pairs": len(judged),
        "made_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    # Both files are made in memory first, then created with mode "x": a
    # failure leaves no sheet without its answers file, and no file is
    # ever replaced.
    answers_text = (
        json.dumps(answers_file(sample, provenance), indent=1, ensure_ascii=False)
        + "\n"
    )
    rows_of_sheet = sheet_rows(sample)
    out_dir.mkdir(parents=True, exist_ok=True)
    answers_path.touch(exist_ok=False)  # exclusive creation, as mode "x"
    try:
        answers_path.write_text(answers_text, encoding="utf-8")
    except BaseException:
        answers_path.unlink()
        raise
    try:
        write_sheet(sheet_path, rows_of_sheet)
    except FileExistsError:
        answers_path.unlink()
        raise
    except BaseException:
        answers_path.unlink()
        sheet_path.unlink(missing_ok=True)
        raise
    return {
        **provenance,
        "seed": seed,
        "sampled": len(sample.pairs),
        "answers": answers_name,
        "strata": [
            f"{s.band} {s.link}: {s.sampled} of {s.population}" for s in sample.strata
        ],
    }


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="precision_sample",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--catalog",
        default=os.environ.get("DUCKLAKE_CATALOG"),
        help="the DuckLake catalog after 'ducklake:', with no password",
    )
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--snapshot", type=int, help="default: the current snapshot")
    parser.add_argument("--model", required=True, help="a declared model id")
    parser.add_argument(
        "--prompt",
        help="pair prompt id (default: the effect pair prompt; one sheet per "
        "prompt, e.g. pair_judgement_mixed_<id> for the mixed pairs)",
    )
    parser.add_argument(
        "--rule",
        help="candidate rule id (default: the current rule, of every source; "
        "the #1261 sheet used claim_pairs_1_2c2eea10fbfa)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.catalog:
        parser.error("no catalog: pass --catalog or set DUCKLAKE_CATALOG")
    if args.size < 1:
        parser.error("--size must be at least 1")
    return args


def main(argv: list[str]) -> None:
    from phases_v2.disagreements.adapters.secondary.ReadOnlyLake import ReadOnlyLake

    args = parse(argv)
    with ReadOnlyLake(args.catalog, args.data_path, args.snapshot) as lake:
        summary = make_sheet(
            lake,
            snapshot=lake.snapshot_id,
            model_id=args.model,
            prompt_id=args.prompt or pair_prompt().prompt_id,
            rule_id=args.rule or CandidateRule().rule_id,
            seed=args.seed,
            size=args.size,
            out_dir=args.out_dir,
        )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])

"""The precision of the judged links, from the team's labelled sheet.

Offline: no store, no engine, no call. It reads the sheet that
``precision_sample.py`` made, once labelled, and its answers file:

    uv run python -m phases_v2.disagreements.precision_report \\
        --sheet precision_sheet_s<snapshot>_seed<seed>.csv \\
        --answers precision_answers_s<snapshot>_seed<seed>.json \\
        [--target 0.9] [--min-labelled 10] [--json]

It reports the precision of the judged links (supports, contradicts,
undermines) per score band and per link type, with 95 % Wilson intervals; the
share of the model's ``none`` that the labels make ``none``; the share of
pairs whose ends are the same, per band; how often the model's arguer is the
label's; what the labels make of each judged link; and, for each band edge,
the precision of the links at or above it, each stratum weighted by its size.
It proposes the lowest edge whose precision is at least ``--target`` over at
least ``--min-labelled`` labelled links (``proposed`` null when none does).

Empty label cells are not labelled. A bad value, a pair that is not in the
answers file and a second row of one pair are listed and left out; the rest
counts. Exit status 0 with a report, 1 when there were bad labels and
``--strict`` is given, 2 when the sheet or the answers file cannot be read.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from phases_v2.disagreements.precision import (
    DEFAULT_MIN_LABELLED,
    DEFAULT_TARGET,
    Report,
    Share,
    SheetError,
    read_labels,
    report,
)


def _percent(share: Share) -> str:
    if share.value is None:
        return "-"
    low, high = share.interval or (0.0, 0.0)
    return f"{share.value:6.1%} [{low:.0%}-{high:.0%}] ({share.hits}/{share.labelled})"


def as_text(result: Report, answers: dict[str, Any]) -> str:
    lines = [
        f"Sheet {answers['sheet']}: snapshot {answers['snapshot']}, "
        f"model {answers['model_id']}, prompt {answers['prompt_id']}, "
        f"rule {answers['rule_id']}, seed {answers['seed']}.",
        f"Labelled pairs: {result.labelled_pairs} of "
        f"{result.labelled_pairs + result.unlabelled_pairs}.",
    ]
    if result.bad:
        lines.append(f"Bad labels, left out ({len(result.bad)}):")
        lines += [
            f"  line {b.row}, {b.column} = {b.value!r} ({b.pair_id}): {b.problem}"
            for b in result.bad
        ]

    def table(title: str, shares: dict[str, Share]) -> None:
        lines.append("")
        lines.append(title)
        if not shares:
            lines.append("  no labels")
        lines.extend(f"  {key:<12} {_percent(share)}" for key, share in shares.items())

    table("Precision of the judged links, per score band:", result.links_by_band)
    table("Precision of the judged links, per link type:", result.links_by_type)
    table("The model's none, labelled none:", {"none": result.none_agreed})
    table("Ends the same, per score band:", result.ends_same_by_band)
    table(
        "Arguer (only reported = cited) as labelled:", {"claims": result.arguer_agreed}
    )
    lines.append("")
    lines.append("What the labels make of each judged link (judged: labelled n):")
    lines += [
        f"  {link:<12} "
        + ", ".join(f"{label} {n}" for label, n in sorted(counts.items()))
        for link, counts in result.confusion.items()
    ] or ["  no labels"]
    lines.append("")
    lines.append(
        "Threshold: precision of the links at or above it (strata weighted by size):"
    )
    lines.append("  threshold  links  estimated  labelled  precision")
    for row in result.thresholds:
        precision = "-" if row.precision is None else f"{row.precision:.1%}"
        lines.append(
            f"  {row.threshold:9.2f}  {row.links:5d}  {row.links_estimated:9d}  "
            f"{row.labelled:8d}  {precision:>9}"
        )
    lines.append("")
    if result.proposed is None:
        lines.append(
            f"No threshold gives a precision of {result.target:.0%} over at least "
            f"{result.min_labelled} labelled links."
        )
    else:
        lines.append(
            f"Proposed threshold: {result.proposed:.2f} (the lowest with a precision "
            f"of at least {result.target:.0%} over at least {result.min_labelled} "
            "labelled links)."
        )
    return "\n".join(lines)


def as_json(result: Report) -> dict[str, Any]:
    out = asdict(result)
    for name in (
        "links_by_band",
        "links_by_type",
        "ends_same_by_band",
    ):
        out[name] = {
            key: share.as_dict() for key, share in getattr(result, name).items()
        }
    out["none_agreed"] = result.none_agreed.as_dict()
    out["arguer_agreed"] = result.arguer_agreed.as_dict()
    return out


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="precision_report",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--sheet", type=Path, required=True)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--target", type=float, default=DEFAULT_TARGET)
    parser.add_argument("--min-labelled", type=int, default=DEFAULT_MIN_LABELLED)
    parser.add_argument("--json", action="store_true", help="one JSON object")
    parser.add_argument(
        "--strict", action="store_true", help="exit 1 when a label is bad"
    )
    args = parser.parse_args(argv)
    if not 0.0 < args.target <= 1.0:
        parser.error("--target must be above 0 and at most 1")
    if args.min_labelled < 1:
        parser.error("--min-labelled must be at least 1")
    return args


def main(argv: list[str]) -> int:
    args = parse(argv)
    try:
        answers = json.loads(args.answers.read_text(encoding="utf-8"))
        pairs = answers["pairs"]
        labels = read_labels(args.sheet, [pair["pair_id"] for pair in pairs])
    except (OSError, ValueError, KeyError, TypeError, SheetError) as error:
        print(f"precision_report: {error}", file=sys.stderr)
        return 2
    result = report(answers, labels, target=args.target, min_labelled=args.min_labelled)
    if args.json:
        print(json.dumps(as_json(result), ensure_ascii=False))
    else:
        print(as_text(result, answers))
    return 1 if args.strict and result.bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

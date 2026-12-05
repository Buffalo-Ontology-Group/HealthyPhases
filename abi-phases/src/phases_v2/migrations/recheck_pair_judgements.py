"""Read the stored pair answers again, with no model call.

As ``recheck_failed_extractions.py`` does for chunks. Two modes:

- by default, every ``failed`` judgement that kept the model's answer (a
  tool-call message in ``raw_response``) is read through the same code as a
  live call (:meth:`LangchainExtractionModel.reread` with the pair contract,
  then :func:`~phases_v2.disagreements.judgement.parse_judgement`). An answer
  that now passes is written as a live success would be: the judgement as
  ``succeeded`` with its fields and ``error`` cleared, and ``raw_response``
  the validated answer text, as a live success stores it (``run_id`` and the
  times are kept); then its link, when it is not ``none``. An
  answer still invalid stays ``failed``; its ``error`` is rewritten only when
  the reason changed. A failed call with no answer, or with an answer that is
  not a tool-call message, is left as it is: the next run calls again.
- ``--links`` makes the ``claim_links`` row of every ``succeeded``
  judgement again, from its stored answer, and writes the ones that are
  missing or differ from the stored row (``linked_at`` aside): after a change
  of the links' columns or rules, the table is rebuilt from stored data,
  never paid again. It upserts: a link whose judgement no longer gives one is
  not removed.

Run it while no judgement run writes. Every write goes through
:mod:`phases_v2.datasets.store`. A second run, in either mode, writes
nothing.

    uv run abi run script src/phases_v2/migrations/recheck_pair_judgements.py -- --dry-run
    uv run abi run script src/phases_v2/migrations/recheck_pair_judgements.py
    uv run abi run script src/phases_v2/migrations/recheck_pair_judgements.py -- --links
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from phases_v2.disagreements.judgement import (
    ANSWER_FIELDS,
    BATCH_SIZE,
    failure_reason,
    link_row,
    parse_judgement,
)
from phases_v2.extraction.domain import UnusableResponse
from phases_v2.extraction.interfaces import (
    FAILED,
    SUCCEEDED,
    InvalidAnswer,
)

#: Reads a stored answer as a live call reads one: the validated answer
#: text, or InvalidAnswer; NotAToolCallMessage when it is not a message.
Reader = Callable[[str], str]

ACCEPTED = "now accepted"
REWRITTEN = "still invalid, reason rewritten"
UNCHANGED = "still invalid, reason unchanged"
NO_ANSWER = "left as is: failed call with no answer"
NOT_A_MESSAGE = "left as is: stored answer is not a tool-call message"
LINK_WRITTEN = "link written"
LINK_UNCHANGED = "link unchanged"
NO_LINK = "no link"
UNREADABLE = "left as is: stored answer of a succeeded judgement is unreadable"


@dataclass
class RecheckReport:
    dry_run: bool
    links_mode: bool
    examined: int = 0
    outcomes: dict[str, int] = field(default_factory=dict)
    #: Accepted (or, with ``--links``, re-read) answers by link.
    links: dict[str, int] = field(default_factory=dict)
    judgements_written: int = 0
    links_written: int = 0


def recheck(
    store,
    reader: Reader,
    *,
    dry_run: bool = False,
    links: bool = False,
    batch_size: int = BATCH_SIZE,
    not_a_message: type[Exception] = ValueError,
) -> RecheckReport:
    """``store``: a ``DatasetJudgementStore`` (``judgements``,
    ``claim_context``, ``links_by_judgement``, ``write_batch``). ``not_a_message``: what ``reader``
    raises for a stored answer that is not a tool-call message."""
    report = RecheckReport(dry_run=dry_run, links_mode=links)
    outcomes: Counter[str] = Counter()
    rows = store.judgements(SUCCEEDED if links else FAILED)
    report.examined = len(rows)
    context = store.claim_context(
        [row[key] for row in rows for key in ("claim_a_id", "claim_b_id")]
    )
    stored = (
        store.links_by_judgement([row["judgement_id"] for row in rows]) if links else {}
    )
    judgements: list[dict[str, Any]] = []
    link_rows: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal judgements, link_rows
        if not dry_run and (judgements or link_rows):
            store.write_batch(judgements, link_rows)
            report.judgements_written += len(judgements)
            report.links_written += len(link_rows)
        judgements, link_rows = [], []

    now = datetime.now(UTC)
    for row in rows:
        if links:
            try:
                _, fields = parse_judgement(row["raw_response"])
            except UnusableResponse:
                outcomes[UNREADABLE] += 1
                continue
            judged = {**row, **fields}
        else:
            if not (row["raw_response"] or "").strip():
                outcomes[NO_ANSWER] += 1
                continue
            try:
                text = reader(row["raw_response"])
                response, fields = parse_judgement(text)
            except not_a_message:
                outcomes[NOT_A_MESSAGE] += 1
                continue
            except (InvalidAnswer, UnusableResponse) as failure:
                if failure_reason(str(failure)) == failure_reason(row["error"]):
                    outcomes[UNCHANGED] += 1
                else:
                    outcomes[REWRITTEN] += 1
                    judgements.append({**row, "error": str(failure)})
                continue
            outcomes[ACCEPTED] += 1
            judged = {
                **row,
                "status": SUCCEEDED,
                "response": response,
                "raw_response": text,
                "error": None,
                **{key: fields[key] for key in ANSWER_FIELDS},
            }
            judgements.append(judged)
        report.links[judged["link"]] = report.links.get(judged["link"], 0) + 1
        claims = _claims(context, judged)
        link = link_row(judged, claims, now) if claims is not None else None
        if link is not None and links and _same(link, stored.get(link["judgement_id"])):
            outcomes[LINK_UNCHANGED] += 1
        elif link is not None:
            link_rows.append(link)
            if links:
                outcomes[LINK_WRITTEN] += 1
        elif links:
            outcomes[NO_LINK] += 1
        if len(judgements) + len(link_rows) >= batch_size:
            flush()
    flush()
    report.outcomes = dict(outcomes.most_common())
    return report


def _same(link: dict[str, Any], stored: dict[str, Any] | None) -> bool:
    """Whether ``stored`` is ``link`` but for the time it was written."""
    if stored is None:
        return False
    return all(
        stored.get(key) == value for key, value in link.items() if key != "linked_at"
    )


def _claims(context: dict[str, dict[str, Any]], judgement: dict[str, Any]):
    a = context.get(judgement["claim_a_id"])
    b = context.get(judgement["claim_b_id"])
    if a is None or b is None:
        return None
    return {
        f"{side}_{key}": claim[key]
        for side, claim in (("a", a), ("b", b))
        for key in ("paper_id", "chunk_id", "quote")
    }


def main(argv: list[str]) -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="recheck_pair_judgements")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--links",
        action="store_true",
        help="write the link of every succeeded judgement again",
    )
    args = parser.parse_args(argv)

    from phases_v2 import ABIModule
    from phases_v2.datasets.row_store import DatasetRowStore
    from phases_v2.disagreements.adapters.secondary.DatasetJudgementStore import (
        DatasetJudgementStore,
    )
    from phases_v2.disagreements.adapters.secondary.pair_judgement_schema import (
        pair_judgement_schema,
    )
    from phases_v2.extraction.adapters.secondary.LangchainExtractionModel import (
        LangchainExtractionModel,
        NotAToolCallMessage,
    )
    from phases_v2.prompts.domain import PAIR_JUDGEMENT_OUTPUT_KEY

    engine = ABIModule.get_instance().engine
    schema = pair_judgement_schema()
    report = recheck(
        DatasetJudgementStore(DatasetRowStore(engine.services.dataset)),
        lambda raw: LangchainExtractionModel.reread(
            raw, PAIR_JUDGEMENT_OUTPUT_KEY, schema
        ),
        dry_run=args.dry_run,
        links=args.links,
        not_a_message=NotAToolCallMessage,
    )
    print(json.dumps(asdict(report)), flush=True)


if __name__ == "__main__":
    argv = sys.argv[1:]
    main(argv[argv.index("--") + 1 :] if "--" in argv else argv)

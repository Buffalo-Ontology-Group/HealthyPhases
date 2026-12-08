"""Incremental, repeatable projection of saved arguments into typed rows.

The `arguments` prompt answers with one object per claim of a chunk: who argues
it, its conclusion, premises and suppositions, its status, the effect it states
and the claims it opposes (see ``extraction/contracts/extraction_output.proto``).
Each such item becomes one row of the ``arguments`` dataset. The model, prompt
and chunk are provenance only: the arguer is the paper's authors or the source
they cite.

It follows :mod:`phases_v2.projection.probabilistic`: one pinned snapshot is
read, rows are written before the ledger records their items, and an item the
row contract rejects is never recorded, so it stays outstanding.
"""

import hashlib
import json
from collections.abc import Callable

from phases_v2.ports import RowStore
from phases_v2.projection.probabilistic import BackfillReport, project_items

TARGET = "arguments_v1"
OUTPUT_KEY = "arguments"
SOURCE_FIELDS = (
    "item_id",
    "extraction_id",
    "chunk_id",
    "paper_id",
    "prompt_id",
    "model_id",
)
#: Text fields copied as they are; an empty string means "not stated".
TEXT_FIELDS = (
    "arguer",
    "citation",
    "conclusion",
    "quote",
    "status",
    "subject",
    "direction",
    "target",
)
#: Fields kept as JSON.
LIST_FIELDS = ("premises", "suppositions", "opposes")
#: Text fields stored as NULL when the model left them empty.
OPTIONAL_FIELDS = frozenset({"citation", "subject", "direction", "target"})
#: The effect a claim states. Kept only when all three are given: a subject
#: with no direction names a topic, not an effect.
EFFECT_FIELDS = ("subject", "direction", "target")


def argument_id(item_id: str) -> str:
    """One argument per item, so its id is derived from the item's."""
    return hashlib.sha256(f"argument:{item_id}".encode()).hexdigest()


def argument_row(item: dict, validate: Callable[[dict], None]) -> dict:
    """The row one saved item projects to, validated.

    Raises one of :data:`~phases_v2.projection.probabilistic.REJECTED` when the item cannot be projected; such an
    item is never recorded in the ledger, so it stays outstanding.
    """
    payload = json.loads(item["text"])
    if not isinstance(payload, dict):
        raise ValueError("Argument is not an object")
    unknown = sorted(set(payload) - set(TEXT_FIELDS) - set(LIST_FIELDS))
    if unknown:
        raise ValueError(f"Unexpected field(s) {', '.join(unknown)}")
    row = {key: item[key] for key in SOURCE_FIELDS}
    row["argument_id"] = argument_id(item["item_id"])
    for key in TEXT_FIELDS:
        value = payload.get(key)
        row[key] = None if key in OPTIONAL_FIELDS and value == "" else value
    if not all(row[key] for key in EFFECT_FIELDS):
        row.update(dict.fromkeys(EFFECT_FIELDS))
    for key in LIST_FIELDS:
        value = payload.get(key, [])
        if not isinstance(value, list):
            raise ValueError(f"{key} is not a list")
        row[key] = value
    validate(row)
    return row


def project_arguments(
    reader: RowStore,
    writer: RowStore,
    validate: Callable[[dict], None],
    *,
    batch_size: int = 500,
    dry_run: bool = False,
    paper_ids: list[str] | None = None,
) -> BackfillReport:
    """Read one pinned snapshot; commit rows before recording their item IDs."""
    return project_items(
        reader,
        writer,
        target=TARGET,
        output_key=OUTPUT_KEY,
        dataset="arguments",
        rows_for=lambda item: [argument_row(item, validate)],
        batch_size=batch_size,
        dry_run=dry_run,
        paper_ids=paper_ids,
    )

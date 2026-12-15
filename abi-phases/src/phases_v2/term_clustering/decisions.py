"""The rules of an expert decision on a cluster, without a store.

An expert says whether a cluster must become an ontology term: a term, not a
term, the same term as another cluster (merge), or unsure. A label, a
definition and a comment go with it. Each save adds a decision; the latest
one of each expert on a cluster is the current one.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable
from datetime import datetime
from typing import Any

from phases_v2.term_clustering.interfaces import (
    DECISIONS,
    MERGE,
    Decision,
    InvalidDecision,
)

#: The fields a decision takes. Anything else is refused, so the expert or
#: the time is never taken from the body.
FIELDS = ("decision", "merge_into", "label", "definition", "comment")
#: The longest text each field takes, in characters.
MAX_LENGTH = {"label": 200, "definition": 4000, "comment": 4000}
#: Control characters other than tab, line feed and carriage return.
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def make_decision(
    values: Any,
    *,
    decision_id: str,
    run_id: str,
    node: str,
    user_id: str,
    decided_at: datetime,
    nodes: Collection[str],
) -> Decision:
    """A decision from the expert's form, checked.

    ``nodes`` are the half clusters of the run: a merge goes into one of
    them, never into ``node`` itself. Raises :class:`InvalidDecision`.
    """
    if not isinstance(values, dict):
        raise InvalidDecision("Send the decision as a JSON object.")
    unknown = sorted(set(values) - set(FIELDS))
    if unknown:
        raise InvalidDecision(
            f"Unknown field(s): {', '.join(unknown)}. A decision takes "
            f"{', '.join(FIELDS)}."
        )
    decision = _text(values, "decision", 20)
    if decision not in DECISIONS:
        raise InvalidDecision(f"decision is one of: {', '.join(DECISIONS)}.")
    merge_into = _text(values, "merge_into", 200) or None
    if decision == MERGE:
        if not merge_into:
            raise InvalidDecision("Choose the cluster to merge this cluster into.")
        if merge_into == node:
            raise InvalidDecision("A cluster cannot merge into itself.")
        if merge_into not in nodes:
            raise InvalidDecision(f"{merge_into} is not a cluster of this run.")
    elif merge_into:
        raise InvalidDecision("merge_into goes only with the decision merge.")
    label = " ".join(_text(values, "label", MAX_LENGTH["label"]).split())
    return Decision(
        decision_id=decision_id,
        run_id=run_id,
        node=node,
        user_id=user_id,
        decided_at=decided_at,
        decision=decision,
        merge_into=merge_into,
        label=label,
        definition=_text(values, "definition", MAX_LENGTH["definition"]),
        comment=_text(values, "comment", MAX_LENGTH["comment"]),
    )


def latest_per_user(decisions: Iterable[Decision]) -> list[Decision]:
    """The current decisions: the latest of each expert on each cluster,
    newest first. Of two decisions at the same time, the larger id wins, as
    in the dataset."""
    latest: dict[tuple[str, str, str], Decision] = {}
    for d in decisions:
        key = (d.run_id, d.node, d.user_id)
        kept = latest.get(key)
        if kept is None or (d.decided_at, d.decision_id) > (
            kept.decided_at,
            kept.decision_id,
        ):
            latest[key] = d
    return newest_first(latest.values())


def newest_first(decisions: Iterable[Decision]) -> list[Decision]:
    return sorted(decisions, key=lambda d: (d.decided_at, d.decision_id), reverse=True)


def _text(values: dict[str, Any], name: str, limit: int) -> str:
    value = values.get(name)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise InvalidDecision(f"{name} must be text.")
    value = _CONTROL.sub("", value).strip()
    if len(value) > limit:
        raise InvalidDecision(
            f"{name} has {len(value)} characters; it takes {limit} at most."
        )
    return value

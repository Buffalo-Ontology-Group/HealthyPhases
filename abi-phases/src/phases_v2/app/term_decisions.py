"""Expert decisions on the clusters of a term clustering run, for Terms.

The rules are in :mod:`phases_v2.term_clustering.decisions`. Here the app
checks that the run and the cluster exist, names the signed-in member as the
expert, and shapes the answers: the decisions of one cluster, the summary of
each cluster for the table, and the rows of the CSV export.

Who may decide: any signed-in member, on any half cluster of any run. The
expert is always the caller, never a field of the request. The ABI API key is
no person, so it records no decision. Decisions are not sent to OntoChimp.
"""

from __future__ import annotations

import uuid
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from phases_v2.app.pipeline_management import ManagementUnavailable
from phases_v2.app.term_clusters import TermClusters, TermRunNotFound, node_order
from phases_v2.ownership import NOBODY, Actor, NotAllowed
from phases_v2.term_clustering.decisions import make_decision
from phases_v2.term_clustering.interfaces import Decision, DecisionStore

#: The summary of a cluster whose experts do not all agree.
MIXED = "mixed"
#: The most decisions a cluster's history shows, newest first.
HISTORY_LIMIT = 100
#: The columns of the CSV export, in order.
CSV_COLUMNS = (
    "run_id",
    "cluster",
    "handle",
    "keywords",
    "central_members",
    "decision",
    "merge_into",
    "label",
    "definition",
    "comment",
    "user",
    "decided_at",
)


class TermDecisions:
    def __init__(
        self,
        store: DecisionStore | None,
        terms: TermClusters,
        users: Any = None,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        new_id: Callable[[], str] = lambda: uuid.uuid4().hex,
        history_limit: int = HISTORY_LIMIT,
    ):
        """``users`` names the experts (``AppUsers``); without it, names are
        left out. ``history_limit`` is the most decisions a history shows."""
        self._store = store
        self._terms = terms
        self._users = users
        self._clock = clock
        self._new_id = new_id
        self._history_limit = history_limit

    def save(
        self, run_id: str, node: str, values: Any, actor: Actor = NOBODY
    ) -> dict[str, Any]:
        """Record the caller's decision on a cluster; earlier ones stay.

        Raises :class:`TermRunNotFound` for an unknown run or cluster,
        :class:`~phases_v2.term_clustering.interfaces.InvalidDecision` for a
        value to correct and :class:`NotAllowed` for a caller who is no
        signed-in member."""
        if not actor.user_id:
            raise NotAllowed(
                "A decision belongs to a person: sign in to Nexus as a member "
                "to record one."
            )
        store = self._ready()
        nodes = self._terms.half_nodes(run_id)
        if node not in nodes:
            raise TermRunNotFound("That cluster is not in this run.")
        decision = make_decision(
            values,
            decision_id=self._new_id(),
            run_id=run_id,
            node=node,
            user_id=actor.user_id,
            decided_at=self._clock(),
            nodes=nodes,
        )
        store.add(decision)
        return self.cluster(run_id, node, actor) | {
            "saved": self._json(decision, actor, self._people(), nodes)
        }

    def cluster(self, run_id: str, node: str, actor: Actor = NOBODY) -> dict[str, Any]:
        """The current decision of each expert on a cluster, the caller's own,
        and the history, newest first. The history keeps the latest
        ``history_limit`` decisions; ``history_more`` tells that there are
        earlier ones."""
        store = self._ready()
        nodes = self._terms.half_nodes(run_id)
        if node not in nodes:
            raise TermRunNotFound("That cluster is not in this run.")
        people = self._people()
        current = [
            self._json(d, actor, people, nodes) for d in store.current(run_id, node)
        ]
        # One more than shown tells whether there are earlier decisions.
        history = store.history(run_id, node, self._history_limit + 1)
        return {
            "run_id": run_id,
            "node": node,
            "current": current,
            "yours": next((d for d in current if d["decided_by_you"]), None),
            "summary": _summary(current),
            "history": [
                self._json(d, actor, people, nodes)
                for d in history[: self._history_limit]
            ],
            "history_more": len(history) > self._history_limit,
        }

    def run(self, run_id: str, actor: Actor = NOBODY) -> dict[str, Any]:
        """The current decisions of a run, and for each cluster with one: the
        count of each value, the summary (a value, or ``mixed``) and the
        caller's own value."""
        store = self._ready()
        nodes = self._terms.half_nodes(run_id)
        people = self._people()
        current = [self._json(d, actor, people, nodes) for d in store.current(run_id)]
        by_node: dict[str, list[dict[str, Any]]] = {}
        for d in current:
            by_node.setdefault(d["node"], []).append(d)
        return {
            "run_id": run_id,
            "decisions": current,
            "clusters": {
                node: {
                    "counts": dict(Counter(d["decision"] for d in found)),
                    "summary": _summary(found),
                    "merge_into": sorted(
                        {d["merge_into"] for d in found if d["merge_into"]},
                        key=node_order,
                    ),
                    "yours": next(
                        (d["decision"] for d in found if d["decided_by_you"]), None
                    ),
                }
                for node, found in by_node.items()
            },
        }

    def export_rows(self, run_id: str) -> list[dict[str, Any]]:
        """One row per current decision, by cluster number, then expert: the
        cluster's keywords and central members with the decision."""
        store = self._ready()
        clusters = {c["node"]: c for c in self._terms.clusters(run_id)["clusters"]}
        current = store.current(run_id)
        central = self._terms.member_texts(
            run_id,
            sorted(
                {
                    m
                    for d in current
                    for m in clusters.get(d.node, {}).get("central_members", [])
                }
            ),
        )
        people = self._people()

        def row(d: Decision) -> dict[str, Any]:
            cluster = clusters.get(d.node, {})
            return {
                "run_id": d.run_id,
                "cluster": d.node,
                "handle": cluster.get("handle", ""),
                "keywords": "; ".join(cluster.get("keywords", [])),
                "central_members": " | ".join(
                    central.get(m, m) for m in cluster.get("central_members", [])
                ),
                "decision": d.decision,
                "merge_into": d.merge_into or "",
                "label": d.label,
                "definition": d.definition,
                "comment": d.comment,
                "user": people.get(d.user_id) or d.user_id,
                "decided_at": d.decided_at.isoformat(),
            }

        rows = [row(d) for d in current]
        rows.sort(key=lambda r: (node_order(r["cluster"]), r["user"].lower()))
        return rows

    # -- helpers -----------------------------------------------------------

    def _ready(self) -> DecisionStore:
        if self._store is None:
            raise ManagementUnavailable(
                "Decisions on term clusters cannot be kept on this deployment."
            )
        return self._store

    def _people(self) -> dict[str, str]:
        return self._users.names() if self._users is not None else {}

    @staticmethod
    def _json(
        d: Decision,
        actor: Actor,
        people: dict[str, str],
        nodes: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        target = nodes.get(d.merge_into or "", {})
        return {
            "decision_id": d.decision_id,
            "run_id": d.run_id,
            "node": d.node,
            "decision": d.decision,
            "merge_into": d.merge_into,
            "merge_into_handle": target.get("handle") if d.merge_into else None,
            "label": d.label,
            "definition": d.definition,
            "comment": d.comment,
            "decided_at": d.decided_at.isoformat(),
            "decided_by_name": people.get(d.user_id) or None,
            "decided_by_you": bool(actor.user_id) and d.user_id == actor.user_id,
        }


def _summary(current: list[dict[str, Any]]) -> str | None:
    """The value all experts chose, ``mixed`` when they differ, or None."""
    values = {d["decision"] for d in current}
    if not values:
        return None
    return values.pop() if len(values) == 1 else MIXED

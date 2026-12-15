"""Run the term clustering of one collection by hand.

On the deployment, from ``abi-phases/``::

    uv run abi run script src/phases_v2/term_clustering/run.py -- \\
        --collection ID [--min-cluster-size N] [--snapshot N] \\
        [--model MODEL] [--prompt-id ID] [--chunker ID] [--max-cost USD] \\
        [--estimate | --sweep N [N ...]] [--json]

``--estimate`` prints what the run would read and cost, and writes nothing.
``--sweep`` embeds what is missing and prints the clusters at each
``min_cluster_size``, to choose one; it writes no result. Without either, the
run embeds, clusters and writes its datasets; with the same inputs a second
time it writes nothing.

Exit codes: 0 done, 2 a bad flag or a collection that cannot be read, 3 the
estimate is above ``--max-cost`` (nothing was embedded), 4 a run with the
same inputs is still running. Any other error is raised, with its traceback.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from typing import Any, TextIO

from phases_v2.term_clustering.interfaces import (
    DEFAULT_MAX_COST_USD,
    CostAboveLimit,
    RunInProgress,
    SelectionError,
)


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="term_clustering",
        description="Cluster the halves of a collection's conditional statements.",
    )
    parser.add_argument("--collection", required=True, help="collection id")
    parser.add_argument("--min-cluster-size", type=int, default=None)
    parser.add_argument(
        "--snapshot", type=int, default=None, help="DuckLake snapshot (default: now)"
    )
    parser.add_argument(
        "--model", default=None, help="model id (default: the default model)"
    )
    parser.add_argument(
        "--prompt-id", default=None, help="prompt version (default: the current one)"
    )
    parser.add_argument(
        "--chunker", default=None, help="chunker id (default: the declared one)"
    )
    parser.add_argument(
        "--max-cost",
        type=float,
        default=DEFAULT_MAX_COST_USD,
        help="USD; stop before embedding above this",
    )
    parser.add_argument("--requested-by", default=None)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--estimate", action="store_true", help="print the plan; write nothing"
    )
    mode.add_argument("--sweep", type=int, nargs="+", default=None, metavar="N")
    parser.add_argument("--json", action="store_true", help="print JSON")
    # `abi run script path -- --flag` may hand the separator on.
    return parser.parse_args([a for a in argv if a != "--"])


def main(
    argv: list[str],
    *,
    engine: Any,
    configuration: Any = None,
    factory: Any = None,
    out: TextIO = sys.stdout,
    err: TextIO = sys.stderr,
) -> int:
    if factory is None:
        from phases_v2.term_clustering import factory
    args = parse(argv)

    def log(message: str) -> None:
        print(message, file=err, flush=True)

    try:
        inputs = factory.run_inputs(
            args.collection,
            model_id=args.model,
            prompt_id=args.prompt_id,
            min_cluster_size=args.min_cluster_size,
            snapshot=args.snapshot,
            max_cost_usd=args.max_cost,
            requested_by=args.requested_by,
            chunker_id=args.chunker,
        )
    except (ValueError, LookupError) as refused:
        # Only the flags are checked here; errors of the run itself are not
        # usage errors and keep their traceback.
        print(f"term_clustering: {refused}", file=err)
        return 2
    try:
        if args.estimate:
            result: dict[str, Any] = {"plan": asdict(factory.plan(engine, inputs))}
        elif args.sweep:
            plan, rows = factory.sweep(
                engine, inputs, args.sweep, log=log, configuration=configuration
            )
            result = {"plan": asdict(plan), "sweep": rows}
        else:
            report = factory.run(engine, inputs, log=log, configuration=configuration)
            result = asdict(report)
    except SelectionError as refused:
        print(f"term_clustering: {refused}", file=err)
        return 2
    except CostAboveLimit as above:
        print(f"term_clustering: {above}", file=err)
        return 3
    except RunInProgress as running:
        print(f"term_clustering: {running}", file=err)
        return 4
    if args.json:
        print(json.dumps(result, indent=2, default=str), file=out)
    else:
        print(_text(result), file=out)
    out.flush()
    return 0


def _text(result: dict[str, Any]) -> str:
    plan = result.get("plan") or {}
    estimate = plan.get("estimate") or {}
    lines = [
        f"run {plan.get('run_id')} at snapshot {plan.get('snapshot')}",
        f"collection papers {plan.get('collection_papers')}, ingested "
        f"{plan.get('ingested_papers')}, with statements {plan.get('papers')}",
        f"statements {plan.get('statements')} ({plan.get('unparsed')} not in the "
        f"form), chunks {plan.get('chunks')}, halves {plan.get('halves')}",
        f"to embed {estimate.get('to_embed')} halves, {estimate.get('tokens')} "
        f"tokens, USD {estimate.get('usd')} (limit {estimate.get('max_usd')})",
        f"a run with these inputs: {plan.get('existing_status') or 'none'}",
    ]
    for row in result.get("sweep") or []:
        lines.append(json.dumps(row))
    if "status" in result:
        lines.append(
            f"status {result['status']}; written: {result['written']}; "
            f"embedded {result['embedded']}"
        )
        lines.append(json.dumps(result.get("counts") or {}, indent=2, default=str))
    return "\n".join(lines)


if __name__ == "__main__":
    from phases_v2 import ABIModule

    module = ABIModule.get_instance()
    sys.exit(
        main(sys.argv[1:], engine=module.engine, configuration=module.configuration)
    )

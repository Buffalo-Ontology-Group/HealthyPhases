"""Judge the candidate claim pairs with the pair prompt, for one model.

Run from the ABI project directory:

    uv run abi run script src/phases_v2/disagreements/judge_claim_pairs.py -- \\
        --model openai/gpt-4.1-mini --estimate
    uv run abi run script src/phases_v2/disagreements/judge_claim_pairs.py -- \\
        --model openai/gpt-4.1-mini --dry-run
    uv run abi run script src/phases_v2/disagreements/judge_claim_pairs.py -- \\
        --model openai/gpt-4.1-mini --max-usd 10

The pairs judged are the candidate pairs of claims of ``--model``: the
judging model is the model of the claims. A model with no claims in
``claim_pairs`` has no pairs to judge, and the run says so.

``--estimate`` prints the estimate (calls, tokens, USD) and stops;
``--dry-run`` also writes nothing and makes no call. A run stops before any
call when the estimate is above ``--max-usd``. While it runs, it starts a
pair only while the real cost and one call for each pair in flight stay
within the cap; the answers a pair asks for again can pass it by at most a
few calls per worker. ``--limit N`` judges at most N pairs, for a first try.
The model must be a declared model with a price. The report is one JSON line
on stdout.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from phases_v2.disagreements.judgement import DEFAULT_MAX_USD, DEFAULT_WORKERS


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="judge_claim_pairs",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        required=True,
        help="a declared model id: it judges the pairs of its own claims",
    )
    parser.add_argument(
        "--rule", dest="rule_id", help="candidate rule id (default: the current rule)"
    )
    parser.add_argument("--max-usd", type=float, default=DEFAULT_MAX_USD)
    parser.add_argument("--limit", type=int, help="judge at most this many pairs")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--paper", action="append", dest="paper_ids", metavar="PAPER_ID")
    scope.add_argument("--collection", dest="collection_id")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--estimate", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str]) -> None:
    args = parse(argv)
    from phases_v2 import ABIModule
    from phases_v2.disagreements.judgement_factory import judge

    module = ABIModule.get_instance()
    report = judge(
        module.engine,
        configuration=module.configuration,
        model_id=args.model,
        rule_id=args.rule_id,
        max_usd=args.max_usd,
        paper_ids=args.paper_ids,
        collection_id=args.collection_id,
        limit=args.limit,
        dry_run=args.dry_run,
        estimate_only=args.estimate,
        workers=args.workers,
        log=lambda message: print(message, file=sys.stderr, flush=True),
    )
    print(json.dumps(asdict(report), default=str), flush=True)


if __name__ == "__main__":
    # `abi run script` passes the script's own arguments after "--".
    argv = sys.argv[1:]
    main(argv[argv.index("--") + 1 :] if "--" in argv else argv)

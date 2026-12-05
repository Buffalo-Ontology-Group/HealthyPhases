"""Make claims, embed their ends and find candidate pairs, for one model.

The claims come from the relations, the pass-1 arguments and the conditional
statements of the model (``--sources``, all three by default).

Run from the ABI project directory:

    uv run abi run script src/phases_v2/disagreements/find_claim_pairs.py -- \\
        --model openai/gpt-4.1-mini --estimate
    uv run abi run script src/phases_v2/disagreements/find_claim_pairs.py -- \\
        --model openai/gpt-4.1-mini --dry-run
    uv run abi run script src/phases_v2/disagreements/find_claim_pairs.py -- \\
        --model openai/gpt-4.1-mini

``--estimate`` prints the embedding estimate and stops; ``--dry-run`` writes
nothing and makes no call; ``--ends-only`` makes the claims and embeds the
ends, then stops, so that dry runs can compare thresholds before any pair is
written. A run stops before any call when the estimate is
above ``--max-usd``. The report is one JSON line on stdout.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from phases_v2.disagreements.domain import (
    DEFAULT_K,
    DEFAULT_MAX_USD,
    DEFAULT_THRESHOLD,
)
from phases_v2.disagreements.interfaces import SOURCES


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="find_claim_pairs",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", required=True, help="a declared model id")
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--subject-threshold", type=float, help="default: --threshold")
    parser.add_argument("--target-threshold", type=float, help="default: --threshold")
    parser.add_argument(
        "--statement-threshold",
        type=float,
        help="between two one-end statements; default: --threshold",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=SOURCES,
        default=list(SOURCES),
        help="the claims to pair (default: all)",
    )
    parser.add_argument("--max-usd", type=float, default=DEFAULT_MAX_USD)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--paper", action="append", dest="paper_ids", metavar="PAPER_ID")
    scope.add_argument("--collection", dest="collection_id")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--estimate", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument(
        "--ends-only",
        action="store_true",
        help="make claims and embed ends, then stop before finding pairs",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> None:
    args = parse(argv)
    from phases_v2 import ABIModule
    from phases_v2.disagreements.factory import find_pairs

    module = ABIModule.get_instance()
    report = find_pairs(
        module.engine,
        configuration=module.configuration,
        model_id=args.model,
        k=args.k,
        subject_threshold=(
            args.threshold if args.subject_threshold is None else args.subject_threshold
        ),
        target_threshold=(
            args.threshold if args.target_threshold is None else args.target_threshold
        ),
        statement_threshold=(
            args.threshold
            if args.statement_threshold is None
            else args.statement_threshold
        ),
        sources=tuple(args.sources),
        max_usd=args.max_usd,
        paper_ids=args.paper_ids,
        collection_id=args.collection_id,
        dry_run=args.dry_run,
        estimate_only=args.estimate,
        ends_only=args.ends_only,
        log=lambda message: print(message, file=sys.stderr, flush=True),
    )
    print(json.dumps(asdict(report), default=str), flush=True)


if __name__ == "__main__":
    # `abi run script` passes the script's own arguments after "--".
    argv = sys.argv[1:]
    main(argv[argv.index("--") + 1 :] if "--" in argv else argv)

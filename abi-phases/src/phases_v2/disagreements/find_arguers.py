"""Who argues each claim of one model: the paper's authors, or the cited work.

Run from the ABI project directory:

    uv run abi run script src/phases_v2/disagreements/find_arguers.py -- \\
        --model openai/gpt-4.1-mini --dry-run
    uv run abi run script src/phases_v2/disagreements/find_arguers.py -- \\
        --model openai/gpt-4.1-mini

It makes no call: it reads the claims, the pair judgements, the PubMed and
OpenAlex records and the cited works (``openalex_cited_works.py`` fetches
them), and writes the ``arguers`` rows that changed. ``--dry-run`` writes
nothing. The report (coverage: claims with names, cited claims resolved,
unresolved claims by reason) is one JSON line on stdout.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="find_arguers",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", required=True, help="a declared model id")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str]) -> None:
    args = parse(argv)
    from phases_v2 import ABIModule
    from phases_v2.disagreements.factory import arguers

    module = ABIModule.get_instance()
    report = arguers(
        module.engine,
        model_id=args.model,
        dry_run=args.dry_run,
        log=lambda message: print(message, file=sys.stderr, flush=True),
    )
    print(json.dumps(asdict(report), default=str), flush=True)


if __name__ == "__main__":
    # `abi run script` passes the script's own arguments after "--".
    argv = sys.argv[1:]
    main(argv[argv.index("--") + 1 :] if "--" in argv else argv)

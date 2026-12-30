"""The ARGO graph: claims, arguments, arguers and links, then the blueprint
rules (see ``projection/argo.py``).

Run from the ABI project directory:

    uv run abi run script src/phases_v2/projection/argo_project.py -- --dry-run
    uv run abi run script src/phases_v2/projection/argo_project.py

It makes no model call. It reads the datasets at one snapshot, writes the
claims not yet in the ``arguments`` graph, brings the arguers and the links up
to date, and rebuilds ``arguments-inferred``. ``--dry-run`` writes nothing
and says what a run would write. The report is one JSON line on stdout, with
the triple count of each graph and the paper-level links (``--paper`` keeps
those of the papers whose id starts with one of the given prefixes).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="argo_project",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--paper",
        action="append",
        default=[],
        help="a paper id prefix whose paper-level links to report (repeatable)",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> None:
    args = parse(argv)
    from phases_v2 import ABIModule
    from phases_v2.ontologies import vocabulary as v
    from phases_v2.projection.adapters.secondary.TripleStoreSink import (
        TripleStoreSink,
    )
    from phases_v2.projection.factory import argo_paper_links, project_to_argo

    engine = ABIModule.get_instance().engine
    store = TripleStoreSink(engine.services.triple_store)
    report = project_to_argo(
        engine,
        store=store,
        dry_run=args.dry_run,
        log=lambda message: print(message, file=sys.stderr, flush=True),
    )
    links = argo_paper_links(engine, store=store)
    if args.paper:
        links = [
            link
            for link in links
            if any(
                link[side].startswith(prefix)
                for prefix in args.paper
                for side in ("paper_a", "paper_b")
            )
        ]
    print(
        json.dumps(
            {
                **asdict(report),
                "triples": {
                    str(graph): store.count(str(graph))
                    for graph in (v.ARGUMENTS_GRAPH, v.ARGUMENTS_INFERRED_GRAPH)
                },
                "paper_links": links,
            },
            default=str,
        ),
        flush=True,
    )


if __name__ == "__main__":
    # `abi run script` passes the script's own arguments after "--".
    argv = sys.argv[1:]
    main(argv[argv.index("--") + 1 :] if "--" in argv else argv)

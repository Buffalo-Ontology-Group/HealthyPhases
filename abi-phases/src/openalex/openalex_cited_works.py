"""Fetch the works that enriched papers cite into ``openalex.works``.

Run from the ABI project directory:

    uv run abi run script src/openalex/openalex_cited_works.py -- --dry-run
    uv run abi run script src/openalex/openalex_cited_works.py -- \\
        --query-id 0144c4b9-1e28-432c-af95-7ff51fdeb829 --with-pdf \\
        [--max-requests 300] [--retry-missing]

With no ``--query-id`` and no ``--pmid``, every enriched paper is in scope.
``--with-pdf`` keeps the query's members that have a ready PDF. The estimate
(ids to fetch, calls) goes to stderr first; above ``--max-requests`` calls the
run stops before any call. The report is one JSON line on stdout; the exit
code is 1 when the run stopped early (allowance used up, OpenAlex unavailable).
"""

import argparse
import json
import sys
from dataclasses import asdict


def parse(argv):
    parser = argparse.ArgumentParser(
        prog="openalex_cited_works",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--query-id", help="a saved PubMed query")
    scope.add_argument("--pmid", action="append", dest="pmids", metavar="PMID")
    parser.add_argument(
        "--with-pdf",
        action="store_true",
        help="with --query-id: only the members that have a ready PDF",
    )
    parser.add_argument("--max-requests", type=int, default=300)
    parser.add_argument("--retry-missing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.with_pdf and not args.query_id:
        parser.error("--with-pdf needs --query-id")
    return args


def main(argv):
    args = parse(argv)
    from openalex import ABIModule
    from openalex.application.openalex_cited_works import fetch_cited_works
    from openalex.domain.openalex_errors import (
        EnrichmentNotFound,
        RequestBudgetExceeded,
    )
    from openalex.openalex_factory import cited_works_parts

    module = ABIModule.get_instance()
    store, catalog, source = cited_works_parts(module.engine, module.configuration)
    pmids = args.pmids
    if args.query_id:
        try:
            pmids = catalog.members(args.query_id, with_pdf=args.with_pdf)
        except EnrichmentNotFound as exc:
            print(f"Unknown PubMed query or no PubMed dataset: {exc}", file=sys.stderr)
            sys.exit(1)
    try:
        report = fetch_cited_works(
            store,
            source,
            max_requests=args.max_requests,
            pmids=pmids,
            retry_missing=args.retry_missing,
            dry_run=args.dry_run,
            log=lambda message: print(message, file=sys.stderr, flush=True),
        )
    except RequestBudgetExceeded as exc:
        print(f"Stopped before any call: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
    print(json.dumps(asdict(report)), flush=True)
    if report.stopped:
        sys.exit(1)


if __name__ == "__main__":
    # `abi run script` passes the script's own arguments after "--".
    argv = sys.argv[1:]
    main(argv[argv.index("--") + 1 :] if "--" in argv else argv)

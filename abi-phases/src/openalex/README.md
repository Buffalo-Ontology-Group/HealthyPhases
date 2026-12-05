# OpenAlex enrichment

Adds citation and research metadata to records saved by PubMed. Created with `abi new module openalex src`; enabled in the project configurations. This module calls no model.

## Use it

1. Search or ingest papers in **HealthyPhases → Library**. Enrichment operates on saved records; use full ingestion first if you want records beyond a search preview.
2. Choose a saved search and click **Enrich with OpenAlex**, or open **Library → Enrichment**.
3. Queue enrichment. Every record in the saved query at submission is included, even without a PDF. There is no total-paper cap; the worker processes batches of 25 by default.
4. Follow progress under **Library → Enrichment**. In **Library → Papers**, use **All discovered records** to include papers without PDFs. Filter by OpenAlex status, minimum citations, topic or institution; click a paper's OpenAlex button for details.

Metadata includes OpenAlex ID, DOI/PMID, citation count, authors and institutional affiliations, topics, references, related works, locations and open-access information. Open-access links are source-reported links, not proof that a downloadable PDF is available. This module does not download those links or run the Phase v2 pipeline.

## Matching and refresh

Exact PMID and normalized DOI lookups must agree. Conflicting or unconfirmed identifiers produce an `ambiguous` outcome; no fuzzy title matching occurs. `no_match` means no exact lookup succeeded. A request with ambiguous records completes as `partial`; it does not attach uncertain metadata.

Results are reused for seven days when the input DOI is unchanged. Select **Refresh recent matches too** to bypass that cache. New query members require another request. Citation counts describe the recorded retrieval time. A failed refresh retains the last successful work link and metadata, while marking its latest check as failed.

## Configuration

```yaml
- module: openalex
  enabled: true
  config:
    api_key_secret_name: OPENALEX_API_KEY
    batch_size: 25
    request_budget: 10000
    cache_days: 7
    request_interval_seconds: 1.0
```

Set `OPENALEX_API_KEY` in the existing SecretService environment for authenticated API access. Missing credentials do not block module startup. The server uses an Authorization header; the browser never receives the key. Anonymous lookups are supported when allowed by OpenAlex's current quota policy. Authentication/quota errors interrupt the request with an actionable message.

The HTTP allowance counts every attempt, including retries and redirects. Reaching it pauses the request as `failed`; **Resume** grants another allowance without resetting completed papers. It is a configurable cost/request bound, not a paper limit or estimate of OpenAlex credits. Per-process requests are spaced by one second, with a 30-second timeout, three attempts, exponential retry delay and a 30-second maximum Retry-After delay. For multiple independent worker deployments sharing a key, coordinate the shared quota externally.

## Dataset contracts

All tables use the existing DatasetService catalog, namespace `openalex`. Shapes and validation are defined in `contracts/openalex_enrichment.proto` with Protovalidate. Public rows carry `contract_version = 1`.

| Dataset | Key | Contents |
| --- | --- | --- |
| `works` | `work_id` | Latest normalized source metadata, source update and retrieval timestamps |
| `paper_enrichments` | `pmid` | Exact-match outcome, input DOI, work link, citation/topic/institution projection and check timestamps |
| `run_requests` | `request_id` | Private queue, source snapshot, request budget and progress |
| `request_results` | `request_id`, `pmid` | Private completed-paper checkpoints |
| `missing_works` | `work_id` | Cited works that a batch call asked for and OpenAlex did not return |

PubMed reads the optional `paper_enrichments` projection via DatasetService, filtered to contract version 1. Phase v2's arguers stage reads `paper_enrichments` and `works` (authorships, references) the same way. OpenAlex reads only `pubmed.queries`, `pubmed.query_papers`, `pubmed.papers` and, to keep the members with a PDF, `pubmed.artifacts`; neither module imports the other's application code. The existing shared catalog is the integration boundary. PubMed records and artifact locations are never overwritten. No new persistence service or cross-domain RPC is introduced.

## Dagster and recovery

The `openalex_enrichment_sensor` polls every 30 seconds and submits one pending generation to `openalex_enrich`. Each run processes one batch, checkpoints each paper, and queues the next generation. All worker writes verify the request's current generation/run ownership using DatasetService catalog snapshot tokens. Failure/cancellation sensors mark interrupted generations resumable; late events from old generations cannot reset progress.

A request pins the PubMed catalog snapshot captured at submission and pages its members by PMID. Keep that snapshot until the request completes; expiring it prevents continuation. Completed per-paper outcomes allow recovery if the worker stops after publishing metadata but before advancing its cursor. The source API itself is live, so a large request does not represent a single OpenAlex point-in-time snapshot.

The daemon and worker must share the same configured catalog. Enabling the sensor alone does not create requests. Phase v2 scheduling, graph/vector updates, automatic enrichment of new PubMed arrivals, and fuzzy/manual identity resolution are outside this version.

## Cited works

An enriched paper's work lists the OpenAlex ids of the works it cites (`referenced_work_ids`). Phase v2 matches an author-year citation ("Smith et al., 2010") against them (see the arguers section of `phases_v2/README.md`), so these works must be in `works`. `application/openalex_cited_works.py` fetches them:

- It reads the referenced ids of the papers in scope that have a work (every one, the PMIDs given, or a saved query's members, with `--with-pdf` only those with a ready PDF), and leaves out the ids already in `works` and in `missing_works`. A paper has a work when its enrichment is `enriched`, or `failed` with a `work_id` (a failed refresh keeps the last matched work): the arguers stage of `phases_v2` reads the same rows. An unknown `--query-id`, or no PubMed dataset, stops the script with a message and exit code 1.
- It asks for 50 ids a call (`GET /works?filter=openalex:W1|W2|...`), with the source's rate limit, retries, timeout, redirect checks and credentials, as the enrichment does. An id that OpenAlex does not return (merged, deleted or never indexed) goes to `missing_works`; `--retry-missing` asks for those again. A 404 for the whole list is a wrong request, not 50 missing works: the run stops and records none of them.
- Before any call it prints its estimate (ids to fetch, calls) and stops when the calls are above `--max-requests` (default 300). Every HTTP attempt, retries and redirects included, counts against that allowance; when it is used up, or OpenAlex fails, the run writes what it fetched and stops with exit code 1. The next run goes on from there. Any other error also writes what was fetched before it, then stops the script.
- It writes every 500 ids: the works first, then the missing ids. A re-run on the same data makes no call and writes no row.

```sh
uv run abi run script src/openalex/openalex_cited_works.py -- \
    --query-id <uuid> --with-pdf --dry-run          # the estimate; no call
uv run abi run script src/openalex/openalex_cited_works.py -- \
    --query-id <uuid> --with-pdf [--max-requests 300] [--retry-missing]
```

OpenAlex charges each call against a daily allowance (in 2026-12: USD 0.0001 a call; USD 1 a day with a key, about 10,000 calls; USD 0.10 a day for all callers of one address without a key). The response headers `X-RateLimit-Remaining` and `X-RateLimit-Remaining-USD` show what is left. A 429 at the end of the allowance is retried 3 times, then the run stops.

## API and development

- `GET /openalex/api/status`, `/queries`, `/requests`, `/papers/{pmid}`
- `POST /openalex/api/requests` with `{ "query_id": "<uuid>", "force_refresh": false }`
- `POST /openalex/api/requests/{request_id}/resume`

Mutations use the existing ABI/Nexus bearer authentication. Reads follow the existing research-library API policy; this change introduces no new inter-domain authentication scheme.

Run `make test-openalex`, `make lint`, and `make build`. `make proto` regenerates checked-in descriptors using the repository's existing imported validation descriptor. Tests use synthetic HTTP responses and temporary DuckLake catalogs; they do not consume live API quota. Logs report job status and retain Dagster tracebacks; no new metrics/tracing stack is introduced.

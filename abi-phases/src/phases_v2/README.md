# phases_v2 — papers → chunks → extractions

## The question this module answers

> *What is this corpus asserting, and how do I know where each claim came from?*

It reads research papers from object storage, splits them into chunks, runs prompts against each
chunk with a model, and records every claim it extracts alongside the exact chunk, model and
prompt version that produced it.

It runs **alongside [`phases`](../phases/)**, which is not modified and not retired; only its Nexus page
gave way to the HealthyPhases app. The two share a vocabulary (`documents.owl#`) but never a named graph, a vector collection, or a dataset.

## The one idea everything else follows from

**Datasets are the system of record.** The triple store and the vector collections are *projections*
built from them.

That inverts what `phases` does, where the triple store is both the store and the query surface. The
consequence is that the graph and the embeddings can be dropped and rebuilt from the datasets at any
time, and nothing is lost — verified by dropping the graphs, clearing the ledger, re-projecting, and
getting an identical set of triples back.

Three properties fall out of it:

- **Nothing is done twice.** Re-running a finished corpus makes no model calls and writes no rows.
- **Nothing is lost when a prompt changes.** Editing a prompt produces a new version; work done under
  the old text stays attributable to the exact text that produced it.
- **Every claim is traceable** to its chunk, its paper, the model, and the prompt version.

## How identity works

Every id is derived from content, so the same input always produces the same id. That single fact is
what makes each stage idempotent without any coordination between them — one id serves as the dataset
primary key, the local name of the RDF URI, and the Dagster run key. The vector adapter maps
collection + row id to a deterministic UUIDv5 because Qdrant requires integer or UUID point ids.
The original row id remains in vector metadata as `document_id` (alongside `chunk_id` or `item_id`)
and in the projection ledger, so retries and source lookup keep the same identity.

| Id | Derived from |
|---|---|
| `paper_id` | `sha256(file contents)` — the same PDF at two paths is one paper |
| `chunker_id` | name + version + parameters — changing a setting yields a new mechanism |
| `chunk_id` | paper + chunker + position |
| `prompt_id` | prompt name + `sha256(template text)` |
| `extraction_id` | **chunk + model + prompt** — the unit of work |
| `item_id` | extraction + position |

`extraction_id` is the important one. It defines a unit of work as *one chunk, run through one model,
with one prompt version*. Change any of the three and it is new work; change none and there is
nothing to do.

## The stages

```
ingest      object storage → papers          discover recursively, render to text
chunk       papers        → chunks           split; several mechanisms may coexist
extract     chunks        → extractions      one prompt run per chunk, per model
project     datasets      → triple store     phases/v2/* named graphs (ARGO: arguments, arguments-inferred)
project     datasets      → vector store     phases_v2_* collections
```

Each stage is idempotent and resumable. They run in order — Dagster infers concurrency from the
dependency graph, so the stages are explicitly chained; without that it ran them in parallel and
chunking looked for papers before ingestion had finished.

### Two mechanisms prevent duplication, and they are not interchangeable

**Upsert** stops duplicate *rows*: every dataset declares a primary key and every write is an upsert.

**A SQL anti-join** stops duplicate *work*: before extracting, the module asks which chunks have no
succeeded extraction for this model and prompt.

```sql
SELECT c.chunk_id
FROM chunks c
LEFT JOIN extractions e
  ON  e.chunk_id  = c.chunk_id
  AND e.model_id  = :model_id
  AND e.prompt_id = :prompt_id
  AND e.status    = 'succeeded'
WHERE c.chunker_id = :chunker_id
  AND e.extraction_id IS NULL
```

Without the query, an already-extracted chunk would still be sent to the model and would merely
overwrite its own row — having paid for the call. A failed attempt is absent from the join, so it is
retried next run.

## Datasets

Namespace `phases_v2`. Every one is keyed and written only with `mode="upsert"`.

| Dataset | One row per | Key |
|---|---|---|
| `papers` | source document | `paper_id` |
| `chunkers` | chunking mechanism version | `chunker_id` |
| `chunks` | chunk | `chunk_id` |
| `prompts` | prompt version | `prompt_id` |
| `models` | declared model | `model_id` |
| `extractions` | chunk × model × prompt | `extraction_id` |
| `extracted_items` | extracted claim | `item_id` |
| `extraction_runs` | invocation | `run_id` |
| `probabilistic_relations` | relation of a `relations` item | `relation_id` |
| `claims` | claim the pairing reads (source `relation`, `argument` or `conditional`) | `claim_id` |
| `claim_ends` | distinct normalized subject or target text | `end_id` |
| `claim_pairs` | candidate pair: two claims of one model from two papers | `pair_id` |
| `pair_judgements` | claim A + claim B + model + pair prompt: raw and parsed answer | `judgement_id` |
| `claim_links` | judged link that is not `none`, with its ARGO name | `link_id` |
| `arguments` | claim in an item of an `arguments` prompt, with who argues it | `argument_id` |
| `arguers` | who argues a claim: kind, citation, cited work, authors (names, ids, ORCID) | `claim_id` |
| `projections` | key already projected to a target | `target` + `key` |
| `run_requests` | requested run | `request_id` |
| `paper_collections` | collection of papers | `collection_id` |
| `paper_paths` | storage path a paper was read from | `path` |
| `source_manifests` | exact artifacts a manifest-sourced request reads | `request_id` |
| `app_users` | person who used the app, named as Nexus names them | `user_id` |
| `collection_schedules` | schedule of a collection, as the user chose it | `schedule_id` |
| `collection_schedule_states` | where a schedule is in its run cycle, and its last results | `schedule_id` |

`prompts`, `paper_collections` and `pipelines` carry an `owner_id`, and `run_requests` a
`requested_by`: see [Owners](#owners).

`extractions` keeps the model's output twice: `response` is a queryable JSON column, `raw_response`
the verbatim text. The JSON column *rejects* unparseable output — which is exactly the case where
keeping the model's words matters most — so the split is what makes "re-parse later instead of
re-paying" true for failures as well as successes.

## Reverse search

Reverse-search results display the extraction `model_id`. The model filters list models
with extracted items in the dataset, independently of which models are currently configured
for new ingestion. Select several models to include any of them; prompt and model filters
are combined. With no models selected, all models are included.

Both `/phases_v2/api/search/semantic` and `/phases_v2/api/search/keyword` accept repeated
`model` query parameters. `/phases_v2/api/search/models` returns the available model IDs.
Semantic search embeds the query once and retrieves top matches per selected model using
vector metadata filters, then merges them by score. Existing projections already store
`model_id`, so this change does not require re-embedding.

Source-path filters include subfolders, match complete path components, and combine with
model and prompt filters. Both search endpoints accept repeated `path` parameters;
`/phases_v2/api/search/paths` lists folders and parents from papers with extracted items.
Paths combine the paper's `storage_prefix` with the directory of its `storage_key`.
The UI selects folders only, not individual papers. Unknown paths return no results.
Semantic search resolves the selected folders to existing `paper_id` vector metadata,
then combines ranked lookups per paper/model. The query is embedded once per request.
To obtain an exact count with the shared vector port, the adapter expands each ranked
lookup until all matches above the threshold have been read. This also includes points
not yet counted as indexed by Qdrant. Broad semantic queries therefore cost more than
a bounded top-k lookup; there is no silent cap on the reported total or CSV export.

Each result includes `source_path` and the stored `prompt_template` associated with its
`prompt_id`. The prompt viewer shows that historical template, keeping its chunk placeholder,
alongside the separately available source context. It never substitutes the current code template.

The app displays "Showing N of M matches" and loads subsequent batches when the user
scrolls to the bottom (with a manual **Load more** fallback). The batch-size control is
limited to 100; total matches are not. Keyword results use deterministic paper/chunk/item
ordering; native Qdrant semantic pages use exact vector scoring and Qdrant point-ID tie ordering.

`GET /keyword` accepts `limit` and `offset`; `GET /semantic` accepts `k` and `offset`.
Responses include `total` (also exposed as `count`), `page_count`, `has_more`, `next_offset`,
and the dataset `snapshot`. Clients pass that snapshot to later pages and exports to
keep keyword results and provenance consistent if ingestion adds records. Semantic filtering and ranking use the current vector index, which has no snapshot API; indexing
or metadata changes can change semantic totals/order between requests. The snapshot pins
source details, not Qdrant metadata. The existing CLI/top-k methods
remain available for bounded searches.

**Export all matches (CSV)** calls `GET /export?mode=keyword|semantic&q=...` using the
last submitted query, filters, threshold, and dataset snapshot, independently of loaded
pages or unsubmitted form edits. The server reads every matching row, spools large CSVs
to a temporary file, and only begins the download after reads succeed, so a storage
failure cannot masquerade as a successful partial export. New search requests cancel
stale page responses and pending exports. Search request validation is defined in
`app/contracts/search.proto` and generated with `make proto`.
Columns include query, mode, item ID, extracted text, score, model, prompt ID/name/template,
paper ID/name, source folder, and chunk ID/sequence/context. CSV uses UTF-8 with a BOM,
quoted multiline fields, and escaped quotes. Formula-like text is prefixed with an apostrophe
to keep spreadsheet applications from evaluating it. Empty or failed searches disable export.

### Disagreements tab

The fourth tab of Search (#1260) shows where the claims of two papers support,
contradict or undermine each other. It reads the datasets of pass 2 (see
[Pair judgements and claim links](#pair-judgements-and-claim-links)):
`claim_links`, `claims`, `claim_ends`, `pair_judgements` (the reason), `chunks`,
`papers`, and the PubMed title and PMID by content hash when the PubMed tables
exist. Ports: `search.interfaces.IClaimLinksPort` and `IEndMatchPort`; adapters:
`DatasetClaimLinksAdapter` and `VectorStoreEndMatchAdapter`.

- **Which rows are links.** One filter, `DatasetClaimLinksAdapter._shown`,
  decides which rows of `claim_links` show; the results, the totals, the
  arguers and the CSV all read through it. A row shows when:
  - its prompt is one of the current pair prompts, one per class of pairs
    (`prompts.pair.current_pair_prompts()`; see Filters);
  - its `match_score` is `disagreements.domain.LINK_MIN_MATCH_SCORE` or more
    (today the candidate threshold, `DEFAULT_THRESHOLD` = 0.75, which keeps
    every current link). `claim_links` is upsert only, so when a rule with a
    higher threshold runs, the links of the pairs below it stay in the table.
    The follow-up task of #1261 ("Set the disagreement threshold from the
    team's labels") changes the shown links there, in one place; the factory
    gives the constant to the adapter;
  - its judgement still gives this link: `pair_judgements.status` is
    `succeeded` and `pair_judgements.link` is the row's `argo_name`.
    `migrations/recheck_pair_judgements.py --links` does not remove a link
    whose judgement no longer gives one, so this keeps a stale "Supports"
    badge from showing next to a new reason. On production (2026-12-05,
    snapshot 198548) the filter removes 0 of the 2,461 links;
  - both of its claims are still in `claims`.

- **Endpoints.** `GET /phases_v2/api/search/disagreements` with `q`, `link`
  (`supports`, `contradicts`, `undermines`, repeatable), `arguer`
  (`this_paper`, `cited`, `unattributed`, repeatable), `model`, `path`,
  `collection`, `score_threshold`, `limit`, `offset` and `snapshot`; and
  `GET /export?mode=disagreements` with the same filters. The responses, pages,
  snapshot, errors and CSV rules are those of the other tabs. `SearchQuery` in
  `app/contracts/search.proto` validates the request.
- **Query.** `q` is matched to the normalized ends (`claim_ends`) in two ways.
  By words: an end matches when it contains every term of `q`, with the keyword
  rules (quoted words and phrases match whole words). By meaning: `q` is
  embedded once (`text-embedding-3-large`, the model of the ends; another model
  is refused) and every end of `phases_v2_claim_ends` at the threshold or above
  matches. A link matches when the subject or the target of either claim
  matches. An empty `q` lists every link and embeds nothing. Matches by words
  come first, then by `query_score` (the cosine of the nearest matched end),
  then by `match_score`, then by `link_id`. The embedding is cached with the
  page results, so the pages and the export of one search embed `q` once.
- **Threshold.** `search.domain.DEFAULT_END_THRESHOLD` = 0.6, unless the
  request gives `score_threshold`. Provisional, as the candidate threshold of
  the pairs: it was checked on production for "loneliness" and "spending time
  alone" (see #1260's summary). The follow-up task of #1261 sets the pair
  threshold from the team's labels; this one can follow the same labels.
  `score_threshold` must be `search.domain.MIN_END_THRESHOLD` = 0.4 or more
  (422 below it, before any embedding; the app's field has the same minimum).
  Under it a query is near most ends: of the 14,151 ends on production
  (2026-12-05), "loneliness" is at 0.4 or above from 1,926 and at 0.3 or above
  from 4,408. The matched ends are joined to the four end ids of each link by
  equality.
- **Errors.** When `q` cannot be embedded or `phases_v2_claim_ends` cannot be
  searched, the search and the export give 503 "Matching by meaning is
  unavailable" (the cause is logged). An empty `q` needs no embedding.
  `link` and `arguer` values count once each.
- **Filters.** The links of the current pair prompts only, one per class of
  pairs (`prompts.pair.current_pair_prompts()`: two effects; a conditional or
  a statement in the pair), so two versions of a prompt never show the same
  pair twice. Known limit: a prompt id comes from the text of its template,
  so after a change of that text its links are gone from the tab until a
  judging run with the new prompt. `link`: the
  ARGO name. `arguer`: each claim of the link must have one of the chosen
  arguers (see "One arguer per claim"); `this_paper` alone gives the links
  between the papers' own claims. `model`: the model of the link (the model of
  its claims).
  `path` and `collection`: both papers of the link must be in scope, as for the
  candidate pairs. An unknown collection is 404.
- **Each result** (`search.models.LinkHit`): the link (`link`, the ARGO name,
  and `link_direction`), `match_method` and `match_score`, `query_match`
  (`words`, `meaning`, `words and meaning`) and `query_score`, `model_id`,
  `prompt_id`, `judgement_id`, the model's `reason`, `subject_match` and
  `target_match`; and for claim A and claim B (prefix `a_`, `b_`): claim id,
  subject, direction, target, participant, the two normalized ends, quote,
  arguer, `authors` (the arguers' names, joined with "; "), `arguer_method`
  (where the names come from: `openalex`, `pubmed`, `reference_match`), for a
  cited claim its `citation` and the `cited_work_id`, `cited_work_title` and
  `cited_work_year` when resolved, paper id, title, PMID, file name, source
  folder, chunk id, sequence and text. The app links each paper's page and PDF
  (`/paper?paper_id=`) and each cited work's OpenAlex page.
  A `cited` claim is shown as cited, never as its paper's own claim.
- **One arguer per claim.** Each pair judgement gives the arguer of both
  claims again, from the same quote, and the model does not always give the
  same answer: on production (2026-12-05), 82 of the 1,348 linked claims were
  `cited` in some links and `this_paper` in others; "Being alone can of course
  induce loneliness[27][,][28]" was `cited` in 17 links and `this_paper` in 2.
  So the search reads one arguer per claim from the `arguers` dataset (see
  [Arguers](#arguers-authors-and-cited-works)), which counts every succeeded
  judgement. A judgement made after the last arguers run is not in it yet,
  so the links that show still count: a claim is `cited` when its `arguers`
  row or any link that shows marks it cited; else it has the kind of its
  row; else `this_paper` when a link says so; else `unattributed`. The
  names, the citation and the cited work show only when the claim's arguer
  is the kind of its row, so a stale `this_paper` row never puts the paper's
  authors on a cited claim. The results and the `arguer` filter use this
  arguer (`DatasetClaimLinksAdapter._arguers`). The per-link answers stay in
  `claim_links`.
- **CSV.** One row per link: query, mode, the link's columns, then the
  columns of claim A and of claim B (`LINK_CSV_COLUMNS`).

## Layout

Organised by **domain**, not by ABI construct. This differs from what `abi new module` scaffolds
(`agents/ integrations/ pipelines/ workflows/`) — of those, only `ontologies/` and `orchestrations/`
appear here. If you know ABI and are looking for `workflows/`, the equivalent logic lives in each
domain's `domain.py`.

```
phases_v2/
├── identity.py             # every id derivation, in one place
├── sql.py                  # SQL literal escaping (the dataset port takes no parameters)
├── ownership.py            # who owns what, and who may change it
├── datasets/
│   ├── schemas.py          # every DatasetSpec
│   └── store.py            # the ONLY code that writes to a dataset
├── papers/                 # ─┐
├── chunking/               #  │ each: interfaces.py, domain.py, fakes.py,
├── extraction/             #  │ adapters/secondary/, factory.py, and a _test.py per file
├── projection/             #  │
├── requests/               #  │
├── search/                 #  │ reverse search: semantic, keyword, effects (extracted_items) and disagreements (claim_links)
├── disagreements/          # ─┘ claims, their normalized ends, candidate pairs, pair judgements, links, arguers, precision sheet
├── paper_collections/      # collections of papers and resolving one into exact documents
├── collection_schedules/   # daily or weekly PubMed ingestion and Phase v2 runs of a collection
├── prompts/                # templates declared in code + their text
├── playground/             # trying a prompt on a few chunks of one paper; writes nothing
├── models/                 # the models a run may use
├── migrations/             # one-off data migrations (re-keying rows, re-checking stored answers)
├── coverage/               # read-only report: what every source has run, failed or missed
├── ontologies/             # this module's own copy of the TTLs (ARGO's too) + the URIs it emits
├── orchestrations/         # Dagster jobs and the run-request sensor
├── app/                    # the workspace app's services and HTTP endpoints
├── assistant/              # the Assistant's actions and tools, and the guard on costly ones
├── agents/                 # WorkspaceAssistantAgent, which Nexus loads in its right pane
└── apps/
    └── workspace/          # the HealthyPhases Nexus app: index.html, css/, js/ modules, tests/
```

Each domain takes its collaborators as arguments and imports no adapter, so its tests run against
fakes. `factory.py` is the one place that knows which real implementation to hand it.

## Two invariants that are enforced, not documented

**Every write is an upsert.** `DatasetSpec.primary_key` is *advisory* upstream — the store matches
upserts against it but enforces no uniqueness, so a single stray `append` would duplicate rows with
no error. `store.write_rows` is the only code that writes, and a test walks every module file's AST
looking for `.write(` calls and `mode=` arguments. It has already caught a real violation.

**Chunk boundaries match `phases`.** `WindowChunker` is pinned against v1's own
`split_to_overlapping_chunks` across several parameter sets, so the two modules cannot silently
diverge.

## Running it

The app records a **request**; it never contacts the orchestrator. A Dagster sensor picks pending
requests up, keyed on the request id so Dagster's own run-key deduplication makes it exactly-once.
A request submitted while the orchestrator is down is picked up when it returns.

Jobs, all runnable alone from the Dagster UI:

```
phases_v2_ingest_papers      phases_v2_project_graph
phases_v2_chunk_papers       phases_v2_project_vectors
phases_v2_run_extraction     phases_v2_full_pipeline
```

`phases_v2_find_claim_pairs`, `phases_v2_judge_claim_pairs`,
`phases_v2_find_arguers` and `phases_v2_project_argo_graph` are started by hand
only (see [Claims, ends and candidate pairs](#claims-ends-and-candidate-pairs),
[Pair judgements and claim links](#pair-judgements-and-claim-links),
[Arguers](#arguers-authors-and-cited-works) and
[ARGO graph](#argo-graph-and-blueprint-rules)).

### Configuration

```yaml
  - module: phases_v2
    enabled: true
    config:
      papers_root: "phases_v2"   # object-storage prefix papers are read from
      openai_api_key: "{{ secret.OPENAI_API_KEY }}"
      schedule_disk_path: "storage"  # schedules stop below 5 GB free on this disk
```

`papers_root` matters: the object-storage root is shared with every other module, so scanning it
would offer their private data as a source of papers. Owning a prefix keeps them out of scope by
construction rather than by a blacklist that needs updating whenever a module is added.

The embedding key is resolved by ABI's secret service (including its `.env` adapter) and
passed explicitly to the shared embedder factory for both ingestion and semantic search.
Both use `text-embedding-3-large` at 3072 dimensions. The key is required when embedding;
keyword search does not need it. No process environment fallback is used.

Prompts, chunkers and models are declared in code, not configured — they are published to datasets
on module load so a client can list them without reading the source.

## What one paper costs

Measured on a 9-page journal article:

```
7,713 words → 20 chunks (512 tokens, 128 overlap) → 20 extractions → 107 claims
```

With every prompt selected that is 20 × 8 = 160 model calls for a single paper. Running it a second
time costs nothing: 20 skipped, zero calls, no new rows.

## Deliberately not done

- **No migration from `phases`.** This module starts empty; v1 keeps its data.
- **No union view across v1 and v2 graphs.** The shared vocabulary would make one possible.
- **Snapshot retention is an operator concern.** Every write creates a DuckLake snapshot; expiry and
  compaction are not scheduled here.


### Extraction concurrency

One ingestion request still starts one full-pipeline Dagster run. Stages and
prompts execute in order; within each prompt, a bounded thread pool overlaps
model HTTP calls. Set `modules[].config.extraction_workers` on `phases_v2`
(default `20`, positive integer; `1` for sequential requests). The existing
engine and prompt-bound model are reused. Database writes and report updates
stay on the coordinating thread, with items saved before success records.
Only a pool-sized window is submitted, so queued work and completed responses
remain bounded. Failed calls remain individually retryable on the next run. This setting
applies to newly started execution, not an already-running extraction process.

### Transient provider failures

A model call that fails for a reason that may pass — a dropped connection, a
timeout, a rate limit (429), a provider 5xx — is retried before the chunk is
recorded as failed: up to 5 attempts, with exponential backoff from 2 s capped
at 60 s and jittered so the workers do not return together. The adapter marks
such failures (`ModelFailed.transient`); the retry loop is in
`extraction/domain.py` (`RetryPolicy`). A chunk that stays failed records the
provider's message and `(gave up after N attempts)`.

This budget is for the provider only. An answer that arrives but is not valid
has a separate budget, described next.

### Accepted answers and invalid-answer retries

What a model is *asked* for and what is *accepted* from it are kept apart, so
that a slightly long answer is kept without changing any prompt version.

- **Asked:** `extraction/contracts/extraction_output.proto` is the one place
  for the limits we ask for. The tool schema sent with every call is derived
  from it (`maxLength` 200 for `evidence_text`, `maxItems` 8 relations and 10
  items for every other output; for `arguments`, see
  [Arguments](#arguments-who-argues-each-claim)), and the prompt texts state the same limits.
  Neither changes, so no prompt id changes and nothing already extracted has
  to run again. `extraction_tool_schema_test.py` pins the schemas and the ids.
- **Accepted:** `ACCEPTED_MAX_LEN` (500) and `ACCEPTED_MAX_ITEMS` (30) in
  `extraction/adapters/secondary/extraction_tool_schema.py` are the one place
  for what we accept. Validation runs the proto's own Protovalidate rules from a
  copy of the descriptor in which every `max_len` and `max_items` is raised to
  those values. Everything else is the proto's, unchanged: the `direction`
  values (`increases`, `decreases`, `no-effect`), non-empty strings, no unknown
  or missing fields, and the list shapes.

A rejected answer's error names the field and the rule, e.g.
`invalid RelationsOutput: relations[2].evidence_text: length 612 exceeds 500`
(the first three problems, then `and N more`).

During a run, an answer that fails validation or parsing is asked for again
with the identical request, with nothing added, up to 3 answers in all
(`ANSWER_ATTEMPTS` in `extraction/domain.py`). Each answer has its own
transient-failure budget. A chunk still invalid after the third answer is
recorded `failed`, with the last answer in `raw_response` and the reason plus
`(gave up after 3 attempts)` in `error`. If a later attempt ends at the
provider instead (a non-transient error, or transient retries running out), the
error is the provider's, prefixed `provider failure: `, and the last invalid
answer is still kept in `raw_response` so it can be re-checked (so is an
earlier answer when the last invalid one has no text). Every error
from the provider carries that prefix, so a stored answer alone does not make a
row an invalid answer: `extraction.interfaces.is_failed_call` (and
`failed_call_sql`, the same rule for queries) tells the two apart. Trying a prompt in the playground
(`POST /prompts/try`) asks once, because of its 90-second deadline, and accepts
the same answers as a run.

Answers stored as failures before these limits were relaxed can be recovered
without calling the model again:

```
uv run abi run script src/phases_v2/migrations/recheck_failed_extractions.py -- --dry-run
uv run abi run script src/phases_v2/migrations/recheck_failed_extractions.py
```

For every `failed` extraction with a stored answer (any model, any prompt), it
reads `raw_response` through the same code as a live call. An answer that now
passes is written as a live success would be: its items first, with the ids a
run derives, then the extraction as `succeeded` with `response` and
`item_count` set and `error` cleared, keeping its `run_id` and `completed_at`.
An answer still invalid stays `failed`, and its `error` is rewritten with the
detailed reason if that differs (an error a run stored with
`(gave up after N attempts)` keeps its count). A failed call that kept an
earlier invalid answer (`provider failure: `) is accepted if that answer now
passes and otherwise left as it is, so it still counts as a failed call to run
again. Failed calls with no stored answer, stored answers that are not a tool-call message, and prompts with no
output contract are left as they are and counted. It prints before/after counts
by prompt, model and reason, writes nothing on `--dry-run`, and a second run
finds nothing to do. It does not project: the next projection run picks up the
new items.

Run it while no extraction run is active. As a guard, every row it is about to
write is read again first, and one whose status, stored answer or error changed
since the re-check read it (a run finished that chunk meanwhile) is left as the
run wrote it. The `extraction_runs` totals are not changed: a run whose rows
flip to `succeeded` still counts them as failed, so read outcomes from
`extractions`, not from run totals.

### Renaming a prompt

Ids derive from content (`identity.py`), so renaming a prompt re-keys every row
extracted under it. `conditional_statement` has two declared versions: the
current text, and the earlier wording it had when it was called
`logical_sentences` (`prompts/templates/conditional_statement_v1.txt`, kept
byte-for-byte because its id is a hash of that text). That wording asks the
model for its answer under the old key, and `LEGACY_OUTPUT_KEYS` makes parsing
accept it. Rows extracted under the old name were moved with
`migrations/rename_prompt.py`:

```
uv run abi run script src/phases_v2/migrations/rename_prompt.py --dry-run
uv run abi run script src/phases_v2/migrations/rename_prompt.py
```

It re-derives each extraction and item id under the new prompt id, repoints
`extraction_runs`, `pipelines` and `run_requests`, deletes the old projection
ledger entries, Qdrant points, and the old extractions' and items' triples in the
extractions graph (so the next vector and graph projections write them again
under their new ids), then deletes the old rows. It prints before/after counts,
changes nothing on `--dry-run`, and a second run finds nothing to do. Stored
templates and responses are not edited: they are what the model received and
returned.


### Checking ingestion coverage

`coverage/ingestion_status.py` answers "has every paper we hold run through
every prompt, with this model, and what went wrong?" It reads only: no dataset
write, no projection, no run request.

```
uv run abi run script src/phases_v2/coverage/ingestion_status.py -- \
    [--model openai/gpt-4.1-mini ...] [--prompt-id ID ...] [--chunker-id ID] [--json] [--strict]
```

Starting the engine publishes the module's prompts, chunkers and models, as
every engine start does. To read without starting it, run
`uv run python -m phases_v2.coverage.ingestion_status` with the same flags: it
loads only the dataset and object storage services from the configuration.

By default it checks `openai/gpt-4.1-mini`, the current version of each
declared prompt (`templates.current_prompts`), and the declared chunker.
`--model` and `--prompt-id` repeat; `--prompt-id` replaces the default prompts.

It reports, for every non-archived collection (legacy ones included, resolved
with `paper_collections.domain.resolve`), every saved PubMed search with
downloaded PDFs (searches with the same PDFs are one source, listing all their
ids), and everything we hold (collection papers, downloaded PubMed PDFs and
ingested papers, once each by content):

- PDFs, PDFs not ingested, ingested papers not chunked with the chunker;
- per prompt version and model: chunks, succeeded, not run, and failed, split
  into **failed calls** (the call failed at the provider, or no answer is
  stored, by `extraction.interfaces.is_failed_call`) and **invalid answers**
  (the stored answer broke the output contract), each by reason.

Then, overall: failures of every prompt version and model by reason, prompt
names in `extractions` that are no longer declared, run requests not
`succeeded`, and the projection backlog per ledger target (`graph`: succeeded
extractions; `vector_chunks`: chunks; `vector_items`: items of succeeded
extractions; `probabilistic_relations_v1`: those items whose prompt answers with
`relations`; `arguments_v1`: those whose prompt answers with `arguments`), overall
and within the selection. The relations projector never
records an item its contract rejects, so such an item stays outstanding; each
outstanding item is checked with the projector's own `relation_rows`, and the
rejected ones are counted and listed apart.

Last, the integrity of every dataset, whatever the selection: primary keys held
by more than one row (every write is an upsert on its key, so only a storage
fault produces one), and extracted items whose extraction row is missing.
Per-chunk counts can hide both, since a duplicated row and a missing one in the
same prompt cancel out.

Every count is read at one dataset snapshot and aggregated in SQL. A folder
document nothing has ingested is read once to learn its content hash, so a
copy of a PubMed PDF in a folder counts once. Object storage has no snapshot.

`--json` prints the same report for machines. `--strict` exits 1 when, for the
selected prompts and models, a member cannot be read, or any PDFs are not
ingested, papers not chunked, chunks not run, calls failed or projections are
behind, and also when any dataset holds a key twice or an item has lost its
extraction row. Invalid answers and rejected relation items are listed but never fail
it: some answers stay invalid after every retry. A bad flag or an unknown prompt
id exits 2.

### Deletes a compaction applied to the wrong rows

A run that rewrites a row while its earlier version is still inlined in the
DuckLake catalog marks that version deleted, and the nightly
`dataset_compaction_job` turns the mark into a position when it flushes the
inlined rows to Parquet. On 2026-11-07 the flush wrote one file's rows in a
different order from the positions it computed, so nine good extractions were
hidden and the nine versions they replaced came back.

The coverage check's integrity section shows what that fault left: a key
held by more than one row (the hidden row's neighbour back next to its own
replacement) and extracted items whose extraction row is missing (the hidden
row's items). It cannot see every such fault: a misplaced delete that hides a
key's new version while bringing back that same key's old one leaves one row
per key and no orphan items. The repair below cannot tell that case either,
since the snapshot re-inserted the key it deleted; only a check inside the
compaction itself would catch it.

To repair, while no extraction run or compaction is writing (the plan is read
first, and a restore is an upsert, so a row written in between would be
overwritten):

```
uv run abi run script src/phases_v2/migrations/repair_misapplied_deletes.py -- --dry-run
uv run abi run script src/phases_v2/migrations/repair_misapplied_deletes.py
```

It reads DuckLake's own record of what each snapshot inserted and deleted
(`ducklake_table_insertions` / `ducklake_table_deletions`). Every write here is
an upsert or an outright delete, so a snapshot that inserted rows deletes only
keys it re-inserted; any other row it deleted was deleted by mistake. For every
`phases_v2` dataset:

- such a row is written back as it was when its key has no row now and no
  later snapshot inserted or deleted that key. DuckLake keeps the mistaken
  delete in its record for good, so every run finds it again; a key written or
  deleted since was changed on purpose and is left as is;
- of a key held by more than one row only the version written last (the
  highest `snapshot_id`) is kept, the others deleted by key and snapshot
  (`store.delete_versions`). Copies that one snapshot wrote cannot be told
  apart: the key is reported as left as is.

Restored rows keep their ids, so their items and projections need nothing. A
second run finds nothing to do.

## Authoring pipelines in the web app

The HealthyPhases app's **Collections**, **Prompts** and **Runs** sections support the following workflow:

1. Create an input collection under the configured `papers_root`.
2. Upload PDFs into that collection (25 MiB per file). Each file reports its own
   outcome; uploads do not start extraction. Uploads use content-addressed paths,
   so retries are idempotent and different PDFs with the same filename coexist.
3. Create or duplicate a prompt, including `{chunk_text}` in the template. Select
   an existing validated output format; `results` is the generic list of claims.
   Saving changed text creates a new version. Changing only the output format
   requires changing the name or template too, preserving existing prompt IDs.
4. Choose locations, prompt versions, chunker, and model. Request a run immediately,
   or save a named configuration and use **Run saved pipeline** later.
5. Follow requests under **Runs**. The list refreshes every 10 seconds while it is open,
   and again whenever you come back to the app.

Saved configurations are immutable copies of their inputs; load one, edit the form,
and save a new configuration to make a variant. They reference exact prompt versions
but include whatever documents their locations contain when ingestion starts.
Deleting prompts, documents, and configurations is not exposed by this UI.

The `input_locations` dataset stores named prefixes, including empty collections.
The `pipelines` dataset stores named configurations and their input JSON. Both are
created at module initialization using the existing dataset service; no existing
schema migration is required. Restart the ABI API and Dagster processes after upgrading.
Prompts, collections and saved configurations each belong to the user who created them,
and only that user changes them; everyone can see, try, run and duplicate them. See
[Owners](#owners).

Full pipeline runs pass the IDs of successfully ingested or already-ingested selected
papers through chunking and extraction. An empty collection remains an empty scope;
it never falls back to the whole corpus. Standalone stage jobs retain their existing
whole-corpus default. Graph and vector projections remain incremental shared projections.

Every endpoint, reads included, requires the platform's existing ABI API key or a Nexus
session token that Nexus identifies (see [Owners](#owners)). The embedded UI sends the current Nexus session token;
a direct API client supplies `Authorization: Bearer ...`.

On production the ABI API key is off on purpose, because it has all rights on a public
host. Compose gives `ABI_API_KEY` to no service that runs there, so the API refuses every
key. A script must use a Nexus session token, or run inside the `abi` container and call
the service directly. API keys for each user are a later task.

No new authentication scheme or inter-domain security policy is introduced.
Uploads validate size, filename, path, and PDF header; full PDF rendering happens during
ingestion.

New endpoints under `/phases_v2/api`:

- `POST /prompts`: save `{name, template, output_key}` as a prompt version. Under a name
  that is shared or someone else's, a user gets a 403 that says why.
- `POST /locations`: create `{name}` beneath the configured papers root.
- `POST /documents?location=...&filename=...`: upload raw PDF bytes.
- `GET /pipelines` and `POST /pipelines`: list/save `{name, inputs}` configurations.
- `POST /pipelines/{pipeline_id}/requests`: request the saved configuration.
- `GET /papers?q=&chunker_id=&limit=&offset=`: ingested papers whose file name,
  path, PubMed title or PMID matches `q`, each with its `path` and chunk counts per
  chunker; with `chunker_id`, only papers chunked with it. Returns `{papers, total,
  limit, offset}` (`limit` up to 200). Collections picks single papers from it,
  Prompts tries a prompt on one, and Results lists them (see Results per paper for
  the other filters and fields).
- `GET /papers/{paper_id}/chunks?chunker_id=`: each chunk's `seq` and a short preview.
- `POST /prompts/try`: run a `draft` (`{name, template, output_key}`) or a saved
  `prompt_id` with `model_id` on `seqs` (or the `first` N, 1 to 10, default 3) chunks of
  `paper_id` cut with `chunker_id`, at most 10. Answers in the same request, each
  chunk with its items (relations as objects), or its error and raw output, and the
  time taken. With `baseline_prompt_id`, each chunk also carries what that version
  stored for it with the same model, or `not_run`. Model calls run four at a time
  under a 90-second deadline; chunks still running then come back `timed_out`. It
  renders and parses through `extraction.domain.attempt`, as a run does, and writes
  nothing: no prompt, extraction, item, run or projection.
- `GET /prompts/versions?name=`: every version saved under a name, newest first,
  with its text, the extraction runs and run requests that used it, and its item
  counts per model. Versions are ordered by `first_seen`, the earliest of their
  `registered_at`, first run and first request. On start, declared prompts already
  in `prompts` are not rewritten, so a built-in text keeps the time it first
  appeared and never lists above versions saved after it.

Management request shapes and validation are defined in
`app/contracts/pipeline_management.proto` and, for trying a prompt,
`app/contracts/prompt_playground.proto`. `make proto` regenerates the checked-in
Protobuf descriptors using the existing checksum-pinned Protovalidate source. Python
loads the generated descriptors and runs Protovalidate before persistence. Format
compatibility and storage-root containment are checked by the application service.

### Native Qdrant filtering and migration

New extracted-item vectors include `prompt_name`, `model_id`, `paper_id`,
`source_path`, every `source_ancestors` folder (including the folder itself), and
`search_metadata_version=1`, alongside existing item/chunk/extraction/prompt IDs.
Keyword payload indexes support the filter fields; the metadata version has an
integer index. OR selections within a facet combine with AND across facets.
Folder matching respects path-component boundaries.

With complete versioned metadata, default semantic searches use a native exact
Qdrant count plus a paged exact-scoring query. Only that page's payload and source
provenance are loaded. Query embeddings and metadata counts are reused. A score
threshold cannot be counted by the metadata count API: those searches enumerate
only IDs/scores in 1,024-point batches, applying the threshold and all filters in
Qdrant, then load payloads for the requested page. Full CSV exports use 500-result
pages and still return all matches.

Run `phases_v2_refresh_vector_metadata` in Dagster after deployment to update
existing payloads and create indexes without changing point IDs, vectors, or text.
The job reads a dataset snapshot, updates existing points in batches, and fails
explicitly if a point cannot be matched to a dataset item. It is idempotent and
can be rerun after correcting paper paths or prompt annotations. New projections
write the metadata directly. Re-run this job after editing annotations on rows
whose vectors were already projected; the embedding ledger alone does not refresh
old payloads.

Until all points carry the current metadata version, the API uses the legacy
search path (dataset filtering and exhaustive ranking). Readiness is rechecked
every 30 seconds; do not mark migration complete based only on a running job.
Non-Qdrant backends retain that path. No new persistence or dependencies are added.

Caches are process-local, capped at 32 entries / an estimated 64 MiB each, with a
five-minute TTL; identical concurrent computations are coalesced and failures are
not retained. Entries include the dataset snapshot and applicable filters.
Qdrant itself has no snapshot here, so concurrent indexing/payload changes can
shift results during paging/export. Exact scoring avoids approximate-search
variations between page sizes, but does not freeze concurrent mutations.

### Probabilistic search results and paper downloads

Reverse search detects probability-modulating JSON claims (single relations,
lists, or `relations` envelopes) and displays their participant, subject process,
and target process as typed nodes. Edges explicitly label increases, decreases,
or neutral (no effect) on the target's probability. Evidence and the original
JSON remain available; unknown or incomplete payloads retain their text.
Source chunks appear before the stored extraction prompt.

`GET /phases_v2/api/search/paper?item_id=...` downloads the original PDF resolved
from that item's paper record. The service reads the recorded object-storage
prefix/key and restricts it to the configured `papers_root`; it accepts no caller
file paths or external URLs. Missing PDFs show an inline error. Downloads use the
same access controls as search, so the configured corpus must contain only papers
intended for search users. Current semantic/keyword matching is unchanged; a
dedicated directional-effect query remains future work.

Run the focused backend and frontend checks with `make test-search`.

Older structured extractions were stored using Python dictionary/list text.
Search responses convert these literal payloads to JSON on read so existing
matches can render as graphs without re-extraction or a corpus migration.
New structured items are stored as JSON. Compatibility parsing is bounded,
uses literal-only parsing, and leaves malformed or unsupported text unchanged.

Keyword queries support double-quoted exact words and phrases: `"like"` excludes
`likely` and `dislike`; `"being alone" stress` requires that phrase plus `stress`.
Matching is case-insensitive, quoted words use word boundaries, and spaces or
line breaks between phrase words are equivalent. Straight and smart double
quotes work. Unquoted terms retain substring matching, all terms are required,
and an unclosed quote falls back to ordinary word matching. These rules apply
to result counts, pagination, highlighting, and complete CSV exports.

### Structured probability-modulating relations

The `probabilistic_relations` dataset is a typed, rebuildable projection of
successful extractions whose prompt output key is `relations`. It includes
subject process, participant, target process, direction, evidence, and all source
IDs. `relation_id` is stable per extracted item and relation index. Its row
contract is `projection/contracts/probabilistic.proto`. Saved evidence is retained
in full, including legacy excerpts longer than the extraction prompt requested.

The Effects search tab queries these fields directly. Put `stress` in Target
process and choose Increases to find relationships increasing stress, regardless
of which other fields mention stress. Subject and participant filters, existing
source/model/prompt filters, pagination, and CSV export are supported. Blank
filters browse all projected relationships. Targets use text matching (including
quoted exact phrases), not ontology entity normalization.

`phases_v2_backfill_probabilistic_relations` is a standalone Dagster job for this
projection. The full pipeline and standalone extraction job also run it after
extraction. To backfill without model calls from the ABI project directory:

```sh
uv run abi run script src/phases_v2/projection/probabilistic_backfill.py -- --dry-run
uv run abi run script src/phases_v2/projection/probabilistic_backfill.py
```

Each run pins one snapshot and pages through outstanding items in batches of 500.
Derived rows are upserted before the projection ledger is recorded, so retries
cannot create duplicate relation IDs. Invalid payloads are reported (counts and
up to 20 item IDs/errors), left untouched, and retried by later runs. The backfill
never rewrites source extractions or calls a model. API startup only creates the
empty dataset; it does not run a potentially large backfill during startup.

### Claims, ends and candidate pairs

The input of the pair judgements (#1257): where two papers may say the same
thing, or the opposite. Package `disagreements/`; one stage, three steps, each
incremental.

1. **Claims.** Each `probabilistic_relations` row of one declared model becomes a
   `claims` row (the pass-1 arguments and the conditional statements become
   claims too: see
   [Claims of the other sources](#claims-of-the-other-sources-pass-1-arguments-and-conditional-statements)):
   `claim_id` from the relation id (source `relation`), the
   relation's provenance (paper, chunk, extraction, model, prompt), its raw
   subject, participant, target and direction, the quote (`evidence_text`), and
   the normalized subject and target end ids and direction. The ledger target is
   `claims_relation_<normalizer_id>`, so a new normalizer makes every claim
   again, over the same claim ids.
2. **Ends.** `disagreements/normalizer.py` turns a subject or target into the end
   it names: lower case, one space, no final period; then, at the start only,
   it removes articles, process wrappers ("experiencing", "onset of",
   "occurrence of", ...), negative words ("lower", "reduced", "lack of", ...,
   which reverse the direction) and positive words ("higher", "increased",
   "more", ..., no change). "Being alone increases experiencing lower positive
   affect" is "being alone decreases positive affect". `no-effect` stays
   `no-effect`. Its id carries its name, version and word lists. A subject or
   target that is empty once normalized (null, spaces, ".") makes the relation
   invalid: it is reported and left outstanding. Each distinct text is one
   `claim_ends` row; `end_id` comes from the text alone. Only the ends that the
   `vector_claim_ends` ledger does not hold are embedded, into the Qdrant
   collection `phases_v2_claim_ends` (`text-embedding-3-large`, the shared
   embedder). An end that the ledger lists but the collection lacks (the
   collection was emptied or restored) is embedded again, inside the estimate
   and the cap. Neither the collection nor the ledger records the embedding
   model, so the stage refuses an embedder of another model; another model
   needs a collection and a ledger target of its own.
3. **Candidates.** For each end, its `k` nearest ends (default 10) with a cosine
   similarity of at least the threshold (default 0.75, provisional):
   subjects among subjects, targets among targets, among all the ends of the
   model's claims. Two claims are a
   candidate when they are of the same model, from different papers, and
   their subjects are the same end or near, and their targets too. The score
   is the lower of the two similarities. Claims are looked up by their ends,
   so all pairs of claims are never compared. `pair_id` comes from the sorted
   claim ids and the rule id (k, thresholds, normalizer, embedding model; the
   last two are fixed by the code); each `claim_pairs` row also states the
   rule. A pair is never removed: a
   pair found once stays, and a new rule gives new pair ids.

The nearest ends are exact: the vectors in scope are read back from Qdrant and
compared in memory, about 12 KiB an end (170 MiB for the 14,151 ends of the
GPT-4.1 mini relations). Far above that, use Qdrant's own search instead.

Before any embedding call, the stage prints its estimate (ends, tokens, USD)
and stops when it is above the cap (default USD 1). Scope: all papers, the
papers named, or a collection's; both claims of a pair must be in it. The
scope only filters the pairs: claims, ends and nearest ends always cover every
relation of the model, so a scoped run writes the pairs of an unscoped run
whose two claims are in scope, under the same rule id. Pairs inside one paper
are never made, so the chapters of one book are never paired. The report
counts what is new (`claims_new`, `ends_new`, `pairs_new`) and what was
written (`*_written`, 0 in a dry run).

```sh
cd abi-phases
uv run abi run script src/phases_v2/disagreements/find_claim_pairs.py -- \
    --model openai/gpt-4.1-mini --estimate      # the estimate; writes nothing
uv run abi run script src/phases_v2/disagreements/find_claim_pairs.py -- \
    --model openai/gpt-4.1-mini --dry-run       # no write, no call
uv run abi run script src/phases_v2/disagreements/find_claim_pairs.py -- \
    --model openai/gpt-4.1-mini --ends-only     # claims and ends, no pair
uv run abi run script src/phases_v2/disagreements/find_claim_pairs.py -- \
    --model openai/gpt-4.1-mini [--k 10] [--threshold 0.75] [--max-usd 1] \
    [--collection ID | --paper ID ...]
```

`--ends-only` and then `--dry-run` with other thresholds compare rules before
any pair is written. The Dagster job `phases_v2_find_claim_pairs` runs the same
stage (config: `model_id`, and optionally `k`, the thresholds, `max_usd`,
`paper_ids` or `collection_id`, `dry_run`, `ends_only`). It is not part of the full
pipeline. A second run on the same data makes no embedding call and writes no
rows.

### Claims of the other sources: pass-1 arguments and conditional statements

More sources give more links (#1265). The same stage makes claims of three
sources (`interfaces.SOURCES`), each with a ledger target of its own,
`claims_<source>_<normalizer_id>`, and a claim id from its source row
(`identity.claim_id(source, id)`):

| Source | Rows read | Claim |
|---|---|---|
| `relation` | `probabilistic_relations` of the model, every prompt | an effect: subject, direction, target, quote |
| `argument` | `arguments` of the model, current `arguments` version | an effect when the argument gives a subject, a direction and a target; else a statement: the conclusion is its one end |
| `conditional` | succeeded `extracted_items` of the current `conditional_statement` version, model of the extraction | "If X, then Y.": X as subject, Y as target, direction `if-then`, no quote |

- **Columns.** `claims` has two more columns (`datasets.store.ADDED_COLUMNS`,
  added on the first engine start; existing rows read NULL): `kind`
  (`effect`, `conditional`, `statement`; NULL on the relation claims made
  before, which are effects) and `statement` (the argument's conclusion, or
  the conditional sentence; NULL for a relation). A statement has
  `subject_text` = its conclusion, `subject_end_id` = its one end, and NULL
  `target_text`, `target_end_id` and `direction`. An argument claim has the
  id of its `arguers` row (#1263).
- **The split.** `disagreements/conditionals.py` splits "If X, then Y." at the
  last ", then" (a dash or a quote before "then" is accepted), or, with no
  comma, at the first " then". It uses only the standard library: the offline
  script `scripts/term_clustering/split_conditionals.py` loads the same file
  (through `declared.py`). A sentence not in the form is invalid: it is
  reported (`invalid_by_source`) and left outstanding.
- **Normalizer.** The halves of a conditional go through the same rules as
  the ends of a relation, so "If people spend time alone" can meet "spending
  time alone". When the words of one half reverse it ("If lower X, then Y"),
  `normalized_direction` is `if-then-reversed`. A statement is only cleaned
  (lower case, one space, no final period): the word rules are for the start
  of a process name, and "No gender differences were found" keeps its "no".
  These rules give the same ends for every relation, so the normalizer id
  (`claim_end_1_cb0068a9c195`) and the claims made before stay.
- **Nearest ends, per source.** Each end gets its `k` nearest ends among the
  ends of each source of the rule (`EndIndex.nearest(..., among=groups)`):
  subjects among subjects, targets among targets, statements among
  statements. So about 50,000 conditional halves do not push the relation
  ends out of a relation's `k` neighbours. A statement is paired only with
  statements, by its one end; its `target_similarity` is NULL and its score
  is the similarity of the two ends. Its `subject_threshold` is the
  `statement_threshold` that found it and its `target_threshold` is NULL
  (the pairs of the run of 2026-12-05 have `target_threshold` 0.75: the rule
  was then written to every pair, and all three thresholds were 0.75). An
  effect and a conditional pair as two effects do.
- **Rule.** `CandidateRule.sources` (default: all three) and
  `statement_threshold` (default 0.75, provisional) are in the rule id. A rule
  of the relations alone keeps the id it had before (`claim_pairs_1_2c2eea10fbfa`)
  and finds the same pairs. A rule with more sources finds these pairs again,
  under its own id: they are not judged again (the anti-join on the claims,
  model and prompt).
- **Memory.** The nearest ends are read in one block of queries against every
  end of a role: about 750 MiB of vectors for the 60,000 subjects of the three
  sources of GPT-4.1 mini.

```sh
uv run abi run script src/phases_v2/disagreements/find_claim_pairs.py -- \
    --model openai/gpt-4.1-mini --estimate [--sources relation argument conditional]
uv run abi run script src/phases_v2/disagreements/find_claim_pairs.py -- \
    --model openai/gpt-4.1-mini [--statement-threshold 0.75] [--max-usd 1]
```

The Dagster job `phases_v2_find_claim_pairs` takes `sources` and
`statement_threshold` too.

**Two pair prompts.** The pair prompt of #1259 asks about effects: "increases,
decreases or has no effect". A conditional or a statement does not fit it. So
each candidate pair has a class, and each class its own pair prompt
(`prompts/pair.py`, `PairPrompt.pairs`):

- `effect` (two claims of kind `effect`: two relations, or a relation and an
  argument that states an effect): `pair_judgement`, unchanged
  (`pair_judgement_4643b4e1c2ef`). The pairs it judged before are never sent
  again.
- `mixed` (a conditional or a statement in the pair):
  `pair_judgement_mixed` (`templates/pair_judgement_mixed.txt`). It shows the
  kind of each claim and the claim as one sentence (`{claim_a_kind}`,
  `{claim_a_statement}`), says that a conditional is "If subject, then target"
  (an `if-then` goes with `increases`) with no quote, and that two statements
  compare their sentences (`target_match` = `subject_match`). Same tool, same
  contract, same answer fields.

The outstanding query and the count read the class of the prompt
(`DatasetJudgementStore._pair_class`), so a pair is judged by one prompt
only. `judgement_factory.judge_all` (the script and the Dagster job) runs every
current pair prompt under one cap: first the estimate of each, with no call
(above the cap, it stops before any call); then each prompt with the part of
the cap the prompts before it left. A prompt can spend more than its estimate
(answers asked again, more tokens); when the estimate of a later prompt is
then above what is left, that prompt makes no call and its report says
`stopped: "estimate above the cap"` (job metadata `stopped`): the reports of
every prompt still come back, and its pairs wait for the next run.
`--pairs effect|mixed` (job: `pairs`)
judges one class only; `--limit` holds for each prompt. The script prints one
JSON report per prompt.

**Arguers.** A conditional statement is `unattributed` (`kind_from`
`conditional_statement`, reason `no_quote`): the prompt states it in its own
words, with no quote, so nothing shows who argues it. The mixed prompt asks
for its arguer anyway (the tool needs a value): "this_paper". The arguers stage
and the Disagreements tab do not count that answer. A conditional is thus
never shown as a paper's own claim, and never part of a paper's complex
argument (#1264). Run `find_arguers.py --model ...` after the judgements: the
argument claims that a judgement calls cited become cited, and the conditional
claims that a judgement names get their row.

**Disagreements tab.** It reads the links of the current pair prompts of both
classes. Each claim of a result gives its `source`, `kind` and `statement`
(also in the CSV): a conditional shows as "If … then …" with no quote, a
statement as its sentence, an argument with its conclusion.

### Pair judgements and claim links

The second half of pass 2 (#1257): a short prompt judges each candidate pair
of `claim_pairs`, and the judged links are stored with their ARGO name. Package
`disagreements/` (`judgement.py`, `judgement_factory.py`).

- **Unit of work.** Claim A + claim B + model + prompt, not chunk + model +
  prompt. `judgement_id` comes from the sorted claim ids, the model id and the
  prompt id (`identity.judgement_id`): claim A is always the claim with the
  lower id, so (B, A) is the same unit as (A, B), rendered the same way. The
  candidate rule is not part of it: the outstanding query is an anti-join on
  `pair_judgements` (two claims, model, prompt, status `succeeded`), so a pair
  that another rule finds again is not judged again. Failed judgements are
  outstanding again on the next run.
- **Model.** The judging model is the model of the claims: a run with
  `--model X` judges the candidate pairs of claims of `X` (#1257, "claims of
  the same model"). A model with no candidate pairs makes no call, and the
  run says "no candidate pairs of claims of X under rule ...".
- **Pair prompt.** `prompts/templates/pair_judgement.txt`, declared in
  `prompts/pair.py` (the pairs of two effects; a second prompt judges the
  pairs with a conditional or a statement, see
  [Claims of the other sources](#claims-of-the-other-sources-pass-1-arguments-and-conditional-statements)),
  with a placeholder per field of each claim
  (`{claim_a_subject}`, `{claim_a_participant}`, `{claim_a_direction}`,
  `{claim_a_target}`, `{claim_a_quote}`, `{claim_a_paper}`, and the same for
  `claim_b`). The paper is its PubMed title, or its file name. Its id is its
  name and a hash of its text, and the stage stores each version in `prompts`
  (text, id, shared) before its first call. Its output key, `pair_judgement`,
  is in `prompts.domain.NOT_CHUNK_OUTPUT_KEYS`: the extraction stage refuses
  it, and Runs, Prompts, the Assistant, the playground and the coverage report
  never list it (`SavePrompt` accepts only the chunk output keys).
- **What it asks.** Are the subjects the same thing, and the targets (`same`,
  `broader`, `narrower`, `different`, A compared with B); the link
  (`supports`, `contradicts`, `undermines`, `none`) and its direction
  (`a_to_b`, `b_to_a`, `both`; `none` for no link). `contradicts` only when
  the two claims cannot both be true for the same population under the same
  conditions; different conditions (negative or positive beliefs about being
  alone) give `none`. For each claim, whether its quote shows that the paper
  only reports another source ("Being alone can of course induce
  loneliness[27][,][28]"): the arguer, `this_paper` or `cited`, until pass 1
  gives a better one. A short `reason` comes first.
- **Contract.** `disagreements/contracts/pair_judgement.proto`
  (`PairJudgementOutput`), with Protovalidate rules. The tool sent with each
  call (`submit_judgement`) is derived from it; answers are checked under the
  accepted limits of `extraction_tool_schema.py` (the reason is asked for at
  most 300 characters and accepted up to 500). Two CEL rules of the message
  reject a link other than `none` with an end `different`, and a link with no
  direction. `make proto` builds `pair_judgement.pb` with the others.
- **Calls.** The rules and the code of the extraction stage: `RetryPolicy`
  for transient failures, `extraction.domain.ask` for the invalid-answer
  retries (3 answers in all), `extraction.domain.pooled` for the workers
  (default 10). Only the calls run in workers. The coordinating thread writes
  in batches, every 100 judgements or 10 s: the judgements of the batch, then
  their links. A crash loses at most one batch, which the next run sends
  again. The judgement is the source of truth: a link is never stored before
  its judgement, so an answer asked for again (models do not always give the
  same answer) cannot leave an old link behind. A crash between the two
  writes leaves judgements with no link; each run (not a dry run) first
  writes the links that succeeded judgements give and `claim_links` lacks,
  with no call (`links_missing`, `links_repaired` in the report).
- **`pair_judgements`.** Status, `response` (JSON), `raw_response`, `error`,
  the parsed fields (`reason`, `subject_match`, `target_match`, `link`,
  `direction`, `arguer_a`, `arguer_b`), the pair, rule and score that asked
  for it, both papers, the run id, `started_at` and `completed_at`.
- **`claim_links`.** A typed projection of the succeeded judgements whose
  link is not `none`, written with them: `link_id` (from the judgement id),
  `judgement_id`, `argo_name` (`supports`, `contradicts`, `undermines`, the
  ARGO local names), `direction`, `match_method` (`embedding_knn`) and
  `match_score`, the pair and rule, model, prompt, both claim ids, papers,
  chunks and quotes, the arguer of each claim, and the two end matches. Each
  link traces to both claims (and through `claims` to their extraction), their
  chunks and papers, the model and the prompt version. The
  [Disagreements tab](#disagreements-tab) reads them.
- **Cost.** Each declared model carries its price (`models/catalog.py`:
  input and output USD per million tokens, the date and the source). Before
  any call the stage prints its estimate (calls; input tokens of the
  rendered prompts, the tool and the request framing; 150 output tokens a
  call; USD) and stops when it is above the cap (default USD 10). While it
  runs, it starts a pair only while the real cost (the tokens the provider
  reports) and one call for each pair in flight, the new one included, stay
  within the cap; the rest waits for the next run. A pair can make more than
  one call (3 answers at most, and the transient retries of each), so a run
  can pass the cap by at most these extra calls of the pairs in flight
  (`workers` of them). The
  report gives calls, tokens and the real cost, failures by reason and
  judgements by link. A model with no price cannot judge pairs.
- **Re-check.** `migrations/recheck_pair_judgements.py` reads the stored
  failed answers again with no calls (as `recheck_failed_extractions.py`);
  `--links` makes the link of every succeeded judgement again from its stored
  answer and writes the ones missing or changed, for when the columns or rules
  of `claim_links` change. A second run writes nothing.

```sh
cd abi-phases
uv run abi run script src/phases_v2/disagreements/judge_claim_pairs.py -- \
    --model openai/gpt-4.1-mini --estimate      # the estimate; writes nothing
uv run abi run script src/phases_v2/disagreements/judge_claim_pairs.py -- \
    --model openai/gpt-4.1-mini --dry-run       # no write, no call
uv run abi run script src/phases_v2/disagreements/judge_claim_pairs.py -- \
    --model openai/gpt-4.1-mini [--max-usd 10] [--limit 20] [--workers 10] \
    [--rule claim_pairs_1_...] [--collection ID | --paper ID ...]
uv run abi run script src/phases_v2/migrations/recheck_pair_judgements.py -- --dry-run
```

`--rule` defaults to the current candidate rule; the model must be declared,
with a price. The Dagster job `phases_v2_judge_claim_pairs` runs the same
stage (config: `model_id`, and optionally `rule_id`, `max_usd`, `limit`,
`workers`, `paper_ids` or `collection_id`, `dry_run`). It is not part of the
full pipeline. A second run on the same data makes no model call and writes no
rows.

### Precision sample sheet

The candidate threshold (0.75) is provisional. To set it, the team labels
about 150 judged pairs, and a script turns the labels into precision figures
and a proposed threshold (#1257, decision 5). Package `disagreements/`
(`precision.py`, `precision_sample.py`, `precision_report.py`); both scripts
are offline: no engine, no write, no model call.

- **Sample.** `precision_sample.py` attaches the DuckLake catalog read-only at
  one snapshot (`adapters/secondary/ReadOnlyLake.py`: `READ_ONLY`,
  `SNAPSHOT_VERSION`; an engine start would write declaration rows). With no
  `--snapshot`, it names the current snapshot first and then attaches at it,
  so a later write does not change what it reads. It reads the `claim_pairs`
  of one candidate rule that have a succeeded `pair_judgements` row of one
  model and pair prompt (same claims, same model; by default the effect pair
  prompt and the current rule, of every source; one sheet per prompt), with
  the rule's `pair_id` and score: a judgement is made
  once per claims, model and prompt, whatever rule found the pair, and keeps
  the pair and score of the first rule. A pair is in the stratum of
  its score band (the bands of the candidate report) and its judged link
  (`supports`, `contradicts`, `undermines`, `none`). The sample takes the same
  number from each stratum, or all of a smaller one, so every band and every
  link type has rows to estimate. Inside a stratum it takes the pairs with the
  lowest `sha256(seed, judgement_id)`: the same snapshot and seed give the same
  sheet. It makes both files in memory first and creates them with mode
  `x`: it never replaces a sheet (one may hold labels), and a failed write
  leaves no sheet without its answers file.
- **Two files.** `precision_sheet_s<snapshot>_seed<seed>.csv`, for the team:
  row, `pair_id`, both papers (PubMed title or file name), both claims
  ("subject direction target"; a conditional as its sentence, a statement as
  its conclusion) with their participant and quote, the score,
  and empty label columns: `ends_same` (yes / no), `link` (supports /
  contradicts / undermines / none), `a_only_reported` and `b_only_reported`
  (yes / no: the quote shows a claim that the paper only reports), `notes`.
  `precision_answers_s<snapshot>_seed<seed>.json`: the snapshot, model,
  prompt, rule and seed, each stratum's size, and the model's answer for each
  row (link, direction, end matches, arguers, reason). The answers are kept
  out of the sheet, so they do not guide the person who labels.
- **Report.** `precision_report.py` reads the labelled sheet and the answers
  file. A judged link is correct when the label gives the same link. The
  sample takes the same number from each stratum, so a plain share of the
  sample would count the rare `contradicts` of a band as much as its many
  `supports`. Every figure over more than one stratum is therefore the mean
  of the stratum shares weighted by stratum size, with the labelled count,
  the size of the group and the size of its strata that have labels: the
  precision of the judged links per score band and per link type, the share
  of the model's `none` labelled `none`, the share of pairs whose ends are the
  same per band, and how often the model's arguer is the label's. Each
  stratum alone is a simple random sample: it is listed with its plain share
  and a 95 % Wilson interval. The confusion of links gives counts of the
  sample. For each band edge it gives the precision of the judged links at
  or above it, and proposes the lowest edge whose judged strata all have
  labels, with at least `--min-labelled` labelled links and a precision of
  at least `--target`; each edge has a status that says why it is not
  proposed. An empty cell is not labelled, and a row whose cells are all
  empty is ignored. A bad value, an unknown pair and a second row of one pair
  are listed with the sheet's `row` value and the CSV line, and left out
  (`--strict` exits 1 for them). An answers file that lacks what the report
  reads gives exit 2.

```sh
cd /app   # in the API container, with PGPASSWORD set
.venv/bin/python -m phases_v2.disagreements.precision_sample \
    --catalog postgres:postgresql://abi@postgres:5432/ducklake \
    --data-path storage/datasets/ --model openai/gpt-4.1-mini \
    --out-dir /tmp/precision [--snapshot N] [--seed 1] [--size 150] \
    [--prompt PROMPT_ID] [--rule RULE_ID]
cd abi-phases   # locally, with the labelled sheet
uv run python -m phases_v2.disagreements.precision_report \
    --sheet precision_sheet_s<snapshot>_seed<seed>.csv \
    --answers precision_answers_s<snapshot>_seed<seed>.json \
    [--target 0.9] [--min-labelled 10] [--json] [--strict]
```

The sheet of 2026-12-05 is `precision_sheet_s198540_seed1.csv` (snapshot
198540, seed 1, `openai/gpt-4.1-mini`, prompt `pair_judgement_4643b4e1c2ef`,
rule `claim_pairs_1_2c2eea10fbfa`): 150 of the 3,036 succeeded judgements, in
22 strata (the band 0.95-1.00 has no `contradicts` and no `undermines`). It
and its answers file are attached to #1261, not committed. To make it again,
give `--snapshot 198540 --seed 1 --rule claim_pairs_1_2c2eea10fbfa`: the
defaults changed with #1265, and a snapshot from before it has no `kind` and
`statement` in `claims` (they read as an effect with no statement).

The pairs of the mixed pair prompt (#1265) need their own sheet:
`--prompt pair_judgement_mixed_957d16d5f63c`. Sample them apart from the
effect pairs: 86 % of the mixed answers on the Solitude collection are
`supports`, and the review of #1265 found wrong links in a sample (two claims
that agree judged `contradicts`; a `contradicts` that is at most
`undermines`). The candidates
start at 0.75, so the report cannot measure a lower threshold: that needs a
new candidate rule and new judgements. The follow-up task "Set the
disagreement threshold from the team's labels" sets the threshold from the
labels, and the readers of `claim_links` then filter on it: an upsert never
removes the links below a new threshold. The Disagreements tab reads
`disagreements.domain.LINK_MIN_MATCH_SCORE` for this (see "Disagreements
tab").

### Arguments: who argues each claim

The built-in `arguments` prompt (`prompts/templates/arguments.txt`, output key
`arguments`) lists up to 8 claims of a chunk. It is the first pass of finding where
papers agree and disagree: without it, "Earlier studies found that solitude increases
loneliness, but we found no effect" reads as a paper that contradicts itself. The links
and their names follow ARGO, the Arguments Ontology (Beverley et al., *ARGO: A Reference
Ontology for Arguments*, 2025; Beverley et al., JOWO 2024). The arguer is the paper's
authors or the source they cite; the model, prompt and chunk are provenance only. Each
claim (one item, `ArgumentsOutput` in `extraction/contracts/extraction_output.proto`):

| Field | What it holds |
|---|---|
| `arguer` | `this_paper` (the authors state it), `cited` (the paper reports another source), `unattributed` ("some researchers think") |
| `citation` | for `cited`, the citation as written: `Smith et al. (2010)`, `[12]`, `[27][,][28]`; else usually `""` |
| `conclusion`, `quote` | the claim in one sentence (asked ≤ 300 characters), and the verbatim sentence that states it (≤ 200) |
| `status` | `finding` (ARGO: affirmed) or `hypothesis` (ARGO: accepted) |
| `premises` | ≤ 4 `{statement, quote}`: the reasons the text gives, each with a verbatim quote |
| `suppositions` | ≤ 4 sentences the argument assumes without affirming them |
| `subject`, `direction`, `target` | when the claim states an effect, written as `probabilistic_processes` writes its processes; `direction` is `increases`, `decreases` or `no-effect`; else all three `""` |
| `opposes` | ≤ 4 `{claim, link, quote}`: claims the arguer argues against, `link` `contradicts` or `undermines` |

Besides the field rules, a message rule (Protovalidate CEL) requires a `citation` for
every `cited` claim. An answer that breaks it is an invalid answer, asked for again like
any other (`invalid ArgumentsOutput: arguments[0]: citation is required when arguer is
cited (argument.citation)`). An effect with one of its three parts empty is accepted
rather than asked for again (the model often names a topic as `subject` with no
direction, and a new answer costs a whole call); the projection keeps an effect only when
all three parts are given. The accepted limits are the usual ones: 500 characters and 30
items.

The `arguments` dataset is the typed projection of these items (`projection/arguments.py`,
row contract `projection/contracts/arguments.proto`): one row per item, `argument_id` a
hash of the item id, with the item, extraction, chunk, paper, prompt and model ids. An
empty `citation` is NULL, and so are `subject`, `direction` and `target` unless all three
are given; `premises`, `suppositions` and `opposes` are JSON. It runs as the relations projection does, with the same loop
(`probabilistic.project_items`): after extraction in the full pipeline and in the
extraction job, as the standalone Dagster job `phases_v2_backfill_arguments`, and as a
script:

```sh
uv run abi run script src/phases_v2/projection/arguments_backfill.py -- --dry-run
uv run abi run script src/phases_v2/projection/arguments_backfill.py
```

Its ledger target is `arguments_v1`. A row the contract rejects is reported and its item
stays outstanding; since the extraction contract already holds the same rules, that
should not occur, so `ingestion_status --strict` counts it as behind. Results per paper,
Search and Prompts → Try it show each claim with its arguer (with the citation), status,
effect, quote, premises, suppositions and what it argues against.

### Arguers: authors and cited works

Who argues each claim, by name (#1263). The model, the prompt and the chunk are
provenance only: the arguer is the paper's authors (`this_paper`), the source the
paper cites (`cited`), or no one the text names (`unattributed`). Package
`disagreements/` (`arguers.py`, `citations.py`, `adapters/secondary/DatasetArguersStore.py`).
The stage makes no call: it reads stored data only.

- **Claims.** For one model: every pass-1 argument (`arguments`; its claim id is
  `identity.claim_id("argument", argument_id)`, the id the pairing gives it as a
  pair input) and every relation claim and conditional statement of `claims`
  that a succeeded pair judgement names. A relation claim that no judgement
  names has no arguer to read, and no row. A conditional statement is
  `unattributed` (`no_quote`, `kind_from` `conditional_statement`), whatever
  its judgements say.
- **Kind.** A pass-1 argument keeps its `arguer`. A relation claim takes the
  reported flags of its pair judgements (`arguer_a`, `arguer_b` of every succeeded
  judgement of the model, whatever the pair prompt): `cited` when any judgement
  calls it cited, else `this_paper`. A pass-1 argument that a judgement calls cited
  is cited too. `cited_votes` and `this_paper_votes` keep the counts, `kind_from`
  the sources (`arguments`, `pair_judgements`, or both).
  The votes count judgements that the Disagreements tab never shows (older pair
  prompts, link `none`), on purpose: one more judgement can only move a claim to
  `cited`, never to `this_paper`, so a cited claim is never shown as the citing
  paper's own claim. A reader of `arguers` (#1264, #1265) gets this kind, not the
  kind of the shown links only.
- **This paper.** The paper's authors. The paper's content hash finds its PubMed
  record (`pubmed.artifacts`, status `ready`), its PMID its OpenAlex work
  (`openalex.paper_enrichments`, status `enriched`, or `failed` with the last
  matched work: the same filter as the cited-works fetch of the openalex module). OpenAlex `authorships` give the name, the author id and the ORCID
  (`method` `openalex`); else `pubmed.papers.authors` give the names (`pubmed`). An
  uploaded PDF with no record keeps `this_paper` with no names
  (`unresolved_reason` `no_author_record`).
- **Cited.** The citation as written: the pass-1 `citation`, or, for a relation
  claim, the citations its quote writes ("[27][,][28]", "(Smith et al., 2010)").
  `citations.parse_citation` reads the first author's surname and the year of each
  author-year reference ("Author, Year", "Author et al., Year", "Author and Author,
  Year", "Author, A., & Author, B. (Year)", "Martin RA, ... Year"). When the citation
  names exactly one reference, it is matched with the works the citing paper cites:
  its OpenAlex `referenced_work_ids` that `openalex.works` holds (the openalex module
  fetches them, see its README). Exactly one work whose first author has that
  surname (no accents, no apostrophes, whole words) and whose year is that year
  resolves it (`reference_match`: `cited_work_id`, title, year and the work's
  authors), once every work the paper cites is in `openalex.works` or in
  `openalex.missing_works`: before that, a work still to fetch could match
  too (`references_not_fetched`). Otherwise the text stays, with the reason:
  `numbered` ("[12]": the reference lists are out of scope), `no_year`,
  `no_citation`, `several_references` (each reference's matches are still in
  `references`), `no_references` (no OpenAlex reference list), `no_match`,
  `ambiguous`. A cited claim never takes its paper's authors (`validate_arguer`
  refuses it).
- **Incremental.** Each run builds every row of the model again from one pinned
  snapshot, and writes only the rows whose `digest` (a hash of every column but
  `resolved_at`) differs from the stored one. A re-run on the same data writes
  nothing; new judgements, new cited works or a new resolver version rewrite the
  rows they change. The resolver version is in `resolver` (`arguers_1`).
- **Report.** Claims by source, kind and method; claims with names; `this_paper`
  claims with names; cited claims resolved; unresolved claims by reason; rows
  changed and written.

```sh
cd abi-phases
uv run abi run script src/phases_v2/disagreements/find_arguers.py -- \
    --model openai/gpt-4.1-mini --dry-run    # the report; writes nothing
uv run abi run script src/phases_v2/disagreements/find_arguers.py -- \
    --model openai/gpt-4.1-mini
```

The Dagster job `phases_v2_find_arguers` runs the same stage (config: `model_id`,
`dry_run`). It is not part of the full pipeline. Run it after the pair judgements,
after a pass-1 run, and after new OpenAlex records or cited works: the Disagreements
tab reads its rows (see "One arguer per claim").

Known limits: the chapters of a book have the book's authors; the first author of a
cited work is OpenAlex's first authorship; a citation with a typo in the surname or
the year does not resolve; "[12]" needs the reference list.

### ARGO graph and blueprint rules

The claims, arguments, arguers and judged links as RDF, with the names of ARGO,
the Arguments Ontology (#1264). Package `projection/` (`argo.py`, `blueprint.py`,
`adapters/secondary/DatasetArgumentGraphReader.py`). The stage makes no call: it
reads stored data only.

**The ontology.** `ontologies/argo.ttl` is an unchanged copy of ARGO's
`Ontology/argo.ttl` at commit `59dd512f58cf40a888f6ef452a4e6cab384c59f0`
(2025-12-03, CC BY 4.0); `ontologies/ARGO_NOTICE.md` gives the source, the authors
and the license, and `ontologies/vocabulary_test.py` checks the copy's hash. ARGO's
IRIs are used as the file gives them (`http://www.github/argumentsontology/<name>`,
and `...argumentsontology#complexargument`); none is invented. The terms ARGO lacks
are ours, in `documents.owl#` (`documents.ttl`), and a test checks that every
predicate and class the projection writes is declared in `argo.ttl`,
`documents.ttl` or `bfo_core.ttl`. Like every `.ttl` of `ontologies/`, the copy
loads into the triple store at engine start. The engine's Fuseki adapter leaves
out the triples with a blank node (ARGO's OWL restrictions, 38 of its 243
triples): every named class and property loads, and the rules need nothing more.

**Graph `http://ontology.naas.ai/graph/phases/v2/arguments`.**

| What | As |
|---|---|
| a claim (`claims` relation or conditional statement, or `arguments` row) | `argo:sentencecontent` `urn:phases:v2:claim:<claim_id>`, with `phases-doc:statement_text` (for a conditional, its sentence "If X, then Y."), `phases-doc:quote`, `phases-doc:stated_in` its chunk and its paper, `phases-doc:from_extraction` its extraction |
| its argument | `argo:argument` `urn:phases:v2:argument:<claim_id>`: `hasConclusion` the claim; `hasPremise` the relation's quote (a conditional has no quote, so no premise), or the pass-1 premises (each with its quote; the claim's quote when it has no premise and no supposition); `hasSupposition` the pass-1 suppositions |
| the acts | `iscreatedby` an `actofargumentcreation`; premises, and the claim when it is a finding, take part (BFO "has participant") in an `actofaffirming`; suppositions, and the claim when it is a hypothesis, in an `actofaccepting` |
| the arguers (`arguers`) | on the act of argument creation: `phases-doc:arguer_kind`, `phases-doc:citation`, `phases-doc:argued_in_work` (the OpenAlex work); every act `phases-doc:has_arguer` the authors (`phases-doc:Author`: the OpenAlex author IRI, else a name within its paper or work; `rdfs:label`, `phases-doc:orcid`) |
| a paper | one `argo:complexargument` `urn:phases:v2:paper-argument:<paper_id>` (`phases-doc:argument_of_paper`); its proper parts (`properContinuantPartOf`) are the arguments of its own claims |
| a link of `claim_links` | `argo:supports`, `argo:contradicts` or `argo:undermines` from claim to claim, in its direction (both ways for `both`), and a `phases-doc:LinkJudgement` `urn:phases:v2:judgement:<judgement_id>`: `claim_a`, `claim_b`, `link_name`, `link_direction`, `judged_by_model`, `judged_with_prompt`, `match_score`, `match_method`, `subject_match`, `target_match` |

Choices:

- *Where a claim is stated.* `phases-doc:stated_in`, not BFO "generically
  depends on": that relation needs an independent continuant as bearer, and
  chunks and papers are generically dependent continuants in `documents.ttl`.
- *The arguers.* ARGO has no agent property, so `phases-doc:has_arguer` (a
  sub-property of BFO "has participant") names the authors of each act. The
  model, the prompt and the chunk are provenance only (`from_extraction`, the
  judgement node): never an arguer.
- *A paper's own claims.* An argument is part of its paper's complex argument when
  its claim's `arguers` row says `this_paper` (a pass-1 argument with no row yet
  keeps its own `arguer`) and no link that shows marks it cited (the rule of the
  Disagreements tab). A cited claim, a conditional statement (its arguer is
  `unattributed`), and a relation claim with no `arguers` row, is no part.
  The arguer votes of a link (`arguer_a`, `arguer_b`) never mark a
  conditional cited, as in the Disagreements tab: it has no quote. The
  paper's complex argument has no conclusion of its own: ARGO asks one of
  each argument, and leaves it unstated here.
- *Which links.* Those the Disagreements tab shows: the current pair prompts, one
  per class of pairs (`prompts.pair.current_pair_prompts()`), a match score of
  `disagreements.domain.LINK_MIN_MATCH_SCORE` or more, a succeeded judgement that
  still gives the link, and both claims in the graph.

**Graph `http://ontology.naas.ai/graph/phases/v2/arguments-inferred`.** The
blueprint rules (Beverley et al., JOWO 2024), as SPARQL CONSTRUCT queries in
`projection/blueprint.py`, which read the asserted graph only. From `e L c`, where
`c` is part of argument `X` and `e` of argument `Y` (part: `hasConclusion`,
`hasPremise`, `hasSupposition`), they infer `Y L c`, `e L X` and `Y L X`; then the
same up to the papers' complex arguments: `PY L c`, `PY L X`, `PY L PX`, `e L PX`,
`Y L PX` ("the argument of paper B contradicts the argument of paper A"). `L` is
`supports`, `opposes`, `contradicts` or `undermines`; `contradicts` and
`undermines` also give `opposes`, at every level, `e opposes c` included. A cited
claim's argument is in no complex argument, so it never makes a paper-level link
for the paper that cites it.

**How a run writes.** The triples of a claim, its argument, premises,
suppositions and acts come from rows that do not change, so they are written
once, 500 claims per insert, and the `projections` ledger (target
`argo_claims_v1`, key the claim id) records each batch after its triples. The
rest changes with the data: a new `arguers` run finds a claim cited, a recheck
changes a link, a higher threshold or a new pair prompt hides links. The ledger is
upsert only and cannot record that a triple went away, so this part
(`argo.CHANGING_QUERY`) is read back from the store and compared: what the
datasets no longer give is removed, what is new is inserted, 5,000 triples per
request. The inferred graph is rebuilt the same way: the rules run, and only the
difference with the stored graph is written. A re-run on the same data writes
nothing. A change of the shape of the ledgered triples needs a new target and an
empty graph (`CLEAR GRAPH <.../arguments>`).

```sh
cd abi-phases
uv run abi run script src/phases_v2/projection/argo_project.py -- --dry-run
uv run abi run script src/phases_v2/projection/argo_project.py -- --paper 5155662e56
```

The report (one JSON line) gives the claims written, the links, the paper parts,
the triples inserted and removed in each graph, the triple count of each graph and
the paper-level links (`--paper` keeps those of the given paper id prefixes). The
Dagster job `phases_v2_project_argo_graph` runs the same stage (config:
`dry_run`). It is not part of the full pipeline: run it after the pair judgements
and the arguers. `projection/argo_store_test.py` is the load test: the ARGO copy,
a fixture of three papers and the rules in an embedded Oxigraph store, and in
Fuseki when `PHASES_V2_TEST_FUSEKI_URL` names a test dataset.

Known limits: the `opposes` list of a pass-1 argument (claims the authors argue
against, inside one paper) is not projected: pairs inside one paper are out of
scope. A paper whose last own claim becomes cited loses its complex argument, and
the inferred links go with it.

## Collection schedules

A schedule belongs to a collection. It has a source (a PubMed query and optional
publication dates; PubMed Central papers only, with no limit), a process (chunker, prompt
versions and model) and a frequency (every 24 or every 168 hours). The rules are in
`collection_schedules/domain.py` and `collection_schedules/cycle.py`, behind ports; the
adapters wrap Dagster, the datasets, the PubMed module and the app's collections.

Routes, under `/phases_v2/api/collections/{collection_id}/schedules`:

- `GET` lists the schedules with their state, last results and `next_run_at`. Anyone signed
  in reads them; `can_change` says whether the caller may change them.
- `POST .../count` with `{query, start_date, end_date}` gives the PMC match count now.
- `POST` with `{source, process, interval_hours, enabled?, accept_large?}` adds a schedule.
  Above 1,000 PMC matches the answer is a 409 with `{message, matches, limit}` until the
  request has `accept_large: true`. The source becomes a tracked saved search, which joins
  the collection as a `pubmed_query` member. The first run is due at once.
- `PATCH .../{schedule_id}` with `{process?, interval_hours?, enabled?}` changes them. The
  source does not change: delete the schedule and add a new one. A new process records
  `process_changed_at`; the same prompts in another order are the same process.
- `DELETE .../{schedule_id}` removes the schedule. The member and its papers stay.

Only who may change the collection adds, changes or deletes its schedules. A PubMed error
is a 502 with its reason. An archived collection's schedules stop.

In the app, a saved collection's page has a **Schedules** card: the list, with each
schedule's search, frequency, process (chunker, each prompt with its pinned version, model),
state, next run, last run and its Phase v2 run; **Turn off** / **Turn on**, **Edit**
(frequency and process, with a warning when the process changes) and **Delete**; and
**Add a schedule**, which counts the PMC matches and asks for **I accept** above 1,000.
Someone else's collection shows the card read-only. The Assistant lists a collection's
schedules and adds one after a yes (see [The Assistant](#the-assistant)).

The sensor `phases_v2_collection_schedule_sensor` moves one schedule at a time through its
run, and keeps the state in `collection_schedule_states`: no job waits in a loop.

1. Due: below 5 GB free on `schedule_disk_path`, the run fails and downloads nothing.
   Else the job `phases_v2_collection_schedule_refresh` refreshes the saved search: it adds
   the new PMC matches and queues downloads, never again within 30 days for a paper with
   no PDF.
2. When those download requests end, there is new work if no scheduled run completed yet,
   if the process changed since the last completed run was queued, or if the collection
   holds papers that the last completed run did not read (its source manifest). A failed
   run is not completed; a run with some failed chunks is.
3. With new work, when no Phase v2 request is pending or running (from any source), it
   queues `submit_collection_run` with the pinned process, requested by the schedule's
   owner, and follows that request to its end.

Every error (PubMed, model, a collection above 10,000 papers, the disk, a lost Dagster run,
a saved search deleted in the Library) puts the schedule in `failed` with a plain message;
the next run is one interval after the start of this one. An unexpected error while a step
only reads (for example a slow DuckLake) is logged and keeps the state, so the next tick
tries again and the schedule keeps following its work.

A Dagster run is lost when it is STARTED (or CANCELING) but started before the `dagster`
container did (a deploy recreates the container and stops its runs), or when it ended more
than 5 minutes ago while its work is still pending or running (its own result and the
failure sensors go first). Queued runs are never lost: the run queue keeps them across a
deploy. The request of a lost run is marked failed, so that nothing waits for it; a request
that ended meanwhile keeps its end.

## Owners

Each researcher keeps their own prompts and collections, and everyone can still see and
use everyone's. The rules live in `ownership.py` and are applied by the services
(`PipelineManagement`, `AppResources`, `PipelineAppService`), so the app, the HTTP API and
the Assistant all follow them.

- **Owned, visible to all.** A prompt (its name with all its versions), a collection and a
  saved configuration record their owner (`owner_id`), the Nexus user who created them. A
  run records who requested it (`requested_by`), from the app or the Assistant.
- **Shared** items have no owner: the 9 declared prompts, everything that existed before
  owners were recorded, and whatever the ABI API key creates. Shared prompts are read-only
  to users (they change one by duplicating it); shared collections stay editable by
  everyone.
- **Only the owner** saves a new version of a prompt, and renames, describes, adds or
  removes members of, uploads PDFs into or archives a collection. Uploading into a
  collection includes `POST /documents` into its upload folder
  (`<papers_root>/collections/<collection_id>` or beneath it), which is one of its members;
  only the API key uploads into an archived collection's folder. Saved configurations are
  never changed once saved. **Anyone** opens anything, tries it, compares with it, uses a
  prompt in a run, runs on any collection, sees its results and searches within it, runs
  any saved configuration, and duplicates any prompt into one of their own.
- **Prompt names are unique across users**, compared without case, so two people's
  histories never merge under one name. A name belongs to whoever saved its first version;
  saving under it as anyone else is refused, with a message suggesting another name or
  Duplicate prompt. Every version under a name carries the name's owner and its stored
  spelling: the owner of "Stress Prompt" saving "stress prompt" adds a version to "Stress
  Prompt". A copy (`duplicate_prompt`) never takes a name already in use, in any case.
- **The ABI API key** (scripts, automation) acts as no user: what it creates is shared, it
  keeps every right it had, and a run it queues keeps the `requested_by` it sends.

**Who is asking.** The app sends the user's Nexus session token, which
`require_abi_api_token` accepts through the validator Nexus registers; that validator only
says yes or no. The endpoints' `caller` dependency (`app/adapters/primary/PipelineAPI.py`)
asks Nexus who the token belongs to, the way Nexus's own endpoints do
(`get_current_user_released`, in `app/adapters/secondary/NexusUsers.py`): it decodes the
token (its `sub` is the Nexus user id), refuses a revoked one and reads the user with their
name and email. Nexus runs in the ABI API process, so this needs no change upstream and no
new auth scheme. Who a token belongs to is kept for a minute, under a digest of the
token, so the app's polling does not ask Nexus every time; a token revoked meanwhile still
names its user for at most that minute.

**Signed-in callers only.** Every route under `/phases_v2/api` (the search routes under
`/phases_v2/api/search` aside) answers only the ABI API key or a user Nexus identifies,
reads included: lists name the people who own items and request runs, and the API host is
public. A request with no token, or with one Nexus refuses, is a 401 ("We could not tell
who you are. Reload Nexus and sign in again."), checked by `caller` as a dependency of the
whole router. The app always sends the session token, so it is unaffected; a script reads
with the API key. When Nexus cannot answer
at all (its database is down, it fails, or it cannot be imported in the API process, which
is logged as an error), the request is a 503 asking the user to try again shortly, not to
sign in again. The Assistant acts as the user Nexus sets on
the request (`agent_user_id`, with `agent_user_name` and `agent_user_email`), the same id.

**Naming people.** Lists name owners and requesters the way Nexus does: name, else email,
else id. Each identified request records the person's name in `app_users`, written only
when it changed and read again at most once a minute, so a name changed in Nexus shows from
the person's next visit. Runs the Assistant queued before this recorded their requester by
email; they still match that person and their name. A requester that names nobody in
`app_users` (a script's label sent with the API key, or the email of someone who has not
used the app since) shows as recorded, and a run with no `requested_by` shows none. When
`app_users` cannot be read, lists still answer, naming owners "another user" and showing
requesters as recorded. The coverage report (`coverage/domain.py`) is
for operators and prints requesters as recorded: Nexus user ids from now on.

**The API.** `GET /prompts`, `/collections`, `/pipelines` and `/requests` take
`owner=mine|all` (default `all`, as before; the app asks for `mine` first). Prompts,
collections and configurations carry `owner_id`, `owner_name` (`null` when shared),
`owned_by_you` and `shared`; prompts and collections add `can_change` and, when it is
false, `read_only_reason`. Requests carry `requested_by`, `requested_by_name` and
`requested_by_you`, as do the requests on a paper's page (`GET /papers/<paper_id>`). A user's run records them as `requested_by`, whatever the body says.
A refusal is a 403 whose `detail` says why and what to do instead. The contracts did not
change: the filter is a query parameter and the new fields are in responses only.

**Existing data.** On start, `ensure_datasets` adds `owner_id` (`VARCHAR`, nullable) to
`prompts`, `paper_collections` and `pipelines` where it is missing
(`store.ADDED_COLUMNS`): `ALTER TABLE ... ADD COLUMN`, then the table comment where the
dataset service keeps the schema it checks writes against. Rows are not touched, so every
existing prompt, collection and configuration reads `NULL`, which is shared. Each step
checks first, so a second start, or a second process starting at the same time, finds
nothing to do. `app_users` is a new dataset, created like any other.

## HealthyPhases workspace app

`apps/workspace/` is the one Nexus app of this project. It replaced the Phases Pipeline,
Phases V2 Reverse Search, PubMed Library and OpenAlex enrichment apps, and the v1 Reverse
Search app; their HTTP APIs are unchanged. Its sections, in the left navigation:

- **Overview**: the workflow in four steps (collect papers, prepare prompts, run, explore
  results) with live counts and links into each section.
- **Library**: PubMed search and ingestion, the paper library with its OpenAlex filters,
  downloads (ingestion requests and full ingestions) and OpenAlex
  enrichment. See [`../pubmed/README.md`](../pubmed/README.md) and
  [`../openalex/README.md`](../openalex/README.md).
- **Collections**: sets of papers gathered four ways, on one screen: PDFs uploaded into
  the collection, saved PubMed searches, storage folders (with their subfolders) and
  single papers picked from the library. A collection's page lists its members with how
  many papers each brings, and the papers themselves, each once, marked not ingested yet,
  ingested, or with results. Rename it, describe it, remove members, archive it, run the
  pipeline on it or search within it. Archiving and removing ask first and delete nothing.
  The list shows the user's own collections, or everyone's (**Show**), each with its owner;
  someone else's collection opens read-only, with running, results and search still open.
  Library rows with a downloaded PDF, and whole saved searches, have **Add to collection**.
  Storage folders can still be created and uploaded into from this page. Its
  **Schedules** card adds, edits, turns on or off and deletes the collection's
  [schedules](#collection-schedules).
- **Prompts**: browse full prompt text, create prompts, and save edits as
  new versions. Prompt text must contain `{chunk_text}` and use one of the supported
  extraction output schemas. Old versions remain selectable and resolvable by workers.
  The library shows the user's own prompts, or everyone's, each with its owner. A shared
  or someone else's prompt cannot take a new version, and says why; **Duplicate prompt**
  copies it under a free name the user owns.
- **Runs**: **New run** selects a collection, storage folders or a PubMed search,
  previews documents, saves the selected folders as a collection, chooses prompt versions,
  and queues a run; saved pipeline configurations can be saved, loaded, and run here.
  **Requests** filters the latest 100 requests by status and opens one to inspect
  timestamps, sources, all selected prompts, execution IDs, counts, and errors. The list
  refreshes every 10 seconds while it is visible. Requests and saved configurations show
  the user's own, or everyone's, with who requested or saved each.
- **Search**: semantic, keyword and effects search over extracted items, and the
  Disagreements tab over the claim links (see [Reverse search](#reverse-search) and
  [Disagreements tab](#disagreements-tab)), optionally limited to one collection.
- **Help**: Getting started (signing in at Nexus with an emailed code, opening the app,
  the four steps), a page per section above, a glossary, a page on the Assistant and an
  FAQ (a missing sign-in code, papers not ingested, failed or pending runs, papers without
  results, older prompt versions, a prompt that cannot take a new version, uploading
  PDFs). The section pages, the Glossary (owner, shared, You) and the Assistant's page
  describe who owns what. Pages and their entries are deep links
  (`#/help/faq/run-failed`). Every section's page head has a **Learn more** link to its
  page, and empty states link to the entry that says what to do next. Tests keep the
  help's labels, the app's labels and the Assistant's instructions in step (see
  [`apps/workspace/README.md`](apps/workspace/README.md), "Help").

Every section has a deep link (`#/runs/<request_id>`, `#/search?q=...&mode=keyword`,
`#/library/downloads`, ...), and the last route comes back when Nexus reloads the app.
The open section re-reads its data whenever the app becomes visible or regains focus, so
changes made elsewhere appear. There is no build step: `index.html` loads ES modules from
`js/` through relative imports, which Nexus serves next to it under
`/app-html/phases_v2/workspace/`. [`apps/workspace/README.md`](apps/workspace/README.md)
describes the files.

### Collections of papers

A collection is a name, a description and a list of members (`paper_collections`):

- `folder`: a storage prefix under `papers_root`, including its subfolders. PDFs uploaded
  into a collection (`POST /phases_v2/api/collections/<id>/documents`) are stored under
  `<papers_root>/collections/<id>/`, which joins the collection as a folder member.
- `pubmed_query`: a saved PubMed search. It is live: every use reads the search's
  currently published PDFs, so newly downloaded papers join without any change.
- `paper`: an ingested paper (`paper_id`) or a PubMed paper with a downloaded PDF (`pmid`).

`paper_collections.domain.resolve` is the one function that turns a collection into the
exact documents it holds, one per distinct content: a known checksum is the paper's
identity, so the same PDF through two members, or at two paths, counts once. Folder
documents nobody has read yet have no checksum; an upload's is in its key (a 64-hex
folder holding that one file), and anything read before is matched by path. Ingestion
records every path it reads in `paper_paths`, the copies it skips as already known
included, because `papers` keeps only the first path of each paper: after one run, a
copy elsewhere is recognised as that paper, with its status and its search results. The collection page, run submission and search
scoping all call it. A member that cannot be read is reported on the page; a run or a
search on that collection is refused rather than covering part of it.

Collections first stored in `input_collections` (storage folders only) still list, edit
and run: each is read as a collection of folder members, and its first edit writes it to
`paper_collections` under the same id, which takes precedence from then on. The old
table is never altered, so no dataset needs to be dropped or recreated; restart the ABI
API and Dagster processes and startup creates `paper_collections`. Edits are
last-write-wins.

Endpoints, under `/phases_v2/api/collections`: list with member and paper counts
(`?counts=false` skips resolving every collection; the app asks for counts on its first
visit only), create, read one with its members and resolved
papers, update the name and description, add members, remove a member
(`DELETE .../members/<member_id>`), archive (`DELETE`) and upload PDFs into it.
`GET /phases_v2/api/papers?q=` finds ingested papers to pick.

A run on a collection (`POST /phases_v2/api/requests` or a saved configuration with
`collection_id` instead of `locations`) resolves it, writes the artifacts to
`source_manifests` and only then records the request with the location
`dataset:collection:<collection_id>`. Ingestion reads exactly those artifacts, verifying
each known checksum, so later changes to the collection never change a submitted run.
An empty collection cannot be run. Runs show the collection's name, even once archived.

Search endpoints accept `collection=<collection_id>`. It resolves to the collection's
ingested paper ids and combines with the other filters: keyword and effects search filter
in SQL, semantic search goes through the per-paper vector metadata filter. A collection
with no ingested papers finds nothing.
Prompts continue using the existing `prompts` dataset and content-based identities.
Changing an output schema requires a changed name or text to preserve that identity.

Location selection scopes ingestion, chunking, and extraction to the selected
documents, preserving the current orchestrator behavior.

Collection commands and manifests are defined in
`app/contracts/app_resources.proto` and validated server-side with Protovalidate;
run inputs and search queries in `pipeline_management.proto` and `search.proto`.
The checked-in descriptors are packaged with the module. `make proto` regenerates them
using the existing extraction descriptor's pinned validation dependency. Resource
endpoints inherit the ABI API's existing access controls, and only an item's owner
changes it ([Owners](#owners)); no separate role model is introduced.

Run backend and browser-logic regressions with `make test` (or run
`uv run pytest src/phases_v2/app` and `make test-app` individually).

## Results per paper

The app's **Results** section lists every ingested paper and opens one paper with
everything extracted from it. Both read the datasets directly, so results show as soon
as a run writes them, with no projection needed.

`GET /phases_v2/api/papers` takes, besides `q` and `chunker_id`:

- `collection=<collection_id>`: the papers the collection holds now;
- `request_id=<request_id>`: the papers that run request covered: those in its
  manifest (by hash or path), those under its folders found before it finished, and
  those it wrote extractions for;
- `prompt=<name>`, `prompt_id=<version>` and `model=<model_id>` (repeatable): papers
  these ran on, with each row's counts covering those runs only;
- `has_results=true|false`: papers with at least one extracted item, or none;
- `paper_id=` (repeatable, up to 200): only those papers, which is how the Library
  learns which of its PDFs are ingested;
- `sort=title|newest|oldest`. Every order ends on the paper id, so pages are stable.

Each row adds `title` (the PubMed title when the PDF is a published PubMed artifact
with the same `content_sha256`, else the file name), `pmid`, `source` (`pubmed` or
`file`), `extractions` (`succeeded` and `failed` chunks) and `items` (count per prompt
name) with their total `item_count`. A page costs three queries whatever its size: the
filtered, sorted page with its total, and one query for every count on it. The PubMed
title comes from a join on `pubmed.artifacts` and `pubmed.papers`, made only when those
tables exist.

`GET /phases_v2/api/papers/{paper_id}` returns:

- `paper`: title, file, path, every other path it was read from, size, ingestion time;
- `pubmed`: the PubMed record (authors, journal, date, DOI, PMCID) when it has a PMID;
- `openalex`: the enrichment and its matched work, when OpenAlex has one;
- `chunkers`: chunk counts per chunker;
- `ran`: one summary per prompt version × model run on it, with succeeded and failed
  chunks, item and relation counts, and the requests whose runs wrote them;
- `requests`: every run request that covered the paper (same rules as `request_id`);
- `results`: per prompt version × model, its items in reading order (each with its
  chunk id and position, and its probability relations), and its failed chunks with
  their error and the start of what the model returned;
- `chunks`: the text of every chunk those results refer to, once.

`GET /phases_v2/api/papers/{paper_id}/export?prompt_id=&model_id=` writes the paper's
results as CSV with the search export's columns (`mode` is `paper`): one row per item,
or one per relation for items that carry relations. `prompt_id` keeps one version and
`model_id` one model; `model_id=` (empty) keeps the results whose model is unknown,
and leaving it out keeps every model. It reads only the results, not the paper's
records or runs. `GET /phases_v2/api/search/paper?paper_id=` downloads the paper's
own PDF through the same path checks as a search hit's download (`item_id=`).

The list filters and the export are validated by `app/contracts/paper_results.proto`.

On production data (269 papers, 6,113 chunks, 54,791 extractions, 106,458 items),
read-only, a page of the list took 0.3 to 0.7 s (median per filter, including a run's
papers), a median paper's page 0.55 s and the largest one (2,666 items in 18 version ×
model groups, 1.4 MB) 0.8 s. Most of that is the fixed cost of each DuckLake read.


## The Assistant

With the HealthyPhases app open, the Nexus right pane loads `WorkspaceAssistantAgent`
(`agents/`): the app's manifest declares `"agent": "phases_v2 WorkspaceAssistantAgent"`,
and the workspace lists it under `agents:` in `config.yaml`, since Nexus binds the pane
only to an agent the workspace runs. It is the same for owners and members. Users open
the pane with its button at the top right of Nexus, or ⌘K / Ctrl+K once focus is outside
the app; the app's sidebar and Overview say so, with example requests.

The pane gets no message from the app, so the Assistant does not know the section or
item on screen. Its instructions describe each section, Help included, the workflow and
the names of the buttons, and tell it to look things up or ask, and to point how-to
questions to the matching help page ("Help → FAQ"). The help's page on the Assistant
says the same as its instructions: what it does alone, what needs a yes, and what it
cannot do and where to do it instead. `agents/WorkspaceAssistantAgent_test.py` checks
that the instructions name every sidebar section and that every place they name with
arrows ("Collections → Solitude studies → Run on this collection") ends on a whole label
the app has outside its help pages, or, for "Help → X", on a help page's title.

Its tools (`assistant/tools.py`) are thin wrappers (`assistant/workspace.py`) over the
same services the endpoints use: `PipelineAppService` and its collections, prompt
versions, playground, papers and results, the search service, and the PubMed and OpenAlex
services when those modules are loaded. It never calls the HTTP API.

- **Reads** collections with their members and papers, saved PubMed searches and the
  library, prompts and versions, models and chunkers, runs and their counts, PubMed
  downloads, schedules and enrichments, a collection's schedules, saved configurations,
  papers and a paper's results, and searches findings by meaning or keyword.
- **Acts freely**: searches PubMed (saving the search), creates a collection, renames or
  describes it, adds members, saves a version of the user's own prompt, duplicates any
  prompt into one of the user's own, tries a prompt (at most 10 chunks, writing nothing)
  and saves a run configuration.
- **Acts as its user** ([Owners](#owners)): what it creates is theirs, it is refused what
  they could not do, with the reason and what to do instead, and its list tools take
  `owner="mine"` for "my prompts", "my collections", "my runs" or "my configurations".
- **Acts after a yes**: queuing a run on a collection, downloading a PubMed search's
  papers (previewed ones, or all it matches as a full ingestion), creating a PubMed
  schedule, adding a schedule to a collection and queuing OpenAlex enrichment. Each is a
  `prepare_*` tool, which checks what
  queuing would check and returns a plain summary with a token, and a `queue_*` or
  `create_*` tool, which needs that token with the same parameters.
- **Never** deletes, archives, removes a member, or turns off or edits a schedule: no
  tool does.
  It has only these tools; the default agent tools (files, commands) are off.

`assistant/confirmations.py` enforces the yes. A token is single-use, expires after ten
minutes, and is bound to the action, a digest of its parameters, the conversation and
the user (from what Nexus sets on the request: `agent_chat_id`, `agent_user_email`).
Preparing the same action again in a conversation replaces the earlier token, so a
summary the user turned down cannot be executed afterwards. A token is refused in the
turn that prepared it: the agent records the latest user message around its tool calls
(`WorkspaceAssistantAgent.call_tools`), so the user must have written since. Where what an
action covers can change after it was prepared, the token is also bound to it: a run to
the exact papers the collection resolved to (`PipelineAppService.collection_run_scope`,
also used to submit that same resolution), a previewed download to its PMIDs (passed to
the publisher by name), an enrichment to its paper count, a collection schedule to whether
its search finds more than 1,000 PMC papers (the yes accepts that warning, and only that
one). If that changed, the action is
prepared again. Tokens live in the API process, which is a single one; a restart only
means preparing again. A queued run records the user's Nexus id as `requested_by`, as the
app does; PubMed downloads,
schedules and OpenAlex requests have no such field.

Nexus builds every agent when it starts, and one failing stops the rest loading, so the
Assistant builds its services (`assistant/factory.py`) on first use: a store or module
that cannot be reached makes the tools that need it answer that it is unavailable, and
the next call tries again.

## Published PubMed sources

**Runs → New run** offers **Storage folders** and **PubMed search** sources.
Choose a saved PubMed search to preview its successfully published PDF artifacts,
then select chunker, prompt versions and model and click **Request run**.
Each query option includes its distinct published-paper count and last completed
ingestion date in the browser's local timezone. Multiple PDF versions count as one
paper. The date is the latest successful or partially successful PubMed publication
request for that query, including runs that reused PDFs. Pending or failed requests
do not advance it; queries without such a completed request show "No completed
ingestion". Refreshing queries preserves the selected query.
The source is the public contract version 1 in the `pubmed` dataset namespace;
Phase v2 has no Python dependency on the publisher implementation.

The `source_manifests` dataset stores the exact object keys and SHA-256 checksums
for each PubMed request before its `run_requests` row becomes pending. Query
membership changing later cannot expand an existing request. The `sources/`
package owns publication discovery, manifest recording and checksum verification.
All stages in a full run are scoped to its selected papers, including already
ingested papers that still have outstanding extraction work. Missing or altered
artifacts fail the run; they cannot cause a fallback to a broad prefix scan.

Publication does not schedule a Phase v2 run. Scheduled pipelines and automatic
new-paper ingestion are a later phase. Existing object-storage collections remain
available, with their own configured root; PubMed access is through its explicit
published dataset, not by relaxing the collection root restriction.

PubMed requests carry a `dataset:pubmed:<query_id>` source marker, and collection
requests `dataset:collection:<collection_id>`. Any `dataset:` request whose manifest is
missing fails instead of treating the source as a prefix. Like `POST /requests`,
`POST /sources/pubmed/requests` takes an optional `requested_by`, recorded on the request.

# Term clustering

Question: do the conditional statements of a collection ("If X, then Y.") form
clusters dense enough to be named as terms, and do those clusters relate to
each other? This package answers it inside phases_v2 and keeps the answer in
datasets, for the Terms section of the HealthyPhases app.

It replaces the offline scripts of `scripts/term_clustering/` (#738). Their
pure logic is in `domain.py` now, and their results are below.

## Method

Every item of the `conditional_statement` prompt has the same form, so the
phrasing is constant and only the meaning separates the points.

1. **Select.** The succeeded statements of one collection, one model and one
   prompt version, from the chunks of one chunker (the declared chunker by
   default: a paper chunked a second way and extracted again would otherwise
   count two times), read at one pinned DuckLake snapshot. The collection
   resolves to papers as a collection run does (saved PubMed searches, folders,
   single papers), and the papers map to phases_v2 papers by content hash.
2. **Split.** Each statement is cut at the last ", then" into its antecedent X
   and its consequent Y (`split.split_sentence`). A made-up example: "If
   people sleep less, then they feel tired." gives X = "people sleep less" and
   Y = "they feel tired". With no ", then", the cut is at the first "then",
   but only when no comma comes before it. Statements not in the form are
   counted and left out.
3. **Halves.** The halves are made distinct on a normalised key (case, spacing
   and the final period folded). Each distinct half keeps how often it is an
   antecedent and a consequent, and its statements and papers.
4. **Embed.** Each distinct half is embedded one time with
   `text-embedding-3-large` (3,072 dimensions, the model of the corpus vectors)
   through the projection's embedder, into the Qdrant collection
   `phases_v2_term_halves`. The `projections` dataset (target
   `vector_term_halves`) is the ledger, so a half is never embedded two times,
   in any run. Before any call the run counts the tokens (tiktoken) and stops
   when the price is above its limit (USD 20 by default). A half that the
   ledger holds but Qdrant lost (a collection deleted or restored from an
   older copy) is embedded again when the run reads the vectors back, within
   what is left of the limit.
5. **Cluster.** L2-normalise; UMAP to 10 dimensions (cosine, 15 neighbours,
   `min_dist` 0); HDBSCAN (excess of mass). HDBSCAN does not force a point into
   a cluster: "no term applies yet" shows as noise, not as a bad cluster. A
   2-D UMAP (`min_dist` 0.1) gives the map.
6. **Describe.** Keywords are class-based TF-IDF (one document per cluster, the
   prompt's hedges removed); the handle is the top keywords. Central members
   are the members nearest the centroid in the original space.
7. **Relations.** Halves are nodes and statements are edges: each statement
   whose two halves are clustered is an edge from the antecedent's cluster to
   the consequent's. Edges count statements and distinct papers, and rank by
   papers, then statements. Self-loops (both halves in one cluster) are kept
   and marked.
8. **Merges and tree.** Clusters whose centroids are at cosine 0.90 or more are
   one term (closed under transitivity). Average linkage over the merged
   centroids, cut at cosine distances 0.25 and 0.40, gives parents that group
   two or more terms. Both come from geometry only: they are proposals for a
   reviewer, not is-a judgements.
9. **Kind.** A cluster is `methodological` when at least half of its members
   use words about how a study was done (model fit, regression, reliability,
   interviews), else `measurement` when half use words about instruments and
   scores, else `domain`. It is a word-list flag for review.
10. **Stability.** UMAP is random, so the run clusters again with seeds 1 and
    2. Each pair of seeds is scored on the points both clustered: the majority
    mapping in both directions and the adjusted Rand index. Each cluster gets
    the share of its members that the other seeds keep together, and each
    member the number of seeds that cluster it.
11. **Baseline.** The whole statements are clustered the same way, with the
    vectors search already has (`phases_v2_extracted_items`). Statements with
    no vector yet are counted and left out. With 15 or fewer statements that
    have a vector (a collection extracted but not projected yet), the
    baseline is skipped, its counts say why, and the halves result is written.

Cluster size counts paraphrases and repeated phrasings; the distinct papers
are the real support. Consequents often keep a pronoun subject ("they ..."), so
consequent clusters group by predicate and the subject is in the antecedent.

## Run it

The script, on the deployment, from `abi-phases/`:

```sh
# What the run reads and costs; writes nothing.
uv run abi run script src/phases_v2/term_clustering/run.py -- \
    --collection <collection id> --estimate

# Choose min_cluster_size: embed what is missing, cluster at each size,
# print the counts. Writes no result.
uv run abi run script src/phases_v2/term_clustering/run.py -- \
    --collection <collection id> --sweep 25 40 60 100

# The run. --snapshot pins the read (default: the current snapshot).
uv run abi run script src/phases_v2/term_clustering/run.py -- \
    --collection <collection id> --min-cluster-size 40
```

Add `--json` for JSON, `--model`, `--prompt-id` and `--chunker` for another
selection (the defaults are the coverage default model, the current
conditional prompt version and the declared chunker), and `--max-cost` for
another limit. Exit codes: 0 done, 2 a bad flag or a collection that cannot be
read, 3 above the cost limit, 4 a run with the same inputs is still running.
Any other error is raised with its traceback, and the run is marked `failed`.

The Dagster job `phases_v2_term_clustering` does the same run, with the
`TermClusteringConfig` fields (`collection_id`, and optionally `model_id`,
`prompt_id`, `chunker_id`, `min_cluster_size`, `snapshot`, `max_cost_usd`,
`requested_by`). Its tag `phases_v2/term_clustering` has a limit of 1 in
`.deploy/docker/dagster/dagster.yaml`, so the queue starts one clustering run
at a time.

## One run, one id

A run's id comes from the collection, the model, the prompt version, the
chunker, the parameters, the sha256 of the statements it read (item id and
text) and the sha256 of the item ids among them that have a sentence vector.
The snapshot fixes what is read; a later snapshot that holds the same
statements, with the same vectors, gives the same id. When more statements
get a vector (the projection caught up), the id changes and the baseline is
made again; the halves embed nothing again.

- When a run with the id has succeeded, a new call writes nothing and embeds
  nothing.
- When it is `running` and started less than 2 hours ago, a new call is
  refused (`RunInProgress`, exit 4): the Dagster queue limit does not cover
  the script. After 2 hours, a run whose process stopped without a status can
  be started again.
- A failed run is marked `failed` with its error. A new call with the same
  inputs runs it again; it deletes the clusters, members and relations of the
  earlier attempt before it writes its own.

`domain.plan_run` (the script's `--estimate`) gives the id, the counts and the
estimate before anything is written, for a caller that must show the cost
first. The estimate also counts the halves that the ledger holds but Qdrant
lost, because the run embeds them again. The plan keeps the cost of the
missing halves apart (`Plan.missing_estimate`): the run pays for those first,
then for the lost ones within what the limit leaves, so it counts each half
one time.

## Start a run from the app

A member starts a run in HealthyPhases → Terms → **Start a clustering run**
(`launch.py`, `app/term_runs.py`, routes in
`app/adapters/primary/TermRunsAPI.py`). The API never runs the clustering:

1. `GET /phases_v2/api/terms/estimate?collection_id=…&min_cluster_size=…`
   plans the run (reads only) and gives the counts (statements, distinct
   halves, new halves to embed), the price, the free memory and disk next to
   what the run needs, and why a start would be refused now.
2. `POST /phases_v2/api/terms/requests` with `collection_id`,
   `min_cluster_size` and the estimate's `snapshot` records a pending row in
   `term_cluster_requests`. `model_id`, `prompt_id` and `chunker_id` are
   optional (defaults as for the script); any other field is refused. The
   requester is the signed-in member. Any signed-in member may cluster any
   collection that is not archived, as for extraction runs.
3. The sensor `phases_v2_term_clustering_request_sensor` starts
   `phases_v2_term_clustering` for each pending request (the request id is the
   run key), at the request's snapshot. The op moves the request to running,
   then to succeeded with the run id it wrote, or to failed with the error.
4. A job that ends outside the op: `phases_v2_term_clustering_failure_sensor`
   (failed) and `phases_v2_term_clustering_cancel_sensor` (cancelled) call
   `launch.settle`. It ends only the job's own request: a pending one, or a
   running one whose `dagster_run_id` is the job's (a re-execute copies the
   tags, and fails at the start). When the request's run row has succeeded
   (the job failed after it wrote it), the request is marked succeeded.
5. A deploy stops a job with no end status, and no sensor sees it. At each
   tick the request sensor marks a request pending or running for more than
   2 hours failed, with "stopped without an end status"
   (`launch.expire_stale`); if its job then ends well, it is marked
   succeeded.

Refusals, before any row is written:

| Case | Status | Exception |
|---|---|---|
| The collection gives no statements in the form, or 15 distinct halves or fewer | 422 | `NothingToCluster` |
| Another clustering request is pending or running, or a run row is `running` (the script) | 409 | `ClusteringBusy` |
| The estimate is above USD 20 (the app cannot raise the limit) | 422 | `CostRefused` |
| Free memory or disk is below what the run needs | 503 | `ResourcesTooLow` |

What a run needs (`launch.needs`): memory 2 GiB plus 2 times the vectors it
holds (halves and statements with a sentence vector, 3,072 float32 values
each); disk 2 GiB plus 3 times the new vectors. For Solitude that is about
4.5 GB of memory. Free memory is `MemAvailable` (or the room under a cgroup
limit), free disk is that of the API's working folder: in production the API
and Dagster containers share the host's memory and disk. A pending or running
request older than 2 hours does not block a new one, as for run rows.

The same inputs give the same run id. A second start of a run that is queued
or running gives that request (200, `created: false`); a start of a run that
has succeeded gives the run and records nothing. A failed request is never
started again; a new start is a new request. `Launcher.submit` holds a lock
from the checks to the save, so two starts at the same time record one
request. The lock is per process; the API is one process in production, and
with more the Dagster tag limit still runs the jobs one after the other.

The estimate at a pinned snapshot is kept for 10 minutes from when the plan
was made (`launch.PlanCache`), so the start after an estimate does not read
the collection again.

## Expert decisions

On a half cluster's page in Terms, an expert records whether the cluster must
become an ontology term (`decisions.py`, `app/term_decisions.py`, routes in
`app/adapters/primary/TermDecisionsAPI.py`):

- `POST /phases_v2/api/terms/runs/<run_id>/clusters/<node>/decisions` with
  `decision` (`term`, `not_term`, `merge` or `unsure`), `merge_into` (with
  `merge` only: another half cluster or tree parent of the run), `label` (200
  characters at most), `definition` and `comment` (4,000 each). Any other
  field is refused (422). The expert is the signed-in member; the ABI API key
  is no person and records nothing (403). An unknown run or cluster is a 404.
- `GET …/clusters/<node>/decisions`: the current decision of each expert,
  the caller's own (`yours`) and the history, newest first.
- `GET /phases_v2/api/terms/runs/<run_id>/decisions`: the current decisions
  of the run and, per cluster, the count of each value, the summary (one
  value, or `mixed`) and the caller's own value, for the cluster table.
- `GET …/runs/<run_id>/decisions/export`: CSV, one row per current decision,
  with the cluster's handle, keywords and central members. A cell that a
  spreadsheet would read as a formula starts with `'`.

Each save adds a row to `term_cluster_decisions`: the latest row of each
expert on a cluster is the current decision, the earlier rows are its
history. Decisions name their run and are never copied: a new run has new
clusters and no decisions. A run that is cleared and made again
(`ResultStore.clear`) keeps its decisions. Decisions are not sent to
OntoChimp. The clusters of the baseline (`sentences`) take no decision.

## Datasets

All in namespace `phases_v2`, written only by upsert (`store.write_rows`).

| Dataset | One row per | Key |
|---|---|---|
| `term_cluster_runs` | run: inputs, snapshot, parameters, status, counts, embedding cost | `run_id` |
| `term_clusters` | cluster (`C<label>`, level 0) or tree parent (`L<level>:<n>`) of a variant | `run_id` + `variant` + `node` |
| `term_cluster_members` | distinct half or whole statement, with its cluster (NULL: noise), map x/y, statements and papers | `run_id` + `variant` + `member_id` |
| `term_cluster_relations` | edge between two half clusters, with its rank, statements and papers | `run_id` + `source` + `target` |
| `term_cluster_requests` | run started from the app: inputs, snapshot, estimate, planned and written run id, status | `request_id` |
| `term_cluster_decisions` | saved decision of an expert on a half cluster: value, merge target, label, definition, comment, time | `decision_id` |

`variant` is `halves` or `sentences` (the baseline). A half's `member_id` is
`identity.term_half_id` of its key; a statement's is its item id. From a
member, `statement_ids` lead to `extracted_items` (and so to chunks), and
`paper_ids` to `papers`. A level-0 cluster names its merged `term` and its tree
`parent`; a parent lists its level-0 `children`.

`counts` in a run holds the selection (`collection_papers`,
`ingested_papers`, `statements`, `unparsed`, `papers`, `chunks`, `halves`,
`antecedents`, `consequents`) and, per variant under `variants`, the clusters,
the clustered share, the paper spread, the kinds and the stability; for
`halves` also the relations, the merges and the tree. For `sentences`,
`without_vector` counts the statements left out, and `skipped` says why when
the baseline was not made. `embedding` holds the halves embedded by the run
(`embedded`), those embedded again because Qdrant lost them
(`embedded_again`), their tokens and their price.

## Resources

Measured on 64,000 points of 3,072 dimensions with 4 threads (2026-12-15): one
UMAP fit takes about 5 minutes (UMAP with a seed runs on one thread), HDBSCAN
about one minute, and the process stays under 2 GB during UMAP. A run makes 8
fits (3 seeds and the map, for both variants): about 45 minutes. In
production the Solitude run (63,582 halves) took 25 minutes. The halves'
vectors take about 800 MB in Qdrant.

## Layout

```
term_clustering/
├── interfaces.py      # parameters, inputs, value types and the ports
├── split.py           # the split of a statement into its halves (no scikit-learn or scipy)
├── domain.py          # halves, keywords, relations, merges, tree, kind, stability; the run
├── fakes.py           # in-memory ports for the tests
├── factory.py         # the real adapters, from the engine's services
├── launch.py          # a start from the app: estimate, refusals, requests
├── decisions.py       # an expert's decision: the checks, the current one per expert
├── run.py             # the hand-run script
└── adapters/secondary/
    ├── DatasetStatementSource.py  # the collection's statements at a pinned snapshot
    ├── DatasetResultStore.py      # the four datasets
    ├── DatasetRequestStore.py     # term_cluster_requests
    ├── DatasetDecisionStore.py    # term_cluster_decisions
    ├── ProcHostResources.py       # free memory and disk, from Linux
    ├── QdrantVectorReader.py      # vectors back from Qdrant, in batches
    ├── TiktokenCounter.py         # tokens for the estimate
    └── UmapHdbscan.py             # the numerics
```

Each file has its `_test.py`. `make test-terms` runs them.

## Results

### Solitude collection (2026-12-15)

Run `terms_fa7e3d7078cd6600` in production, status succeeded: collection
`aacfc69f-e1c9-4362-901b-d8af57cdccf8` (its one member is the PubMed query
`0144c4b9-1e28-432c-af95-7ff51fdeb829`), model `openai/gpt-4.1-mini`, prompt
`conditional_statement_06c299d1b873`, DuckLake snapshot 217591, default
parameters.

The run id rule changed after this run (it now holds the chunker and the
statements that have a sentence vector), so the same inputs give a new id.
The rows above stay under `terms_fa7e3d7078cd6600`; a run made with the new
code (after #1305 lands) gets its own id, embeds nothing (the ledger holds
every half) and takes about 25 minutes. Its selection is the same: production
had one chunker (`window_1_f3393a06007a`), every statement had a sentence
vector, and the stricter no-comma split changes none of the 47,986 items of
this model and prompt. 256 papers in the collection, 255 with statements: 35,589
statements from 5,069 chunks, 1 not in the form; 63,582 distinct halves
(29,305 used as antecedents, 34,301 as consequents).

Embedding the halves cost USD 0.11 (876,195 tokens). The sweep below embedded
them, so the run row records USD 0.00. The run took 25 minutes (4 CPUs, one
thread for each UMAP fit). A second run with the same inputs wrote no row and
embedded nothing.

**`min_cluster_size` 40**, chosen from this sweep of the halves (seed 42):

| min_cluster_size | clusters | clustered | papers per cluster: 1 / 2 / 3-5 / 6+ | largest three |
|---|---|---|---|---|
| 25 | 397 | 72% | 42 / 39 / 94 / 222 | 1,186 / 730 / 696 |
| 40 | 278 | 73% | 21 / 21 / 65 / 171 | 1,244 / 1,186 / 800 |
| 60 | 199 | 74% | 12 / 10 / 37 / 140 | 4,592 / 1,186 / 917 |
| 100 | 130 | 78% | 6 / 4 / 20 / 100 | 4,394 / 3,141 / 1,842 |
| 150 | 98 | 72% | 2 / 3 / 15 / 78 | 4,426 / 1,680 / 1,506 |

From 25 to 40 the single-paper clusters fell from 42 to 21 and the clustered
share stayed at 73%. From 60 up, HDBSCAN selected parent clusters: one blob
of more than 4,000 halves took in many topics. This is the same pattern as on
the full corpus, so the default stays 40.

| variant | points | clusters | clustered | papers per cluster: 1 / 2 / 3-5 / 6+ | in every seed | ARI (42-1, 42-2, 1-2) |
|---|---|---|---|---|---|---|
| sentences | 35,588 | 216 | 82% | 29 / 27 / 51 / 109 | 77% | 0.97, 0.98, 0.97 |
| halves | 63,582 | 278 | 73% | 21 / 21 / 65 / 171 | 67% | 0.87, 0.97, 0.83 |

Halves: cluster sizes 40 to 1,244 (median 118). The flags gave 264 domain, 8
methodological and 6 measurement clusters. Merges at 0.90 absorbed 3 clusters
(275 terms). The tree had 40 level-1 and 45 level-2 parents. The majority
mapping between seeds was 94 to 99%. Of the 35,588 statements in the form,
21,305 had both halves clustered. They gave 2,411 edges (273 self-loops):
383 edges had 2 or more papers, and 154 had 3 or more.

### Earlier results, from the offline scripts (#738)

**Full corpus (2026-11-12).** 46,426 conditionals of the current prompt
version and the default model, from 293 papers; 82,072 distinct halves
(USD 0.15 to embed). `min_cluster_size` 40, chosen from 15, 25, 40, 60 and
100: from 15 to 40 the single-paper clusters fell from 128 to 19 while the
clustered share stayed at 68%; from 60 up, HDBSCAN selected parent clusters
and two blobs of 6,272 and 4,221 halves took in the central topic and most of
the method talk.

| variant | points | clusters | clustered | papers per cluster: 1 / 2 / 3-5 / 6+ |
|---|---|---|---|---|
| sentences | 46,426 | 266 | 77% | 27 / 21 / 68 / 150 |
| halves | 82,072 | 331 | 68% | 19 / 23 / 62 / 227 |

Merges at 0.90 absorbed 3 clusters (328 terms: 306 domain, 15 methodological,
7 measurement); the tree had 58 level-1 and 52 level-2 parents; 552 edges
between two terms had 2 or more papers. Over seeds 42, 1 and 2 the majority
mapping was 97 to 99% and the adjusted Rand index 0.93 to 0.98; 62% of the
halves were clustered at every seed.

**26 papers (2026-09-24).** The first study, with two models: 9,414
conditionals, 162 sentence clusters (76% clustered) and 195 half clusters
(70%) at `min_cluster_size` 15.

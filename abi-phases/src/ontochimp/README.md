# ontochimp

Shows the terms that [OntoChimp](https://github.com/smithGit/OntoChimp) keeps for
one project key, in the Nexus app **OntoChimp Terms** (`ontochimp:terms`, see
`apps/terms/README.md`). Our backend calls OntoChimp, not the browser.

The module stores nothing: it has no dataset, no Dagster job and no history.

## Setting

| Name | Required | What |
| --- | --- | --- |
| `ONTOCHIMP_API_URL` | yes | The OntoChimp API origin, `https://…` (`http://` only on `localhost`, `127.0.0.1` or `::1`). A trailing `/` is removed. |

The module reads `ONTOCHIMP_API_URL` from the engine's secret service by name
(`.env` on a deployment). Do not write it in a config file, and do not write
`{{ secret.ONTOCHIMP_API_URL }}`: the engine stops at boot when a templated name
is not in `.env`. The repository is public, so the URL stays out of git.

```yaml
  - module: ontochimp
    enabled: true
```

Without the URL (or with a value that is not a valid URL), the engine starts, the
module logs `ontochimp is not configured: set ONTOCHIMP_API_URL`, `GET /settings`
says `configured: false` and the terms route answers 409.

## Routes

Under `/ontochimp/api`. Each route needs the Nexus session token (401 without it).

| Route | Answer |
| --- | --- |
| `GET /settings` | `{"configured": true, "missing": []}` or `{"configured": false, "missing": ["ONTOCHIMP_API_URL"]}` |
| `GET /projects/{project_key}/terms` | `{"project_key": 156, "count": 6, "models": [...], "terms": [{"term": "...", "found_by": {"<model>": true}}]}` |

`project_key` is a whole number from 1 to 2147483647. The model names come from
OntoChimp's answer (each key of a term other than `project_key` and `term_norm`),
in the order that they first occur, so a new OntoChimp model shows with no code
change. A model that OntoChimp does not report for a term is not in its
`found_by`. OntoChimp gives at most 6 terms for each key.

## Errors

Each error is `{"detail": "<clear message>"}`. The server logs the cause; no
message and no log line contains the OntoChimp URL.

| Case | Status |
| --- | --- |
| The key is not a whole number from 1 to 2147483647 | 422 |
| `ONTOCHIMP_API_URL` is not set | 409 |
| OntoChimp refused the request (its 422) | 422, with OntoChimp's detail (its messages joined when it is a list; the OntoChimp URL and host name removed) |
| OntoChimp did not answer in time: 10 s to connect, 30 s for each read, and 40 s from the start of the request to the end of the body | 504 |
| No connection, an OntoChimp 5xx or other status, a redirect, an answer that is not JSON, larger than 1 MiB or with the wrong shape | 502 |

## What it calls

Only `POST {ONTOCHIMP_API_URL}/ontochimp_retrieve_proj` with
`{"analysis_run_keys": [<key>]}`. The OntoChimp API has no authentication and
has routes that write to OntoChimp's database; this module never calls them. The
client has the one route path only (a test checks this), and it does not follow
redirects, because a redirect could lead to another host or another route.

## Code

```
ontochimp/
├── __init__.py                     # OntochimpConfiguration, ABIModule (secret lookup, warning, API mount)
├── factory.py                      # URL check, secret lookup by name, the terms lookup
├── domain/                         # ProjectTerms, Term, the parser, the key check, the errors
├── application/                    # the port (retrieve_project_terms) and TermsLookup
├── adapters/primary/terms_api.py   # the FastAPI router and the error mapping
├── adapters/secondary/ontochimp_http.py  # the OntoChimp client
├── apps/terms/                     # the Nexus app
└── tests/
```

## Tests

```bash
make test-ontochimp            # on fakes: a local HTTP server stands in for OntoChimp
ONTOCHIMP_API_URL=… make test-ontochimp-network   # read only: key 156 has 6 terms
```

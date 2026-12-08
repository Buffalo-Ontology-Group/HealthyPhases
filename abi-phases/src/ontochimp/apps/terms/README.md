# OntoChimp Terms app

Nexus catalog ID: `ontochimp:terms`. A user enters an OntoChimp project key and
sees the terms that OntoChimp keeps for it, with one column for each model that
OntoChimp ran and a found / not found mark for each term. It calls
`/ontochimp/api/*` (see the module README) with the user's Nexus session. The
browser never calls OntoChimp.

## Files

```
terms/
├── manifest.json      # catalog entry: name, description, category, icon (no right-pane agent)
├── index.html         # the form, the notice and the result card
├── css/app.css        # light and dark tokens, the form and the table
├── js/
│   ├── main.js        # entry point
│   ├── app.js         # reads the settings, loads the terms, shows errors and Try again
│   ├── api.js         # the only module that calls fetch: base URL, auth, error messages
│   ├── form.js        # the project key check
│   ├── terms.js       # the markup of a result: the key, the count and the table
│   └── ui.js          # esc(), messages
├── tests/             # node --test suites (*.cjs) and their small DOM stand-in
├── manifest_test.py   # catalog, serving and packaging checks
└── package.json       # marks js/ as ES modules for Node; not used by the browser
```

There is no build step and nothing loads from a CDN. `index.html` loads `js/main.js`
as a module and every import is relative, so the browser gets each file from
`/app-html/ontochimp/terms/...`.

## What it shows

- **Settings.** The page reads `GET /settings`. When `configured` is false, it shows
  "OntoChimp is not configured on this deployment. Ask an administrator." and the form
  stays disabled.
- **The form.** A **Project key** field (default 156) and **Load**. Enter also loads.
  The key must be a whole number from 1 to 2147483647; the app checks it before it
  sends the request. Nothing loads before the user asks.
- **Loading.** The button is disabled and the page shows "Loading…".
- **The result.** The key and the count, then one row for each term and one column for
  each model in `models`, in the order that the API gives. Each mark has a text label
  ("Found", "Not found", or "Not reported" when OntoChimp did not report that model for
  the term). With 0 terms: "No terms for this key." The page also says that OntoChimp
  gives at most 6 terms for each key.
- **Errors.** The API's `detail`, or a clear message for the status (401, 403, 404,
  409, 422, 502, 504), and **Try again**. For 401, 403 and 404 the app always uses
  its own message, which tells the user what to do (a 404 means that the ontochimp
  API is not mounted on the server). A key that is not valid also hides the result
  of the previous key. A 409 during a load shows the notice, and
  **Try again** reads the settings again.

Every value from the API (key, model names, terms) reaches the page through `esc()`.

## Tests

```bash
make test-ontochimp   # the module, this app included
make test             # everything
```

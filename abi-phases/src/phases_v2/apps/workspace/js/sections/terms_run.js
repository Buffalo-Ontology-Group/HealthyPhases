// Start a term clustering run from Terms, and follow it in Runs.
//
// The form shows the estimate first: the collection's statements, its distinct
// halves, the new halves to embed and their cost, and the free memory and
// disk. "Start the run" stays off until the estimate is shown and nothing
// refuses the run; a change of collection or size asks for a new estimate.
// The start sends back the estimate's snapshot, so the run reads what the
// member saw.
//
// The API records a request; Dagster starts the run. A run that is already
// queued, running or done is shown, not started again. The status shows in
// Runs (termRequestsCard); when the run ends, Terms adds it to its run picker
// (onDone).

import { phases } from '../api.js';
import {
  $, emptyRow, esc, fill, formatDate, formatNumber, helpHref, learnMore, message, requesterLabel, statusPill, tableHtml,
} from '../ui.js';

export const DEFAULT_SIZE = 40;
export const SIZE_RANGE = [2, 1000];
const ACTIVE = ['pending', 'running'];
const gb = (bytes) => `${(Number(bytes || 0) / 1e9).toFixed(1)} GB`;
// A price above zero but under a cent is not shown as USD 0.00.
export const usd = (value) => {
  const amount = Number(value || 0);
  return amount > 0 && amount < 0.005 ? 'under USD 0.01' : `USD ${amount.toFixed(2)}`;
};

// The button for the run picker's row.
export const startButtonHtml = () => '<button id="terms-start" type="button" aria-controls="terms-start-card" aria-expanded="false">Start a clustering run</button>';

// The form, under the run picker. Hidden until the button opens it.
export const startCardHtml = () => `
  <section class="card" id="terms-start-card" hidden aria-labelledby="terms-start-title">
    <div class="card-head"><div><h2 id="terms-start-title" tabindex="-1">Start a clustering run</h2>
      <p class="hint">Clusters the “If X, then Y.” statements of a collection, from the current conditional prompt version and the default model. One run works at a time.</p></div>
      <div class="row">${learnMore('terms', 'start-a-run', 'starting a clustering run')}<button id="terms-start-close" type="button">Close</button></div></div>
    <div class="grid">
      <div><label for="terms-start-collection">Collection</label><select id="terms-start-collection"></select></div>
      <div><label for="terms-start-size">Smallest cluster size</label><input id="terms-start-size" type="number" inputmode="numeric" min="${SIZE_RANGE[0]}" max="${SIZE_RANGE[1]}" step="1" value="${DEFAULT_SIZE}">
        <p class="hint">A group of fewer halves stays noise. ${DEFAULT_SIZE} is the default.</p></div>
    </div>
    <div class="row actions"><button id="terms-start-estimate" type="button" class="primary">Show the estimate</button><span class="hint">The estimate reads the whole collection: it can take a minute.</span></div>
    <dl id="terms-start-summary" class="details" hidden></dl>
    <p id="terms-start-message" class="msg" role="status"></p>
    <div class="row actions"><button id="terms-start-submit" type="button" disabled>Start the run</button><a id="terms-start-follow" href="#/runs" hidden>Follow it in Runs</a><a id="terms-start-open" href="#/terms" hidden>Open the run</a></div>
  </section>`;

// What the member reads before the start.
export function estimateRows(e) {
  const lost = e.halves_lost ? ` (${formatNumber(e.halves_lost)} of them lost by the vector store)` : '';
  return [
    ['Papers', `${formatNumber(e.papers)} with statements, of ${formatNumber(e.collection_papers)} in the collection`],
    ['Statements', `${formatNumber(e.statements - e.unparsed)} in the “If X, then Y.” form${e.unparsed ? `, ${formatNumber(e.unparsed)} others left out` : ''}`],
    ['Distinct halves', formatNumber(e.halves)],
    ['New halves to embed', `${formatNumber(e.halves_to_embed)}${lost}`],
    ['Cost', `${usd(e.usd)} (limit ${usd(e.max_usd)})`],
    ['Memory', `${gb(e.memory_needed)} needed, ${gb(e.memory_free)} free`],
    ['Disk', `${gb(e.disk_needed)} needed, ${gb(e.disk_free)} free`],
  ];
}

export const detailsHtml = (rows) => rows.map(([key, value]) => `<dt>${esc(key)}</dt><dd>${esc(value)}</dd>`).join('');

// Whole numbers in range only: anything else is said before a call.
export function sizeProblem(text) {
  const value = String(text ?? '').trim();
  if (!/^\d+$/.test(value)) return 'Give the smallest cluster size as a whole number.';
  const size = Number(value);
  if (size < SIZE_RANGE[0] || size > SIZE_RANGE[1]) return `Give a smallest cluster size from ${SIZE_RANGE[0]} to ${SIZE_RANGE[1]}.`;
  return '';
}

// Binds the button and the form; Terms puts startButtonHtml() and startCardHtml()
// in its page. `onDone(runId)` runs when a run started here ends with success,
// `collection()` names the collection to offer first (the open run's), and
// `active()` says whether Terms is open, for the status checks.
export function createStartPanel(ctx, { onDone = () => {}, collection = () => '', active = () => true } = {}) {
  const state = { open: false, collections: [], estimate: null, request: null, version: 0, polling: false };
  const inputs = () => ({ collection_id: $('terms-start-collection').value, min_cluster_size: $('terms-start-size').value.trim() });

  function setOpen(open) {
    state.open = open;
    $('terms-start-card').hidden = !open;
    $('terms-start').setAttribute('aria-expanded', String(open));
  }

  // A new collection or size makes the shown estimate wrong: ask again.
  function clearEstimate() {
    state.version += 1;
    state.estimate = null;
    $('terms-start-summary').hidden = true;
    $('terms-start-summary').innerHTML = '';
    $('terms-start-submit').disabled = true;
    $('terms-start-open').hidden = true;
    message('terms-start-message');
  }

  async function open(collectionId = '') {
    setOpen(true);
    if (!state.estimate) $('terms-start-submit').disabled = true;
    $('terms-start-title').focus();
    if (!state.collections.length) {
      try {
        state.collections = (await phases('/collections?counts=false')).collections;
      } catch (error) {
        message('terms-start-message', `Could not load the collections: ${error.message}`, 'bad');
        return;
      }
    }
    const chosen = collectionId || $('terms-start-collection').value;
    fill($('terms-start-collection'), state.collections, 'collection_id', (c) => c.name, chosen ? [chosen] : undefined);
    if (!state.collections.length) message('terms-start-message', 'There is no collection yet. Make one in Collections first.', 'warn');
  }

  function close() {
    setOpen(false);
    $('terms-start').focus();
  }

  function showRequest(request, text) {
    state.request = request;
    $('terms-start-follow').hidden = !request;
    if (request) $('terms-start-follow').href = ctx.href('runs');
    message('terms-start-message', text, 'ok');
  }

  function showDone(runId, text) {
    $('terms-start-open').hidden = false;
    $('terms-start-open').href = ctx.href('terms', [runId]);
    message('terms-start-message', text, 'ok');
  }

  async function estimate() {
    const values = inputs();
    if (!values.collection_id) { message('terms-start-message', 'Choose a collection.', 'bad'); return; }
    const problem = sizeProblem(values.min_cluster_size);
    if (problem) { message('terms-start-message', problem, 'bad'); return; }
    clearEstimate();
    const version = state.version;
    message('terms-start-message', 'Reading the collection…');
    const query = new URLSearchParams(values).toString();
    const e = await phases(`/terms/estimate?${query}`);
    if (version !== state.version) return;
    state.estimate = e;
    $('terms-start-summary').innerHTML = detailsHtml(estimateRows(e));
    $('terms-start-summary').hidden = false;
    if (e.request) {
      showRequest(e.request, `This run is ${e.request.status} already (requested by ${requesterLabel(e.request)}). Follow it in Runs.`);
    } else if (e.run_status === 'succeeded') {
      showDone(e.run_id, 'A run with these settings exists already. Open it.');
    } else if (e.refusal) {
      message('terms-start-message', e.refusal, 'bad');
    } else {
      message('terms-start-message', `Ready to start. Cost: ${usd(e.usd)}.`, 'ok');
      $('terms-start-submit').disabled = false;
    }
  }

  async function submit() {
    const e = state.estimate;
    if (!e) return;
    const version = state.version;
    const answer = await phases('/terms/requests', {
      method: 'POST',
      body: { ...inputs(), min_cluster_size: Number(inputs().min_cluster_size), snapshot: e.snapshot },
    });
    if (version !== state.version) return;
    $('terms-start-submit').disabled = true;
    if (!answer.created && answer.run_status === 'succeeded') {
      showDone(answer.run_id, 'A run with these settings exists already. Open it.');
      return;
    }
    showRequest(answer.request, answer.created
      ? 'The run is queued. Its status shows in Runs; Terms adds it to the run list when it ends.'
      : `This run is ${answer.request?.status || 'queued'} already. Follow it in Runs.`);
    ctx.toast?.(answer.created ? 'Clustering run queued.' : 'This clustering run exists already.');
  }

  // Called every few seconds while Terms is open.
  async function poll() {
    const request = state.request;
    if (!request || !ACTIVE.includes(request.status) || state.polling) return;
    state.polling = true;
    try {
      const now = await phases(`/terms/requests/${encodeURIComponent(request.request_id)}`);
      if (state.request?.request_id !== request.request_id) return;
      if (now.status === 'succeeded') {
        // The run list is read again first: if that fails, the request stays
        // active and the next poll tries again, so the picker gets the run.
        await onDone(now.run_id);
        if (state.request?.request_id !== request.request_id) return;
        state.request = now;
        if (state.open) showDone(now.run_id, 'The run has ended. Open it.');
        return;
      }
      state.request = now;
      if (now.status === 'failed') {
        message('terms-start-message', `The run failed: ${now.error || 'no reason was recorded'}. See Runs.`, 'bad');
      }
    } catch (_error) {
      // The next poll tries again; Runs shows the status as well.
    } finally {
      state.polling = false;
    }
  }

  // Each button is off while its call runs, and a failure shows in the form.
  // Start stays off after a start, or a refusal: a new estimate turns it on.
  async function press(button, work, { keepOff = false } = {}) {
    button.disabled = true;
    try {
      await work();
    } catch (error) {
      message('terms-start-message', error?.message || String(error), 'bad');
    } finally {
      if (!keepOff) button.disabled = false;
    }
  }

  $('terms-start').addEventListener('click', () => (state.open ? close() : open(collection())));
  $('terms-start-close').addEventListener('click', close);
  $('terms-start-estimate').addEventListener('click', () => press($('terms-start-estimate'), estimate));
  $('terms-start-submit').addEventListener('click', () => press($('terms-start-submit'), submit, { keepOff: true }));
  $('terms-start-collection').addEventListener('change', clearEstimate);
  $('terms-start-size').addEventListener('input', clearEstimate);
  ctx.every(10000, () => { if (active() && !document.hidden) poll(); });

  return { state, open, close, estimate, submit, poll, clearEstimate };
}

// ---- Runs: the clustering requests ----

export const termRequestsCardHtml = () => `
  <section class="card" id="run-terms-card">
    <div class="card-head"><div><h2>Term clustering runs</h2><p class="hint">Started from Terms. One runs at a time; a run that ends shows in Terms.</p></div>${learnMore('runs', 'term-clustering', 'term clustering runs')}</div>
    <p id="run-terms-message" class="msg" role="status"></p>
    ${tableHtml('run-terms', ['Collection', 'Status', 'Smallest cluster size', 'Estimate', 'Requested by'], 'Term clustering runs')}
  </section>`;

export function termRequestRows(requests, href) {
  if (!requests.length) return emptyRow(5, 'No term clustering runs yet. Start one from Terms.', [helpHref('terms', 'start-a-run'), 'How to start one']);
  return requests.map((r) => {
    const name = r.collection_name || 'Archived or unknown collection';
    const collection = r.status === 'succeeded' ? `<a class="row-link" href="${esc(href('terms', [r.run_id]))}">${esc(name)}</a>` : esc(name);
    const estimate = r.estimate || {};
    const error = r.status === 'failed' && r.error ? `<small>${esc(r.error)}</small>` : '';
    return `<tr><td>${collection}<small>Submitted ${esc(formatDate(r.requested_at))}</small></td><td>${statusPill(r.status)}${error}</td>`
      + `<td>${esc(formatNumber(r.min_cluster_size))}</td><td>${esc(`${usd(estimate.usd)} · ${formatNumber(estimate.halves)} halves`)}</td><td>${esc(requesterLabel(r))}</td></tr>`;
  }).join('');
}

// Fills the card; `owner` is Runs' Mine or Everyone's.
// Reads only: the caller shows the answer with showTermRequests, if it is
// still the latest one (an answer for Everyone's must not land under Mine).
export async function loadTermRequests(owner) {
  try {
    const { requests } = await phases(`/terms/requests?limit=20&owner=${encodeURIComponent(owner)}`);
    return { requests };
  } catch (error) {
    return { error };
  }
}

export function showTermRequests({ requests, error }, href) {
  if (error) {
    message('run-terms-message', `Could not load the term clustering runs: ${error.message}`, 'bad');
    return;
  }
  $('run-terms').innerHTML = termRequestRows(requests, href);
  message('run-terms-message');
}

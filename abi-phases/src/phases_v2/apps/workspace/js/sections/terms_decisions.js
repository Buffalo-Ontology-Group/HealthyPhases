// Expert decisions on term clusters: the Decision card of a half cluster's
// page, the Decision column and filter of the cluster table, and the CSV
// export of a run's decisions.
//
// Each save adds a decision: the latest one of each expert is current, and the
// earlier ones stay in the history. The expert is the signed-in member. A
// label, a definition and a comment are user text: they reach the page through
// esc() only.

import { fetchBlob, phases, PREFIXES, saveBlob } from '../api.js';
import { $, action, esc, formatDate, latest, learnMore, message } from '../ui.js';

export const DECISION_TITLES = { term: 'Term', not_term: 'Not a term', merge: 'Merge', unsure: 'Unsure' };
const CHOICE_TITLES = { term: 'Term', not_term: 'Not a term', merge: 'Merge into another cluster', unsure: 'Unsure' };
export const DECISION_VALUES = Object.keys(DECISION_TITLES);
const TONES = { term: 'ok', not_term: 'bad', merge: 'progress', unsure: 'warn' };
// The cluster table's Decision filter.
export const DECISION_FILTERS = [
  ['', 'All decisions'], ['none', 'No decision yet'], ['not_mine', 'Not decided by you'],
  ...DECISION_VALUES.map((value) => [value, DECISION_TITLES[value]]), ['mixed', 'Experts disagree'],
];
// What the form takes, as the API checks it.
export const LIMITS = { label: 200, definition: 4000, comment: 4000 };

const pill = (value, text = DECISION_TITLES[value] || value) => `<span class="pill ${TONES[value] || 'neutral'}">${esc(text)}</span>`;

// ---- The cluster table ----

// Whether a cluster's decisions (`summary`, from GET /decisions; undefined
// when no expert has decided) match the filter. A value keeps the clusters
// for which at least one expert chose it.
export function matchesDecision(summary, filter = '') {
  if (!filter) return true;
  if (filter === 'none') return !summary;
  if (filter === 'not_mine') return !summary?.yours;
  if (filter === 'mixed') return summary?.summary === 'mixed';
  return Boolean(summary?.counts?.[filter]);
}

// The Decision cell: each value with its number of experts, the merge
// targets, and the caller's own value when experts disagree.
export function decisionCell(summary, link) {
  if (!summary) return '<span class="muted">—</span>';
  const counts = summary.counts || {};
  const pills = DECISION_VALUES.filter((value) => counts[value]).map((value) => {
    const text = counts[value] > 1 ? `${DECISION_TITLES[value]} (${counts[value]})` : DECISION_TITLES[value];
    const into = value === 'merge' && summary.merge_into?.length
      ? ` into ${summary.merge_into.map((node) => `<a href="${esc(link(node))}">${esc(node)}</a>`).join(', ')}` : '';
    return `${pill(value, text)}${into}`;
  });
  const yours = summary.summary === 'mixed' && summary.yours ? `<small>You: ${esc(DECISION_TITLES[summary.yours])}</small>` : '';
  return `${pills.join(' ')}${yours}`;
}

// ---- A cluster's page ----

export const decisionCardHtml = () => `
  <section class="card" id="terms-decision-card" hidden aria-labelledby="terms-decision-title">
    <div class="card-head"><div><h2 id="terms-decision-title">Decision</h2>
      <p class="hint">Must this cluster become an ontology term? Your latest decision is your current one; the earlier ones stay in the history.</p></div>
      ${learnMore('terms', 'decisions', 'decisions on a cluster')}</div>
    <form id="terms-decision-form" class="stack" novalidate>
      <fieldset class="term-choices"><legend>Your decision</legend>
        ${DECISION_VALUES.map((value) => `<label class="check"><input type="radio" name="terms-decision" id="terms-decision-${value}" value="${value}"><span>${esc(CHOICE_TITLES[value])}</span></label>`).join('')}
      </fieldset>
      <div id="terms-decision-merge-row" hidden><label for="terms-decision-merge-into">Merge into</label><select id="terms-decision-merge-into"></select>
        <p class="hint">Merge candidates come first.</p></div>
      <div><label for="terms-decision-label">Label</label><input id="terms-decision-label" maxlength="${LIMITS.label}" placeholder="The name of the term"></div>
      <div><label for="terms-decision-definition">Definition</label><textarea id="terms-decision-definition" class="short" maxlength="${LIMITS.definition}"></textarea></div>
      <div><label for="terms-decision-comment">Comment</label><textarea id="terms-decision-comment" class="short" maxlength="${LIMITS.comment}"></textarea></div>
      <div class="row actions"><button id="terms-decision-save" type="submit" class="primary">Save decision</button></div>
    </form>
    <p id="terms-decision-message" class="msg" role="status"></p>
    <h3>Decisions of all experts</h3>
    <div id="terms-decisions-current"></div>
    <details class="term-history"><summary id="terms-decisions-history-summary">History</summary><div id="terms-decisions-history"></div></details>
  </section>`;

// One decision: its value, its label, who made it and when, its definition
// and its comment.
export function decisionHtml(d, link) {
  const who = d.decided_by_you ? 'You' : (d.decided_by_name || 'A member');
  const into = d.decision === 'merge' && d.merge_into
    ? ` into <a href="${esc(link(d.merge_into))}">${esc(d.merge_into)}${d.merge_into_handle ? ` · ${esc(d.merge_into_handle)}` : ''}</a>` : '';
  return `<li>${pill(d.decision)}${into}${d.label ? ` <strong>${esc(d.label)}</strong>` : ''}`
    + ` <span class="muted">· ${esc(who)} · ${esc(formatDate(d.decided_at))}</span>`
    + `${d.definition ? `<p class="term-definition"><span class="term-side">Definition</span> ${esc(d.definition)}</p>` : ''}`
    + `${d.comment ? `<p class="term-comment"><span class="term-side">Comment</span> ${esc(d.comment)}</p>` : ''}</li>`;
}

export function decisionsHtml(decisions, link, empty) {
  return decisions.length ? `<ul class="term-decisions">${decisions.map((d) => decisionHtml(d, link)).join('')}</ul>` : `<p class="muted">${esc(empty)}</p>`;
}

// The merge targets: the merge candidates first, then the other clusters by
// number. `clusters` are the run's half clusters (level 0).
export function mergeChoices(cluster, clusters, chosen = '') {
  const candidates = cluster.merged_with.map((m) => m.node);
  const others = clusters.filter((c) => c.level === 0 && c.node !== cluster.node && !candidates.includes(c.node)).map((c) => c.node);
  const byNode = Object.fromEntries(clusters.map((c) => [c.node, c]));
  const nodes = [...candidates, ...others];
  if (chosen && !nodes.includes(chosen)) nodes.unshift(chosen);
  const name = (node) => (byNode[node]?.handle ? `${node} · ${byNode[node].handle}` : node);
  return `<option value="">Choose a cluster</option>${nodes.map((node) => `<option value="${esc(node)}"${node === chosen ? ' selected' : ''}>${esc(candidates.includes(node) ? `${name(node)} (merge candidate)` : name(node))}</option>`).join('')}`;
}

// The Decision card's controller. `runPath(suffix)` gives the open run's API
// path, `clusters()` its half clusters, `link(node)` a cluster's page, and
// `onSaved()` runs after each save.
//
// Save is enabled only when the form shows the open cluster's values: while
// another cluster loads, or when its decisions could not be read, the form is
// empty and Save is disabled. Thus the values of one cluster never go to
// another.
export function createDecisionPanel({ runPath, clusters, link, onSaved = () => {} }) {
  const guard = latest();
  let cluster = null;
  let ready = false;

  const path = () => runPath(`/clusters/${encodeURIComponent(cluster.node)}/decisions`);
  const chosen = () => DECISION_VALUES.find((value) => $(`terms-decision-${value}`).checked) || '';
  const showMerge = () => { $('terms-decision-merge-row').hidden = chosen() !== 'merge'; };

  function render(data) {
    $('terms-decisions-current').innerHTML = decisionsHtml(data.current || [], link, 'No expert has decided on this cluster yet.');
    const history = data.history || [];
    const decisions = `${history.length} ${history.length === 1 ? 'decision' : 'decisions'}`;
    $('terms-decisions-history-summary').textContent = data.history_more ? `History (the latest ${decisions})` : `History (${decisions})`;
    $('terms-decisions-history').innerHTML = decisionsHtml(history, link, 'No decision yet.');
  }

  function setReady(value) {
    ready = value;
    $('terms-decision-save').disabled = !value;
  }

  // The form with no value.
  function clear() {
    for (const value of DECISION_VALUES) $(`terms-decision-${value}`).checked = false;
    for (const id of ['terms-decision-label', 'terms-decision-definition', 'terms-decision-comment']) $(id).value = '';
    $('terms-decision-merge-into').replaceChildren();
    showMerge();
  }

  // The clusters to merge into. When the run's clusters cannot be read, the
  // merge candidates and the caller's target stay to choose from.
  async function mergeTargets(token, chosen) {
    let all = [];
    try {
      all = (await clusters()).clusters || [];
    } catch (error) {
      if (!guard.is(token)) return;
      message('terms-decision-message', `Could not load the other clusters to merge into: ${error.message}`, 'bad');
    }
    if (!guard.is(token)) return;
    $('terms-decision-merge-into').innerHTML = mergeChoices(cluster, all, chosen);
  }

  // The form starts from the caller's current decision, or empty.
  async function fill(token, yours) {
    for (const value of DECISION_VALUES) $(`terms-decision-${value}`).checked = yours?.decision === value;
    $('terms-decision-label').value = yours?.label || '';
    $('terms-decision-definition').value = yours?.definition || '';
    $('terms-decision-comment').value = yours?.comment || '';
    showMerge();
    await mergeTargets(token, yours?.merge_into || '');
    if (guard.is(token)) setReady(true);
  }

  async function show(c) {
    const token = guard.next();
    cluster = c;
    setReady(false);
    clear();
    message('terms-decision-message');
    // Only a half cluster is a candidate term: the baseline takes no decision.
    $('terms-decision-card').hidden = !c || c.variant !== 'halves';
    if ($('terms-decision-card').hidden) return;
    $('terms-decisions-current').innerHTML = '<p class="muted">Loading the decisions...</p>';
    $('terms-decisions-history-summary').textContent = 'History';
    $('terms-decisions-history').replaceChildren();
    let data;
    try {
      data = await phases(path());
    } catch (error) {
      if (!guard.is(token)) return;
      $('terms-decisions-current').replaceChildren();
      const reason = /[.!?]$/.test(error.message) ? error.message : `${error.message}.`;
      message('terms-decision-message', `Could not load the decisions: ${reason} Open the cluster again to decide on it.`, 'bad');
      return;
    }
    if (!guard.is(token)) return;
    render(data);
    await fill(token, data.yours);
  }

  async function save() {
    if (!ready) return;
    const decision = chosen();
    if (!decision) {
      message('terms-decision-message', 'Choose a decision: Term, Not a term, Merge into another cluster or Unsure.', 'bad');
      return;
    }
    const body = {
      decision,
      label: $('terms-decision-label').value,
      definition: $('terms-decision-definition').value,
      comment: $('terms-decision-comment').value,
    };
    if (decision === 'merge') {
      body.merge_into = $('terms-decision-merge-into').value;
      if (!body.merge_into) {
        message('terms-decision-message', 'Choose the cluster to merge this cluster into.', 'bad');
        return;
      }
    }
    const saved = cluster;
    const url = path();
    await action($('terms-decision-save'), 'terms-decision-message', async () => {
      const data = await phases(url, { method: 'POST', body });
      onSaved();
      if (cluster !== saved) return;
      render(data);
      message('terms-decision-message', 'Decision saved.', 'ok');
    });
    // The action enables Save again; another cluster may have opened since.
    $('terms-decision-save').disabled = !ready;
  }

  $('terms-decision-form').addEventListener('submit', (event) => { event.preventDefault(); return save(); });
  for (const value of DECISION_VALUES) $(`terms-decision-${value}`).addEventListener('change', showMerge);

  return { show, save };
}

// The CSV of a run's current decisions.
export async function downloadDecisions(runPath, runId) {
  const blob = await fetchBlob(`${PREFIXES.phases}${runPath('/decisions/export')}`, { accept: 'text/csv' });
  saveBlob(blob, `healthyphases-term-decisions-${String(runId).replace(/[^0-9A-Za-z_-]/g, '').slice(0, 40) || 'run'}.csv`);
}

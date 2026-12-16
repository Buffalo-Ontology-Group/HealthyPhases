// Terms: the term clustering runs of a collection, for an expert to read.
//
// #/terms opens the latest succeeded run. #/terms/<run_id>/<view> shows one
// view of a run (overview, map, clusters, relations, noise, baseline, about),
// and #/terms/<run_id>/clusters/<node>?variant=sentences opens one cluster.
// From a cluster, each statement links to its paper at its chunk in Results.
// On a half cluster's page, an expert records a decision (terms_decisions.js);
// the cluster table shows and filters the decisions, and exports them as CSV.
//
// A run's rows never change once it has succeeded, so what was read for a run
// is kept while the app is open.

import { phases } from '../api.js';
import {
  $, action, emptyRow, esc, fill, formatDate, formatNumber, helpHref, latest, learnMore, message, statusPill,
} from '../ui.js';
import {
  DECISION_FILTERS, createDecisionPanel, decisionCardHtml, downloadDecisions,
} from './terms_decisions.js';
import { createMap } from './terms_map.js';
import { createStartPanel, startButtonHtml, startCardHtml } from './terms_run.js';
import {
  KIND_TITLES, SUPPORT_BINS, VARIANT_TITLES, VIEW_TITLES, VIEWS, baselineRows, clusterName, clusterRows, filterClusters,
  memberRows, pageLabel, parameterRows, percent, relationRows, runLabel, selectionRows, sizeChart, sortClusters,
  spreadChart, statTiles, statementsHtml,
} from './terms_render.js';

const PAGE = 50;
// A count with its noun, the number with thousands separators.
const count = (n, one, many = `${one}s`) => `${formatNumber(n)} ${Number(n) === 1 ? one : many}`;
const MEMBERS_SHOWN = 50;
const PAPERS_SHOWN = 20;
const RELATIONS_SHOWN = 200;
const LIMITS = [
  'A cluster groups halves that are close in meaning. It is a candidate term, not a term: an expert decides.',
  'Size counts paraphrases and repeated wording. The number of distinct papers is the real support.',
  'Consequents often keep a pronoun subject (“they …”), so consequent clusters group by what is said, and the subject is in the antecedent.',
  'Noise is a half that no cluster took. It means “no term applies yet”, not an error.',
  'Merges (centroids at cosine 0.90 or more) and the tree come from geometry only. They are proposals, not “is a” relations.',
  'The kind (domain, method, measurement) is a word-list flag for review.',
  'UMAP is random: stability says how much of a cluster two other seeds keep together.',
  'The run reads one collection, one model and one prompt version at one snapshot. Statements added later are not in it.',
];

const tab = (view) => `<a id="terms-tab-${view}" href="#/terms">${esc(VIEW_TITLES[view])}</a>`;
const view = (name, body) => `<div id="terms-view-${name}" class="stack" hidden>${body}</div>`;
const sortHead = (key, title) => `<th scope="col" id="terms-th-${key}"><button type="button" class="th-sort" data-sort="${key}">${esc(title)}</button></th>`;

const template = () => `
  <header class="page-head"><p class="eyebrow">Explore · Term clusters</p><h1 tabindex="-1">Terms</h1>
    <p class="lede">Read how the “If X, then Y.” statements of a collection group into clusters: candidate terms, the papers behind each, and how they relate. ${learnMore('terms', '', 'Terms')}</p></header>
  <section class="card">
    <div class="row"><label for="terms-run" class="inline">Run</label><select id="terms-run" class="grow"></select>${startButtonHtml()}${learnMore('terms', 'runs', 'term clustering runs')}</div>
    <p id="terms-run-summary" class="hint"></p>
    <p id="terms-message" class="msg" role="status"></p>
  </section>
  ${startCardHtml()}
  <nav class="tabs" id="terms-tabs" aria-label="Term views">${VIEWS.map(tab).join('')}</nav>
  ${view('overview', `
    <section class="card"><div class="card-head"><div><h2>Islands, not fog</h2><p class="hint">Most halves fall into dense clusters. What fits no cluster stays as noise instead of being forced into one.</p></div>${learnMore('terms', 'overview', 'the overview')}</div>
      <div id="terms-tiles"></div></section>
    <div class="grid">
      <section class="card"><h2>Papers per cluster</h2><p class="hint">How many clusters rest on one paper, two, three to five, or six and more.</p><div id="terms-spread"></div></section>
      <section class="card"><h2>Cluster sizes</h2><p class="hint">A few large clusters, then a long tail of small ones.</p><div id="terms-sizes"></div></section>
    </div>`)}
  ${view('map', `
    <section class="card"><div class="card-head"><div><h2>Map</h2><p class="hint">Each point is a half, placed by meaning. Its colour is the number of papers behind its cluster; grey points are noise.</p></div>${learnMore('terms', 'map', 'the map')}</div>
      <div class="row"><label for="terms-map-variant" class="inline">Points</label><select id="terms-map-variant" class="auto"><option value="halves">Halves</option><option value="sentences">Statements</option></select>
        <button id="terms-map-reset" type="button" class="small">Reset view</button><span class="hint">Scroll or + and − to zoom, drag to move, click a point to open its cluster.</span></div>
      <ul id="terms-map-legend" class="viz-legend"></ul>
      <div class="terms-map-wrap"><canvas id="terms-map" tabindex="0" aria-label="Map of the clusters. Use the Clusters tab for the same clusters as a table."></canvas><div id="terms-map-tip" class="viz-tip" hidden></div></div>
      <p id="terms-map-message" class="msg" role="status"></p></section>`)}
  ${view('clusters', `
    <section class="card"><div class="card-head"><h2>Clusters</h2><div class="row">${learnMore('terms', 'clusters', 'the cluster table')}<button id="terms-decisions-export" type="button" class="small">Download decisions (CSV)</button></div></div>
      <form id="terms-cluster-filters" class="row" role="search">
        <label for="terms-q" class="sr-only">Find clusters</label><input id="terms-q" type="search" class="grow" maxlength="200" placeholder="Words, keywords or cluster number">
        <label for="terms-kind" class="inline">Kind</label><select id="terms-kind" class="auto"><option value="">All kinds</option>${Object.entries(KIND_TITLES).map(([k, t]) => `<option value="${k}">${t}</option>`).join('')}</select>
        <label for="terms-level" class="inline">Show</label><select id="terms-level" class="auto"><option value="0">Clusters</option><option value="1">Tree parents, level 1</option><option value="2">Tree parents, level 2</option><option value="all">Clusters and tree parents</option></select>
        <label for="terms-decision-filter" class="inline">Decision</label><select id="terms-decision-filter" class="auto">${DECISION_FILTERS.map(([value, title]) => `<option value="${value}">${esc(title)}</option>`).join('')}</select>
      </form>
      <p id="terms-clusters-summary" class="msg" role="status"></p>
      <p id="terms-decisions-message" class="msg" role="status"></p>
      <p id="terms-decisions-export-message" class="msg" role="status"></p>
      <div class="table-wrap wide-table"><table><caption class="sr-only">Clusters of this run</caption><thead><tr>${sortHead('node', 'Cluster')}${sortHead('size', 'Size')}${sortHead('statements', 'Statements')}${sortHead('papers', 'Papers')}<th scope="col">Kind</th>${sortHead('stability', 'Stability')}<th scope="col">Merged or parent</th><th scope="col">Decision</th></tr></thead><tbody id="terms-clusters"></tbody></table></div>
    </section>`)}
  ${view('relations', `
    <section class="card"><div class="card-head"><div><h2>Relations</h2><p class="hint">Each statement links the cluster of its X to the cluster of its Y. Strongest first: papers, then statements.</p></div>${learnMore('terms', 'relations', 'relations')}</div>
      <div class="row"><label for="terms-min-papers" class="inline">At least</label><select id="terms-min-papers" class="auto">${[1, 2, 3, 5, 10].map((n) => `<option value="${n}"${n === 2 ? ' selected' : ''}>${count(n, 'paper')}</option>`).join('')}</select>
        <label class="check"><input id="terms-self-loops" type="checkbox"><span>Show links within one cluster</span></label></div>
      <p id="terms-relations-summary" class="msg" role="status"></p>
      <div class="table-wrap wide-table"><table><caption class="sr-only">Relations between clusters</caption><thead><tr><th scope="col" class="narrow">Rank</th><th scope="col">If (X)</th><th scope="col">then (Y)</th><th scope="col">Papers</th><th scope="col">Statements</th><th scope="col"><span class="sr-only">Actions</span></th></tr></thead><tbody id="terms-relations"></tbody></table></div>
      <div class="row center"><button id="terms-relations-more" type="button" hidden>Show all relations</button></div>
    </section>
    <section class="card" id="terms-relation-card" hidden><h2 id="terms-relation-title" tabindex="-1">Statements</h2><div id="terms-relation-body"></div>
      <div class="pager"><button id="terms-relation-prev" type="button" disabled>Previous</button><span id="terms-relation-label"></span><button id="terms-relation-next" type="button" disabled>Next</button></div></section>`)}
  ${view('noise', `
    <section class="card"><div class="card-head"><div><h2>Noise sample</h2><p class="hint">Points that no cluster took, picked at random. Read them to see what the clusters leave out.</p></div>${learnMore('terms', 'noise', 'noise')}</div>
      <div class="row"><label for="terms-noise-variant" class="inline">Points</label><select id="terms-noise-variant" class="auto"><option value="halves">Halves</option><option value="sentences">Statements</option></select><button id="terms-noise-again" type="button">Another sample</button></div>
      <p id="terms-noise-summary" class="msg" role="status"></p>
      <div class="table-wrap wide-table"><table><caption class="sr-only">A sample of noise</caption><thead><tr><th scope="col">Text</th><th scope="col">As X / as Y</th><th scope="col">Statements</th><th scope="col">Papers</th><th scope="col">Seeds that cluster it</th><th scope="col"><span class="sr-only">Actions</span></th></tr></thead><tbody id="terms-noise"></tbody></table></div>
      <div id="terms-noise-statements"></div>
    </section>`)}
  ${view('baseline', `
    <section class="card"><div class="card-head"><div><h2>Whole-statement baseline</h2><p class="hint">The whole statements, clustered the same way with the vectors Search uses. Compare with the halves.</p></div>${learnMore('terms', 'baseline', 'the baseline')}</div>
      <div id="terms-baseline"></div></section>
    <section class="card" id="terms-baseline-clusters-card"><h2>Statement clusters with the most papers</h2>
      <div class="table-wrap wide-table"><table><caption class="sr-only">Statement clusters</caption><thead><tr><th scope="col">Cluster</th><th scope="col">Size</th><th scope="col">Statements</th><th scope="col">Papers</th><th scope="col">Kind</th><th scope="col">Stability</th><th scope="col">Merged or parent</th></tr></thead><tbody id="terms-baseline-clusters"></tbody></table></div></section>`)}
  ${view('about', `
    <section class="card"><div class="card-head"><h2>About this run</h2>${learnMore('terms', 'about', 'the run’s source and parameters')}</div><dl id="terms-about" class="details"></dl></section>
    <div class="grid">
      <section class="card"><h2>What it read</h2><div class="table-wrap"><table><caption class="sr-only">What the run read</caption><tbody id="terms-selection"></tbody></table></div></section>
      <section class="card"><h2>Parameters</h2><div class="table-wrap"><table><caption class="sr-only">Parameters</caption><tbody id="terms-parameters"></tbody></table></div></section>
    </div>
    <section class="card"><h2>Limits</h2><ul id="terms-limits">${LIMITS.map((l) => `<li>${esc(l)}</li>`).join('')}</ul></section>`)}
  ${view('cluster', `
    <p><a id="terms-back" href="#/terms">Back to the clusters</a></p>
    <section class="card"><div id="terms-cluster-head"></div><p id="terms-cluster-message" class="msg" role="status"></p></section>
    ${decisionCardHtml()}
    <div class="grid">
      <section class="card"><h2>Central members</h2><p class="hint">Nearest the centre of the cluster: the best examples of what it means.</p><ol id="terms-central" class="term-central"></ol></section>
      <section class="card"><h2>Relations</h2><div id="terms-cluster-relations"></div></section>
    </div>
    <section class="card"><div class="card-head"><h2>Members</h2>${learnMore('terms', 'cluster-page', 'a cluster’s page')}</div>
      <p id="terms-members-summary" class="hint"></p>
      <div class="table-wrap wide-table"><table><caption class="sr-only">Members of this cluster</caption><thead><tr><th scope="col">Text</th><th scope="col">As X / as Y</th><th scope="col">Statements</th><th scope="col">Papers</th><th scope="col">Seeds that cluster it</th><th scope="col"><span class="sr-only">Actions</span></th></tr></thead><tbody id="terms-members"></tbody></table></div>
      <div class="row center"><button id="terms-members-more" type="button" hidden>Show all members</button></div>
      <div id="terms-member-statements"></div>
    </section>
    <section class="card"><h2>Papers</h2>
      <div class="table-wrap wide-table"><table><caption class="sr-only">Papers behind this cluster</caption><thead><tr><th scope="col">Paper</th><th scope="col">Statements</th><th scope="col">Chunks</th><th scope="col"><span class="sr-only">Actions</span></th></tr></thead><tbody id="terms-papers"></tbody></table></div>
      <div class="row center"><button id="terms-papers-more" type="button" hidden>Show all papers</button></div></section>
    <section class="card"><div class="card-head"><h2 id="terms-statements-title">Statements</h2><button id="terms-statements-all" type="button" class="small" hidden>Show every paper</button></div>
      <div id="terms-statements"></div>
      <div class="pager"><button id="terms-statements-prev" type="button" disabled>Previous</button><span id="terms-statements-label"></span><button id="terms-statements-next" type="button" disabled>Next</button></div></section>`)}`;

export function create(root, ctx) {
  root.innerHTML = template();
  const state = {
    active: false, runs: [], latest: null, runId: '', view: 'overview', node: '', variant: 'halves',
    sort: 'papers', descending: true, mapVariant: 'halves', noiseVariant: 'halves', noiseSample: 0,
    cluster: null, decisions: null, showAllMembers: false, showAllPapers: false, showAllRelations: false, statements: { paperId: '', offset: 0 }, relation: null,
  };
  const cache = new Map();
  // One token for what the page shows: a route, a run, a view, a filter or a
  // control takes a new one. A renderer draws only while its token is the
  // latest, so a late answer of an earlier run or view is dropped.
  const guard = latest();
  // A later click wins: an earlier answer that comes late is dropped.
  const statementsGuard = latest();
  const memberGuard = latest();
  const noiseGuard = latest();
  const relationGuard = latest();
  const map = createMap($('terms-map'), $('terms-map-tip'), {
    onOpen: (node) => ctx.navigate(clusterHref(node, state.mapVariant)),
    describe: (info) => (info
      ? `${clusterName(info)}\n${count(info.size, 'member')} · ${count(info.paper_count, 'paper')}${info.kind && info.kind !== 'domain' ? ` · ${KIND_TITLES[info.kind]}` : ''}\nClick to open`
      : 'Noise: no cluster took this point'),
  });

  // A succeeded run's rows never change: each answer is read one time. The
  // detail of a run that has not succeeded is read again each time (render).
  function get(path) {
    if (!cache.has(path)) cache.set(path, phases(path).catch((error) => { cache.delete(path); throw error; }));
    return cache.get(path);
  }
  const runPath = (suffix = '', params = {}) => {
    const query = new URLSearchParams(Object.entries(params).filter(([, v]) => v !== '' && v !== undefined && v !== null));
    return `/terms/runs/${encodeURIComponent(state.runId)}${suffix}${query.toString() ? `?${query}` : ''}`;
  };
  const viewHref = (name) => ctx.href('terms', [state.runId, name === 'overview' ? '' : name]);
  const clusterHref = (node, variant = 'halves') => ctx.href('terms', [state.runId, 'clusters', node], variant === 'sentences' ? { variant } : {});
  const halvesLink = (node) => clusterHref(node);
  const decisionPanel = createDecisionPanel({
    runPath, clusters: () => get(runPath('/clusters')), link: (node) => clusterHref(node),
    // The table reads the decisions again after a save.
    onSaved: () => { state.decisions = null; },
  });
  const paperHref = (run) => (s) => ctx.href('results', [s.paper_id], { group: `${run.prompt_id}|${run.model_id || ''}`, chunk: s.chunk_id, item: s.item_id });

  // ---- Runs ----

  async function loadRuns() {
    const data = await phases('/terms/runs');
    state.runs = data.runs || [];
    state.latest = data.latest;
    renderPicker();
  }

  function renderPicker() {
    const choices = state.runs.length ? state.runs : [{ run_id: '', label: 'No term clustering run yet' }];
    fill($('terms-run'), choices, 'run_id', (r) => (r.run_id ? runLabel(r) : r.label), [state.runId]);
    $('terms-run').disabled = !state.runs.length;
  }

  const currentRun = () => state.runs.find((r) => r.run_id === state.runId);

  // Start a clustering run: the form offers the open run's collection first.
  // When a run started here ends, the run list is read again so the picker
  // offers it; with no run open yet, it opens.
  createStartPanel(ctx, {
    collection: () => currentRun()?.collection_id || '',
    active: () => state.active,
    onDone: async (runId) => {
      await loadRuns();
      renderSummary(currentRun());
      if (state.active && !state.runId) ctx.navigate(ctx.href('terms', [runId]));
    },
  });

  function renderSummary(run) {
    if (!run) { $('terms-run-summary').textContent = ''; return; }
    $('terms-run-summary').innerHTML = `${statusPill(run.status)} ${esc(count(run.statements ?? 0, 'statement'))} from ${esc(count(run.papers ?? 0, 'paper'))}, `
      + `${esc(count(run.halves ?? 0, 'distinct half', 'distinct halves'))}, ${esc(count(run.clusters ?? 0, 'cluster'))} (${esc(percent(run.clustered_share))} clustered). `
      + `Model ${esc(run.model_id || '—')}, snapshot ${esc(run.snapshot_id ?? '—')}, finished ${esc(formatDate(run.finished_at, 'not yet'))}.`;
  }

  // ---- Views ----

  function showOnly(name) {
    for (const v of [...VIEWS, 'cluster']) $(`terms-view-${v}`).hidden = v !== name;
    $('terms-tabs').hidden = !state.runId;
    for (const v of VIEWS) {
      const link = $(`terms-tab-${v}`);
      link.href = viewHref(v);
      if (v === name || (name === 'cluster' && v === 'clusters')) link.setAttribute('aria-current', 'page');
      else link.removeAttribute('aria-current');
    }
  }

  async function renderOverview(run, token = guard.next()) {
    const variants = run.counts?.variants || {};
    $('terms-tiles').innerHTML = statTiles(run);
    $('terms-spread').innerHTML = spreadChart(variants.halves, variants.sentences?.skipped ? undefined : variants.sentences);
    $('terms-sizes').innerHTML = '<p class="muted">Loading the cluster sizes...</p>';
    const [halves, sentences] = await Promise.all([
      get(runPath('/clusters')),
      variants.sentences && !variants.sentences.skipped ? get(runPath('/clusters', { variant: 'sentences' })) : { clusters: [] },
    ]);
    if (!guard.is(token)) return;
    const sizes = (data) => data.clusters.filter((c) => c.level === 0).map((c) => c.size);
    $('terms-sizes').innerHTML = sizeChart(sizes(halves), sizes(sentences));
  }

  async function renderMap(token = guard.next()) {
    const { runId } = state;
    const variant = state.mapVariant;
    $('terms-map-variant').value = variant;
    message('terms-map-message', 'Loading the map...');
    const [points, clusters] = await Promise.all([
      get(runPath('/map', { variant })),
      get(runPath('/clusters', variant === 'halves' ? {} : { variant })),
    ]);
    if (!guard.is(token) || state.runId !== runId || state.view !== 'map' || state.mapVariant !== variant) return;
    const byNode = Object.fromEntries(clusters.clusters.map((c) => [c.node, c]));
    $('terms-map-legend').innerHTML = SUPPORT_BINS.map((bin, i) => `<li><span class="swatch seq${i + 1}"></span>${esc(bin.label)}</li>`).join('')
      + '<li><span class="swatch noise"></span>Noise</li>';
    map.setData(points, byNode);
    const noise = points.cluster.filter((c) => c < 0).length;
    message('terms-map-message', `${count(points.points, 'point')} in ${count(points.nodes.length, 'cluster')}, ${formatNumber(noise)} of them noise.`);
  }

  function clusterFilters() {
    return { q: $('terms-q').value, kind: $('terms-kind').value, level: $('terms-level').value || '0', decision: $('terms-decision-filter').value };
  }

  // The decisions of the open run, by cluster. They change as experts decide,
  // so they are read again each time the table is opened and after a save.
  // An answer for a run that is no longer open is not kept.
  async function runDecisions(fresh) {
    const runId = state.runId;
    if (!fresh && state.decisions?.runId === runId) return state.decisions;
    let decisions;
    try {
      const data = await phases(runPath('/decisions'));
      decisions = { runId, clusters: data.clusters || {}, error: '' };
    } catch (error) {
      decisions = { runId, clusters: {}, error: error.message };
    }
    if (state.runId === runId) state.decisions = decisions;
    return decisions;
  }

  async function renderClusters(fresh = false, token = guard.next()) {
    const [data, read] = await Promise.all([get(runPath('/clusters')), runDecisions(fresh)]);
    if (!guard.is(token)) return;
    message('terms-decisions-message', read.error ? `Could not load the decisions: ${read.error}` : '', 'bad');
    const decisions = read.clusters;
    const shown = sortClusters(filterClusters(data.clusters, clusterFilters(), decisions), state.sort, state.descending);
    const level0 = data.clusters.filter((c) => c.level === 0).length;
    message('terms-clusters-summary', `${count(shown.length, 'row')} shown of ${count(level0, 'cluster')} and ${count(data.clusters.length - level0, 'tree parent')}.`);
    $('terms-clusters').innerHTML = shown.length
      ? clusterRows(shown, (node) => clusterHref(node), decisions).join('')
      : emptyRow(8, 'No cluster matches these filters.');
    for (const key of ['node', 'size', 'statements', 'papers', 'stability']) {
      const head = $(`terms-th-${key}`);
      if (key === state.sort) head.setAttribute('aria-sort', state.descending ? 'descending' : 'ascending');
      else head.removeAttribute('aria-sort');
    }
  }

  async function renderRelations(token = guard.next()) {
    const minPapers = $('terms-min-papers').value || '2';
    const selfLoops = $('terms-self-loops').checked;
    const data = await get(runPath('/relations', { min_papers: minPapers, self_loops: selfLoops ? 'true' : '' }));
    if (!guard.is(token)) return;
    message('terms-relations-summary', `${count(data.relations.length, 'relation')} with at least ${count(Number(minPapers), 'paper')}, of ${formatNumber(data.total_edges)} in this run (${formatNumber(data.total_self_loops)} within one cluster).`);
    const shown = state.showAllRelations ? data.relations : data.relations.slice(0, RELATIONS_SHOWN);
    $('terms-relations-more').hidden = shown.length >= data.relations.length;
    $('terms-relations-more').textContent = `Show all ${formatNumber(data.relations.length)} relations`;
    $('terms-relations').innerHTML = shown.length
      ? relationRows(shown, halvesLink).join('')
      : emptyRow(6, 'No relation has that many papers. Choose fewer papers.');
  }

  async function showRelation(source, target, offset = 0) {
    const token = relationGuard.next();
    const { runId } = state;
    state.relation = { source, target, offset };
    $('terms-relation-card').hidden = false;
    $('terms-relation-body').innerHTML = '<p class="muted">Loading the statements...</p>';
    const [run, data] = await Promise.all([get(runPath()), phases(runPath(`/relations/${encodeURIComponent(source)}/${encodeURIComponent(target)}`, { limit: PAGE, offset }))]);
    if (!relationGuard.is(token) || state.runId !== runId) return;
    $('terms-relation-title').textContent = `Statements from ${clusterName(data.source_cluster)} to ${clusterName(data.target_cluster)}`;
    $('terms-relation-body').innerHTML = statementsHtml(data.statements, { link: halvesLink, paperHref: paperHref(run) });
    pager('terms-relation', data.statements);
    if (!offset) $('terms-relation-title').focus();
  }

  async function renderNoise() {
    const token = noiseGuard.next();
    memberGuard.next();
    const variant = state.noiseVariant;
    $('terms-noise-variant').value = variant;
    const data = await phases(runPath('/noise', { variant: variant === 'halves' ? '' : variant, sample: state.noiseSample || '' }));
    if (!noiseGuard.is(token)) return;
    message('terms-noise-summary', `${count(data.members.length, 'point')} picked from ${formatNumber(data.total)} that no cluster took.`);
    $('terms-noise').innerHTML = data.members.length
      ? memberRows(data.members, { noise: true }).join('')
      : emptyRow(6, 'Every point of this run is in a cluster.');
    $('terms-noise-statements').replaceChildren();
  }

  async function renderBaseline(token = guard.next()) {
    const data = await get(runPath('/baseline'));
    if (!guard.is(token)) return;
    $('terms-baseline-clusters-card').hidden = !data.made;
    if (!data.made) {
      $('terms-baseline').innerHTML = `<p class="note">The baseline was not made for this run${data.skipped ? `: ${esc(data.skipped)}` : ''}. It needs the statements’ own vectors, which a run of the pipeline adds after the extraction.</p>`;
      return;
    }
    $('terms-baseline').innerHTML = `<div class="table-wrap"><table><caption class="sr-only">Halves and whole statements compared</caption><thead><tr><th scope="col"></th><th scope="col">Halves</th><th scope="col">Statements</th></tr></thead><tbody>${baselineRows(data.halves, data.sentences).join('')}</tbody></table></div>`
      + (data.without_vector ? `<p class="hint">${esc(count(data.without_vector, 'statement'))} had no vector yet and were left out.</p>` : '');
    $('terms-baseline-clusters').innerHTML = data.clusters.length
      ? clusterRows(data.clusters, (node) => clusterHref(node, 'sentences')).join('')
      : emptyRow(7, 'The baseline has no clusters.');
  }

  function renderAbout(run) {
    const embedding = run.embedding || {};
    const facts = [
      ['Collection', run.collection_id ? `<a href="${esc(ctx.href('collections', [run.collection_id]))}">${esc(run.collection_name || 'Archived or unknown collection')}</a>` : '—'],
      ['Model', `<code>${esc(run.model_id || '—')}</code>`],
      ['Prompt version', `<code>${esc(run.prompt_id || '—')}</code>`],
      ['Chunker', run.chunker_id ? `<code>${esc(run.chunker_id)}</code>` : 'Not recorded (the declared chunker)'],
      ['DuckLake snapshot', esc(run.snapshot_id ?? '—')],
      ['Status', `${statusPill(run.status)}${run.error ? ` ${esc(run.error)}` : ''}`],
      ['Started', esc(formatDate(run.started_at))],
      ['Finished', esc(formatDate(run.finished_at))],
      ['Requested by', esc(run.requested_by_you ? 'You' : (run.requested_by_name || '—'))],
      ['Embedding cost', `USD ${esc(Number(embedding.usd ?? run.cost_usd ?? 0).toFixed(2))}${embedding.model ? ` with <code>${esc(embedding.model)}</code>` : ''}`],
      ['Run id', `<code>${esc(run.run_id)}</code>`],
    ];
    $('terms-about').innerHTML = facts.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${v}</dd>`).join('');
    $('terms-selection').innerHTML = selectionRows(run.counts, embedding).join('');
    $('terms-parameters').innerHTML = parameterRows(run.parameters).join('');
  }

  // ---- One cluster ----

  function clusterHead(c) {
    const kind = c.kind ? `${KIND_TITLES[c.kind] || c.kind} (method words ${percent(c.method_share)}, measurement words ${percent(c.measurement_share)})` : '—';
    const seeds = Object.entries(c.seeds || {}).map(([n, count]) => `${formatNumber(count)} at ${n}`).join(', ');
    const facts = [
      ['Size', esc(count(c.size, c.variant === 'halves' ? 'half' : 'statement', c.variant === 'halves' ? 'halves' : 'statements'))],
      ['Statements', esc(formatNumber(c.statement_count))],
      ['Papers', esc(formatNumber(c.paper_count))],
      ['Chunks', esc(formatNumber(c.chunk_count))],
      ['Kind', esc(kind)],
      ['Stability', c.stability === null ? '—' : `${esc(percent(c.stability))} of its members stay together at the other seeds${seeds ? ` <small>Members clustered by how many seeds: ${esc(seeds)}</small>` : ''}`],
    ];
    if (c.merged_with.length) facts.push(['Merge candidates', c.merged_with.map((m) => `<a href="${esc(clusterHref(m.node, c.variant))}">${esc(clusterName(m))}</a> (cosine ${esc(Number(m.term_similarity ?? 0).toFixed(2))})`).join(', ')]);
    if (c.parents.length) facts.push(['Tree parents', c.parents.map((p) => `<a href="${esc(clusterHref(p.node, c.variant))}">${esc(clusterName(p))}</a> <small>${esc(count(p.children.length, 'cluster'))}</small>`).join(' → ')]);
    if (c.children.length) facts.push(['Clusters under it', c.children.map((ch) => `<a href="${esc(clusterHref(ch.node, c.variant))}">${esc(clusterName(ch))}</a>`).join(', ')]);
    return `<p class="eyebrow">${esc(c.level ? `Tree parent, level ${c.level}` : `${VARIANT_TITLES[c.variant]} cluster`)}</p>
      <h2 id="terms-cluster-title" tabindex="-1">${esc(clusterName(c))}</h2>
      <p class="keywords">${c.keywords.map((k) => `<span class="badge">${esc(k)}</span>`).join(' ')}</p>
      <dl class="details">${facts.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${v}</dd>`).join('')}</dl>`;
  }

  function clusterRelations(c) {
    if (c.variant !== 'halves') return '<p class="muted">Relations link half clusters only.</p>';
    if (!c.relations.length) return '<p class="muted">No statement links this cluster to another one.</p>';
    const line = (r) => {
      // A tree parent's relations come from its leaf clusters.
      const outgoing = new Set(c.leaves || [c.node]).has(r.source);
      const other = outgoing ? r.target_cluster : r.source_cluster;
      const arrow = r.self_loop ? 'within itself' : (outgoing ? 'then →' : '← if');
      return `<li><span class="muted">${esc(arrow)}</span> <a href="${esc(halvesLink(other.node))}">${esc(clusterName(other))}</a> <small>${esc(count(r.paper_count, 'paper'))} · ${esc(count(r.statement_count, 'statement'))}</small></li>`;
    };
    const top = c.relations.slice(0, 20);
    return `<ul class="term-relations">${top.map(line).join('')}</ul>${c.relations.length > top.length ? `<p class="hint">${esc(count(c.relations.length - top.length, 'more relation'))} in <a href="${esc(viewHref('relations'))}">Relations</a>.</p>` : ''}`;
  }

  function renderMembers() {
    const c = state.cluster;
    const shown = state.showAllMembers ? c.members : c.members.slice(0, MEMBERS_SHOWN);
    $('terms-members').innerHTML = memberRows(shown).join('') || emptyRow(6, 'This cluster has no members.');
    $('terms-members-more').hidden = shown.length >= c.members.length;
    $('terms-members-more').textContent = `Show all ${formatNumber(c.members.length)} members`;
    $('terms-members-summary').textContent = c.member_total > c.members.length
      ? `The ${formatNumber(c.members.length)} members with the most papers, of ${formatNumber(c.member_total)}.`
      : `${count(c.member_total, 'member')}, most papers first. As X / as Y counts the statements that use it as each half.`;
  }

  function renderPapers() {
    const c = state.cluster;
    const run = currentRun() || {};
    const shown = state.showAllPapers ? c.papers : c.papers.slice(0, PAPERS_SHOWN);
    $('terms-papers-more').hidden = shown.length >= c.papers.length;
    $('terms-papers-more').textContent = `Show all ${formatNumber(c.papers.length)} papers`;
    $('terms-papers').innerHTML = shown.length
      ? shown.map((p) => `<tr><td>${esc(p.title || 'Untitled paper')}${p.pmid ? `<small>PMID ${esc(p.pmid)}</small>` : ''}</td><td class="num">${formatNumber(p.statement_count)}</td><td class="num">${formatNumber(p.chunk_count)}</td>`
        + `<td><div class="row"><button type="button" class="small" data-paper="${esc(p.paper_id)}">Show its statements</button><a class="button small" href="${esc(ctx.href('results', [p.paper_id], { group: `${c.prompt_id || run.prompt_id}|${c.model_id || run.model_id || ''}` }))}">Open paper</a></div></td></tr>`).join('')
      : emptyRow(4, 'No paper found for this cluster.');
  }

  function pager(prefix, page) {
    $(`${prefix}-label`).textContent = pageLabel(page);
    $(`${prefix}-prev`).disabled = page.offset <= 0;
    $(`${prefix}-next`).disabled = page.offset + page.items.length >= page.total;
  }

  function renderStatements(page) {
    const c = state.cluster;
    const run = { prompt_id: c.prompt_id, model_id: c.model_id };
    const paper = c.papers.find((p) => p.paper_id === state.statements.paperId);
    $('terms-statements-title').textContent = paper ? `Statements from ${paper.title || 'one paper'}` : 'Statements';
    $('terms-statements-all').hidden = !state.statements.paperId;
    $('terms-statements').innerHTML = statementsHtml(page, { link: halvesLink, paperHref: paperHref(run) });
    pager('terms-statements', page);
  }

  async function loadStatements(offset = 0, paperId = state.statements.paperId) {
    const token = statementsGuard.next();
    state.statements = { paperId, offset };
    $('terms-statements').innerHTML = '<p class="muted">Loading the statements...</p>';
    const c = state.cluster;
    let page;
    try {
      page = await phases(runPath(`/clusters/${encodeURIComponent(c.node)}/statements`, {
        variant: c.variant === 'halves' ? '' : c.variant, paper_id: paperId, limit: PAGE, offset,
      }));
    } catch (error) {
      if (statementsGuard.is(token)) throw error;
      return;
    }
    if (!statementsGuard.is(token) || state.cluster !== c) return;
    renderStatements(page);
  }

  async function showMember(target, memberId, variant) {
    const token = memberGuard.next();
    const run = state.cluster ? { prompt_id: state.cluster.prompt_id, model_id: state.cluster.model_id } : (currentRun() || {});
    $(target).innerHTML = '<p class="muted">Loading the statements...</p>';
    let data;
    try {
      data = await phases(runPath(`/members/${encodeURIComponent(memberId)}`, { variant: variant === 'halves' ? '' : variant, limit: PAGE }));
    } catch (error) {
      if (memberGuard.is(token)) throw error;
      return;
    }
    if (!memberGuard.is(token)) return;
    $(target).innerHTML = `<h3>Statements with “${esc(data.text)}”</h3><p class="hint">${esc(pageLabel(data.statements))}</p>`
      + statementsHtml(data.statements, { link: halvesLink, paperHref: paperHref(run) });
  }

  async function renderCluster(node, variant) {
    const token = guard.next();
    statementsGuard.next();
    memberGuard.next();
    $('terms-back').href = variant === 'sentences' ? viewHref('baseline') : viewHref('clusters');
    $('terms-back').textContent = variant === 'sentences' ? 'Back to the baseline' : 'Back to the clusters';
    $('terms-cluster-head').innerHTML = '<p class="muted">Loading the cluster...</p>';
    for (const id of ['terms-central', 'terms-cluster-relations', 'terms-members', 'terms-papers', 'terms-statements', 'terms-member-statements']) $(id).replaceChildren();
    decisionPanel.show(null);
    message('terms-cluster-message');
    try {
      const c = await phases(runPath(`/clusters/${encodeURIComponent(node)}`, { variant: variant === 'halves' ? '' : variant }));
      if (!guard.is(token)) return;
      state.cluster = c;
      state.showAllMembers = false;
      state.showAllPapers = false;
      state.statements = { paperId: '', offset: 0 };
      $('terms-cluster-head').innerHTML = clusterHead(c);
      $('terms-central').innerHTML = c.central.map((m) => `<li>${esc(m.text || m.member_id)}</li>`).join('');
      $('terms-cluster-relations').innerHTML = clusterRelations(c);
      renderMembers();
      renderPapers();
      renderStatements(c.statements);
      $('terms-cluster-title').focus();
      decisionPanel.show(c);
    } catch (error) {
      if (!guard.is(token)) return;
      state.cluster = null;
      decisionPanel.show(null);
      $('terms-cluster-head').innerHTML = '<h2 id="terms-cluster-title" tabindex="-1">Cluster unavailable</h2>';
      message('terms-cluster-message', error.status === 404 ? 'This cluster is not in this run. Choose one in Clusters.' : `Could not load this cluster: ${error.message}`, 'bad');
    }
  }

  // ---- Showing a route ----

  async function render() {
    const token = guard.next();
    const path = runPath();
    const run = await get(path);
    if (run.status !== 'succeeded') cache.delete(path);
    if (!guard.is(token)) return;
    state.shownStatus = run.status;
    renderSummary(currentRun() || run);
    if (run.status !== 'succeeded' && state.view !== 'about') {
      message('terms-message', run.status === 'failed'
        ? `This run failed, so it has no clusters: ${run.error || 'no error recorded'}.`
        : 'This run has not finished yet. Its clusters show here once it has succeeded.', run.status === 'failed' ? 'bad' : '');
      for (const v of VIEWS) $(`terms-view-${v}`).hidden = true;
      return;
    }
    const views = {
      overview: () => renderOverview(run, token), map: () => renderMap(token), clusters: () => renderClusters(true, token),
      relations: () => renderRelations(token), noise: renderNoise, baseline: () => renderBaseline(token), about: () => renderAbout(run),
    };
    await views[state.view]();
  }

  async function show(route, { entering = false } = {}) {
    state.active = true;
    state.route = route;
    state.shownStatus = '';
    message('terms-message');
    try {
      if (!state.runs.length || entering) await loadRuns();
    } catch (error) {
      message('terms-message', `Could not load the term clustering runs: ${error.message}`, 'bad');
      showOnly('none');
      return;
    }
    const [runId = '', part = '', node = ''] = route.parts;
    if (!runId) {
      if (!state.latest && !state.runs.length) {
        state.runId = '';
        renderPicker();
        renderSummary(null);
        showOnly('none');
        message('terms-message', 'No term clustering run yet. A run clusters the statements of a collection: use Start a clustering run.');
        $('terms-run-summary').innerHTML = `<a href="${helpHref('faq', 'no-term-run')}">Why Terms shows no run</a>`;
        return;
      }
      state.runId = state.latest || state.runs[0].run_id;
      ctx.replace(viewHref('overview'));
    } else {
      if (runId !== state.runId) {
        // The statements of a relation belong to the run they came from.
        state.showAllRelations = false;
        state.relation = null;
        relationGuard.next();
        $('terms-relation-card').hidden = true;
      }
      state.runId = runId;
    }
    if (!state.runs.some((r) => r.run_id === state.runId)) {
      renderPicker();
      showOnly('none');
      message('terms-message', 'This term clustering run does not exist. Choose another run.', 'bad');
      return;
    }
    renderPicker();
    if (part === 'clusters' && node) {
      state.view = 'cluster';
      showOnly('cluster');
      await renderCluster(node, route.params.get('variant') === 'sentences' ? 'sentences' : 'halves');
      return;
    }
    state.view = VIEWS.includes(part) ? part : 'overview';
    showOnly(state.view);
    try {
      await render();
    } catch (error) {
      message('terms-message', error.status === 404 ? 'This term clustering run does not exist. Choose another run.' : `Could not load this view: ${error.message}`, 'bad');
    }
  }

  // ---- Wiring ----

  const report = (target) => (error) => message(target, `Could not load: ${error.message}`, 'bad');

  $('terms-run').addEventListener('change', () => {
    const runId = $('terms-run').value;
    if (!runId) return;
    // show() changes the open run, so it sees the change and resets what
    // belongs to the run before.
    const name = state.view === 'cluster' ? 'clusters' : state.view;
    ctx.navigate(ctx.href('terms', [runId, name === 'overview' ? '' : name]));
  });
  $('terms-map-variant').addEventListener('change', () => { state.mapVariant = $('terms-map-variant').value; renderMap().catch(report('terms-map-message')); });
  $('terms-map-reset').addEventListener('click', () => map.reset());
  $('terms-cluster-filters').addEventListener('submit', (event) => { event.preventDefault(); renderClusters().catch(report('terms-clusters-summary')); });
  for (const id of ['terms-q', 'terms-kind', 'terms-level', 'terms-decision-filter']) {
    $(id).addEventListener(id === 'terms-q' ? 'input' : 'change', () => renderClusters().catch(report('terms-clusters-summary')));
  }
  $('terms-decisions-export').addEventListener('click', () => action($('terms-decisions-export'), 'terms-decisions-export-message', async () => {
    await downloadDecisions(runPath, state.runId);
    message('terms-decisions-export-message', 'The current decisions of this run are downloaded.', 'ok');
  }));
  $(`terms-view-clusters`).addEventListener('click', (event) => {
    const button = event.target?.closest?.('[data-sort]');
    if (!button) return;
    const key = button.dataset?.sort || button.getAttribute?.('data-sort');
    state.descending = key === state.sort ? !state.descending : key !== 'node';
    state.sort = key;
    renderClusters().catch(report('terms-clusters-summary'));
  });
  const relationsAgain = () => { state.showAllRelations = false; renderRelations().catch(report('terms-relations-summary')); };
  $('terms-min-papers').addEventListener('change', relationsAgain);
  $('terms-self-loops').addEventListener('change', relationsAgain);
  $('terms-relations-more').addEventListener('click', () => { state.showAllRelations = true; renderRelations().catch(report('terms-relations-summary')); });
  $('terms-view-relations').addEventListener('click', (event) => {
    const button = event.target?.closest?.('[data-relation]');
    if (!button) return;
    const [source, target] = (button.dataset?.relation || button.getAttribute?.('data-relation') || '').split('|');
    showRelation(source, target).catch(report('terms-relations-summary'));
  });
  $('terms-relation-prev').addEventListener('click', () => showRelation(state.relation.source, state.relation.target, Math.max(0, state.relation.offset - PAGE)).catch(report('terms-relations-summary')));
  $('terms-relation-next').addEventListener('click', () => showRelation(state.relation.source, state.relation.target, state.relation.offset + PAGE).catch(report('terms-relations-summary')));
  $('terms-noise-variant').addEventListener('change', () => { state.noiseVariant = $('terms-noise-variant').value; renderNoise().catch(report('terms-noise-summary')); });
  $('terms-noise-again').addEventListener('click', () => { state.noiseSample += 1; renderNoise().catch(report('terms-noise-summary')); });
  $('terms-view-noise').addEventListener('click', (event) => {
    const button = event.target?.closest?.('[data-member]');
    if (!button) return;
    showMember('terms-noise-statements', button.dataset?.member || button.getAttribute?.('data-member'), state.noiseVariant).catch(report('terms-noise-summary'));
  });
  $('terms-members-more').addEventListener('click', () => { state.showAllMembers = true; renderMembers(); });
  $('terms-papers-more').addEventListener('click', () => { state.showAllPapers = true; renderPapers(); });
  $('terms-view-cluster').addEventListener('click', (event) => {
    const member = event.target?.closest?.('[data-member]');
    if (member && state.cluster) {
      showMember('terms-member-statements', member.dataset?.member || member.getAttribute?.('data-member'), state.cluster.variant).catch(report('terms-cluster-message'));
      return;
    }
    const paper = event.target?.closest?.('[data-paper]');
    if (paper && state.cluster) loadStatements(0, paper.dataset?.paper || paper.getAttribute?.('data-paper')).catch(report('terms-cluster-message'));
  });
  $('terms-statements-all').addEventListener('click', () => loadStatements(0, '').catch(report('terms-cluster-message')));
  $('terms-statements-prev').addEventListener('click', () => loadStatements(Math.max(0, state.statements.offset - PAGE)).catch(report('terms-cluster-message')));
  $('terms-statements-next').addEventListener('click', () => loadStatements(state.statements.offset + PAGE).catch(report('terms-cluster-message')));

  // A new run shows in the picker; what is shown stays as it is, unless it
  // is a run that was not finished and has changed status since.
  async function refresh() {
    try {
      await loadRuns();
      renderSummary(currentRun());
      const run = currentRun();
      if (state.active && state.shownStatus && state.shownStatus !== 'succeeded' && run && run.status !== state.shownStatus) {
        await show(state.route);
      }
    } catch (error) {
      message('terms-message', `Could not load the term clustering runs: ${error.message}`, 'bad');
    }
  }

  return {
    show, hide() { state.active = false; }, refresh, state,
    actions: { loadRuns, renderClusters, decisionPanel, renderRelations, renderNoise, renderBaseline, renderMap, showRelation, showMember, loadStatements },
  };
}

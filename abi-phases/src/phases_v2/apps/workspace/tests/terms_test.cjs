// Terms: the run picker, the views of a run, a cluster's page and the map's index.
// The statements are made up.
const assert = require('node:assert/strict');
const { test } = require('node:test');
const { context, fire, install, load, response, routeFetch, settle } = require('./harness.cjs');

const RUN = 'terms_a';
const PAPER = 'p'.repeat(64);
const COUNTS = {
  statements: 4, papers: 2, halves: 6, antecedents: 3, consequents: 3, chunks: 3, collection_papers: 2, ingested_papers: 2, unparsed: 0,
  variants: {
    halves: {
      points: 6, clusters: 2, clustered: 4, noise: 2, clustered_share: 0.6667, size_min: 1, size_median: 1.5, size_max: 2,
      paper_spread: { 1: 1, 2: 1, '3-5': 0, '6+': 0 }, stability: { clustered_in_every_seed: 0.5, pairs: [{ a: 42, b: 1, ari: 0.91 }] },
    },
    sentences: { points: 4, clusters: 1, clustered_share: 0.75, paper_spread: { 1: 0, 2: 1, '3-5': 0, '6+': 0 }, without_vector: 0 },
  },
};
const SUMMARY = {
  run_id: RUN, collection_id: 'col-1', collection_name: 'Solitude', snapshot_id: 7, model_id: 'model-a', prompt_id: 'conditional_1',
  status: 'succeeded', started_at: '2026-12-15T13:55:00', finished_at: '2026-12-15T14:20:00', clusters: 2, clustered_share: 0.6667,
  statements: 4, papers: 2, halves: 6, min_cluster_size: 40, requested_by_name: null, requested_by_you: false,
};
const RUNS = {
  latest: RUN,
  runs: [
    { ...SUMMARY, run_id: 'terms_failed', status: 'failed', finished_at: '2026-12-16T10:00:00', clusters: null },
    SUMMARY,
    { ...SUMMARY, run_id: 'terms_old', collection_name: null, finished_at: '2026-12-01T10:00:00', clusters: 9 },
  ],
};
const RUN_DETAIL = { ...SUMMARY, counts: COUNTS, parameters: { min_cluster_size: 40, seeds: [42, 1, 2] }, embedding: { embedded: 6, usd: 0.01, model: 'text-embedding-3-large' } };
const cluster = (node, extra = {}) => ({
  node, level: 0, label: Number(node.slice(1)) || 0, size: 2, statement_count: 3, paper_count: 2, keywords: ['sleep', 'tired'],
  handle: `${node} <b>handle</b>`, central_members: ['h1'], x: 0, y: 0, term: node, term_similarity: 1, parent: 'L1:0', children: [],
  kind: 'domain', method_share: 0, measurement_share: 0.1, stability: 0.9, example: 'people <sleep> less', ...extra,
});
const CLUSTERS = {
  run_id: RUN, variant: 'halves',
  clusters: [
    cluster('C0'),
    cluster('C1', { size: 5, paper_count: 1, kind: 'methodological', handle: 'model fit', example: 'the model fits' }),
    cluster('C2', { size: 1, paper_count: 1, term: 'C0', term_similarity: 0.93 }),
    cluster('L1:0', { level: 1, label: null, size: 7, children: ['C0', 'C1'], term: null, parent: null }),
  ],
};
const STATEMENT = {
  item_id: 'i1', text: 'If people <sleep> less, then they feel tired.', paper_id: PAPER, paper_title: 'Sleep <study>', chunk_id: 'chunk-0', chunk_seq: 3,
  antecedent: { text: 'people <sleep> less', member_id: 'h1', cluster: 'C0', handle: 'C0 handle', here: true },
  consequent: { text: 'they feel tired', member_id: 'h3', cluster: 'C1', handle: 'model fit', here: false },
};
const NOISE_STATEMENT = { ...STATEMENT, item_id: 'i2', consequent: { text: 'they eat more', member_id: 'h4', cluster: null, handle: null, here: false } };
const PAGE = (items, extra = {}) => ({ total: items.length, limit: 50, offset: 0, paper_id: null, variant: 'halves', items, ...extra });
const CLUSTER_PAGE = {
  ...cluster('C0'), run_id: RUN, variant: 'halves', model_id: 'model-a', prompt_id: 'conditional_1',
  central: [{ member_id: 'h1', text: 'people <sleep> less' }],
  members: [{ member_id: 'h1', text: 'people <sleep> less', cluster: 'C0', probability: 1, as_antecedent: 2, as_consequent: 0, statement_count: 2, paper_count: 1, seeds_clustered: 3 }],
  member_total: 1, member_limit: 500, seeds: { 3: 2 },
  papers: [{ paper_id: PAPER, title: 'Sleep <study>', pmid: '42', statement_count: 2, chunk_count: 2 }], chunk_count: 2,
  statements: PAGE([STATEMENT, NOISE_STATEMENT]),
  relations: [
    { source: 'C0', target: 'C1', rank: 1, statement_count: 2, paper_count: 2, self_loop: false, source_cluster: { node: 'C0', handle: 'C0 handle' }, target_cluster: { node: 'C1', handle: 'model fit' } },
    { source: 'C2', target: 'C0', rank: 2, statement_count: 1, paper_count: 1, self_loop: false, source_cluster: { node: 'C2', handle: 'C2 handle' }, target_cluster: { node: 'C0', handle: 'C0 handle' } },
  ],
  merged_with: [{ node: 'C2', handle: 'C2 handle', level: 0, size: 1, paper_count: 1, term_similarity: 0.93 }],
  parents: [{ node: 'L1:0', handle: 'parent handle', level: 1, size: 7, paper_count: 2, children: ['C0', 'C1'] }],
  children: [],
};
const RELATIONS = {
  run_id: RUN, min_papers: 2, self_loops: false, total_edges: 2, total_self_loops: 1,
  relations: [CLUSTER_PAGE.relations[0]],
};
const BASE = `/phases_v2/api/terms/runs/${RUN}`;

async function terms(routes = {}) {
  const dom = install();
  const { href, parse } = await load('router.js');
  const ctx = context({ href });
  const calls = [];
  globalThis.fetch = routeFetch({
    '/phases_v2/api/terms/runs': RUNS,
    [BASE]: RUN_DETAIL,
    [`${BASE}/clusters`]: CLUSTERS,
    [`${BASE}/clusters?variant=sentences`]: { run_id: RUN, variant: 'sentences', clusters: [cluster('C0', { size: 3 })] },
    [`${BASE}/clusters/C0`]: CLUSTER_PAGE,
    [`${BASE}/relations`]: RELATIONS,
    [`${BASE}/decisions`]: { run_id: RUN, decisions: [], clusters: {} },
    [`${BASE}/clusters/C0/decisions`]: { run_id: RUN, node: 'C0', current: [], yours: null, summary: null, history: [] },
    ...routes,
  }, calls);
  const { create } = await load('sections/terms.js');
  const section = create(dom.$('section-terms'), ctx);
  return { dom, ctx, section, parse, calls, $: dom.$ };
}

const asked = (calls, part) => calls.filter((c) => c.url.includes(part)).map((c) => new URL(c.url, 'http://local'));

test('Terms opens the latest succeeded run on its overview', async () => {
  const { $, section, parse, ctx } = await terms();
  await section.show(parse('#/terms'));

  assert.equal(ctx.replaced.at(-1), `#/terms/${RUN}`);
  assert.equal($('terms-run').value, RUN);
  assert.deepEqual($('terms-run').options.map((o) => o.textContent), [
    'Solitude · 2026-12-16 · — clusters (failed)', 'Solitude · 2026-12-15 · 2 clusters', 'Unknown or archived collection · 2026-12-01 · 9 clusters',
  ]);
  assert.match($('terms-run-summary').innerHTML, /4 statements from 2 papers, 6 distinct halves, 2 clusters \(67% clustered\)/);
  assert.equal($('terms-view-overview').hidden, false);
  assert.equal($('terms-view-map').hidden, true);
  assert.match($('terms-tiles').innerHTML, /<dt>Half clusters<\/dt><dd>2<\/dd><small>67% of the halves clustered<\/small>/);
  assert.match($('terms-spread').innerHTML, /Halves: 1 cluster with 1 paper \(50% of 2\)/);
  assert.match($('terms-spread').innerHTML, /<summary>Clusters by papers, as a table<\/summary>/);
  assert.match($('terms-sizes').innerHTML, /Halves \(3\)/);
  assert.match($('terms-sizes').innerHTML, /Statements \(1\)/);
  assert.equal($('terms-tab-overview').attributes['aria-current'], 'page');
  assert.equal($('terms-tab-map').href, `#/terms/${RUN}/map`);
});

test('choosing another run keeps the view', async () => {
  const { $, section, parse, ctx } = await terms();
  await section.show(parse(`#/terms/${RUN}/clusters`));
  $('terms-run').value = 'terms_old';
  await fire($('terms-run'), 'change');
  assert.equal(ctx.navigated.at(-1), '#/terms/terms_old/clusters');
});

test('a run that was not finished shows its views once a refresh finds it succeeded', async () => {
  let status = 'running';
  const { $, section, parse } = await terms({
    '/phases_v2/api/terms/runs': () => ({ latest: status === 'succeeded' ? RUN : null, runs: [{ ...SUMMARY, status }] }),
    [BASE]: () => ({ ...RUN_DETAIL, status }),
  });
  await section.show(parse(`#/terms/${RUN}`));
  assert.match($('terms-message').textContent, /has not finished yet/);
  assert.equal($('terms-view-overview').hidden, true);

  status = 'succeeded';
  await section.refresh();
  await settle();
  assert.equal($('terms-message').textContent, '');
  assert.equal($('terms-view-overview').hidden, false);
  assert.match($('terms-tiles').innerHTML, /Half clusters/);
});

test('with no run, Terms says so and links to the FAQ', async () => {
  const { $, section, parse } = await terms({ '/phases_v2/api/terms/runs': { runs: [], latest: null } });
  await section.show(parse('#/terms'));
  assert.match($('terms-message').textContent, /No term clustering run yet/);
  assert.match($('terms-run-summary').innerHTML, /href="#\/help\/faq\/no-term-run"/);
  assert.equal($('terms-run').disabled, true);
  assert.equal($('terms-tabs').hidden, true);
});

test('an unknown run and a failed run each say what is wrong', async () => {
  const { $, section, parse } = await terms({ '/phases_v2/api/terms/runs/terms_failed': { ...SUMMARY, run_id: 'terms_failed', status: 'failed', error: 'Out of <memory>' } });
  await section.show(parse('#/terms/terms_nowhere'));
  assert.match($('terms-message').textContent, /does not exist/);

  await section.show(parse('#/terms/terms_failed/map'));
  assert.equal($('terms-message').textContent, 'This run failed, so it has no clusters: Out of <memory>.');
  assert.equal($('terms-view-map').hidden, true);
});

test('the cluster table sorts, filters and links each cluster', async () => {
  const { $, section, parse, dom } = await terms();
  await section.show(parse(`#/terms/${RUN}/clusters`));

  const rows = () => $('terms-clusters').innerHTML;
  assert.match($('terms-clusters-summary').textContent, /3 rows shown of 3 clusters and 1 tree parent/);
  assert.match(rows(), new RegExp(`href="#/terms/${RUN}/clusters/C0">C0 · C0 &lt;b&gt;handle&lt;/b&gt;</a><small>people &lt;sleep&gt; less</small>`));
  assert.match(rows(), /merged into <a href="#\/terms\/terms_a\/clusters\/C0">C0<\/a>/);
  assert.ok(rows().indexOf('C0 ·') < rows().indexOf('C1 ·'), 'most papers first');
  assert.equal($('terms-th-papers').attributes['aria-sort'], 'descending');

  const sortBy = (key) => fire($('terms-view-clusters'), 'click', { target: { closest: (s) => (s === '[data-sort]' ? { dataset: { sort: key } } : null) } });
  await sortBy('size');
  assert.ok(rows().indexOf('C1 ·') < rows().indexOf('C0 ·'), 'largest first');
  assert.equal($('terms-th-size').attributes['aria-sort'], 'descending');
  assert.equal($('terms-th-papers').attributes['aria-sort'], undefined);
  await sortBy('size');
  assert.equal($('terms-th-size').attributes['aria-sort'], 'ascending');

  $('terms-kind').value = 'methodological';
  await fire($('terms-kind'), 'change');
  assert.match($('terms-clusters-summary').textContent, /^1 row shown/);
  $('terms-kind').value = '';
  $('terms-q').value = 'MODEL';
  await fire($('terms-q'), 'input');
  assert.match($('terms-clusters-summary').textContent, /^1 row shown/);
  $('terms-q').value = '';
  $('terms-level').value = '1';
  await fire($('terms-level'), 'change');
  assert.match(rows(), /2 clusters/);
  assert.ok(dom);
});

test('a cluster page links each statement to its paper at its chunk', async () => {
  const { $, section, parse, calls } = await terms({ [`${BASE}/clusters/C0/statements`]: PAGE([STATEMENT], { paper_id: PAPER }) });
  await section.show(parse(`#/terms/${RUN}/clusters/C0`));

  assert.equal($('terms-view-cluster').hidden, false);
  assert.equal($('terms-tab-clusters').attributes['aria-current'], 'page');
  const head = $('terms-cluster-head').innerHTML;
  assert.match(head, /<h2 id="terms-cluster-title" tabindex="-1">C0 · C0 &lt;b&gt;handle&lt;\/b&gt;<\/h2>/);
  assert.match(head, /<dt>Merge candidates<\/dt><dd><a href="#\/terms\/terms_a\/clusters\/C2">C2 · C2 handle<\/a> \(cosine 0.93\)/);
  assert.match(head, /<dt>Tree parents<\/dt><dd><a href="#\/terms\/terms_a\/clusters\/L1%3A0">L1:0 · parent handle<\/a>/);
  assert.match(head, /90% of its members stay together/);
  assert.equal($('terms-cluster-title').focused, true);
  assert.match($('terms-central').innerHTML, /<li>people &lt;sleep&gt; less<\/li>/);
  assert.match($('terms-cluster-relations').innerHTML, /then →<\/span> <a href="#\/terms\/terms_a\/clusters\/C1">C1 · model fit<\/a>/);
  assert.match($('terms-cluster-relations').innerHTML, /← if<\/span> <a href="#\/terms\/terms_a\/clusters\/C2">/);

  const statements = $('terms-statements').innerHTML;
  assert.match(statements, /<p class="term-statement">If people &lt;sleep&gt; less, then they feel tired.<\/p>/);
  assert.match(statements, /<div class="term-half here"><span class="term-side">If<\/span> <span class="term-half-text">people &lt;sleep&gt; less<\/span> <span class="pill ok">this cluster<\/span>/);
  assert.match(statements, /<span class="term-side">then<\/span> <span class="term-half-text">they feel tired<\/span> <a href="#\/terms\/terms_a\/clusters\/C1">C1 · model fit<\/a>/);
  assert.match(statements, /they eat more<\/span> <span class="muted">noise<\/span>/);
  assert.match(statements, new RegExp(`<a href="#/results/${PAPER}\\?group=conditional_1%7Cmodel-a&amp;chunk=chunk-0&amp;item=i1">Sleep &lt;study&gt;</a> · chunk #3`));
  assert.equal($('terms-statements-label').textContent, 'Statements 1-2 of 2');

  assert.match($('terms-papers').innerHTML, new RegExp(`href="#/results/${PAPER}\\?group=conditional_1%7Cmodel-a">Open paper</a>`));
  await fire($('terms-view-cluster'), 'click', { target: { closest: (s) => (s === '[data-paper]' ? { dataset: { paper: PAPER } } : null) } });
  await settle();
  const url = asked(calls, '/clusters/C0/statements').at(-1);
  assert.equal(url.searchParams.get('paper_id'), PAPER);
  assert.equal($('terms-statements-title').textContent, 'Statements from Sleep <study>');
  assert.equal($('terms-statements-all').hidden, false);
});

test('a tree parent shows each relation of its leaves in its own direction', async () => {
  const link = (source, target) => ({ source, target, rank: 1, statement_count: 2, paper_count: 2, self_loop: false, source_cluster: { node: source, handle: `${source} handle` }, target_cluster: { node: target, handle: `${target} handle` } });
  const parent = {
    ...CLUSTER_PAGE, ...cluster('L1:0', { level: 1, label: null, term: null, parent: null, children: ['C0', 'C1'] }),
    leaves: ['C0', 'C1', 'C2'], merged_with: [], parents: [],
    relations: [link('C2', 'C9'), link('C9', 'C0')],
  };
  const { $, section, parse } = await terms({ [`${BASE}/clusters/L1%3A0`]: parent });
  await section.show(parse(`#/terms/${RUN}/clusters/L1:0`));
  const html = $('terms-cluster-relations').innerHTML;
  assert.match(html, /then →<\/span> <a href="#\/terms\/terms_a\/clusters\/C9">C9 · C9 handle<\/a>/);
  assert.match(html, /← if<\/span> <a href="#\/terms\/terms_a\/clusters\/C9">/);
});

test('a late statement page does not replace the page asked for after it', async () => {
  const answers = [];
  const { $, section, parse } = await terms({
    [`${BASE}/clusters/C0/statements`]: (url) => (url.includes('offset=50') ? new Promise((resolve) => { answers.push(resolve); }) : PAGE([NOISE_STATEMENT], { total: 60 })),
  });
  await section.show(parse(`#/terms/${RUN}/clusters/C0`));
  const slow = section.actions.loadStatements(50);
  await section.actions.loadStatements(0);
  answers[0](PAGE([STATEMENT], { total: 60, offset: 50 }));
  await slow;
  assert.equal(section.state.statements.offset, 0);
  assert.equal($('terms-statements-label').textContent, 'Statements 1-1 of 60');
  assert.match($('terms-statements').innerHTML, /item=i2/);
  assert.doesNotMatch($('terms-statements').innerHTML, /item=i1/);
});

test('a late answer of the run shown before does not replace the open run’s view', async () => {
  const OLD = '/phases_v2/api/terms/runs/terms_old';
  const oldClusters = { run_id: 'terms_old', variant: 'halves', clusters: [cluster('C7', { handle: 'old run handle' })] };
  const oldRelations = { ...RELATIONS, run_id: 'terms_old', relations: [{ ...RELATIONS.relations[0], source_cluster: { node: 'C7', handle: 'old run handle' } }] };
  const release = {};
  const slow = (name, value) => () => new Promise((resolve) => { release[name] = () => resolve(response(value)); });
  const { $, section, parse } = await terms({
    [`${BASE}/clusters`]: slow('clusters', CLUSTERS),
    [`${BASE}/decisions`]: slow('decisions', { run_id: RUN, decisions: [], clusters: { C0: { counts: { term: 1 } } } }),
    [`${BASE}/relations`]: (url) => (url.includes('min_papers=5') ? slow('relations', RELATIONS)() : RELATIONS),
    [OLD]: { ...RUN_DETAIL, run_id: 'terms_old' },
    [`${OLD}/clusters`]: oldClusters,
    [`${OLD}/decisions`]: { run_id: 'terms_old', decisions: [], clusters: {} },
    [`${OLD}/relations`]: oldRelations,
  });

  // Run A's clusters and decisions do not answer before run B is chosen.
  const first = section.show(parse(`#/terms/${RUN}/clusters`));
  await settle();
  await section.show(parse('#/terms/terms_old/clusters'));
  assert.match($('terms-clusters').innerHTML, /old run handle/);
  release.clusters();
  release.decisions();
  await first;
  await settle();
  assert.equal(section.state.runId, 'terms_old');
  assert.match($('terms-clusters').innerHTML, /old run handle/);
  assert.doesNotMatch($('terms-clusters').innerHTML, /C0 &lt;b&gt;handle/);
  assert.match($('terms-clusters-summary').textContent, /^1 row shown of 1 cluster/);

  // The same for a Relations control: a late answer of run A is dropped.
  await section.show(parse(`#/terms/${RUN}/relations`));
  $('terms-min-papers').value = '5';
  const control = section.actions.renderRelations();
  await settle();
  await section.show(parse('#/terms/terms_old/relations'));
  release.relations();
  await control;
  await settle();
  assert.match($('terms-relations').innerHTML, /old run handle/);
  assert.doesNotMatch($('terms-relations').innerHTML, /C0 handle/);
});

test('a half on the cluster page lists the statements that use it', async () => {
  const { $, section, parse, calls } = await terms({ [`${BASE}/members/h1`]: { member_id: 'h1', text: 'people <sleep> less', statements: PAGE([STATEMENT]) } });
  await section.show(parse(`#/terms/${RUN}/clusters/C0`));
  assert.match($('terms-members').innerHTML, /<td class="num">2 \/ 0<\/td>/);
  await fire($('terms-view-cluster'), 'click', { target: { closest: (s) => (s === '[data-member]' ? { dataset: { member: 'h1' } } : null) } });
  await settle();
  assert.equal(asked(calls, '/members/h1').length, 1);
  assert.match($('terms-member-statements').innerHTML, /<h3>Statements with “people &lt;sleep&gt; less”<\/h3>/);
});

test('a cluster page shows its first papers, then all of them on request', async () => {
  const papers = Array.from({ length: 23 }, (_, i) => ({ paper_id: `${i}`.padStart(64, '0'), title: `Study ${i}`, pmid: null, statement_count: 1, chunk_count: 1 }));
  const { $, section, parse } = await terms({ [`${BASE}/clusters/C0`]: { ...CLUSTER_PAGE, papers } });
  await section.show(parse(`#/terms/${RUN}/clusters/C0`));
  assert.equal($('terms-papers').innerHTML.split('<tr>').length - 1, 20);
  assert.equal($('terms-papers-more').hidden, false);
  assert.equal($('terms-papers-more').textContent, 'Show all 23 papers');
  await fire($('terms-papers-more'), 'click');
  assert.equal($('terms-papers').innerHTML.split('<tr>').length - 1, 23);
  assert.equal($('terms-papers-more').hidden, true);
});

test('an unknown cluster says so on its page', async () => {
  const { $, section, parse } = await terms({ [`${BASE}/clusters/C99`]: response({ detail: 'That cluster is not in this run.' }, { ok: false, status: 404 }) });
  await section.show(parse(`#/terms/${RUN}/clusters/C99`));
  assert.match($('terms-cluster-head').innerHTML, /Cluster unavailable/);
  assert.equal($('terms-cluster-message').textContent, 'This cluster is not in this run. Choose one in Clusters.');
});

test('a baseline cluster opens with its variant', async () => {
  const { section, parse, calls, $ } = await terms({ [`${BASE}/clusters/C0?variant=sentences`]: { ...CLUSTER_PAGE, variant: 'sentences', relations: [] } });
  await section.show(parse(`#/terms/${RUN}/clusters/C0?variant=sentences`));
  assert.equal(asked(calls, '/clusters/C0?variant=sentences').length, 1);
  assert.equal($('terms-back').href, `#/terms/${RUN}/baseline`);
  assert.match($('terms-cluster-relations').innerHTML, /Relations link half clusters only/);
});

test('relations filter by papers and show the statements of a link', async () => {
  const { $, section, parse, calls } = await terms({
    [`${BASE}/relations/C0/C1`]: { ...RELATIONS.relations[0], statements: PAGE([STATEMENT]) },
  });
  await section.show(parse(`#/terms/${RUN}/relations`));
  assert.match($('terms-relations-summary').textContent, /1 relation with at least 2 papers, of 2 in this run \(1 within one cluster\)/);
  assert.match($('terms-relations').innerHTML, /data-relation="C0\|C1"/);

  $('terms-min-papers').value = '1';
  $('terms-self-loops').checked = true;
  await fire($('terms-self-loops'), 'change');
  const url = asked(calls, '/relations?').at(-1);
  assert.equal(url.searchParams.get('min_papers'), '1');
  assert.equal(url.searchParams.get('self_loops'), 'true');

  await fire($('terms-view-relations'), 'click', { target: { closest: (s) => (s === '[data-relation]' ? { dataset: { relation: 'C0|C1' } } : null) } });
  await settle();
  assert.equal($('terms-relation-card').hidden, false);
  assert.equal($('terms-relation-title').textContent, 'Statements from C0 · C0 handle to C1 · model fit');
  assert.match($('terms-relation-body').innerHTML, /chunk=chunk-0/);
});

test('the statements of a relation close when another run opens', async () => {
  const OLD = '/phases_v2/api/terms/runs/terms_old';
  const { $, section, parse, ctx } = await terms({
    [`${BASE}/relations/C0/C1`]: { source_cluster: { node: 'C0', handle: 'C0 handle' }, target_cluster: { node: 'C1', handle: 'model fit' }, statements: PAGE([STATEMENT]) },
    [OLD]: { ...RUN_DETAIL, run_id: 'terms_old' },
    [`${OLD}/relations`]: { ...RELATIONS, run_id: 'terms_old', relations: [] },
  });
  await section.show(parse(`#/terms/${RUN}/relations`));
  await section.actions.showRelation('C0', 'C1');
  assert.equal($('terms-relation-card').hidden, false);

  $('terms-run').value = 'terms_old';
  await fire($('terms-run'), 'change');
  assert.equal(section.state.runId, RUN, 'the run changes when its route is shown');
  await section.show(parse(ctx.navigated.at(-1)));
  assert.equal($('terms-relation-card').hidden, true);
  assert.equal(section.state.relation, null);
});

test('relations show their first 200 rows, then all of them on request', async () => {
  const many = Array.from({ length: 205 }, (_, i) => ({ ...RELATIONS.relations[0], rank: i + 1, target: `C${i}` }));
  const { $, section, parse } = await terms({ [`${BASE}/relations`]: { ...RELATIONS, relations: many } });
  await section.show(parse(`#/terms/${RUN}/relations`));
  assert.equal($('terms-relations').innerHTML.split('<tr>').length - 1, 200);
  assert.equal($('terms-relations-more').textContent, 'Show all 205 relations');
  await fire($('terms-relations-more'), 'click');
  await settle();
  assert.equal($('terms-relations').innerHTML.split('<tr>').length - 1, 205);
  assert.equal($('terms-relations-more').hidden, true);
});

test('the noise sample changes on request', async () => {
  const noise = (url) => ({ run_id: RUN, variant: 'halves', sample: Number(new URL(url, 'http://l').searchParams.get('sample') || 0), total: 2, members: [{ member_id: 'h4', text: 'they <eat> more', cluster: null, as_antecedent: 0, as_consequent: 1, statement_count: 1, paper_count: 1, seeds_clustered: 0 }] });
  const { $, section, parse, calls } = await terms({ [`${BASE}/noise`]: noise });
  await section.show(parse(`#/terms/${RUN}/noise`));
  assert.match($('terms-noise').innerHTML, /<td>they &lt;eat&gt; more<\/td>/);
  assert.equal($('terms-noise-summary').textContent, '1 point picked from 2 that no cluster took.');
  await fire($('terms-noise-again'), 'click');
  await settle();
  assert.equal(asked(calls, '/noise').at(-1).searchParams.get('sample'), '1');
});

test('the baseline compares both variants, or says why it was not made', async () => {
  const made = { run_id: RUN, made: true, skipped: null, without_vector: 0, halves: COUNTS.variants.halves, sentences: COUNTS.variants.sentences, clusters: [cluster('C0', { size: 3 })] };
  const first = await terms({ [`${BASE}/baseline`]: made });
  await first.section.show(first.parse(`#/terms/${RUN}/baseline`));
  assert.match(first.$('terms-baseline').innerHTML, /<th scope="row">Clustered share<\/th><td class="num">67%<\/td><td class="num">75%<\/td>/);
  assert.match(first.$('terms-baseline-clusters').innerHTML, /href="#\/terms\/terms_a\/clusters\/C0\?variant=sentences"/);

  const second = await terms({ [`${BASE}/baseline`]: { ...made, made: false, skipped: 'too few sentence vectors', clusters: [] } });
  await second.section.show(second.parse(`#/terms/${RUN}/baseline`));
  assert.match(second.$('terms-baseline').innerHTML, /not made for this run: too few sentence vectors/);
  assert.equal(second.$('terms-baseline-clusters-card').hidden, true);
});

test('About this run gives the source, the selection, the parameters and the limits', async () => {
  const { $, section, parse } = await terms();
  await section.show(parse(`#/terms/${RUN}/about`));
  const about = $('terms-about').innerHTML;
  assert.match(about, /<dt>Collection<\/dt><dd><a href="#\/collections\/col-1">Solitude<\/a><\/dd>/);
  assert.match(about, /<dt>DuckLake snapshot<\/dt><dd>7<\/dd>/);
  assert.match(about, /<dt>Embedding cost<\/dt><dd>USD 0.01 with <code>text-embedding-3-large<\/code>/);
  assert.match($('terms-selection').innerHTML, /<th scope="row">Distinct halves<\/th><td class="num">6<\/td>/);
  assert.match($('terms-parameters').innerHTML, /Seeds \(the first one makes the result\)<\/th><td><code>42, 1, 2<\/code>/);
});

test('the map view reads the points and the clusters of its variant', async () => {
  const points = { run_id: RUN, variant: 'halves', points: 3, nodes: ['C0'], x: [0, 1, 2], y: [0, 1, 2], cluster: [-1, 0, 0] };
  const { $, section, parse, calls } = await terms({ [`${BASE}/map`]: points, [`${BASE}/map?variant=sentences`]: { ...points, variant: 'sentences' } });
  await section.show(parse(`#/terms/${RUN}/map`));
  assert.equal($('terms-map-message').textContent, '3 points in 1 cluster, 1 of them noise.');
  assert.match($('terms-map-legend').innerHTML, /21 or more papers/);
  $('terms-map-variant').value = 'sentences';
  await fire($('terms-map-variant'), 'change');
  await settle();
  assert.equal(asked(calls, '/map?variant=sentences').length, 1);
});

test('the map index finds the nearest point, clustered points first', async () => {
  install();
  const { indexPoints, nearest } = await load('sections/terms_map.js');
  const n = 64000;
  const x = Array.from({ length: n }, (_, i) => (i % 400) / 10);
  const y = Array.from({ length: n }, (_, i) => Math.floor(i / 400) / 10);
  const labels = Array.from({ length: n }, (_, i) => (i % 3 === 0 ? -1 : i % 7));
  const nodes = Array.from({ length: 7 }, (_, i) => `C${i}`);
  const clusters = Object.fromEntries(nodes.map((node, i) => [node, { node, paper_count: i * 5 }]));
  const started = Date.now();
  const index = indexPoints({ x, y, cluster: labels, nodes }, clusters);
  assert.ok(Date.now() - started < 1000, 'indexing 64,000 points is quick');
  assert.equal(index.noise.length + index.bins.reduce((sum, b) => sum + b.length, 0), n);
  assert.equal(index.members[3].length, labels.filter((l) => l === 3).length);
  const found = nearest(index, 10.01, 5.02, 0.05);
  assert.equal(x[found], 10);
  assert.equal(y[found], 5);
  assert.equal(nearest(index, 100, 100, 0.05), -1);
});

test('by number, the clusters come first and the tree parents after, level by level', async () => {
  const { sortClusters } = await load('sections/terms_render.js');
  const nodes = [cluster('C12'), cluster('L2:13', { level: 2, label: null }), cluster('C3'), cluster('L1:3', { level: 1, label: null }), cluster('L1:10', { level: 1, label: null }), cluster('C0')];
  assert.deepEqual(sortClusters(nodes, 'node', false).map((c) => c.node), ['C0', 'C3', 'C12', 'L1:3', 'L1:10', 'L2:13']);
  assert.deepEqual(sortClusters(nodes, 'node', true).map((c) => c.node), ['C12', 'C3', 'C0', 'L1:10', 'L1:3', 'L2:13']);
});

test('the renderers escape paper text and bin paper support', async () => {
  install();
  const render = await load('sections/terms_render.js');
  assert.deepEqual([1, 2, 3, 5, 6, 20, 21, 255].map(render.supportBin), [0, 1, 2, 2, 3, 3, 4, 4]);
  assert.equal(render.percent(0.7296), '73%');
  assert.equal(render.percent(null), '—');
  const html = render.statementsHtml(PAGE([{ ...STATEMENT, text: '<script>x</script>', antecedent: null, consequent: null }]), { link: (n) => `#${n}`, paperHref: () => '#p' });
  assert.doesNotMatch(html, /<script>/);
  assert.match(render.memberRows([{ member_id: '"x', text: '<b>', statement_count: 1, paper_count: 1 }]).join(''), /data-member="&quot;x"/);
  assert.match(render.spreadChart({}, {}), /no cluster counts/);
  assert.match(render.sizeChart([], []), /no clusters/);
});

// ---- Start a clustering run (terms_run.js holds the form; terms_run_test.cjs tests it) ----

test('Start a clustering run offers the open run’s collection, and an ended run joins the picker', async () => {
  let runs = RUNS;
  const { $, section, parse, ctx, calls } = await terms({
    '/phases_v2/api/terms/runs': () => runs,
    '/phases_v2/api/collections': { collections: [{ collection_id: 'col-0', name: 'Other' }, { collection_id: 'col-1', name: 'Solitude' }] },
    '/phases_v2/api/terms/estimate': { run_id: 'terms_new', snapshot: 9, statements: 4, unparsed: 0, halves: 6, refusal: null, request: null },
    'POST /phases_v2/api/terms/requests': { created: true, run_id: 'terms_new', request: { request_id: 'r1', status: 'pending' } },
    '/phases_v2/api/terms/requests/r1': { request_id: 'r1', status: 'succeeded', run_id: 'terms_new' },
  });
  await section.show(parse(`#/terms/${RUN}`));
  await fire($('terms-start'), 'click');
  assert.equal($('terms-start-card').hidden, false);
  assert.equal($('terms-start-collection').value, 'col-1');
  $('terms-start-size').value = '40';
  await fire($('terms-start-estimate'), 'click');
  await fire($('terms-start-submit'), 'click');
  assert.match($('terms-start-message').textContent, /The run is queued/);

  runs = { latest: 'terms_new', runs: [{ ...SUMMARY, run_id: 'terms_new' }, ...RUNS.runs] };
  const poll = ctx.intervals.find((i) => i.ms === 10000);
  poll.work();
  await settle();
  assert.ok($('terms-run').options.some((o) => o.value === 'terms_new'), 'the new run is offered');
  assert.equal($('terms-run').value, RUN, 'the open run stays open');
  assert.equal(calls.filter((c) => c.url.endsWith('/terms/runs')).length, 2);
});

// ---- Decisions ----

const DECISION = {
  decision_id: 'd1', run_id: RUN, node: 'C0', decision: 'term', merge_into: null, merge_into_handle: null,
  label: 'short <sleep>', definition: 'Less than six hours.', comment: 'Same as <C2>?', decided_at: '2026-12-15T12:00:00+00:00',
  decided_by_name: 'Ada Expert', decided_by_you: true,
};
const BEA = { ...DECISION, decision_id: 'd2', decision: 'merge', merge_into: 'C2', merge_into_handle: 'C2 handle', label: '', definition: '', comment: '', decided_by_name: 'Bea <Expert>', decided_by_you: false };
const clusterDecisions = (current, history = current) => ({
  run_id: RUN, node: 'C0', current, yours: current.find((d) => d.decided_by_you) || null, summary: null, history,
});

test('an expert sees the current decisions on a cluster, with the form filled from their own', async () => {
  const { $, section, parse } = await terms({
    [`${BASE}/clusters/C0/decisions`]: clusterDecisions([DECISION, BEA], [DECISION, BEA, { ...DECISION, decision_id: 'd0', decision: 'unsure' }]),
  });
  await section.show(parse(`#/terms/${RUN}/clusters/C0`));
  await settle();

  assert.equal($('terms-decision-card').hidden, false);
  const current = $('terms-decisions-current').innerHTML;
  assert.match(current, /<span class="pill ok">Term<\/span> <strong>short &lt;sleep&gt;<\/strong> <span class="muted">· You ·/);
  assert.match(current, /<span class="term-side">Comment<\/span> Same as &lt;C2&gt;\?/);
  assert.match(current, /<span class="pill progress">Merge<\/span> into <a href="#\/terms\/terms_a\/clusters\/C2">C2 · C2 handle<\/a> <span class="muted">· Bea &lt;Expert&gt; ·/);
  assert.equal($('terms-decisions-history-summary').textContent, 'History (3 decisions)');
  assert.match($('terms-decisions-history').innerHTML, /pill warn">Unsure/);
  assert.equal($('terms-decision-term').checked, true);
  assert.equal($('terms-decision-merge').checked, false);
  assert.notEqual($('terms-decision-merge'), $('terms-decision-merge-into'));
  assert.equal($('terms-decision-label').value, 'short <sleep>');
  assert.equal($('terms-decision-definition').value, 'Less than six hours.');
  assert.equal($('terms-decision-merge-row').hidden, true);
  // Merge candidates come first, then the other clusters; never the cluster itself.
  const choices = $('terms-decision-merge-into').innerHTML;
  assert.ok(choices.indexOf('value="C2"') < choices.indexOf('value="C1"'));
  assert.match(choices, /C2 · C2 &lt;b&gt;handle&lt;\/b&gt; \(merge candidate\)/);
  assert.doesNotMatch(choices, /value="C0"|value="L1:0"/);
});

const clusterPage = (node) => ({ ...CLUSTER_PAGE, ...cluster(node), merged_with: [] });

// The form of a cluster whose decisions are not loaded: empty, and Save disabled.
function assertEmptyForm($) {
  for (const value of ['term', 'not_term', 'merge', 'unsure']) assert.equal($(`terms-decision-${value}`).checked, false, value);
  for (const id of ['terms-decision-label', 'terms-decision-definition', 'terms-decision-comment']) assert.equal($(id).value, '', id);
  assert.equal($('terms-decision-merge-into').innerHTML, '');
  assert.equal($('terms-decision-merge-row').hidden, true);
  assert.equal($('terms-decision-save').disabled, true);
}

test('opening another cluster empties the form and disables Save until its decisions load', async () => {
  let release;
  const { $, section, parse, calls } = await terms({
    [`${BASE}/clusters/C0/decisions`]: clusterDecisions([DECISION]),
    [`${BASE}/clusters/C1`]: clusterPage('C1'),
    [`${BASE}/clusters/C1/decisions`]: () => new Promise((resolve) => { release = resolve; }),
    [`${BASE}/clusters/C2`]: clusterPage('C2'),
    [`${BASE}/clusters/C2/decisions`]: response({ detail: 'Decisions cannot be read or saved now. Please retry.' }, { ok: false, status: 503 }),
  });
  await section.show(parse(`#/terms/${RUN}/clusters/C0`));
  await settle();
  assert.equal($('terms-decision-label').value, 'short <sleep>');
  assert.equal($('terms-decision-save').disabled, false);

  // C1's decisions do not answer yet: nothing of C0 stays to save on C1.
  await section.show(parse(`#/terms/${RUN}/clusters/C1`));
  await settle();
  assertEmptyForm($);
  $('terms-decision-term').checked = true;
  await fire($('terms-decision-form'), 'submit');
  assert.equal(calls.filter((c) => c.method === 'POST').length, 0);

  // C2's decisions cannot be read: the form stays empty and Save disabled.
  await section.show(parse(`#/terms/${RUN}/clusters/C2`));
  await settle();
  assertEmptyForm($);
  assert.equal($('terms-decision-message').textContent,
    'Could not load the decisions: Decisions cannot be read or saved now. Please retry. Open the cluster again to decide on it.');
  await fire($('terms-decision-form'), 'submit');
  assert.equal(calls.filter((c) => c.method === 'POST').length, 0);

  // C1's late answer does not fill the form of C2.
  release(response(clusterDecisions([{ ...DECISION, node: 'C1' }])));
  await settle();
  assertEmptyForm($);
});

test('when the other clusters cannot be read, the decisions stay and Save works', async () => {
  const { $, section, parse } = await terms({
    [`${BASE}/clusters`]: response({ detail: 'Clusters cannot be read now.' }, { ok: false, status: 503 }),
    [`${BASE}/clusters/C0/decisions`]: clusterDecisions([{ ...DECISION, decision: 'merge', merge_into: 'C2' }]),
  });
  await section.show(parse(`#/terms/${RUN}/clusters/C0`));
  await settle();
  assert.match($('terms-decisions-current').innerHTML, /<strong>short &lt;sleep&gt;<\/strong>/);
  assert.equal($('terms-decision-message').textContent, 'Could not load the other clusters to merge into: Clusters cannot be read now.');
  // The merge candidate stays, chosen.
  assert.match($('terms-decision-merge-into').innerHTML, /<option value="C2" selected>C2 \(merge candidate\)<\/option>/);
  assert.equal($('terms-decision-merge-row').hidden, false);
  assert.equal($('terms-decision-save').disabled, false);
});

test('a long history tells that it shows the latest decisions', async () => {
  const { $, section, parse } = await terms({
    [`${BASE}/clusters/C0/decisions`]: { ...clusterDecisions([DECISION], [DECISION, DECISION]), history_more: true },
  });
  await section.show(parse(`#/terms/${RUN}/clusters/C0`));
  await settle();
  assert.equal($('terms-decisions-history-summary').textContent, 'History (the latest 2 decisions)');
});

test('saving a decision sends it and shows it; the table reads the decisions again', async () => {
  const { $, section, parse, calls } = await terms({
    [`POST ${BASE}/clusters/C0/decisions`]: () => clusterDecisions([{ ...DECISION, decision: 'merge', merge_into: 'C2', label: 'sleep loss' }]),
  });
  await section.show(parse(`#/terms/${RUN}/clusters`));
  assert.equal(asked(calls, `${RUN}/decisions`).length, 1);
  await section.show(parse(`#/terms/${RUN}/clusters/C0`));
  await settle();

  $('terms-decision-merge').checked = true;
  await fire($('terms-decision-merge'), 'change');
  assert.equal($('terms-decision-merge-row').hidden, false);
  $('terms-decision-merge-into').value = 'C2';
  $('terms-decision-label').value = 'sleep loss';
  await fire($('terms-decision-form'), 'submit');

  const posted = calls.filter((c) => c.method === 'POST');
  assert.equal(posted.length, 1);
  assert.match(posted[0].url, /\/terms\/runs\/terms_a\/clusters\/C0\/decisions$/);
  assert.deepEqual(posted[0].body, { decision: 'merge', label: 'sleep loss', definition: '', comment: '', merge_into: 'C2' });
  assert.equal($('terms-decision-message').textContent, 'Decision saved.');
  assert.match($('terms-decisions-current').innerHTML, /<strong>sleep loss<\/strong>/);
  assert.equal(section.state.decisions, null);
  await section.show(parse(`#/terms/${RUN}/clusters`));
  assert.equal(asked(calls, `${RUN}/decisions`).length, 2);
});

test('a decision needs a value, and a merge needs its cluster', async () => {
  const { $, section, parse, calls } = await terms();
  await section.show(parse(`#/terms/${RUN}/clusters/C0`));
  await settle();

  await fire($('terms-decision-form'), 'submit');
  assert.match($('terms-decision-message').textContent, /^Choose a decision/);
  $('terms-decision-merge').checked = true;
  $('terms-decision-merge-into').value = '';
  await fire($('terms-decision-form'), 'submit');
  assert.equal($('terms-decision-message').textContent, 'Choose the cluster to merge this cluster into.');
  assert.equal(calls.filter((c) => c.method === 'POST').length, 0);
  assert.match($('terms-decisions-current').innerHTML, /No expert has decided on this cluster yet/);
});

test('a refused decision shows the reason from the server', async () => {
  const { $, section, parse } = await terms({
    [`POST ${BASE}/clusters/C0/decisions`]: response({ detail: 'label has 201 characters; it takes 200 at most.' }, { ok: false, status: 422 }),
  });
  await section.show(parse(`#/terms/${RUN}/clusters/C0`));
  await settle();
  $('terms-decision-unsure').checked = true;
  await fire($('terms-decision-form'), 'submit');
  assert.equal($('terms-decision-message').textContent, 'label has 201 characters; it takes 200 at most.');
  assert.equal($('terms-decision-save').disabled, false);
});

test('a baseline cluster takes no decision', async () => {
  const { $, section, parse, calls } = await terms({ [`${BASE}/clusters/C0?variant=sentences`]: { ...CLUSTER_PAGE, variant: 'sentences', relations: [] } });
  await section.show(parse(`#/terms/${RUN}/clusters/C0?variant=sentences`));
  await settle();
  assert.equal($('terms-decision-card').hidden, true);
  assert.equal(asked(calls, '/decisions').length, 0);
});

test('the cluster table shows each cluster’s decisions and filters by them', async () => {
  const { $, section, parse } = await terms({
    [`${BASE}/decisions`]: {
      run_id: RUN,
      decisions: [],
      clusters: {
        C0: { counts: { term: 2 }, summary: 'term', merge_into: [], yours: 'term' },
        C1: { counts: { merge: 1, unsure: 1 }, summary: 'mixed', merge_into: ['C0'], yours: 'unsure' },
      },
    },
  });
  await section.show(parse(`#/terms/${RUN}/clusters`));
  const rows = () => $('terms-clusters').innerHTML;
  // "You" shows only when the experts disagree.
  assert.match(rows(), /<td><span class="pill ok">Term \(2\)<\/span><\/td><\/tr>/);
  assert.match(rows(), /<span class="pill progress">Merge<\/span> into <a href="#\/terms\/terms_a\/clusters\/C0">C0<\/a> <span class="pill warn">Unsure<\/span><small>You: Unsure<\/small>/);
  assert.match(rows(), /<td><span class="muted">—<\/span><\/td><\/tr>/);

  const filter = async (value) => { $('terms-decision-filter').value = value; await fire($('terms-decision-filter'), 'change'); return rows(); };
  assert.doesNotMatch(await filter('term'), /C1 ·|C2 ·/);
  assert.match(rows(), /C0 ·/);
  assert.match(await filter('unsure'), /C1 ·/);
  assert.doesNotMatch(rows(), /C0 ·/);
  assert.match(await filter('mixed'), /^<tr><td><a class="row-link" href="[^"]+">C1 ·/);
  assert.match(await filter('none'), /C2 ·/);
  assert.doesNotMatch(rows(), /C0 ·|C1 ·/);
  assert.match($('terms-clusters-summary').textContent, /^1 row shown/);
  await filter('not_merge_value');
  assert.match(rows(), /No cluster matches these filters/);
});

test('the table still shows when the decisions cannot be read', async () => {
  const { $, section, parse } = await terms({ [`${BASE}/decisions`]: response({ detail: 'Decisions cannot be read or saved now. Please retry.' }, { ok: false, status: 503 }) });
  await section.show(parse(`#/terms/${RUN}/clusters`));
  assert.match($('terms-clusters').innerHTML, /C0 ·/);
  assert.equal($('terms-decisions-message').textContent, 'Could not load the decisions: Decisions cannot be read or saved now. Please retry.');
});

test('the decisions of a run download as CSV', async () => {
  const saved = [];
  const { $, section, parse, calls } = await terms({
    [`${BASE}/decisions/export`]: () => response('run_id,cluster\n', { type: 'text/csv; charset=utf-8' }),
  });
  globalThis.URL.createObjectURL = () => 'blob:x';
  globalThis.URL.revokeObjectURL = () => {};
  globalThis.document.createElement = ((original) => (tag) => { const el = original(tag); if (tag === 'a') saved.push(el); return el; })(globalThis.document.createElement);
  await section.show(parse(`#/terms/${RUN}/clusters`));
  await fire($('terms-decisions-export'), 'click');

  assert.equal(asked(calls, '/decisions/export').length, 1);
  assert.equal(saved.at(-1).download, `healthyphases-term-decisions-${RUN}.csv`);
  assert.equal($('terms-decisions-export-message').textContent, 'The current decisions of this run are downloaded.');
  // A filter change reads the decisions again; the download message stays.
  $('terms-decision-filter').value = 'term';
  await fire($('terms-decision-filter'), 'change');
  assert.equal($('terms-decisions-export-message').textContent, 'The current decisions of this run are downloaded.');
  assert.equal($('terms-decisions-message').textContent, '');
});

test('the decision renderers escape user text and match the filters', async () => {
  const { decisionCell, matchesDecision, decisionHtml } = await load('sections/terms_decisions.js');
  assert.equal(matchesDecision(undefined, ''), true);
  assert.equal(matchesDecision(undefined, 'none'), true);
  assert.equal(matchesDecision({ counts: { term: 1 }, yours: null }, 'not_mine'), true);
  assert.equal(matchesDecision({ counts: { term: 1 }, yours: 'term' }, 'not_mine'), false);
  assert.equal(matchesDecision({ counts: { term: 1 } }, 'unsure'), false);
  assert.equal(decisionCell(undefined, (n) => n), '<span class="muted">—</span>');
  const html = decisionHtml({ ...BEA, decided_by_name: null, merge_into: '<x>', merge_into_handle: null, comment: '<script>' }, (n) => `#${n}`);
  assert.match(html, /into <a href="#&lt;x&gt;">&lt;x&gt;<\/a>/);
  assert.match(html, /· A member ·/);
  assert.match(html, /&lt;script&gt;/);
});

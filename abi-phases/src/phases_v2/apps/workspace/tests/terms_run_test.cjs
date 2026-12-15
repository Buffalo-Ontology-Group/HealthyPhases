// Terms → Start a clustering run: the estimate first, then the start; and the
// clustering requests in Runs.
const assert = require('node:assert/strict');
const { test } = require('node:test');
const { context, fire, install, load, response, routeFetch, settle } = require('./harness.cjs');

const COLLECTIONS = { collections: [{ collection_id: 'c1', name: 'Cats' }, { collection_id: 'c2', name: 'Dogs' }] };
const ESTIMATE = {
  collection_id: 'c1', min_cluster_size: 40, snapshot: 217591, run_id: 'terms_a', run_status: null,
  collection_papers: 256, papers: 255, statements: 35600, unparsed: 11, halves: 63582, halves_to_embed: 1200, halves_lost: 0,
  usd: 0.11, max_usd: 20, memory_needed: 4.4e9, memory_free: 9.8e9, disk_needed: 2.2e9, disk_free: 12e9,
  refusal: null, refused_for: null, request: null,
};
const REQUEST = {
  request_id: 'r1', status: 'pending', collection_id: 'c1', collection_name: 'Cats', min_cluster_size: 40, run_id: 'terms_a',
  estimate: { usd: 0.11, halves: 63582 }, requested_at: '2026-12-15T12:00:00', requested_by_you: true,
};

async function panel(routes = {}, onDone = () => {}) {
  const dom = install();
  const { href } = await load('router.js');
  const ctx = context({ href });
  const calls = [];
  globalThis.fetch = routeFetch({ '/phases_v2/api/collections': COLLECTIONS, ...routes }, calls);
  const { createStartPanel } = await load('sections/terms_run.js');
  const done = [];
  const start = createStartPanel(ctx, { onDone: (runId) => { done.push(runId); return onDone(runId); } });
  await start.open('c1');
  dom.$('terms-start-size').value = '40';
  return { dom, ctx, start, calls, done, $: dom.$ };
}

test('the form opens on the collection, with the default cluster size, and Start off', async () => {
  const { $, start } = await panel();
  assert.equal($('terms-start-card').hidden, false);
  assert.equal($('terms-start').getAttribute('aria-expanded'), 'true');
  assert.equal($('terms-start-title').focused, true);
  assert.deepEqual($('terms-start-collection').options.map((o) => o.textContent), ['Cats', 'Dogs']);
  assert.equal($('terms-start-collection').value, 'c1');
  assert.equal($('terms-start-submit').disabled, true);
  start.close();
  assert.equal($('terms-start-card').hidden, true);
  assert.equal($('terms-start').focused, true);
});

test('the estimate shows the counts, the cost and the room before the start', async () => {
  const { $, start, calls } = await panel({ '/phases_v2/api/terms/estimate': ESTIMATE });
  await start.estimate();
  const call = calls.find((c) => c.url.includes('/terms/estimate'));
  assert.match(call.url, /collection_id=c1&min_cluster_size=40/);
  const summary = $('terms-start-summary').innerHTML;
  assert.equal($('terms-start-summary').hidden, false);
  assert.match(summary, /<dt>Statements<\/dt><dd>35,589 in the “If X, then Y.” form, 11 others left out<\/dd>/);
  assert.match(summary, /<dt>Distinct halves<\/dt><dd>63,582<\/dd>/);
  assert.match(summary, /<dt>New halves to embed<\/dt><dd>1,200<\/dd>/);
  assert.match(summary, /<dt>Cost<\/dt><dd>USD 0.11 \(limit USD 20.00\)<\/dd>/);
  assert.match(summary, /<dt>Memory<\/dt><dd>4.4 GB needed, 9.8 GB free<\/dd>/);
  assert.match(summary, /<dt>Disk<\/dt><dd>2.2 GB needed, 12.0 GB free<\/dd>/);
  assert.equal($('terms-start-message').textContent, 'Ready to start. Cost: USD 0.11.');
  assert.equal($('terms-start-submit').disabled, false);
});

test('the start sends the estimate’s snapshot and says where to follow the run', async () => {
  const { $, start, calls, ctx } = await panel({
    '/phases_v2/api/terms/estimate': ESTIMATE,
    'POST /phases_v2/api/terms/requests': { created: true, run_id: 'terms_a', run_status: null, request: REQUEST },
  });
  await start.estimate();
  await start.submit();
  const post = calls.find((c) => c.method === 'POST');
  assert.deepEqual(post.body, { collection_id: 'c1', min_cluster_size: 40, snapshot: 217591 });
  assert.match($('terms-start-message').textContent, /The run is queued\. Its status shows in Runs/);
  assert.equal($('terms-start-follow').hidden, false);
  assert.equal($('terms-start-follow').href, '#/runs');
  assert.equal($('terms-start-submit').disabled, true);
  assert.deepEqual(ctx.toasts, ['Clustering run queued.']);
});

for (const [name, refusal] of [
  ['another active run', 'Another term clustering run is running since 2026-12-15 12:00 UTC, and the machine runs one at a time.'],
  ['a cost above the limit', 'Embedding 200,000 new halves would cost about USD 25.50, above the limit of USD 20.00.'],
  ['too little room', 'The server has too little room for this run now: it needs 4.4 GB of free memory (2.0 GB free).'],
]) {
  test(`${name} is said with the estimate, and Start stays off`, async () => {
    const { $, start } = await panel({ '/phases_v2/api/terms/estimate': { ...ESTIMATE, refusal, refused_for: 'x' } });
    await start.estimate();
    assert.equal($('terms-start-message').textContent, refusal);
    assert.equal($('terms-start-message').className, 'msg bad');
    assert.equal($('terms-start-submit').disabled, true);
  });
}

test('a refusal at the start is shown, and Start stays off until a new estimate', async () => {
  const { $ } = await panel({
    '/phases_v2/api/terms/estimate': ESTIMATE,
    'POST /phases_v2/api/terms/requests': response({ detail: 'Another term clustering run is pending since 2026-12-15 12:00 UTC.' }, { ok: false, status: 409 }),
  });
  await fire($('terms-start-estimate'), 'click');
  assert.equal($('terms-start-submit').disabled, false);
  await fire($('terms-start-submit'), 'click');
  assert.equal($('terms-start-message').textContent, 'Another term clustering run is pending since 2026-12-15 12:00 UTC.');
  assert.equal($('terms-start-submit').disabled, true);
  assert.equal($('terms-start-estimate').disabled, false);
});

test('the buttons and fields are bound: open, close, estimate and a change of input', async () => {
  const { $, start } = await panel({ '/phases_v2/api/terms/estimate': ESTIMATE });
  await fire($('terms-start-close'), 'click');
  assert.equal($('terms-start-card').hidden, true);
  await fire($('terms-start'), 'click');
  assert.equal($('terms-start-card').hidden, false);
  await fire($('terms-start-estimate'), 'click');
  assert.ok(start.state.estimate);
  await fire($('terms-start-size'), 'input');
  assert.equal(start.state.estimate, null);
  await fire($('terms-start-estimate'), 'click');
  await fire($('terms-start-collection'), 'change');
  assert.equal(start.state.estimate, null);
  assert.equal($('terms-start-submit').disabled, true);
});

test('the run’s status is asked every 10 seconds only while Terms is open and visible', async () => {
  let open = true;
  const dom = install();
  const { href } = await load('router.js');
  const ctx = context({ href });
  const calls = [];
  globalThis.fetch = routeFetch({
    '/phases_v2/api/collections': COLLECTIONS,
    '/phases_v2/api/terms/estimate': ESTIMATE,
    'POST /phases_v2/api/terms/requests': { created: true, run_id: 'terms_a', request: REQUEST },
    '/phases_v2/api/terms/requests/r1': REQUEST,
  }, calls);
  const { createStartPanel } = await load('sections/terms_run.js');
  const start = createStartPanel(ctx, { active: () => open });
  await start.open('c1');
  dom.$('terms-start-size').value = '40';
  await start.estimate();
  await start.submit();
  const poll = ctx.intervals.find((i) => i.ms === 10000);
  const asked = () => calls.filter((c) => c.url.endsWith('/terms/requests/r1')).length;
  poll.work();
  await settle();
  assert.equal(asked(), 1);
  open = false;
  poll.work();
  open = true;
  dom.document.hidden = true;
  poll.work();
  await settle();
  assert.equal(asked(), 1);
});

test('a run already queued is shown, not started again', async () => {
  const queued = { ...REQUEST, status: 'running', requested_by_you: false, requested_by_name: 'Bea Example' };
  const { $, start } = await panel({ '/phases_v2/api/terms/estimate': { ...ESTIMATE, request: queued } });
  await start.estimate();
  assert.equal($('terms-start-message').textContent, 'This run is running already (requested by Bea Example). Follow it in Runs.');
  assert.equal($('terms-start-follow').hidden, false);
  assert.equal($('terms-start-submit').disabled, true);
});

test('a run that exists already is opened, not started again', async () => {
  const { $, start } = await panel({ '/phases_v2/api/terms/estimate': { ...ESTIMATE, run_status: 'succeeded' } });
  await start.estimate();
  assert.equal($('terms-start-message').textContent, 'A run with these settings exists already. Open it.');
  assert.equal($('terms-start-open').hidden, false);
  assert.equal($('terms-start-open').href, '#/terms/terms_a');
  assert.equal($('terms-start-submit').disabled, true);
});

test('a repeated start shows the existing request', async () => {
  const { $, start, ctx } = await panel({
    '/phases_v2/api/terms/estimate': ESTIMATE,
    'POST /phases_v2/api/terms/requests': { created: false, run_id: 'terms_a', run_status: null, request: REQUEST },
  });
  await start.estimate();
  await start.submit();
  assert.equal($('terms-start-message').textContent, 'This run is pending already. Follow it in Runs.');
  assert.deepEqual(ctx.toasts, ['This clustering run exists already.']);
});

test('a bad cluster size is said before any call', async () => {
  const { $, start, calls } = await panel();
  for (const [value, words] of [['', /whole number/], ['1', /from 2 to 1000/], ['4.5', /whole number/], ['1001', /from 2 to 1000/]]) {
    $('terms-start-size').value = value;
    await start.estimate();
    assert.match($('terms-start-message').textContent, words);
  }
  assert.equal(calls.filter((c) => c.url.includes('/terms/')).length, 0);
});

test('a new collection or size asks for a new estimate', async () => {
  const { $, start } = await panel({ '/phases_v2/api/terms/estimate': ESTIMATE });
  await start.estimate();
  start.clearEstimate();
  assert.equal($('terms-start-submit').disabled, true);
  assert.equal($('terms-start-summary').hidden, true);
  assert.equal(start.state.estimate, null);
});

test('an estimate that comes back after a change is dropped', async () => {
  let answer;
  const { $, start } = await panel({ '/phases_v2/api/terms/estimate': () => new Promise((resolve) => { answer = resolve; }) });
  const late = start.estimate();
  await settle();
  start.clearEstimate();
  answer(ESTIMATE);
  await late;
  assert.equal($('terms-start-submit').disabled, true);
  assert.equal(start.state.estimate, null);
});

test('when the run ends, Terms is told its run id', async () => {
  let status = 'running';
  const { $, start, done } = await panel({
    '/phases_v2/api/terms/estimate': ESTIMATE,
    'POST /phases_v2/api/terms/requests': { created: true, run_id: 'terms_a', request: REQUEST },
    '/phases_v2/api/terms/requests/r1': () => ({ ...REQUEST, status, run_id: 'terms_written' }),
  });
  await start.estimate();
  await start.submit();
  await start.poll();
  assert.deepEqual(done, []);
  status = 'succeeded';
  await start.poll();
  assert.deepEqual(done, ['terms_written']);
  assert.equal($('terms-start-open').href, '#/terms/terms_written');
  await start.poll();
  assert.deepEqual(done, ['terms_written'], 'an ended run is not asked for again');
});

test('when the run list cannot be read after the run ends, the next poll tries again', async () => {
  let fail = true;
  const { $, start, done } = await panel({
    '/phases_v2/api/terms/estimate': ESTIMATE,
    'POST /phases_v2/api/terms/requests': { created: true, run_id: 'terms_a', request: REQUEST },
    '/phases_v2/api/terms/requests/r1': { ...REQUEST, status: 'succeeded', run_id: 'terms_written' },
  }, () => { if (fail) { fail = false; throw new Error('runs down'); } });
  await start.estimate();
  await start.submit();
  await start.poll();
  assert.deepEqual(done, ['terms_written']);
  assert.equal(start.state.request.status, 'pending', 'still followed');
  assert.equal($('terms-start-open').hidden, true);
  await start.poll();
  assert.deepEqual(done, ['terms_written', 'terms_written']);
  assert.equal(start.state.request.status, 'succeeded');
  assert.equal($('terms-start-open').href, '#/terms/terms_written');
  await start.poll();
  assert.equal(done.length, 2, 'then it stops');
});

test('a failed run says why', async () => {
  const { $, start } = await panel({
    '/phases_v2/api/terms/estimate': ESTIMATE,
    'POST /phases_v2/api/terms/requests': { created: true, run_id: 'terms_a', request: REQUEST },
    '/phases_v2/api/terms/requests/r1': { ...REQUEST, status: 'failed', error: 'SelectionError: no statements' },
  });
  await start.estimate();
  await start.submit();
  await start.poll();
  assert.equal($('terms-start-message').textContent, 'The run failed: SelectionError: no statements. See Runs.');
});

test('Runs lists the clustering requests, a finished one linking to Terms', async () => {
  install();
  const { href } = await load('router.js');
  const { termRequestRows } = await load('sections/terms_run.js');
  const html = termRequestRows([
    { ...REQUEST, status: 'succeeded', run_id: 'terms_written' },
    { ...REQUEST, request_id: 'r2', status: 'failed', error: 'killed <b>', collection_name: null, requested_by_you: false, requested_by_name: 'Bea' },
  ], href);
  assert.match(html, /<a class="row-link" href="#\/terms\/terms_written">Cats<\/a>/);
  assert.match(html, /USD 0\.11 · 63,582 halves/);
  assert.match(html, /Archived or unknown collection/);
  assert.match(html, /<small>killed &lt;b&gt;<\/small>/);
  assert.match(html, /<td>Bea<\/td>/);
  assert.match(termRequestRows([], href), /No term clustering runs yet\. Start one from Terms\./);
});

test('Runs shows the clustering requests under its owner filter', async () => {
  const dom = install();
  const { href } = await load('router.js');
  const calls = [];
  globalThis.fetch = routeFetch({ '/phases_v2/api/terms/requests': { requests: [REQUEST] } }, calls);
  const { loadTermRequests, showTermRequests } = await load('sections/terms_run.js');
  const mine = await loadTermRequests('mine');
  assert.match(calls[0].url, /\/terms\/requests\?limit=20&owner=mine$/);
  assert.equal(dom.$('run-terms').innerHTML, '', 'loading alone shows nothing');
  showTermRequests(mine, href);
  assert.match(dom.$('run-terms').innerHTML, /Cats/);
  globalThis.fetch = routeFetch({ '/phases_v2/api/terms/requests': response({ detail: 'down' }, { ok: false, status: 503 }) });
  const failed = await loadTermRequests('all');
  assert.equal(failed.error.message, 'down');
  showTermRequests(failed, href);
  assert.equal(dom.$('run-terms-message').textContent, 'Could not load the term clustering runs: down');
  assert.match(dom.$('run-terms').innerHTML, /Cats/, 'the rows shown stay');
});

test('a price under a cent is not shown as zero', async () => {
  install();
  const { usd } = await load('sections/terms_run.js');
  assert.equal(usd(0.0012), 'under USD 0.01');
  assert.equal(usd(0), 'USD 0.00');
  assert.equal(usd(0.11), 'USD 0.11');
  assert.equal(usd(25.5), 'USD 25.50');
});

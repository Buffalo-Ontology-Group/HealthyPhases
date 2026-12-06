// Collections: the Schedules card of a saved collection.
const assert = require('node:assert/strict');
const { test } = require('node:test');
const { context, install, load, response, routeFetch, settle } = require('./harness.cjs');

const API = '/phases_v2/api';
const URL = `${API}/collections/c1/schedules`;
const COLLECTION = { owned_by_you: true, can_change: true, collection_id: 'c1', name: 'Research', description: '', member_count: 1, paper_count: 1, updated_at: '2026-12-01T10:00:00+00:00' };
const DETAIL = { ...COLLECTION, members: [], papers: [], paper_count: 0, status_counts: {}, unsupported: 0, truncated: false };
const PROMPTS = { prompts: [
  { prompt_id: 'what-aaaaaaaa11111111', name: 'solitude_what', output_key: 'what' },
  { prompt_id: 'what-bbbbbbbb22222222', name: 'solitude_what', output_key: 'what' },
  { prompt_id: 'when-cccccccc33333333', name: '<b>solitude_when</b>', output_key: 'when' },
] };
const MODELS = { models: [
  { model_id: 'openai/gpt-4.1-mini', display_name: 'GPT-4.1 mini', available: true },
  { model_id: 'example/old', display_name: 'Old model', available: false },
] };
const CHUNKERS = { chunkers: [{ chunker_id: 'window_1', name: 'Window', version: 1 }, { chunker_id: 'window_2', name: 'Window', version: 2 }] };
const PROCESS = { chunker_id: 'window_1', prompt_ids: ['what-aaaaaaaa11111111', 'when-cccccccc33333333'], model_id: 'openai/gpt-4.1-mini' };
const SCHEDULE = {
  schedule_id: 's1', source: { query: 'solitude <b>', start_date: '2020-01-01', end_date: '' }, interval_hours: 24, process: PROCESS,
  enabled: true, next_run_at: '2026-12-06T19:10:00+00:00', can_change: true, owned_by_you: true,
  status: 'succeeded', started_at: '2026-12-05T19:10:00+00:00', finished_at: '2026-12-05T20:00:00+00:00',
  matches: 321, members_added: 4, downloads_queued: 4, waiting_for_retry: 65, work_reason: '4 new papers in the collection.',
  request_id: 'r-9', request_status: 'succeeded', error: '',
};

async function mount(routes = {}, { collection = COLLECTION } = {}) {
  const dom = install();
  const { href, parse } = await load('router.js');
  const { confirmAction } = await load('ui.js');
  const ctx = context({ href, confirm: confirmAction, sections: { runs: { useCollection() {} } } });
  const calls = [];
  globalThis.fetch = routeFetch({
    [`${API}/locations`]: { locations: [{ prefix: 'phases_v2', name: 'phases_v2 (all)' }] },
    [`${API}/collections`]: { collections: [collection] },
    [`${API}/collections/c1`]: { ...DETAIL, ...collection },
    [`${API}/sources/pubmed`]: { available: true, queries: [] },
    [`${API}/chunkers`]: CHUNKERS,
    [`${API}/prompts`]: PROMPTS,
    [`${API}/models`]: MODELS,
    [`GET ${URL}`]: { schedules: [SCHEDULE] },
    ...routes,
  }, calls);
  const { create } = await load('sections/collections.js');
  const section = create(dom.$('section-collections'), ctx);
  await section.show(parse('#/collections/c1'));
  await settle();
  return { dom, ctx, section, calls, $: dom.$, a: section.schedules.actions };
}

const writes = (calls) => calls.filter((c) => c.method !== 'GET' && !c.url.endsWith('/count'));
const choose = (select, values) => { for (const option of select.options) option.selected = values.includes(option.value); };

function fillForm($, { query = 'loneliness', prompts = ['what-bbbbbbbb22222222'] } = {}) {
  $('col-sch-query').value = query;
  $('col-sch-frequency').value = '168';
  $('col-sch-chunker').value = 'window_2';
  choose($('col-sch-prompts'), prompts);
}

// ---- The list ----

test('each schedule shows its search, frequency, process with prompt versions, state, last run and run link, escaped', async () => {
  const { $ } = await mount();
  assert.equal($('col-sch-card').hidden, false);
  const [row] = $('col-sch-rows').children;
  const html = row.innerHTML;
  assert.match(html, /<strong>solitude &lt;b&gt;<\/strong><small>Published from 2020-01-01 · Every day<\/small>/);
  assert.match(html, /<small>Chunker: Window v1<\/small><small>Prompt: solitude_what · version 11111111<\/small><small>Prompt: &lt;b&gt;solitude_when&lt;\/b&gt; · version 33333333<\/small><small>Model: GPT-4.1 mini<\/small>/);
  assert.match(html, /pill ok">On<\/span> <span class="pill ok">Last run succeeded<\/span><small>Next run: /);
  assert.match(html, /321 PubMed Central matches · 4 papers added/);
  assert.match(html, /4 downloads queued · 65 papers waiting for retry/);
  assert.match(html, /4 new papers in the collection\./);
  assert.match(html, /<a href="#\/runs\/r-9">Pipeline run<\/a> \(succeeded\)/);
  assert.deepEqual(row.lastElementChild.children.map((b) => b.textContent), ['Turn off', 'Edit', 'Delete']);
  assert.equal($('col-sch-summary').textContent, '1 of 1 schedule turned on.');
});

test('an error shows as it is, and a turned-off schedule has no next run', async () => {
  const failed = { ...SCHEDULE, enabled: false, next_run_at: null, status: 'failed', error: 'PubMed is not available: <timeout>.' };
  const { $ } = await mount({ [`GET ${URL}`]: { schedules: [failed] } });
  const html = $('col-sch-rows').children[0].innerHTML;
  assert.match(html, /pill neutral">Off<\/span> <span class="pill bad">Last run failed<\/span><small>Turned off: no next run<\/small><small class="bad">PubMed is not available: &lt;timeout&gt;\.<\/small>/);
  assert.equal($('col-sch-rows').children[0].lastElementChild.children[0].textContent, 'Turn on');
});

test('a schedule that has not run yet says so', async () => {
  const fresh = { ...SCHEDULE, status: 'idle', started_at: null, finished_at: null, matches: null, request_id: '' };
  const { $ } = await mount({ [`GET ${URL}`]: { schedules: [fresh] } });
  const html = $('col-sch-rows').children[0].innerHTML;
  assert.match(html, /Not run yet/);
  assert.match(html, /No run yet/);
  assert.doesNotMatch(html, /Pipeline run/);
});

test('a new collection has no Schedules card', async () => {
  const { $, section } = await mount();
  const { parse } = await load('router.js');
  await section.show(parse('#/collections/new'));
  assert.equal($('col-sch-card').hidden, true);
});

// ---- The add form ----

test('the form offers available models only and each prompt with its version', async () => {
  const { $ } = await mount();
  assert.deepEqual($('col-sch-model').options.map((o) => o.value), ['openai/gpt-4.1-mini']);
  assert.deepEqual($('col-sch-prompts').options.map((o) => o.textContent), [
    'solitude_what · version 11111111', 'solitude_what · version 22222222', '<b>solitude_when</b> · version 33333333',
  ]);
  assert.equal($('col-sch-prompts').selectedOptions.length, 0);
  assert.equal($('col-sch-form').hidden, false);
});

test('a schedule is added with the counted search and the chosen process', async () => {
  const created = { ...SCHEDULE, schedule_id: 's2' };
  const { $, a, calls, ctx } = await mount({
    [`POST ${URL}/count`]: (_url, options) => ({ ...JSON.parse(options.body), total: 321, large: false, limit: 1000 }),
    [`POST ${URL}`]: created,
  });
  fillForm($);
  $('col-sch-start').value = '2021-01-01';
  await a.count();
  assert.equal($('col-sch-count-message').textContent, 'This finds 321 PubMed Central papers.');
  assert.equal($('col-sch-accept-row').hidden, true);
  await a.save();
  const [post] = writes(calls);
  assert.deepEqual([post.method, post.url, post.body], ['POST', URL, {
    source: { query: 'loneliness', start_date: '2021-01-01', end_date: '' },
    process: { chunker_id: 'window_2', prompt_ids: ['what-bbbbbbbb22222222'], model_id: 'openai/gpt-4.1-mini' },
    interval_hours: 168,
    accept_large: false,
  }]);
  assert.match($('col-sch-form-message').textContent, /Schedule added\. Its first run starts at /);
  assert.equal($('col-sch-query').value, '');
  assert.deepEqual(ctx.toasts, ['Schedule added.']);
});

test('adding counts first when the search was not counted, and needs a query and a process', async () => {
  const { $, a, calls } = await mount({
    [`POST ${URL}/count`]: { total: 3, large: false, limit: 1000 },
    [`POST ${URL}`]: SCHEDULE,
  });
  await assert.rejects(a.save(), /Enter the PubMed query/);
  $('col-sch-query').value = 'loneliness';
  await assert.rejects(a.save(), /at least one prompt/);
  fillForm($);
  await a.save();
  assert.deepEqual(calls.filter((c) => c.method === 'POST').map((c) => c.url), [`${URL}/count`, URL]);
});

test('above 1,000 papers the form warns, and adds the schedule only after "I accept"', async () => {
  const { $, a, calls } = await mount({
    [`POST ${URL}/count`]: { total: 44260, large: true, limit: 1000 },
    [`POST ${URL}`]: SCHEDULE,
  });
  fillForm($, { query: 'suicide' });
  await a.count();
  assert.match($('col-sch-count-message').textContent, /^This finds 44,260 PubMed Central papers\. Warning: this is more than 1,000 papers/);
  assert.equal($('col-sch-count-message').className, 'msg warn');
  assert.equal($('col-sch-accept-row').hidden, false);
  await assert.rejects(a.save(), /Check "I accept"/);
  assert.equal(writes(calls).length, 0);
  $('col-sch-accept').checked = true;
  await a.save();
  assert.equal(writes(calls)[0].body.accept_large, true);
});

test('a changed search drops the count and the "I accept"', async () => {
  const { $, a } = await mount({ [`POST ${URL}/count`]: { total: 5000, large: true, limit: 1000 } });
  fillForm($, { query: 'suicide' });
  await a.count();
  $('col-sch-accept').checked = true;
  $('col-sch-query').value = 'suicide prevention';
  $('col-sch-query').listeners.input[0]();
  assert.equal($('col-sch-accept').checked, false);
  assert.equal($('col-sch-accept-row').hidden, true);
  assert.equal($('col-sch-count-message').textContent, '');
});

test('a search that grew past 1,000 after the count asks for "I accept" from the server’s answer', async () => {
  const { $, a } = await mount({
    [`POST ${URL}/count`]: { total: 999, large: false, limit: 1000 },
    [`POST ${URL}`]: () => response({ detail: { message: 'This search finds 1,002 PubMed Central papers, which is more than 1,000.', matches: 1002, limit: 1000 } }, { ok: false, status: 409 }),
  });
  fillForm($);
  await assert.rejects(a.save(), /finds 1,002 PubMed Central papers/);
  assert.equal($('col-sch-accept-row').hidden, false);
  assert.match($('col-sch-count-message').textContent, /This finds 1,002 PubMed Central papers/);
});

// ---- Edit, turn on or off, delete ----

test('editing keeps the search, shows the stored versions, and warns when the process changes', async () => {
  const saved = { ...SCHEDULE, interval_hours: 168 };
  const { $, a, calls } = await mount({ [`PATCH ${URL}/s1`]: saved });
  await a.startEdit(SCHEDULE);
  assert.equal($('col-sch-query').disabled, true);
  assert.equal($('col-sch-query').value, 'solitude <b>');
  assert.equal($('col-sch-count-row').hidden, true);
  assert.deepEqual($('col-sch-prompts').selectedOptions.map((o) => o.value), PROCESS.prompt_ids);
  assert.equal($('col-sch-save').textContent, 'Save schedule');
  assert.equal($('col-sch-process-warning').textContent, '');
  choose($('col-sch-prompts'), ['what-bbbbbbbb22222222']);
  $('col-sch-prompts').listeners.change[0]();
  assert.match($('col-sch-process-warning').textContent, /next run processes all papers of this collection with the new chunker, prompts and model/);
  $('col-sch-frequency').value = '168';
  await a.save();
  const [patch] = writes(calls);
  assert.deepEqual([patch.method, patch.url, patch.body], ['PATCH', `${URL}/s1`, {
    interval_hours: 168,
    process: { chunker_id: 'window_1', prompt_ids: ['what-bbbbbbbb22222222'], model_id: 'openai/gpt-4.1-mini' },
  }]);
  assert.equal($('col-sch-query').disabled, false);
  assert.equal($('col-sch-save').textContent, 'Add schedule');
});

test('a frequency change alone sends no process, so the next run does not redo the collection', async () => {
  const { $, a, calls } = await mount({ [`PATCH ${URL}/s1`]: SCHEDULE });
  // Stored in another order than the list offers: still the same process.
  await a.startEdit({ ...SCHEDULE, process: { ...PROCESS, prompt_ids: [...PROCESS.prompt_ids].reverse() } });
  assert.equal($('col-sch-process-warning').textContent, '');
  $('col-sch-frequency').value = '168';
  await a.save();
  assert.deepEqual(writes(calls)[0].body, { interval_hours: 168 });
});

test('an edit with nothing changed sends nothing', async () => {
  const { a, $, calls } = await mount();
  await a.startEdit(SCHEDULE);
  await a.save();
  assert.equal(writes(calls).length, 0);
  assert.equal($('col-sch-form-message').textContent, 'Nothing changed.');
});

test('a stored model that is no longer available stays selected, so a frequency change alone sends no process', async () => {
  const stored = { ...SCHEDULE, process: { ...PROCESS, model_id: 'example/old' } };
  const { $, a, calls } = await mount({ [`PATCH ${URL}/s1`]: stored });
  await a.startEdit(stored);
  assert.equal($('col-sch-model').value, 'example/old');
  const option = $('col-sch-model').options.find((o) => o.value === 'example/old');
  assert.equal(option.textContent, 'Old model (not available here)');
  assert.equal(option.disabled, false);
  assert.match($('col-sch-process-warning').textContent, /The model of this schedule, Old model, is not available here, so its pipeline runs fail/);
  assert.doesNotMatch($('col-sch-process-warning').textContent, /next run processes all papers/);
  $('col-sch-frequency').value = '168';
  await a.save();
  assert.deepEqual(writes(calls).map((c) => c.body), [{ interval_hours: 168 }]);
  // The add form never offers a model that is not available.
  assert.deepEqual($('col-sch-model').options.map((o) => o.value), ['openai/gpt-4.1-mini']);
});

test('choosing another model for a stored model that is not available warns about the change of process', async () => {
  const stored = { ...SCHEDULE, process: { ...PROCESS, model_id: 'example/old' } };
  const { $, a, calls } = await mount({ [`PATCH ${URL}/s1`]: stored });
  await a.startEdit(stored);
  $('col-sch-model').value = 'openai/gpt-4.1-mini';
  $('col-sch-model').listeners.change[0]();
  assert.match($('col-sch-process-warning').textContent, /next run processes all papers/);
  assert.doesNotMatch($('col-sch-process-warning').textContent, /not available here/);
  await a.save();
  assert.equal(writes(calls)[0].body.process.model_id, 'openai/gpt-4.1-mini');
});

test('turning off and on sends only enabled', async () => {
  const { a, $, calls } = await mount({ [`PATCH ${URL}/s1`]: { ...SCHEDULE, enabled: false } });
  await a.toggle(SCHEDULE);
  assert.deepEqual(writes(calls).map((c) => [c.method, c.url, c.body]), [['PATCH', `${URL}/s1`, { enabled: false }]]);
  assert.match($('col-sch-message').textContent, /Schedule turned off/);
  await a.toggle({ ...SCHEDULE, enabled: false });
  assert.deepEqual(writes(calls)[1].body, { enabled: true });
});

test('deleting asks first, says what stays, and sends nothing when cancelled', async () => {
  const { a, $, calls } = await mount({ [`DELETE ${URL}/s1`]: { deleted: true } });
  const cancelled = a.remove(SCHEDULE);
  assert.match($('confirm-title').textContent, /Delete the schedule for "solitude <b>"/);
  assert.match($('confirm-body').children.map((p) => p.textContent).join(' '), /keeps the saved search, its papers and their results/);
  assert.equal($('confirm-ok').className, 'danger-solid');
  $('confirm-cancel').onclick();
  assert.equal(await cancelled, false);
  assert.equal(writes(calls).length, 0);
  const deleted = a.remove(SCHEDULE);
  await $('confirm-ok').onclick();
  assert.equal(await deleted, true);
  assert.deepEqual(writes(calls).map((c) => [c.method, c.url]), [['DELETE', `${URL}/s1`]]);
  assert.equal($('col-sch-message').textContent, 'Schedule deleted.');
});

// ---- Read-only ----

test('someone else’s collection shows its schedules read-only', async () => {
  const theirs = { ...COLLECTION, owned_by_you: false, owner_name: 'Bea Example', can_change: false, read_only_reason: 'Only Bea changes it.' };
  const { $, a, calls } = await mount({ [`GET ${URL}`]: { schedules: [{ ...SCHEDULE, can_change: false, owned_by_you: false }] } }, { collection: theirs });
  const [row] = $('col-sch-rows').children;
  assert.match(row.innerHTML, /solitude &lt;b&gt;/);
  assert.equal(row.lastElementChild.children.length, 0);
  assert.equal($('col-sch-form').hidden, true);
  assert.equal($('col-sch-read-only').hidden, false);
  fillForm($);
  await assert.rejects(a.save(), /Only who can change this collection/);
  assert.equal(writes(calls).length, 0);
});

test('a schedule in progress is read again every 10 seconds while the page is open', async () => {
  const { ctx, calls, section } = await mount({ [`GET ${URL}`]: { schedules: [{ ...SCHEDULE, status: 'downloading' }] } });
  const reads = () => calls.filter((c) => c.method === 'GET' && c.url === URL).length;
  const before = reads();
  const poll = ctx.intervals.find((i) => i.ms === 10000);
  poll.work();
  await settle();
  assert.equal(reads(), before + 1);
  section.hide();
  poll.work();
  await settle();
  assert.equal(reads(), before + 1);
});

test('a turned-on schedule whose next run is due is followed until its run shows', async () => {
  const { followed } = await load('sections/collection_schedules.js');
  const now = Date.parse('2026-12-06T08:00:00Z');
  const due = { status: 'idle', enabled: true, next_run_at: '2026-12-06T07:59:00Z' };
  assert.equal(followed(due, now), true);
  assert.equal(followed({ ...due, next_run_at: '2026-12-06T09:00:00Z' }, now), false);
  assert.equal(followed({ ...due, enabled: false, next_run_at: null }, now), false);
  assert.equal(followed({ ...due, status: 'waiting', next_run_at: null }, now), true);

  const fresh = { ...SCHEDULE, status: 'idle', started_at: null, next_run_at: new Date(Date.now() - 1000).toISOString() };
  const { ctx, calls } = await mount({ [`GET ${URL}`]: { schedules: [fresh] } });
  const reads = () => calls.filter((c) => c.method === 'GET' && c.url === URL).length;
  const before = reads();
  ctx.intervals.find((i) => i.ms === 10000).work();
  await settle();
  assert.equal(reads(), before + 1);
});

test('a poll does not replace the message of the last action', async () => {
  const { $, a, ctx } = await mount({
    [`GET ${URL}`]: { schedules: [{ ...SCHEDULE, status: 'running' }] },
    [`PATCH ${URL}/s1`]: { ...SCHEDULE, enabled: false },
  });
  await a.toggle(SCHEDULE);
  ctx.intervals.find((i) => i.ms === 10000).work();
  await settle();
  assert.match($('col-sch-message').textContent, /A run in progress goes on to its end/);
  assert.equal($('col-sch-summary').textContent, '1 of 1 schedule turned on.');
});

// Search: everything the phases_v2 Reverse Search app did.
const assert = require('node:assert/strict');
const { test } = require('node:test');
const { context, install, load, response, routeFetch, settle } = require('./harness.cjs');

const relation = {
  subject_process: 'Practicing meditation', subject_participant: 'Meditation practitioner',
  target_process: 'Experiencing stress', direction: 'decreases', evidence_text: 'Meditation decreased stress.',
};
const page = (extra = {}) => ({ query: '', mode: 'semantic', hits: [], total: 0, next_offset: null, snapshot: 7, ...extra });

async function search(routes = {}, { showHidden = false } = {}) {
  const dom = install();
  const { href, parse } = await load('router.js');
  const ctx = context({ href });
  const calls = [];
  globalThis.fetch = routeFetch({
    '/phases_v2/api/search/prompts': { prompts: ['Effects', 'Causes'] },
    '/phases_v2/api/search/models': { models: ['model-a'] },
    '/phases_v2/api/search/paths': { paths: ['phases_v2', 'phases_v2/a'] },
    '/phases_v2/api/models': { models: [{ model_id: 'model-a', display_name: 'Model A' }] },
    ...routes,
  }, calls);
  const { create, HIDDEN } = await load('sections/search.js');
  // The Effects code stays while its mode is hidden, so its tests show it.
  if (showHidden) HIDDEN.modes.delete('effects'); else HIDDEN.modes.add('effects');
  const section = create(dom.$('section-search'), ctx);
  return { dom, ctx, section, parse, calls, $: dom.$, a: section.actions, render: await load('sections/search_render.js') };
}

const lastSearch = (calls) => new URL(calls.filter((c) => /\/(semantic|keyword|effects)\?/.test(c.url)).at(-1).url, 'http://local');

// ---- Rendering ----

test('single relations, arrays and extraction envelopes render typed directed graphs', async () => {
  const { render } = await search();
  for (const payload of [relation, [relation], { relations: [relation, relation] }]) {
    const rendered = render.renderExtraction(JSON.stringify(payload), '');
    for (const text of [/Independent continuant/, /From \/ subject/, /To \/ target/, /Meditation practitioner/, /Practicing meditation/, /Experiencing stress/, /Meditation decreased stress/, /Decreases/]) {
      assert.match(rendered, text);
    }
  }
});

test('all three directions are explicit without relying on colour', async () => {
  const { render } = await search();
  for (const [direction, label] of [['increases', 'Increases'], ['decreases', 'Decreases'], ['no-effect', 'Neutral (no effect)']]) {
    const rendered = render.renderExtraction(JSON.stringify({ ...relation, direction }), '');
    assert.ok(rendered.includes(label));
    assert.ok(rendered.includes(`relation-edge ${direction}`));
  }
});

test('unknown, incomplete and mixed payloads keep their full JSON instead of inventing a graph', async () => {
  const { render } = await search();
  for (const payload of [null, [], {}, { other: 'value' }, { ...relation, direction: 'unknown' },
    { ...relation, subject_process: '' }, { relations: [relation, { other: 'value' }] }]) {
    const rendered = render.renderExtraction(JSON.stringify(payload), '');
    assert.match(rendered, /json-payload/);
    assert.doesNotMatch(rendered, /relation-flow/);
  }
  assert.match(render.renderExtraction('{broken JSON', ''), /\{broken JSON/);
  assert.match(render.renderExtraction('Ordinary claim', ''), /Ordinary claim/);
});

test('untrusted node text and evidence stay escaped in keyword mode', async () => {
  const { render } = await search();
  const malicious = '<img src=x onerror=alert(1)> & mark';
  const rendered = render.renderExtraction(JSON.stringify({ ...relation, subject_process: malicious, evidence_text: malicious }), 'mark img amp lt', 'keyword');
  assert.doesNotMatch(rendered, /<img/);
  assert.match(rendered, /&lt;<mark>img<\/mark>/);
  assert.match(rendered, /&amp; <mark>mark<\/mark>/);
});

const argument = {
  arguer: 'cited', citation: '[27][,][28]', conclusion: 'Being alone induces loneliness.',
  quote: 'Being alone can of course induce loneliness[27][,][28]', status: 'finding',
  premises: [{ statement: 'Two cohort studies.', quote: 'in two cohorts' }], suppositions: ['Loneliness is self-reported.'],
  subject: 'spending time alone', direction: 'increases', target: 'experiencing loneliness',
  opposes: [{ claim: 'Solitude is restful.', link: 'contradicts', quote: 'not restful' }],
};

test('arguments render as a claim with its arguer, effect, premises and what it argues against', async () => {
  const { render } = await search();
  const rendered = render.renderExtraction(JSON.stringify(argument), '');
  for (const text of [/Cited: \[27\]\[,\]\[28\] · Finding/, /argument-conclusion">Being alone induces loneliness\./,
    /<strong>spending time alone<\/strong> <span class="relation-edge increases">increases<\/span> <strong>experiencing loneliness<\/strong>/,
    /Quote from the paper/, /Premises[^]*Two cohort studies\. <q>in two cohorts<\/q>/, /Suppositions[^]*Loneliness is self-reported\./,
    /Argues against[^]*<strong>Contradicts<\/strong>: Solitude is restful\./]) {
    assert.match(rendered, text);
  }
  const own = render.renderExtraction(JSON.stringify({ ...argument, arguer: 'this_paper', citation: '', status: 'hypothesis', subject: '', direction: '', target: '', premises: [], suppositions: [], opposes: [] }), '');
  assert.match(own, /<figcaption>This paper · Hypothesis<\/figcaption>/);
  for (const absent of [/argument-effect/, /Premises/, /Suppositions/, /Argues against/]) assert.doesNotMatch(own, absent);
  assert.match(render.renderExtraction(JSON.stringify({ ...argument, arguer: 'unknown' }), ''), /json-payload/);
});

test('argument text stays escaped in keyword mode', async () => {
  const { render } = await search();
  const malicious = '<img src=x onerror=alert(1)> & mark';
  const rendered = render.renderExtraction(JSON.stringify({ ...argument, conclusion: malicious, citation: malicious, opposes: [{ claim: malicious, link: '<b>', quote: malicious }] }), 'mark img', 'keyword');
  assert.doesNotMatch(rendered, /<img|<b>/);
  assert.match(rendered, /&lt;<mark>img<\/mark>/);
});

test('quoted words highlight whole words and quoted phrases stay together', async () => {
  const { render } = await search();
  const { highlight } = render;
  assert.equal(highlight('like likely dislike LIKE élike', '"like"', 'keyword'), '<mark>like</mark> likely dislike <mark>LIKE</mark> élike');
  assert.equal(highlight('being alone; being happily alone; being\nalone stress', '"being alone" stress', 'keyword'),
    '<mark>being alone</mark>; being happily alone; <mark>being\nalone</mark> <mark>stress</mark>');
  assert.equal(highlight('100% 1000', '"100%"', 'keyword'), '<mark>100%</mark> 1000');
  assert.equal(highlight('around (x+y) around xxy', '"around (x+y)"', 'keyword'), '<mark>around (x+y)</mark> around xxy');
  assert.equal(highlight('around surround', '“around”', 'keyword'), '<mark>around</mark> surround');
  assert.equal(highlight('likely', 'like', 'keyword'), '<mark>like</mark>ly');
  assert.equal(highlight('<b>', 'b', 'semantic'), '&lt;b&gt;');
});

test('source chunk comes before the stored prompt, followed by the original JSON', async () => {
  const { $, a } = await search();
  a.renderHits({ query: '', hits: [{ item_id: 'id', extracted_text: JSON.stringify(relation), chunk_text: 'Exact source chunk', prompt_template: 'Stored prompt {chunk_text}', prompt_id: 'p-1', prompt_name: 'Effects', model_id: 'model-a', paper_id: 'paper-id', paper_name: 'a.pdf' }] });
  const rendered = $('sr-results').children[0].innerHTML;
  assert.ok(rendered.indexOf('Show source chunk') < rendered.indexOf('View extraction prompt'));
  assert.ok(rendered.indexOf('View extraction prompt') < rendered.indexOf('Show original JSON'));
  assert.match(rendered, /Exact source chunk/);
  assert.match(rendered, /Stored prompt \{chunk_text\}/);
  assert.match(rendered, /Download paper/);
  assert.match(rendered, /href="#\/prompts\/p-1"/, 'the stored prompt links to its version');
  assert.match(rendered, /<a class="button small" href="#\/results\/paper-id">Open paper<\/a>/);
});

test('a hit without a known paper offers no paper page', async () => {
  const { $, a } = await search();
  a.renderHits({ query: '', hits: [{ item_id: 'id', extracted_text: 'Claim' }] });
  assert.doesNotMatch($('sr-results').children[0].innerHTML, /Open paper/);
});

test('model badges use the model name when it is known', async () => {
  const { $, a, section, parse } = await search();
  await section.show(parse('#/search'));
  await settle();
  a.renderHits({ query: '', hits: [{ item_id: 'x', extracted_text: 'Claim', model_id: 'model-a' }, { item_id: 'y', extracted_text: 'Claim', model_id: 'unknown-model' }] });
  assert.match($('sr-results').children[0].innerHTML, /Model: Model A/);
  assert.match($('sr-results').children[1].innerHTML, /Model: unknown-model/);
  assert.deepEqual($('sr-model-facets').children.slice(1).map((b) => b.textContent), ['All models', 'Model A']);
});

test('failed downloads explain availability and restore the button', async () => {
  const { a } = await search();
  let requested;
  globalThis.fetch = async (url) => { requested = url; return { ok: false, status: 404 }; };
  const button = {};
  const status = {};
  await a.downloadPaper({ item_id: 'id & /?' }, button, status);
  assert.equal(new URL(requested, 'http://localhost').searchParams.get('item_id'), 'id & /?');
  assert.equal(button.disabled, false);
  assert.equal(button.textContent, 'Download paper');
  assert.match(status.textContent, /Source PDF is unavailable/);
  globalThis.fetch = async () => ({ ok: false, status: 500, text: async () => '{}' });
  await a.downloadPaper({ item_id: 'id' }, button, status);
  assert.match(status.textContent, /Download failed \(500\)/);
});

test('the keyword quote hint shows only in keyword mode', async () => {
  const { $, a } = await search();
  a.setMode('keyword');
  assert.equal($('sr-keyword-help').hidden, false);
  assert.equal($('sr-mode-keyword').attributes['aria-pressed'], 'true');
  assert.equal($('sr-size').value, 25);
  a.setMode('semantic');
  assert.equal($('sr-keyword-help').hidden, true);
  assert.equal($('sr-threshold-wrap').hidden, false);
  assert.equal($('sr-size').value, 10);
});

// ---- Hidden for now (#1754) ----

test('the Effects mode is not offered, and an old link to it searches by meaning', async () => {
  const { dom, $, section, calls, ctx, parse } = await search({ '/search/semantic': page() });
  assert.match($('section-search').innerHTML, /sr-mode-semantic[\s\S]*sr-mode-keyword/);
  assert.doesNotMatch($('section-search').innerHTML, /sr-mode-effects|by the effect/);
  await section.show(parse('#/search?q=stress&mode=effects&direction=increases&limit=25'));
  assert.equal($('sr-mode-semantic').attributes['aria-pressed'], 'true');
  assert.equal($('sr-effects').hidden, true);
  const sent = lastSearch(calls);
  assert.match(sent.pathname, /semantic$/);
  assert.equal(sent.searchParams.has('direction'), false);
  assert.match(ctx.replaced.at(-1), /mode=semantic/);
  // A browser has no such button: looking it up would stop the page.
  assert.equal(dom.elements.has('sr-mode-effects'), false);
});

test('the hidden prompts are not in the filters, and a link cannot select them', async () => {
  const { $, section, calls, parse } = await search({
    '/phases_v2/api/search/prompts': { prompts: ['arguments', 'conditional_statement', 'probabilistic_processes', 'solitude_effects'] },
    '/search/semantic': page(),
  });
  await section.show(parse('#/search?q=stress&prompt=arguments&prompt=probabilistic_processes&prompt=solitude_effects'));
  await settle();
  assert.deepEqual($('sr-prompt-facets').children.slice(1).map((b) => b.textContent), ['conditional_statement', 'solitude_effects']);
  assert.deepEqual(lastSearch(calls).searchParams.getAll('prompt'), ['solitude_effects']);
});

// ---- Searching ----

test('effects search can browse every target and submits field filters', async () => {
  const { $, a, calls } = await search({ '/search/effects': page({ mode: 'effects' }) }, { showHidden: true });
  a.setMode('effects');
  assert.equal($('sr-effects').hidden, false);
  assert.equal($('sr-q-label').textContent, 'Target process (optional)');
  $('sr-direction').value = 'increases';
  $('sr-subject').value = 'solitude';
  $('sr-participant').value = 'adults';
  await a.search();
  const requested = lastSearch(calls);
  assert.match(requested.pathname, /effects$/);
  assert.equal(requested.searchParams.get('q'), '');
  assert.equal(requested.searchParams.get('direction'), 'increases');
  assert.equal(requested.searchParams.get('subject'), 'solitude');
  assert.equal(requested.searchParams.get('participant'), 'adults');
  assert.match($('sr-status').textContent, /Showing 0 of 0/);
  a.setMode('keyword');
  assert.equal($('sr-effects').hidden, true);
});

test('an empty query outside effects mode asks for words instead of searching', async () => {
  const { $, a, calls } = await search();
  $('sr-q').value = '  ';
  await a.search();
  assert.equal(calls.length, 0);
  assert.match($('sr-status').textContent, /Type what you are looking for/);
});

test('semantic searches send prompts, models, folders, batch size and minimum score, and record them in the URL', async () => {
  const { $, a, section, calls, ctx, parse } = await search({ '/search/semantic': page({ total: 1, hits: [{ item_id: 'i1', extracted_text: 'Claim' }] }) });
  await section.show(parse('#/search'));
  $('sr-q').value = 'stress';
  section.state.selected.add('Effects');
  section.state.selectedModels.add('model-a');
  section.state.selectedPaths.add('phases_v2/a');
  $('sr-threshold').value = '0.4';
  await a.search();
  const sent = lastSearch(calls).searchParams;
  assert.equal(sent.get('q'), 'stress');
  assert.deepEqual(sent.getAll('prompt'), ['Effects']);
  assert.deepEqual(sent.getAll('model'), ['model-a']);
  assert.deepEqual(sent.getAll('path'), ['phases_v2/a']);
  assert.equal(sent.get('k'), '10');
  assert.equal(sent.get('score_threshold'), '0.4');
  assert.equal(sent.get('offset'), '0');
  assert.equal(ctx.replaced.at(-1), '#/search?q=stress&prompt=Effects&model=model-a&path=phases_v2%2Fa&k=10&score_threshold=0.4&mode=semantic');
});

test('a search link fills the form and runs the search; reloading the same link does not repeat it', async () => {
  const { $, section, calls, parse } = await search({ '/search/keyword': page({ mode: 'keyword', total: 0 }) });
  const route = parse('#/search?q=%22being+alone%22&mode=keyword&prompt=Causes&limit=5');
  await section.show(route);
  assert.equal($('sr-q').value, '"being alone"');
  assert.equal($('sr-mode-keyword').attributes['aria-pressed'], 'true');
  assert.equal($('sr-size').value, '5');
  assert.ok(section.state.selected.has('Causes'));
  assert.equal($('sr-filters').open, true);
  const sent = lastSearch(calls).searchParams;
  assert.equal(sent.get('q'), '"being alone"');
  assert.equal(sent.get('limit'), '5');
  assert.deepEqual(sent.getAll('prompt'), ['Causes']);
  const searches = calls.filter((c) => c.url.includes('/keyword?')).length;
  await section.show(route);
  assert.equal(calls.filter((c) => c.url.includes('/keyword?')).length, searches);
});

test('pages come from one snapshot, and distinct relations from one extraction stay visible across pages', async () => {
  const hit = { item_id: 'same-item', extracted_text: JSON.stringify(relation) };
  const { $, a, calls } = await search({
    '/search/effects': (url) => (new URL(url, 'http://local').searchParams.get('offset') === '0'
      ? page({ mode: 'effects', total: 3, next_offset: 1, snapshot: 42, hits: [{ ...hit, relation_id: 'r1' }] })
      : page({ mode: 'effects', total: 3, next_offset: null, snapshot: 42, hits: [{ ...hit, relation_id: 'r1' }, { ...hit, relation_id: 'r2' }] })),
  }, { showHidden: true });
  a.setMode('effects');
  await a.search();
  assert.equal($('sr-load-more').hidden, false);
  await a.loadPage(true);
  const second = lastSearch(calls).searchParams;
  assert.equal(second.get('offset'), '1');
  assert.equal(second.get('snapshot'), '42');
  assert.equal($('sr-results').children.length, 2);
  assert.equal($('sr-load-more').hidden, true);
  assert.match($('sr-status').textContent, /Showing 2 of 3/);
});

test('a failed next batch keeps the results and offers Load more again', async () => {
  const { $, a } = await search({ '/search/semantic': page({ total: 2, next_offset: 1, hits: [{ item_id: 'a', extracted_text: 'One' }] }) });
  $('sr-q').value = 'x';
  await a.search();
  globalThis.fetch = async () => response({ detail: 'Search storage is unavailable. Please retry.' }, { ok: false, status: 503 });
  await a.loadPage(true);
  assert.equal($('sr-results').children.length, 1);
  assert.match($('sr-status').textContent, /Could not load the next batch: Search storage is unavailable/);
  assert.equal($('sr-load-more').hidden, false);
  assert.equal($('sr-load-more').disabled, false);
});

test('no matches explains what to try next and disables export', async () => {
  const { $, a } = await search({ '/search/semantic': page({ query: 'zzz' }) });
  $('sr-q').value = 'zzz';
  await a.search();
  assert.match($('sr-results').innerHTML, /No matches for “zzz”\. Try other words/);
  assert.equal($('sr-export').disabled, true);
});

test('export downloads every match of the submitted search, without paging parameters', async () => {
  const { $, a, calls } = await search({
    '/search/semantic': page({ total: 4, hits: [{ item_id: 'a', extracted_text: 'One' }] }),
    '/search/export': () => response('query,mode\n', { type: 'text/csv; charset=utf-8' }),
  });
  const saved = [];
  globalThis.URL.createObjectURL = () => 'blob:x';
  globalThis.URL.revokeObjectURL = () => {};
  globalThis.document.createElement = ((original) => (tag) => { const el = original(tag); if (tag === 'a') saved.push(el); return el; })(globalThis.document.createElement);
  $('sr-q').value = 'stress';
  await a.search();
  $('sr-q').value = 'unsubmitted edit';
  assert.equal($('sr-export').disabled, false);
  await a.exportCsv();
  const exported = new URL(calls.at(-1).url, 'http://local').searchParams;
  assert.equal(exported.get('q'), 'stress');
  assert.equal(exported.get('mode'), 'semantic');
  assert.equal(exported.get('snapshot'), '7');
  assert.equal(exported.has('k'), false);
  assert.equal(exported.has('offset'), false);
  assert.match(saved.at(-1).download, /^healthyphases-search-\d{4}-\d{2}-\d{2}\.csv$/);
  assert.equal(saved.at(-1).clicked, true);
  assert.match($('sr-export-status').textContent, /CSV downloaded/);
});

test('a failed export says why and lets the user try again', async () => {
  const { $, a } = await search({
    '/search/semantic': page({ total: 4, hits: [{ item_id: 'a', extracted_text: 'One' }] }),
    '/search/export': () => response({ detail: 'Search storage is unavailable. Please retry.' }, { ok: false, status: 503 }),
  });
  $('sr-q').value = 'stress';
  await a.search();
  await a.exportCsv();
  assert.match($('sr-export-status').textContent, /Export failed: Search storage is unavailable/);
  assert.equal($('sr-export').disabled, false);
});

test('refreshing re-reads the filter options without repeating the search', async () => {
  const { section, calls } = await search({ '/search/semantic': page() });
  await section.refresh();
  assert.equal(calls.some((c) => /\/(semantic|keyword|effects)\?/.test(c.url)), false);
  assert.ok(calls.some((c) => c.url.endsWith('/search/paths')));
});

// ---- Collections ----

test('search can be limited to a collection, combined with the other filters, and a link restores it', async () => {
  const { $, a, section, calls, ctx, parse } = await search({
    '/phases_v2/api/collections': { collections: [{ collection_id: 'c1', name: 'Research' }] },
    '/search/semantic': page({ total: 0 }),
  });
  await section.show(parse('#/search'));
  await settle();
  assert.deepEqual($('sr-collection').options.map((o) => [o.value, o.textContent]), [['', 'All papers'], ['c1', 'Research']]);
  assert.ok(calls.some((c) => c.url === '/phases_v2/api/collections?counts=false'));
  $('sr-q').value = 'stress';
  $('sr-collection').value = 'c1';
  await Promise.all($('sr-collection').listeners.change.map((h) => h({})));
  section.state.selectedModels.add('model-a');
  await a.search();
  const sent = lastSearch(calls).searchParams;
  assert.equal(sent.get('collection'), 'c1');
  assert.deepEqual(sent.getAll('model'), ['model-a']);
  assert.match(ctx.replaced.at(-1), /collection=c1/);

  const linked = await search({ '/phases_v2/api/collections': { collections: [] }, '/search/keyword': page({ mode: 'keyword' }) });
  await linked.section.show(linked.parse('#/search?q=stress&mode=keyword&collection=c0'));
  await settle();
  assert.equal(linked.$('sr-collection').value, 'c0');
  assert.match(linked.$('sr-collection').options.at(-1).textContent, /Archived or unknown collection/);
  assert.equal(linked.$('sr-filters').open, true);
  assert.equal(lastSearch(linked.calls).searchParams.get('collection'), 'c0');
});

// ---- Disagreements ----

const linkHit = (extra = {}) => ({
  link_id: 'link-1', link: 'undermines', link_direction: 'b_to_a', match_score: 0.912, query_score: 0.8, query_match: 'words and meaning',
  model_id: 'model-a', prompt_id: 'pair_judgement_x', reason: 'Chosen time alone lowers loneliness.', subject_match: 'same', target_match: 'same',
  a_subject: 'spending time alone', a_direction: 'increases', a_target: 'experiencing loneliness', a_participant: 'adult', a_quote: 'Being alone can of course induce loneliness[27]',
  a_arguer: 'cited', a_paper_id: 'paper-a', a_paper_title: 'Solitude & health', a_pmid: '123', a_paper_name: 'a.pdf', a_source_path: 'pubmed/papers/PMC1', a_chunk_seq: 4, a_chunk_text: 'Chunk A',
  b_subject: 'spending time alone volitionally', b_direction: 'decreases', b_target: 'experiencing loneliness', b_participant: 'adolescent', b_quote: 'Chosen solitude reduced loneliness.',
  b_arguer: 'this_paper', b_paper_id: 'paper-b', b_paper_title: null, b_pmid: null, b_paper_name: 'b.pdf', b_source_path: 'phases_v2/solitude', b_chunk_seq: 2, b_chunk_text: 'Chunk B',
  ...extra,
});
const lastDisagreements = (calls) => new URL(calls.filter((c) => c.url.includes('/disagreements?')).at(-1).url, 'http://local');

test('the Disagreements tab shows its own filters and hides the prompt filter', async () => {
  const { $, a } = await search();
  a.setMode('disagreements');
  assert.equal($('sr-mode-disagreements').attributes['aria-pressed'], 'true');
  assert.equal($('sr-disagreements').hidden, false);
  assert.equal($('sr-prompt-facets').hidden, true);
  assert.equal($('sr-threshold-wrap').hidden, false);
  assert.equal($('sr-threshold').min, '0.4');
  assert.equal($('sr-q-label').textContent, 'Subject or target (optional)');
  assert.equal($('sr-size').value, 25);
  assert.deepEqual($('sr-link-facets').children.slice(1).map((b) => b.textContent), ['Any link', 'Supports', 'Contradicts', 'Undermines']);
  assert.deepEqual($('sr-arguer-facets').children.slice(1).map((b) => b.textContent), ['Anyone', 'This paper', 'Cited', 'Unattributed']);
  a.setMode('semantic');
  assert.equal($('sr-threshold').min, '0');
  a.setMode('keyword');
  assert.equal($('sr-disagreements').hidden, true);
  assert.equal($('sr-prompt-facets').hidden, false);
  assert.equal($('sr-threshold-wrap').hidden, true);
});

test('an empty Disagreements query browses every link, with the chosen link types and arguers', async () => {
  const { $, a, calls, ctx, section } = await search({ '/search/disagreements': page({ mode: 'disagreements', total: 1, hits: [linkHit()] }) });
  a.setMode('disagreements');
  // Press Contradicts and This paper, then Any link clears the link types again.
  const press = (box, label) => box.children.find((b) => b.textContent === label).listeners.click[0]();
  press($('sr-link-facets'), 'Contradicts');
  press($('sr-link-facets'), 'Undermines');
  press($('sr-arguer-facets'), 'This paper');
  // A prompt chosen in another tab does not filter links.
  section.state.selected.add('Effects');
  await a.search();
  const sent = lastDisagreements(calls).searchParams;
  assert.equal(sent.get('q'), '');
  assert.deepEqual(sent.getAll('link'), ['contradicts', 'undermines']);
  assert.deepEqual(sent.getAll('arguer'), ['this_paper']);
  assert.equal(sent.get('limit'), '25');
  assert.equal(sent.has('prompt'), false);
  assert.match($('sr-status').textContent, /Showing 1 of 1 matches for “all links” · disagreements search/);
  assert.match(ctx.replaced.at(-1), /mode=disagreements/);
  press($('sr-link-facets'), 'Any link');
  await a.search();
  assert.deepEqual(lastDisagreements(calls).searchParams.getAll('link'), []);
});

test('a Disagreements link fills the form and runs the search', async () => {
  const { $, section, calls, parse } = await search({ '/search/disagreements': page({ mode: 'disagreements', query: 'loneliness' }) });
  await section.show(parse('#/search?mode=disagreements&q=loneliness&link=contradicts&link=bogus&arguer=cited&score_threshold=0.7'));
  assert.equal($('sr-mode-disagreements').attributes['aria-pressed'], 'true');
  assert.equal($('sr-q').value, 'loneliness');
  assert.deepEqual([...section.state.selectedLinks], ['contradicts']);
  assert.deepEqual([...section.state.selectedArguers], ['cited']);
  const sent = lastDisagreements(calls).searchParams;
  assert.equal(sent.get('q'), 'loneliness');
  assert.deepEqual(sent.getAll('link'), ['contradicts']);
  assert.deepEqual(sent.getAll('arguer'), ['cited']);
  assert.equal(sent.get('score_threshold'), '0.7');
  assert.match($('sr-results').innerHTML, /No matches for “loneliness”/);
});

test('a link shows both claims, marks the cited one as cited, and links each paper', async () => {
  const { $, a } = await search();
  a.renderHits({ query: 'loneliness', mode: 'disagreements', total: 1, hits: [linkHit(), linkHit()] });
  assert.equal($('sr-results').children.length, 1, 'a link shows once');
  const card = $('sr-results').children[0].innerHTML;
  assert.match(card, /class="badge link-type undermines">Undermines</);
  assert.match(card, /Claim B undermines claim A/);
  assert.match(card, /Cited: the paper reports this claim from another source/);
  assert.match(card, /Quote \(cited by the paper\)/);
  assert.match(card, /This paper’s own claim/);
  assert.ok(card.indexOf('Cited:') < card.indexOf('This paper’s own claim'), 'claim A is the cited one');
  assert.match(card, /experiencing <mark>loneliness<\/mark>/);
  assert.match(card, /Solitude &amp; health/);
  assert.match(card, /href="https:\/\/pubmed\.ncbi\.nlm\.nih\.gov\/123\/"[^>]*>PMID 123</);
  assert.match(card, />b\.pdf</, 'no title: the file name');
  assert.match(card, /href="#\/results\/paper-a">Open paper/);
  assert.match(card, /href="#\/results\/paper-b">Open paper/);
  assert.equal(card.match(/Download paper/g).length, 2);
  assert.match(card, /match score 0\.912/);
  assert.match(card, /query match: words and meaning 0\.800/);
  assert.match(card, /Why this link/);
  assert.match(card, /Chosen time alone lowers loneliness\./);
  assert.match(card, /Model: Model A|Model: model-a/);
  assert.match(card, /pair_judgement_x/);
  assert.match(card, /Participant: adolescent/);
});

test('each claim names its arguers: the paper’s authors, or the cited work and its authors', async () => {
  const { render } = await search();
  const html = render.renderLink(linkHit({
    a_citation: 'Smith et al., 2010', a_cited_work_id: 'W1', a_cited_work_title: 'Alone & well', a_cited_work_year: 2010,
    a_authors: 'Ann Smith; Bo Lee', a_arguer_method: 'reference_match',
    b_authors: 'Jane Doe; Rob Roe', b_arguer_method: 'openalex',
  }), '');
  const [a, b] = html.split('data-side="b"');
  assert.match(a, /Citation: Smith et al\., 2010/);
  assert.match(a, /href="https:\/\/openalex\.org\/W1"[^>]*>Alone &amp; well<\/a> \(2010\)/);
  assert.match(a, /Cited authors: Ann Smith; Bo Lee <span class="names-from">\(from the paper’s references in OpenAlex\)/);
  assert.match(b, /Authors: Jane Doe; Rob Roe <span class="names-from">\(from OpenAlex\)/);
  assert.doesNotMatch(b, /Citation:|Cited work:/);
  // No names known: nothing more than the arguer.
  const bare = render.renderLink(linkHit(), '');
  assert.doesNotMatch(bare, /Authors:|Citation:|Cited work:/);
  const escaped = render.renderLink(linkHit({ a_citation: '<b>x</b>', b_authors: '<i>y</i>' }), '');
  assert.doesNotMatch(escaped, /<b>x|<i>y/);
});

test('link text from papers stays escaped', async () => {
  const { render } = await search();
  const html = render.renderLink(linkHit({ a_subject: '<img src=x onerror=alert(1)>', a_quote: '<script>x</script>', reason: '<b>r</b>', b_paper_title: '<i>t</i>' }), 'img');
  assert.doesNotMatch(html, /<img|<script|<b>r|<i>t/);
});

test('each direction of a link is said in words', async () => {
  const { render } = await search();
  assert.equal(render.linkSentence('supports', 'a_to_b'), 'Claim A supports claim B');
  assert.equal(render.linkSentence('contradicts', 'both'), 'Claims A and B contradict each other');
  assert.equal(render.linkSentence('undermines', 'b_to_a'), 'Claim B undermines claim A');
  assert.match(render.arguerLabel(undefined), /Unattributed/);
});

test('a claim’s paper downloads by its paper id', async () => {
  const { a } = await search();
  let requested;
  globalThis.fetch = async (url) => { requested = url; return { ok: false, status: 404 }; };
  const button = {};
  const status = {};
  await a.downloadPaper({ paper_id: 'paper-b', paper_name: 'b.pdf' }, button, status);
  const sent = new URL(requested, 'http://localhost').searchParams;
  assert.equal(sent.get('paper_id'), 'paper-b');
  assert.equal(sent.has('item_id'), false);
  assert.match(status.textContent, /Source PDF is unavailable/);
});

test('the Disagreements export sends the same filters and snapshot, without paging', async () => {
  const { $, a, calls } = await search({
    '/search/disagreements': page({ mode: 'disagreements', total: 2, snapshot: 9, hits: [linkHit()] }),
    '/search/export': () => response('query,mode\n', { type: 'text/csv; charset=utf-8' }),
  });
  globalThis.URL.createObjectURL = () => 'blob:x';
  globalThis.URL.revokeObjectURL = () => {};
  a.setMode('disagreements');
  $('sr-q').value = 'spending time alone';
  await a.search();
  await a.exportCsv();
  const exported = new URL(calls.at(-1).url, 'http://local').searchParams;
  assert.equal(exported.get('mode'), 'disagreements');
  assert.equal(exported.get('q'), 'spending time alone');
  assert.equal(exported.get('snapshot'), '9');
  assert.equal(exported.has('limit'), false);
  assert.equal(exported.has('offset'), false);
  assert.match($('sr-export-status').textContent, /CSV downloaded/);
});

test('each claim of a link says its source, and a conditional or a statement shows as such', async () => {
  const { render } = await search();
  const html = render.renderLink(linkHit({
    a_source: 'relation', a_kind: 'effect',
    b_source: 'conditional', b_kind: 'conditional', b_direction: 'if-then', b_quote: null,
    b_subject: 'adults spend time alone', b_target: 'adults feel lonely',
    b_statement: 'If adults spend time alone, then adults feel lonely.', b_arguer: 'unattributed',
  }), '');
  const [a, b] = html.split('data-side="b"');
  assert.match(a, /Source: <span class="badge">Relation<\/span>/);
  assert.match(b, /Source: <span class="badge">Conditional statement<\/span>/);
  assert.match(b, /If<\/span> <strong>adults spend time alone<\/strong>,/);
  assert.match(b, /then<\/span> <strong>adults feel lonely<\/strong>/);
  assert.match(b, /No quote: the model wrote this conditional statement/);
  assert.doesNotMatch(b, /Unknown direction/);

  const statements = render.renderLink(linkHit({
    a_source: 'argument', a_kind: 'statement', a_statement: 'Solitude can be <b>restorative</b>.', a_target: null, a_direction: null,
    b_source: 'argument', b_kind: 'effect', b_statement: 'Time alone increases loneliness.',
  }), '');
  const [sa, sb] = statements.split('data-side="b"');
  assert.match(sa, /Pass-1 argument/);
  assert.match(sa, /claim-statement">Solitude can be &lt;b&gt;restorative&lt;\/b&gt;\./);
  assert.doesNotMatch(sa, /Unknown direction/);
  assert.match(sb, /Conclusion: Time alone increases loneliness\./);
  // A link of a relation alone (no source given) renders as before.
  assert.doesNotMatch(render.renderLink(linkHit(), ''), /Source:|Conclusion:/);
});

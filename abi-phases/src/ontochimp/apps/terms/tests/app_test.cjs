// The whole page against a fake API: settings, loading, results and errors.
const assert = require('node:assert/strict');
const { test } = require('node:test');
const { CONFIGURED, NOT_CONFIGURED, TOKEN, fire, install, load, response, routeFetch, settle, terms } = require('./harness.cjs');

async function page(routes = {}, { settings = CONFIGURED } = {}) {
  const dom = install();
  const calls = [];
  globalThis.fetch = routeFetch({ '/ontochimp/api/settings': settings, ...routes }, calls);
  const { boot } = await load('app.js');
  const app = await boot();
  return { ...dom, app, calls };
}

const submit = async ($) => { const event = await fire($('terms-form'), 'submit'); await settle(); return event; };

test('the settings enable the form, and nothing is loaded before Load', async () => {
  const { $, calls } = await page();
  assert.deepEqual(calls.map((c) => c.url), ['https://abi.example/ontochimp/api/settings']);
  assert.equal(calls[0].headers.Authorization, `Bearer ${TOKEN}`);
  assert.equal(calls[0].credentials, 'include');
  assert.equal($('terms-fieldset').disabled, false);
  assert.equal($('terms-load').disabled, false);
  assert.equal($('terms-missing').hidden, true);
  assert.equal($('terms-msg').textContent, '');
  assert.equal($('terms-result').hidden, true);
});

test('not configured: the notice shows and the form is disabled and sends nothing', async () => {
  const { $, app, calls } = await page({}, { settings: NOT_CONFIGURED });
  assert.equal($('terms-missing').hidden, false);
  assert.equal($('terms-fieldset').disabled, true);
  assert.equal($('terms-load').disabled, true);
  assert.equal(await app.load(), null);
  await submit($);
  assert.equal(calls.length, 1);
});

test('the notice text is the one the page shows', () => {
  const html = require('node:fs').readFileSync(require('node:path').join(__dirname, '..', 'index.html'), 'utf8');
  assert.match(html, /OntoChimp is not configured on this deployment\. Ask an administrator\./);
  assert.match(html, /id="terms-key" name="project_key" value="156"/);
  assert.match(html, /at most 6 terms for each key/);
});

test('Load (or Enter, which submits the form) shows the key, the count and the table', async () => {
  const { $, calls } = await page({ '/ontochimp/api/projects/': terms() });
  const event = await submit($);
  assert.equal(event.prevented, true);
  assert.equal(calls.at(-1).url, 'https://abi.example/ontochimp/api/projects/156/terms');
  assert.equal(calls.at(-1).headers.Authorization, `Bearer ${TOKEN}`);
  const html = $('terms-result').innerHTML;
  assert.equal($('terms-result').hidden, false);
  assert.match(html, /Project key 156/);
  assert.match(html, /2 terms/);
  assert.match(html, /<th scope="col">ModelA<\/th><th scope="col">ModelB<\/th>/);
  assert.match(html, /<th scope="row">will to live<\/th><td><span class="mark found">.*Found<\/span><\/td><td><span class="mark missing">.*Not found<\/span><\/td>/);
  assert.match(html, /at most 6 terms for each key/);
  assert.equal($('terms-msg').textContent, '');
  assert.equal($('terms-load').disabled, false);
});

test('the model columns come from the answer, a new model included', async () => {
  const answer = terms({
    models: ['ModelB', 'ModelA', 'Model D (new)'],
    terms: [{ term: 'hope', found_by: { ModelB: true, ModelA: false, 'Model D (new)': true } }],
    count: 1,
  });
  const { $ } = await page({ '/ontochimp/api/projects/': answer });
  await submit($);
  const html = $('terms-result').innerHTML;
  assert.match(html, /ModelB<\/th><th scope="col">ModelA<\/th><th scope="col">Model D \(new\)<\/th>/);
  assert.match(html, /1 term</);
});

test('while it loads the button is disabled and the page says Loading…', async () => {
  let answer;
  const { $ } = await page({ '/ontochimp/api/projects/': () => new Promise((resolve) => { answer = resolve; }) });
  const pending = fire($('terms-form'), 'submit');
  await settle();
  assert.equal($('terms-load').disabled, true);
  assert.equal($('terms-msg').textContent, 'Loading…');
  answer(response(terms()));
  await pending;
  await settle();
  assert.equal($('terms-load').disabled, false);
  assert.equal($('terms-msg').textContent, '');
});

test('zero terms says so', async () => {
  const { $ } = await page({ '/ontochimp/api/projects/': terms({ project_key: 999999, count: 0, models: [], terms: [] }) });
  $('terms-key').value = '999999';
  await submit($);
  const html = $('terms-result').innerHTML;
  assert.match(html, /Project key 999999/);
  assert.match(html, /0 terms/);
  assert.match(html, /No terms for this key\./);
  assert.doesNotMatch(html, /<table/);
});

test('a bad key is explained before anything is sent', async () => {
  const { $, calls } = await page();
  for (const bad of ['', 'abc', '0', '2147483648', '1.5', '-3']) {
    $('terms-key').value = bad;
    await submit($);
    assert.equal(calls.length, 1, bad);
    assert.equal($('terms-key').getAttribute('aria-invalid'), 'true', bad);
    assert.ok($('terms-key-error').textContent, bad);
    assert.equal($('terms-key').focused, true);
  }
});

test('a bad key hides the result of the previous key', async () => {
  const { $, calls } = await page({ '/ontochimp/api/projects/': terms() });
  await submit($);
  assert.equal($('terms-result').hidden, false);
  $('terms-key').value = 'abc';
  await submit($);
  assert.equal($('terms-result').hidden, true);
  assert.equal($('terms-result').innerHTML, '');
  assert.equal(calls.filter((c) => c.url.includes('/projects/')).length, 1);
});

test('no ontochimp API on the server (FastAPI 404) gives a clear message', async () => {
  const { $ } = await page({}, { settings: response({ detail: 'Not Found' }, { status: 404 }) });
  assert.equal($('terms-msg').textContent, 'Could not load the settings: The OntoChimp Terms API is not available on this server. Ask an administrator.');
  assert.equal($('terms-retry').hidden, false);
  assert.equal($('terms-load').disabled, true);
});

test('a key is trimmed, and a good key clears the old error', async () => {
  const { $, calls } = await page({ '/ontochimp/api/projects/': terms({ project_key: 42 }) });
  $('terms-key').value = 'x';
  await submit($);
  $('terms-key').value = ' 42 ';
  await submit($);
  assert.equal(calls.at(-1).url, 'https://abi.example/ontochimp/api/projects/42/terms');
  assert.equal($('terms-key').getAttribute('aria-invalid'), null);
  assert.equal($('terms-key-error').textContent, '');
});

const ERRORS = [
  [401, { detail: 'Invalid authentication credentials' }, 'Your session has expired. Reload Nexus and sign in again.'],
  [403, { detail: 'Forbidden' }, 'Your account does not have access to OntoChimp Terms. Ask a workspace admin for access.'],
  [409, { detail: 'OntoChimp is not configured on this deployment: set ONTOCHIMP_API_URL.' }, 'OntoChimp is not configured on this deployment: set ONTOCHIMP_API_URL.'],
  [422, { detail: 'Exactly one project key is required.' }, 'Exactly one project key is required.'],
  [502, { detail: 'OntoChimp answered with status 500.' }, 'OntoChimp answered with status 500.'],
  [504, { detail: 'OntoChimp did not answer within 30 seconds. Try again in a moment.' }, 'OntoChimp did not answer within 30 seconds. Try again in a moment.'],
  [502, '<html>Bad gateway</html>', 'OntoChimp did not give a usable answer. Try again in a moment.'],
  [504, {}, 'OntoChimp took too long to answer. Try again in a moment.'],
  [422, { detail: [{ msg: 'x' }] }, 'The project key is not valid. Enter a whole number, such as 156.'],
  [409, {}, 'OntoChimp is not configured on this deployment. Ask an administrator.'],
  [500, {}, 'The request failed (500). Try again, or reload the app.'],
];

for (const [status, body, shown] of ERRORS) {
  test(`a ${status} shows "${shown}" and Try again`, async () => {
    const { $ } = await page({ '/ontochimp/api/projects/': response(body, { status }) });
    await submit($);
    assert.equal($('terms-msg').textContent, shown);
    assert.equal($('terms-msg').className, 'msg bad');
    assert.equal($('terms-retry').hidden, false);
    assert.equal($('terms-result').hidden, true);
  });
}

test('Try again sends the request again and clears the error', async () => {
  let fail = true;
  const { $, calls } = await page({
    '/ontochimp/api/projects/': () => (fail ? response({ detail: 'OntoChimp answered with status 503.' }, { status: 502 }) : response(terms())),
  });
  await submit($);
  assert.equal($('terms-retry').hidden, false);
  fail = false;
  await fire($('terms-retry'), 'click');
  await settle();
  assert.equal(calls.filter((c) => c.url.includes('/projects/')).length, 2);
  assert.equal($('terms-retry').hidden, true);
  assert.equal($('terms-msg').textContent, '');
  assert.equal($('terms-result').hidden, false);
});

test('a 409 during a load shows the notice and Try again reads the settings', async () => {
  let settings = CONFIGURED;
  const { $, calls } = await page({
    '/ontochimp/api/settings': () => settings,
    '/ontochimp/api/projects/': () => {
      settings = NOT_CONFIGURED;
      return response({ detail: 'OntoChimp is not configured on this deployment: set ONTOCHIMP_API_URL.' }, { status: 409 });
    },
  });
  await submit($);
  assert.equal($('terms-missing').hidden, false);
  assert.equal($('terms-load').disabled, true);
  await fire($('terms-retry'), 'click');
  await settle();
  assert.equal(calls.at(-1).url, 'https://abi.example/ontochimp/api/settings');
  assert.equal($('terms-missing').hidden, false);
  assert.equal($('terms-load').disabled, true);
});

test('settings that fail to load show the error, and Try again reads them again', async () => {
  let fail = true;
  const { $ } = await page({}, { settings: () => (fail ? response({}, { status: 503 }) : CONFIGURED) });
  assert.equal($('terms-msg').textContent, 'Could not load the settings: The request failed (503). Try again, or reload the app.');
  assert.equal($('terms-retry').hidden, false);
  assert.equal($('terms-load').disabled, true);
  fail = false;
  await fire($('terms-retry'), 'click');
  await settle();
  assert.equal($('terms-load').disabled, false);
  assert.equal($('terms-retry').hidden, true);
});

test('no server: a clear message, and no technical text', async () => {
  const { $ } = await page({ '/ontochimp/api/projects/': () => { throw new TypeError('Failed to fetch'); } });
  await submit($);
  assert.equal($('terms-msg').textContent, 'Could not reach the server. Check your connection and try again.');
  assert.equal($('terms-retry').hidden, false);
});

test('a term, a model and a key with HTML in them are escaped', async () => {
  const evil = '<img src=x onerror=alert(1)>';
  const answer = {
    project_key: '<b>156</b>',
    count: 1,
    models: [`${evil}"'&`],
    terms: [{ term: `<script>alert("t")</script>`, found_by: { [`${evil}"'&`]: true } }],
  };
  const { $ } = await page({ '/ontochimp/api/projects/': answer });
  await submit($);
  const html = $('terms-result').innerHTML;
  assert.doesNotMatch(html, /<img|<script|<b>/);
  assert.match(html, /&lt;script&gt;alert\(&quot;t&quot;\)&lt;\/script&gt;/);
  assert.match(html, /&lt;img src=x onerror=alert\(1\)&gt;&quot;&#39;&amp;/);
  assert.match(html, /Project key &lt;b&gt;156&lt;\/b&gt;/);
});

test('a second Load while one is under way sends nothing', async () => {
  const answers = [];
  const { $, app, calls } = await page({ '/ontochimp/api/projects/': () => new Promise((resolve) => answers.push(resolve)) });
  const first = app.load();
  await settle();
  assert.equal(await app.load(), null);
  await submit($);
  assert.equal(calls.filter((c) => c.url.includes('/projects/')).length, 1);
  answers[0](response(terms()));
  await first;
  assert.equal($('terms-result').hidden, false);
});

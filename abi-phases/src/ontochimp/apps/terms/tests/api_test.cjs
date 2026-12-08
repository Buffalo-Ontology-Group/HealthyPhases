// The API client: base URL, session token and error messages.
const assert = require('node:assert/strict');
const { test } = require('node:test');
const { install, load, response, routeFetch } = require('./harness.cjs');

test('the API origin comes from the Nexus runtime config, with no trailing slash', async () => {
  const dom = install();
  const { apiBase } = await load('api.js');
  assert.equal(apiBase(), 'https://abi.example');
  dom.window.__NEXUS_RUNTIME_CONFIG__ = undefined;
  dom.window.parent = { __NEXUS_RUNTIME_CONFIG__: { apiUrl: 'https://parent.example' } };
  assert.equal(apiBase(), 'https://parent.example');
});

test('the token comes from the Nexus session; none is sent when there is none', async () => {
  install({ storage: {} });
  const { authHeaders } = await load('api.js');
  assert.deepEqual(authHeaders(), {});
  install({ storage: { 'nexus-auth': 'not json' } });
  assert.deepEqual(authHeaders(), {});
  install();
  assert.deepEqual(authHeaders(), { Authorization: 'Bearer session-token' });
});

test('the project key is encoded in the path', async () => {
  install();
  const calls = [];
  globalThis.fetch = routeFetch({ '/projects/': {} }, calls);
  const { getProjectTerms } = await load('api.js');
  await getProjectTerms('a/b');
  assert.equal(calls[0].url, 'https://abi.example/ontochimp/api/projects/a%2Fb/terms');
});

test('an HTML page with status 200 is reported as the wrong server, without its HTML', async () => {
  install();
  globalThis.fetch = routeFetch({ '/settings': response('<html>Nexus</html>') });
  const { getSettings } = await load('api.js');
  await assert.rejects(getSettings(), (error) => {
    assert.match(error.message, /^Expected JSON from https:\/\/abi\.example\/ontochimp\/api\/settings but got 200/);
    assert.doesNotMatch(error.message, /<html>/);
    return true;
  });
});

test('each status has a clear message', async () => {
  const { statusMessage, errorMessage } = await load('api.js');
  assert.equal(errorMessage({ detail: 'Not Found' }, 404), statusMessage(404));
  for (const status of [401, 403, 404, 409, 422, 502, 504]) assert.ok(statusMessage(status).endsWith('.'), status);
  assert.equal(errorMessage({ detail: 'Exactly one project key is required.' }, 422), 'Exactly one project key is required.');
  assert.equal(errorMessage({ detail: '  ' }, 504), statusMessage(504));
  assert.equal(errorMessage({ detail: 'Invalid authentication credentials' }, 401), statusMessage(401));
  assert.equal(errorMessage(null, 502), statusMessage(502));
});

// The result markup and the key check.
const assert = require('node:assert/strict');
const { test } = require('node:test');
const { load, terms } = require('./harness.cjs');

test('each mark has a text label, not only a colour', async () => {
  const { mark } = await load('terms.js');
  assert.match(mark(true), /Found<\/span>$/);
  assert.match(mark(false), /Not found<\/span>$/);
  assert.match(mark(undefined), /Not reported<\/span>$/);
});

test('a model that a term does not report shows as Not reported', async () => {
  const { renderTerms } = await load('terms.js');
  const html = renderTerms(terms({ terms: [{ term: 'hope', found_by: { ModelA: true } }], count: 1 }));
  assert.match(html, /Found<\/span><\/td><td><span class="mark none">.*Not reported/);
});

test('one row for each term, one column for each model', async () => {
  const { renderTerms } = await load('terms.js');
  const html = renderTerms(terms());
  assert.equal((html.match(/<th scope="row">/g) || []).length, 2);
  assert.equal((html.match(/<th scope="col">/g) || []).length, 3);
});

test('the key check matches the API', async () => {
  const { validateKey, KEY_MAX } = await load('form.js');
  assert.deepEqual(validateKey('156'), { key: 156 });
  assert.deepEqual(validateKey(` ${KEY_MAX} `), { key: KEY_MAX });
  assert.match(validateKey('').error, /Enter a project key/);
  for (const bad of ['0', String(KEY_MAX + 1), '12345678901', '1e3', '1.0', '-1', '+5', 'abc']) {
    assert.match(validateKey(bad).error, /whole number from 1 to 2147483647/, bad);
  }
});

// A small browser stand-in for the OntoChimp Terms modules, and a fake
// /ontochimp/api that follows the HTTP contract.
//
// Elements are created on first lookup by id, so index.html does not need
// parsing: the module finds the same element objects that the test reads.
// Each install() replaces the globals, so every test starts on a clean page.

const { join } = require('node:path');
const { pathToFileURL } = require('node:url');

const ROOT = join(__dirname, '..');

function element(tag = 'div') {
  const el = {
    tagName: tag.toUpperCase(), id: '', value: '', textContent: '', innerHTML: '', className: '',
    hidden: false, disabled: false, attributes: {}, listeners: {},
    addEventListener(type, handler) { (this.listeners[type] ||= []).push(handler); },
    setAttribute(key, value) { this.attributes[key] = String(value); },
    getAttribute(key) { return this.attributes[key] ?? null; },
    removeAttribute(key) { delete this.attributes[key]; },
    focus() { el.focused = true; },
  };
  return el;
}

function fire(el, type, event = {}) {
  const full = { prevented: false, preventDefault() { full.prevented = true; }, target: el, ...event };
  return Promise.all((el.listeners[type] || []).map((handler) => handler(full))).then(() => full);
}

function response(payload, { status = 200 } = {}) {
  return {
    ok: status >= 200 && status < 300, status,
    text: async () => (typeof payload === 'string' ? payload : JSON.stringify(payload)),
  };
}

const TOKEN = 'session-token';

function install({ storage = { 'nexus-auth': JSON.stringify({ state: { token: TOKEN } }) } } = {}) {
  const elements = new Map();
  const document = {
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, Object.assign(element(), { id }));
      return elements.get(id);
    },
  };
  const win = { __NEXUS_RUNTIME_CONFIG__: { apiUrl: 'https://abi.example/' } };
  win.parent = win;
  win.top = win;
  const calls = [];
  Object.assign(globalThis, {
    document, window: win,
    localStorage: { getItem: (key) => (key in storage ? storage[key] : null) },
    // Requests stay pending unless a test answers them.
    fetch: (url, options = {}) => { calls.push({ url, options }); return new Promise(() => {}); },
  });
  // The page as index.html starts it.
  document.getElementById('terms-key').value = '156';
  document.getElementById('terms-fieldset').disabled = true;
  document.getElementById('terms-load').disabled = true;
  document.getElementById('terms-retry').hidden = true;
  document.getElementById('terms-missing').hidden = true;
  document.getElementById('terms-result').hidden = true;
  return { document, window: win, calls, $: (id) => document.getElementById(id) };
}

// Answers fetches by URL: routes maps a path substring to a payload, a
// function or a response(); the longest match wins.
function routeFetch(routes, calls = []) {
  return async (url, options = {}) => {
    calls.push({ url, method: options.method || 'GET', headers: options.headers, credentials: options.credentials });
    const key = Object.keys(routes).filter((path) => url.includes(path)).sort((a, b) => b.length - a.length)[0];
    if (key === undefined) throw new Error(`Unexpected request: ${url}`);
    const value = routes[key];
    const result = typeof value === 'function' ? await value(url, options) : value;
    return result && typeof result.text === 'function' ? result : response(result);
  };
}

const CONFIGURED = { configured: true, missing: [] };
const NOT_CONFIGURED = { configured: false, missing: ['ONTOCHIMP_API_URL'] };

// Neutral model names: the app must take them from the answer.
function terms(overrides = {}) {
  return {
    project_key: 156,
    count: 2,
    models: ['ModelA', 'ModelB'],
    terms: [
      { term: 'will to live', found_by: { ModelA: true, ModelB: false } },
      { term: 'solitude', found_by: { ModelA: false, ModelB: true } },
    ],
    ...overrides,
  };
}

const load = (relative) => import(pathToFileURL(join(ROOT, 'js', relative)).href);
const tick = () => new Promise((resolve) => setImmediate(resolve));
const settle = async (rounds = 5) => { for (let i = 0; i < rounds; i += 1) await tick(); };

module.exports = {
  CONFIGURED, NOT_CONFIGURED, ROOT, TOKEN, element, fire, install, load, response, routeFetch, settle, terms, tick,
};

// The client for /ontochimp/api, and the only module that calls fetch.
//
// Nexus serves this page from /app-html/ inside an iframe, so a relative fetch
// would reach the Nexus frontend and come back as its HTML 404 page. The ABI
// API origin comes from the runtime config that Nexus puts in the embedding
// document; the iframe has the same origin, so the parent is readable.
//
// The browser never calls OntoChimp: our API does.

export const PREFIX = '/ontochimp/api';

export class ApiError extends Error {
  constructor(message, status = 0) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

export function apiBase() {
  const read = (w) => {
    try { return w?.__NEXUS_RUNTIME_CONFIG__?.apiUrl || ''; } catch (_crossOrigin) { return ''; }
  };
  const win = typeof window === 'undefined' ? undefined : window;
  return (read(win) || read(win?.parent) || read(win?.top)).replace(/\/$/, '');
}

export function authHeaders() {
  try {
    const token = JSON.parse(localStorage.getItem('nexus-auth') || '{}').state?.token;
    return token ? { Authorization: `Bearer ${token}` } : {};
  } catch (_unavailable) {
    return {};
  }
}

const STATUS_MESSAGES = {
  401: 'Your session has expired. Reload Nexus and sign in again.',
  403: 'Your account does not have access to OntoChimp Terms. Ask a workspace admin for access.',
  404: 'The OntoChimp Terms API is not available on this server. Ask an administrator.',
  409: 'OntoChimp is not configured on this deployment. Ask an administrator.',
  422: 'The project key is not valid. Enter a whole number, such as 156.',
  502: 'OntoChimp did not give a usable answer. Try again in a moment.',
  504: 'OntoChimp took too long to answer. Try again in a moment.',
};

// For these statuses our message tells the user what to do better than the
// server's generic detail ("Invalid authentication credentials", or FastAPI's
// "Not Found" when the ontochimp router is not mounted: our routes give no 404).
const OWN_MESSAGE = new Set([401, 403, 404]);

export function statusMessage(status) {
  return STATUS_MESSAGES[status] || `The request failed (${status}). Try again, or reload the app.`;
}

export function errorMessage(payload, status) {
  const detail = payload?.detail;
  if (!OWN_MESSAGE.has(status) && typeof detail === 'string' && detail.trim()) return detail;
  return statusMessage(status);
}

async function readJson(response, url) {
  const body = await response.text();
  try {
    return JSON.parse(body);
  } catch (_notJson) {
    // Almost always the request reached the wrong server; never show its HTML.
    if (!response.ok) return null;
    throw new ApiError(
      `Expected JSON from ${url} but got ${response.status}. Check the ABI API connection (${apiBase() || 'same origin'}).`,
      response.status,
    );
  }
}

export async function request(path) {
  const url = `${apiBase()}${PREFIX}${path}`;
  let response;
  try {
    response = await fetch(url, { method: 'GET', credentials: 'include', headers: { ...authHeaders() } });
  } catch (_offline) {
    throw new ApiError('Could not reach the server. Check your connection and try again.');
  }
  const payload = await readJson(response, url);
  if (!response.ok) throw new ApiError(errorMessage(payload, response.status), response.status);
  return payload;
}

export const getSettings = () => request('/settings');

export const getProjectTerms = (projectKey) => request(`/projects/${encodeURIComponent(projectKey)}/terms`);

// The page: reads the settings, then loads the terms of the key in the form.

import { getProjectTerms, getSettings } from './api.js';
import { validateKey } from './form.js';
import { renderTerms } from './terms.js';
import { $, latest, message } from './ui.js';

export function createApp() {
  let configured = false;
  let loading = false;
  let retry = null;
  const requests = latest();

  function setEnabled() {
    $('terms-fieldset').disabled = !configured;
    $('terms-load').disabled = !configured || loading;
  }

  function fail(text, again) {
    message('terms-msg', text, 'bad');
    retry = again;
    $('terms-retry').hidden = !again;
  }

  function clearError() {
    retry = null;
    $('terms-retry').hidden = true;
    message('terms-msg');
  }

  function showKeyError(text) {
    message('terms-key-error', text, text ? 'bad' : '');
    if (text) $('terms-key').setAttribute('aria-invalid', 'true');
    else $('terms-key').removeAttribute('aria-invalid');
  }

  async function loadSettings() {
    clearError();
    configured = false;
    setEnabled();
    message('terms-msg', 'Loading the settings…');
    try {
      const settings = await getSettings();
      configured = settings?.configured === true;
      $('terms-missing').hidden = configured;
      message('terms-msg');
    } catch (error) {
      fail(`Could not load the settings: ${error.message}`, loadSettings);
    }
    setEnabled();
    return configured;
  }

  async function load() {
    if (!configured || loading) return null;
    const { key, error } = validateKey($('terms-key').value);
    showKeyError(error || '');
    if (error) {
      // The result of the previous key must not look like the result of this one.
      $('terms-result').hidden = true;
      $('terms-result').innerHTML = '';
      $('terms-key').focus();
      return null;
    }
    const token = requests.next();
    clearError();
    loading = true;
    setEnabled();
    message('terms-msg', 'Loading…');
    $('terms-result').hidden = true;
    $('terms-result').innerHTML = '';
    try {
      const result = await getProjectTerms(key);
      if (!requests.is(token)) return null;
      message('terms-msg');
      $('terms-result').innerHTML = renderTerms(result);
      $('terms-result').hidden = false;
      return result;
    } catch (failure) {
      if (!requests.is(token)) return null;
      if (failure.status === 409) {
        configured = false;
        $('terms-missing').hidden = false;
      }
      fail(failure.message, configured ? load : loadSettings);
      return null;
    } finally {
      if (requests.is(token)) {
        loading = false;
        setEnabled();
      }
    }
  }

  function wire() {
    // Enter in the field submits the form, as the Load button does.
    $('terms-form').addEventListener('submit', (event) => {
      event.preventDefault();
      return load();
    });
    $('terms-retry').addEventListener('click', () => (retry ? retry() : null));
  }

  return { wire, load, loadSettings, retry: () => (retry ? retry() : null) };
}

// Nothing is loaded before the user asks: Load (or Enter) sends the request.
export async function boot() {
  const app = createApp();
  app.wire();
  await app.loadSettings();
  return app;
}

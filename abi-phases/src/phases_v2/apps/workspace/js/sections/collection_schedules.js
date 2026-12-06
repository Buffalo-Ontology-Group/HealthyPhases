// Schedules: the Schedules card on a saved collection's page.
//
// A schedule searches PubMed Central every day or every week, adds the new
// papers to the collection, downloads their PDFs and runs the pipeline on the
// collection with its chunker, prompt versions and model. The versions stay
// pinned until the user edits the schedule.
//
// Who may change the collection adds, edits, turns on or off and deletes its
// schedules; everyone else reads them. The search of a schedule never changes:
// to search for something else, delete the schedule and add a new one.

import { phases } from '../api.js';
import {
  $, action, emptyRow, esc, fill, formatDate, formatNumber, latest, learnMore, message, plural, selected, selectValues,
  statusPill, tableHtml,
} from '../ui.js';

export const FREQUENCIES = { 24: 'Every day', 168: 'Every week' };
// Above this many PubMed Central papers, a schedule needs "I accept".
export const LARGE_SOURCE = 1000;
// [tone, label] for each state of a schedule's run.
export const RUN_STATUSES = {
  idle: ['idle', 'Not run yet'],
  refreshing: ['running', 'Searching PubMed'],
  downloading: ['running', 'Downloading PDFs'],
  waiting: ['waiting', 'Waiting for another pipeline run to end'],
  running: ['running', 'Pipeline run in progress'],
  succeeded: ['succeeded', 'Last run succeeded'],
  no_new_work: ['succeeded', 'Last run: nothing new to process'],
  failed: ['failed', 'Last run failed'],
};
const ACTIVE = ['refreshing', 'downloading', 'waiting', 'running'];

// Whether the list follows `schedule` on its own: its run is in progress, or
// it is turned on and its next run is due (a new schedule runs at once).
export function followed(schedule, now = Date.now()) {
  if (ACTIVE.includes(schedule.status)) return true;
  const next = Date.parse(schedule.next_run_at || '');
  return Boolean(schedule.enabled) && !Number.isNaN(next) && next <= now;
}

export const PROCESS_WARNING = 'You changed the process. The next run processes all papers of this collection with the new chunker, prompts and model. This can cost model time and money.';

export const versionCode = (promptId) => String(promptId).slice(-8);

// A prompt version as a schedule pins it: its name and its version code.
export function promptVersionLabel(promptId, prompts) {
  const prompt = prompts.find((p) => p.prompt_id === promptId);
  return `${prompt ? prompt.name : 'Unknown prompt'} · version ${versionCode(promptId)}`;
}

// The order of the prompts does not change what a run does.
export function sameProcess(a, b) {
  const ids = (p) => [...(p?.prompt_ids || [])].sort().join('\n');
  return Boolean(a && b) && a.chunker_id === b.chunker_id && a.model_id === b.model_id && ids(a) === ids(b);
}

export function datesLabel(source) {
  const from = source?.start_date;
  const to = source?.end_date;
  if (from && to) return `Published from ${from} to ${to}`;
  if (from) return `Published from ${from}`;
  if (to) return `Published until ${to}`;
  return 'Any publication date';
}

export const countLabel = (total) => `This finds ${formatNumber(total)} PubMed Central ${total === 1 ? 'paper' : 'papers'}.`;
export const largeWarning = (total) => `Warning: this is more than ${formatNumber(LARGE_SOURCE)} papers (${formatNumber(total)}). Each paper takes disk space and model time. To add the schedule, check "I accept".`;

export const template = () => `
  <section class="card" id="col-sch-card" hidden aria-labelledby="col-sch-title">
    <div class="card-head"><h2 id="col-sch-title">Schedules</h2><div class="row">${learnMore('collections', 'schedules', 'Schedules')}<button id="col-sch-refresh" type="button">Refresh schedules</button></div></div>
    <p class="hint">A schedule searches PubMed Central every day or every week, adds the new papers to this collection, downloads their PDFs, then runs the pipeline on the collection when there is new work.</p>
    <p id="col-sch-summary" class="hint"></p>
    <p id="col-sch-message" class="msg" role="status"></p>
    ${tableHtml('col-sch-rows', ['Schedule', 'Status and last run', 'Actions'], 'Schedules of this collection')}
    <p id="col-sch-read-only" class="hint" hidden>Only who can change this collection adds or changes its schedules.</p>
    <form id="col-sch-form">
      <h3 id="col-sch-form-title">Add a schedule</h3>
      <div class="grid">
        <div><label for="col-sch-query">PubMed query</label><input id="col-sch-query" maxlength="2000" placeholder="e.g. solitude">
          <p class="hint">Only PubMed Central papers, with no limit on results.</p></div>
        <div class="row"><div class="grow"><label for="col-sch-start">Published from <span class="hint">(optional)</span></label><input id="col-sch-start" type="date"></div>
          <div class="grow"><label for="col-sch-end">Published until <span class="hint">(optional)</span></label><input id="col-sch-end" type="date"></div></div>
      </div>
      <div id="col-sch-count-row" class="row actions"><button id="col-sch-count" type="button">Count papers</button></div>
      <p id="col-sch-count-message" class="msg" role="status"></p>
      <label id="col-sch-accept-row" class="check" hidden><input id="col-sch-accept" type="checkbox">I accept</label>
      <div class="grid">
        <div><label for="col-sch-frequency">Frequency</label><select id="col-sch-frequency"><option value="24">Every day</option><option value="168">Every week</option></select></div>
        <div><label for="col-sch-chunker">Chunker</label><select id="col-sch-chunker"></select></div>
        <div><label for="col-sch-model">Model</label><select id="col-sch-model"></select><p class="hint">Only the models available here.</p></div>
        <div><label for="col-sch-prompts">Prompts</label><select id="col-sch-prompts" multiple></select>
          <p class="hint">The schedule keeps these versions until you edit it. A new version of a prompt does not change it.</p></div>
      </div>
      <p id="col-sch-process-warning" class="msg warn" role="status"></p>
      <div class="row actions"><button id="col-sch-save" class="primary">Add schedule</button><button id="col-sch-cancel" type="button" hidden>Cancel edit</button></div>
      <p id="col-sch-form-message" class="msg" role="status"></p>
    </form>
  </section>`;

// `collectionId()` names the open saved collection ('' for none), `readOnly()`
// says whether the user may not change it, and `active()` whether the
// Collections section is shown.
export function createSchedules(ctx, { collectionId, readOnly, active = () => true }) {
  const state = {
    collectionId: '', schedules: [], prompts: [], models: [], chunkers: [], choices: null,
    // The schedule being edited, or null for the add form.
    editing: null,
    // The last count: the source it counted ({ query, start_date, end_date }) and its answer.
    counted: null,
    guard: latest(),
  };
  const base = () => `/collections/${encodeURIComponent(collectionId())}/schedules`;
  const chunkerName = (id) => {
    const chunker = state.chunkers.find((c) => c.chunker_id === id);
    return chunker ? `${chunker.name} v${chunker.version}` : id;
  };
  const modelName = (id) => state.models.find((m) => m.model_id === id)?.display_name || id;
  const available = () => state.models.filter((m) => m.available !== false);
  // The server's word wins: a schedule it says the user cannot change is read-only.
  const locked = () => readOnly() || state.schedules.some((s) => s.can_change === false);

  function source() {
    return { query: $('col-sch-query').value.trim(), start_date: $('col-sch-start').value, end_date: $('col-sch-end').value };
  }
  const sameSource = (a, b) => Boolean(a && b) && a.query === b.query && a.start_date === b.start_date && a.end_date === b.end_date;

  function formProcess() {
    return { chunker_id: $('col-sch-chunker').value, prompt_ids: selected($('col-sch-prompts')), model_id: $('col-sch-model').value };
  }

  // ---- Choices ----

  // The model of the schedule being edited, when it is not available here:
  // it stays in the list and selected, so an edit of the frequency alone keeps
  // it. Only a schedule that has it can keep it; the add form never offers it.
  function storedUnavailableModel() {
    const id = state.editing?.process?.model_id;
    if (!id || available().some((m) => m.model_id === id)) return null;
    const known = state.models.find((m) => m.model_id === id);
    return { model_id: id, display_name: `${known?.display_name || id} (not available here)` };
  }

  // Fills the process controls for `process`, or keeps what is chosen. A
  // stored choice the lists no longer offer stays visible and selected, so the
  // shown process is always the stored one until the user changes it.
  function fillProcess(process) {
    const chosen = process || formProcess();
    fill($('col-sch-chunker'), state.chunkers, 'chunker_id', (c) => `${c.name} v${c.version}`, chosen.chunker_id ? [chosen.chunker_id] : undefined);
    if (chosen.chunker_id) selectValues($('col-sch-chunker'), [chosen.chunker_id]);
    const stored = storedUnavailableModel();
    fill($('col-sch-model'), [...available(), ...(stored ? [stored] : [])], 'model_id', (m) => m.display_name, chosen.model_id ? [chosen.model_id] : undefined);
    fill($('col-sch-prompts'), state.prompts, 'prompt_id', (p) => promptVersionLabel(p.prompt_id, state.prompts), chosen.prompt_ids);
    selectValues($('col-sch-prompts'), chosen.prompt_ids, (id) => promptVersionLabel(id, state.prompts));
  }

  // Read once, or again when `reload` asks for lists changed elsewhere.
  function loadChoices(reload = false) {
    if (state.choices && !reload) return state.choices;
    state.choices = Promise.all([phases('/chunkers'), phases('/prompts'), phases('/models')])
      .then(([chunkers, prompts, models]) => {
        state.chunkers = chunkers.chunkers;
        state.prompts = prompts.prompts;
        state.models = models.models;
        fillProcess();
        render();
      })
      .catch((error) => {
        state.choices = null;
        message('col-sch-form-message', `Could not load the chunkers, prompts and models: ${error.message}`, 'bad');
      });
    return state.choices;
  }

  // ---- The list ----

  function lastRun(s) {
    if (!s.started_at) return '<small class="muted">No run yet</small>';
    const parts = [`<small>Last run started ${esc(formatDate(s.started_at))}</small>`];
    if (s.finished_at) parts.push(`<small>Ended ${esc(formatDate(s.finished_at))}</small>`);
    if (s.matches != null) parts.push(`<small>${esc(plural(s.matches, 'PubMed Central match', 'PubMed Central matches'))} · ${esc(plural(s.members_added ?? 0, 'paper'))} added</small>`);
    if (s.downloads_queued != null) parts.push(`<small>${esc(plural(s.downloads_queued, 'download'))} queued · ${esc(plural(s.waiting_for_retry ?? 0, 'paper'))} waiting for retry</small>`);
    if (s.work_reason) parts.push(`<small>${esc(s.work_reason)}</small>`);
    if (s.request_id) {
      const status = s.request_status ? ` (${esc(s.request_status)})` : '';
      parts.push(`<small><a href="${esc(ctx.href('runs', [s.request_id]))}">Pipeline run</a>${status}</small>`);
    }
    return parts.join('');
  }

  function rowHtml(s) {
    const [tone, label] = RUN_STATUSES[s.status] || ['idle', s.status || 'Not run yet'];
    const process = s.process || {};
    const prompts = (process.prompt_ids || []).map((id) => `<small>Prompt: ${esc(promptVersionLabel(id, state.prompts))}</small>`).join('');
    const next = s.enabled ? `<small>Next run: ${esc(formatDate(s.next_run_at, 'not planned'))}</small>` : '<small>Turned off: no next run</small>';
    return `<td><strong>${esc(s.source?.query)}</strong><small>${esc(datesLabel(s.source))} · ${esc(FREQUENCIES[s.interval_hours] || `Every ${s.interval_hours} hours`)}</small>`
      + `<small>Chunker: ${esc(chunkerName(process.chunker_id))}</small>${prompts}<small>Model: ${esc(modelName(process.model_id))}</small></td>`
      + `<td>${statusPill(s.enabled ? 'enabled' : 'disabled', s.enabled ? 'On' : 'Off')} ${statusPill(tone, label)}${next}${s.error ? `<small class="bad">${esc(s.error)}</small>` : ''}${lastRun(s)}</td><td></td>`;
  }

  function button(label, aria, onClick, className = 'small') {
    const el = document.createElement('button');
    el.type = 'button';
    el.className = className;
    el.textContent = label;
    el.setAttribute('aria-label', aria);
    el.addEventListener('click', () => action(el, 'col-sch-message', onClick));
    return el;
  }

  function render() {
    const body = $('col-sch-rows');
    body.replaceChildren();
    if (!state.schedules.length) {
      body.innerHTML = emptyRow(3, locked() ? 'No schedules yet.' : 'No schedules yet. Add one below to grow this collection from a PubMed search.');
    }
    for (const s of state.schedules) {
      const row = document.createElement('tr');
      if (state.editing?.schedule_id === s.schedule_id) row.className = 'current';
      row.innerHTML = rowHtml(s);
      if (!locked() && s.can_change !== false) {
        const query = s.source?.query || 'this schedule';
        row.lastElementChild.append(
          button(s.enabled ? 'Turn off' : 'Turn on', `${s.enabled ? 'Turn off' : 'Turn on'} the schedule for ${query}`, () => toggle(s)),
          button('Edit', `Edit the schedule for ${query}`, () => startEdit(s)),
          button('Delete', `Delete the schedule for ${query}`, () => remove(s), 'small danger'),
        );
      }
      body.append(row);
    }
    const lockedNow = locked();
    $('col-sch-form').hidden = lockedNow;
    $('col-sch-read-only').hidden = !lockedNow;
  }

  async function load() {
    const token = state.guard.next();
    if (!collectionId()) {
      state.schedules = [];
      $('col-sch-card').hidden = true;
      return;
    }
    $('col-sch-card').hidden = false;
    try {
      const data = await phases(base());
      if (!state.guard.is(token)) return;
      state.schedules = data.schedules || [];
      // A schedule deleted elsewhere leaves the edit form.
      if (state.editing && !state.schedules.some((s) => s.schedule_id === state.editing.schedule_id)) resetForm();
      render();
      const on = state.schedules.filter((s) => s.enabled).length;
      $('col-sch-summary').textContent = state.schedules.length ? `${on} of ${plural(state.schedules.length, 'schedule')} turned on.` : '';
    } catch (error) {
      if (state.guard.is(token)) message('col-sch-message', `Could not read the schedules: ${error.message}`, 'bad');
    }
  }

  // ---- The form ----

  function showCount(total) {
    const large = total > LARGE_SOURCE;
    message('col-sch-count-message', large ? `${countLabel(total)} ${largeWarning(total)}` : countLabel(total), large ? 'warn' : 'ok');
    $('col-sch-accept-row').hidden = !large;
    if (!large) $('col-sch-accept').checked = false;
  }

  // A changed search needs a new count, and a new "I accept".
  function sourceChanged() {
    if (state.counted && sameSource(state.counted.source, source())) return;
    state.counted = null;
    $('col-sch-accept').checked = false;
    $('col-sch-accept-row').hidden = true;
    message('col-sch-count-message');
  }

  async function count() {
    const asked = source();
    if (!asked.query) throw new Error('Enter the PubMed query.');
    message('col-sch-count-message', 'Counting PubMed Central papers...');
    const result = await phases(`${base()}/count`, { method: 'POST', body: asked });
    if (!sameSource(asked, source())) return result;
    state.counted = { source: asked, total: result.total };
    showCount(result.total);
    return result;
  }

  function processWarning() {
    const editing = state.editing;
    const lines = [];
    if (editing && storedUnavailableModel() && $('col-sch-model').value === editing.process.model_id) {
      lines.push(`The model of this schedule, ${modelName(editing.process.model_id)}, is not available here, so its pipeline runs fail. Choose another model to change the process, or save only a new frequency to keep it.`);
    }
    if (editing && !sameProcess(formProcess(), editing.process)) lines.push(PROCESS_WARNING);
    message('col-sch-process-warning', lines.join(' '), 'warn');
  }

  function setMode(editing) {
    state.editing = editing;
    for (const id of ['col-sch-query', 'col-sch-start', 'col-sch-end']) $(id).disabled = Boolean(editing);
    $('col-sch-count-row').hidden = Boolean(editing);
    $('col-sch-cancel').hidden = !editing;
    $('col-sch-form-title').textContent = editing ? `Edit the schedule for "${editing.source.query}"` : 'Add a schedule';
    $('col-sch-save').textContent = editing ? 'Save schedule' : 'Add schedule';
    message('col-sch-form-message');
  }

  function resetForm() {
    setMode(null);
    $('col-sch-query').value = '';
    $('col-sch-start').value = '';
    $('col-sch-end').value = '';
    $('col-sch-frequency').value = '24';
    state.counted = null;
    sourceChanged();
    for (const option of $('col-sch-prompts').options) option.selected = false;
    fillProcess();
    processWarning();
  }

  async function startEdit(schedule) {
    await loadChoices();
    setMode(schedule);
    $('col-sch-query').value = schedule.source.query;
    $('col-sch-start').value = schedule.source.start_date || '';
    $('col-sch-end').value = schedule.source.end_date || '';
    $('col-sch-frequency').value = String(schedule.interval_hours);
    message('col-sch-count-message');
    $('col-sch-accept-row').hidden = true;
    fillProcess(schedule.process);
    processWarning();
    render();
    $('col-sch-form-title').scrollIntoView?.({ block: 'nearest' });
    $('col-sch-frequency').focus();
  }

  async function saveEdit() {
    const editing = state.editing;
    const process = formProcess();
    if (!process.chunker_id || !process.model_id || !process.prompt_ids.length) throw new Error('Choose a chunker, at least one prompt and an available model.');
    const body = {};
    const hours = Number($('col-sch-frequency').value);
    if (hours !== editing.interval_hours) body.interval_hours = hours;
    // The same prompts in another order are the same process: send none, so the next run does not redo the collection.
    if (!sameProcess(process, editing.process)) body.process = process;
    if (!Object.keys(body).length) {
      message('col-sch-form-message', 'Nothing changed.', 'ok');
      return editing;
    }
    const saved = await phases(`${base()}/${encodeURIComponent(editing.schedule_id)}`, { method: 'PATCH', body });
    resetForm();
    await load();
    message('col-sch-form-message', body.process ? 'Schedule saved. Its next run processes all papers of this collection with the new process.' : 'Schedule saved.', 'ok');
    ctx.toast('Schedule saved.');
    return saved;
  }

  async function add() {
    const asked = source();
    if (!asked.query) throw new Error('Enter the PubMed query.');
    const process = formProcess();
    if (!process.chunker_id || !process.model_id || !process.prompt_ids.length) throw new Error('Choose a chunker, at least one prompt and an available model.');
    if (!state.counted || !sameSource(state.counted.source, asked)) await count();
    if (!state.counted || !sameSource(state.counted.source, asked)) throw new Error('The search changed while it was counted. Choose Add schedule again.');
    const large = state.counted.total > LARGE_SOURCE;
    if (large && !$('col-sch-accept').checked) {
      throw new Error(`This search finds ${formatNumber(state.counted.total)} PubMed Central papers, more than ${formatNumber(LARGE_SOURCE)}. Check "I accept" to add the schedule.`);
    }
    let created;
    try {
      created = await phases(base(), {
        method: 'POST',
        body: { source: asked, process, interval_hours: Number($('col-sch-frequency').value), accept_large: large && $('col-sch-accept').checked },
      });
    } catch (error) {
      // The search grew past the limit after the count: ask for "I accept" now.
      if (error.status === 409 && error.detail?.matches != null) {
        state.counted = { source: asked, total: error.detail.matches };
        showCount(error.detail.matches);
      }
      throw error;
    }
    resetForm();
    await load();
    message('col-sch-form-message', `Schedule added. Its first run starts at ${formatDate(created.next_run_at, 'once')}.`, 'ok');
    ctx.toast('Schedule added.');
    return created;
  }

  async function save() {
    if (locked()) throw new Error('Only who can change this collection adds or changes its schedules.');
    return state.editing ? saveEdit() : add();
  }

  // ---- Actions on a schedule ----

  async function toggle(schedule) {
    await phases(`${base()}/${encodeURIComponent(schedule.schedule_id)}`, { method: 'PATCH', body: { enabled: !schedule.enabled } });
    await load();
    message('col-sch-message', schedule.enabled ? 'Schedule turned off. A run in progress goes on to its end.' : 'Schedule turned on.', 'ok');
  }

  async function remove(schedule) {
    const deleted = await ctx.confirm({
      title: `Delete the schedule for "${schedule.source.query}"?`,
      body: [
        'Its future runs stop. A run in progress goes on to its end.',
        'The collection keeps the saved search, its papers and their results.',
      ],
      confirmLabel: 'Delete schedule',
      danger: true,
      run: () => phases(`${base()}/${encodeURIComponent(schedule.schedule_id)}`, { method: 'DELETE' }),
    });
    if (!deleted) return false;
    if (state.editing?.schedule_id === schedule.schedule_id) resetForm();
    await load();
    message('col-sch-message', 'Schedule deleted.', 'ok');
    $('col-sch-refresh').focus();
    return true;
  }

  // ---- Wiring ----

  $('col-sch-form').addEventListener('submit', (event) => { event.preventDefault(); action($('col-sch-save'), 'col-sch-form-message', save); });
  $('col-sch-count').addEventListener('click', () => action($('col-sch-count'), 'col-sch-count-message', count));
  $('col-sch-cancel').addEventListener('click', () => { resetForm(); render(); });
  $('col-sch-refresh').addEventListener('click', () => action($('col-sch-refresh'), 'col-sch-message', load));
  for (const id of ['col-sch-query', 'col-sch-start', 'col-sch-end']) {
    $(id).addEventListener('input', sourceChanged);
    $(id).addEventListener('change', sourceChanged);
  }
  for (const id of ['col-sch-chunker', 'col-sch-model', 'col-sch-prompts']) $(id).addEventListener('change', processWarning);

  // A run in progress moves on its own: follow it while the page is open.
  ctx.every(10000, () => {
    if (active() && collectionId() && !document.hidden && state.schedules.some((s) => followed(s))) load();
  });

  // Opens the card for the collection now open, or hides it for a new one.
  function open() {
    if (state.editing) resetForm();
    if (state.collectionId !== collectionId()) {
      state.collectionId = collectionId();
      state.schedules = [];
      message('col-sch-message');
      $('col-sch-summary').textContent = '';
      render();
    }
    sourceChanged();
    if (!collectionId()) return load();
    return Promise.all([loadChoices(), load()]);
  }

  return {
    open, load, loadChoices, render, state,
    actions: { count, save, add, saveEdit, startEdit, resetForm, toggle, remove, processWarning },
  };
}

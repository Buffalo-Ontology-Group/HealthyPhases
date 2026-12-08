// The markup of a result: the key, the count and a table with one row for
// each term and one column for each model that the API names.

import { esc } from './ui.js';

export const LIMIT_NOTE = 'OntoChimp gives at most 6 terms for each key.';

// Each mark has a text label, so it does not depend on its colour.
export function mark(found) {
  if (found === true) return '<span class="mark found"><span aria-hidden="true">✓</span> Found</span>';
  if (found === false) return '<span class="mark missing"><span aria-hidden="true">✗</span> Not found</span>';
  return '<span class="mark none"><span aria-hidden="true">–</span> Not reported</span>';
}

export function renderTerms(result) {
  const models = Array.isArray(result?.models) ? result.models : [];
  const terms = Array.isArray(result?.terms) ? result.terms : [];
  const count = Number.isInteger(result?.count) ? result.count : terms.length;
  const head = `<div class="card-head">
    <h2 id="terms-result-title" tabindex="-1">Project key ${esc(result?.project_key)}</h2>
    <span class="badge">${esc(count)} ${count === 1 ? 'term' : 'terms'}</span>
  </div>
  <p class="muted note">${esc(LIMIT_NOTE)}</p>`;
  if (!terms.length) return `${head}<p class="empty">No terms for this key.</p>`;
  const columns = models.map((model) => `<th scope="col">${esc(model)}</th>`).join('');
  const rows = terms.map((term) => {
    const cells = models.map((model) => `<td>${mark(term?.found_by?.[model])}</td>`).join('');
    return `<tr><th scope="row">${esc(term?.term)}</th>${cells}</tr>`;
  }).join('');
  return `${head}<div class="table-wrap"><table class="terms">
    <caption class="sr-only">Terms of project key ${esc(result?.project_key)}, and the models that found each term</caption>
    <thead><tr><th scope="col">Term</th>${columns}</tr></thead>
    <tbody>${rows}</tbody>
  </table></div>`;
}

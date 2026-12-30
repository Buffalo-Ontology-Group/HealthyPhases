// Rendering of one extracted finding: probability relations as small graphs,
// arguments as a claim with who argues it, other JSON as formatted JSON, plain
// text as text. Keyword matches are marked.

import { esc } from '../ui.js';

export function keywordTerms(query) {
  const terms = [];
  for (const match of String(query || '').toLowerCase().replace(/[“”]/g, '"').matchAll(/"([^"]*)"|([\p{L}\p{N}_]+)/gu)) {
    const text = (match[1] === undefined ? match[2] : match[1]).trim();
    if (text) terms.push({ text, exact: match[1] !== undefined });
  }
  return terms;
}

// Quoted words match whole words; quoted phrases match across any whitespace.
export function highlight(text, query, mode) {
  if (mode !== 'keyword' || !text) return esc(text);
  const terms = keywordTerms(query).sort((a, b) => b.text.length - a.text.length);
  if (!terms.length) return esc(text);
  const escapeRegex = (value) => value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const patterns = terms.map((term) => (term.exact
    ? `(?<![\\p{L}\\p{N}_])${term.text.split(/\s+/).map(escapeRegex).join('\\s+')}(?![\\p{L}\\p{N}_])`
    : escapeRegex(term.text)));
  const re = new RegExp(`(${patterns.join('|')})`, 'giu');
  return String(text).split(re).map((part, i) => (i % 2 ? `<mark>${esc(part)}</mark>` : esc(part))).join('');
}

export function parsePayload(text) {
  try { return JSON.parse(text); } catch { return undefined; }
}

// Only a payload made entirely of valid relations is drawn as relations.
export function probabilisticRelations(payload) {
  const relations = Array.isArray(payload) ? payload
    : payload && Array.isArray(payload.relations) ? payload.relations : [payload];
  const valid = (r) => r && typeof r === 'object'
    && ['subject_process', 'subject_participant', 'target_process'].every((key) => typeof r[key] === 'string' && r[key].trim())
    && ['increases', 'decreases', 'no-effect'].includes(r.direction)
    && (r.evidence_text == null || typeof r.evidence_text === 'string');
  return relations.length && relations.every(valid) ? relations : [];
}

const DIRECTIONS = { increases: 'Increases', decreases: 'Decreases', 'no-effect': 'Neutral (no effect)' };

export function renderRelation(r, query, index, total, mode) {
  const node = (role, type, text) => `<div class="graph-node">
    <span class="node-role">${role}</span><span class="node-type">${type}</span>
    <div class="node-text">${highlight(text, query, mode)}</div></div>`;
  return `<figure class="relation">
    <figcaption>Probability-modulating claim${total > 1 ? ` ${index + 1} of ${total}` : ''}</figcaption>
    <div class="participant-branch">
      ${node('Participant / disposition bearer', 'Independent continuant', r.subject_participant)}
      <span class="participant-link">participates in</span>
    </div>
    <div class="relation-flow">
      ${node('From / subject', 'Process', r.subject_process)}
      <div class="relation-edge ${r.direction}"><strong>${DIRECTIONS[r.direction]}</strong>
        ${r.direction === 'no-effect' ? 'on the probability of' : 'the probability of'}
        <span class="edge-arrow" aria-hidden="true"></span></div>
      ${node('To / target', 'Process', r.target_process)}
    </div>
    ${r.evidence_text ? `<blockquote class="evidence"><span class="evidence-label">Evidence from the paper</span>${highlight(r.evidence_text, query, mode)}</blockquote>` : ''}
  </figure>`;
}

// An item of the `arguments` output format: one claim and who argues it. Its
// arguers and links use the labels of the Disagreements tab (ARGUERS, LINK_TYPES).
const STATUSES = { finding: 'Finding', hypothesis: 'Hypothesis' };
const EFFECTS = { increases: 'increases', decreases: 'decreases', 'no-effect': 'has no effect on' };

export function isArgument(payload) {
  return Boolean(payload && typeof payload === 'object' && !Array.isArray(payload)
    && Object.hasOwn(ARGUERS, payload.arguer) && typeof payload.conclusion === 'string' && payload.conclusion.trim());
}

const list = (value) => (Array.isArray(value) ? value.filter((x) => x && (typeof x === 'string' || typeof x === 'object')) : []);

export function renderArgument(a, query = '', mode = '') {
  const mark = (text) => highlight(String(text ?? ''), query, mode);
  const arguer = a.arguer === 'cited' && a.citation ? `${ARGUERS.cited}: ${mark(a.citation)}` : ARGUERS[a.arguer];
  const status = STATUSES[a.status] ? ` · ${STATUSES[a.status]}` : '';
  const effect = a.subject && a.target && EFFECTS[a.direction]
    ? `<p class="argument-effect"><strong>${mark(a.subject)}</strong> <span class="relation-edge ${esc(a.direction)}">${EFFECTS[a.direction]}</span> <strong>${mark(a.target)}</strong></p>` : '';
  const quote = (text) => (text ? ` <q>${mark(text)}</q>` : '');
  const premises = list(a.premises).filter((p) => typeof p === 'object');
  const suppositions = list(a.suppositions).filter((s) => typeof s === 'string');
  const opposes = list(a.opposes).filter((o) => typeof o === 'object');
  const section = (label, items) => (items.length ? `<div class="argument-part"><span class="evidence-label">${label}</span><ul>${items.join('')}</ul></div>` : '');
  return `<figure class="argument">
    <figcaption>${arguer}${status}</figcaption>
    <p class="argument-conclusion">${mark(a.conclusion)}</p>
    ${effect}
    ${a.quote ? `<blockquote class="evidence"><span class="evidence-label">Quote from the paper</span>${mark(a.quote)}</blockquote>` : ''}
    ${section('Premises', premises.map((p) => `<li>${mark(p.statement)}${quote(p.quote)}</li>`))}
    ${section('Suppositions', suppositions.map((s) => `<li>${mark(s)}</li>`))}
    ${section('Argues against', opposes.map((o) => `<li><strong>${LINK_TYPES[o.link] || esc(o.link)}</strong>: ${mark(o.claim)}${quote(o.quote)}</li>`))}
  </figure>`;
}

export function renderExtraction(text, query, mode) {
  const payload = parsePayload(text);
  if (isArgument(payload)) return renderArgument(payload, query, mode);
  const relations = probabilisticRelations(payload);
  if (relations.length) return `<div class="relations">${relations.map((r, i) => renderRelation(r, query, i, relations.length, mode)).join('')}</div>`;
  if (payload !== undefined) return `<pre class="json-payload">${highlight(JSON.stringify(payload, null, 2), query, mode)}</pre>`;
  return `<div class="hit-text">${highlight(text, query, mode)}</div>`;
}

// ---- Disagreements: one judged link between two claims of two papers ----

export const LINK_TYPES = { supports: 'Supports', contradicts: 'Contradicts', undermines: 'Undermines' };
export const ARGUERS = { this_paper: 'This paper', cited: 'Cited', unattributed: 'Unattributed' };
const PLURAL = { supports: 'support', contradicts: 'contradict', undermines: 'undermine' };

// Which claim bears on which, in words.
export function linkSentence(link, direction) {
  const verb = LINK_TYPES[link] ? link : 'is linked to';
  if (direction === 'a_to_b') return `Claim A ${verb} claim B`;
  if (direction === 'b_to_a') return `Claim B ${verb} claim A`;
  return `Claims A and B ${PLURAL[link] || 'link to'} each other`;
}

// Who argues the claim. A cited claim is one the paper only reports.
export function arguerLabel(arguer) {
  if (arguer === 'this_paper') return 'This paper’s own claim';
  if (arguer === 'cited') return 'Cited: the paper reports this claim from another source';
  return 'Unattributed: the text names no one who argues it';
}

// Where the names of the arguers come from.
const NAMES_FROM = { openalex: 'OpenAlex', pubmed: 'PubMed', reference_match: 'the paper’s references in OpenAlex' };

// Who argues the claim, by name: the paper's authors, or the cited source
// (its citation as written, the cited work when it is found, and its authors).
export function renderArguers(get) {
  const from = NAMES_FROM[get('arguer_method')];
  const cited = get('arguer') === 'cited';
  const names = get('authors')
    ? `<p class="meta arguers">${cited ? 'Cited authors' : 'Authors'}: ${esc(get('authors'))}${from ? ` <span class="names-from">(from ${esc(from)})</span>` : ''}</p>` : '';
  if (!cited) return names;
  const citation = get('citation') ? `<p class="meta">Citation: ${esc(get('citation'))}</p>` : '';
  const year = get('cited_work_year') ? ` (${esc(get('cited_work_year'))})` : '';
  const work = get('cited_work_id')
    ? `<p class="meta">Cited work: <a href="https://openalex.org/${encodeURIComponent(get('cited_work_id'))}" target="_blank" rel="noopener noreferrer">${esc(get('cited_work_title') || get('cited_work_id'))}</a>${year}</p>` : '';
  return citation + work + names;
}

// Where a claim comes from: a relation of the probabilistic-processes prompt,
// a pass-1 argument, or a conditional statement ("If X, then Y.").
export const CLAIM_SOURCES = {
  relation: 'Relation',
  argument: 'Pass-1 argument',
  conditional: 'Conditional statement',
};

// What the claim says: an effect (subject, direction, target), a conditional
// ("If subject, then target."), or a statement (one sentence, one end).
function claimText(get, mark) {
  const kind = get('kind') || 'effect';
  if (kind === 'statement') return `<p class="claim-text claim-statement">${mark(get('statement') || get('subject') || '')}</p>`;
  if (kind === 'conditional') {
    return `<p class="claim-text"><span class="relation-edge if-then">If</span> <strong>${mark(get('subject') || '')}</strong>,
      <span class="relation-edge if-then">then</span> <strong>${mark(get('target') || '')}</strong></p>`;
  }
  const direction = DIRECTIONS[get('direction')] || get('direction') || 'Unknown direction';
  return `<p class="claim-text"><strong>${mark(get('subject') || '')}</strong>
      <span class="relation-edge ${esc(get('direction') || '')}">${esc(direction)}</span>
      <strong>${mark(get('target') || '')}</strong></p>`;
}

// The quote, or why a claim has none: a conditional statement is the
// model's own wording of what the paper asserts.
function claimQuote(get) {
  if (get('quote')) {
    return `<blockquote class="evidence"><span class="evidence-label">${get('arguer') === 'cited' ? 'Quote (cited by the paper)' : 'Quote from the paper'}</span>${esc(get('quote'))}</blockquote>`;
  }
  if (get('source') === 'conditional') {
    return '<p class="meta">No quote: the model wrote this conditional statement in its own words from the source chunk.</p>';
  }
  return '';
}

// Query words are marked in the subject and the target when they matched by words.
export function renderClaim(h, side, query, words, paperHref) {
  const get = (name) => h[`${side}_${name}`];
  const mark = (text) => highlight(text, query, words ? 'keyword' : '');
  const source = CLAIM_SOURCES[get('source')] || get('source');
  const conclusion = get('source') === 'argument' && get('kind') !== 'statement' && get('statement')
    ? `<p class="meta">Conclusion: ${esc(get('statement'))}</p>` : '';
  const paper = get('paper_title') || get('paper_name') || get('paper_id') || 'Unknown paper';
  const pmid = get('pmid')
    ? `<a href="https://pubmed.ncbi.nlm.nih.gov/${encodeURIComponent(get('pmid'))}/" target="_blank" rel="noopener noreferrer">PMID ${esc(get('pmid'))}</a>` : '';
  const chunk = get('chunk_seq') != null ? `<span>chunk #${esc(get('chunk_seq'))}</span>` : '';
  const folder = get('source_path') ? `<span class="source-path">Source folder: ${esc(get('source_path'))}</span>` : '';
  const context = get('chunk_text')
    ? `<details><summary>Show source chunk</summary><div class="context">${esc(get('chunk_text'))}</div></details>` : '';
  return `<section class="claim ${get('arguer') === 'cited' ? 'cited' : ''}" data-side="${side}">
    <h3 class="claim-title">Claim ${side.toUpperCase()} <span class="arguer">${esc(arguerLabel(get('arguer')))}</span></h3>
    ${source ? `<p class="meta claim-source">Source: <span class="badge">${esc(source)}</span></p>` : ''}
    ${renderArguers(get)}
    ${claimText(get, mark)}
    ${conclusion}
    ${get('participant') ? `<p class="meta">Participant: ${esc(get('participant'))}</p>` : ''}
    ${claimQuote(get)}
    <div class="meta"><span class="paper">${esc(paper)}</span>${pmid}${chunk}${folder}</div>
    ${get('paper_id') ? `<div class="meta"><a class="button small" href="${esc(paperHref(get('paper_id')))}">Open paper</a>
      <button class="small download" type="button" data-side="${side}">Download paper</button><span class="download-status" role="status" data-side="${side}"></span></div>` : ''}
    ${context}
  </section>`;
}

// paperHref(paperId) is the link to a paper's page in Results.
export function renderLink(h, query, { modelName = (id) => id, paperHref = () => '' } = {}) {
  const label = LINK_TYPES[h.link] || h.link;
  const words = (h.query_match || '').includes('words');
  const queryScore = h.query_match
    ? `<span class="score">query match: ${esc(h.query_match)}${h.query_score != null ? ` ${h.query_score.toFixed(3)}` : ''}</span>` : '';
  const pairScore = h.match_score != null ? `<span class="score">match score ${h.match_score.toFixed(3)}</span>` : '';
  const ends = [['subject', h.subject_match], ['target', h.target_match]]
    .filter(([, value]) => value).map(([end, value]) => `${end}s: ${esc(value)}`).join('; ');
  return `<div class="link-head"><span class="badge link-type ${esc(h.link)}">${esc(label)}</span>
      <span class="link-sentence">${esc(linkSentence(h.link, h.link_direction))}</span>${pairScore}${queryScore}</div>
    <div class="link-claims">${renderClaim(h, 'a', query, words, paperHref)}${renderClaim(h, 'b', query, words, paperHref)}</div>
    <details><summary>Why this link</summary>
      <div class="context">${esc(h.reason || 'No reason stored for this link.')}</div>
      <div class="meta">${ends ? `<span>Ends compared: ${ends}</span>` : ''}
        <span class="badge">Model: ${esc(modelName(h.model_id) || 'unknown')}</span>
        <span>Pair prompt: <code>${esc(h.prompt_id || 'unknown')}</code></span></div></details>`;
}

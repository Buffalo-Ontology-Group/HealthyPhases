// Rendering of one extracted finding: probability relations as small graphs,
// other JSON as formatted JSON, plain text as text. Keyword matches are marked.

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

export function renderExtraction(text, query, mode) {
  const payload = parsePayload(text);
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

// Query words are marked in the subject and the target when they matched by words.
export function renderClaim(h, side, query, words, paperHref) {
  const get = (name) => h[`${side}_${name}`];
  const mark = (text) => highlight(text, query, words ? 'keyword' : '');
  const direction = DIRECTIONS[get('direction')] || get('direction') || 'Unknown direction';
  const paper = get('paper_title') || get('paper_name') || get('paper_id') || 'Unknown paper';
  const pmid = get('pmid')
    ? `<a href="https://pubmed.ncbi.nlm.nih.gov/${encodeURIComponent(get('pmid'))}/" target="_blank" rel="noopener noreferrer">PMID ${esc(get('pmid'))}</a>` : '';
  const chunk = get('chunk_seq') != null ? `<span>chunk #${esc(get('chunk_seq'))}</span>` : '';
  const folder = get('source_path') ? `<span class="source-path">Source folder: ${esc(get('source_path'))}</span>` : '';
  const context = get('chunk_text')
    ? `<details><summary>Show source chunk</summary><div class="context">${esc(get('chunk_text'))}</div></details>` : '';
  return `<section class="claim ${get('arguer') === 'cited' ? 'cited' : ''}" data-side="${side}">
    <h3 class="claim-title">Claim ${side.toUpperCase()} <span class="arguer">${esc(arguerLabel(get('arguer')))}</span></h3>
    <p class="claim-text"><strong>${mark(get('subject') || '')}</strong>
      <span class="relation-edge ${esc(get('direction') || '')}">${esc(direction)}</span>
      <strong>${mark(get('target') || '')}</strong></p>
    ${get('participant') ? `<p class="meta">Participant: ${esc(get('participant'))}</p>` : ''}
    ${get('quote') ? `<blockquote class="evidence"><span class="evidence-label">${get('arguer') === 'cited' ? 'Quote (cited by the paper)' : 'Quote from the paper'}</span>${esc(get('quote'))}</blockquote>` : ''}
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

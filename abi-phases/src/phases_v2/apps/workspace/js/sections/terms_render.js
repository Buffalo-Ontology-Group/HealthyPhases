// Rendering for the Terms section: stat tiles, the two overview charts, the
// tables and the statements. Pure functions of the /phases_v2/api/terms
// payloads, so they can be tested without a page.
//
// A cluster's text (its members, its statements) is paper text: it reaches the
// page through esc() only.

import { esc, formatNumber, plural } from '../ui.js';
import { decisionCell, matchesDecision } from './terms_decisions.js';

export const VIEWS = ['overview', 'map', 'clusters', 'relations', 'noise', 'baseline', 'about'];
export const VIEW_TITLES = {
  overview: 'Overview', map: 'Map', clusters: 'Clusters', relations: 'Relations',
  noise: 'Noise', baseline: 'Baseline', about: 'About this run',
};
export const VARIANT_TITLES = { halves: 'Halves', sentences: 'Statements' };
// Papers per cluster, as the run counts them.
export const SPREAD_BINS = ['1', '2', '3-5', '6+'];
// Paper support on the map: the bin a cluster falls in, light to dark.
export const SUPPORT_BINS = [
  { label: '1 paper', max: 1 }, { label: '2 papers', max: 2 }, { label: '3-5 papers', max: 5 },
  { label: '6-20 papers', max: 20 }, { label: '21 or more papers', max: Infinity },
];

export function supportBin(papers) {
  return Math.max(0, SUPPORT_BINS.findIndex((bin) => Number(papers || 0) <= bin.max));
}

export function percent(share, digits = 0) {
  if (share === null || share === undefined || Number.isNaN(Number(share))) return '—';
  return `${(Number(share) * 100).toFixed(digits)}%`;
}

const number = (value) => (value === null || value === undefined ? '—' : formatNumber(value));
const decimal = (value, digits = 2) => (value === null || value === undefined ? '—' : Number(value).toFixed(digits));

export function runLabel(run) {
  const name = run.collection_name || 'Unknown or archived collection';
  const when = run.finished_at || run.started_at;
  const date = when ? new Date(when) : null;
  const day = date && !Number.isNaN(date.getTime()) ? date.toISOString().slice(0, 10) : 'not finished';
  const status = run.status === 'succeeded' ? '' : ` (${run.status})`;
  return `${name} · ${day} · ${run.clusters ?? '—'} clusters${status}`;
}

// A cluster's name in lists: its node, then its handle.
export function clusterName(cluster) {
  if (!cluster) return 'Noise';
  return cluster.handle ? `${cluster.node} · ${cluster.handle}` : cluster.node;
}

export const KIND_TITLES = { domain: 'Domain', methodological: 'Method', measurement: 'Measurement' };

// ---- Overview ----

export function statTiles(run) {
  const counts = run.counts || {};
  const variants = counts.variants || {};
  const halves = variants.halves || {};
  const sentences = variants.sentences || {};
  const tiles = [
    ['Statements', number(counts.statements), `from ${plural(counts.papers ?? 0, 'paper')}`],
    ['Distinct halves', number(counts.halves), `${number(counts.antecedents)} as X, ${number(counts.consequents)} as Y`],
    ['Half clusters', number(halves.clusters), `${percent(halves.clustered_share)} of the halves clustered`],
    ['Statement clusters', sentences.skipped ? '—' : number(sentences.clusters), sentences.skipped ? 'Baseline not made' : `${percent(sentences.clustered_share)} of the statements clustered`],
  ];
  return `<dl class="terms-tiles">${tiles.map(([title, value, note]) => `<div><dt>${esc(title)}</dt><dd>${esc(value)}</dd><small>${esc(note)}</small></div>`).join('')}</dl>`;
}

// Rounded top corners on a bar that stands on the baseline.
function barPath(x, y, width, height, radius = 4) {
  const r = Math.min(radius, width / 2, height);
  if (height <= 0) return '';
  return `M${x},${y + height}V${y + r}Q${x},${y} ${x + r},${y}H${x + width - r}Q${x + width},${y} ${x + width},${y + r}V${y + height}Z`;
}

function niceMax(value) {
  if (value <= 0) return 1;
  const power = 10 ** Math.floor(Math.log10(value));
  const step = [1, 2, 2.5, 5, 10].find((s) => s * power >= value / 4) * power;
  return Math.ceil(value / step) * step;
}

function ticks(max, count = 4) {
  return Array.from({ length: count + 1 }, (_, i) => (max / count) * i);
}

const legend = (series) => `<ul class="viz-legend">${series.map((s, i) => `<li><span class="swatch s${i + 1}"></span>${esc(s.name)}</li>`).join('')}</ul>`;

// Papers per cluster, halves next to statements: how many clusters rest on
// one paper, two, three to five, or six and more.
export function spreadChart(halves = {}, sentences = {}) {
  const series = [{ name: 'Halves', spread: halves.paper_spread }, { name: 'Statements', spread: sentences.paper_spread }]
    .filter((s) => s.spread);
  if (!series.length) return '<p class="empty">This run has no cluster counts.</p>';
  const width = 560;
  const height = 220;
  const left = 40;
  const bottom = 28;
  const top = 18;
  const plot = height - top - bottom;
  const values = series.flatMap((s) => SPREAD_BINS.map((bin) => s.spread[bin] || 0));
  const max = niceMax(Math.max(...values));
  const band = (width - left - 8) / SPREAD_BINS.length;
  const barWidth = Math.min(36, (band - 24 - 2 * (series.length - 1)) / series.length);
  const y = (v) => top + plot - (v / max) * plot;
  const grid = ticks(max).map((t) => `<line class="grid" x1="${left}" x2="${width - 8}" y1="${y(t)}" y2="${y(t)}"/><text class="tick" x="${left - 6}" y="${y(t) + 4}" text-anchor="end">${formatNumber(t)}</text>`).join('');
  const bars = SPREAD_BINS.map((bin, b) => {
    const groupWidth = series.length * barWidth + 2 * (series.length - 1);
    const start = left + b * band + (band - groupWidth) / 2;
    const marks = series.map((s, i) => {
      const value = s.spread[bin] || 0;
      const x = start + i * (barWidth + 2);
      const total = SPREAD_BINS.reduce((sum, key) => sum + (s.spread[key] || 0), 0);
      const tip = `${s.name}: ${plural(value, 'cluster')} with ${bin} ${bin === '1' ? 'paper' : 'papers'} (${percent(total ? value / total : 0)} of ${formatNumber(total)})`;
      return `<g class="viz-mark"><title>${esc(tip)}</title><rect class="hit" x="${x - 1}" y="${top}" width="${barWidth + 2}" height="${plot}"/>`
        + `<path class="bar s${i + 1}" d="${barPath(x, y(value), barWidth, top + plot - y(value))}"/>`
        + `<text class="value" x="${x + barWidth / 2}" y="${y(value) - 4}" text-anchor="middle">${formatNumber(value)}</text></g>`;
    }).join('');
    return `${marks}<text class="tick" x="${left + b * band + band / 2}" y="${height - 8}" text-anchor="middle">${esc(bin)} ${bin === '1' ? 'paper' : 'papers'}</text>`;
  }).join('');
  return `${legend(series)}<svg class="viz" viewBox="0 0 ${width} ${height}" role="img" aria-label="Clusters by the number of papers behind them, halves and statements">${grid}<line class="axis" x1="${left}" x2="${width - 8}" y1="${top + plot}" y2="${top + plot}"/>${bars}</svg>`
    + table(['Papers per cluster', ...series.map((s) => `${s.name} clusters`)], SPREAD_BINS.map((bin) => [bin, ...series.map((s) => formatNumber(s.spread[bin] || 0))]), 'Clusters by papers, as a table');
}

// Cluster sizes, largest first: a long tail of small clusters under a few big ones.
export function sizeChart(halves = [], sentences = []) {
  const series = [{ name: 'Halves', sizes: halves }, { name: 'Statements', sizes: sentences }]
    .map((s) => ({ ...s, sizes: [...s.sizes].sort((a, b) => b - a) }))
    .filter((s) => s.sizes.length);
  if (!series.length) return '<p class="empty">This run has no clusters.</p>';
  const width = 560;
  const height = 220;
  const left = 48;
  const right = 108;
  const bottom = 28;
  const top = 14;
  const plot = height - top - bottom;
  const count = Math.max(...series.map((s) => s.sizes.length));
  const max = niceMax(Math.max(...series.map((s) => s.sizes[0])));
  const x = (rank) => left + ((rank - 1) / Math.max(1, count - 1)) * (width - left - right);
  const y = (v) => top + plot - (v / max) * plot;
  const grid = ticks(max).map((t) => `<line class="grid" x1="${left}" x2="${width - right}" y1="${y(t)}" y2="${y(t)}"/><text class="tick" x="${left - 6}" y="${y(t) + 4}" text-anchor="end">${formatNumber(t)}</text>`).join('');
  const xTicks = [1, Math.round(count / 2), count].map((rank) => `<text class="tick" x="${x(rank)}" y="${height - 8}" text-anchor="middle">${formatNumber(rank)}</text>`).join('');
  // Each line is named at its end; names closer than 13px move apart.
  const ends = series.map((s, i) => ({ i, y: y(s.sizes[s.sizes.length - 1]) + 4 })).sort((a, b) => a.y - b.y);
  for (let k = 1; k < ends.length; k += 1) ends[k].y = Math.max(ends[k].y, ends[k - 1].y + 13);
  const endY = Object.fromEntries(ends.map((e) => [e.i, e.y]));
  const lines = series.map((s, i) => {
    const points = s.sizes.map((size, r) => `${x(r + 1).toFixed(1)},${y(size).toFixed(1)}`).join(' ');
    const last = s.sizes.length;
    return `<polyline class="line s${i + 1}" points="${points}"/><text class="end-label" x="${(width - right + 6).toFixed(1)}" y="${endY[i].toFixed(1)}">${esc(s.name)} (${formatNumber(last)})</text>`;
  }).join('');
  // One hit band per rank, wider than the line, carries the tooltip.
  const step = (width - left - right) / Math.max(1, count - 1);
  const hits = Array.from({ length: count }, (_, r) => {
    const tip = [`Rank ${r + 1}`, ...series.map((s) => (s.sizes[r] === undefined ? '' : `${s.name}: ${plural(s.sizes[r], 'member')}`)).filter(Boolean)].join('\n');
    return `<rect class="hit" x="${(x(r + 1) - step / 2).toFixed(1)}" y="${top}" width="${Math.max(step, 1).toFixed(1)}" height="${plot}"><title>${esc(tip)}</title></rect>`;
  }).join('');
  const rows = Array.from({ length: Math.min(count, 10) }, (_, r) => [String(r + 1), ...series.map((s) => number(s.sizes[r]))]);
  return `${legend(series)}<svg class="viz" viewBox="0 0 ${width} ${height}" role="img" aria-label="Cluster sizes from the largest to the smallest">${grid}<line class="axis" x1="${left}" x2="${width - right}" y1="${top + plot}" y2="${top + plot}"/>${xTicks}${lines}${hits}</svg>`
    + `<p class="hint">Rank of the cluster, from the largest. The size counts members, paraphrases included.</p>`
    + table(['Rank', ...series.map((s) => `${s.name}: members`)], rows, 'The ten largest clusters, as a table');
}

function table(headers, rows, summary) {
  return `<details class="viz-table"><summary>${esc(summary)}</summary><div class="table-wrap"><table><thead><tr>${headers.map((h) => `<th scope="col">${esc(h)}</th>`).join('')}</tr></thead>`
    + `<tbody>${rows.map((row) => `<tr>${row.map((cell) => `<td>${esc(cell)}</td>`).join('')}</tr>`).join('')}</tbody></table></div></details>`;
}

// ---- Clusters table ----

export const SORTS = {
  papers: (c) => c.paper_count, size: (c) => c.size, statements: (c) => c.statement_count,
  stability: (c) => c.stability ?? -1, node: (c) => nodeIndex(c),
};

// The number of a node: 12 for C12 and for L2:12.
function nodeIndex(c) {
  if (c.label !== null && c.label !== undefined) return Number(c.label);
  const tail = String(c.node).split(':').pop().replace(/^\D+/, '');
  return /^\d+$/.test(tail) ? Number(tail) : Number.MAX_SAFE_INTEGER;
}

export function sortClusters(clusters, key = 'papers', descending = true) {
  const value = SORTS[key] || SORTS.papers;
  const sign = descending ? -1 : 1;
  // By number, the tree parents come after the clusters, level by level.
  const level = key === 'node' ? (a, b) => (a.level || 0) - (b.level || 0) : () => 0;
  return [...clusters].sort((a, b) => level(a, b) || sign * (value(a) - value(b)) || String(a.node).localeCompare(String(b.node), undefined, { numeric: true }));
}

// `decisions` maps a node to its decisions (GET /decisions); `decision` keeps
// the clusters that match it (see matchesDecision).
export function filterClusters(clusters, { q = '', kind = '', level = '0', decision = '' } = {}, decisions = {}) {
  const words = q.trim().toLowerCase();
  return clusters.filter((c) => (level === 'all' || String(c.level) === level)
    && (!kind || c.kind === kind)
    && matchesDecision(decisions[c.node], decision)
    && (!words || [c.node, c.handle, ...(c.keywords || []), c.example || ''].join(' ').toLowerCase().includes(words)));
}

// With `decisions` (a node's decisions, as for filterClusters), each row ends
// with its Decision cell.
export function clusterRows(clusters, link, decisions) {
  return clusters.map((c) => `<tr><td><a class="row-link" href="${esc(link(c.node))}">${esc(clusterName(c))}</a>`
    + `${c.example ? `<small>${esc(c.example)}</small>` : ''}</td>`
    + `<td class="num">${formatNumber(c.size)}</td><td class="num">${formatNumber(c.statement_count)}</td><td class="num">${formatNumber(c.paper_count)}</td>`
    + `<td class="nowrap">${esc(KIND_TITLES[c.kind] || c.kind || '—')}</td><td class="num">${esc(percent(c.stability))}</td>`
    + `<td>${c.level === 0 && c.term && c.term !== c.node ? `merged into <a href="${esc(link(c.term))}">${esc(c.term)}</a>` : (c.level > 0 ? `${plural(c.children.length, 'cluster')}` : '—')}</td>`
    + `${decisions ? `<td>${decisionCell(decisions[c.node], link)}</td>` : ''}</tr>`);
}

// ---- Relations ----

export function relationRows(relations, link) {
  return relations.map((r) => `<tr><td class="num">${formatNumber(r.rank)}</td>`
    + `<td><a href="${esc(link(r.source))}">${esc(clusterName(r.source_cluster))}</a></td>`
    + `<td><a href="${esc(link(r.target))}">${esc(clusterName(r.target_cluster))}</a>${r.self_loop ? ' <span class="pill neutral">same cluster</span>' : ''}</td>`
    + `<td class="num">${formatNumber(r.paper_count)}</td><td class="num">${formatNumber(r.statement_count)}</td>`
    + `<td><button type="button" class="small" data-relation="${esc(r.source)}|${esc(r.target)}">Statements</button></td></tr>`);
}

// ---- Statements ----

// One half of a statement: in this cluster (marked), in another (linked), or noise.
function halfHtml(half, link, label) {
  if (!half) return '';
  const where = half.here
    ? '<span class="pill ok">this cluster</span>'
    : (half.cluster ? `<a href="${esc(link(half.cluster))}">${esc(half.cluster)}${half.handle ? ` · ${esc(half.handle)}` : ''}</a>` : '<span class="muted">noise</span>');
  return `<div class="term-half${half.here ? ' here' : ''}"><span class="term-side">${esc(label)}</span> <span class="term-half-text">${esc(half.text)}</span> ${where}</div>`;
}

// `paperHref(statement)` opens the paper at the statement's chunk.
export function statementsHtml(page, { link, paperHref }) {
  if (!page.items.length) return '<p class="empty">No statements here.</p>';
  return `<ol class="term-statements">${page.items.map((s) => `<li>
      <p class="term-statement">${esc(s.text)}</p>
      ${halfHtml(s.antecedent, link, 'If')}${halfHtml(s.consequent, link, 'then')}
      <p class="meta"><a href="${esc(paperHref(s))}">${esc(s.paper_title || 'Untitled paper')}</a> · ${s.chunk_seq === null || s.chunk_seq === undefined ? 'chunk' : `chunk #${esc(s.chunk_seq)}`}</p>
    </li>`).join('')}</ol>`;
}

export function pageLabel(page) {
  if (!page.total) return 'No statements';
  return `Statements ${formatNumber(page.offset + 1)}-${formatNumber(page.offset + page.items.length)} of ${formatNumber(page.total)}`;
}

// ---- Members ----

export function memberRows(members, { link, noise = false } = {}) {
  return members.map((m) => `<tr><td>${esc(m.text)}${noise || !m.cluster || !link ? '' : ` <a class="muted" href="${esc(link(m.cluster))}">${esc(m.cluster)}</a>`}</td>`
    + `<td class="num">${m.as_antecedent === null || m.as_antecedent === undefined ? '—' : `${formatNumber(m.as_antecedent)} / ${formatNumber(m.as_consequent)}`}</td>`
    + `<td class="num">${formatNumber(m.statement_count)}</td><td class="num">${formatNumber(m.paper_count)}</td>`
    + `<td class="num">${m.seeds_clustered ?? '—'}</td>`
    + `<td><button type="button" class="small" data-member="${esc(m.member_id)}">Statements</button></td></tr>`);
}

// ---- Baseline ----

export function baselineRows(halves = {}, sentences = {}) {
  const pair = (s) => (s.stability?.pairs || []).map((p) => decimal(p.ari)).join(', ') || '—';
  const spread = (s) => SPREAD_BINS.map((bin) => formatNumber(s.paper_spread?.[bin] || 0)).join(' / ');
  const rows = [
    ['Points clustered', number(halves.points), number(sentences.points)],
    ['Clusters', number(halves.clusters), number(sentences.clusters)],
    ['Clustered share', percent(halves.clustered_share), percent(sentences.clustered_share)],
    ['Noise', number(halves.noise), number(sentences.noise)],
    ['Cluster size: smallest, median, largest', `${number(halves.size_min)}, ${number(halves.size_median)}, ${number(halves.size_max)}`, `${number(sentences.size_min)}, ${number(sentences.size_median)}, ${number(sentences.size_max)}`],
    ['Clusters with 1 / 2 / 3-5 / 6+ papers', spread(halves), spread(sentences)],
    ['Clustered at every seed', percent(halves.stability?.clustered_in_every_seed), percent(sentences.stability?.clustered_in_every_seed)],
    ['Adjusted Rand index between seeds', pair(halves), pair(sentences)],
  ];
  return rows.map((row) => `<tr><th scope="row">${esc(row[0])}</th><td class="num">${esc(row[1])}</td><td class="num">${esc(row[2])}</td></tr>`);
}

// ---- About this run ----

const PARAMETER_TITLES = {
  min_cluster_size: 'Smallest cluster (min_cluster_size)', umap_dimensions: 'UMAP dimensions', neighbours: 'UMAP neighbours',
  min_dist: 'UMAP min_dist', map_min_dist: 'Map min_dist', seeds: 'Seeds (the first one makes the result)',
  merge_threshold: 'Merge at centroid cosine', tree_cuts: 'Tree cuts (cosine distance)', keywords: 'Keywords per cluster',
  central_members: 'Central members per cluster', kind_share: 'Share for a kind flag', embedding_model: 'Embedding model',
  embedding_dimension: 'Embedding dimensions',
};

export function parameterRows(parameters = {}) {
  return Object.entries(parameters).map(([key, value]) => `<tr><th scope="row">${esc(PARAMETER_TITLES[key] || key)}</th><td><code>${esc(Array.isArray(value) ? value.join(', ') : value)}</code></td></tr>`);
}

export function selectionRows(counts = {}, embedding = {}) {
  const rows = [
    ['Papers in the collection', counts.collection_papers], ['Papers ingested', counts.ingested_papers],
    ['Papers with statements', counts.papers], ['Chunks with statements', counts.chunks],
    ['Statements read', counts.statements], ['Statements not in the “If X, then Y.” form', counts.unparsed],
    ['Distinct halves', counts.halves], ['Halves used as X (antecedent)', counts.antecedents], ['Halves used as Y (consequent)', counts.consequents],
    ['Halves embedded by this run', embedding.embedded], ['Halves embedded again', embedding.embedded_again],
    ['Embedding tokens', embedding.tokens],
  ].filter(([, value]) => value !== undefined && value !== null);
  return rows.map(([title, value]) => `<tr><th scope="row">${esc(title)}</th><td class="num">${esc(formatNumber(value))}</td></tr>`);
}

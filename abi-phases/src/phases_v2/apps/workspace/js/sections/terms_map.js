// The 2-D map of a term clustering run on a canvas: one point per half (or
// statement), coloured by the paper support of its cluster, noise in grey.
//
// About 64,000 points. They are drawn once per view into a second canvas;
// hovering only copies it back and draws the hovered cluster on top. A grid
// over the data finds the point under the pointer without a scan of them all.
// Wheel or +/- zooms, dragging or the arrow keys pan, 0 resets, and a click
// (or Enter on the hovered cluster) opens the cluster.

import { supportBin, SUPPORT_BINS } from './terms_render.js';

const GRID = 160;
const PICK_PX = 7;
const PAD = 16;

// What the map needs from the points: typed columns, the bounds, a grid over
// the data, and the points of each colour and each cluster.
export function indexPoints(points, clusters) {
  const n = points.x.length;
  const xs = Float32Array.from(points.x);
  const ys = Float32Array.from(points.y);
  const labels = Int32Array.from(points.cluster);
  let [minX, maxX, minY, maxY] = [Infinity, -Infinity, Infinity, -Infinity];
  for (let i = 0; i < n; i += 1) {
    if (xs[i] < minX) minX = xs[i];
    if (xs[i] > maxX) maxX = xs[i];
    if (ys[i] < minY) minY = ys[i];
    if (ys[i] > maxY) maxY = ys[i];
  }
  if (!n) [minX, maxX, minY, maxY] = [0, 1, 0, 1];
  const spanX = maxX - minX || 1;
  const spanY = maxY - minY || 1;
  const cellOf = (x, y) => {
    const cx = Math.min(GRID - 1, Math.max(0, Math.floor(((x - minX) / spanX) * GRID)));
    const cy = Math.min(GRID - 1, Math.max(0, Math.floor(((y - minY) / spanY) * GRID)));
    return cy * GRID + cx;
  };
  // Points sorted by cell: `starts[c]` to `starts[c + 1]` in `order`.
  const starts = new Int32Array(GRID * GRID + 1);
  const cells = new Int32Array(n);
  for (let i = 0; i < n; i += 1) { cells[i] = cellOf(xs[i], ys[i]); starts[cells[i] + 1] += 1; }
  for (let c = 0; c < GRID * GRID; c += 1) starts[c + 1] += starts[c];
  const fill = starts.slice(0, GRID * GRID);
  const order = new Int32Array(n);
  for (let i = 0; i < n; i += 1) { order[fill[cells[i]]] = i; fill[cells[i]] += 1; }

  const info = points.nodes.map((node) => clusters[node] || { node, handle: '', size: 0, paper_count: 0 });
  const bins = SUPPORT_BINS.map(() => []);
  const noise = [];
  const members = points.nodes.map(() => []);
  for (let i = 0; i < n; i += 1) {
    const label = labels[i];
    if (label < 0) { noise.push(i); continue; }
    bins[supportBin(info[label].paper_count)].push(i);
    members[label].push(i);
  }
  return {
    n, xs, ys, labels, info, minX, maxX, minY, maxY, spanX, spanY, starts, order, cellOf,
    noise: Int32Array.from(noise), bins: bins.map((b) => Int32Array.from(b)), members: members.map((m) => Int32Array.from(m)),
  };
}

// The nearest point to (x, y) in data units within `radius`, or -1.
export function nearest(index, x, y, radius) {
  const { spanX, spanY, minX, minY } = index;
  const reach = Math.max(1, Math.ceil((radius / Math.min(spanX, spanY)) * GRID));
  const cx = Math.floor(((x - minX) / spanX) * GRID);
  const cy = Math.floor(((y - minY) / spanY) * GRID);
  let best = -1;
  let bestDistance = radius * radius;
  for (let gy = Math.max(0, cy - reach); gy <= Math.min(GRID - 1, cy + reach); gy += 1) {
    for (let gx = Math.max(0, cx - reach); gx <= Math.min(GRID - 1, cx + reach); gx += 1) {
      const cell = gy * GRID + gx;
      for (let k = index.starts[cell]; k < index.starts[cell + 1]; k += 1) {
        const i = index.order[k];
        const dx = index.xs[i] - x;
        const dy = index.ys[i] - y;
        const distance = dx * dx + dy * dy;
        // A clustered point wins over noise at the same distance.
        if (distance < bestDistance || (distance === bestDistance && best >= 0 && index.labels[best] < 0)) {
          best = i;
          bestDistance = distance;
        }
      }
    }
  }
  return best;
}

function colours(element) {
  const style = typeof getComputedStyle === 'function' ? getComputedStyle(element) : null;
  const read = (name, fallback) => (style?.getPropertyValue(name) || '').trim() || fallback;
  return {
    noise: read('--viz-noise', '#c4ccca'),
    bins: SUPPORT_BINS.map((_, i) => read(`--viz-seq-${i + 1}`, ['#84b9f3', '#519ced', '#257de0', '#1b64be', '#0e3d7e'][i])),
    hover: read('--viz-hover', '#f47230'),
    ring: read('--surface', '#ffffff'),
  };
}

// `describe(info)` is the tooltip text of a cluster (null: noise).
export function createMap(canvas, tooltip, { onOpen = () => {}, describe = () => '' } = {}) {
  const context = canvas.getContext?.('2d');
  if (!context) return { setData() {}, reset() {}, zoom() {}, destroy() {}, hovered: () => -1 };
  const base = document.createElement('canvas');
  const baseContext = base.getContext('2d');
  let index = null;
  let view = { k: 1, tx: 0, ty: 0 };
  let hovered = -1;
  let drag = null;
  let size = { width: 0, height: 0, ratio: 1 };

  // Data to screen: fit the bounds, then the zoom and pan of `view`.
  function fit() {
    const width = size.width - 2 * PAD;
    const height = size.height - 2 * PAD;
    const scale = Math.min(width / index.spanX, height / index.spanY);
    const ox = PAD + (width - index.spanX * scale) / 2;
    const oy = PAD + (height - index.spanY * scale) / 2;
    return { scale: scale * view.k, ox: ox * view.k + view.tx, oy: oy * view.k + view.ty };
  }

  const toScreen = (f, i) => [
    f.ox + (index.xs[i] - index.minX) * f.scale,
    // The data's y grows upwards.
    f.oy + (index.maxY - index.ys[i]) * f.scale,
  ];

  function measure() {
    const rect = canvas.getBoundingClientRect();
    const ratio = window.devicePixelRatio || 1;
    size = { width: Math.max(200, rect.width || 800), height: Math.max(200, rect.height || 520), ratio };
    for (const target of [canvas, base]) {
      target.width = Math.round(size.width * ratio);
      target.height = Math.round(size.height * ratio);
    }
  }

  function drawPoints(target, list, colour, dot, f) {
    target.fillStyle = colour;
    for (let k = 0; k < list.length; k += 1) {
      const [x, y] = toScreen(f, list[k]);
      if (x < -dot || y < -dot || x > size.width + dot || y > size.height + dot) continue;
      target.fillRect(x - dot / 2, y - dot / 2, dot, dot);
    }
  }

  function drawBase() {
    if (!index) return;
    const c = colours(canvas);
    const f = fit();
    const dot = Math.min(4, Math.max(1.6, 1.6 * Math.sqrt(view.k)));
    baseContext.setTransform(size.ratio, 0, 0, size.ratio, 0, 0);
    baseContext.clearRect(0, 0, size.width, size.height);
    baseContext.globalAlpha = 0.55;
    drawPoints(baseContext, index.noise, c.noise, dot, f);
    baseContext.globalAlpha = 0.8;
    index.bins.forEach((list, b) => drawPoints(baseContext, list, c.bins[b], dot, f));
    baseContext.globalAlpha = 1;
    paint();
  }

  // The base, then the hovered cluster in the hover colour, ringed by the surface.
  function paint() {
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.clearRect(0, 0, canvas.width, canvas.height);
    context.drawImage(base, 0, 0);
    if (hovered < 0) return;
    const c = colours(canvas);
    const f = fit();
    const dot = Math.min(5, Math.max(2.4, 2.4 * Math.sqrt(view.k)));
    context.setTransform(size.ratio, 0, 0, size.ratio, 0, 0);
    drawPoints(context, index.members[hovered], c.ring, dot + 2, f);
    drawPoints(context, index.members[hovered], c.hover, dot, f);
  }

  function pointAt(event) {
    const rect = canvas.getBoundingClientRect();
    const f = fit();
    const sx = event.clientX - rect.left;
    const sy = event.clientY - rect.top;
    const x = index.minX + (sx - f.ox) / f.scale;
    const y = index.maxY - (sy - f.oy) / f.scale;
    return { sx, sy, point: nearest(index, x, y, PICK_PX / f.scale) };
  }

  function hover(label, at) {
    if (label !== hovered) { hovered = label; paint(); }
    canvas.style.cursor = label >= 0 ? 'pointer' : 'default';
    if (!at) { tooltip.hidden = true; return; }
    tooltip.hidden = false;
    tooltip.textContent = describe(label >= 0 ? index.info[label] : null);
    const left = Math.min(at.sx + 14, size.width - 260);
    tooltip.style.left = `${Math.max(0, left)}px`;
    tooltip.style.top = `${Math.max(0, at.sy + 14)}px`;
  }

  // Wheel and drag events come faster than frames: one redraw per frame.
  let pending = false;
  function schedule() {
    if (typeof requestAnimationFrame !== 'function') { drawBase(); return; }
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { pending = false; drawBase(); });
  }

  function zoom(factor, sx = size.width / 2, sy = size.height / 2) {
    const k = Math.min(40, Math.max(1, view.k * factor));
    const applied = k / view.k;
    view = { k, tx: sx - (sx - view.tx) * applied, ty: sy - (sy - view.ty) * applied };
    if (k === 1) view = { k: 1, tx: 0, ty: 0 };
    schedule();
  }

  const onMove = (event) => {
    if (!index) return;
    if (drag) {
      const dx = event.clientX - drag.x;
      const dy = event.clientY - drag.y;
      if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
      if (drag.moved) {
        view = { ...view, tx: drag.tx + dx, ty: drag.ty + dy };
        schedule();
        return;
      }
    }
    const at = pointAt(event);
    if (at.point < 0) { hover(-1, null); return; }
    hover(index.labels[at.point], at);
  };
  const onDown = (event) => {
    drag = { x: event.clientX, y: event.clientY, tx: view.tx, ty: view.ty, moved: false };
    canvas.setPointerCapture?.(event.pointerId);
  };
  const onUp = (event) => {
    const clicked = drag && !drag.moved;
    drag = null;
    if (!clicked || !index) return;
    const at = pointAt(event);
    if (at.point >= 0 && index.labels[at.point] >= 0) onOpen(index.info[index.labels[at.point]].node);
  };
  const onLeave = () => { if (!drag) hover(-1, null); };
  const onWheel = (event) => {
    if (!index) return;
    event.preventDefault();
    const rect = canvas.getBoundingClientRect();
    zoom(event.deltaY < 0 ? 1.25 : 0.8, event.clientX - rect.left, event.clientY - rect.top);
  };
  const onKey = (event) => {
    if (!index) return;
    const step = 40;
    const moves = { ArrowLeft: [step, 0], ArrowRight: [-step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] };
    if (event.key === '+' || event.key === '=') zoom(1.25);
    else if (event.key === '-') zoom(0.8);
    else if (event.key === '0') reset();
    else if (moves[event.key] && view.k > 1) {
      view = { ...view, tx: view.tx + moves[event.key][0], ty: view.ty + moves[event.key][1] };
      schedule();
    } else if (event.key === 'Enter' && hovered >= 0) onOpen(index.info[hovered].node);
    else return;
    event.preventDefault();
  };

  canvas.addEventListener('pointermove', onMove);
  canvas.addEventListener('pointerdown', onDown);
  canvas.addEventListener('pointerup', onUp);
  canvas.addEventListener('pointerleave', onLeave);
  canvas.addEventListener('wheel', onWheel, { passive: false });
  canvas.addEventListener('keydown', onKey);
  const observer = typeof ResizeObserver === 'function' ? new ResizeObserver(() => { if (index) { measure(); drawBase(); } }) : null;
  observer?.observe(canvas);

  function reset() {
    view = { k: 1, tx: 0, ty: 0 };
    drawBase();
  }

  return {
    setData(points, clusters) {
      index = indexPoints(points, clusters);
      hovered = -1;
      view = { k: 1, tx: 0, ty: 0 };
      measure();
      drawBase();
    },
    // Redraw after the theme or the page size changed.
    redraw() { if (index) { measure(); drawBase(); } },
    reset,
    zoom,
    hovered: () => hovered,
    destroy() { observer?.disconnect(); },
  };
}

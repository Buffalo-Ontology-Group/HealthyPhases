// Shared UI helpers. Every value from the API reaches markup through esc():
// term and model names come from OntoChimp.

export const $ = (id) => document.getElementById(id);

export const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (c) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
}[c]));

export function message(target, text = '', kind = '') {
  const el = typeof target === 'string' ? $(target) : target;
  if (!el) return;
  el.textContent = text;
  el.className = `msg ${kind}`.trim();
}

// A counter that lets a late response see that a newer request replaced it.
export function latest() {
  let version = 0;
  return { next: () => ++version, is: (token) => token === version };
}

// Small SVG chart toolkit (no dependencies). Colours are CSS variables, so charts follow the theme without redraw.
// Conventions (dataviz skill): 2px lines, ≥8px markers with a surface ring, hairline recessive grid, one y-axis,
// legend for ≥2 series plus selective direct labels, crosshair + tooltip on hover.

const NS = 'http://www.w3.org/2000/svg';
export function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) e.setAttribute(k, v);
  parent?.appendChild(e);
  return e;
}

// ---------------------------------------------------------------- method identity
export const METHOD = {
  gt: { label: 'Ground truth', color: 'var(--m-gt)', dash: '' },
  exact: { label: 'Exact translation', color: 'var(--m-gt)', dash: '2 3' },
  none: { label: 'No propagation', color: 'var(--m-neutral)', dash: '1 3' },
  generator: { label: 'Generator output', color: 'var(--m-neutral)', dash: '1 3' },
  nearest: { label: 'Nearest', color: 'var(--m-neutral)', dash: '6 3' },
  ogwm: { label: 'OGWM (DGAF-VSR)', color: 'var(--m-neutral)', dash: '7 2 1 2' },
  bilinear: { label: 'Bilinear', color: 'var(--m-bilinear)', dash: '' },
  bfecc: { label: 'BFECC + limiter', color: 'var(--m-bfecc)', dash: '' },
  bfecc_lin: { label: 'BFECC (linear)', color: 'var(--m-bfecc)', dash: '6 3' },
  maccormack: { label: 'MacCormack + limiter', color: 'var(--m-bfecc)', dash: '6 3' },
  adaptive: { label: 'Adaptive BFECC', color: 'var(--m-bfecc)', dash: '1 3' },
  cubic: { label: 'OpenCV cubic', color: 'var(--m-cubic)', dash: '' },
  bfecc_cubic: { label: 'Cubic BFECC', color: 'var(--m-cubic)', dash: '7 2 1 2' },
  catmull: { label: 'Catmull–Rom', color: 'var(--m-cubic)', dash: '6 3' },
  cubic_mc: { label: 'Moment-corrected cubic', color: 'var(--m-cubic)', dash: '1 3' },
  lanczos: { label: 'Lanczos-4', color: 'var(--m-lanczos)', dash: '' },
  lanczos_lim: { label: 'Lanczos-4 + limiter', color: 'var(--m-lanczos)', dash: '6 3' },
  lanczos_mc: { label: 'Moment-corrected Lanczos-4', color: 'var(--m-lanczos)', dash: '1 3' },
};
export function swatch(key, { color, dash } = {}) {
  const m = METHOD[key] || { color, dash };
  return `<svg class="sw" width="22" height="8" aria-hidden="true" style="flex:none"><line x1="1" y1="4" x2="21" y2="4" style="stroke:${color || m.color};stroke-width:2.4;stroke-linecap:round;stroke-dasharray:${dash ?? m.dash}"/></svg>`;
}
export function legend(container, items) {
  const div = document.createElement('div');
  div.className = 'legend';
  div.innerHTML = items.map((it) => `<span>${swatch(it.key, it)}${it.label ?? METHOD[it.key].label}</span>`).join('');
  container.appendChild(div);
  return div;
}

// ---------------------------------------------------------------- scales and ticks
function linear(d0, d1, r0, r1) {
  const s = (v) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);
  s.invert = (p) => d0 + ((p - r0) / (r1 - r0)) * (d1 - d0);
  s.ticks = (n = 5) => niceTicks(d0, d1, n);
  return s;
}
function log10(d0, d1, r0, r1) {
  const a = Math.log10(d0), b = Math.log10(d1);
  const s = (v) => r0 + ((Math.log10(v) - a) / (b - a)) * (r1 - r0);
  s.invert = (p) => 10 ** (a + ((p - r0) / (r1 - r0)) * (b - a));
  s.ticks = () => {
    const t = [];
    for (let e = Math.floor(a); e <= Math.ceil(b); e++) { const v = 10 ** e; if (v >= d0 * 0.999 && v <= d1 * 1.001) t.push(v); }
    const k = Math.ceil(t.length / 6);
    return k > 1 ? t.filter((v) => Math.round(Math.log10(v)) % k === 0) : t;
  };
  return s;
}
function log2s(d0, d1, r0, r1) {
  const a = Math.log2(d0), b = Math.log2(d1);
  const s = (v) => r0 + ((Math.log2(v) - a) / (b - a)) * (r1 - r0);
  s.invert = (p) => 2 ** (a + ((p - r0) / (r1 - r0)) * (b - a));
  s.ticks = () => { const t = []; for (let e = Math.ceil(a); e <= Math.floor(b); e++) t.push(2 ** e); return t; };
  return s;
}
export function niceTicks(a, b, n = 5) {
  const span = b - a, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const err = step0 / mag, step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag;
  const t = [];
  for (let v = Math.ceil(a / step - 1e-9) * step; v <= b + step * 1e-9; v += step) t.push(Math.abs(v) < step * 1e-9 ? 0 : +v.toPrecision(12));
  return t;
}
export const fmt = (v, d = 2) => {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(1).replace('e', '×10^').replace(/\^\+?(-?\d+)/, (_, e) => supNum(e));
  return v.toFixed(d).replace('-', '−');
};
const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
const supNum = (e) => [...String(e)].map((c) => SUP[c]).join('');
function tickFmt(v, type) {
  if (type === 'log') return Math.abs(Math.log10(v)) >= 3 ? `10${supNum(Math.round(Math.log10(v)))}` : String(+v.toPrecision(3));
  return String(+v.toPrecision(6)).replace('-', '−');
}

// ---------------------------------------------------------------- chart
export function chart(container, opt) {
  const W = opt.width ?? 560, H = opt.height ?? 300;
  const m = { top: 14, right: 16, bottom: 42, left: 54, ...opt.margin };
  const wrap = document.createElement('div');
  wrap.className = 'chart';
  container.appendChild(wrap);
  const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': opt.ariaLabel || opt.title || 'chart' }, wrap);
  if (opt.desc) el('desc', {}, svg).textContent = opt.desc;
  const mk = (ax, r0, r1) => (ax.type === 'log' ? log10 : ax.type === 'log2' ? log2s : linear)(ax.domain[0], ax.domain[1], r0, r1);
  const x = mk(opt.x, m.left, W - m.right), y = mk(opt.y, H - m.bottom, m.top);
  const gGrid = el('g', { class: 'grid' }, svg), gAxis = el('g', { class: 'axis' }, svg);
  const yt = opt.y.ticks ?? y.ticks(opt.y.nticks ?? 5), xt = opt.x.ticks ?? x.ticks(opt.x.nticks ?? 6);
  for (const v of yt) {
    el('line', { x1: m.left, x2: W - m.right, y1: y(v), y2: y(v) }, gGrid);
    const t = el('text', { x: m.left - 7, y: y(v) + 3.5, 'text-anchor': 'end', class: 'tick' }, gAxis);
    t.textContent = opt.y.format ? opt.y.format(v) : tickFmt(v, opt.y.type);
  }
  for (const v of xt) {
    el('line', { x1: x(v), x2: x(v), y1: H - m.bottom, y2: H - m.bottom + 4 }, gAxis);
    const t = el('text', { x: x(v), y: H - m.bottom + 16, 'text-anchor': 'middle', class: 'tick' }, gAxis);
    t.textContent = opt.x.format ? opt.x.format(v) : tickFmt(v, opt.x.type);
  }
  el('line', { x1: m.left, x2: W - m.right, y1: H - m.bottom, y2: H - m.bottom }, gAxis);
  if (opt.x.label) { const t = el('text', { x: (m.left + W - m.right) / 2, y: H - 6, 'text-anchor': 'middle', class: 'axis-label' }, svg); t.textContent = opt.x.label; }
  if (opt.y.label) {
    const t = el('text', { x: -(m.top + H - m.bottom) / 2, y: 12, transform: 'rotate(-90)', 'text-anchor': 'middle', class: 'axis-label' }, svg);
    t.textContent = opt.y.label;
  }
  const clipId = `c${Math.random().toString(36).slice(2, 9)}`;
  const cp = el('clipPath', { id: clipId }, el('defs', {}, svg));
  el('rect', { x: m.left, y: m.top - 6, width: W - m.left - m.right + 6, height: H - m.top - m.bottom + 12 }, cp);
  const data = el('g', { 'clip-path': `url(#${clipId})` }, svg);
  const over = el('g', {}, svg);
  const tip = document.createElement('div'); tip.className = 'tooltip'; wrap.appendChild(tip);

  const api = {
    svg, x, y, W, H, m, data, over, wrap,
    clear() { data.replaceChildren(); over.replaceChildren(); },
    path(pts) {
      let d = '', pen = false;
      for (const [a, b] of pts) {
        if (!Number.isFinite(a) || !Number.isFinite(b) || (opt.y.type === 'log' && b <= 0)) { pen = false; continue; }
        d += `${pen ? 'L' : 'M'}${x(a).toFixed(2)},${y(b).toFixed(2)}`; pen = true;
      }
      return d;
    },
    line(pts, { key, color, dash, width = 2, cls = 'series', opacity } = {}) {
      const s = METHOD[key] || {};
      return el('path', { d: api.path(pts), class: cls, style: `stroke:${color || s.color};stroke-dasharray:${dash ?? s.dash ?? ''};stroke-width:${width}${opacity ? `;opacity:${opacity}` : ''}` }, data);
    },
    area(pts, { color, opacity = 0.1 } = {}) {
      return el('path', { d: `${api.path(pts)}L${x(pts.at(-1)[0])},${y(opt.y.domain[0])}L${x(pts[0][0])},${y(opt.y.domain[0])}Z`, style: `fill:${color};opacity:${opacity};stroke:none` }, data);
    },
    dots(pts, { key, color, r = 4, shape = 'circle', title } = {}) {
      const s = METHOD[key] || {}, g = el('g', {}, data);
      for (const p of pts) {
        if (!Number.isFinite(p[0]) || !Number.isFinite(p[1])) continue;
        const style = `fill:${p[2]?.color || color || s.color}`;
        const node = shape === 'square'
          ? el('rect', { x: x(p[0]) - r, y: y(p[1]) - r, width: 2 * r, height: 2 * r, class: 'dot', style }, g)
          : shape === 'diamond'
            ? el('path', { d: `M${x(p[0])},${y(p[1]) - r * 1.3}l${r * 1.3},${r * 1.3}l${-r * 1.3},${r * 1.3}l${-r * 1.3},${-r * 1.3}Z`, class: 'dot', style }, g)
            : el('circle', { cx: x(p[0]), cy: y(p[1]), r, class: 'dot', style }, g);
        if (p[2]?.title || title) el('title', {}, node).textContent = p[2]?.title || title;
      }
      return g;
    },
    ref(pts, cls = 'ref') { return el('path', { d: api.path(pts), class: cls }, data); },
    vline(v, cls = 'ref') { return el('line', { x1: x(v), x2: x(v), y1: m.top, y2: H - m.bottom, class: cls }, data); },
    hline(v, cls = 'ref') { return el('line', { x1: m.left, x2: W - m.right, y1: y(v), y2: y(v), class: cls }, data); },
    label(px, py, text, { anchor = 'start', cls = 'label', dx = 0, dy = 0 } = {}) {
      const t = el('text', { x: x(px) + dx, y: y(py) + dy, 'text-anchor': anchor, class: cls }, over); t.textContent = text; return t;
    },
    /** crosshair + tooltip; series: [{key,label,color,dash,at:(xv)=>yv}] */
    hover(series, { title = (v) => `x = ${fmt(v)}`, format = (v) => fmt(v, 3), snap, onMove, onLeave } = {}) {
      const g = el('g', { style: 'display:none' }, over);
      const ln = el('line', { class: 'crosshair', y1: m.top, y2: H - m.bottom }, g);
      const dots = series.map((s) => el('circle', { r: 4, class: 'dot', style: `fill:${s.color || METHOD[s.key]?.color}` }, g));
      const hit = el('rect', { x: m.left, y: m.top, width: W - m.left - m.right, height: H - m.top - m.bottom, fill: 'transparent' }, over);
      const move = (ev) => {
        const r = svg.getBoundingClientRect(), sx = ((ev.clientX - r.left) / r.width) * W;
        let xv = x.invert(Math.min(Math.max(sx, m.left), W - m.right));
        if (snap) xv = snap(xv);
        onMove?.(xv);
        g.style.display = '';
        ln.setAttribute('x1', x(xv)); ln.setAttribute('x2', x(xv));
        let rows = '';
        series.forEach((s, i) => {
          const yv = s.at(xv);
          const ok = Number.isFinite(yv) && !(opt.y.type === 'log' && yv <= 0);
          dots[i].style.display = ok ? '' : 'none';
          if (ok) { dots[i].setAttribute('cx', x(xv)); dots[i].setAttribute('cy', y(Math.min(Math.max(yv, Math.min(...opt.y.domain)), Math.max(...opt.y.domain)))); }
          rows += `<div class="tt-row"><span>${swatch(s.key, s)}${s.label ?? METHOD[s.key]?.label}</span><b>${ok ? format(yv, s) : '—'}</b></div>`;
        });
        tip.innerHTML = `<div class="tt-title">${title(xv)}</div>${rows}`;
        tip.classList.add('on');
        const px = (x(xv) / W) * r.width, tw = tip.offsetWidth;
        tip.style.left = `${px + 14 + tw > r.width ? px - tw - 14 : px + 14}px`;
        tip.style.top = `${Math.max(0, ((ev.clientY - r.top) - tip.offsetHeight / 2))}px`;
      };
      hit.addEventListener('pointermove', move);
      hit.addEventListener('pointerleave', () => { g.style.display = 'none'; tip.classList.remove('on'); onLeave?.(); });
      return { hit };
    },
    tooltip: tip,
  };
  return api;
}

/** linear interpolation of tabulated points (sorted by x) */
export function interp(pts, xv) {
  if (!pts.length) return NaN;
  if (xv <= pts[0][0]) return pts[0][1];
  for (let i = 1; i < pts.length; i++) {
    if (xv <= pts[i][0]) {
      const [x0, y0] = pts[i - 1], [x1, y1] = pts[i];
      return y0 + ((xv - x0) / (x1 - x0)) * (y1 - y0);
    }
  }
  return pts.at(-1)[1];
}

export async function loadJSON(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json();
}

/** resolved CSS colour (for canvas) */
export function cssColor(name, el = document.documentElement) {
  return getComputedStyle(el).getPropertyValue(name).trim();
}
export function hexToRgb(h) {
  const s = h.replace('#', '');
  const n = parseInt(s.length === 3 ? s.split('').map((c) => c + c).join('') : s, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
export const reducedMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

/** slider helper: returns {input, output, value()} and wires live output text */
export function slider(parent, { id, label, min, max, step, value, format = (v) => v, hint, onInput }) {
  const wrap = document.createElement('div');
  wrap.className = 'ctl';
  wrap.innerHTML = `<label for="${id}"><span>${label}</span><output for="${id}" id="${id}-out"></output></label>
    <input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${value}">${hint ? `<span class="hint">${hint}</span>` : ''}`;
  parent.appendChild(wrap);
  const input = wrap.querySelector('input'), out = wrap.querySelector('output');
  const upd = () => { out.textContent = format(+input.value); };
  input.addEventListener('input', () => { upd(); onInput?.(+input.value); });
  upd();
  return { input, out, wrap, get value() { return +input.value; }, set(v) { input.value = v; upd(); } };
}
export function seg(parent, { label, options, value, onChange }) {
  const wrap = document.createElement('div');
  wrap.className = 'ctl';
  const id = `seg${Math.random().toString(36).slice(2, 7)}`;
  wrap.innerHTML = `${label ? `<span class="lbl" id="${id}">${label}</span>` : ''}<div class="seg" role="group" ${label ? `aria-labelledby="${id}"` : ''}>${options
    .map(([v, t]) => `<button type="button" data-v="${v}" aria-pressed="${v === value}">${t}</button>`).join('')}</div>`;
  parent.appendChild(wrap);
  const btns = [...wrap.querySelectorAll('button')];
  let cur = value;
  btns.forEach((b) => b.addEventListener('click', () => {
    cur = b.dataset.v; btns.forEach((x) => x.setAttribute('aria-pressed', String(x === b))); onChange?.(cur);
  }));
  return { wrap, get value() { return cur; }, set(v) { cur = v; btns.forEach((x) => x.setAttribute('aria-pressed', String(x.dataset.v === v))); } };
}

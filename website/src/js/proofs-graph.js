// Dependency graph of the Lean development: one column per paper item, nodes = declarations, edges = uses.
import { el, loadJSON } from './plot.js';

const ORDER = ['Lemma 1', 'Proposition 1', 'Proposition 2', 'Proposition 3', 'Eqs. (10)–(12)', 'Proposition 4', 'Theorem 1', 'Eq. (2) (γ estimator)', 'Proposition B.1', 'Proposition B.2', 'Proposition B.3', 'Discussion (stability)'];
const SHORT = { 'Lemma 1': 'Lem 1', 'Proposition 1': 'Prop 1', 'Proposition 2': 'Prop 2', 'Proposition 3': 'Prop 3', 'Eqs. (10)–(12)': 'Eq 10–12', 'Proposition 4': 'Prop 4', 'Theorem 1': 'Thm 1', 'Eq. (2) (γ estimator)': 'Eq 2', 'Proposition B.1': 'Prop B.1', 'Proposition B.2': 'Prop B.2', 'Proposition B.3': 'Prop B.3', 'Discussion (stability)': 'Stability' };
const COL = { 'Transport & Fourier': 'var(--m-bilinear)', 'Recursive response': 'var(--m-bfecc)', 'Temporal statistics': 'var(--m-cubic)', 'Benefit criterion': 'var(--m-lanczos)', 'Limits of control': 'var(--error)', Stability: 'var(--m-neutral)' };

export async function mount(root) {
  const L = await loadJSON(root.dataset.src);
  const decls = L.decls.filter((d) => d.kind !== 'def');
  const names = new Set(decls.map((d) => d.name));
  const cols = ORDER.filter((it) => decls.some((d) => d.item === it));
  const PER = 5, W = 1100, rowH = 17, colW = W / PER, band = (b) => cols.slice(b * PER, (b + 1) * PER);
  const rowsIn = (b) => Math.max(0, ...band(b).map((c) => decls.filter((d) => d.item === c).length));
  const top0 = 34, top1 = top0 + rowsIn(0) * rowH + 46;
  const H = top1 + rowsIn(1) * rowH + 16;
  root.innerHTML = '';
  const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Dependency graph of the Lean theorems, grouped by paper item' }, root);
  const pos = new Map();
  cols.forEach((c, i) => {
    const col = i % PER, top = i < PER ? top0 : top1;
    const t = el('text', { x: col * colW + 6, y: top - 18, class: 'col-label' }, svg); t.textContent = SHORT[c];
    decls.filter((d) => d.item === c).forEach((d, j) => pos.set(d.name, { x: col * colW + 10, y: top + j * rowH, d }));
  });
  const gE = el('g', {}, svg), gN = el('g', {}, svg);
  const edges = [];
  for (const d of decls) for (const dep of d.deps) {
    if (!names.has(dep)) continue;
    const a = pos.get(dep), b = pos.get(d.name);
    const x1 = a.x + 4, y1 = a.y, x2 = b.x - 4, y2 = b.y;
    const mx = (x1 + x2) / 2;
    const p = el('path', { d: `M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2}`, class: 'edge' }, gE);
    edges.push({ from: dep, to: d.name, p });
  }
  const nodes = new Map();
  for (const [name, { x, y, d }] of pos) {
    const g = el('g', { class: 'node', tabindex: 0, role: 'button', 'aria-label': `${name}, ${d.item}` }, gN);
    el('circle', { cx: x, cy: y, r: 4.5, style: `fill:${COL[d.topic] || 'var(--muted)'}` }, g);
    const t = el('text', { x: x + 8, y: y + 3.5 }, g); t.textContent = name.length > 28 ? `${name.slice(0, 27)}…` : name;
    el('title', {}, g).textContent = `${name} (${d.file.split('/').pop()}:${d.line})`;
    g.addEventListener('click', () => window.dispatchEvent(new CustomEvent('theorem-select', { detail: name })));
    g.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); window.dispatchEvent(new CustomEvent('theorem-select', { detail: name })); } });
    nodes.set(name, g);
  }
  const legend = document.createElement('div'); legend.className = 'legend';
  legend.innerHTML = Object.entries(COL).map(([k, c]) => `<span><svg width="10" height="10" aria-hidden="true"><circle cx="5" cy="5" r="4.5" style="fill:${c}"/></svg>${k}</span>`).join('') + `<span class="muted">${edges.length} in-project dependencies</span>`;
  root.appendChild(legend);
  const highlight = (name) => {
    const up = new Set([name]), down = new Set([name]);
    let grow = true;
    while (grow) { grow = false; for (const e of edges) { if (up.has(e.to) && !up.has(e.from)) { up.add(e.from); grow = true; } if (down.has(e.from) && !down.has(e.to)) { down.add(e.to); grow = true; } } }
    for (const e of edges) e.p.classList.toggle('on', (up.has(e.to) && up.has(e.from)) || (down.has(e.from) && down.has(e.to)));
    for (const [n, g] of nodes) g.style.opacity = up.has(n) || down.has(n) ? 1 : 0.35;
  };
  window.addEventListener('theorem-select', (e) => highlight(e.detail));
  const h = decodeURIComponent(location.hash.slice(1));
  highlight(nodes.has(h) ? h : 'small_weight_helps');
}

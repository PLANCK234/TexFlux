// E9 out-of-sample prediction: relative error of the predicted kept incoherent energy (Eq. 16) and temporal error (Eq. 21)
// by temporal-statistics model, for in-sample fit, within-velocity hold-out and cross-velocity transfer. Dots: all 144 cells.
import { chart, loadJSON, seg, fmt } from './plot.js';

const MODELS = [['iid', 'i.i.d.'], ['ar1', 'AR(1)'], ['ar2', 'AR(2)'], ['emp', 'empirical']];
const SPLITS = [['in_sample', 'In-sample fit', 'frames 100–199 → 100–199'], ['out_of_sample', 'Held-out frames', 'fit 100–199 → predict 200–399, same velocity'], ['transfer', 'Cross-velocity transfer', 'statistics from the other velocity']];

export async function mount(root) {
  const main = root.querySelector('.lab-main');
  const d = await loadJSON('data/e9.json');
  main.innerHTML = '';
  const idx = Object.fromEntries(d.columns.map((c, i) => [c, i]));
  let metric = 'err_V';
  const head = document.createElement('div'); main.appendChild(head);
  seg(head, { label: 'Predicted quantity', options: [['err_V', 'Kept incoherent energy (Eq. 16)'], ['err_Etime', 'Temporal error (Eq. 21)']], value: metric, onChange: (v) => { metric = v; draw(); } });
  const grid = document.createElement('div'); grid.className = 'chart-grid'; grid.style.marginTop = '.8rem'; main.appendChild(grid);
  const table = document.createElement('div'); main.appendChild(table);
  const colors = { iid: 'var(--m-neutral)', ar1: 'var(--m-bilinear)', ar2: 'var(--m-bfecc)', emp: 'var(--m-cubic)' };
  function draw() {
    grid.innerHTML = '';
    for (const [split, title, sub] of SPLITS) {
      const b = document.createElement('div'); grid.appendChild(b);
      b.innerHTML = `<p class="chart-title">${title}</p><p class="chart-sub">${sub}</p>`;
      const c = chart(b, { width: 340, height: 230, x: { domain: [1e-4, 10], type: 'log', label: 'relative error (log)' }, y: { domain: [-0.6, 3.6], ticks: [0, 1, 2, 3], format: (v) => MODELS[3 - v]?.[1] ?? '' }, margin: { left: 112, right: 12 } });
      MODELS.forEach(([m], j) => {
        const yv = 3 - j;
        const cells = d.cells.filter((r) => r[idx.split] === split && r[idx.model] === m);
        const rnd = (i) => ((Math.sin(i * 12.9898) * 43758.5453) % 1 + 1) % 1;
        c.dots(cells.map((r, i) => [Math.max(1e-4, r[idx[metric]]), yv + (rnd(i) - 0.5) * 0.5, { color: colors[m], title: `${r[idx.v]} ${r[idx.scheme]} a=${r[idx.a]} band ${r[idx.band]}: ${(100 * r[idx[metric]]).toFixed(1)}%` }]), { r: 2 }).style.opacity = 0.45;
        const s = d.summary[`${split}/${m}`], med = s[`median_${metric}`], p90 = s[`p90_${metric}`];
        c.line([[med, yv], [p90, yv]], { color: 'var(--ink)', width: 1.5 });
        c.dots([[med, yv]], { color: 'var(--ink)', r: 5, title: `median ${(100 * med).toFixed(1)}%` });
        c.label(med, yv, `${(100 * med).toFixed(1)}%`, { dy: -9, anchor: 'middle' });
      });
    }
    const rows = MODELS.map(([m, l]) => (l = m === 'emp' ? 'empirical autocovariance (lags ≤ 30)' : l) && `<tr><td class="l">${l}</td>${SPLITS.map(([sp]) => { const s = d.summary[`${sp}/${m}`]; return `<td>${fmt(100 * s[`median_${metric}`], 1)}% <span class="muted">(p90 ${fmt(100 * s[`p90_${metric}`], 1)}%)</span></td>`; }).join('')}</tr>`).join('');
    table.innerHTML = `<div class="table-wrap"><table class="data"><thead><tr><th class="l" scope="col">Model · median relative error</th>${SPLITS.map(([, t]) => `<th scope="col">${t}</th>`).join('')}</tr></thead>
      <tbody>${rows}</tbody><caption>n = ${d.summary['out_of_sample/ar1'].n} cells per entry (2 velocities × 3 transports × 3 weights × 8 bands). Strong prediction within a
      velocity does not carry over to the other velocity: the generator's temporal statistics depend on the motion. Black dot: median; bar: to the 90th percentile.
      <span class="source">source: texflux/results/longseq/E9_oos.json</span></caption></table></div>`;
  }
  draw();
}

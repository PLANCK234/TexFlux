// Build-time HTML tables generated from public/data (single source of truth; no hand-copied numbers).
import { readFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const DATA = join(dirname(fileURLToPath(import.meta.url)), '..', 'public', 'data');
const load = (f) => JSON.parse(readFileSync(join(DATA, f), 'utf8'));
const minus = (s) => s.replace(/-/g, '−');
const f = (v, d) => minus(v.toFixed(d));
const sgn = (v, d) => (v > 0 ? '+' : '') + f(v, d);
const pexp = (p) => { const e = Math.floor(Math.log10(p)); const m = p / 10 ** e; return `${m.toFixed(1)}×10<sup>${minus(String(e))}</sup>`; };

const CELL = {
  rdg_mild: ['our pipeline', 'mild'], rdg_hard: ['our pipeline', 'hard'], rdg_unseen: ['our pipeline', 'unseen'],
  rrdb_mild: ['fine-tuned Real-ESRGAN', 'mild'], rrdb_hard: ['fine-tuned Real-ESRGAN', 'hard'],
  resrgan_mild: ['official Real-ESRGAN', 'mild'], resrgan_hard: ['official Real-ESRGAN', 'hard'],
};
const HYP = {
  H1: 'LPIPS lower (BFECC vs bilinear)', H2: 'PSNR lower <span class="muted">(predicted cost)</span>',
  H3: 'corr<sub>HF</sub> lower <span class="muted">(predicted cost)</span>', H4: 'LPIPS lower', H5: 'LPIPS lower',
};
const UNIT = { H1: '', H2: ' dB', H3: '', H4: '', H5: '' };

export function val6Table() {
  const s = load('stats.json');
  const rows = s.stats.round6.map((r) => {
    const [gen, lvl] = CELL[r.cell];
    const pass = r.wins >= 37;
    return `<tr><td class="l"><b>${r.hypothesis}</b> ${HYP[r.hypothesis]}</td><td class="l">${gen}</td><td class="l">${lvl}</td>
      <td>${r.wins}/${r.n}</td><td>${pexp(r.p_holm)}</td>
      <td>${r.mean.toFixed(4)}${UNIT[r.hypothesis]} <span class="muted">[${r.ci95[0].toFixed(4)}, ${r.ci95[1].toFixed(4)}]</span></td>
      <td>${r.cohen_dz.toFixed(1)}</td><td class="${pass ? 'good' : 'bad'}">${pass ? 'held' : 'failed'}</td></tr>`;
  }).join('');
  return `<div class="table-wrap"><table class="data" id="tab-val6">
  <thead><tr><th class="l" scope="col">Pre-registered hypothesis</th><th class="l" scope="col">Generator</th><th class="l" scope="col">Degradation</th>
  <th scope="col">Scenes with predicted sign</th><th scope="col">Holm <i>p</i></th><th scope="col">Mean effect [95% CI]</th><th scope="col"><i>d<sub>z</sub></i></th><th scope="col">Verdict</th></tr></thead>
  <tbody>${rows}</tbody>
  <caption>The probe gains LPIPS and loses fidelity in nearly every scene, as predicted. Main validation (pre-registered; 60 REDS
  train scenes never used for training): limited BFECC vs bilinear at equal warp error. Scenes: number with the predicted sign
  (threshold ≥ 37/60 per cell); Holm <i>p</i>: exact one-sided sign test, Holm-corrected over the 13 cells; mean: paired difference
  with bootstrap interval; <i>d<sub>z</sub></i>: mean over the standard deviation of the paired differences. H2 and H3 are predicted
  <em>costs</em>; corr<sub>HF</sub> is the correlation with the ground-truth high band. Paper Table 2.
  <span class="source">source: texflux/results/stats/hypothesis_stats.json (round6) · verdict: texflux/results/val6/val6_verdict.json</span></caption>
  </table></div>`;
}

const METHODS = [['B', 'BFECC + limiter', 'bfecc'], ['MC', 'MacCormack + limiter', 'maccormack'], ['LZ', 'Lanczos-4', 'lanczos'],
  ['LZl', 'Lanczos-4 + limiter', 'lanczos_lim'], ['OGc', 'OGWM (DGAF-VSR)', 'ogwm'], ['BA', 'adaptive BFECC (exploratory)', 'adaptive']];

export function indepTable() {
  const a = load('indep.json').analysis;
  const R = a.rdgcvt_hard.warp_raft, G = a.resrgan_hard.warp_raft;
  const cell = (m, key, d, better) => {
    const v = m[key];
    const cls = (better === 'lower' ? v.mean < 0 : v.mean > 0) ? 'good' : 'bad';
    return `<td data-v="${v.mean}"><span class="${cls}">${sgn(v.mean, d)}</span><span class="wins">(${v.wins})</span></td>`;
  };
  const rows = METHODS.map(([k, label, key]) => `<tr data-method="${key}"><td class="l">${label}</td>
    ${cell(R[k], 'lpips', 4, 'lower')}${cell(R[k], 'dists', 4, 'lower')}${cell(R[k], 'psnr', 3, 'higher')}${cell(R[k], 'e_temporal', 3, 'lower')}${cell(R[k], 'rho4.0', 4, 'higher')}
    ${cell(G[k], 'lpips', 4, 'lower')}${cell(G[k], 'psnr', 3, 'higher')}${cell(G[k], 'e_temporal', 3, 'lower')}</tr>`).join('');
  const th = (t, dir) => `<th scope="col"><button class="sort" type="button">${t} <span class="dir">${dir}</span></button></th>`;
  return `<div class="table-wrap"><table class="data sortable" id="tab-indep">
  <thead><tr><th class="l" scope="col">Transport vs bilinear</th>${th('ΔLPIPS', '↓')}${th('ΔDISTS', '↓')}${th('ΔPSNR', '↑')}${th('ΔE<sub>temp</sub>', '↓')}${th('Δcorr<sub>HF</sub>', '↑')}
  ${th('ΔLPIPS <span class="muted">R-ESRGAN</span>', '↓')}${th('ΔPSNR <span class="muted">R-ESRGAN</span>', '↑')}${th('ΔE<sub>temp</sub> <span class="muted">R-ESRGAN</span>', '↓')}</tr></thead>
  <tbody>${rows}</tbody>
  <caption>Keeping more texture buys perceptual scores and costs truth, also under a flow the filter never sees (post hoc; 20
  main-validation scenes, hard degradation). Mean difference to bilinear at equal warp error measured with RAFT flow on the ground
  truth; in brackets the number of scenes (of ${R.B.lpips.n}) where the transport is better. First five columns: our pipeline; last
  three: official Real-ESRGAN. Green = better than bilinear on that metric, red = worse. PSNR in dB, E<sub>temp</sub> in grey levels
  (0–255), corr<sub>HF</sub>: correlation with the ground-truth high band.
  <span class="source">source: texflux/results/indep/analysis.json (warp_raft frontiers) · paper Table 4 (appendix)</span></caption>
  </table></div>`;
}

export function betaTable() {
  const d = load('beta.json');
  const LO = 3, HI = 9;
  const rows = Object.entries(d.summary).map(([k, v]) => {
    const [gen, lvl] = CELL[k];
    const n = Math.min(...v['scenes_beta_below_-0.5'].slice(LO));
    const p = v.persistence;
    const pct = (x) => `${Math.round(100 * x)}%`;
    return `<tr><td class="l">${gen}</td><td class="l">${lvl}</td><td>${f(1 + v.beta_median[LO], 2)}</td><td>${f(1 + v.beta_median[HI], 2)}</td>
      <td>${n}/${v.n_scenes}</td><td>${pct(v.kappa_median[LO])}</td><td>${pct(p.erased_mid.pi_median)}</td><td>${pct(p.erased_high.pi_median)}</td></tr>`;
  }).join('');
  return `<div class="table-wrap"><table class="data" id="tab-beta">
  <thead><tr><th class="l" scope="col">Generator</th><th class="l" scope="col">Degradation</th><th scope="col">γ at 0.15–0.2</th><th scope="col">γ at 0.45–0.5</th>
  <th scope="col">Scenes with γ &lt; 0.5 in every band ≥ 0.15</th><th scope="col">Energy vs truth (κ)</th><th scope="col">Persistence π, 0.125–0.25</th><th scope="col">Persistence π, 0.25–0.5</th></tr></thead>
  <tbody>${rows}</tbody>
  <caption>Generated fine texture is almost unrelated to the truth, and only part of it persists (post hoc; the 60 main-validation
  scenes; output before the post-hoc filter; no new inference). γ: share of the true texture the output reproduces per radial band
  (cycles/pixel; the 4× input's Nyquist frequency is 0.125; the result file stores β = γ − 1). κ: the output's energy at 0.15–0.2
  relative to the truth's. π: frame-to-frame correlation of the part unrelated to the truth, warped along DIS flow on the ground truth,
  relative to that of the true texture. Our pipeline already contains a recursive filter (a = 0.5) in its fusion
  step, so its rows show texture after one filter; it differs from the other two in generator and input.
  <span class="source">source: texflux/results/indep/beta_real.json · texflux/experiments/compare/beta_real.py · paper Table 1</span></caption>
  </table></div>`;
}

const ITEMS = ['Lemma 1', 'Proposition 1', 'Proposition 2', 'Proposition 3', 'Eqs. (10)–(12)', 'Proposition 4', 'Theorem 1',
  'Eq. (2) (γ estimator)', 'Proposition B.1', 'Proposition B.2', 'Proposition B.3', 'Discussion (stability)'];
const ITEM_NAME = { 'Lemma 1': 'two-tap transports', 'Proposition 1': 'moments and consistency', 'Proposition 2': 'recursive and joint response',
  'Proposition 3': 'incoherent averaging, correlated texture', 'Eqs. (10)–(12)': 'error to the truth, temporal error',
  'Proposition 4': 'local benefit criterion', 'Theorem 1': 'indistinguishable scenes (noiseless and noisy)',
  'Eq. (2) (γ estimator)': 'per-band regression recovers γ', 'Proposition B.1': 'BFECC (appendix)', 'Proposition B.2': 'upsampled-grid warp, OGWM (appendix)', 'Proposition B.3': 'moment correction, kernel norm (appendix)',
  'Discussion (stability)': 'range bound, norm bound, contraction for a < ½' };

export function leanStats() {
  const l = load('lean.json');
  const ax = l.audit ? l.audit.axioms.length : '—';
  return `<div class="stat-row">
    <div><div class="v">${l.counts.theorems}</div><div class="k">theorems and lemmas</div></div>
    <div><div class="v">${l.counts.sorry}</div><div class="k">unproved (<code>sorry</code>/<code>admit</code>)</div></div>
    <div><div class="v">${ax}</div><div class="k">axioms used: ${l.audit ? l.audit.axioms.map((a) => `<code>${a}</code>`).join(' ') : 'audit not supplied'}</div></div>
    <div><div class="v">${l.counts.files}</div><div class="k">files · ${l.counts.definitions} definitions</div></div>
  </div>
  <p class="small muted">Counted from <code>formal/TexFlux/*.lean</code> at commit <code>${l.source.commit.slice(0, 7)}</code>${l.source.formalDirty ? ' (with local changes)' : ''};
  toolchain <code>${l.source.toolchain}</code>. Axioms from <code>${l.audit ? l.audit.command : 'lake env lean Audit.lean'}</code>
  (${l.audit ? `${l.audit.checked} theorems checked` : 'not run'}).</p>`;
}

export function leanMatrix() {
  const l = load('lean.json');
  const th = l.decls.filter((d) => d.kind !== 'def');
  const files = [...new Set(th.map((d) => d.file))];
  const short = (f) => f.split('/').pop().replace('.lean', '');
  const rows = ITEMS.map((it) => {
    const inIt = th.filter((d) => d.item === it);
    return `<tr><td class="l"><b>${it}</b> <span class="muted">${ITEM_NAME[it]}</span></td>${files.map((f) => {
      const n = inIt.filter((d) => d.file === f).length; return `<td class="${n ? 'n' : 'z'}">${n || '·'}</td>`;
    }).join('')}<td class="n">${inIt.length}</td></tr>`;
  }).join('');
  return `<div class="table-wrap"><table class="data matrix" id="tab-trace"><thead><tr><th class="l" scope="col">Paper item</th>${files.map((f) => `<th scope="col">${short(f)}</th>`).join('')}<th scope="col">total</th></tr></thead>
  <tbody>${rows}</tbody><caption>Theorem-to-paper traceability: number of machine-checked declarations per paper item and Lean file. Paper
  numbering follows the current manuscript (texflux/paper/main.tex); some comments inside the Lean files still use older numbers.</caption></table></div>`;
}

export const TABLES = { val6: val6Table, indep: indepTable, beta: betaTable, leanStats, leanMatrix };

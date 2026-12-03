// Lean theorem explorer: search, filter by topic / paper item, statement + source with highlighting, dependencies.
// Selection is shared with the dependency graph via the 'theorem-select' event and the URL hash (#theoremName).
import { loadJSON } from './plot.js';

const KW = new Set(['theorem', 'lemma', 'def', 'noncomputable', 'namespace', 'end', 'open', 'import', 'variable', 'by', 'fun', 'let', 'in', 'have', 'show', 'from', 'calc', 'if', 'then', 'else', 'match', 'with', 'at', 'only', 'where', 'deriving', 'structure', 'instance', 'section']);
const TAC = new Set(['rw', 'simp', 'simp_rw', 'ring', 'ring_nf', 'nlinarith', 'linarith', 'field_simp', 'positivity', 'norm_num', 'exact', 'intro', 'intros', 'obtain', 'constructor', 'refine', 'apply', 'unfold', 'convert', 'filter_upwards', 'rcases', 'induction', 'cases', 'push_cast', 'gcongr', 'calc', 'use', 'specialize', 'exact_mod_cast', 'norm_cast', 'split_ifs', 'congr', 'ext', 'funext', 'linear_combination', 'nth_rewrite', 'rwa', 'simpa', 'omega', 'decide', 'trivial', 'rfl', 'left', 'right', 'by_contra', 'contradiction', 'subst', 'abel', 'tauto', 'aesop', 'bound', 'polyrith', 'mul_pos', 'set', 'change', 'symm', 'trans', 'interval_cases', 'fin_cases', 'continuity', 'measurability', 'fun_prop', 'zify', 'qify', 'lift', 'erw', 'exacts', 'refine\'', 'any_goals', 'all_goals', 'first', 'repeat', 'try', 'by_cases', 'rintro', 'haveI', 'letI', 'clear', 'revert', 'generalize', 'conv', 'gcongr?']);
const TY = new Set(['ℝ', 'ℂ', 'ℕ', 'ℤ', 'Prop', 'Type', 'Type*', 'Set', 'Finset', 'Fintype']);
const esc = (s) => s.replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));

export function highlight(src, name) {
  let out = '', i = 0;
  const n = src.length;
  while (i < n) {
    if (src.startsWith('/-', i)) { const j = src.indexOf('-/', i + 2); const e = j < 0 ? n : j + 2; out += `<span class="cm">${esc(src.slice(i, e))}</span>`; i = e; continue; }
    if (src.startsWith('--', i)) { const j = src.indexOf('\n', i); const e = j < 0 ? n : j; out += `<span class="cm">${esc(src.slice(i, e))}</span>`; i = e; continue; }
    if (src[i] === '"') { const j = src.indexOf('"', i + 1); const e = j < 0 ? n : j + 1; out += esc(src.slice(i, e)); i = e; continue; }
    const m = /^[A-Za-z_Ͱ-Ͽᴀ-ᶿ℀-⅏'][\w.'Ͱ-Ͽ₀-ₜ₀-₉⁰-⁹*]*/u.exec(src.slice(i));
    if (m) {
      const w = m[0];
      out += KW.has(w) ? `<span class="kw">${w}</span>` : TAC.has(w) ? `<span class="tac">${esc(w)}</span>` : TY.has(w) ? `<span class="ty">${esc(w)}</span>` : w === name ? `<span class="nm">${esc(w)}</span>` : esc(w);
      i += w.length; continue;
    }
    const num = /^\d+(\.\d+)?/.exec(src.slice(i));
    if (num) { out += `<span class="num">${num[0]}</span>`; i += num[0].length; continue; }
    out += esc(src[i]); i++;
  }
  return out;
}

/** hypotheses = explicit binders "(h... : ...)" of the statement */
function hypotheses(stmt) {
  const out = [];
  let depth = 0, start = -1;
  for (let i = 0; i < stmt.length; i++) {
    if (stmt[i] === '(') { if (depth === 0) start = i; depth++; }
    if (stmt[i] === ')') { depth--; if (depth === 0 && start >= 0) { const b = stmt.slice(start + 1, i); if (/^\s*h\w*\s*:/.test(b) || /^_h\w*\s*:/.test(b)) out.push(b.replace(/\s+/g, ' ').trim()); start = -1; } }
  }
  return out;
}

export async function mount(root) {
  const L = await loadJSON(root.dataset.src);
  const decls = L.decls, byName = new Map(decls.map((d) => [d.name, d]));
  const usedBy = new Map(decls.map((d) => [d.name, []]));
  for (const d of decls) for (const x of d.deps) usedBy.get(x)?.push(d.name);
  const topics = [...new Set(decls.map((d) => d.topic))];
  const items = [...new Set(decls.filter((d) => d.kind !== 'def').map((d) => d.item))];
  const ORDER = ['Lemma 1', 'Proposition 1', 'Proposition 2', 'Proposition 3', 'Eqs. (10)–(12)', 'Proposition 4', 'Theorem 1', 'Eq. (2) (γ estimator)', 'Proposition B.1', 'Proposition B.2', 'Proposition B.3', 'Discussion (stability)'];
  items.sort((a, b) => ORDER.indexOf(a) - ORDER.indexOf(b));
  const S = { q: '', topic: 'all', item: 'all', defs: false, sel: null };

  root.innerHTML = `<div class="btn-row" style="align-items:end;margin-bottom:.6rem">
      <div class="ctl" style="flex:1 1 16rem"><label for="pf-q">Search names, statements and comments</label><input type="search" id="pf-q" placeholder="e.g. bfecc, minimax, AR(1)"></div>
      <label class="check"><input type="checkbox" id="pf-defs"> include definitions</label></div>
    <div class="chips" role="group" aria-label="Paper item" data-items><button class="chip" type="button" data-v="all" aria-pressed="true">All items</button>${items.map((t) => `<button class="chip" type="button" data-v="${t}" aria-pressed="false">${t}</button>`).join('')}</div>
    <div class="chips" role="group" aria-label="Topic" data-topics><button class="chip" type="button" data-v="all" aria-pressed="true">All topics</button>${topics.map((t) => `<button class="chip" type="button" data-v="${t}" aria-pressed="false">${t}</button>`).join('')}</div>
    <div class="proof-layout" style="margin-top:.8rem"><div class="proof-list"><ul></ul></div><div class="proof-detail" aria-live="polite"></div></div>`;
  const list = root.querySelector('.proof-list ul'), detail = root.querySelector('.proof-detail');
  const chipGroup = (sel, key) => root.querySelector(sel).addEventListener('click', (e) => {
    const b = e.target.closest('.chip'); if (!b) return;
    S[key] = b.dataset.v; root.querySelectorAll(`${sel} .chip`).forEach((x) => x.setAttribute('aria-pressed', String(x === b))); renderList();
  });
  chipGroup('[data-items]', 'item'); chipGroup('[data-topics]', 'topic');
  root.querySelector('#pf-q').addEventListener('input', (e) => { S.q = e.target.value.toLowerCase(); renderList(); });
  root.querySelector('#pf-defs').addEventListener('change', (e) => { S.defs = e.target.checked; renderList(); });

  const visible = () => decls.filter((d) => (S.defs || d.kind !== 'def') && (S.topic === 'all' || d.topic === S.topic) && (S.item === 'all' || d.item === S.item)
    && (!S.q || `${d.name} ${d.statement} ${d.doc} ${d.item}`.toLowerCase().includes(S.q)));
  function renderList() {
    const v = visible();
    list.innerHTML = v.map((d) => `<li><button type="button" data-n="${d.name}" aria-current="${d.name === S.sel}"><span class="nm">${d.name}</span><span class="it">${d.kind} · ${d.item} · ${d.file.split('/').pop()}:${d.line}</span></button></li>`).join('')
      || '<li style="padding:.8rem" class="small muted">No match.</li>';
  }
  list.addEventListener('click', (e) => { const b = e.target.closest('[data-n]'); if (b) select(b.dataset.n, true); });
  function select(name, push) {
    const d = byName.get(name); if (!d) return;
    S.sel = name;
    if (push) history.replaceState(null, '', `#${name}`);
    list.querySelectorAll('[data-n]').forEach((b) => b.setAttribute('aria-current', String(b.dataset.n === name)));
    const hyps = hypotheses(d.statement);
    const link = `${L.source.githubBlob}${d.file}#L${d.line}-L${d.endLine}`;
    const dep = (arr, none) => arr.length ? arr.map((x) => `<button class="chip" type="button" data-go="${x}">${x}</button>`).join('') : `<span class="small muted">${none}</span>`;
    detail.innerHTML = `<p class="kicker">${d.kind} · ${d.topic}</p>
      <h3 style="margin:.1rem 0 .4rem;font-family:var(--mono);font-size:1.15rem;word-break:break-all">${d.name}</h3>
      <p><span class="lean-badge">${d.kind === 'def' ? 'definition' : d.axioms ? `checked · axioms: ${d.axioms.join(', ')}` : 'checked'}</span>
        <span class="tag theory">${d.item}</span> <a class="small" href="${link}" rel="noopener">${d.file}:${d.line} ↗</a></p>
      ${d.doc ? `<p>${esc(d.doc)}</p>` : ''}
      <h4>Statement</h4><pre class="lean">${highlight(d.statement, d.name)}</pre>
      ${hyps.length ? `<h4>Explicit hypotheses</h4><ul class="clean small">${hyps.map((h) => `<li><code>${esc(h)}</code></li>`).join('')}</ul>` : ''}
      <details class="derivation"><summary>Full Lean source (${d.endLine - d.line + 1} lines)</summary><div><pre class="lean">${highlight(d.code, d.name)}</pre></div></details>
      <h4>Uses</h4><div class="chips">${dep(d.deps, 'no other TexFlux declaration (Mathlib only)')}</div>
      <h4>Used by</h4><div class="chips">${dep(usedBy.get(d.name) || [], 'no other declaration: a final result')}</div>
      <p class="small muted" style="margin-top:1rem">Modelling steps assumed outside the formal development: ${L.assumed.map(esc).join(' ')}</p>`;
    detail.querySelectorAll('[data-go]').forEach((b) => b.addEventListener('click', () => select(b.dataset.go, true)));
    window.dispatchEvent(new CustomEvent('theorem-select', { detail: name }));
  }
  window.addEventListener('theorem-select', (e) => { if (e.detail !== S.sel) select(e.detail, true); });
  renderList();
  const fromHash = decodeURIComponent(location.hash.slice(1));
  select(byName.has(fromHash) ? fromHash : 'small_weight_helps', false);
  if (byName.has(fromHash)) root.scrollIntoView({ block: 'start' });
  window.addEventListener('hashchange', () => { const h = decodeURIComponent(location.hash.slice(1)); if (byName.has(h)) select(h, false); });
}

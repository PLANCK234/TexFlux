// Extract theorem metadata from the Lean development in ../formal into public/data/lean.json.
// Parses declarations (theorem / lemma / def), their doc comments, statements, source ranges and in-project
// dependencies (names of other TexFlux declarations used in the body). Paper mapping uses the CURRENT numbering of
// texflux/paper/main.tex (read from main.aux), not the older numbers that appear in some Lean comments.
// If the axiom audit output is supplied (lake env lean Audit.lean > audit.txt), it is parsed and attached.
//
// usage: node scripts/extract_lean.mjs [AUDIT_TXT]
import { readFileSync, writeFileSync, readdirSync, existsSync, mkdirSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO = join(HERE, '..', '..');
const FORMAL = join(REPO, 'formal');
const OUT = join(REPO, 'website', 'public', 'data');
const COMMIT = execFileSync('git', ['rev-parse', 'HEAD'], { cwd: REPO }).toString().trim();
const formalDirty = execFileSync('git', ['status', '--porcelain', 'formal'], { cwd: REPO }).toString().trim();

// file -> topic; paper item per declaration (current numbering, verified against texflux/paper/main.aux)
const TOPIC = {
  'Interp.lean': 'Transport & Fourier', 'Steady.lean': 'Recursive response', 'BFECC.lean': 'Transport & Fourier',
  'OGWM.lean': 'Transport & Fourier', 'Averaging.lean': 'Temporal statistics', 'Benefit.lean': 'Benefit criterion',
  'Limits.lean': 'Limits of control', 'Stability.lean': 'Stability',
};
const ITEM = [
  [/^(twoTap_normSq|exp_neg_mul_I_re|exp_neg_mul_I_im|one_sub_cos_eq|normSq_rel)$/, 'Lemma 1'],
  [/^(cubic_partition_of_unity|cubic_first_moment|zero_order_drift)$/, 'Proposition 1'],
  [/^(cubic_|abs_weighted_sum_le|moment_correction|two_by_two)/, 'Proposition B.3'],
  [/^(resp_|steady_kappa|normSq_one_sub|dispersion_dissipates|joint_response|recursion_difference|rel_re|rel_im|abs_comb|exp_I_sub_one_sub)/, 'Proposition 2'],
  [/^(bfecc_multiplier|one_sub_f|one_add_f|f_|neg_one_le_f|abs_f_|norm_bfecc|arg_bfecc|backward_response_conj|f$)/, 'Proposition B.1'],
  [/^(up_block|ogwm|lamC|lamT|upNearest|sampleLin)/, 'Proposition B.2'],
  [/^(iid_|ar1_|re_one_add_div|correlated_variance|restore_energy_flicker|energy_split|fusion_energy)/, 'Proposition 3'],
  [/^(temporal_error_static_part|temporal_difference_energy|geometric_cross_sum)$/, 'Eqs. (10)–(12)'],
  [/^(mse_split|exact_transport_never_hurts|benefitF|small_weight_|harm_needs_weak_texture|harm_requires_weak_texture|harm_requires_partial_texture|bracket_eq_re_inner|bracket_gamma|gamma_bracket_eq|keptAtt|local_is_not_global)/, 'Proposition 4'],
  [/^(beta_estimator|gamma_estimator)$/, 'Eq. (2) (γ estimator)'],
  [/^(minimax_lower_bound|controller_lower_bound|nullspace_indistinguishable|two_point_pointwise|noisy_two_point|noisy_two_point_identical)$/, 'Theorem 1'],
  [/^(convex_mem|weighted_mem|clamp_|max_principle|norm_recursion|geometric_bound|energy_correction_bound|bfecc_linear_bound|thresholds)/, 'Discussion (stability)'],
];
const itemOf = (name) => (ITEM.find(([re]) => re.test(name)) || [null, 'supporting'])[1];

const declRe = /^(?:@\[[^\]]*\]\s*)?(?:private\s+)?(?:noncomputable\s+)?(theorem|lemma|def|abbrev)\s+([A-Za-z_][\w'.]*)/;

function parseFile(file) {
  const src = readFileSync(join(FORMAL, 'TexFlux', file), 'utf8').replace(/\r\n/g, '\n');
  const lines = src.split('\n');
  const header = (src.match(/^\/-(?!-)([\s\S]*?)-\//) || [null, ''])[1].trim();
  const starts = [];
  lines.forEach((l, i) => { const m = l.match(declRe); if (m) starts.push({ i, kind: m[1], name: m[2] }); });
  const decls = starts.map((s, j) => {
    // doc comment immediately above
    let doc = '', k = s.i - 1;
    if (k >= 0 && lines[k].trim().endsWith('-/')) {
      let e = k; while (k >= 0 && !lines[k].includes('/--')) k--;
      doc = lines.slice(k, e + 1).join('\n').replace(/^\s*\/--\s?/, '').replace(/\s*-\/\s*$/, '').trim();
    }
    // body: until the line before the next declaration's doc/decl, or `end`
    let endLine = j + 1 < starts.length ? starts[j + 1].i - 1 : lines.length - 1;
    while (endLine > s.i && (lines[endLine].trim() === '' || /^end\b/.test(lines[endLine].trim()) ||
      /^\/--/.test(lines[endLine].trim()) || lines[endLine].trim().endsWith('-/') && !lines.slice(s.i, endLine).join('\n').includes('/-'))) {
      if (lines[endLine].trim().endsWith('-/')) { while (endLine > s.i && !lines[endLine].includes('/--')) endLine--; }
      endLine--;
    }
    const code = lines.slice(s.i, endLine + 1).join('\n');
    const stmtEnd = code.search(/:=/);
    const statement = (stmtEnd > 0 ? code.slice(0, stmtEnd) : code).trim();
    return { name: s.name, kind: s.kind === 'abbrev' ? 'def' : s.kind, file: `formal/TexFlux/${file}`, line: s.i + 1,
      endLine: endLine + 1, doc, statement, code, topic: TOPIC[file], item: itemOf(s.name) };
  });
  return { header, decls };
}

const files = readdirSync(join(FORMAL, 'TexFlux')).filter((f) => f.endsWith('.lean')).sort();
const all = [], headers = {};
for (const f of files) { const { header, decls } = parseFile(f); headers[`formal/TexFlux/${f}`] = header; all.push(...decls); }
const names = new Set(all.map((d) => d.name));
for (const d of all) {
  const body = d.code.slice(d.code.indexOf(d.name) + d.name.length);
  d.deps = [...names].filter((n) => n !== d.name && new RegExp(`(?<![\\w.'])${n.replace(/[.']/g, '\\$&')}(?![\\w'])`).test(body));
}

// sorry / admit scan over the sources (not comments-aware on purpose: any occurrence is reported)
const sorryHits = all.filter((d) => /\b(sorry|admit)\b/.test(d.code)).map((d) => d.name);

// optional axiom audit
let audit = null;
const auditPath = process.argv[2];
if (auditPath && existsSync(auditPath)) {
  const txt = readFileSync(auditPath, 'utf8');
  const per = {};
  for (const m of txt.matchAll(/'TexFlux\.([\w']+)' depends on axioms: \[([^\]]*)\]/g)) per[m[1]] = m[2].split(',').map((s) => s.trim());
  for (const m of txt.matchAll(/'TexFlux\.([\w']+)' does not depend on any axioms/g)) per[m[1]] = [];
  const axioms = [...new Set(Object.values(per).flat())].sort();
  const thmNames = all.filter((d) => d.kind !== 'def').map((d) => d.name);
  const matches = thmNames.every((nm) => per[nm]) && Object.keys(per).length === thmNames.length;
  audit = { checked: Object.keys(per).length, axioms, perTheorem: per, command: 'cd formal && lake env lean Audit.lean', matchesSources: matches };
  if (!matches) console.warn('WARNING: axiom audit does not match the current theorem list; re-run lake env lean Audit.lean');
  for (const d of all) if (per[d.name]) d.axioms = per[d.name];
}

const theorems = all.filter((d) => d.kind !== 'def');
const out = {
  source: { dir: 'formal/', commit: COMMIT, formalDirty: Boolean(formalDirty),
    toolchain: readFileSync(join(FORMAL, 'lean-toolchain'), 'utf8').trim(),
    githubBlob: `https://github.com/PLANCK234/stably-wrong/blob/${COMMIT}/` },
  counts: { theorems: theorems.length, definitions: all.length - theorems.length, files: files.length, sorry: sorryHits.length },
  sorryHits, audit, headers,
  assumed: [
    'A translation-invariant operator on a periodic grid is diagonal in the Fourier basis.',
    'The stationary second moments of the processes satisfy the linear recursions used in Proposition 5 and Eq. (21).',
    'OpenCV implements the kernels analysed (checked numerically in E1 and E7b, not formally).',
  ],
  decls: all,
};
mkdirSync(OUT, { recursive: true });
writeFileSync(join(OUT, 'lean.json'), JSON.stringify(out));
console.log(`lean.json: ${theorems.length} theorems/lemmas, ${all.length - theorems.length} defs, ${files.length} files,`,
  `sorry=${sorryHits.length}, audit=${audit ? audit.checked + ' checked, axioms ' + audit.axioms.join(' ') : 'not supplied'}`);
const unmapped = theorems.filter((d) => d.item === 'supporting').map((d) => d.name);
if (unmapped.length) console.log('unmapped (supporting):', unmapped.join(', '));

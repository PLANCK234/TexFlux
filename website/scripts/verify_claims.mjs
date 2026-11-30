// Verify the claim registry (docs/claim_registry.json) against the paper source, the result files and the built site.
// Also copies the registry to dist/data so the site can link to it. usage: node scripts/verify_claims.mjs (after build)
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const WEB = join(dirname(fileURLToPath(import.meta.url)), '..');
const REPO = join(WEB, '..');
const reg = JSON.parse(readFileSync(join(WEB, 'docs', 'claim_registry.json'), 'utf8'));
const paper = readFileSync(join(REPO, 'texflux/paper/main.tex'), 'utf8') + readFileSync(join(REPO, 'texflux/paper/numbers.tex'), 'utf8');
const pages = {};
const site = (p) => (pages[p] ??= readFileSync(join(WEB, 'dist', p), 'utf8').replace(/\s+/g, ' '));
const get = (obj, path) => {
  // dotted path; segments may themselves contain dots/slashes, so try the longest matching key first
  const parts = path.split('.');
  let cur = obj;
  for (let i = 0; i < parts.length;) {
    let found = false;
    for (let j = parts.length; j > i; j--) {
      const k = parts.slice(i, j).join('.');
      if (cur != null && Object.prototype.hasOwnProperty.call(cur, k)) { cur = cur[k]; i = j; found = true; break; }
    }
    if (!found) return undefined;
  }
  return cur;
};
let bad = 0;
for (const c of reg.claims) {
  const errs = [];
  if (!paper.includes(c.paper)) errs.push(`paper text not found: ${c.paper}`);
  if (!c.siteOptional && !site(c.page).includes(c.site)) errs.push(`site text not found in ${c.page}: ${c.site}`);
  if (c.data) {
    const f = join(REPO, c.data.file);
    if (!existsSync(f)) errs.push(`missing ${c.data.file}`);
    else {
      let v = get(JSON.parse(readFileSync(f, 'utf8')), c.data.path);
      if (typeof v !== 'number') errs.push(`no number at ${c.data.path}`);
      else {
        v *= c.data.scale ?? 1;
        if (Math.abs(+v.toFixed(c.digits) - c.value) > 10 ** -c.digits / 2 + 1e-12) errs.push(`data ${v} does not round to ${c.value}`);
      }
    }
  }
  if (errs.length) { bad++; console.log(`FAIL ${c.id}: ${errs.join('; ')}`); } else console.log(`ok   ${c.id}${c.note ? `  (note: ${c.note})` : ''}`);
}
writeFileSync(join(WEB, 'dist', 'data', 'claim_registry.json'), JSON.stringify(reg, null, 1));
console.log(`\n${reg.claims.length - bad}/${reg.claims.length} claims verified`);
process.exit(bad ? 1 : 0);

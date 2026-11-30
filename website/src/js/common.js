// Shared page behaviour: theme switch, mobile nav, scroll-aware table of contents, copy buttons, and lazy mounting of
// interactive modules (<div data-module="name">) when they approach the viewport.

const root = document.documentElement;

// ---------------------------------------------------------------- theme
const themeBtn = document.querySelector('.theme-toggle');
function effectiveTheme() {
  const t = root.dataset.theme;
  if (t === 'light' || t === 'dark') return t;
  return matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}
themeBtn?.addEventListener('click', () => {
  const next = effectiveTheme() === 'dark' ? 'light' : 'dark';
  root.dataset.theme = next;
  try { localStorage.setItem('texflux-theme', next); } catch { /* private mode */ }
  window.dispatchEvent(new CustomEvent('themechange', { detail: next }));
});
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
  if (root.dataset.theme === 'auto') window.dispatchEvent(new CustomEvent('themechange', { detail: effectiveTheme() }));
});

// ---------------------------------------------------------------- mobile nav
const navToggle = document.querySelector('.nav-toggle');
const nav = document.getElementById('site-nav');
navToggle?.addEventListener('click', () => {
  const open = nav.classList.toggle('open');
  navToggle.setAttribute('aria-expanded', String(open));
});

// ---------------------------------------------------------------- toc scroll spy
const tocLinks = [...document.querySelectorAll('.toc a')];
if (tocLinks.length) {
  const targets = tocLinks.map((a) => document.getElementById(a.hash.slice(1))).filter(Boolean);
  const setActive = () => {
    const y = window.scrollY + window.innerHeight * 0.3;
    let cur = targets[0];
    for (const t of targets) if (t.offsetTop <= y) cur = t;
    tocLinks.forEach((a) => a.classList.toggle('active', a.hash === `#${cur?.id}`));
  };
  addEventListener('scroll', setActive, { passive: true });
  setActive();
}

// ---------------------------------------------------------------- floating contents
const tocBox = document.querySelector('.toc');
const tocBtn = tocBox?.querySelector('.toc-toggle');
const setToc = (open) => { tocBox.classList.toggle('open', open); tocBtn.setAttribute('aria-expanded', String(open)); };
tocBtn?.addEventListener('click', (e) => { e.stopPropagation(); setToc(!tocBox.classList.contains('open')); });
tocBox?.addEventListener('click', (e) => { if (e.target.closest('a')) setToc(false); });
document.addEventListener('click', (e) => { if (tocBox && !tocBox.contains(e.target)) setToc(false); });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && tocBox?.classList.contains('open')) { setToc(false); tocBtn.focus(); } });

// ---------------------------------------------------------------- copy buttons
document.addEventListener('click', async (e) => {
  const b = e.target.closest('[data-copy]');
  if (!b) return;
  const src = document.querySelector(b.dataset.copy);
  try {
    await navigator.clipboard.writeText(src.innerText.trim());
    const t = b.textContent; b.textContent = 'Copied'; setTimeout(() => (b.textContent = t), 1400);
  } catch { b.textContent = 'Select and copy'; }
});

// ---------------------------------------------------------------- lazy modules
const mounted = new WeakSet();
async function mount(el) {
  if (mounted.has(el)) return;
  mounted.add(el);
  try {
    const mod = await import(`./${el.dataset.module}.js`);
    await mod.mount(el);
    el.dataset.ready = 'true';
  } catch (err) {
    console.error(err);
    el.dataset.ready = 'error';
    const p = document.createElement('p');
    p.className = 'callout negative';
    p.textContent = `This interactive figure could not be loaded (${err.message}). The text and static figures remain valid.`;
    el.prepend(p);
  }
}
const mods = document.querySelectorAll('[data-module]');
if ('IntersectionObserver' in window) {
  const io = new IntersectionObserver((entries) => {
    for (const en of entries) if (en.isIntersecting) { io.unobserve(en.target); mount(en.target); }
  }, { rootMargin: '600px 0px' });
  mods.forEach((m) => io.observe(m));
} else mods.forEach(mount);

// deep links into lazily mounted content
if (location.hash) {
  const t = document.getElementById(decodeURIComponent(location.hash.slice(1)));
  if (t?.closest('[data-module]')) mount(t.closest('[data-module]'));
  else document.querySelectorAll('[data-module][data-hash-target]').forEach(mount);
}

// ---------------------------------------------------------------- sortable tables (progressive enhancement)
for (const table of document.querySelectorAll('table.sortable')) {
  const ths = [...table.tHead.rows[0].cells];
  ths.forEach((th, col) => {
    const btn = th.querySelector('button.sort');
    if (!btn) return;
    btn.addEventListener('click', () => {
      const dir = th.getAttribute('aria-sort') === 'ascending' ? 'descending' : 'ascending';
      ths.forEach((t) => t.removeAttribute('aria-sort'));
      th.setAttribute('aria-sort', dir);
      const rows = [...table.tBodies[0].rows];
      const val = (r) => { const c = r.cells[col]; const v = c.dataset.v ?? c.textContent; const n = parseFloat(String(v).replace('−', '-')); return Number.isNaN(n) ? String(v) : n; };
      rows.sort((a, b) => { const x = val(a), y = val(b); const s = x < y ? -1 : x > y ? 1 : 0; return dir === 'ascending' ? s : -s; });
      rows.forEach((r) => table.tBodies[0].appendChild(r));
    });
  });
}

// Hero player (paper Fig. 1, animated): scene 120, official Real-ESRGAN, mild degradation. Ground truth, the per-frame generator
// and the generator after the bilinear recursive filter (a = 0.4), played in sync. Under each panel: the crop's centre row over all
// 50 frames (x–t slice, time downwards) with a cursor at the current frame, and two numbers from media.json:
// warp error along ground-truth flow (lower = more stable) and correlation of the high band with the truth (1 = true texture).
import { loadJSON, reducedMotion } from './plot.js';

const LAYERS = [
  { id: 'gt', label: 'Ground truth', note: 'the real scene' },
  { id: 'generator', label: 'Per-frame generator', note: 'sharp, but it flickers' },
  { id: 'filtered', label: '+ recursive filter', note: 'stable, and still wrong' },
];
const FPS = 8;

function loadImage(src) {
  return new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = src; });
}

export async function mount(root) {
  const media = await loadJSON(root.dataset.media);
  const h = media.hero, R = h.size, T = h.frames;
  const frames = await Promise.all(LAYERS.map((l) => Promise.all(
    Array.from({ length: T }, (_, i) => loadImage(`media/hero/${l.id}/${String(i).padStart(2, '0')}.webp`)))));
  const grid = document.createElement('div'); grid.className = 'hero-grid';
  const panels = LAYERS.map((l, k) => {
    const s = h.stats[l.id];
    const fig = document.createElement('figure');
    fig.className = `hero-panel hero-${l.id}`;
    fig.innerHTML = `<div class="hero-head"><b>${l.label}</b><span>${l.note}</span></div>
      <canvas class="hero-frame" width="${R}" height="${R}" aria-label="${l.label}, crop of scene ${h.clip}"></canvas>
      <canvas class="hero-slice" width="${R}" height="${T}" aria-label="${l.label}: x–t slice"></canvas>
      <dl class="hero-stats">
        <div><dt>frame difference</dt><dd>${s.warp_error.toFixed(1)}</dd></div>
        <div><dt>agreement with true texture</dt><dd>${l.id === 'gt' ? '1' : s.corr_hf.toFixed(2)}</dd></div>
      </dl>`;
    grid.appendChild(fig);
    const slice = fig.querySelector('.hero-slice').getContext('2d');
    // the x–t slice: the centre row of every frame, stacked downwards
    const tmp = document.createElement('canvas'); tmp.width = R; tmp.height = R;
    const tg = tmp.getContext('2d', { willReadFrequently: true });
    const rows = frames[k].map((im) => { tg.drawImage(im, 0, 0); return tg.getImageData(0, R >> 1, R, 1); });
    return { fig, frame: fig.querySelector('.hero-frame').getContext('2d'), slice, rows, imgs: frames[k] };
  });
  const fallback = root.querySelector('.hero-fallback');
  if (fallback) fallback.remove();
  root.querySelector('.hero-player').prepend(grid);

  const counter = root.querySelector('[data-frame]'), play = root.querySelector('[data-play]');
  let t = 0, playing = !reducedMotion(), visible = true, timer = null;
  const draw = () => {
    for (const p of panels) {
      p.frame.drawImage(p.imgs[t], 0, 0);
      p.rows.forEach((r, i) => p.slice.putImageData(r, 0, i));
      p.slice.fillStyle = 'rgba(255,255,255,.85)'; p.slice.fillRect(0, t, R, 1);
    }
    counter.textContent = `frame ${String(t + 1).padStart(2, '0')} / ${T}`;
  };
  const loop = () => {
    clearTimeout(timer);
    if (!playing || !visible) return;
    t = (t + 1) % T; draw();
    timer = setTimeout(loop, 1000 / FPS);
  };
  const setPlaying = (v) => { playing = v; play.textContent = v ? 'Pause' : 'Play'; play.setAttribute('aria-pressed', String(v)); loop(); };
  play.addEventListener('click', () => setPlaying(!playing));
  root.querySelector('[data-step]').addEventListener('click', () => { setPlaying(false); t = (t + 1) % T; draw(); });
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; loop(); }).observe(root);
  draw(); setPlaying(playing);
}

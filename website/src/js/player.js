// Frame-accurate multi-layer comparison player. All layers are WebP frame sequences that share one integer frame clock,
// so synchronisation is exact by construction (no <video> drift). Modes: side by side (linked zoom/pan) and wipe.
// Views: frames, high band (σ = 1.5, ×4 — as in the paper's qualitative figure) and an x–t slice through the zoom window.
import { reducedMotion } from './plot.js';

const SIGMA = 1.5;
function gaussKernel(s) {
  const r = Math.ceil(3 * s), k = [];
  let sum = 0;
  for (let i = -r; i <= r; i++) { const v = Math.exp(-(i * i) / (2 * s * s)); k.push(v); sum += v; }
  return k.map((v) => v / sum);
}
const GK = gaussKernel(SIGMA);

function highBand(src) { // ImageData -> ImageData (gray 0.5 + 4·HP/255)
  const { width: w, height: h, data } = src, n = w * h, g = new Float32Array(n), tmp = new Float32Array(n), bl = new Float32Array(n);
  for (let i = 0; i < n; i++) g[i] = 0.299 * data[4 * i] + 0.587 * data[4 * i + 1] + 0.114 * data[4 * i + 2];
  const r = (GK.length - 1) / 2, cl = (v, m) => (v < 0 ? -v : v >= m ? 2 * m - v - 2 : v); // reflect
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let s = 0; for (let k = -r; k <= r; k++) s += GK[k + r] * g[y * w + cl(x + k, w)]; tmp[y * w + x] = s; }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let s = 0; for (let k = -r; k <= r; k++) s += GK[k + r] * tmp[cl(y + k, h) * w + x]; bl[y * w + x] = s; }
  const out = new ImageData(w, h);
  for (let i = 0; i < n; i++) {
    const v = Math.max(0, Math.min(255, 127.5 + 4 * (g[i] - bl[i])));
    out.data[4 * i] = out.data[4 * i + 1] = out.data[4 * i + 2] = v; out.data[4 * i + 3] = 255;
  }
  return out;
}

export function mountPlayer(root, cfg) {
  // cfg: { clips: [{id, label, frames, width, height, base}], layers: [{id, label, color, dash}], defaultLayers, fps, meta(clipId)->html, note }
  const main = root.querySelector('.lab-main');
  main.innerHTML = '';
  const state = {
    clip: cfg.clips[0], frame: 0, playing: false, speed: 1, mode: 'side', view: 'frames', zoom: 1,
    layers: [...cfg.defaultLayers], wipeA: cfg.wipeDefault?.[0] ?? cfg.defaultLayers[0], wipeB: cfg.wipeDefault?.[1] ?? cfg.defaultLayers[1],
    wipeX: 0.5, cx: 0.5, cy: 0.5, cache: new Map(), hbCache: new Map(), loaded: 0,
  };

  // ---------------------------------------------------------------- controls
  const bar = document.createElement('div');
  bar.className = 'btn-row';
  bar.style.marginBottom = '.7rem';
  const mkSeg = (label, opts, cur, on) => {
    const w = document.createElement('div');
    w.className = 'seg'; w.setAttribute('role', 'group'); w.setAttribute('aria-label', label);
    w.innerHTML = opts.map(([v, t]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${t}</button>`).join('');
    w.addEventListener('click', (e) => {
      const b = e.target.closest('button'); if (!b) return;
      w.querySelectorAll('button').forEach((x) => x.setAttribute('aria-pressed', String(x === b))); on(b.dataset.v);
    });
    bar.appendChild(w); return w;
  };
  if (cfg.clips.length > 1) mkSeg('Clip', cfg.clips.map((c) => [c.id, c.label]), state.clip.id, (v) => { state.clip = cfg.clips.find((c) => c.id === v); load(); });
  mkSeg('Mode', [['side', 'Side by side'], ['wipe', 'Wipe']], 'side', (v) => { state.mode = v; layout(); });
  mkSeg('View', [['frames', 'Frames'], ['hb', 'High band ×4'], ['xt', 'x–t slice']], 'frames', (v) => { state.view = v; draw(); });
  mkSeg('Zoom', [['1', '1×'], ['2', '2×'], ['4', '4×']], '1', (v) => { state.zoom = +v; draw(); });
  main.appendChild(bar);

  const layerBar = document.createElement('div');
  layerBar.className = 'btn-row';
  layerBar.style.marginBottom = '.7rem';
  main.appendChild(layerBar);

  const stage = document.createElement('div');
  stage.className = 'studio-stage';
  stage.tabIndex = 0;
  stage.setAttribute('aria-label', 'Comparison viewer. Space: play or pause. Left and right arrows: step one frame.');
  main.appendChild(stage);

  const tbar = document.createElement('div');
  tbar.className = 'transport-bar';
  tbar.innerHTML = `<button class="icon-btn" type="button" data-act="prev" aria-label="Previous frame">◀︎</button>
    <button class="icon-btn" type="button" data-act="play" aria-pressed="false">Play</button>
    <button class="icon-btn" type="button" data-act="next" aria-label="Next frame">▶︎</button>
    <input type="range" min="0" value="0" step="1" aria-label="Frame">
    <span class="frame-no" aria-live="off"></span>
    <label class="small muted" style="display:inline-flex;gap:.4rem;align-items:center">Speed
      <select style="width:auto" aria-label="Playback speed"><option value="0.25">0.25×</option><option value="0.5">0.5×</option><option value="1" selected>1×</option></select></label>
    <button class="icon-btn" type="button" data-act="fs">Fullscreen</button>`;
  main.appendChild(tbar);
  const scrub = tbar.querySelector('input'), fno = tbar.querySelector('.frame-no'), playBtn = tbar.querySelector('[data-act=play]');
  const metaEl = document.createElement('div');
  main.appendChild(metaEl);
  if (cfg.note) { const p = document.createElement('p'); p.className = 'small muted'; p.style.marginTop = '.6rem'; p.innerHTML = cfg.note; main.appendChild(p); }

  // ---------------------------------------------------------------- frames
  const src = (layer, i) => `${state.clip.base}/${layer}/${String(i).padStart(2, '0')}.webp`;
  function getFrame(layer, i) {
    const key = `${state.clip.id}/${layer}/${i}`;
    let e = state.cache.get(key);
    if (!e) {
      const img = new Image(); img.decoding = 'async'; img.src = src(layer, i);
      e = { img, ready: img.decode().then(() => { e.ok = true; }).catch(() => { e.ok = false; }) };
      state.cache.set(key, e);
    }
    return e;
  }
  let loadToken = 0;
  async function load() {
    const token = ++loadToken;
    state.frame = Math.min(state.frame, state.clip.frames - 1);
    scrub.max = state.clip.frames - 1;
    metaEl.innerHTML = cfg.meta ? cfg.meta(state.clip.id) : '';
    layout();
    // current frame first, then the rest (all layers so switching layers is instant)
    const all = cfg.layers.map((l) => l.id);
    await Promise.all(all.map((l) => getFrame(l, state.frame).ready));
    if (token !== loadToken) return;
    draw();
    for (let i = 0; i < state.clip.frames; i++) all.forEach((l) => getFrame(l, i));
  }

  // ---------------------------------------------------------------- layout & drawing
  let cells = [];
  function layout() {
    stage.innerHTML = '';
    cells = [];
    layerBar.innerHTML = state.mode === 'side'
      ? cfg.layers.map((l) => `<label class="check"><input type="checkbox" value="${l.id}" ${state.layers.includes(l.id) ? 'checked' : ''}>
          <svg width="16" height="8" aria-hidden="true"><line x1="1" y1="4" x2="15" y2="4" style="stroke:${l.color};stroke-width:3;stroke-dasharray:${l.dash || ''}"/></svg>${l.label}</label>`).join('')
      : ['A', 'B'].map((s) => `<label class="small" style="display:inline-flex;gap:.4rem;align-items:center">${s === 'A' ? 'Left' : 'Right'}
          <select data-w="${s}" style="width:auto">${cfg.layers.map((l) => `<option value="${l.id}" ${(s === 'A' ? state.wipeA : state.wipeB) === l.id ? 'selected' : ''}>${l.label}</option>`).join('')}</select></label>`).join('');
    const shown = state.mode === 'side' ? cfg.layers.filter((l) => state.layers.includes(l.id)) : [null];
    const grid = document.createElement('div');
    grid.className = 'studio-grid';
    if (state.mode === 'wipe' || shown.length === 1) grid.style.gridTemplateColumns = '1fr';
    for (const l of shown) {
      const cell = document.createElement('div'); cell.className = 'studio-cell';
      const c = document.createElement('canvas');
      cell.appendChild(c);
      const lab = document.createElement('span'); lab.className = 'cell-label';
      cell.appendChild(lab);
      if (state.mode === 'wipe') {
        const lab2 = document.createElement('span'); lab2.className = 'cell-label'; lab2.style.left = 'auto'; lab2.style.right = '8px';
        cell.appendChild(lab2);
        const h = document.createElement('div'); h.className = 'wipe-handle'; cell.appendChild(h);
        cells.push({ layer: null, canvas: c, label: lab, label2: lab2, handle: h });
      } else cells.push({ layer: l, canvas: c, label: lab });
      grid.appendChild(cell);
      attachPointer(c);
    }
    stage.appendChild(grid);
    draw();
  }
  layerBar.addEventListener('change', (e) => {
    const t = e.target;
    if (t.dataset.w) { if (t.dataset.w === 'A') state.wipeA = t.value; else state.wipeB = t.value; draw(); return; }
    state.layers = [...layerBar.querySelectorAll('input:checked')].map((x) => x.value);
    if (!state.layers.length) { t.checked = true; state.layers = [t.value]; }
    layout();
  });

  function roi() {
    const W = state.clip.width, H = state.clip.height, z = state.zoom;
    const w = W / z, h = H / z;
    const x0 = Math.round(Math.min(Math.max(state.cx * W - w / 2, 0), W - w)), y0 = Math.round(Math.min(Math.max(state.cy * H - h / 2, 0), H - h));
    return { x0, y0, w: Math.round(w), h: Math.round(h) };
  }
  function imageData(layer, i) {
    const e = getFrame(layer, i);
    if (!e.ok) return null;
    const key = `${state.clip.id}/${layer}/${i}`;
    if (state.view === 'hb') {
      let hb = state.hbCache.get(key);
      if (!hb) {
        const c = new OffscreenCanvas(state.clip.width, state.clip.height), g = c.getContext('2d', { willReadFrequently: true });
        g.drawImage(e.img, 0, 0);
        hb = highBand(g.getImageData(0, 0, c.width, c.height));
        if (state.hbCache.size > 400) state.hbCache.clear();
        state.hbCache.set(key, hb);
      }
      return hb;
    }
    return null;
  }
  const scratch = document.createElement('canvas');
  function drawLayer(ctx, layer, r, dx, dw) {
    // draws ROI r of the layer's current view into ctx at x in [dx, dx+dw) (canvas pixels), full height
    const H = ctx.canvas.height, sx = r.w / ctx.canvas.width;
    if (state.view === 'xt') {
      // x–t slice: centre row of the ROI over all frames, time downwards
      const row = r.y0 + Math.floor(r.h / 2), T = state.clip.frames;
      scratch.width = r.w; scratch.height = T;
      const g = scratch.getContext('2d', { willReadFrequently: true });
      for (let t = 0; t < T; t++) { const e = getFrame(layer, t); if (e.ok) g.drawImage(e.img, r.x0, row, r.w, 1, 0, t, r.w, 1); }
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(scratch, dx * sx, 0, dw * sx, T, dx, 0, dw, H);
      ctx.strokeStyle = 'rgba(255,255,255,.85)'; ctx.lineWidth = 1;
      const yy = ((state.frame + 0.5) / T) * H; ctx.beginPath(); ctx.moveTo(dx, yy); ctx.lineTo(dx + dw, yy); ctx.stroke();
      return;
    }
    const e = getFrame(layer, state.frame);
    if (!e.ok) { ctx.fillStyle = '#222'; ctx.fillRect(dx, 0, dw, H); return; }
    ctx.imageSmoothingEnabled = state.zoom === 1;
    if (state.view === 'hb') {
      const id = imageData(layer, state.frame);
      scratch.width = id.width; scratch.height = id.height; scratch.getContext('2d').putImageData(id, 0, 0);
      ctx.drawImage(scratch, r.x0 + dx * sx, r.y0, dw * sx, r.h, dx, 0, dw, H);
    } else ctx.drawImage(e.img, r.x0 + dx * sx, r.y0, dw * sx, r.h, dx, 0, dw, H);
  }
  function draw() {
    const r = roi(), T = state.clip.frames;
    for (const c of cells) {
      const cw = Math.round(state.clip.width * (state.view === 'xt' ? 1 : 1)), ch = state.view === 'xt' ? Math.round(state.clip.height * 0.6) : state.clip.height;
      if (c.canvas.width !== cw || c.canvas.height !== ch) { c.canvas.width = cw; c.canvas.height = ch; }
      const ctx = c.canvas.getContext('2d');
      if (state.mode === 'wipe') {
        const split = Math.round(state.wipeX * cw);
        drawLayer(ctx, state.wipeA, r, 0, split);
        drawLayer(ctx, state.wipeB, r, split, cw - split);
        c.handle.style.left = `${state.wipeX * 100}%`;
        const la = cfg.layers.find((l) => l.id === state.wipeA), lb = cfg.layers.find((l) => l.id === state.wipeB);
        c.label.innerHTML = badge(la); c.label2.innerHTML = badge(lb);
      } else {
        drawLayer(ctx, c.layer.id, r, 0, cw);
        c.label.innerHTML = badge(c.layer);
      }
      c.canvas.setAttribute('aria-label', `${state.mode === 'wipe' ? 'wipe comparison' : c.layer.label}, frame ${state.frame + 1} of ${T}, ${state.view}`);
    }
    scrub.value = state.frame;
    fno.textContent = `${String(state.frame + 1).padStart(2, '0')} / ${T}`;
  }
  const badge = (l) => `<svg width="14" height="8" aria-hidden="true"><line x1="1" y1="4" x2="13" y2="4" style="stroke:${l.color === 'var(--m-gt)' ? '#f1f3f6' : l.color};stroke-width:3;stroke-dasharray:${l.dash || ''}"/></svg>${l.label}`;

  // ---------------------------------------------------------------- interaction
  function attachPointer(canvas) {
    let drag = null;
    canvas.addEventListener('pointerdown', (e) => {
      canvas.setPointerCapture(e.pointerId);
      const b = canvas.getBoundingClientRect(), fx = (e.clientX - b.left) / b.width;
      drag = state.mode === 'wipe' && Math.abs(fx - state.wipeX) < 0.06 ? 'wipe' : 'pan';
      drag === 'wipe' ? (state.wipeX = fx) : setCentre(e, b);
      draw();
    });
    canvas.addEventListener('pointermove', (e) => {
      if (!drag) return;
      const b = canvas.getBoundingClientRect();
      if (drag === 'wipe') state.wipeX = Math.min(Math.max((e.clientX - b.left) / b.width, 0), 1); else setCentre(e, b, true);
      draw();
    });
    canvas.addEventListener('pointerup', () => { drag = null; });
  }
  let last = null;
  function setCentre(e, b, moving) {
    if (state.zoom === 1 && state.view !== 'xt') { state.cy = (e.clientY - b.top) / b.height; state.cx = (e.clientX - b.left) / b.width; return; }
    if (!moving) { last = [e.clientX, e.clientY]; return; }
    const dz = state.zoom;
    state.cx -= (e.clientX - last[0]) / b.width / dz; state.cy -= (e.clientY - last[1]) / b.height / dz;
    state.cx = Math.min(Math.max(state.cx, 0), 1); state.cy = Math.min(Math.max(state.cy, 0), 1);
    last = [e.clientX, e.clientY];
  }
  const step = (d) => { state.frame = (state.frame + d + state.clip.frames) % state.clip.frames; draw(); };
  tbar.addEventListener('click', (e) => {
    const a = e.target.closest('[data-act]')?.dataset.act;
    if (a === 'prev') { setPlay(false); step(-1); }
    if (a === 'next') { setPlay(false); step(1); }
    if (a === 'play') setPlay(!state.playing);
    if (a === 'fs') (document.fullscreenElement ? document.exitFullscreen() : root.requestFullscreen?.());
  });
  scrub.addEventListener('input', () => { setPlay(false); state.frame = +scrub.value; draw(); });
  tbar.querySelector('select').addEventListener('change', (e) => { state.speed = +e.target.value; });
  stage.addEventListener('keydown', (e) => {
    if (e.key === ' ') { e.preventDefault(); setPlay(!state.playing); }
    if (e.key === 'ArrowRight') { e.preventDefault(); setPlay(false); step(1); }
    if (e.key === 'ArrowLeft') { e.preventDefault(); setPlay(false); step(-1); }
  });
  let timer = null;
  function tick() {
    clearTimeout(timer);
    if (!state.playing) return;
    const next = (state.frame + 1) % state.clip.frames;
    const need = state.mode === 'wipe' ? [state.wipeA, state.wipeB] : state.layers;
    Promise.all(need.map((l) => getFrame(l, next).ready)).then(() => {
      if (!state.playing) return;
      state.frame = next; draw();
      timer = setTimeout(tick, 1000 / (cfg.fps * state.speed));
    });
  }
  function setPlay(v) { state.playing = v; playBtn.textContent = v ? 'Pause' : 'Play'; playBtn.setAttribute('aria-pressed', String(v)); tick(); }
  new IntersectionObserver(([en]) => { if (!en.isIntersecting && state.playing) setPlay(false); }).observe(root);
  load().then(() => { if (!reducedMotion() && cfg.autoplay) setPlay(true); });
  return state;
}

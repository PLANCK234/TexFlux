// Comparison studio: main-validation clips 120 (typical), 192 (best), 096 (worst), hard degradation, our pipeline, a = 0.8.
import { mountPlayer } from './player.js';
import { loadJSON, fmt } from './plot.js';

const LAYERS = [
  { id: 'gt', label: 'Ground truth', color: 'var(--m-gt)', dash: '' },
  { id: 'generator', label: 'Generator (no propagation)', color: 'var(--m-neutral)', dash: '2 3' },
  { id: 'bilinear', label: 'Bilinear', color: 'var(--m-bilinear)', dash: '' },
  { id: 'bfecc', label: 'BFECC + limiter', color: 'var(--m-bfecc)', dash: '' },
  { id: 'lanczos', label: 'Lanczos-4', color: 'var(--m-lanczos)', dash: '' },
];
const WHY = { typical: 'typical per-scene LPIPS gain of BFECC over bilinear', best: 'largest per-scene LPIPS gain of BFECC over bilinear', worst: 'smallest per-scene LPIPS gain of BFECC over bilinear' };

export async function mount(root) {
  const [media, metrics] = await Promise.all([loadJSON(root.dataset.media), loadJSON('data/studio.json')]);
  const clips = media.studio.map((c) => ({ id: c.clip, label: `${c.label[0].toUpperCase()}${c.label.slice(1)} · ${c.clip}`, frames: c.frames, width: c.width, height: c.height, base: `media/studio/${c.clip}`, kind: c.label }));
  const meta = (id) => {
    const c = clips.find((x) => x.id === id), m = metrics.clips[id];
    const row = (k, l) => (m[k] ? `<tr><td class="l">${l}</td><td>${fmt(m[k].psnr, 2)}</td><td>${fmt(m[k].lpips, 4)}</td><td>${fmt(m[k].warp, 2)}</td></tr>` : `<tr><td class="l">${l}</td><td colspan="3" class="muted">not evaluated for this clip</td></tr>`);
    return `<dl class="clip-meta">
      <div><dt>Scene</dt><dd>REDS train ${id} (main validation, never used for training)</dd></div>
      <div><dt>Why shown</dt><dd>${c.kind}: ${WHY[c.kind]}</dd></div>
      <div><dt>Degradation · generator</dt><dd>hard (synthetic) · our pipeline</dd></div>
      <div><dt>Propagation</dt><dd>Eq. (1), a = 0.8, DIS flow + occlusion check</dd></div></dl>
      <div class="table-wrap"><table class="data"><thead><tr><th class="l" scope="col">This clip, a = 0.8</th><th scope="col">PSNR ↑</th><th scope="col">LPIPS ↓</th><th scope="col">warp error ↓</th></tr></thead>
      <tbody>${row('generator', 'Generator (no propagation)')}${row('bilinear', 'Bilinear')}${row('bfecc', 'BFECC + limiter')}${row('lanczos', 'Lanczos-4')}</tbody>
      <caption>${metrics.note} <span class="source">source: texflux/results/val6/val6_rdg_hard.json, texflux/results/indep/rdgcvt_hard_*.json</span></caption></table></div>`;
  };
  mountPlayer(root, {
    clips, layers: LAYERS, defaultLayers: ['gt', 'generator', 'bilinear', 'bfecc'], wipeDefault: ['bilinear', 'bfecc'], fps: 8, meta,
    note: 'Frames are lossy WebP (quality 88) renderings of the PNG outputs, for presentation only; metrics were computed on the originals.',
  });
}

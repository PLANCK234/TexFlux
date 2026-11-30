// Motivating pipeline: cached 4-panel comparison videos split into their panels (6 fps, 42 frames).
import { mountPlayer } from './player.js';
import { loadJSON } from './plot.js';

const LAYERS = [
  { id: 'input', label: 'Input (bicubic ×4)', color: 'var(--m-neutral)', dash: '2 3' },
  { id: 'star_lora', label: 'STAR + temporal LoRA (C)', color: 'var(--m-lanczos)', dash: '6 3' },
  { id: 'rdgs', label: 'Pipeline + bilinear recursion (a = 0.4)', color: 'var(--m-bilinear)', dash: '' },
  { id: 'gt', label: 'Ground truth', color: 'var(--m-gt)', dash: '' },
];
export async function mount(root) {
  const media = await loadJSON(root.dataset.media);
  const clips = media.story.map((c) => ({ id: c.id, label: `REDS val ${c.id.split('_')[2]}`, frames: c.frames, width: c.width, height: c.height, base: `media/story/${c.id}` }));
  mountPlayer(root, { clips, layers: LAYERS, defaultLayers: ['input', 'star_lora', 'rdgs', 'gt'], wipeDefault: ['rdgs', 'gt'], fps: 6 });
}

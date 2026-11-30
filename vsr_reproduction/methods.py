"""All compared methods behind one interface.

the baselines are imported from baselines/run.py unchanged, so their outputs
are identical to baselines/. EDVR variants use the official checkpoints.

Ablations (inference-time only, no retraining):
* ``edvr_reds_static``: every window is the centre frame repeated, so the
  network receives no temporal information (what multi-frame input buys).
* ``edvr_reds_noalign``: all DCN offsets are forced to zero (masks kept), so
  neighbours are fused without deformable alignment. The network was never
  trained this way; the drop shows how much the trained model relies on
  alignment, not what an EDVR trained without PCD would achieve.
"""
import contextlib
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'baselines'))
import run as part1  # noqa: E402

from edvr_arch import DCNv2Pack, edvr_sequence, edvr_window, generate_frame_indices, load_edvr  # noqa: E402
from tecogan_arch import load_tecogan, tecogan_sequence  # noqa: E402

DESCRIPTIONS = {
    'bicubic': 'baselines: OpenCV bicubic x4',
    'lanczos': 'baselines: OpenCV Lanczos4 x4',
    'temporal': 'baselines: bicubic then [1,2,1]/4 neighbour average, replicated ends, no motion compensation',
    'edsr': 'baselines: EDSR baseline (16 blocks, 64 ch), DIV2K-trained, frame-wise',
    'edvr_reds': 'EDVR-L x4 official REDS model, 5-frame window, reflection_circle ends',
    'edvr_vimeo': 'EDVR-L x4 official Vimeo90K model, 7-frame window, reflection_circle ends',
    'edvr_reds_static': 'Ablation: REDS model fed the centre frame repeated 5 times',
    'edvr_reds_noalign': 'Ablation: REDS model with every DCN offset set to zero at inference',
    'tecogan': 'TecoGAN official checkpoint (PyTorch port of the TF1 graph), recurrent, 5 reversed warm-up frames',
    'tecogan_phase': 'TecoGAN with the BI input resampled by +0.375 LR px (bicubic) to the [::4,::4] sampling phase '
                     'of its BD training data (removes a 1.5 HR-px misalignment)',
}
# baselines extra: unsharp masking, (1+s)*img - s*GaussianBlur(img, sigma=1), exactly as baselines/run.py
# --unsharp. Applied to the temporal average and, as a control, to plain bicubic.
USM_STRENGTHS = {'05': 0.5, '10': 1.0, '20': 2.0}
for _base in ('temporal', 'bicubic'):
    for _code, _s in USM_STRENGTHS.items():
        DESCRIPTIONS[f'{_base}_usm{_code}'] = f'{DESCRIPTIONS[_base]}, then unsharp masking s={_s} (sigma 1)'
METHODS = list(DESCRIPTIONS)


def bd_phase(lr_bgr, shift=0.375):
    """Resample a centred-bicubic (BI) LR frame so pixel i samples HR position 4i, as [::4,::4] (BD) does.

    BI pixel i covers HR 4i..4i+3 (centre 4i+1.5); out(x) = in(x - 0.375) moves content by +0.375 LR px.
    """
    m = np.float32([[1, 0, shift], [0, 1, shift]])
    return cv2.warpAffine(lr_bgr.astype(np.float32), m, (lr_bgr.shape[1], lr_bgr.shape[0]),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def unsharp(image, strength):
    return cv2.addWeighted(image, 1 + strength, cv2.GaussianBlur(image, (0, 0), 1), -strength, 0)


@contextlib.contextmanager
def zero_dcn_offsets(model):
    """Temporarily zero the offset part (first 2/3 channels) of every DCN conv_offset."""
    def hook(_module, _inputs, output):
        n = output.shape[1] // 3
        output = output.clone()
        output[:, :2 * n] = 0
        return output
    handles = [m.conv_offset.register_forward_hook(hook) for m in model.modules() if isinstance(m, DCNv2Pack)]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


class MethodBank:
    def __init__(self, names, device, edsr_checkpoint=None, edvr_reds_checkpoint=None, edvr_vimeo_checkpoint=None,
                 tecogan_weights=None):
        unknown = set(names) - set(METHODS)
        if unknown:
            raise ValueError(f'Unknown methods: {sorted(unknown)}')
        self.names, self.device = list(names), device
        self.weights = np.array([0.25, 0.5, 0.25])
        self.edsr = self.edvr_reds = self.edvr_vimeo = self.tecogan = None
        self.configs = {}
        if 'edsr' in names:
            if not edsr_checkpoint:
                raise ValueError('edsr needs --edsr-checkpoint')
            self.edsr = part1.load_edsr(edsr_checkpoint, 4, device)
        if any(n.startswith('edvr_reds') for n in names):
            if not edvr_reds_checkpoint:
                raise ValueError('edvr_reds* needs --edvr-reds-checkpoint')
            self.edvr_reds, self.configs['edvr_reds'] = load_edvr(edvr_reds_checkpoint, device)
        if 'edvr_vimeo' in names:
            if not edvr_vimeo_checkpoint:
                raise ValueError('edvr_vimeo needs --edvr-vimeo-checkpoint')
            self.edvr_vimeo, self.configs['edvr_vimeo'] = load_edvr(edvr_vimeo_checkpoint, device)
        if any(n.startswith('tecogan') for n in names):
            if not tecogan_weights:
                raise ValueError('tecogan needs --tecogan-weights (npz exported by tecogan_verify_tf.py)')
            self.tecogan = load_tecogan(tecogan_weights, device)

    def sequence(self, name, lr):
        """Generator of SR frames (uint8 BGR), one per frame of the in-memory list ``lr``."""
        if name == 'bicubic':
            return (part1.resize(f, 4, cv2.INTER_CUBIC) for f in lr)
        if name == 'lanczos':
            return (part1.resize(f, 4, cv2.INTER_LANCZOS4) for f in lr)
        if name == 'temporal':
            return part1.temporal((part1.resize(f, 4, cv2.INTER_CUBIC) for f in lr), self.weights)
        if name == 'edsr':
            return (part1.infer_edsr(f, self.edsr, self.device) for f in lr)
        if name == 'edvr_reds':
            return edvr_sequence(self.edvr_reds, lr, self.device)
        if name == 'edvr_vimeo':
            return edvr_sequence(self.edvr_vimeo, lr, self.device)
        if name == 'edvr_reds_static':
            t = self.edvr_reds.num_frame
            return edvr_sequence(self.edvr_reds, lr, self.device, indices_fn=lambda i, n: [i] * t)
        if name == 'edvr_reds_noalign':
            return self._noalign(lr)
        if name == 'tecogan':
            return tecogan_sequence(self.tecogan, lr, self.device)
        if name == 'tecogan_phase':
            return tecogan_sequence(self.tecogan, [bd_phase(f) for f in lr], self.device)
        if '_usm' in name:
            base, code = name.split('_usm')
            strength = USM_STRENGTHS[code]
            return (unsharp(f, strength) for f in self.sequence(base, lr))
        raise ValueError(name)

    def _noalign(self, lr):
        with zero_dcn_offsets(self.edvr_reds):
            yield from edvr_sequence(self.edvr_reds, lr, self.device)

    def center(self, name, lr):
        """SR of the centre frame of an odd-length clip (Vimeo90K-T protocol)."""
        c = len(lr) // 2
        if name in ('bicubic', 'lanczos', 'edsr'):
            return next(self.sequence(name, [lr[c]]))
        if name.startswith('tecogan'):  # recurrent: run the clip in order (official warm-up), keep the centre output
            return list(self.sequence(name, lr))[c]
        if name == 'temporal':
            # Same expression as baselines run.temporal for an interior frame (window c-1, c, c+1).
            window = [part1.resize(lr[i], 4, cv2.INTER_CUBIC) for i in (c - 1, c, c + 1)]
            return np.clip(np.rint(sum(w * f.astype(np.float32) for w, f in zip(self.weights, window))),
                           0, 255).astype(np.uint8)
        if name.startswith('edvr'):
            model = self.edvr_vimeo if name == 'edvr_vimeo' else self.edvr_reds
            idx = [c] * model.num_frame if name == 'edvr_reds_static' else generate_frame_indices(c, len(lr), model.num_frame)
            window = [lr[i] for i in idx]
            if name == 'edvr_reds_noalign':
                with zero_dcn_offsets(model):
                    return edvr_window(model, window, self.device)
            return edvr_window(model, window, self.device)
        raise ValueError(name)

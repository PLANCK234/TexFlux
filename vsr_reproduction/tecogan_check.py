"""Compare the PyTorch TecoGAN port with outputs of the original TF graph (tecogan_verify_tf.py)."""
import argparse
import json

import numpy as np
import torch

from tecogan_arch import load_tecogan, to_rgb_tensor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', required=True)
    p.add_argument('--reference', required=True)
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    ref = np.load(args.reference)
    lr, tf_out = list(ref['lr_bgr']), ref['tf_outputs']
    model = load_tecogan(args.weights, args.device)
    stream = lr[5:0:-1] + lr
    rows, state = [], None
    with torch.inference_mode():
        for i, frame in enumerate(stream):
            out, state = model.step(to_rgb_tensor(frame, args.device), state)
            mine = out[0].permute(1, 2, 0).cpu().numpy()
            diff = np.abs(mine - tf_out[i])
            q_mine = np.clip(mine * 255, 0, 255).astype(np.uint8)
            q_tf = np.clip(tf_out[i] * 255, 0, 255).astype(np.uint8)
            rows.append({'step': i, 'warmup': i < 5, 'max_abs_diff': float(diff.max()), 'mean_abs_diff': float(diff.mean()),
                         'uint8_identical_fraction': float((q_mine == q_tf).mean()),
                         'uint8_max_diff': int(np.abs(q_mine.astype(int) - q_tf).max())})
    print(json.dumps({'device': args.device, 'steps': rows,
                      'worst_max_abs_diff': max(r['max_abs_diff'] for r in rows)}, indent=1))


if __name__ == '__main__':
    main()

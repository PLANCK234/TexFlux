"""E7: empirical order of accuracy of the transports (review item: "second-order amplitude error" is not "second-order scheme").

Fixed physical problem: u0(x, y) = sin(2 pi x) cos(2 pi y) + 0.5 sin(4 pi (x + y)) on the unit torus, translated by the total
displacement D = (3/16, 3/32). Grid N x N (h = 1/N); every step moves the content by the fixed CFL numbers (12/32, 6/32) px
(multiples of cv2.remap's 1/32 grid, so no quantisation error), hence K = N/2 steps for every N. Pure transport (a = 1, no blend),
periodic boundary. Error E(h) = RMS(u_K - u_exact); observed order p = log2(E(h) / E(h/2)).
usage: convergence_order.py OUT_JSON
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'eptp'))
import eptp  # noqa: E402
import transports_more  # noqa: E402

eptp.BORDER = cv2.BORDER_WRAP
transports_more.install()
CFL = (12 / 32, 6 / 32)
SCHEMES = {'bilinear': ('lin', 'plain', False), 'cubic': ('cub', 'plain', False), 'Lanczos-4': ('lz', 'plain', False),
           'BFECC bilinear': ('lin', 'bfecc', False), 'BFECC bilinear + limiter': ('lin', 'bfecc', True),
           'BFECC cubic': ('cub', 'bfecc', False), 'MacCormack + limiter': ('lin', 'maccormack', True),
           'OGWM (centred)': ('lin', 'ogwmc', False)}


def u0(x, y):
    return np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y) + 0.5 * np.sin(4 * np.pi * (x + y))


def run(N, interp, scheme, lim):
    h = 1.0 / N
    x, y = np.meshgrid(np.arange(N) * h, np.arange(N) * h)
    s = u0(x, y).astype(np.float32)
    bw = np.empty((N, N, 2), np.float32); bw[..., 0], bw[..., 1] = -CFL[0], -CFL[1]
    K = N // 2
    for _ in range(K):
        s = eptp.transport(s, bw, -bw, interp, scheme, lim)
    exact = u0(x - K * CFL[0] * h, y - K * CFL[1] * h)
    return float(np.sqrt(np.mean((s.astype(np.float64) - exact) ** 2)))


def main():
    Ns = (32, 64, 128, 256, 512)
    out = {'N': Ns, 'cfl': CFL, 'steps': [n // 2 for n in Ns], 'errors': {}, 'orders': {}}
    for name, (interp, scheme, lim) in SCHEMES.items():
        e = [run(N, interp, scheme, lim) for N in Ns]
        out['errors'][name] = e
        out['orders'][name] = [float(np.log2(e[i] / e[i + 1])) for i in range(len(e) - 1)]
        print(f'{name:28s}', ' '.join(f'{v:.2e}' for v in e), ' orders', ' '.join(f'{p:.2f}' for p in out['orders'][name]), flush=True)
    Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()

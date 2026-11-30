"""Post-hoc companion to E6 P2: the pre-registered E6 run used the hash-locked limiter, whose 3x3 morphology ignores the
periodic wrap at the image border (found in E7, see eptp/transports_more.py). This reruns the limited BFECC schemes (B, BC) on the
same sequences with the boundary-consistent limiter and reports the deviation from the closed form of Prop. 2, per band.
usage: e6_limiter_fix.py SRC_PNG WEIGHTS OUT_JSON"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R))
import steady_state as E  # noqa: E402
sys.path.insert(0, str(R.parents[1] / 'eptp'))
import transports_more  # noqa: E402

transports_more.install()


def main():
    src, wpath, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    T, warm = 400, 100
    assert hashlib.sha256(wpath.read_bytes()).hexdigest() == E.SHA256
    net = E.RRDBNet().eval().cuda()
    net.load_state_dict(torch.load(wpath, map_location='cpu', weights_only=True)['params_ema'], strict=True)
    img = E.cv2.imread(src, E.cv2.IMREAD_COLOR)[200:368, 400:720].astype(np.float32)
    P = np.concatenate([np.concatenate([img, img[:, ::-1]], 1), np.concatenate([img[::-1], img[::-1, ::-1]], 1)], 0)
    shape = P.shape[:2]; B = E.bands(shape)
    fy, fx = np.fft.fftfreq(shape[0])[:, None], np.fft.fftfreq(shape[1])[None]
    res = {}
    for vn, v in E.VELOCITIES.items():
        xs = E.generate(P, v, T, net, 'cuda')
        align = [np.exp(2j * np.pi * (fx * v[0] + fy * v[1]) * t) for t in range(T)]
        acc = E.Acc(shape)
        for t in range(warm, T):
            acc.add(np.fft.fft2(E.luma(xs[t].astype(np.float32))) * align[t])
        Abar = acc.mean()
        bw, fw = E.synth.const_flow(*shape, *v)
        for name, kind in (('B', 'lin'), ('BC', 'cub')):
            H = E.hrel(kind, 'bfecc', v, shape)
            for a in (0.4, 0.6, 0.8):
                Rc = (1 - a) / (1 - a * H)
                accO = E.Acc(shape); s = xs[0].astype(np.float32)
                for t in range(1, T):
                    s = ((1 - a) * xs[t] + a * E.eptp.transport(s, bw, fw, kind, 'bfecc', True)).astype(np.float32)
                    if t >= warm:
                        accO.add(np.fft.fft2(E.luma(s)) * align[t])
                Obar = accO.mean()
                d = []
                for b in B:
                    w2 = np.abs(Abar[b]) ** 2
                    d.append(float(abs((Obar[b] * np.conj(Abar[b])).sum() / w2.sum() - (Rc[b] * w2).sum() / w2.sum())))
                res[f'{vn}_{name}_a{a}'] = d
                print(vn, name, a, 'max absdiff %.4f' % max(d), flush=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

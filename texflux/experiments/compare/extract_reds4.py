"""REDS4 (train clips 000/011/015/020, 100 frames, 1280x720) ground truth from the official train_sharp.zip, plus the x4
MATLAB-bicubic LR (uint8 between passes, as the official REDS train_sharp_bicubic). REDS4 is DGAF-VSR's test set and our dev set.
usage: extract_reds4.py TRAIN_SHARP_ZIP OUT_DIR   -> OUT_DIR/gt/<clip>, OUT_DIR/lr_bicubic/<clip>"""
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'vsr_reproduction'))
from metrics import matlab_imresize  # noqa: E402

zp, out = sys.argv[1], Path(sys.argv[2])
with zipfile.ZipFile(zp) as z:
    names = set(z.namelist())
    for c in ('000', '011', '015', '020'):
        for sub in ('gt', 'lr_bicubic'):
            (out / sub / c).mkdir(parents=True, exist_ok=True)
        for i in range(100):
            n = [m for m in (f'train/train_sharp/{c}/{i:08d}.png', f'train_sharp/{c}/{i:08d}.png') if m in names][0]
            img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
            assert img.shape == (720, 1280, 3)
            cv2.imwrite(str(out / 'gt' / c / f'{i:08d}.png'), img)
            rgb = img[..., ::-1]
            cv2.imwrite(str(out / 'lr_bicubic' / c / f'{i:08d}.png'), np.ascontiguousarray(matlab_imresize(rgb, 0.25, True)[..., ::-1]))
        print(c, flush=True)

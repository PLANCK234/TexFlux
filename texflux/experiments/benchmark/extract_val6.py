"""Validation 6 ground truth from the official REDS train_sharp.zip, without unpacking the whole archive.
Clips: 021, 024, ..., 198 (every third clip from 021; 60 clips; never in our training set 000-019). Frames 0-49.
Crop: centre 640x336 (rows 192-527, cols 320-959).
usage: extract_val6.py TRAIN_SHARP_ZIP OUT_DIR"""
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

CLIPS = [f'{c:03d}' for c in range(21, 199, 3)]
assert len(CLIPS) == 60
zp, out = sys.argv[1], Path(sys.argv[2])
with zipfile.ZipFile(zp) as z:
    names = set(z.namelist())
    for c in CLIPS:
        (out / c).mkdir(parents=True, exist_ok=True)
        for i in range(50):
            cand = [n for n in (f'train/train_sharp/{c}/{i:08d}.png', f'train_sharp/{c}/{i:08d}.png') if n in names]
            assert cand, (c, i)
            img = cv2.imdecode(np.frombuffer(z.read(cand[0]), np.uint8), cv2.IMREAD_COLOR)
            assert img is not None and img.shape == (720, 1280, 3), (c, i)
            cv2.imwrite(str(out / c / f'{i:08d}.png'), img[192:528, 320:960])
        print(c, flush=True)
print(len(CLIPS), 'clips')

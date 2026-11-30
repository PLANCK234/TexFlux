"""Validation 5 ground truth (run on a GPU server): REDS val_sharp, all 30 clips, frames 56-71, top-left 336x640.
usage: python crop_val5.py VAL_SHARP_DIR OUT_DIR"""
import os
import sys

import cv2

D, O = sys.argv[1], sys.argv[2]
for c in sorted(os.listdir(D)):
    os.makedirs(f'{O}/{c}', exist_ok=True)
    for i in range(56, 72):
        img = cv2.imread(f'{D}/{c}/{i:08d}.png')
        assert img is not None and img.shape == (720, 1280, 3), (c, i)
        cv2.imwrite(f'{O}/{c}/{i:08d}.png', img[0:336, 0:640])
print(len(os.listdir(O)), 'clips')

"""Create a tiny moving synthetic HR/LR sequence for a smoke test, not a benchmark."""
from pathlib import Path
import cv2
import numpy as np

root = Path('demo_data')
for name in ('hr', 'lr'):
    (root / name).mkdir(parents=True, exist_ok=True)
for i in range(12):
    yy, xx = np.indices((128, 192))
    frame = np.stack(((xx * 255 // 191), (yy * 255 // 127), ((xx + yy) * 255 // 318)), axis=-1).astype(np.uint8)
    cv2.rectangle(frame, (15 + 4*i, 35), (60 + 4*i, 85), (240, 240, 240), -1)
    cv2.putText(frame, 'SR', (85, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    lr = cv2.resize(frame, (48, 32), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(root / 'hr' / f'{i:04d}.png'), frame)
    cv2.imwrite(str(root / 'lr' / f'{i:04d}.png'), lr)
print('Created demo_data/hr and demo_data/lr (12 synthetic frames each).')

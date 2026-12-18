"""Numbers for thesis Section 7.2 (answers to the review of 11/12).
1. Shadow-trained model on the uniform-light dumps of 04/12 (= stress test at contrast 0): frames lost per digit.
2. Paper (brightest 30 %) and ink (20 darkest pixels) brightness of those dumps (to justify the ranges of camera_sim.render).
3. Size and stroke width of real digits vs MNIST, as the network sees them.
   Ink = input pixels >= 128. Height/width = bounding box of the ink.
   Stroke width = 2 * ink area / boundary length (for a thin stroke the boundary is about twice its length)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.config import CAMERA_RUNS, THRESHOLD, MODEL_SHADOW_TRAINED
from lib.logs import dumped_frames, benchmark_images
from lib.network import predict
from lib.preprocess import preprocess

SHADOW_TRAINED = MODEL_SHADOW_TRAINED

frames = [fr for run in ('daylight', 'ceiling') for fr in dumped_frames(CAMERA_RUNS[run]) if str(fr[0]).isdigit()]
labels = np.array([int(f[0]) for f in frames])
raw = np.stack([f[2] for f in frames]).astype(np.float32)
x = preprocess(raw)
x = np.asarray(x)
if x.max() <= 1.0: x = x * 255
p = predict(np.clip(np.rint(x), 0, 255), SHADOW_TRAINED)
ok = (p.argmax(1) == labels) & (p.max(1) >= THRESHOLD)
print(f'1. uniform-light digit frames: {len(frames)}, recognised {ok.sum()} ({100*ok.mean():.1f} %)')
for d in range(10):
    m = labels == d
    if (~ok[m]).sum(): print(f'   digit {d}: lost {(~ok[m]).sum()} of {m.sum()}')

flat = np.sort(raw.reshape(len(raw), -1), 1); k = int(0.3 * flat.shape[1])
paper = flat[:, -k:].mean(1); ink = flat[:, :20].mean(1)   # ink: the 20 darkest pixels
print(f'2. paper brightness {paper.min():.0f}-{paper.max():.0f} (median {np.median(paper):.0f}); '
      f'ink / paper {np.min(ink/paper):.2f}-{np.max(ink/paper):.2f}')

def shape(imgs):
    out = []
    for im in imgs:
        b = im >= 128
        if not b.any(): continue
        r, c = np.where(b)
        edges = (np.diff(np.pad(b, 1).astype(int), axis=0) != 0).sum() + (np.diff(np.pad(b, 1).astype(int), axis=1) != 0).sum()
        out.append((np.ptp(r) + 1, np.ptp(c) + 1, 2 * b.sum() / edges))
    return np.median(np.array(out), 0)

mn, _ = benchmark_images()
for name, imgs in (('real (04/12 uniform light)', x), ('MNIST (500 benchmark)', mn.astype(np.float32))):
    h, w, s = shape(imgs)
    print(f'3. {name}: height {h:.0f}, width {w:.0f}, stroke {s:.1f} px')

"""Thesis figure fig:preprocsteps (Section 4.4): one real camera frame through the steps of pre-processing mode 1.

Rows: a digit under the ceiling light, and the blank sheet under the shadow (camera tests of 04/12/2026).
Columns: camera luminance -> ink (inverted) -> local background (13x13 mean) -> difference after the minimum
contrast and the 3-px frame -> network input computed in Python (stretch) -> network input recorded on the board.
The intermediate steps are those of lib/preprocess.py; the script checks that they rebuild its output exactly.
Output: ../../thesis/figures (or Training/results/figures if the thesis is not next to this repository)/preprocess_steps.png (or the folder given as first argument).
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.config import REPO, FIGURES
from lib.logs import dumped_frames
from lib import preprocess as P

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else FIGURES
ROWS = [('ceiling', 4, 923, 'Ceiling light,\ndigit 4'), ('shadow', 'blank', 3471, 'Shadow,\nblank sheet')]


def steps(gray):
    """The steps of lib.preprocess.preprocess, kept separately: ink, background, difference, network input."""
    val = (np.float32(255.0) - gray.astype(np.float32)) / np.float32(255.0)
    integ = np.zeros((33, 33), np.float32)
    integ[1:, 1:] = np.cumsum(np.cumsum(val, axis=1, dtype=np.float32), axis=0, dtype=np.float32)
    lo, hi = P._LO, P._HI
    bg = (integ[(hi + 1)[:, None], (hi + 1)[None, :]] - integ[lo[:, None], (hi + 1)[None, :]]
          - integ[(hi + 1)[:, None], lo[None, :]] + integ[lo[:, None], lo[None, :]]) / P._AREA
    d = val - bg
    d[d < P.MIN_CONTRAST] = 0
    b = P.BORDER; d[:b, :] = 0; d[-b:, :] = 0; d[:, :b] = 0; d[:, -b:] = 0
    scale = 0.0 if d.max() < P.FLAT else 1.0 / (P.STRETCH * max(d.max(), 1e-6))
    out = (np.minimum(d * np.float32(scale), np.float32(1.0)) * np.float32(255.0)).astype(np.uint8)
    assert (out == P.preprocess(gray)).all(), 'steps do not rebuild lib.preprocess'
    return val, bg, d, out


plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'savefig.dpi': 400, 'savefig.bbox': 'tight'})
TITLES = ['1. Camera\nluminance', '2. Ink\n(inverted)', '3. Local\nbackground', '4. Ink minus\nbackground',
          '5. Stretched:\nnetwork input', 'Recorded\non the board']
fig, axes = plt.subplots(2, 6, figsize=(6.6, 2.75), gridspec_kw={'wspace': 0.08, 'hspace': 0.08})
for r, (run, label, frame, name) in enumerate(ROWS):
    raw, inp = next((f[2], f[3]) for f in dumped_frames(run) if f[1] == frame and f[0] == label)
    val, bg, d, out = steps(raw)
    top = max(val.max(), bg.max())                       # ink and background on the same scale
    panels = [(raw, 0, 255), (val, 0, top), (bg, 0, top), (d, 0, max(d.max(), 1e-6)), (out, 0, 255), (inp, 0, 255)]
    for c, (img, lo, hi) in enumerate(panels):
        ax = axes[r, c]
        ax.imshow(img, cmap='gray', vmin=lo, vmax=hi, interpolation='nearest')
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color('#BBBBBB' if c < 5 else '#D55E00'); s.set_linewidth(0.6 if c < 5 else 1.2)
        if r == 0:
            ax.set_title(TITLES[c], fontsize=7.5)
    axes[r, 0].set_ylabel(name, fontsize=8)
    print(f'{run} frame {frame}: Python vs board, mean |diff| {np.abs(out.astype(int) - inp).mean():.2f} grey levels')
fig.savefig(OUT / 'preprocess_steps.png'); print('saved', OUT / 'preprocess_steps.png')

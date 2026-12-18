"""Shadow stress test (thesis Section 7.1): how dark must a shadow be before the network sees a digit that is not there?

Steps (one script, run from anywhere: python stress_test.py [--model PATH --tag NAME]):
  Without arguments it tests the baseline model (lib/config.py); with --model it tests another int8 model
  (e.g. ../models/shadow_trained/model_int8.onnx).
  Outputs in ../results/shadow_stress_test/: results_stress_<tag>.csv and stress_curves_<tag>.png (step 1 is skipped: it does not depend on the model).
  1. check that the Python pre-processing reproduces the board (RAW -> Python vs INP of the board);
  2. real frames of the uniform-light camera tests + synthetic shadows (lib/shadows.py)
     -> pre-processing -> int8 network; one row per (set, shape, border width, contrast) in results_stress_<tag>.csv;
  3. the real shadow test through the same pipeline (must agree with the board);
  4. figure stress_curves_<tag>.png and a summary on screen.
"""
import argparse, csv, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib.config import THRESHOLD, MODEL_INT8, RESULTS
OUT = RESULTS / 'shadow_stress_test'
from lib.logs import dumped_frames
from lib.network import predict as _predict
from lib.preprocess import preprocess
from lib import shadows

CONTRASTS = [round(0.05 * i, 2) for i in range(15)]      # 0.00 ... 0.70
WIDTHS = [0, 2, 4]                                         # border ramp in pixels (0 = sharp)
DIGIT_SHAPES_PER_CELL = 20                                 # random shapes per digit frame and (width, contrast)
SEED = 2026
MODEL, TAG = MODEL_INT8, '_baseline'


def predict(images):
    return _predict(images, model=MODEL)


def step1_check_port():
    pairs = [f for run in ('daylight', 'ceiling', 'shadow') for f in dumped_frames(run)]
    raw = np.stack([f[2] for f in pairs]); board = np.stack([f[3] for f in pairs])
    py = preprocess(raw)
    pb, pp = predict(board), predict(py)
    mad = np.abs(py.astype(int) - board.astype(int)).mean(axis=(1, 2))
    print(f'[1] pre-processing check on {len(pairs)} frames: mean |diff| median {np.median(mad):.3f}/255; '
          f'same digit {(pb.argmax(1) == pp.argmax(1)).sum()}/{len(pairs)}, '
          f'same threshold decision {((pb.max(1) >= THRESHOLD) == (pp.max(1) >= THRESHOLD)).sum()}/{len(pairs)}')


def step2_stress():
    base = dumped_frames('daylight') + dumped_frames('ceiling')
    blanks = [f[2] for f in base if f[0] == 'blank']
    digits = [(f[0], f[2]) for f in base if f[0] != 'blank']
    shapes = shadows.shapes()
    masks = {(i, w): shadows.mask(s, w) for i, s in enumerate(shapes) for w in WIDTHS}
    rng = np.random.default_rng(SEED)
    rows = []
    for set_ in ('blank', 'digit'):
        for w in WIDTHS:
            for c in CONTRASTS:
                imgs, labels, kinds = [], [], []
                if set_ == 'blank':
                    for g in blanks:
                        for i, s in enumerate(shapes):
                            imgs.append(shadows.apply(g, masks[(i, w)], c)); labels.append(-1); kinds.append(s[0])
                else:
                    for lab, g in digits:
                        for i in rng.choice(len(shapes), DIGIT_SHAPES_PER_CELL, replace=False):
                            imgs.append(shadows.apply(g, masks[(i, w)], c)); labels.append(lab); kinds.append(shapes[i][0])
                p = predict(preprocess(np.stack(imgs))); labels = np.array(labels); kinds = np.array(kinds)
                for kind in ('edge', 'corner', 'band'):
                    k = kinds == kind; pk = p[k]
                    ans = pk.max(1) >= THRESHOLD; ok = pk.argmax(1) == labels[k]
                    rows.append(dict(set=set_, shape=kind, w=w, c=c, n=int(k.sum()), answered=int(ans.sum()),
                                     answered_7=int((ans & (pk.argmax(1) == 7)).sum()),
                                     correct=int((ans & ok).sum()), wrong_answered=int((ans & ~ok).sum())))
    with open(OUT / f'results_stress{TAG}.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print(f'[2] stress test: {len(blanks)} blank and {len(digits)} digit frames x {len(shapes)} shapes -> results_stress{TAG}.csv')
    return rows


def step3_real_shadow():
    real = dumped_frames('shadow')
    p = predict(preprocess(np.stack([f[2] for f in real])))
    blank = np.array([f[0] == 'blank' for f in real]); lab = np.array([-1 if b else f[0] for f, b in zip(real, blank)])
    ans = p.max(1) >= THRESHOLD
    print(f'[3] real shadow test, same pipeline: blank answered {int(ans[blank].sum())}/{int(blank.sum())}; '
          f'digits correct {int((ans & (p.argmax(1) == lab))[~blank].sum())}/{int((~blank).sum())}')
    g = real[[i for i, b in enumerate(blank) if b][0]][2].ravel()
    g = np.sort(g)
    print(f'    contrast of the real shadow (darkest 30 % vs brightest 30 % of the blank sheet): '
          f'{1 - g[:300].mean() / g[-300:].mean():.2f}')


def share(rows, set_, w, c, key):
    rr = [r for r in rows if r['set'] == set_ and int(r['w']) == w and abs(float(r['c']) - c) < 1e-9]
    return 100 * sum(int(r[key]) for r in rr) / sum(int(r['n']) for r in rr)


def step4_figure_and_summary(rows):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 10, 'axes.labelsize': 10, 'xtick.labelsize': 8,
                         'ytick.labelsize': 8, 'legend.fontsize': 8, 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight'})
    col = {0: '#14213D', 2: '#3B6FB6', 4: '#9DB7DD'}
    lab = {0: 'sharp border', 2: 'border 2 px', 4: 'border 4 px'}
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.6), sharex=True)
    for ax, set_, key, title, cue in [(axes[0], 'blank', 'answered', 'Blank sheet: answered as a digit', '\u2191 worse'),
                                      (axes[1], 'digit', 'correct', 'Digit frames: answered correctly', '\u2191 better')]:
        for w in WIDTHS:
            ax.plot(CONTRASTS, [share(rows, set_, w, c, key) for c in CONTRASTS],
                    marker='o', ms=3, lw=1.4, color=col[w], label=lab[w])
        ax.axvspan(0.55, 0.62, color='#D55E00', alpha=0.15, lw=0)
        ax.text(0.585, 103, 'real\nshadow', ha='center', va='bottom', fontsize=8, color='#B34D00')
        ax.set_title(title, loc='left', pad=22)
        ax.text(0.0, 1.0, cue, transform=ax.transAxes, ha='left', va='bottom', fontsize=8, color='#555555')
        ax.set_ylim(-3, 103); ax.set_xlim(-0.02, 0.72); ax.set_xlabel('Shadow contrast\n(fraction of light removed)')
    axes[0].set_ylabel('Share of images (%)')
    axes[1].legend(frameon=False, loc='lower left')
    fig.savefig(OUT / f'stress_curves{TAG}.png')
    print(f'[4] figure stress_curves{TAG}.png; sharp border:')
    print('    contrast  blank answered  digits recognised')
    for c in CONTRASTS:
        print(f'    {c:.2f}      {share(rows, "blank", 0, c, "answered"):5.1f} %        {share(rows, "digit", 0, c, "correct"):5.1f} %')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=Path, default=None, help='int8 ONNX model to test (default: baseline model)')
    ap.add_argument('--tag', default='', help='suffix of the output files')
    ap.add_argument('--figure-only', action='store_true', help='redraw the figure from the saved CSV, without recomputing')
    args = ap.parse_args()
    if args.model is not None:
        MODEL, TAG = args.model.resolve(), '_' + (args.tag or args.model.parent.name)
    t0 = time.time()
    print('model:', MODEL)
    if args.figure_only:
        rows = list(csv.DictReader(open(OUT / f'results_stress{TAG}.csv')))
        step4_figure_and_summary(rows); sys.exit(0)
    if not TAG:
        step1_check_port()
    rows = step2_stress()
    step3_real_shadow()
    step4_figure_and_summary(rows)
    print(f'done in {time.time() - t0:.0f} s')

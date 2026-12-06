"""Thesis figures 5.4 and 5.6: outcome of the camera tests and top probability per frame.

Reads the three camera logs in Doc/logs and writes camera_outcomes.png and camera_confidence.png
into ../../thesis/figures (or the folder given as first argument).
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
LOGS = HERE.parent / 'Doc' / 'logs'
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent.parent / 'thesis' / 'figures'
THR, TRIM, W = 0.75, 6, 5.4
BLUE, GREY, VERM = '#3B6FB6', '#B8B8B8', '#D55E00'
plt.rcParams.update({'font.size': 10, 'axes.titlesize': 10, 'axes.labelsize': 10, 'xtick.labelsize': 8,
                     'ytick.labelsize': 8, 'legend.fontsize': 9, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight'})


def read(name):
    """(key, predicted digit, top probability, answered) for every frame inside a labelled interval."""
    lines = (LOGS / name).read_text(errors='ignore').splitlines()
    lines = lines[[i for i, l in enumerate(lines) if l.startswith('LOG,0,')][-1]:]
    frames, labels = {}, []
    for l in lines:
        p = l.strip().split(',')
        if p[0] == 'FRM' and len(p) == 6:
            frames[int(p[1])] = (int(p[2]), float(p[3]), int(p[4]))
        elif p[0] == 'LBL' and len(p) == 3:
            labels.append((int(p[1]), p[2]))
    rows = []
    for (f0, k), (f1, _) in zip(labels, labels[1:]):
        if k.isdigit() or k.lower() == 'w':
            rows += [(k, *frames[i]) for i in range(f0 + TRIM, f1 - TRIM) if i in frames]
    return rows


D = {'Daylight': read('2026-12-04_paper_3_daylight.log'),
     'Ceiling light': read('2026-12-04_paper_4_lamp.log'),
     'Desk lamp, shadow': read('2026-12-04_paper_5_shadow.log')}

# ---- Figure 5.4: frame outcomes per lighting condition
conds, out = list(D), []
for n in conds:
    dig = [r for r in D[n] if r[0].isdigit()]
    bl = [r for r in D[n] if r[0].lower() == 'w']
    ok = sum(r[3] and r[1] == int(r[0]) for r in dig)
    ab = sum(not r[3] for r in dig)
    out.append((len(dig), ok, ab, len(dig) - ok - ab, sum(r[3] for r in bl), len(bl)))
fig, ax = plt.subplots(figsize=(W - 1.0, 2.1))
y = np.arange(len(conds))[::-1]
for yi, (n, ok, ab, wr, ba, bn) in zip(y, out):
    left = 0
    for v, c, tc in [(ok, BLUE, 'white'), (ab, GREY, 'black'), (wr, VERM, 'white')]:
        pct = 100 * v / n
        ax.barh(yi, pct, left=left, color=c, height=0.62, edgecolor='white', linewidth=0.6)
        if pct >= 8:
            ax.text(left + pct / 2, yi, f'{pct:.0f}%' if pct < 99.5 else f'{pct:.1f}%',
                    ha='center', va='center', color=tc, fontsize=8)
        left += pct
    ax.text(103, yi, f'{ba}/{bn}', ha='left', va='center', fontsize=9)
ax.text(103, y[0] + 0.45, 'Blank sheet\nanswered', ha='left', va='bottom', fontsize=8, color='#555555')
ax.set_yticks(y, [f'{c}\n({o[0]:,} frames)' for c, o in zip(conds, out)])
ax.set_xlim(0, 100); ax.set_ylim(-0.5, 2.5); ax.set_xlabel('Share of digit frames (%)')
ax.set_title('Only the shadow breaks recognition', loc='left', pad=14)
ax.legend(handles=[Patch(color=BLUE, label='correct'), Patch(color=GREY, label='abstained'),
                   Patch(color=VERM, label='wrong')], ncol=3, loc='upper left', bbox_to_anchor=(0, -0.32),
          frameon=False, handlelength=1.2, columnspacing=1.2)
fig.savefig(OUT / 'camera_outcomes.png'); plt.close(fig)

# ---- Figure 5.6: top probability per frame, by lighting and outcome
uni, sh = D['Daylight'] + D['Ceiling light'], D['Desk lamp, shadow']
G = {'uni_dig': [r for r in uni if r[0].isdigit()],
     'sh_ok': [r for r in sh if r[0].isdigit() and r[1] == int(r[0])],
     'sh_wrong': [r for r in sh if r[0].isdigit() and r[1] != int(r[0])],
     'uni_blank': [r for r in uni if r[0].lower() == 'w'],
     'sh_blank': [r for r in sh if r[0].lower() == 'w']}
spec = [('Uniform light, digits\n(all predictions correct)', 'uni_dig', BLUE),
        ('Shadow, digits,\nright most likely digit', 'sh_ok', BLUE),
        ('Shadow, digits,\nwrong most likely digit', 'sh_wrong', VERM),
        ('Uniform light,\nblank sheet', 'uni_blank', GREY),
        ('Shadow, blank sheet\n(predicted "7")', 'sh_blank', VERM)]
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(W - 1.3, 3.3))
yy = np.arange(len(spec))[::-1]
for yi, (lab, key, c) in zip(yy, spec):
    p = np.array([r[2] for r in G[key]])
    small = key == 'uni_blank'
    ax.scatter(p, yi + rng.uniform(-0.28, 0.28, p.size), s=5 if small else 3, color=c,
               alpha=0.6 if small else 0.18, linewidths=0, rasterized=True, zorder=1)
    ax.plot([np.median(p)] * 2, [yi - 0.36, yi + 0.36], color='black', lw=1.2, zorder=2)
    ax.text(1.05, yi, f'{(p >= THR).sum()}/{p.size}', ha='left', va='center', fontsize=9)
ax.text(1.05, yy[0] + 0.45, 'Above\nthreshold', ha='left', va='bottom', fontsize=8, color='#555555')
ax.axvline(THR, color='black', ls='--', lw=0.9)
ax.text(THR - 0.01, -0.85, 'threshold 0.75', ha='right', va='bottom', fontsize=8)
ax.set_yticks(yy, [s[0] for s in spec]); ax.set_xlim(0, 1.02); ax.set_ylim(-0.9, len(spec) - 0.45)
ax.set_xticks([0, .2, .4, .6, .8, 1.0])
ax.set_xlabel('Top probability of the network, per frame')
ax.set_title('Under shadow, most wrong answers pass the threshold', loc='left', pad=26)
fig.savefig(OUT / 'camera_confidence.png'); plt.close(fig)
print('written to', OUT)

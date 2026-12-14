"""Baseline model vs another model on the shadow stress test (sharp border): compare_baseline_vs_<tag>.png.
Usage: python compare_stress_test.py shadow_trained
Reads ../results/shadow_stress_test/results_stress_baseline.csv and results_stress_<tag>.csv;
writes ../results/shadow_training/compare_baseline_vs_<tag>.png."""
import csv, sys
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
B1 = HERE.parent / 'results' / 'shadow_stress_test'
OUT = HERE.parent / 'results' / 'shadow_training'
tag = sys.argv[1] if len(sys.argv) > 1 else 'shadow_trained'


def curve(path, set_, key, w=0):
    rows = [r for r in csv.DictReader(open(path)) if r['set'] == set_ and int(r['w']) == w]
    cs = sorted({float(r['c']) for r in rows})
    return cs, [100 * sum(int(r[key]) for r in rows if float(r['c']) == c) /
                sum(int(r['n']) for r in rows if float(r['c']) == c) for c in cs]


plt.rcParams.update({'font.size': 10, 'axes.titlesize': 10, 'axes.labelsize': 10, 'xtick.labelsize': 8,
                     'ytick.labelsize': 8, 'legend.fontsize': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight'})
fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.6), sharex=True)
for ax, set_, key, title in [(axes[0], 'blank', 'answered', 'Blank sheet: answered as a digit'),
                             (axes[1], 'digit', 'correct', 'Digits: recognised')]:
    for path, lab, col in [(B1 / 'results_stress_baseline.csv', 'baseline', '#14213D'),
                           (B1 / f'results_stress_{tag}.csv', 'shadow-trained', '#D55E00')]:
        cs, ys = curve(path, set_, key)
        ax.plot(cs, ys, marker='o', ms=3, lw=1.4, color=col, label=lab)
    ax.axvspan(0.55, 0.62, color='#999999', alpha=0.15, lw=0)
    ax.set_title(title, loc='left'); ax.set_ylim(-3, 103); ax.set_xlabel('Shadow contrast (sharp border)')
axes[0].set_ylabel('Share of images (%)'); axes[1].legend(frameon=False, loc='lower left')
fig.savefig(OUT / f'compare_baseline_vs_{tag}.png'); print('saved', OUT / f'compare_baseline_vs_{tag}.png')

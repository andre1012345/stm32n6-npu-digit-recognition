"""Baseline model vs another model on the shadow stress test (sharp border, thesis Figure 7.2, Section 7.2):
blank sheets answered, digits recognised and digits answered wrongly. Output: compare_baseline_vs_<tag>.png.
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
fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.7), sharex=True)
for ax, set_, key, title, cue in [(axes[0], 'blank', 'answered', 'Blank sheet:\nanswered as a digit', '\u2191 worse'),
                                  (axes[1], 'digit', 'correct', 'Digit frames:\nanswered correctly', '\u2191 better'),
                                  (axes[2], 'digit', 'wrong_answered', 'Digit frames:\nwrong answer', '\u2191 worse')]:
    for path, lab, col in [(B1 / 'results_stress_baseline.csv', 'baseline', '#14213D'),
                           (B1 / f'results_stress_{tag}.csv', 'shadow-trained', '#D55E00')]:
        cs, ys = curve(path, set_, key)
        ax.plot(cs, ys, marker='o', ms=3, lw=1.4, color=col, label=lab)
    ax.axvspan(0.55, 0.62, color='#999999', alpha=0.18, lw=0)
    ax.text(0.585, 103, 'real\nshadow', ha='center', va='bottom', fontsize=8, color='#555555')
    ax.set_title(title, loc='left', pad=22); ax.set_ylim(-3, 103)
    ax.text(0.0, 1.0, cue, transform=ax.transAxes, ha='left', va='bottom', fontsize=8, color='#555555'); ax.set_xlim(-0.02, 0.72)
    ax.set_xlabel('Shadow contrast\n(fraction of light removed)')
axes[0].set_ylabel('Share of images (%)'); axes[1].legend(frameon=False, loc='lower left')
fig.savefig(OUT / f'compare_baseline_vs_{tag}.png'); print('saved', OUT / f'compare_baseline_vs_{tag}.png')

"""Results of the test on the board of the last layer trained on the board (B4), session of 16/12/2026.

Reads the logs of the session (one per phase, Doc/logs/2026-12-16_B4_*.log) and recomputes every number of the
thesis section: per phase and per sheet, frames answered correctly / wrongly / abstained, digits recognised (more than
half of the frames correct, TRIM frames excluded at each end), the blank sheet, the updates, the MNIST benchmark,
the contrast of the shadow, McNemar's exact test on the sheets and the predictions fixed on 14/12.
Writes ../results/last_layer_training/board_results.md and board_results.csv, and the thesis figure
../../thesis/figures (or Training/results/figures if the thesis is not next to this repository)/board_training_shadow.png (or the folder given as first argument).
"""
import csv, sys
from math import comb
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib.config import LOGS, TRIM, THRESHOLD, RESULTS, REPO, FIGURES

OUT_FIG = Path(sys.argv[1]) if len(sys.argv) > 1 else FIGURES
OUT = RESULTS / 'last_layer_training'
DAY = '2026-12-16'
PHASES = [  # name, log, weights, light
    ('1a', 'B4_1a_ceiling', 'baseline', 'ceiling'),
    ('1b', 'B4_1b_shadow', 'baseline', 'shadow'),
    ('2a', 'B4_2a_adapt_ceiling_2', 'adapting (set A)', 'ceiling'),
    ('2b', 'B4_2b_adapt_shadow', 'adapting (set A)', 'shadow'),
    ('3a', 'B4_3a_ceiling_2', 'adapted', 'ceiling'),
    ('3b', 'B4_3b_shadow', 'adapted', 'shadow'),
]
BENCH_BEFORE = 'B4_0_startcheck'   # 15/12, same firmware and weights, before any update
BENCH_AFTER = 'B4_3b_bench'


def read(name, day=DAY):
    """Lines of one log: frames {id: (digit, prob, answered)}, labels [(id, key)], raw {id: 32x32}, upd, ben."""
    path = LOGS / f'{day}_{name}.log'
    lines = [l.strip().split(',') for l in path.read_text(errors='ignore').splitlines()]
    starts = [i for i, p in enumerate(lines) if p[:2] == ['LOG', '0']]
    lines = lines[starts[-1]:] if starts else lines          # last restart of the board, if any
    log = dict(frames={}, labels=[], raw={}, upd=[], ben=[])
    for p in lines:
        if p[0] == 'FRM' and len(p) == 6:
            log['frames'][int(p[1])] = (int(p[2]), float(p[3]), int(p[4]))
        elif p[0] == 'LBL' and len(p) == 3:
            log['labels'].append((int(p[1]), p[2]))
        elif p[0] == 'RAW' and len(p) == 3 and len(p[2]) == 2048:
            log['raw'][int(p[1])] = np.frombuffer(bytes.fromhex(p[2]), np.uint8).reshape(32, 32)
        elif p[0] == 'UPD':
            log['upd'].append(p)
        elif p[0] == 'BEN':
            log['ben'].append([int(v) for v in p[1:]])
    return log


def sheets(log):
    """{key: [frame ids]} for every digit ('0'-'9') and the blank sheet ('w'). A sheet shown twice in a phase is
    counted once (its frames are pooled), as in Section 7.2. The last interval ends at the last frame of the log."""
    end = max(log['frames']) + 1
    out = {}
    for (f0, k), (f1, _) in zip(log['labels'], log['labels'][1:] + [(end, '')]):
        if k.isdigit() or k == 'w':
            out.setdefault(k, []).extend(f for f in range(f0 + TRIM, f1 - TRIM) if f in log['frames'])
    return out


def outcome(log, key, ids):
    fr = [log['frames'][f] for f in ids]
    n = len(fr)
    if key == 'w':
        ans = sum(a for _, _, a in fr)
        top = {}
        for d, _, a in fr:
            if a: top[d] = top.get(d, 0) + 1
        return dict(n=n, correct=0, wrong=ans, abstain=n - ans, recognised='',
                    read_as=max(top, key=top.get) if top else '')
    ok = sum(a and d == int(key) for d, _, a in fr)
    wr = sum(a and d != int(key) for d, _, a in fr)
    return dict(n=n, correct=ok, wrong=wr, abstain=n - ok - wr, recognised=int(2 * ok > n), read_as='')


def contrast(log, ids):
    """1 - mean of the darkest 30 % / mean of the brightest 30 % of the camera luminance (Section 7.1)."""
    cs = []
    for f in ids:
        if f in log['raw']:
            g = np.sort(log['raw'][f].ravel().astype(float))
            cs.append(1 - g[:300].mean() / g[-300:].mean())
    return np.median(cs) if cs else float('nan'), len(cs)


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


rows, summary, upd_total = [], {}, 0
for ph, name, weights, light in PHASES:
    log = read(name)
    sh = sheets(log)
    per = {k: outcome(log, k, ids) for k, ids in sorted(sh.items())}
    for k, o in per.items():
        rows.append(dict(phase=ph, log=f'{DAY}_{name}.log', weights=weights, light=light, sheet=k, **o))
    dig = [k for k in per if k != 'w']
    all_digit_ids = [f for k in dig for f in sh[k]]
    c_all, n_all = contrast(log, all_digit_ids + sh.get('w', []))
    c_w, n_w = contrast(log, sh.get('w', []))
    upd_total += len(log['upd'])
    summary[ph] = dict(
        weights=weights, light=light, digits=len(dig), recognised=sum(per[k]['recognised'] for k in dig),
        lost=''.join(k for k in sorted(dig) if not per[k]['recognised']),
        frames=sum(per[k]['n'] for k in dig), correct=sum(per[k]['correct'] for k in dig),
        wrong=sum(per[k]['wrong'] for k in dig), abstain=sum(per[k]['abstain'] for k in dig),
        blank=per.get('w'), updates=len(log['upd']), contrast_all=c_all, contrast_blank=c_w, n_raw=n_all,
        rec_set={k for k in dig if per[k]['recognised']})

ben_before = read(BENCH_BEFORE, '2026-12-15')['ben'][-1]
ben_after = read(BENCH_AFTER)['ben'][-1]

with open(OUT / 'board_results.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# paired comparison per sheet (set B), before (phase 1) and after (phase 3), per light
tests = {}
for light, (p0, p1) in {'ceiling': ('1a', '3a'), 'shadow': ('1b', '3b')}.items():
    A, B = summary[p0]['rec_set'], summary[p1]['rec_set']
    b = len(A - B); c = len(B - A)
    tests[light] = (b, c, mcnemar(b, c))

L = ['# B4 on the board: results of the session of 16/12/2026', '',
     f'Generated by `Training/scripts/b4_board_results.py` from the logs `Doc/logs/{DAY}_B4_*.log`.',
     f'Frames: {TRIM} excluded at each end of every labelled interval; threshold {THRESHOLD}; a digit is recognised if more than',
     'half of its frames are correct answers. A sheet shown twice in a phase is counted once.', '',
     '| phase | weights | light | digits recognised | lost | digit frames | correct | wrong | abstained | blank sheet answered | updates | contrast (all frames / blank) |',
     '|---|---|---|---|---|---|---|---|---|---|---|---|']
for ph, s in summary.items():
    bl = s['blank']
    bls = f"{bl['wrong']}/{bl['n']}" + (f" (read \"{bl['read_as']}\")" if bl['read_as'] != '' else '') if bl else '-'
    L.append(f"| {ph} | {s['weights']} | {s['light']} | {s['recognised']}/{s['digits']} | {s['lost'] or '-'} | {s['frames']} | "
             f"{s['correct']} | {s['wrong']} | {s['abstain']} | {bls} | {s['updates']} | {s['contrast_all']:.2f} / {s['contrast_blank']:.2f} |")
L += ['', f'Updates in total: {upd_total}.',
      f'MNIST benchmark, 500 images: before {ben_before[0]}/{ben_before[1]} ({ben_before[2]} below the threshold), '
      f'after {ben_after[0]}/{ben_after[1]} ({ben_after[2]} below the threshold, {ben_after[3]} updates).', '',
      '## Sheets of set B, before (phase 1) and after (phase 3): McNemar exact test', '',
      '| light | lost only after (b) | recognised only after (c) | p |', '|---|---|---|---|']
for light, (b, c, p) in tests.items():
    L.append(f'| {light} | {b} | {c} | {p:.2f} |')
s1, s3 = summary['1b'], summary['3b']
L += ['', '## Predictions fixed on 14/12 (README.md), before the test', '',
      '| prediction | outcome |', '|---|---|',
      f"| fewer wrong answers with the shadow | {s1['wrong']} -> {s3['wrong']} wrong digit frames |",
      f"| 0 and 1 recovered | 0: {'recovered' if '0' in s3['rec_set'] and '0' not in s1['rec_set'] else 'no'}; "
      f"1: {'recovered' if '1' in s3['rec_set'] and '1' not in s1['rec_set'] else 'not recovered'} |",
      f"| blank sheet with the shadow at risk of being read \"1\" | read \"{s3['blank']['read_as']}\" in "
      f"{s3['blank']['wrong']}/{s3['blank']['n']} frames (before: \"{s1['blank']['read_as']}\" in {s1['blank']['wrong']}/{s1['blank']['n']}) |",
      f"| MNIST down by a few images | {ben_before[0]} -> {ben_after[0]} |"]
(OUT / 'board_results.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
print('\n'.join(L))

# ---- figure: per sheet, shadow, before and after
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight'})
BLUE, GREY, VERM = '#3B6FB6', '#B8B8B8', '#D55E00'
keys = [str(d) for d in range(10)] + ['w']
fig, axes = plt.subplots(1, 2, figsize=(6.2, 3.0), sharey=True, gridspec_kw={'wspace': 0.15})
for ax, ph, title in [(axes[0], '1b', 'Before: baseline weights'), (axes[1], '3b', 'After: adapted on the board')]:
    per = {r['sheet']: r for r in rows if r['phase'] == ph}
    for i, k in enumerate(keys):
        r = per[k]; y = len(keys) - 1 - i - (0.4 if k == 'w' else 0)
        left = 0
        for v, c in [(r['correct'], BLUE), (r['abstain'], GREY), (r['wrong'], VERM)]:
            ax.barh(y, 100 * v / r['n'], left=left, color=c, height=0.7, edgecolor='white', linewidth=0.5)
            left += 100 * v / r['n']
        if k == 'w' and r['read_as'] != '':
            ax.text(100 - 2, y, f"read \"{r['read_as']}\"", va='center', ha='right', fontsize=8, color='white')
    ax.set_title(title, loc='left')
    ax.set_xlim(0, 100); ax.set_xlabel('Share of frames (%)')
s = summary
axes[0].set_yticks([len(keys) - 1 - i - (0.4 if k == 'w' else 0) for i, k in enumerate(keys)],
                   [f'digit {k}' if k != 'w' else 'blank sheet' for k in keys])
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=BLUE, label='correct answer'), Patch(color=GREY, label='abstained'),
                    Patch(color=VERM, label='wrong answer (blank: any answer)')],
           ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.02), frameon=False)
fig.savefig(OUT_FIG / 'board_training_shadow.png'); print('saved', OUT_FIG / 'board_training_shadow.png')

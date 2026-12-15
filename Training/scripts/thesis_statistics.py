"""Every statistic quoted in the thesis that is not a plain count: recomputed here from the original sources.

Sources (nothing is typed by hand except where a notebook output is the only record, and then it is parsed):
  - board benchmark log (Doc/logs/2026-12-02_bench_model2026-12_allpred.log): per-image correctness of the board
    for the direct input and the two pre-processing modes ([PRED] and [MISS] lines);
  - baseline int8 model on the PC (lib/network.py, reference execution) on the same 500 images;
  - notebooks/quantize_baseline.ipynb, output of the float vs int8 comparison on the 10 000 test images;
  - notebooks/train_baseline.ipynb, outputs of the threshold sweep (validation) and of the per-digit test accuracy;
  - models/shadow_trained/metrics.json, comparison baseline vs shadow-trained on the 10 000 test images;
  - camera logs of 04/12 (lib/config.py CAMERA_RUNS): digits recognised per sheet.
Methods: Wilson score interval (95 %); exact McNemar test; difference of paired proportions with the Newcombe
hybrid score interval (method 10, Newcombe 1998), which uses the Wilson intervals of the two proportions;
checked at every run against the 18 worked examples of Newcombe's Table III.
Outputs: printed report, ../results/thesis_statistics.md, and two CSV files for the figures of chapter 4:
  ../models/baseline/threshold_sweep_validation.csv, ../models/baseline/per_digit_test.csv
Usage: python thesis_statistics.py
"""
import csv, json, re, sys
from math import sqrt
from pathlib import Path
import numpy as np
from math import comb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib.config import TRAINING, MODELS, RESULTS, CAMERA_RUNS, LOGS, BENCH_LOG, THRESHOLD, TRIM
from lib.logs import read_benchmark_log, benchmark_images, read_camera_log, labelled_intervals
from lib.network import predict

Z = 1.959964
LINES = []
def out(s=''):
    print(s); LINES.append(s)


def wilson(k, n):
    p = k / n; c = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    h = Z / (1 + Z * Z / n) * sqrt(p * (1 - p) / n + Z * Z / (4 * n * n))
    return c - h, c + h


def mcnemar(b, c):
    """Exact McNemar test, as in equation (5.2) of the thesis: p = min(1, 2 sum_{k<=min(b,c)} C(n,k) / 2^n)."""
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def paired_diff(a, b, c, d):
    """Second minus first version. a: both correct, b: only first, c: only second, d: both wrong.
    Returns difference and 95 % Newcombe (method 10) interval, as proportions."""
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n); l2, u2 = wilson(a + c, n)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    num = a * d - b * c
    if num > 0:                      # Newcombe's correction of the correlation, method 10
        num = max(num - n / 2, 0)
    phi = 0.0 if den == 0 else num / sqrt(den)
    diff = p2 - p1
    lo = diff - sqrt(max(0.0, (p2 - l2) ** 2 - 2 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2))
    hi = diff + sqrt(max(0.0, (u2 - p2) ** 2 - 2 * phi * (u2 - p2) * (p1 - l1) + (p1 - l1) ** 2))
    return diff, lo, hi


# Self-test: Newcombe (1998), Statistics in Medicine 17:2635-2650, Table III, method 10 (e, f, g, h, lower, upper).
NEWCOMBE_TABLE_III = [(36, 12, 2, 0, .0569, .3404), (20, 12, 2, 16, .0562, .3292), (18, 12, 2, 18, .0562, .3290),
                      (36, 14, 0, 0, .1528, .4167), (35, 14, 0, 1, .1461, .4175), (18, 14, 0, 18, .1441, .3963),
                      (2, 97, 1, 0, .8721, .9854), (1, 97, 1, 1, .8736, .9850), (0, 29, 1, 0, .6666, .9882),
                      (2, 98, 0, 0, .9178, .9945), (1, 98, 0, 1, .9171, .9916), (0, 30, 0, 0, .8395, 1.0),
                      (54, 0, 0, 0, -.0664, .0664), (53, 0, 0, 1, -.0729, .0729), (30, 0, 0, 24, -.0358, .0358),
                      (29, 0, 0, 25, -.0354, .0354), (28, 0, 0, 26, -.0352, .0352), (27, 0, 0, 27, -.0351, .0351)]


def self_test():
    for e, f, g, h, lo_ref, hi_ref in NEWCOMBE_TABLE_III:
        _, lo, hi = paired_diff(e, g, f, h)
        assert abs(lo - lo_ref) < 6e-4 and abs(hi - hi_ref) < 6e-4, (e, f, g, h, lo, hi)
    assert abs(mcnemar(7, 1) - 18 / 256) < 1e-12 and mcnemar(6, 5) == 1.0
    return len(NEWCOMBE_TABLE_III)


def report_pair(name, a, b, c, d, first, second):
    n = a + b + c + d
    diff, lo, hi = paired_diff(a, b, c, d)
    out(f'### {name}')
    out(f'- {first}: {a + b}/{n} = {100 * (a + b) / n:.2f} %, Wilson {100 * wilson(a + b, n)[0]:.2f}-{100 * wilson(a + b, n)[1]:.2f} %')
    out(f'- {second}: {a + c}/{n} = {100 * (a + c) / n:.2f} %, Wilson {100 * wilson(a + c, n)[0]:.2f}-{100 * wilson(a + c, n)[1]:.2f} %')
    out(f'- both correct {a}, only {first} {b}, only {second} {c}, both wrong {d}')
    out(f'- difference ({second} - {first}): {100 * diff:+.2f} pp, 95 % interval {100 * lo:+.2f} to {100 * hi:+.2f} pp; '
        f'McNemar exact p = {mcnemar(b, c):.3g}')
    out()


def notebook_text(path, cell):
    nb = json.load(open(path, encoding='utf-8'))
    return ''.join(''.join(o.get('text', [])) for o in nb['cells'][cell].get('outputs', []))


def main():
    out('# Statistics of the thesis (generated by Training/scripts/thesis_statistics.py; do not edit)')
    out(f'Self-test passed: {self_test()} intervals of Newcombe (1998) Table III reproduced; McNemar 7/1 = 18/256.')
    out()
    # ---- 1. float vs int8, 10 000 test images (notebook output)
    t = notebook_text(TRAINING / 'notebooks' / 'quantize_baseline.ipynb', 14)
    int8 = int(re.search(r'Int8 reference accuracy: (\d+)/10000', t)[1])
    b, c = (int(x) for x in re.search(r'Same answer float / int8 ref: \d+ \| McNemar b = (\d+), c = (\d+)', t).groups())
    float_ok = 9822   # float accuracy, train_baseline.ipynb cell 17 ("full test set ... (9822/10000)")
    t17 = notebook_text(TRAINING / 'notebooks' / 'train_baseline.ipynb', 17)
    float_ok = int(re.search(r'full test set.*\((\d+)/10000\)', t17)[1])
    a = float_ok - b
    report_pair('Float vs int8 network, 10 000 test images (Section 5.2)', a, b, c, 10000 - a - b - c, 'float', 'int8')
    assert a + c == int8

    # ---- 2. board benchmark: direct input vs pre-processing; board vs PC
    txt = (LOGS / BENCH_LOG).read_text(errors='ignore')
    lab, pred_board, _ = read_benchmark_log()
    miss = {p: {int(m[1]) for m in re.finditer(rf'\[MISS\] {p} idx=(\d+)', txt)} for p in ('direct', 'preproc0', 'preproc1')}
    ok = {p: np.array([i not in miss[p] for i in range(500)]) for p in miss}
    assert ok['direct'].sum() == (pred_board == lab).sum()
    for p, name in (('preproc1', 'mode 1 (local background)'), ('preproc0', 'mode 0 (global threshold)')):
        x, y = ok['direct'], ok[p]
        report_pair(f'Direct input vs pre-processing {name}, 500 benchmark images on the board (Section 5.5)',
                    int((x & y).sum()), int((x & ~y).sum()), int((~x & y).sum()), int((~x & ~y).sum()), 'direct', name.split()[0] + ' ' + name.split()[1])
    img, lab2 = benchmark_images()
    pred_pc = predict(img).argmax(1)
    dis = int((pred_pc != pred_board).sum())
    lo, hi = wilson(dis, 500)
    out('### Board vs PC (reference execution), 500 benchmark images (Section 5.3)')
    out(f'- different predictions: {dis}/500; 95 % Wilson interval of the share of images that could differ: '
        f'{100 * lo:.2f}-{100 * hi:.2f} %')
    out()

    # ---- 3. baseline vs shadow-trained, 10 000 test images (metrics of the shadow-trained model)
    m = json.load(open(MODELS / 'shadow_trained' / 'metrics.json'))
    for key, name in (('test_direct', 'MNIST test images'), ('test_camera', 'camera-like test images, no shadow')):
        r = m[key]; base, new = round(r['thesis'] * 10000), round(r['new'] * 10000)
        b, c = r['only_thesis'], r['only_new']; a = base - b
        report_pair(f'Baseline vs shadow-trained, {name} (Section 5.8)', a, b, c, 10000 - a - b - c, 'baseline', 'shadow-trained')
        assert a + c == new

    # ---- 4. camera tests: digits recognised per sheet, uniform light vs shadow (paired by sheet)
    def recognised(run):
        log = read_camera_log(run); rec = {}
        for lab_, ids in labelled_intervals(log):
            if not str(lab_).isdigit(): continue
            fr = [log['frames'][f] for f in ids if f in log['frames']]
            good = sum(1 for (d, p, a_) in fr if a_ and d == int(lab_))
            rec[int(lab_)] = good * 2 > len(fr)
        return rec
    R = {k: recognised(v) for k, v in CAMERA_RUNS.items()}
    out('### Camera tests: digits recognised (Section 5.6)')
    for k in R: out(f'- {k}: {sum(R[k].values())}/10 ({"".join(str(d) for d in sorted(R[k]) if R[k][d])} recognised)')
    for uni in ('daylight', 'ceiling'):
        b = sum(R[uni][d] and not R['shadow'][d] for d in range(10)); c = sum(R['shadow'][d] and not R[uni][d] for d in range(10))
        out(f'- {uni} vs shadow, paired by sheet: recognised only with {uni} {b}, only with shadow {c}; McNemar exact p = {mcnemar(b, c):.3g}')
    out()

    # ---- 5. data for the figures of chapter 4 (parsed from the training notebook)
    t14 = notebook_text(TRAINING / 'notebooks' / 'train_baseline.ipynb', 14)
    rows = re.findall(r'^(0\.\d\d)\s+([\d.]+)\s+([\d.]+)\s*$', t14.split('Chosen threshold')[0], flags=re.M)
    with open(MODELS / 'baseline' / 'threshold_sweep_validation.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['threshold', 'coverage_pct', 'accuracy_of_answers_pct']); w.writerows(rows)
    digits = re.findall(r'^(\d)\s+(\d+)\s+([\d.]+)\s*$', t17, flags=re.M)
    with open(MODELS / 'baseline' / 'per_digit_test.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['digit', 'images', 'correct', 'accuracy_pct', 'wilson_low_pct', 'wilson_high_pct'])
        for d, n, acc in digits:
            n = int(n); k = round(float(acc) * n / 100); lo, hi = wilson(k, n)
            w.writerow([d, n, k, acc, f'{100 * lo:.2f}', f'{100 * hi:.2f}'])
    out(f'### Data for the figures of chapter 4')
    out(f'- threshold sweep on the validation set: {len(rows)} thresholds -> models/baseline/threshold_sweep_validation.csv')
    out(f'- per-digit accuracy on the test set: {len(digits)} digits -> models/baseline/per_digit_test.csv')
    (RESULTS / 'thesis_statistics.md').write_text('\n'.join(LINES) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

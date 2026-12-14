"""Camera test of the shadow-trained model on the board, compared with the baseline model on the SAME frames.

Usage: python board_test.py <log file in Doc/logs> [--cut-label 1]
 - board: what the board (shadow-trained model on the NPU) answered on every frame (FRM lines), per digit and blank sheet;
 - same frames, PC: the frames with a RAW dump, through the Python pre-processing and BOTH models
   (shadow-trained and baseline model, reference execution), so the two models are compared on identical inputs.
--cut-label L: the interval of label L is cut to the median length of the other digit intervals of the same run
               (for a labelling slip declared before the analysis).
"""
import argparse, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib.config import THRESHOLD, MODEL_INT8, MODEL_SHADOW_TRAINED
from lib.logs import read_camera_log, labelled_intervals
from lib.network import predict
from lib.preprocess import preprocess

NEW_MODEL = MODEL_SHADOW_TRAINED


def intervals(log, cut):
    iv = labelled_intervals(log)
    if cut is not None:
        others = [len(ids) for lab, ids in iv if lab != 'blank' and str(lab) != cut]
        n = int(np.median(others))
        iv = [(lab, ids[:n] if str(lab) == cut else ids) for lab, ids in iv]
    return iv


def summary(rows, title):
    """rows: (label, digit, prob) per frame -> per-digit table and totals."""
    print(title)
    digits = [r for r in rows if r[0] != 'blank']
    blank = [r for r in rows if r[0] == 'blank']
    rec = 0
    for d in sorted({r[0] for r in digits}):
        rr = [r for r in digits if r[0] == d]
        ok = sum(p >= THRESHOLD and k == d for _, k, p in rr)
        ab = sum(p < THRESHOLD for _, k, p in rr)
        wrong = [k for _, k, p in rr if p >= THRESHOLD and k != d]
        rec += ok > len(rr) / 2
        print(f'   {d}: {ok:3d}/{len(rr):3d} correct, {ab:3d} abstained, {len(wrong):3d} wrong'
              + (f' (as {sorted(set(wrong))})' if wrong else ''))
    ok = sum(p >= THRESHOLD and k == d for d, k, p in digits)
    ab = sum(p < THRESHOLD for d, k, p in digits)
    print(f'   digits recognised {rec}/10 | frames {len(digits)}: correct {ok}, abstained {ab}, wrong {len(digits) - ok - ab}')
    ans = [k for _, k, p in blank if p >= THRESHOLD]
    print(f'   blank sheet answered {len(ans)}/{len(blank)}' + (f' (as {sorted(set(ans))})' if ans else ''))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('log'); ap.add_argument('--cut-label', default=None)
    a = ap.parse_args()
    log = read_camera_log(a.log)
    iv = intervals(log, a.cut_label)
    print(f'log {a.log}' + (f' | interval of "{a.cut_label}" cut to the median length of the others' if a.cut_label else ''))
    rows = [(lab, *log['frames'][f][:2]) for lab, ids in iv for f in ids if f in log['frames']]
    summary(rows, '[board] shadow-trained model on the NPU, all frames')
    dumped = [(lab, f) for lab, ids in iv for f in ids if f in log['raw']]
    x = preprocess(np.stack([log['raw'][f] for _, f in dumped]))
    for name, model in [('shadow-trained', NEW_MODEL), ('baseline', MODEL_INT8)]:
        p = predict(x, model=model)
        summary([(lab, int(q.argmax()), float(q.max())) for (lab, _), q in zip(dumped, p)],
                f'[PC, {len(dumped)} dumped frames] {name}')

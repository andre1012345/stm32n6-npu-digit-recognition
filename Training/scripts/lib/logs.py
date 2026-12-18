"""Reading the board's serial logs (PuTTY) and the benchmark images stored in the firmware.

Camera logs: FRM,<frame>,<digit>,<top prob>,<answered>,<npu us> | LBL,<frame>,<key> |
             RAW,<frame>,<1024 hex bytes: camera luminance> | INP,<frame>,<1024 hex bytes: network input>
Benchmark log: [PRED] idx=<i> label=<l> pred=<p> q=<top output, int8; probability (q + 128) / 256>
"""
import re
from pathlib import Path
import numpy as np
from .config import LOGS, TRIM, CAMERA_RUNS, BENCH_LOG, BENCH_HEADER


# The network compiled for the NPU gives its output in steps of 1/256 (STAI_NETWORK_OUT_1_SCALES), the ONNX model in
# steps of 1/255. From 04/12/2026 to 17/12/2026 the firmware converted the NPU output with 1/255, so the
# top probability in those logs is (q + 128) / 255: the integer q is recovered exactly and converted with 1/256.
# Decisions are unaffected: the threshold 0.75 is the same integer condition q + 128 >= 192 with either divisor.
def npu_probability(p_logged, log_name):
    """Top probability as the compiled network gives it, from the value written in a camera log."""
    name = Path(log_name).name          # B4 logs: last layer in float on the CPU, nothing to convert
    if '2026-12-04' <= name[:10] <= '2026-12-17' and '_B4_' not in name:
        return round(p_logged * 255) / 256
    return p_logged


def _hex_image(s):
    return np.frombuffer(bytes.fromhex(s), dtype=np.uint8).reshape(32, 32)


def read_camera_log(run):
    """Last run in a camera log -> dict with 'frames' {id: (digit, prob, answered)}, 'labels' [(id, key)],
    'raw' {id: 32x32}, 'inp' {id: 32x32}. run = key of CAMERA_RUNS or a file name."""
    name = CAMERA_RUNS.get(run, run)
    lines = (LOGS / name).read_text(errors='ignore').splitlines()
    starts = [i for i, l in enumerate(lines) if l.startswith('LOG,0,')]
    lines = lines[starts[-1]:] if starts else lines      # no restart line: the whole file is one run
    log = {'frames': {}, 'labels': [], 'raw': {}, 'inp': {}}
    for l in lines:
        p = l.strip().split(',')
        if p[0] == 'FRM' and len(p) == 6:
            log['frames'][int(p[1])] = (int(p[2]), npu_probability(float(p[3]), name), int(p[4]))
        elif p[0] == 'LBL' and len(p) == 3:
            log['labels'].append((int(p[1]), p[2]))
        elif p[0] in ('RAW', 'INP') and len(p) == 3 and len(p[2]) == 2048:
            log[p[0].lower()][int(p[1])] = _hex_image(p[2])
    return log


def labelled_intervals(log):
    """[(label, [frame ids])] for every digit ('0'-'9' -> int) or blank sheet ('w' -> 'blank'),
    without the TRIM frames at each end."""
    out = []
    for (f0, key), (f1, _) in zip(log['labels'], log['labels'][1:]):
        if key.isdigit() or key.lower() == 'w':
            out.append((int(key) if key.isdigit() else 'blank', list(range(f0 + TRIM, f1 - TRIM))))
    return out


def dumped_frames(run):
    """Frames with both RAW and INP dumps inside a labelled interval: [(label, id, raw, inp)]."""
    log = read_camera_log(run)
    return [(lab, f, log['raw'][f], log['inp'][f])
            for lab, ids in labelled_intervals(log) for f in ids if f in log['raw'] and f in log['inp']]


def read_benchmark_log(name=BENCH_LOG):
    """Board benchmark on the 500 images: arrays label, pred, q (top int8 output)."""
    txt = (LOGS / name).read_text(errors='ignore')
    lab, pred, q = (np.zeros(500, int) for _ in range(3))
    for m in re.finditer(r'\[PRED\] idx=(\d+) label=(\d+) pred=(\d+) q=(-?\d+)', txt):
        i = int(m[1]); lab[i], pred[i], q[i] = int(m[2]), int(m[3]), int(m[4])
    return lab, pred, q


def benchmark_images():
    """The 500 benchmark images stored in the firmware (mnist_test.h): images (500,32,32) 0-255, labels."""
    h = BENCH_HEADER.read_text()
    def arr(name):
        body = re.search(name + r'\[[^\]]*\](?:\[[^\]]*\])?\s*=\s*\{(.*?)\};', h, re.S).group(1)
        return np.array([int(v) for v in re.findall(r'\d+', body)])
    return arr('mnist_test_img').reshape(500, 32, 32), arr('mnist_test_lbl')

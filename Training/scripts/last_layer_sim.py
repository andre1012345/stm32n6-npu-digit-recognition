"""Training the last layer on the board, simulated on the PC (development step before the firmware).

The baseline int8 network is cut in two:
  frozen part   (runs on the NPU): image -> 64 features, i.e. the input of the last dense layer;
  last layer    (would run on the CPU, float): 64 features -> 10 logits -> softmax, starting from the baseline weights.
The last layer is then trained online, one labelled camera frame at a time, as the board would do when the tester
presses the key of the digit shown. Gradient of the cross-entropy: dW = f (p - y), db = p - y. Float32, as on the CPU.
Options (from the review of 14/12): blank sheet trained towards the uniform distribution (no digit) instead of skipped;
normalised step lr / (|f|^2 + 1); sheets in mixed order instead of one test after the other.

Data (all already used during development):
  adaptation = dumped frames of the camera tests of 04/12 (daylight, ceiling, shadow), in recording order;
  evaluation = dumped frames of the session of 11/12 (ceiling, shadow), recorded later with the same sheets;
  forgetting = the 500 MNIST benchmark images of the board.
Usage: python last_layer_sim.py      -> table on screen and ../results/last_layer_training/sim_grid.csv
"""
import csv, sys
from pathlib import Path
import numpy as np
import onnx, onnxruntime as ort

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib.config import MODEL_INT8, CAMERA_RUNS, THRESHOLD, RESULTS
from lib.logs import dumped_frames, benchmark_images
from lib.preprocess import preprocess

OUT = RESULTS / 'last_layer_training'
FEAT = 'functional_1/dense_1/Relu:0_DequantizeLinear_Output'            # input of the last layer
W_NAME = 'functional_1/output_1/Cast/ReadVariableOp:0_DequantizeLinear_Output'
B_NAME = 'functional_1/output_1/BiasAdd/ReadVariableOp:0'
ADAPT_RUNS = [CAMERA_RUNS['daylight'], CAMERA_RUNS['ceiling'], CAMERA_RUNS['shadow']]
EVAL_RUNS = {'ceiling 11/12': '2026-12-11_B3_2_ceiling.log', 'shadow 11/12': '2026-12-11_B3_3_shadow.log'}


def frozen_part():
    """Session that returns (features, last-layer weights, full int8 output) from the baseline model."""
    m = onnx.load(str(MODEL_INT8))
    for name in (FEAT, W_NAME, B_NAME):
        m.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    opt = ort.SessionOptions(); opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    s = ort.InferenceSession(m.SerializeToString(), opt)
    def run(images):                                   # images (N,32,32) 0-255, as the firmware feeds them
        x = np.repeat((np.asarray(images, np.float32) / 255)[..., None], 3, axis=-1)
        out, f, w, b = s.run(['output', FEAT, W_NAME, B_NAME], {s.get_inputs()[0].name: x})
        return f.astype(np.float32), w.astype(np.float32), b.astype(np.float32), out
    return run


def softmax(z):
    z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)


def camera(run_name):
    """Dumped frames of one run: features, labels (-1 = blank sheet), interval id."""
    fr = dumped_frames(run_name)
    x = np.asarray(preprocess(np.stack([f[2] for f in fr]).astype(np.float32)))
    if x.max() <= 1: x = x * 255
    lab = np.array([int(f[0]) if str(f[0]).isdigit() else -1 for f in fr])
    iv = np.cumsum(np.r_[1, np.diff(lab) != 0])        # consecutive frames of the same label = one sheet
    return np.clip(np.rint(x), 0, 255), lab, iv


def evaluate(W, b, F, lab):
    p = softmax(F @ W + b); pred = p.argmax(1); ans = p.max(1) >= THRESHOLD
    d = lab >= 0
    ok = d & ans & (pred == lab); wrong = d & ans & (pred != lab)
    rec = [k for k in range(10) if (lab == k).any() and ok[lab == k].sum() * 2 > (lab == k).sum()]
    lost = ''.join(str(k) for k in range(10) if (lab == k).any() and k not in rec)
    return dict(digits=len(rec), lost=lost or '-', n_digits=len(set(lab[d])), correct=int(ok.sum()), wrong=int(wrong.sum()),
                frames=int(d.sum()), blank_answered=int((ans & ~d).sum()), blanks=int((~d).sum()))


def adapt(W, b, F, lab, iv, lr, cap, policy, blank=False, norm=False, order=None):
    """One pass over the adaptation stream; at most `cap` updates per sheet.
    blank: blank-sheet frames (label -1) are trained towards the uniform distribution (only if answered, for on_error).
    norm: step lr / (|f|^2 + 1) instead of lr.  order: permutation of the sheets (None = recording order)."""
    W, b = W.copy(), b.copy(); used = {}; n = 0
    idx = np.arange(len(lab))
    if order is not None:
        sheets = np.unique(iv)[order]
        idx = np.concatenate([np.where(iv == s)[0] for s in sheets])
    for i in idx:
        f, y, s = F[i], lab[i], iv[i]
        if (y < 0 and not blank) or used.get(s, 0) >= cap: continue
        p = softmax(f @ W + b)
        if y >= 0:
            if policy == 'on_error' and p.argmax() == y and p.max() >= THRESHOLD: continue
            g = p.copy(); g[y] -= 1
        else:
            if policy == 'on_error' and p.max() < THRESHOLD: continue
            g = p - 0.1
        step = lr / (f @ f + 1) if norm else lr
        W -= step * np.outer(f, g); b -= step * g
        used[s] = used.get(s, 0) + 1; n += 1
    return W, b, n


def diagnostics(run, W0, b0, W, b, FE):
    """What happens to the 7 and to the blank sheet (numbers quoted in the README)."""
    for k, (F, l) in FE.items():
        for name, (w, bb) in {'baseline': (W0, b0), 'adapted': (W, b)}.items():
            p = softmax(F @ w + bb); ans = p.max(1) >= THRESHOLD
            seven = ['abstain' if not a else str(c) for c, a in zip(p[l == 7].argmax(1), ans[l == 7])]
            print(f'  {k:14s} {name:9s} 7: {dict(sorted({o: seven.count(o) for o in set(seven)}.items()))}, '
                  f'median p(7) {np.median(p[l == 7, 7]):.2f} | blank answered {int(ans[l < 0].sum())}/{int((l < 0).sum())} '
                  f'as {p[l < 0].argmax(1)[ans[l < 0]].tolist()}')


def main():
    run = frozen_part()
    # check: the cut reproduces the full int8 network
    img, lab_b = benchmark_images()
    Fb, W0, b0, out = run(img)
    p = softmax(Fb @ W0 + b0)
    print(f'check: same digit as the full int8 network on {(p.argmax(1) == out.argmax(1)).sum()}/500 benchmark images, '
          f'max probability difference {np.abs(p - out).max():.3f} (the full network also rounds the output to 1/255)')
    mnist = lambda W, b: int(((Fb @ W + b).argmax(1) == lab_b).sum())

    A = [camera(r) for r in ADAPT_RUNS]
    FA = np.concatenate([run(x)[0] for x, _, _ in A]); LA = np.concatenate([l for _, l, _ in A])
    IA = np.concatenate([iv + 1000 * k for k, (_, _, iv) in enumerate(A)])
    E = {k: camera(r) for k, r in EVAL_RUNS.items()}
    FE = {k: (run(x)[0], l) for k, (x, l, _) in E.items()}
    print(f'features: median {np.median(FA):.2f}, max {FA.max():.1f}; ')
    print(f'adaptation: {int((LA >= 0).sum())} digit frames, {len(set(IA[LA >= 0]))} sheets; '
          + ', '.join(f'evaluation {k}: {len(l)} frames' for k, (_, l) in FE.items()))

    rows = []
    def record(name, lr, cap, policy, W, b, n):
        r = dict(setting=name, lr=lr, cap=cap, policy=policy, updates=n, mnist_500=mnist(W, b))
        for k, (F, l) in FE.items():
            e = evaluate(W, b, F, l)
            r[f'{k}: digits'] = f"{e['digits']}/{e['n_digits']} (lost {e['lost']})"; r[f'{k}: wrong'] = f"{e['wrong']}/{e['frames']}"
            r[f'{k}: correct'] = f"{e['correct']}/{e['frames']}"; r[f'{k}: blank'] = f"{e['blank_answered']}/{e['blanks']}"
        rows.append(r)
    record('baseline (no training)', 0, 0, '-', W0, b0, 0)
    for policy in ('always', 'on_error'):
        for lr in (0.001, 0.003, 0.01, 0.03):
            for cap in (1, 3, 10):
                W, b, n = adapt(W0, b0, FA, LA, IA, lr, cap, policy)
                record('adapted', lr, cap, policy, W, b, n)
    # variants suggested by the review, at the setting chosen above (on_error, cap 3)
    for name, kw, lrs in [('+ blank', dict(blank=True), (0.003, 0.01)),
                          ('+ normalised step', dict(norm=True), (0.03, 0.1, 0.3)),
                          ('+ blank + normalised', dict(blank=True, norm=True), (0.03, 0.1, 0.3))]:
        for lr in lrs:
            W, b, n = adapt(W0, b0, FA, LA, IA, lr, 3, 'on_error', **kw)
            record(name, lr, 3, 'on_error', W, b, n)
    # mixed order of the sheets: 5 random orders, setting on_error lr 0.003 cap 3
    rng = np.random.default_rng(0); nsh = len(np.unique(IA))
    for k in range(5):
        W, b, n = adapt(W0, b0, FA, LA, IA, 0.003, 3, 'on_error', order=rng.permutation(nsh))
        record(f'mixed order {k}', 0.003, 3, 'on_error', W, b, n)
    print('diagnostics, on_error lr 0.003 cap 3:')
    W, b, _ = adapt(W0, b0, FA, LA, IA, 0.003, 3, 'on_error'); diagnostics(run, W0, b0, W, b, FE)
    print('diagnostics, same + blank:')
    W, b, _ = adapt(W0, b0, FA, LA, IA, 0.003, 3, 'on_error', blank=True); diagnostics(run, W0, b0, W, b, FE)
    f1, f7 = FA[LA == 1], FA[LA == 7]
    print(f'features of the real 1 and 7 (adaptation frames): distance between means {np.linalg.norm(f1.mean(0) - f7.mean(0)):.2f}, '
          f'spread {np.linalg.norm(f1 - f1.mean(0), axis=1).mean():.2f} / {np.linalg.norm(f7 - f7.mean(0), axis=1).mean():.2f}')
    keys = list(rows[0])
    with open(OUT / 'sim_grid.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    show = ['setting', 'policy', 'lr', 'cap', 'updates', 'mnist_500'] + [k for k in keys if k.endswith(('digits', 'wrong', 'blank'))]
    print(' | '.join(show))
    for r in rows: print(' | '.join(str(r[k]) for k in show))


if __name__ == '__main__':
    main()

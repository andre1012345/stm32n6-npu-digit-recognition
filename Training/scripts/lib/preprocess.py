"""Pre-processing mode 1 of the firmware (Preprocess() in Application/Src/main.c), in Python.

Local background subtraction: inverted luminance minus its 13x13 local mean; residuals below 0.06 -> 0;
3-px empty frame; stretch so that 70 % of the largest residual -> full ink; flat scene (max < 0.05) -> black.
Same parameters and float32 arithmetic as the firmware. Checked against the board in stress_test.py (results/shadow_stress_test/).
"""
import numpy as np

BG_RADIUS = 6          # 13x13 window
MIN_CONTRAST = 0.06
STRETCH = 0.7
BORDER = 3
FLAT = 0.05

_N = 32
_i = np.arange(_N)
_LO = np.maximum(0, _i - BG_RADIUS)
_HI = np.minimum(_N - 1, _i + BG_RADIUS)
_AREA = ((_HI - _LO + 1)[:, None] * (_HI - _LO + 1)[None, :]).astype(np.float32)


def preprocess(gray):
    """gray: camera luminance 0-255, shape (32, 32) or (N, 32, 32) -> network input uint8 0-255, same shape."""
    g = np.asarray(gray, dtype=np.float32)
    single = g.ndim == 2
    if single:
        g = g[None]
    val = (np.float32(255.0) - g) / np.float32(255.0)
    n = val.shape[0]
    integ = np.zeros((n, _N + 1, _N + 1), dtype=np.float32)          # integral image, as in the firmware
    integ[:, 1:, 1:] = np.cumsum(np.cumsum(val, axis=2, dtype=np.float32), axis=1, dtype=np.float32)
    s = (integ[:, (_HI + 1)[:, None], (_HI + 1)[None, :]] - integ[:, _LO[:, None], (_HI + 1)[None, :]]
         - integ[:, (_HI + 1)[:, None], _LO[None, :]] + integ[:, _LO[:, None], _LO[None, :]])
    d = val - s / _AREA
    d[d < MIN_CONTRAST] = 0
    d[:, :BORDER, :] = 0; d[:, -BORDER:, :] = 0; d[:, :, :BORDER] = 0; d[:, :, -BORDER:] = 0
    dmax = d.reshape(n, -1).max(1)
    scale = np.where(dmax < FLAT, np.float32(0.0),
                     np.float32(1.0) / (np.float32(STRETCH) * np.maximum(dmax, np.float32(1e-6))))
    v = np.minimum(d * scale[:, None, None], np.float32(1.0))
    out = (v * np.float32(255.0)).astype(np.uint8)                   # truncation, as (uint8)(v*255.0f)
    return out[0] if single else out

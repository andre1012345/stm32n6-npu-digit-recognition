"""Synthetic shadows for the stress test of B1 (TEST generator: do not reuse it for training).

A shadow multiplies the camera luminance by (1 - c * m), where c is the contrast (0 = no shadow,
0.6 = the shadow area keeps 40 % of the light) and m is a mask in [0, 1] with a linear ramp of
width w pixels at its border (w = 0: sharp border).
Shapes: 'edge' (half-plane), 'corner' (quarter-plane, like the corner of the board), 'band' (stripe).
"""
import numpy as np

H = W = 32
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32) + 0.5
C = 16.0


def _ramp(signed_dist, w):
    """signed_dist > 0 inside the shadow; w = ramp width in pixels."""
    if w <= 0:
        return (signed_dist > 0).astype(np.float32)
    return np.clip(0.5 + signed_dist / w, 0, 1).astype(np.float32)


def _halfplane_dist(angle_deg, offset):
    t = np.deg2rad(angle_deg)
    nx, ny = np.cos(t), np.sin(t)
    return (XX - C) * nx + (YY - C) * ny - offset


def shapes():
    """Fixed list of (name, params) covering orientations and positions."""
    out = []
    for a in range(0, 360, 30):
        for off in (-8, -4, 0, 4, 8):
            out.append(('edge', (a, off)))
    for a in (0, 90, 180, 270):
        for cx in (-6, 0, 6):
            for cy in (-6, 0, 6):
                out.append(('corner', (a, cx, cy)))
    for a in range(0, 180, 30):
        for off in (-6, 0, 6):
            for width in (6, 10):
                out.append(('band', (a, off, width)))
    return out


def mask(shape, w):
    name, p = shape
    if name == 'edge':
        return _ramp(_halfplane_dist(p[0], p[1]), w)
    if name == 'corner':
        a, cx, cy = p
        d1 = _halfplane_dist(a, cx)
        d2 = _halfplane_dist(a + 90, cy)
        return _ramp(np.minimum(d1, d2), w)
    if name == 'band':
        a, off, width = p
        d = width / 2 - np.abs(_halfplane_dist(a, off))
        return _ramp(d, w)
    raise ValueError(name)


def apply(gray, m, c):
    return np.clip(np.asarray(gray, np.float32) * (1 - c * m), 0, 255)

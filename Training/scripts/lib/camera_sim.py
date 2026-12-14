"""Training-time simulation of what the camera and the firmware give the network (experiment B3).

An MNIST image (ink = 1, paper = 0) is turned into a camera-like luminance image (dark ink on light paper,
with a little vignetting), optionally darkened by a random shadow and disturbed by Gaussian noise, and then
passed through the firmware pre-processing (preprocess.py). The network is trained on the result, i.e. on
the same kind of input it receives on the board.

The shadows here are the TRAINING generator: curved borders and soft corners with random parameters.
They are deliberately different from the TEST generator (shadows.py: straight borders, exact corners and
bands on a fixed grid), so that the stress test does not just measure how well the network learnt it.
"""
import numpy as np
from .preprocess import preprocess

N = 32
YY, XX = np.mgrid[0:N, 0:N].astype(np.float32) + 0.5
R2 = ((XX - N / 2) ** 2 + (YY - N / 2) ** 2) / (N / 2) ** 2      # squared distance from the centre, 1 at the edge


def render(ink, rng):
    """ink: (n, 32, 32) in [0, 1] -> camera-like luminance 0-255."""
    n = len(ink)
    paper = rng.uniform(110, 200, (n, 1, 1))                 # paper brightness, as in the camera tests
    ratio = rng.uniform(0.25, 0.55, (n, 1, 1))               # ink brightness / paper brightness
    vignet = 1 - rng.uniform(0, 0.12, (n, 1, 1)) * R2        # darker corners (about 0.09 measured)
    return paper * (1 - ink * (1 - ratio)) * vignet


def _border(rng, n):
    """Signed distance (pixels) to a random curved border; > 0 on the shadow side."""
    a = rng.uniform(0, 2 * np.pi, (n, 1, 1))
    off = rng.uniform(-10, 10, (n, 1, 1))
    amp = rng.uniform(0, 4, (n, 1, 1))                       # how curved the border is
    freq = rng.uniform(0.1, 0.4, (n, 1, 1))
    ph = rng.uniform(0, 2 * np.pi, (n, 1, 1))
    u = (XX - N / 2) * np.cos(a) + (YY - N / 2) * np.sin(a)  # across the border
    v = -(XX - N / 2) * np.sin(a) + (YY - N / 2) * np.cos(a) # along the border
    return u - off + amp * np.sin(freq * v + ph), a


def shadow_mask(rng, n):
    """(n, 32, 32) masks in [0, 1]: a curved border, or (40 %) the intersection of two, a soft corner."""
    d1, a = _border(rng, n)
    d2, _ = _border(rng, n)
    corner = rng.random((n, 1, 1)) < 0.4
    d = np.where(corner, np.minimum(d1, d2), d1)
    w = rng.uniform(0, 4, (n, 1, 1))                         # blur of the border, 0 = sharp
    return np.clip(0.5 + d / np.maximum(w, 1e-3), 0, 1)


def camera_batch(ink, rng, shadow_prob=0.0, noise_sigma=0.0):
    """ink (n, 32, 32) in [0, 1] -> network inputs (n, 32, 32) in [0, 1], as on the board."""
    g = render(ink, rng)
    if shadow_prob > 0:
        has = rng.random((len(g), 1, 1)) < shadow_prob
        c = rng.uniform(0.05, 0.7, (len(g), 1, 1)) * has      # contrast, 0 for images without shadow
        g = g * (1 - c * shadow_mask(rng, len(g)))
    if noise_sigma > 0:
        g = g + rng.normal(0, noise_sigma * 255, g.shape)
    return preprocess(np.clip(g, 0, 255)).astype(np.float32) / 255

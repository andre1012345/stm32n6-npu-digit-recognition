"""The int8 network on the PC, reference execution of ONNX Runtime (graph optimisations off).

This is what the board's CPU computes bit for bit (experiment A1), and gives the same digit as the NPU.
"""
import numpy as np
import onnxruntime as ort
from .config import MODEL_INT8

_opt = ort.SessionOptions()
_opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
_sessions = {}


def predict(images, model=MODEL_INT8):
    """images: (N, 32, 32) network inputs 0-255 (as the firmware feeds them) -> probabilities (N, 10).
    model: path of an int8 ONNX model (default: the model of the thesis)."""
    if model not in _sessions:
        _sessions[model] = ort.InferenceSession(str(model), _opt)
    session = _sessions[model]
    images = np.asarray(images)
    out = []
    for i in range(0, len(images), 4096):
        x = np.repeat((images[i:i + 4096].astype(np.float32) / 255)[..., None], 3, axis=-1)
        out.append(session.run(None, {session.get_inputs()[0].name: x})[0])
    return np.concatenate(out)

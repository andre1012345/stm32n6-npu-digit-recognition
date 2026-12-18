"""int8 post-training quantisation with ONNX Runtime, same settings as notebooks/quantize_baseline.ipynb
(QDQ, per-channel int8 weights, int8 activations, MinMax calibration)."""
import numpy as np
import onnx
from onnx import numpy_helper
from onnxruntime.quantization import (quantize_static, QuantFormat, QuantType,
                                      CalibrationMethod, CalibrationDataReader)
from onnxruntime.quantization.shape_inference import quant_pre_process


class _Calibration(CalibrationDataReader):
    def __init__(self, images):
        self.batches = iter([{'input': img[None].astype(np.float32)} for img in images])

    def get_next(self):
        return next(self.batches, None)


def quantize(float_path, calib_images, out_path):
    """calib_images: (n, 32, 32, 3) float32 in [0, 1], as the network sees them."""
    pre_path = str(out_path).replace('.onnx', '_pre.onnx')
    quant_pre_process(str(float_path), pre_path)
    quantize_static(pre_path, str(out_path), _Calibration(calib_images),
                    quant_format=QuantFormat.QDQ, per_channel=True,
                    weight_type=QuantType.QInt8, activation_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax)


def io_quantisation(path):
    """(scale, zero point) of the first QuantizeLinear (input) and of the last one (output).
    Both are 1/255 and -128 in the ONNX model; the network compiled for the NPU re-quantises the output with 1/256
    (STAI_NETWORK_OUT_1_SCALES), which the firmware reads from the generated code."""
    g = onnx.load(str(path)).graph
    init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    q = [n for n in g.node if n.op_type == 'QuantizeLinear']
    pick = lambda n: (float(init[n.input[1]]), int(init[n.input[2]]))
    return pick(q[0]), pick(q[-1])

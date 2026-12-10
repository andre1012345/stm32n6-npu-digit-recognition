"""Paths and constants used by every experiment."""
from pathlib import Path

TRAINING = Path(__file__).resolve().parents[1]
REPO = TRAINING.parent
LOGS = REPO / 'Doc' / 'logs'
MODEL_INT8 = TRAINING / 'model_2026-12_adjusted' / 'mnist_cnn_32x32_int8.onnx'
BENCH_HEADER = REPO / 'Application' / 'Inc' / 'mnist_test.h'

THRESHOLD = 0.75      # confidence threshold of the firmware (answer only if top probability >= 0.75)
TRIM = 6              # frames excluded at each end of a labelled interval in the camera tests

CAMERA_RUNS = {       # camera tests of 04/12/2026 used in the thesis
    'daylight': '2026-12-04_paper_3_daylight.log',
    'ceiling':  '2026-12-04_paper_4_lamp.log',
    'shadow':   '2026-12-04_paper_5_shadow.log',
}
BENCH_LOG = '2026-12-02_bench_model2026-12_allpred.log'

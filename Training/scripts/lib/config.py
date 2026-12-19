"""Paths and constants used by every script."""
from pathlib import Path

TRAINING = Path(__file__).resolve().parents[2]      # Training/ (this file: Training/scripts/lib/config.py)
REPO = TRAINING.parent
LOGS = REPO / 'Doc' / 'logs'
MODELS = TRAINING / 'models'
RESULTS = TRAINING / 'results'
THESIS = REPO.parent / 'thesis'                    # thesis repository, next to this one (optional)
FIGURES = THESIS / 'figures' if THESIS.is_dir() else RESULTS / 'figures'   # where the thesis figures are written
FIGURES.mkdir(parents=True, exist_ok=True)
MODEL_INT8 = MODELS / 'baseline' / 'mnist_cnn_32x32_int8.onnx'          # baseline model (chapters 4-5)
MODEL_SHADOW_TRAINED = MODELS / 'shadow_trained' / 'model_int8.onnx'   # trained with synthetic shadows (Section 7.2)
BENCH_HEADER = REPO / 'Application' / 'Inc' / 'mnist_test.h'

THRESHOLD = 0.75      # confidence threshold of the firmware (answer only if top probability >= 0.75)
TRIM = 6              # frames excluded at each end of a labelled interval in the camera tests

CAMERA_RUNS = {       # camera tests of 04/12/2026 used in the thesis
    'daylight': '2026-12-04_paper_3_daylight.log',
    'ceiling':  '2026-12-04_paper_4_lamp.log',
    'shadow':   '2026-12-04_paper_5_shadow.log',
}
BENCH_LOG = '2026-12-02_bench_model2026-12_allpred.log'

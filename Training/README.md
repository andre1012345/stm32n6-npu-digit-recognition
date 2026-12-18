# Training – models, notebooks, scripts and results

Everything that runs on the PC: training, quantisation, compilation for the NPU, and the analysis that produces every
number and figure of the thesis. The firmware is in `../Application/`.

```
Training/
├── models/      baseline/, shadow_trained/, feature_extractor/ – each with npu/ = the code compiled for the NPU
├── notebooks/   training, quantisation and the analysis of the board logs (Jupyter / Colab)
├── scripts/     Python and .bat scripts; lib/ = shared code; st_config/ = configuration files of the ST tools
└── results/     one folder per experiment, with a README.md, csv files, figures and the printed outputs
```

**Reproduce the thesis in one command:** from `scripts/`, `python reproduce.py`. It regenerates every number and data
figure and ends by saying whether any text output changed (`--full` also recomputes the stress test, a few minutes).
The map from each number of the thesis to the file that produces it is `thesis/VERIFY.md`.

## The three models

| Model | What it is | Folder | Thesis |
|---|---|---|---|
| **baseline** | the network trained on MNIST; the one in `../Model/` in git | `models/baseline/` | Chapters 4–6 |
| **shadow_trained** | the same network, trained also on images with synthetic shadows | `models/shadow_trained/` | Section 7.2 |
| **feature_extractor** | the baseline without its last layer (for the NPU) + `last_layer.h` (the last layer for the CPU, trainable on the board) | `models/feature_extractor/` | Section 7.3 |

To run one of them on the board: `select_model.bat` in the repository root.

## From training to the board

| Step | Tool | Input → output |
|---|---|---|
| 1. Training | Colab, `notebooks/train_baseline.ipynb` | MNIST → `models/baseline/` |
| 2. int8 quantisation, per channel | ONNX Runtime, `notebooks/quantize_baseline.ipynb` | float ONNX → int8 ONNX (QDQ) |
| 3. Compilation for the NPU | ST Edge AI Core 4.0, `scripts/compile_npu.bat` | int8 ONNX → `models/<name>/npu/` |
| 4. Installation | `../select_model.bat` (uses `scripts/install_model.bat`) | `models/<name>/npu/` → `../Model/`, then build and `flash.ps1 -Weights` |

The compilation runs locally because the NPU runtime in the project (`Middlewares/stedgeai-lib`) is version 4.0 and the
generated code must match it. `scripts/ws/` is a temporary folder of the ST tools, excluded from git.

## Notebooks

| File | What it does | Thesis |
|---|---|---|
| `data_audit.ipynb` | checks on the data before training: splits, class balance, digits reaching the border | 4.1 |
| `train_baseline.ipynb` | training of the baseline (Colab), choice of the threshold, ONNX export and calibration set | 4.2 |
| `quantize_baseline.ipynb` | int8 quantisation, float vs int8 on the 10 000 test images | 6.1 |
| `board_analysis.ipynb` | from the raw board logs to the numbers: board vs PC, timing, pre-processing, camera tests | 6.2–6.5 |
| `train_shadow.ipynb` | training with synthetic shadows (Colab) | 7.2 |

## Scripts (from `scripts/`)

| File | What it does |
|---|---|
| `reproduce.py [--full]` | runs every script below that produces a number or a figure of the thesis, and compares the outputs with the previous run |
| `thesis_statistics.py` | intervals and tests of every comparison of the thesis, with a self-test → `results/thesis_statistics.md` |
| `camera_figures.py` | figures of the camera tests (Section 6.5) → `../../thesis/figures/` |
| `preprocess_steps.py` | figure of the pre-processing steps on two real frames (Section 4.4) → `../../thesis/figures/` |
| `stress_test.py [--model ...]` | stress test with synthetic shadows (Section 7.1) → `results/shadow_stress_test/` |
| `compare_stress_test.py shadow_trained` | baseline vs shadow-trained in the stress test (Section 7.2) → `results/shadow_training/` |
| `board_test.py <log>` | a camera session: the answers of the board, and the same frames on the PC with both models (Section 7.2) |
| `digit_stats.py` | real digits vs MNIST: lost frames, brightness, size of the digits (Section 7.2) |
| `b4_board_results.py` | last-layer training on the board (Section 7.3) → `results/last_layer_training/board_results.*` and its figure |
| `make_feature_extractor.py` | splits the baseline: the part for the NPU + the last layer for the CPU → `models/feature_extractor/` |
| `last_layer_sim.py` | PC simulation of the last-layer training, run before the test on the board → `results/last_layer_training/` |
| `compile_npu.bat <model>` | compiles a model for the NPU (ST Edge AI Core 4.0) → `models/<model>/npu/` |
| `install_model.bat <model>` | copies a compiled model into `../Model/` (called by `../select_model.bat`) |
| `run_cpu_validation.bat`, `run_cpu_timing.bat` | the baseline on the CPU alone, without the NPU (ST project CM55_Validation) → `results/cpu_vs_npu/` (Section 6.2) |
| `log_quickcheck.py <log>` | quick check of a log during a session (counts per sheet, UPD, BEN); not used for the numbers of the thesis |

`scripts/lib/`: `config.py` (paths, threshold, logs used), `logs.py` (reading the board logs), `network.py` (the int8
network on the PC, reference execution), `preprocess.py` (the pre-processing of the firmware, in Python, identical),
`shadows.py` (shadows for the stress test), `camera_sim.py` (camera-like images and shadows for training),
`quantize.py` (quantisation helpers).

## Results

| Folder | Experiment | Thesis |
|---|---|---|
| `results/cpu_vs_npu/` | the same network on the CPU instead of the NPU | 6.2 |
| `results/shadow_stress_test/` | how dark a shadow must be before the system fails | 7.1 |
| `results/shadow_training/` | training with synthetic shadows, test on the board | 7.2 |
| `results/last_layer_training/` | training the last layer on the board: PC simulation and board session | 7.3 |
| `results/reproduce/` | printed output of every step of `reproduce.py` | – |

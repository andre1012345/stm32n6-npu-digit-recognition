# MNIST Digit Recognition on STM32N6570-DK

Real-time handwritten digit recognition (0–9) running entirely on the **STM32N6570-DK**: the IMX335 camera captures the scene, a preprocessing step in C cleans the image, and a small int8 CNN classifies it on the **Neural-ART NPU** in 0.12 ms. The result is shown on the LCD and printed over UART.

**Status (2026-12-18):** complete, and measured for the MSc thesis *Measuring Accuracy Losses along the Deployment Chain
of a CNN on the STM32N6* (repository `thesis/`). Quantisation and the NPU lose nothing measurable; the losses come from the
camera images, and a shadow on the sheet breaks the system. Two remedies are tested: a network retrained with synthetic
shadows, and the last layer trained on the board itself.

**Reproduce every number and figure of the thesis:** `pip install -r Training/requirements.txt`, then
`cd Training\scripts` → `python reproduce.py`.

What this reproduces, and what it cannot:
- **reproduced from the files in this repository:** every number and data figure of the thesis, from the recorded board
  logs (`Doc/logs/`), the models (`Training/models/`) and the outputs of the notebooks. Figures go to
  `Training/results/figures/` (or into the thesis repository, if it is next to this one);
- **not reproduced automatically:** the physical sessions in front of the camera and the runs on the board. They are
  documented by their raw logs and can be repeated with the protocol below, but a new session gives new frames;
- **depends on the PC:** only the ONNX Runtime execution with its optimisations on (one line of
  `Training/notebooks/board_analysis.ipynb`); every result of the thesis uses the reference execution, which does not.

The map from each number of the thesis to the file that produces it (`VERIFY.md`) is in the thesis repository.

---

## Where to find things

| I want to… | Go to |
|---|---|
| Reproduce the results of the thesis | [`Training/scripts/reproduce.py`](Training/scripts/reproduce.py); the map of every number is `thesis/VERIFY.md` |
| See which log belongs to which test | [`Doc/logs/README.md`](Doc/logs/README.md) |
| Read or change the firmware | [`Application/Src/main.c`](Application/Src/main.c) (map of the modules at the top); every setting in [`Application/Inc/app_settings.h`](Application/Inc/app_settings.h) |
| Switch the network the board runs | [`select_model.bat`](select_model.bat) — see *Choose the model* below |
| Train, quantise and compile a model | [`Training/README.md`](Training/README.md) — notebooks, `scripts/compile_npu.bat` |
| Flash the board | [`flash.ps1`](flash.ps1) |
| Record a test | [`start_log.bat`](start_log.bat) `<name>` — opens PuTTY with the log already set |
| Read ST's original documentation | [`Doc/ST-reference/`](Doc/ST-reference) |

```
03_STM32N6570-DK/
├── Application/          firmware
│   ├── Inc/app_settings.h  every setting, with the value used in the thesis
│   ├── Src/main.c          start-up and camera loop: capture → pre-processing → NPU → decision → display and log
│   ├── Src/preprocess.c    camera image → MNIST-like network input
│   ├── Src/nn.c            network on the NPU, probabilities and decision
│   ├── Src/last_layer_training.c   last layer on the CPU, trained on the board (feature_extractor model)
│   ├── Src/benchmark.c     benchmark mode on the 500 MNIST images of Inc/mnist_test.h
│   ├── Src/display.c, serial_log.c, timing.c   display, serial log, time measurement
│   ├── Src/hardware.c      start-up of the board (code of the ST example, unchanged)
│   └── STM32CubeIDE/       CubeIDE project (build output in Debug/)
├── Model/                network the firmware is built with (select_model.bat)
├── Training/             models, notebooks, scripts and results of the experiments (Training/README.md)
├── FSBL/                 first-stage bootloader (flashed once)
├── Doc/
│   ├── logs/               raw UART logs of every test, with an index; discarded/ = not used, with the reason
│   └── ST-reference/       ST documentation of the original template
├── Middlewares/, STM32Cube_FW_N6/   ST libraries (do not edit)
├── select_model.bat      chooses the network: baseline, shadow_trained or feature_extractor
├── flash.ps1             one-command flashing script
└── start_log.bat         opens PuTTY on the board with a named log in Doc\logs
```

---

## From a fresh clone to a running board

### What you need

| | |
|---|---|
| Board | **STM32N6570-DK** with the **IMX335 camera module** connected (flat cable to the camera connector) |
| PC | Windows, USB-C cable (data, not charge-only) |
| STM32CubeIDE | tested with **2.1.1** |
| STM32CubeProgrammer | **≥ 2.18**, installed in the **default path** `C:\Program Files\STMicroelectronics\STM32Cube\STM32CubeProgrammer` — used by `flash.ps1` *and* by the build to sign the binary |
| Serial terminal | PuTTY or the CubeIDE terminal |

### Boot switches

| Mode | BOOT0 | BOOT1 | Used for |
|---|---|---|---|
| **Boot from flash** | left (L) | left (L) | normal operation |
| **DEV mode** | left (L) | **right (H)** | flashing and debugging |

| Boot from flash | DEV mode |
|---|---|
| ![Boot from flash](Doc/ST-reference/_htmresc/STM32N6570-DK_Boot_from_flash.png) | ![DEV mode](Doc/ST-reference/_htmresc/STM32N6570-DK_Dev_mode.png) |

The switches are read only at power-up: **unplug and replug USB after every change** (the reset button is not enough).

### 1. Get the code

```powershell
git clone https://github.com/andre1012345/stm32n6-npu-digit-recognition.git C:\Dev\stm32n6-npu-digit-recognition
```

Use a short path without spaces: Windows has a 260-character path limit and the ST libraries are deeply nested.

### 2. Import the project in STM32CubeIDE

1. **File → Import… → General → Existing Projects into Workspace → Next**.
2. *Select root directory*: `<clone>\Application\STM32CubeIDE`.
3. Tick `STM32N6570-DK_GettingStarted_ImageClassification`. Leave **"Copy projects into workspace" unticked** — the project must stay in the clone, `flash.ps1` looks for the binary there.
4. **Finish**.

If CubeIDE says the project "already exists in the workspace", remove the old entry first (right-click → Delete, **without** "Delete project contents on disk").

### 3. Build

Right-click the project → **Build Project**. The post-build step signs the image and produces
`Application/STM32CubeIDE/Debug/Project_sign.bin`. The console must end with `Build Finished. 0 errors`.

### 4. Flash

Set the board to **DEV mode** (BOOT1 right), connect USB to **CN6** (ST-LINK), replug. Close STM32CubeProgrammer if it is open. PowerShell in the clone folder:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\flash.ps1 -Weights    # new or erased board: bootloader + application + model weights (~30 s)
.\flash.ps1 -AppOnly    # later, after a code change: application only
```

Each of the three steps must report `File download complete`.

### 5. Run

Set the switches to **boot from flash** (both left) and replug USB. Open the ST-LINK serial port (Device Manager → *Ports* → *STLink Virtual COM Port*), **115200** baud, 8N1:

```
[HW] UART OK … [HW] XSPI NOR OK
MNIST Digit Classification - STM32N6570-DK
LOG,0,threshold=0.75,dump=1
FRM,1,3,0.996,1,119        frame, digit, probability, answered, NPU time in µs
```

The display shows the camera image with the framing guide, the decision (the digit, or `?` when the system abstains)
and the 32×32 image the network receives. The format of every log line is in `Application/Inc/serial_log.h`.

### Alternative: run from the debugger (no flash write)

Useful while developing. The weights must already be in flash (step 4 with `-Weights`, once).
Board in **DEV mode**, replug → right-click `STM32N6570-DK_GettingStarted_ImageClassification.launch` → **Debug As** → **STM32 C/C++ Application** → the program stops at `main()` → **Resume (F8)**. The application runs from RAM and is lost at power-off.

### Using it

Hold a digit (dark ink on white) **10–15 cm** from the camera:

- the digit must be centred and **fully inside the frame**, with only white paper/screen around it — a paper border or monitor edge in view is read as an extra stroke (e.g. 7 → 3);
- keep the camera still (rest the board against something);
- below a probability of 0.75 the system does not answer and shows `?`: this is normal on an empty or moving scene.

---

## How to run a measured test

The camera protocol of the thesis (Chapter 5):

1. **Bench:** board upright, sheet fixed to a box about 8 cm away, digit inside the guide box shown on the display.
   Never hold the sheet by hand.
2. **Log:** `start_log.bat <name>` → `Doc\logs\<date>_<name>.log`; it refuses to overwrite an existing log.
3. **Labels:** for each sheet, press the digit key (`w` for a blank sheet), wait about 10 s, press `x` (pause), then change
   the sheet. Frames between `x` and the next key carry no label.
4. **Other keys, only with the last layer on the CPU** (model `feature_extractor`): `b` MNIST benchmark (prints `BEN`),
   `t` training on/off, `r` back to the baseline weights. With the baseline model the benchmark is `TEST_MODE 2`.
5. **Analysis:** `Training/scripts/log_quickcheck.py <log>` for a quick count per sheet during a session; the scripts of the
   thesis for the final numbers.

---

## Choose the model

The board can run three networks. `select_model.bat` (no argument) shows them and installs the one chosen into `Model\`;
then rebuild in CubeIDE and flash with `-Weights`.

| Model | What it is | Thesis |
|---|---|---|
| `baseline` | the network of the thesis, trained on MNIST | Chapters 4–6 |
| `shadow_trained` | the same network, trained also on synthetic shadows | Section 7.2 |
| `feature_extractor` | the baseline without its last layer: the NPU gives 64 values, the CPU computes the last layer and can train it on the board (keys `t`, `r`, `b`) | Section 7.3 |

The firmware recognises the model from its output (10 or 64 values) and builds the right code by itself. In git,
`Model\` holds the baseline.

---

## Firmware settings (`Application/Inc/app_settings.h`)

| Define | Default | Meaning |
|---|---|---|
| `TEST_MODE` | `0` | `0` = camera; `2` = benchmark on the 500 MNIST test images, no camera (three paths, confusion matrices, times) |
| `ACCEPT_THRESHOLD` | `0.75` | the system answers only if the top probability reaches it |
| `PREPROC_MODE` | `1` | `1` = local background subtraction; `0` = global threshold of the first firmware (benchmark comparison only) |
| `PREPROC_BG_RADIUS` | `6` | background window = 13×13 pixels |
| `PREPROC_MIN_CONTRAST` | `0.06` | residuals below this are background |
| `PREPROC_STRETCH` | `0.7` | strokes at ≥ 70 % of the largest residual become 1.0 |
| `PREPROC_BORDER` | `3` | frame of 3 pixels set to black |
| `TIMING_PERIOD_FRAMES` | `100` | a `TIM` line with the time of each stage every 100 frames |
| `DUMP_PERIOD_MS` | `2000` | `RAW` and `INP` lines (the 32×32 images) every 2 s; key `d` switches them off |
| `LL_LR`, `LL_CAP`, `LL_SKIP` | `0.003`, `3`, `6` | last-layer training: step, updates per sheet, frames skipped |

---

## Model

| Property | Value |
|---|---|
| Architecture | 3× Conv2D + GlobalAvgPool + 2× Dense |
| Parameters | 28 394 — weights 27.6 KB int8 (110.9 KB in float32) |
| Input / output | 32×32×3 int8 (scale 1/255, zp −128) / 10 probabilities int8 (scale 1/256, zp −128, set by ST Edge AI Core) |
| Training | MNIST + augmentation (rotation ±15°, shear ±10°, shift ±5 %, zoom out only, factor 1.0–1.15) |
| Toolchain | Keras → ONNX → STEdgeAI (per-channel int8) → Neural-ART |
| Inference time | 0.12 ms on the NPU (2.79 ms on the CPU alone); 15 frames/s end-to-end |

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| Nothing on UART, screen off | Switches in DEV mode → set both to the left and replug USB |
| `[ERROR] NOR flash blank` | Weights missing → `.\flash.ps1 -Weights` |
| Debugger: "No device found on target" | Board not in DEV mode → BOOT1 right, replug USB |
| `assertion … CameraPipeline_Init` | Camera not detected → power off, reseat the camera flex cable at both ends, rebuild from clean sources |
| Build error about `STM32_SigningTool_CLI.exe` | STM32CubeProgrammer is not in the default path (see `Application/STM32CubeIDE/makefile.targets`) |
| Project "missing .project" / cannot be opened | Re-import it (step 2) after deleting the stale workspace entry |
| `.\flash.ps1` not recognised | PowerShell is not in this folder |
| Wrong digit, always the same one | Check framing (no monitor edge or paper border in view); the right band of the display shows what the network receives |
| Grey blobs in the corners of the network input | Lens vignetting → make sure `PREPROC_MODE` is `1` |
| PuTTY log file not created | Use `start_log.bat <name>`, which sets the full path |

/**
 * @file    app_settings.h
 * @brief   Every setting of the application in one place: build mode, pre-processing, threshold, logging and the
 *          parameters of the last-layer training. Each value is the one used in the thesis.
 */
#ifndef APP_SETTINGS_H
#define APP_SETTINGS_H

#include "stai_network.h"

/* Build mode: 0 = live camera, 2 = MNIST benchmark on the 500 test images stored in the firmware (no camera).
   Can also be given to the compiler, e.g. -DTEST_MODE=2. */
#ifndef TEST_MODE
#define TEST_MODE 0
#endif

/* Model installed in Model/ (Training/scripts/install_model.bat), recognised from the size of its output:
   - 10 outputs (baseline, shadow_trained): the whole network runs on the NPU;
   - 64 outputs (feature_extractor): the NPU computes the 64 values that enter the last layer, and the CPU computes
     the last layer in float, which can be trained on the board (keys t, r, b). */
#define LAST_LAYER_ON_CPU (STAI_NETWORK_OUT_1_SIZE == 64)
#if !LAST_LAYER_ON_CPU && STAI_NETWORK_OUT_1_SIZE != 10
#error "Model/ holds an unexpected network: install baseline, shadow_trained or feature_extractor"
#endif
#if LAST_LAYER_ON_CPU && TEST_MODE == 2
#error "TEST_MODE 2 needs a 10-output model; with feature_extractor use the key b for the MNIST benchmark"
#endif

/* Decision: the system answers only if the top probability reaches the threshold, chosen on the validation set
   (thesis, Section 4.2.3); otherwise it abstains. */
#define ACCEPT_THRESHOLD 0.75f

/* Pre-processing of the camera frame (thesis, Section 4.4). Mode 0, the global threshold of the first firmware,
   is kept only for the comparison of the benchmark mode. */
#define PREPROC_MODE          1      /* 1 = local background subtraction */
#define PREPROC_BG_RADIUS     6      /* background window = 13x13 pixels of the 32x32 image */
#define PREPROC_MIN_CONTRAST  0.06f  /* residuals below this are background */
#define PREPROC_STRETCH       0.7f   /* strokes at >= 70 % of the largest residual become 1.0 */
#define PREPROC_BORDER        3      /* frame of 3 pixels set to black (removes the shading in the corners) */

/* Serial log (thesis, Section 5.1) */
#define TIMING_PERIOD_FRAMES  100    /* a TIM line with the mean time of each stage every 100 frames (0 = off) */
#define DUMP_PERIOD_MS        2000   /* RAW and INP lines (the 32x32 images) every 2 s; key d switches them off */

/* Last-layer training on the board (thesis, Section 7.3), fixed before the test */
#define LL_LR                 0.003f /* step of gradient descent */
#define LL_CAP                3      /* at most 3 updates per sheet (a sheet = the frames after one label key) */
#define LL_SKIP               6      /* the first 6 frames after a label key are not used (sheet still moving) */

#endif /* APP_SETTINGS_H */

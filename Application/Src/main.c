 /**
 ******************************************************************************
 * @file    main.c
 * @brief   Handwritten digit recognition on the STM32N6570-DK: camera -> pre-processing -> network on the NPU ->
 *          decision -> display and serial log. Derived from the ST example
 *          STM32N6-GettingStarted-ImageClassification 2.3.0 (thesis, Section 4.3).
 *
 *          Two modes, chosen with TEST_MODE in app_settings.h:
 *            0  camera loop, one decision per frame (this file);
 *            2  benchmark on the 500 MNIST images stored in the firmware (benchmark.c).
 *
 *          The modules:
 *            app_settings.h            every setting, with the value used in the thesis
 *            preprocess.c              camera image -> MNIST-like network input
 *            nn.c                      network on the NPU, probabilities and decision
 *            last_layer_training.c     last layer on the CPU, trained on the board (feature_extractor model only)
 *            benchmark.c               benchmark mode
 *            display.c, serial_log.c   what is shown on the display and written on the serial port
 *            timing.c                  time measurement with the cycle counter
 *            hardware.c                start-up of the board (code of the ST example)
 ******************************************************************************
 * @attention
 *
 * Copyright (c) 2023 STMicroelectronics.
 * All rights reserved.
 *
 * This software is licensed under terms that can be found in the LICENSE file
 * in the root directory of this software component.
 * If no LICENSE file comes with this software, it is provided AS-IS.
 *
 ******************************************************************************
 */
#include <stdio.h>
#include "main.h"
#include "app_settings.h"
#include "hardware.h"
#include "nn.h"
#include "timing.h"
#if TEST_MODE == 2
#include "benchmark.h"
#else
#include "app_camerapipeline.h"
#include "cmw_camera.h"
#include "crop_img.h"
#include "display.h"
#include "preprocess.h"
#include "serial_log.h"
#endif
#if LAST_LAYER_ON_CPU
#include "last_layer_training.h"
#endif

#define NPX (STAI_NETWORK_IN_1_WIDTH * STAI_NETWORK_IN_1_HEIGHT)

volatile int32_t cameraFrameReceived;   /* incremented by the camera pipeline when a frame has been written */

#if TEST_MODE != 2
#define ALIGN_TO_16(value) (((value) + 15) & ~15)

/* The DCMIPP writes lines whose length is a multiple of 16 bytes: if the network input is not, the frame goes to
   a padded buffer and is cropped afterwards */
#if (STAI_NETWORK_IN_1_WIDTH * STAI_NETWORK_IN_1_CHANNEL) != ALIGN_TO_16(STAI_NETWORK_IN_1_WIDTH * STAI_NETWORK_IN_1_CHANNEL)
#define DCMIPP_NN_NEEDS_CROP 1
#define DCMIPP_OUT_NN_LEN (ALIGN_TO_16(STAI_NETWORK_IN_1_WIDTH * STAI_NETWORK_IN_1_CHANNEL) * STAI_NETWORK_IN_1_HEIGHT)
#define DCMIPP_OUT_NN_BUFF_LEN (DCMIPP_OUT_NN_LEN + 32 - DCMIPP_OUT_NN_LEN % 32)
__attribute__ ((aligned (32)))
static uint8_t dcmipp_out_nn[DCMIPP_OUT_NN_BUFF_LEN];
#else
#define DCMIPP_NN_NEEDS_CROP 0
#endif

/* The 32x32 camera image (RGB888) written by the camera pipeline: the input of the pre-processing */
__attribute__ ((aligned (32)))
static uint8_t camera_img[NPX * 3];

static void Camera_Loop(void);
#endif

int main(void)
{
  Hardware_Init();
  Timing_Init();
  printf("[BENCH] CPU clock: %lu Hz\r\n", (unsigned long)cpu_hz);

  NN_Init();
#if LAST_LAYER_ON_CPU
  LL_Reset();
#endif

  /* Weights not written to the external flash (all bytes 0xFF): the inference would give NaN */
  if (*(volatile uint32_t *)0x71000004UL == 0xFFFFFFFFUL)
    printf("[ERROR] NOR flash blank - run: .\\flash.ps1 -Weights\r\n");

#if TEST_MODE == 2
  Benchmark_Run();
  while (1) {}
#else
  Camera_Loop();      /* does not return */
  return 0;
#endif
}

#if TEST_MODE != 2
/* One decision per camera frame, in seven stages: ISP, capture, pre-processing, inference, decision, display,
   serial log (thesis, Section 4.3.4). Keys typed in the serial terminal: a label for the log (digit, w = blank
   sheet, x = pause) and d = image dumps on/off; with the last layer on the CPU also t, r and b. */
static void Camera_Loop(void)
{
  uint32_t pitch_nn = 0, cam_w = 0, cam_h = 0;
  CameraPipeline_Init(&cam_w, &cam_h, &pitch_nn);
  Display_Init(cam_w, cam_h);
  CameraPipeline_DisplayPipe_Start(Display_CameraBuffer(), CMW_MODE_CONTINUOUS);

  printf("========================================\r\n");
  printf("MNIST Digit Classification - STM32N6570-DK\r\n");
  printf("Model : %s\r\n", STAI_NETWORK_ORIGIN_MODEL_NAME);
  printf("Build : %s %s\r\n", __DATE__, __TIME__);
  printf("========================================\r\n");

  static uint8_t net_img[NPX];      /* copy of the network input (one channel, 0-255) for the display and the log */
  static StageTimes_t times;
  float p[NB_CLASSES];
  uint32_t frame_id = 0;
  char label = '-';
  int dump_on = 1;
  float fps = 0.0f;
  uint32_t fps_t0 = HAL_GetTick(), last_dump_ms = 0;
  times.t0_ms = HAL_GetTick();

#if LAST_LAYER_ON_CPU
  printf("LOG,0,threshold=%.2f,dump=%d,last_layer_on_cpu=1,lr=%.4f,cap=%d,skip=%d\r\n",
         ACCEPT_THRESHOLD, dump_on, LL_LR, LL_CAP, LL_SKIP);
#else
  printf("LOG,0,threshold=%.2f,dump=%d\r\n", ACCEPT_THRESHOLD, dump_on);
#endif

  while (1)
  {
    frame_id++;

    /* Key typed by the tester: written in the log, ignored by the algorithm */
    uint8_t key;
    if (Console_ReadKey(&key))
    {
      if (key == 'd')
      {
        dump_on = !dump_on;
        printf("LOG,%lu,dump=%d\r\n", (unsigned long)frame_id, dump_on);
      }
#if LAST_LAYER_ON_CPU
      else if (key == 't')
        printf("LOG,%lu,train=%d\r\n", (unsigned long)frame_id, LL_ToggleTraining());
      else if (key == 'r')
      {
        LL_Reset();
        printf("LOG,%lu,reset\r\n", (unsigned long)frame_id);
      }
      else if (key == 'b')
      {
        printf("LOG,%lu,benchmark\r\n", (unsigned long)frame_id);
        LL_Benchmark();
      }
#endif
      else if (key > ' ' && key < 127)
      {
        label = (char)key;
        printf("LBL,%lu,%c\r\n", (unsigned long)frame_id, label);
#if LAST_LAYER_ON_CPU
        LL_NewSheet();
#endif
      }
    }

    uint32_t cy[STAGE_TOTAL + 1];     /* timestamps between the stages */
    cy[0] = Cycles_Now();

    /* 1. Image signal processing: exposure and white balance from the statistics of the previous frame */
    CameraPipeline_IspUpdate();
    cy[1] = Cycles_Now();

    /* 2. Capture: one 32x32 frame from the second pipe of the DCMIPP */
#if DCMIPP_NN_NEEDS_CROP
    CameraPipeline_NNPipe_Start(dcmipp_out_nn, CMW_MODE_SNAPSHOT);
#else
    CameraPipeline_NNPipe_Start(camera_img, CMW_MODE_SNAPSHOT);
#endif
    while (cameraFrameReceived == 0) {}
    cameraFrameReceived = 0;
#if DCMIPP_NN_NEEDS_CROP
    SCB_InvalidateDCache_by_Addr(dcmipp_out_nn, sizeof(dcmipp_out_nn));
    img_crop(dcmipp_out_nn, camera_img, pitch_nn, STAI_NETWORK_IN_1_WIDTH, STAI_NETWORK_IN_1_HEIGHT,
             STAI_NETWORK_IN_1_CHANNEL);
#else
    SCB_InvalidateDCache_by_Addr(camera_img, sizeof(camera_img));   /* written by the DCMIPP, not by the CPU */
#endif
    cy[2] = Cycles_Now();

    /* 3. Pre-processing. The input buffer lies in the working memory of the NPU and is overwritten by the
       inference, so it is copied first (channel 0; the three channels are equal). */
    int8_t *in = NN_Input();
    Preprocess(camera_img, in, PREPROC_MODE);
    for (int i = 0; i < NPX; i++)
      net_img[i] = (uint8_t)(in[3 * i] + 128);
    cy[3] = Cycles_Now();

    /* 4. Inference on the NPU. Its stage is the inference alone: the cache maintenance around it (a few
       microseconds) is counted only in the total. */
    uint32_t npu_cycles = NN_Run();
    uint32_t npu_us = (uint32_t)Cycles_To_Us(npu_cycles);
    cy[4] = Cycles_Now();

    /* 5. Decision */
    NN_Probabilities(p);
    Decision_t d = NN_Decide(p);
    cy[5] = Cycles_Now();

    /* 6. Display */
    if (frame_id % 15 == 0)
    {
      fps = 15000.0f / (float)(HAL_GetTick() - fps_t0);
      fps_t0 = HAL_GetTick();
    }
    Display_Update(frame_id, fps, label, d, net_img);
    cy[6] = Cycles_Now();

    /* 7. Serial log, and the training of the last layer when it runs on the CPU */
    Log_Frame(frame_id, d, npu_us);
#if LAST_LAYER_ON_CPU
    LL_OnFrame(frame_id, label, d);
#endif
    cy[7] = Cycles_Now();

    /* Images of this frame, every DUMP_PERIOD_MS: outside the stages */
    if (DUMP_PERIOD_MS && dump_on && HAL_GetTick() - last_dump_ms >= DUMP_PERIOD_MS)
    {
      last_dump_ms = HAL_GetTick();
      Log_Images(frame_id, camera_img, net_img);
    }

    if (TIMING_PERIOD_FRAMES)
    {
      uint32_t stage[N_STAGES];
      for (int k = 0; k < STAGE_TOTAL; k++)
        stage[k] = cy[k + 1] - cy[k];
      stage[STAGE_NPU] = npu_cycles;
      stage[STAGE_TOTAL] = cy[7] - cy[0];
      Log_StageTimes(&times, stage, frame_id, dump_on);
    }
  }
}
#endif /* TEST_MODE != 2 */

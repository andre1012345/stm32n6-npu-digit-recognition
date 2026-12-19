/**
 * @file    benchmark.c
 * @brief   Benchmark mode (TEST_MODE 2). Every image goes through three paths:
 *            direct   : the image as in training (value = pixel)     -> quantisation and deployment only
 *            preproc0 : rendered as dark ink on white paper (an ideal camera) and pre-processed with mode 0
 *            preproc1 : the same, pre-processed with mode 1 (the one used on the board)
 *          preproc0/1 against direct measure what the pre-processing costs on clean images.
 *          Log: [PRED] for every direct prediction (compared image by image with the PC), [MISS] for every error,
 *          then the accuracies, the confusion matrices and the times.
 */
#include "app_settings.h"

#if TEST_MODE == 2
#include <stdio.h>
#include "benchmark.h"
#include "mnist_test.h"
#include "nn.h"
#include "preprocess.h"
#include "timing.h"

#define NPX (STAI_NETWORK_IN_1_WIDTH * STAI_NETWORK_IN_1_HEIGHT)

/* One inference on the content of the input buffer: the decision, with its time added to st */
static Decision_t Infer(Stat_t *st)
{
  float p[NB_CLASSES];
  Stat_Add(st, NN_Run());
  NN_Probabilities(p);
  return NN_Decide(p);
}

void Benchmark_Run(void)
{
  static const char *pname[3] = { "direct", "preproc0", "preproc1" };
  static uint16_t cm[3][NB_CLASSES][NB_CLASSES];   /* confusion matrices: rows = true digit */
  static uint8_t camera_like[NPX * 3];             /* the image rendered as a camera would see it */
  int correct[3] = { 0 }, low[3] = { 0 };
  Stat_t st_npu = { 0 }, st_pre[2] = { { 0 } };
  uint32_t t0 = HAL_GetTick();

  printf("[BENCH] MNIST test set: %d images x 3 pipelines (direct, preproc mode 0, preproc mode 1)\r\n", MNIST_TEST_N);
  for (int k = 0; k < MNIST_TEST_N; k++)
  {
    const uint8_t *img = mnist_test_img[k];
    int y = mnist_test_lbl[k];
    for (int path = 0; path < 3; path++)
    {
      int8_t *dst = NN_Input();
      if (path == 0)
      {
        for (int i = 0; i < NPX; i++)
          dst[3 * i] = dst[3 * i + 1] = dst[3 * i + 2] = (int8_t)((int)img[i] - 128);
      }
      else
      {
        for (int i = 0; i < NPX; i++)
          camera_like[3 * i] = camera_like[3 * i + 1] = camera_like[3 * i + 2] = (uint8_t)(255 - img[i]);
        uint32_t c0 = Cycles_Now();
        Preprocess(camera_like, dst, path - 1);
        Stat_Add(&st_pre[path - 1], Cycles_Now() - c0);
      }
      Decision_t d = Infer(&st_npu);
      int pct = (int)(d.prob * 100.0f + 0.5f);
      if (path == 0)
        printf("[PRED] idx=%d label=%d pred=%d q=%d\r\n", k, y, d.digit, (int)NN_Output()[d.digit]);
      cm[path][y][d.digit]++;
      if (d.digit == y) correct[path]++;
      else printf("[MISS] %s idx=%d label=%d pred=%d conf=%d%%\r\n", pname[path], k, y, d.digit, pct);
      if (!d.answered) low[path]++;   /* below the threshold: the same decision as in camera mode */
    }
    if ((k + 1) % 100 == 0)
      printf("[BENCH] %d/%d  acc: direct=%.1f%%  preproc0=%.1f%%  preproc1=%.1f%%\r\n", k + 1, MNIST_TEST_N,
             100.0f * correct[0] / (k + 1), 100.0f * correct[1] / (k + 1), 100.0f * correct[2] / (k + 1));
  }

  printf("[BENCH] ===== RESULTS (%d images, %lu ms) =====\r\n", MNIST_TEST_N, (unsigned long)(HAL_GetTick() - t0));
  for (int path = 0; path < 3; path++)
    printf("[BENCH] %-9s accuracy = %d/%d = %.2f%%   (below threshold: %d)\r\n", pname[path],
           correct[path], MNIST_TEST_N, 100.0f * correct[path] / MNIST_TEST_N, low[path]);
  for (int path = 0; path < 3; path++)
  {
    printf("[CM] %s (rows = true label, cols = predicted)\r\n", pname[path]);
    for (int r = 0; r < NB_CLASSES; r++)
    {
      printf("[CM] %d:", r);
      for (int c = 0; c < NB_CLASSES; c++) printf(" %3u", cm[path][r][c]);
      printf("\r\n");
    }
  }
  Stat_Print("npu", &st_npu);
  Stat_Print("preproc0", &st_pre[0]);
  Stat_Print("preproc1", &st_pre[1]);
  printf("[BENCH] done\r\n");
}

#endif /* TEST_MODE == 2 */

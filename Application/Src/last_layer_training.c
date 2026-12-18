/**
 * @file    last_layer_training.c
 * @brief   Last layer of the network computed and trained on the CPU of the board (thesis, Section 7.3).
 *          The same computation is simulated in Python in Training/scripts/last_layer_sim.py.
 */
#include "app_settings.h"

#if LAST_LAYER_ON_CPU
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "last_layer_training.h"
#include "last_layer.h"     /* LL_IN, LL_OUT, LL_W0, LL_B0, LL_FEAT_SCALE, LL_FEAT_ZP: generated with the model */
#include "mnist_test.h"

static float    ll_w[LL_IN][LL_OUT], ll_b[LL_OUT];   /* current weights */
static float    ll_f[LL_IN];                         /* the 64 values of the last frame */
static float    ll_p[LL_OUT];                        /* probabilities of the last frame, in digit order */
static uint32_t ll_updates;                          /* updates since the last reset */
static int      ll_train;                            /* training on (key t); starts off */
static uint32_t sheet_frames, sheet_updates;         /* frames and updates since the last label key */

void LL_Reset(void)
{
  memcpy(ll_w, LL_W0, sizeof(ll_w));
  memcpy(ll_b, LL_B0, sizeof(ll_b));
  ll_updates = 0;
}

/* The 64 int8 values computed by the NPU -> ll_f (dequantised) and the softmax of the last layer */
void LL_Forward(const int8_t *features, float p[NB_CLASSES])
{
  float mx = -1e30f, s = 0.0f;
  for (int i = 0; i < LL_IN; i++)
    ll_f[i] = (float)((int)features[i] - LL_FEAT_ZP) * LL_FEAT_SCALE;
  for (int j = 0; j < LL_OUT; j++)
  {
    float z = ll_b[j];
    for (int i = 0; i < LL_IN; i++)
      z += ll_f[i] * ll_w[i][j];
    ll_p[j] = z;
    if (z > mx) mx = z;
  }
  for (int j = 0; j < LL_OUT; j++) { ll_p[j] = expf(ll_p[j] - mx); s += ll_p[j]; }
  for (int j = 0; j < LL_OUT; j++) ll_p[j] /= s;
  memcpy(p, ll_p, sizeof(ll_p));
}

/* One step of gradient descent on the cross-entropy, for the frame of the last LL_Forward.
   y = digit 0-9, or -1 for the blank sheet (target: uniform distribution, i.e. no digit). */
static void LL_Update(int y)
{
  float g[LL_OUT];
  for (int j = 0; j < LL_OUT; j++)
    g[j] = (y < 0) ? ll_p[j] - 1.0f / LL_OUT : ll_p[j] - (j == y ? 1.0f : 0.0f);
  for (int i = 0; i < LL_IN; i++)
    for (int j = 0; j < LL_OUT; j++)
      ll_w[i][j] -= LL_LR * ll_f[i] * g[j];
  for (int j = 0; j < LL_OUT; j++)
    ll_b[j] -= LL_LR * g[j];
  ll_updates++;
}

int LL_ToggleTraining(void)
{
  ll_train = !ll_train;
  return ll_train;
}

void LL_NewSheet(void)
{
  sheet_frames = 0;
  sheet_updates = 0;
}

/* Rule fixed before the test (on_error): train on the label typed by the tester only when the network is wrong.
   Digit 0-9: update if the answer is another digit or no answer. w (blank sheet): update if it answers.
   x (pause) and other keys: no update. At most LL_CAP updates per sheet, none in its first LL_SKIP frames.
   Log: UPD,frame,label,pred,prob,updates_on_this_sheet,updates_since_reset */
void LL_OnFrame(uint32_t frame_id, char label, Decision_t d)
{
  sheet_frames++;
  if (!ll_train || sheet_frames <= LL_SKIP || sheet_updates >= LL_CAP)
    return;
  int y = (label >= '0' && label <= '9') ? label - '0' : (label == 'w' ? -1 : -2);
  int wrong = (y >= 0) ? (d.digit != y || !d.answered) : d.answered;
  if (y >= -1 && wrong)
  {
    LL_Update(y);
    sheet_updates++;
    printf("UPD,%lu,%c,%d,%.3f,%lu,%lu\r\n", (unsigned long)frame_id, label, d.digit, d.prob,
           (unsigned long)sheet_updates, (unsigned long)ll_updates);
  }
}

/* The 500 MNIST benchmark images, given directly as in training, through the NPU and the CURRENT last layer.
   Log: BEN,correct,images,below_threshold,updates (how much of MNIST is forgotten after the training). */
void LL_Benchmark(void)
{
  const int npx = STAI_NETWORK_IN_1_WIDTH * STAI_NETWORK_IN_1_HEIGHT;
  int correct = 0, low = 0;
  float p[NB_CLASSES];
  for (int k = 0; k < MNIST_TEST_N; k++)
  {
    int8_t *dst = NN_Input();
    for (int i = 0; i < npx; i++)
      dst[3 * i] = dst[3 * i + 1] = dst[3 * i + 2] = (int8_t)((int)mnist_test_img[k][i] - 128);
    NN_Run();
    LL_Forward(NN_Output(), p);
    Decision_t d = NN_Decide(p);
    if (d.digit == mnist_test_lbl[k]) correct++;
    if (!d.answered) low++;
  }
  printf("BEN,%d,%d,%d,%lu\r\n", correct, MNIST_TEST_N, low, (unsigned long)ll_updates);
}

#endif /* LAST_LAYER_ON_CPU */

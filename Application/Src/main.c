 /**
 ******************************************************************************
 * @file    main.c
 * @author  GPM Application Team
 *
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
#include <string.h>
#include <unistd.h>

#include "cmw_camera.h"
#include "stm32n6570_discovery_bus.h"
#include "stm32n6570_discovery_lcd.h"
#include "stm32n6570_discovery_xspi.h"
#include "stm32n6570_discovery.h"
#include "stm32_lcd.h"
#include "app_fuseprogramming.h"
#include "stm32_lcd_ex.h"
#include "stai.h"
#include "stai_network.h"
#include "app_camerapipeline.h"
#include "main.h"
#include <stdio.h>
#include "app_config.h"
#include "crop_img.h"
#include "stlogo.h"
#include "arm_math.h"

#define TEST_MODE 0  /* 0 = live camera, 2 = MNIST benchmark on 500 test images (no camera) */
/* BENCH_PERIOD_FRAMES: every N frames print per-stage timing statistics
   (microseconds, DWT cycle counter) on UART. 0 = disabled. */
#define BENCH_PERIOD_FRAMES 100
/* DEBUG_DUMP_MS: every N ms print on UART the 32x32 camera input (left) and
   the preprocessed network input (right) as ASCII art. 0 = disabled. */
#define DEBUG_DUMP_MS 2000

/* LAST_LAYER_ON_CPU (training the last layer on the board): set automatically by the model installed in Model/.
   - baseline model (10 outputs): the whole network runs on the NPU (0);
   - feature_extractor model (64 outputs): the NPU computes the 64 values that enter the last layer, and the CPU
     computes the last layer in float (last_layer.h), which can be trained on the board with the keys t, r, b (1).
   To switch: Training/scripts/install_model.bat baseline | feature_extractor, then rebuild. */
#define LAST_LAYER_ON_CPU (STAI_NETWORK_OUT_1_SIZE == 64)
#if !LAST_LAYER_ON_CPU && STAI_NETWORK_OUT_1_SIZE != 10
#error "Model/ holds an unexpected network: install baseline or feature_extractor"
#endif
#if LAST_LAYER_ON_CPU && TEST_MODE == 2
#error "TEST_MODE 2 needs the baseline model; with feature_extractor use the key b for the MNIST benchmark"
#endif

/* PREPROC_MODE: 0 = original global midpoint threshold,
                 1 = local background subtraction (vignetting-robust) */
#define PREPROC_MODE          1
#define PREPROC_BG_RADIUS     6      /* background window = 13x13 px on the 32x32 frame */
#define PREPROC_MIN_CONTRAST  0.06f  /* residuals below this are treated as background */
#define PREPROC_STRETCH       0.7f   /* strokes at >= 70% of max residual map to 1.0 */
#define PREPROC_BORDER        3      /* mode 1: zero a 3-px frame (removes corner shading; 0.77 % of the MNIST stroke on average, data_audit.ipynb) */

/* Copy of the preprocessed network input (0..255) for the debug dump: the real
   input buffer is reused by the NPU as activation memory during inference. */
static uint8_t net_in_dbg[STAI_NETWORK_IN_1_WIDTH * STAI_NETWORK_IN_1_HEIGHT];
#if TEST_MODE == 2 || LAST_LAYER_ON_CPU
#include "mnist_test.h"
#endif

CLASSES_TABLE;

/* Confidence threshold: the system answers only if the top probability reaches it (chosen on the
   validation set, Training/notebooks/train_baseline.ipynb section 7); otherwise it abstains. */
#define ACCEPT_THRESHOLD 0.75f

#if LAST_LAYER_ON_CPU
/* Last layer on the CPU. Parameters fixed before the test on the board (Training/results/last_layer_training/README.md). */
#include "last_layer.h"
#define LL_LR    0.003f   /* step of gradient descent */
#define LL_CAP   3        /* at most 3 updates per sheet (a sheet = the frames after one label key) */
#define LL_SKIP  6        /* the first 6 frames after a label key are not used (sheet still moving), as in the analysis */
static float ll_w[LL_IN][LL_OUT], ll_b[LL_OUT];   /* current weights, start = baseline */
static float ll_f[LL_IN];                         /* the 64 values of the last frame */
static float ll_p[LL_OUT];                        /* probabilities of the last frame, in digit order */
static uint32_t ll_updates = 0;                   /* updates since the last reset */

static void LL_Reset(void)
{
  memcpy(ll_w, LL_W0, sizeof(ll_w));
  memcpy(ll_b, LL_B0, sizeof(ll_b));
  ll_updates = 0;
}

/* q = the 64 int8 values computed by the NPU -> ll_f (dequantised) and ll_p (softmax) */
static void LL_Forward(const int8_t *q)
{
  float mx = -1e30f, s = 0.0f;
  for (int i = 0; i < LL_IN; i++)
    ll_f[i] = (float)((int)q[i] - LL_FEAT_ZP) * LL_FEAT_SCALE;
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
}

/* One step of gradient descent on the cross-entropy, on the frame of the last LL_Forward.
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
#endif

#define LCD_FG_WIDTH  SCREEN_WIDTH
#define LCD_FG_HEIGHT SCREEN_HEIGHT
#define LCD_FG_FRAMEBUFFER_SIZE  (LCD_FG_WIDTH * LCD_FG_HEIGHT * 2)

#ifndef APP_GIT_SHA1_STRING
#define APP_GIT_SHA1_STRING "dev"
#endif
#ifndef APP_VERSION_STRING
#define APP_VERSION_STRING "unversioned"
#endif


typedef struct
{
  uint32_t X0;
  uint32_t Y0;
  uint32_t XSize;
  uint32_t YSize;
} Rectangle_TypeDef;

/* Lcd Background area */
Rectangle_TypeDef lcd_bg_area = {
#if ASPECT_RATIO_MODE == ASPECT_RATIO_CROP || ASPECT_RATIO_MODE == ASPECT_RATIO_FIT
  .X0 = (LCD_FG_WIDTH - LCD_FG_HEIGHT) / 2,
#else
  .X0 = 0,
#endif
  .Y0 = 0,
  .XSize = 0,
  .YSize = 0,
};

/* Lcd Foreground area */
Rectangle_TypeDef lcd_fg_area = {
  .X0 = 0,
  .Y0 = 0,
  .XSize = LCD_FG_WIDTH,
  .YSize = LCD_FG_HEIGHT,
};

UART_HandleTypeDef huart1;
volatile int32_t cameraFrameReceived;
stai_ptr nn_in;
BSP_LCD_LayerConfig_t LayerConfig = {0};
void *pp_input;
char const *nn_top1_output_class_name;
float nn_top1_output_class_proba;
int nn_ranking[NB_CLASSES];
static float nn_out_float[NB_CLASSES];

#define ALIGN_TO_16(value) (((value) + 15) & ~15)

/* When NN input dimensions are not a multiple of 16, the DCMIPP output needs cropping */
#if (STAI_NETWORK_IN_1_WIDTH * STAI_NETWORK_IN_1_CHANNEL) != ALIGN_TO_16(STAI_NETWORK_IN_1_WIDTH * STAI_NETWORK_IN_1_CHANNEL)
#define DCMIPP_NN_NEEDS_CROP 1
#define DCMIPP_OUT_NN_LEN (ALIGN_TO_16(STAI_NETWORK_IN_1_WIDTH * STAI_NETWORK_IN_1_CHANNEL) * STAI_NETWORK_IN_1_HEIGHT)
#define DCMIPP_OUT_NN_BUFF_LEN (DCMIPP_OUT_NN_LEN + 32 - DCMIPP_OUT_NN_LEN%32)

__attribute__ ((aligned (32)))
static uint8_t dcmipp_out_nn[DCMIPP_OUT_NN_BUFF_LEN];
#else
#define DCMIPP_NN_NEEDS_CROP 0
#endif

/* Intermediate uint8 capture buffer: DCMIPP always writes uint8 RGB888 here;
   a software step converts it to float32 in nn_in before inference. */
#define NN_RAW_BUF_SIZE (STAI_NETWORK_IN_1_WIDTH * STAI_NETWORK_IN_1_HEIGHT * 3)
__attribute__((aligned(32)))
static uint8_t nn_raw[NN_RAW_BUF_SIZE];

/* model */
STAI_NETWORK_CONTEXT_DECLARE(network_context, STAI_NETWORK_CONTEXT_SIZE)
/* Lcd Background Buffer */
__attribute__ ((section (".psram_bss")))
__attribute__ ((aligned (32)))
static uint8_t lcd_bg_buffer[800 * 480 * 2];
/* Lcd Foreground Buffer */
__attribute__ ((section (".psram_bss")))
__attribute__ ((aligned (32)))
static uint8_t lcd_fg_buffer[2][LCD_FG_WIDTH * LCD_FG_HEIGHT * 2];
static int lcd_fg_buffer_rd_idx;

static void SystemClock_Config(void);
static void CONSOLE_Config(void);
static void NPURam_enable(void);
static void NPUCache_config(void);
static void Display_NetworkOutput(uint32_t frame_id, float fps, char last_label, const uint8_t *net_img);
static void Network_Postprocess(void);
static void Bubblesort(float *prob, int *classes, int size);
static void LCD_init(void);
#if DEBUG_DUMP_MS
static void Dump_Inputs(uint32_t frame_id, const uint8_t *raw_rgb, const uint8_t *net_img);
#endif
static void Security_Config(void);
static void set_clk_sleep_mode(void);
static void IAC_Config(void);
static void Hardware_init(void);
static void NeuralNetwork_init(uint32_t *nn_in_length, stai_ptr *nn_out, stai_size *number_output, int32_t nn_out_len[]);


/**
  * @brief  Main program
  * @param  None
  * @retval None
  */
/* ---------------------------------------------------------------------------
 * Timing helpers: DWT cycle counter of the Cortex-M55 (1 cycle resolution)
 * ------------------------------------------------------------------------- */
typedef struct { uint64_t sum; uint32_t min, max, n; } Stat_t;
static uint32_t cpu_hz;

static void Cycles_Init(void)
{
  DCB->DEMCR |= DCB_DEMCR_TRCENA_Msk;
  DWT->CYCCNT = 0;
  DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
  cpu_hz = HAL_RCC_GetCpuClockFreq();
}
static inline uint32_t Cycles_Now(void) { return DWT->CYCCNT; }
static void Stat_Add(Stat_t *s, uint32_t cyc)
{
  if (s->n == 0 || cyc < s->min) s->min = cyc;
  if (cyc > s->max) s->max = cyc;
  s->sum += cyc; s->n++;
}
static float Cyc_To_Us(double cyc) { return (float)(cyc * 1e6 / (double)cpu_hz); }
static void Stat_Print(const char *name, const Stat_t *s)
{
  if (s->n == 0) return;
  printf("[BENCH] %-10s avg=%8.1f us  min=%8.1f us  max=%8.1f us  (n=%lu)\r\n", name,
         Cyc_To_Us((double)s->sum / s->n), Cyc_To_Us(s->min), Cyc_To_Us(s->max), (unsigned long)s->n);
}

/* ---------------------------------------------------------------------------
 * Preprocessing: RGB888 camera frame (dark ink on white) -> int8 network input
 *   mode 0: original global midpoint threshold
 *   mode 1: local background subtraction (vignetting-robust)
 * Also stores a 0..255 copy of the result in net_in_dbg for the debug dump.
 * ------------------------------------------------------------------------- */
static void Preprocess(const uint8_t *src, int8_t *dst, int mode)
{
  int n = STAI_NETWORK_IN_1_WIDTH * STAI_NETWORK_IN_1_HEIGHT;


  if (mode == 0)
  {
      /* --- Mode 0 (original): global midpoint threshold --------------------- */
      /* Pass 1: find scene vmin/vmax */
      float vmin = 1.0f, vmax = 0.0f;
      for (int i = 0; i < n; i++)
      {
        float gray = 0.299f * src[3*i] + 0.587f * src[3*i+1] + 0.114f * src[3*i+2];
        float val  = (255.0f - gray) / 255.0f;
        if (val < vmin) vmin = val;
        if (val > vmax) vmax = val;
      }

      float midpt    = (vmin + vmax) * 0.5f;
      float hi_range = vmax - midpt;
      if (hi_range < 0.005f) hi_range = 0.005f;

      /* Pass 2: suppress background, quantise to int8 */
      for (int i = 0; i < n; i++)
      {
        float gray = 0.299f * src[3*i] + 0.587f * src[3*i+1] + 0.114f * src[3*i+2];
        float val  = (255.0f - gray) / 255.0f;
        float v = (val <= midpt) ? 0.0f : (val - midpt) / hi_range;
        if (v > 1.0f) v = 1.0f;
        net_in_dbg[i] = (uint8_t)(v * 255.0f);
        dst[3*i] = dst[3*i+1] = dst[3*i+2] = (int8_t)((int)(v * 255.0f) - 128);
      }
  }
  else
  {
      /* --- Mode 1: local background subtraction (removes lens vignetting) ----
       * val = inverted luminance (ink -> bright). The background is estimated
       * per pixel as the mean of a (2R+1)x(2R+1) window (integral image), then
       * subtracted: slow shading such as vignetting cancels out, thin strokes
       * remain. Small residuals are zeroed, the rest is stretched to [0,1]. */
      const int W = STAI_NETWORK_IN_1_WIDTH, H = STAI_NETWORK_IN_1_HEIGHT;
      static float val[STAI_NETWORK_IN_1_WIDTH * STAI_NETWORK_IN_1_HEIGHT];
      static float integ[(STAI_NETWORK_IN_1_WIDTH + 1) * (STAI_NETWORK_IN_1_HEIGHT + 1)];

      for (int i = 0; i < n; i++)
      {
        float gray = 0.299f * src[3*i] + 0.587f * src[3*i+1] + 0.114f * src[3*i+2];
        val[i] = (255.0f - gray) / 255.0f;
      }
      for (int x = 0; x <= W; x++) integ[x] = 0.0f;
      for (int y = 1; y <= H; y++)
      {
        float row = 0.0f;
        integ[y * (W + 1)] = 0.0f;
        for (int x = 1; x <= W; x++)
        {
          row += val[(y - 1) * W + (x - 1)];
          integ[y * (W + 1) + x] = integ[(y - 1) * (W + 1) + x] + row;
        }
      }

      float dmax = 0.0f;
      for (int y = 0; y < H; y++)
      {
        int y0 = (y - PREPROC_BG_RADIUS < 0) ? 0 : y - PREPROC_BG_RADIUS;
        int y1 = (y + PREPROC_BG_RADIUS >= H) ? H - 1 : y + PREPROC_BG_RADIUS;
        for (int x = 0; x < W; x++)
        {
          int x0 = (x - PREPROC_BG_RADIUS < 0) ? 0 : x - PREPROC_BG_RADIUS;
          int x1 = (x + PREPROC_BG_RADIUS >= W) ? W - 1 : x + PREPROC_BG_RADIUS;
          float sum = integ[(y1 + 1) * (W + 1) + (x1 + 1)] - integ[y0 * (W + 1) + (x1 + 1)]
                    - integ[(y1 + 1) * (W + 1) + x0]       + integ[y0 * (W + 1) + x0];
          float bg  = sum / (float)((y1 - y0 + 1) * (x1 - x0 + 1));
          float d   = val[y * W + x] - bg;
          if (d < PREPROC_MIN_CONTRAST) d = 0.0f;
          if (x < PREPROC_BORDER || x >= W - PREPROC_BORDER ||
              y < PREPROC_BORDER || y >= H - PREPROC_BORDER) d = 0.0f;   /* empty frame as in MNIST */
          val[y * W + x] = d;               /* reuse buffer: now holds the residual */
          if (d > dmax) dmax = d;
        }
      }

      /* Empty / flat scene: keep the input black so the network sees nothing */
      float scale = (dmax < 0.05f) ? 0.0f : 1.0f / (PREPROC_STRETCH * dmax);
      for (int i = 0; i < n; i++)
      {
        float v = val[i] * scale;
        if (v > 1.0f) v = 1.0f;
        net_in_dbg[i] = (uint8_t)(v * 255.0f);
        dst[3*i] = dst[3*i+1] = dst[3*i+2] = (int8_t)((int)(v * 255.0f) - 128);
      }
  }
}

#if TEST_MODE == 2
/* ---------------------------------------------------------------------------
 * MNIST benchmark (no camera): every test image goes through 3 pipelines
 *   P0 direct : image fed exactly as in training (v = pixel/255)
 *               -> measures quantisation + deployment loss only
 *   P1 mode 0 : image rendered as dark ink on white (ideal camera, no optics)
 *               and passed through Preprocess(mode 0)
 *   P2 mode 1 : same, through Preprocess(mode 1)
 *               -> P1/P2 vs P0 measure the loss caused by the preprocessing
 * ------------------------------------------------------------------------- */
static int Bench_Infer(stai_ptr nn_out[], int nout, int32_t nn_out_len[], Stat_t *st, int *conf_pct)
{
  SCB_CleanInvalidateDCache_by_Addr(nn_in, STAI_NETWORK_IN_1_SIZE_BYTES);
  uint32_t c0 = Cycles_Now();
  int ret = stai_network_run(network_context, STAI_MODE_SYNC);
  uint32_t c1 = Cycles_Now();
  assert(ret == 0);
  (void)ret;
  Stat_Add(st, c1 - c0);
  for (int i = 0; i < nout; i++)
    SCB_InvalidateDCache_by_Addr(nn_out[i], nn_out_len[i]);
  const int8_t *o = (const int8_t *)nn_out[0];
  int best = 0;
  for (int i = 1; i < NB_CLASSES; i++)
    if (o[i] > o[best]) best = i;
  *conf_pct = (((int)o[best] + 128) * 100 + 127) / 255;   /* output scale 1/255, zero point -128, rounded */
  return best;
}

static void Benchmark_Run(stai_ptr nn_out[], int nout, int32_t nn_out_len[])
{
  static const char *pname[3] = { "direct", "preproc0", "preproc1" };
  static uint16_t cm[3][NB_CLASSES][NB_CLASSES];
  int correct[3] = { 0 }, lowconf[3] = { 0 };
  Stat_t st_npu = { 0 }, st_pre[2] = { 0 };
  const int npx = STAI_NETWORK_IN_1_WIDTH * STAI_NETWORK_IN_1_HEIGHT;
  uint32_t t0 = HAL_GetTick();

  printf("[BENCH] MNIST test set: %d images x 3 pipelines (direct, preproc mode 0, preproc mode 1)\r\n", MNIST_TEST_N);
  for (int k = 0; k < MNIST_TEST_N; k++)
  {
    const uint8_t *img = mnist_test_img[k];
    int y = mnist_test_lbl[k];
    for (int p = 0; p < 3; p++)
    {
      int8_t *dst = (int8_t *)nn_in;
      if (p == 0)
      {
        for (int i = 0; i < npx; i++)
          dst[3*i] = dst[3*i+1] = dst[3*i+2] = (int8_t)((int)img[i] - 128);
      }
      else
      {
        for (int i = 0; i < npx; i++)
          nn_raw[3*i] = nn_raw[3*i+1] = nn_raw[3*i+2] = (uint8_t)(255 - img[i]);
        uint32_t c0 = Cycles_Now();
        Preprocess(nn_raw, dst, p - 1);
        Stat_Add(&st_pre[p - 1], Cycles_Now() - c0);
      }
      int cp;
      int pred = Bench_Infer(nn_out, nout, nn_out_len, &st_npu, &cp);
      if (p == 0)   /* every direct prediction, for the image-by-image comparison with the PC */
        printf("[PRED] idx=%d label=%d pred=%d q=%d\r\n", k, y, pred, (int)((const int8_t *)nn_out[0])[pred]);
      cm[p][y][pred]++;
      if (pred == y) correct[p]++;
      else printf("[MISS] %s idx=%d label=%d pred=%d conf=%d%%\r\n", pname[p], k, y, pred, cp);
      if (cp < 75) lowconf[p]++;   /* same threshold as the camera mode (0.75) */
    }
    if ((k + 1) % 100 == 0)
      printf("[BENCH] %d/%d  acc: direct=%.1f%%  preproc0=%.1f%%  preproc1=%.1f%%\r\n", k + 1, MNIST_TEST_N,
             100.0f * correct[0] / (k + 1), 100.0f * correct[1] / (k + 1), 100.0f * correct[2] / (k + 1));
  }

  printf("[BENCH] ===== RESULTS (%d images, %lu ms) =====\r\n", MNIST_TEST_N, (unsigned long)(HAL_GetTick() - t0));
  for (int p = 0; p < 3; p++)
  {
    printf("[BENCH] %-9s accuracy = %d/%d = %.2f%%   (top-1 conf < 75%%: %d)\r\n", pname[p],
           correct[p], MNIST_TEST_N, 100.0f * correct[p] / MNIST_TEST_N, lowconf[p]);
  }
  for (int p = 0; p < 3; p++)
  {
    printf("[CM] %s (rows = true label, cols = predicted)\r\n", pname[p]);
    for (int r = 0; r < NB_CLASSES; r++)
    {
      printf("[CM] %d:", r);
      for (int c = 0; c < NB_CLASSES; c++) printf(" %3u", cm[p][r][c]);
      printf("\r\n");
    }
  }
  Stat_Print("npu", &st_npu);
  Stat_Print("preproc0", &st_pre[0]);
  Stat_Print("preproc1", &st_pre[1]);
  printf("[BENCH] done\r\n");
}
#endif

#if LAST_LAYER_ON_CPU
/* Key b: the 500 MNIST benchmark images (fed directly, as in training) through the NPU and the CURRENT last layer.
   Prints BEN,correct,images,below_threshold,updates (measures how much MNIST is forgotten after training). */
static void LL_Benchmark(stai_ptr nn_out[], int nout, int32_t nn_out_len[])
{
  const int npx = STAI_NETWORK_IN_1_WIDTH * STAI_NETWORK_IN_1_HEIGHT;
  int correct = 0, low = 0;
  for (int k = 0; k < MNIST_TEST_N; k++)
  {
    const uint8_t *img = mnist_test_img[k];
    int8_t *dst = (int8_t *)nn_in;
    for (int i = 0; i < npx; i++)
      dst[3*i] = dst[3*i+1] = dst[3*i+2] = (int8_t)((int)img[i] - 128);
    SCB_CleanInvalidateDCache_by_Addr(nn_in, STAI_NETWORK_IN_1_SIZE_BYTES);
    int ret = stai_network_run(network_context, STAI_MODE_SYNC);
    assert(ret == 0);
    (void)ret;
    for (int i = 0; i < nout; i++)
      SCB_InvalidateDCache_by_Addr(nn_out[i], nn_out_len[i]);
    LL_Forward((const int8_t *)nn_out[0]);
    int best = 0;
    for (int j = 1; j < LL_OUT; j++)
      if (ll_p[j] > ll_p[best]) best = j;
    if (best == mnist_test_lbl[k]) correct++;
    if (ll_p[best] < ACCEPT_THRESHOLD) low++;
  }
  printf("BEN,%d,%d,%d,%lu\r\n", correct, MNIST_TEST_N, low, (unsigned long)ll_updates);
}
#endif

int main(void)
{
  Hardware_init();
  Cycles_Init();
  printf("[BENCH] CPU clock: %lu Hz\r\n", (unsigned long)cpu_hz);

  /*** NN Init ****************************************************************/
  stai_size number_output = 0;
  stai_ptr nn_out[STAI_NETWORK_OUT_NUM] = {0};
  int32_t nn_out_len[STAI_NETWORK_OUT_NUM] = {0};

  {
    uint32_t nn_in_len = 0;
    NeuralNetwork_init(&nn_in_len, nn_out, &number_output, nn_out_len);
  }
#if LAST_LAYER_ON_CPU
  LL_Reset();
#endif

  /* Warn if NOR flash is blank — weights at 0xFFFFFFFF produce NaN inference */
  if (*(volatile uint32_t *)0x71000004UL == 0xFFFFFFFFUL)
    printf("[ERROR] NOR flash blank - run: .\\flash.ps1 -Weights\r\n");

  /*** Post Processing Init ***************************************************/
  stai_network_info info;
  int ret;

  ret = stai_network_get_info(network_context, &info);
  assert(ret == STAI_SUCCESS);
  pp_input = nn_out_float;

  /*** Camera + LCD Init ******************************************************/
  uint32_t pitch_nn = 0;
#if TEST_MODE == 2
  (void)pitch_nn;
  Benchmark_Run(nn_out, (int)number_output, nn_out_len);
  while (1) {}
#else
  CameraPipeline_Init(&lcd_bg_area.XSize, &lcd_bg_area.YSize, &pitch_nn);
  LCD_init();
  CameraPipeline_DisplayPipe_Start(lcd_bg_buffer, CMW_MODE_CONTINUOUS);
#endif

  /*** Startup banner *********************************************************/
  printf("========================================\r\n");
  printf("MNIST Digit Classification - STM32N6570-DK\r\n");
  printf("Model : %s\r\n", STAI_NETWORK_ORIGIN_MODEL_NAME);
  printf("Build : %s %s\r\n", __DATE__, __TIME__);
  printf("========================================\r\n");

  /*
   * =========================================================================
   *  PIPELINE OVERVIEW
   * =========================================================================
   *
   *  IMX335 camera
   *    │  CSI-2 → DCMIPP (hardware scaler)
   *    ├─ Pipe 1 (continuous): full-res RGB565 → lcd_bg_buffer  (LCD preview)
   *    └─ Pipe 2 (snapshot):   32×32 RGB888  → nn_raw[3072]
   *
   *  nn_raw  uint8[32×32×3]  — raw camera pixels, one frame per inference
   *    │
   *    │  [CPU] Preprocessing — two passes over 1024 pixels
   *    │
   *    │  Pass 1: inverted grayscale
   *    │    gray = 0.299·R + 0.587·G + 0.114·B   (Rec.601 luma)
   *    │    val  = (255 − gray) / 255             (invert: ink→bright, paper→dark)
   *    │    → scan all pixels to find vmin and vmax
   *    │
   *    │  Pass 2: adaptive background suppression
   *    │    midpt    = (vmin + vmax) / 2
   *    │    hi_range = vmax − midpt
   *    │    v = 0.0                      if val ≤ midpt   (background → 0)
   *    │    v = (val − midpt) / hi_range if val > midpt   (digit → [0,1])
   *    │    Replicate v into R,G,B (model expects 3-channel float32 input).
   *    │    Rationale: simple min-max stretch amplifies uneven lighting in the
   *    │    background (vmin≈0.33–0.45 on white paper), pushing background pixels
   *    │    to ~0.3 after stretch and causing the classifier to see false structure
   *    │    (e.g. a "0" ring).  The midpoint threshold forces background to exactly
   *    │    0.0, matching the MNIST training distribution.
   *    │
   *    ▼
   *  nn_in   int8[32×32×3 = 3 072 bytes]  — model input (quantised, scale=1/255, zp=-128)
   *    │
   *    │  [NPU] Neural-ART CNN inference — mnist_cnn_32x32_aug_int8
   *    │        Weights in NOR flash @ 0x71000000  (<5 ms @ 1 GHz, 6/7 EC epochs)
   *    │
   *    ▼
   *  nn_out  int8[10]  — quantised output (scale=1/255, zp=-128)
   *    │
   *    │  [CPU] Dequantise → nn_out_float[10] in [0,1]
   *    │  [CPU] Postprocess: bubblesort → nn_ranking[] (highest prob first)
   *    │         threshold: reject if top-1 < 0.75
   *    │
   *    ▼
   *  LTDC layer 2  — classification results overlaid on camera preview
   *  USART1        — per-frame log at 115200 baud
   *    live mode : "[digit] confidence%  (Xms)"
   * =========================================================================
   */

  /*** App Loop ***************************************************************/
#if BENCH_PERIOD_FRAMES
  static Stat_t st_isp, st_cap, st_pre, st_npu, st_post, st_disp, st_uart, st_tot;
  uint32_t bench_t0_ms = HAL_GetTick();
#endif
  /* Log lines (one per event, comma separated, fixed prefix):
   *   FRM,frame,pred,conf,answered,npu_us   every frame (conf = top probability, answered = conf >= threshold)
   *   LBL,frame,key                         key pressed in PuTTY (ground truth typed by the tester)
   *   RAW,frame,<1024 hex bytes>            32x32 camera luminance, every DEBUG_DUMP_MS (key 'd' toggles)
   *   INP,frame,<1024 hex bytes>            32x32 network input (int8 + 128), same frames as RAW
   *   TIM,...                               mean time per stage every BENCH_PERIOD_FRAMES frames */
  static uint8_t net_in_snap[STAI_NETWORK_IN_1_WIDTH * STAI_NETWORK_IN_1_HEIGHT];
  uint32_t frame_id = 0;
  char last_label = '-';
  int dump_on = 1;
  float fps = 0.0f;
  uint32_t fps_t0 = HAL_GetTick();
#if LAST_LAYER_ON_CPU
  /* Keys: t = training on/off (starts off), r = last layer back to the baseline weights, b = MNIST benchmark.
     Log: UPD,frame,label,pred,conf,updates_on_this_sheet,updates_since_reset   for every update. */
  int ll_train = 0;
  uint32_t ll_sheet_frames = 0, ll_sheet_updates = 0;
  printf("LOG,0,threshold=%.2f,dump=%d,last_layer_on_cpu=1,lr=%.4f,cap=%d,skip=%d\r\n",
         ACCEPT_THRESHOLD, dump_on, LL_LR, LL_CAP, LL_SKIP);
#else
  printf("LOG,0,threshold=%.2f,dump=%d\r\n", ACCEPT_THRESHOLD, dump_on);
#endif
  while (1)
  {
    frame_id++;

    /* Key typed in PuTTY: test label written in the log for the analysis, ignored by the algorithm.
       Timeout 0: returns at once if no key was pressed. Key 'd' switches the image dumps on/off. */
    uint8_t key;
    __HAL_UART_CLEAR_OREFLAG(&huart1);
    if (HAL_UART_Receive(&huart1, &key, 1, 0) == HAL_OK)
    {
      if (key == 'd')
      {
        dump_on = !dump_on;
        printf("LOG,%lu,dump=%d\r\n", (unsigned long)frame_id, dump_on);
      }
#if LAST_LAYER_ON_CPU
      else if (key == 't')
      {
        ll_train = !ll_train;
        printf("LOG,%lu,train=%d\r\n", (unsigned long)frame_id, ll_train);
      }
      else if (key == 'r')
      {
        LL_Reset();
        printf("LOG,%lu,reset\r\n", (unsigned long)frame_id);
      }
      else if (key == 'b')
      {
        printf("LOG,%lu,benchmark\r\n", (unsigned long)frame_id);
        LL_Benchmark(nn_out, (int)number_output, nn_out_len);
      }
#endif
      else if (key > ' ' && key < 127)
      {
        last_label = (char)key;
        printf("LBL,%lu,%c\r\n", (unsigned long)frame_id, last_label);
#if LAST_LAYER_ON_CPU
        ll_sheet_frames = 0;
        ll_sheet_updates = 0;
#endif
      }
    }

    uint32_t cy0 = Cycles_Now();

    CameraPipeline_IspUpdate();
    uint32_t cy1 = Cycles_Now();

    /* --- [1] FRAME ACQUISITION --------------------------------------------- */
#if DCMIPP_NN_NEEDS_CROP
    /* Start NN camera single capture Snapshot into intermediate buffer */
    CameraPipeline_NNPipe_Start(dcmipp_out_nn, CMW_MODE_SNAPSHOT);
#else
    /* Start NN camera single capture Snapshot into raw uint8 buffer */
    CameraPipeline_NNPipe_Start(nn_raw, CMW_MODE_SNAPSHOT);
#endif

    while (cameraFrameReceived == 0) {};
    cameraFrameReceived = 0;

#if DCMIPP_NN_NEEDS_CROP
    /*
     * Crop the image: the DCMIPP hardware requires output dimensions to be
     * multiples of 16, so we crop the padded buffer into nn_raw.
     */
    SCB_InvalidateDCache_by_Addr(dcmipp_out_nn, sizeof(dcmipp_out_nn));
    img_crop(dcmipp_out_nn, nn_raw, pitch_nn, STAI_NETWORK_IN_1_WIDTH, STAI_NETWORK_IN_1_HEIGHT, STAI_NETWORK_IN_1_CHANNEL);
#else
    /* Invalidate dcache for the DMA-written nn_raw before CPU reads it */
    SCB_InvalidateDCache_by_Addr(nn_raw, sizeof(nn_raw));
#endif

    uint32_t cy2 = Cycles_Now();

    /* --- [2] PREPROCESSING: RGB888 uint8 → int8 (scale=1/255, zp=-128) ---
     * Same two-pass algorithm; output written as int8 to match the quantised
     * model input format (STAI_FORMAT_S8) generated by STEdgeAI. */
    {
      Preprocess(nn_raw, (int8_t *)nn_in, PREPROC_MODE);
      /* Copy of the exact network input (channel 0; the 3 channels are equal), taken before inference
         because the NPU reuses the input buffer as working memory */
      for (int i = 0; i < STAI_NETWORK_IN_1_WIDTH * STAI_NETWORK_IN_1_HEIGHT; i++)
        net_in_snap[i] = (uint8_t)(((int8_t *)nn_in)[3 * i] + 128);
      SCB_CleanInvalidateDCache_by_Addr(nn_in, STAI_NETWORK_IN_1_SIZE_BYTES);
    }

    /* --- [3] NPU INFERENCE ------------------------------------------------- */
    uint32_t cy3 = Cycles_Now();
    ret = stai_network_run(network_context, STAI_MODE_SYNC);
    assert(ret == 0);
    uint32_t cy4 = Cycles_Now();
    uint32_t npu_us = (uint32_t)Cyc_To_Us(cy4 - cy3);

    /* Invalidate DCache so CPU sees the NPU-written nn_out values */
    for (int i = 0; i < (int)number_output; i++)
      SCB_InvalidateDCache_by_Addr(nn_out[i], nn_out_len[i]);

#if LAST_LAYER_ON_CPU
    /* Last layer on the CPU: 64 int8 values -> 10 probabilities (ll_p keeps the digit order; nn_out_float is
       sorted in place by Network_Postprocess) */
    LL_Forward((const int8_t *)nn_out[0]);
    memcpy(nn_out_float, ll_p, sizeof(nn_out_float));
#else
    /* Dequantise int8 output → float probabilities (scale=1/255, zp=-128, from the model) */
    {
      const int8_t *raw_out = (const int8_t *)nn_out[0];
      for (int i = 0; i < NB_CLASSES; i++)
        nn_out_float[i] = ((int)raw_out[i] + 128) * (1.0f / 255.0f);
    }
#endif

    /* --- [4] POSTPROCESS + DISPLAY ----------------------------------------- */
    Network_Postprocess();
    uint32_t cy5 = Cycles_Now();

    if (frame_id % 15 == 0)
    {
      fps = 15000.0f / (float)(HAL_GetTick() - fps_t0);
      fps_t0 = HAL_GetTick();
    }
    Display_NetworkOutput(frame_id, fps, last_label, net_in_snap);
    uint32_t cy6 = Cycles_Now();

    printf("FRM,%lu,%d,%.3f,%d,%lu\r\n",
           (unsigned long)frame_id, nn_ranking[0], nn_top1_output_class_proba,
           nn_top1_output_class_proba >= ACCEPT_THRESHOLD, (unsigned long)npu_us);
#if LAST_LAYER_ON_CPU
    /* Training on the label typed by the tester, only when the network is wrong (protocol: on_error):
       digit 0-9 -> update if the answer is another digit or no answer; w (blank sheet) -> update if it answers.
       x (pause) and other keys -> no update. */
    ll_sheet_frames++;
    if (ll_train && ll_sheet_frames > LL_SKIP && ll_sheet_updates < LL_CAP)
    {
      int y = (last_label >= '0' && last_label <= '9') ? last_label - '0' : (last_label == 'w' ? -1 : -2);
      int answered = nn_top1_output_class_proba >= ACCEPT_THRESHOLD;
      int wrong = (y >= 0) ? (nn_ranking[0] != y || !answered) : answered;
      if (y >= -1 && wrong)
      {
        LL_Update(y);
        ll_sheet_updates++;
        printf("UPD,%lu,%c,%d,%.3f,%lu,%lu\r\n", (unsigned long)frame_id, last_label, nn_ranking[0],
               nn_top1_output_class_proba, (unsigned long)ll_sheet_updates, (unsigned long)ll_updates);
      }
    }
#endif
    uint32_t cy7 = Cycles_Now();

#if DEBUG_DUMP_MS
    {
      static uint32_t last_dump_ms = 0;
      if (dump_on && HAL_GetTick() - last_dump_ms >= DEBUG_DUMP_MS)
      {
        last_dump_ms = HAL_GetTick();
        Dump_Inputs(frame_id, nn_raw, net_in_snap);
      }
    }
#endif

    /* Discard nn_out region (used by pp_input and pp_outputs variables) to avoid Dcache evictions during nn inference */
    for (int i = 0; i < number_output; i++)
    {
      void *tmp = nn_out[i];
      SCB_InvalidateDCache_by_Addr(tmp, nn_out_len[i]);
    }

#if BENCH_PERIOD_FRAMES
    /* Per-stage timing (the debug dump, when it fires, is excluded from 'uart') */
    Stat_Add(&st_isp,  cy1 - cy0);
    Stat_Add(&st_cap,  cy2 - cy1);
    Stat_Add(&st_pre,  cy3 - cy2);
    Stat_Add(&st_npu,  cy4 - cy3);
    Stat_Add(&st_post, cy5 - cy4);
    Stat_Add(&st_disp, cy6 - cy5);
    Stat_Add(&st_uart, cy7 - cy6);
    Stat_Add(&st_tot,  cy7 - cy0);
    if (st_tot.n >= BENCH_PERIOD_FRAMES)
    {
      /* TIM,frame,frames,ms,fps,dump,isp,capture,preproc,npu,postproc,display,uart,total (mean us per stage;
         the image dumps, when on, are outside the stages and only lower the fps) */
      uint32_t el_ms = HAL_GetTick() - bench_t0_ms;
      const Stat_t *st[8] = { &st_isp, &st_cap, &st_pre, &st_npu, &st_post, &st_disp, &st_uart, &st_tot };
      printf("TIM,%lu,%lu,%lu,%.2f,%d", (unsigned long)frame_id, (unsigned long)st_tot.n,
             (unsigned long)el_ms, st_tot.n * 1000.0f / (float)el_ms, dump_on);
      for (int k = 0; k < 8; k++)
        printf(",%.1f", Cyc_To_Us((double)st[k]->sum / st[k]->n));
      printf("\r\n");
      memset(&st_isp, 0, sizeof(Stat_t)); memset(&st_cap, 0, sizeof(Stat_t));
      memset(&st_pre, 0, sizeof(Stat_t)); memset(&st_npu, 0, sizeof(Stat_t));
      memset(&st_post, 0, sizeof(Stat_t)); memset(&st_disp, 0, sizeof(Stat_t));
      memset(&st_uart, 0, sizeof(Stat_t)); memset(&st_tot, 0, sizeof(Stat_t));
      bench_t0_ms = HAL_GetTick();
    }
#endif
  }
}


static void Hardware_init(void)
{
  /* Power on ICACHE */
  MEMSYSCTL->MSCR |= MEMSYSCTL_MSCR_ICACTIVE_Msk;

  /* Set back system and CPU clock source to HSI */
  __HAL_RCC_CPUCLK_CONFIG(RCC_CPUCLKSOURCE_HSI);
  __HAL_RCC_SYSCLK_CONFIG(RCC_SYSCLKSOURCE_HSI);

  HAL_Init();

  SCB_EnableICache();

#if defined(USE_DCACHE)
  /* Power on DCACHE */
  MEMSYSCTL->MSCR |= MEMSYSCTL_MSCR_DCACTIVE_Msk;
  SCB_EnableDCache();
#endif

  SystemClock_Config();

  CONSOLE_Config();
  printf("\r\n[HW] UART OK\r\n");

  NPURam_enable();
  printf("[HW] NPU RAM OK\r\n");

  Fuse_Programming();
  printf("[HW] Fuse OK\r\n");

  NPUCache_config();
  printf("[HW] NPU Cache OK\r\n");

  /*** External RAM and NOR Flash *********************************************/
  BSP_XSPI_RAM_Init(0);
  BSP_XSPI_RAM_EnableMemoryMappedMode(0);
  printf("[HW] XSPI RAM OK\r\n");

  BSP_XSPI_NOR_Init_t NOR_Init;
  NOR_Init.InterfaceMode = BSP_XSPI_NOR_OPI_MODE;
  NOR_Init.TransferRate = BSP_XSPI_NOR_DTR_TRANSFER;
  BSP_XSPI_NOR_Init(0, &NOR_Init);
  BSP_XSPI_NOR_EnableMemoryMappedMode(0);
  printf("[HW] XSPI NOR OK\r\n");

  /* Set all required IPs as secure privileged */
  Security_Config();

  IAC_Config();
  set_clk_sleep_mode();

}

static void NeuralNetwork_init(uint32_t *nn_in_length, stai_ptr *nn_out, stai_size *number_output, int32_t nn_out_len[])
{
  stai_network_info info;
  int ret;

  /* initialize runtime */
  ret = stai_runtime_init();
  assert(ret == STAI_SUCCESS);
  /* init model instance */
  ret = stai_network_init(network_context);
  assert(ret == STAI_SUCCESS);

  ret = stai_network_get_info(network_context, &info);
  assert(ret == STAI_SUCCESS);
  assert(info.n_inputs == 1);
  *number_output = STAI_NETWORK_OUT_NUM;

  /* Get the input buffer size & address */
  *nn_in_length = info.inputs[0].size_bytes;
  ret = stai_network_get_inputs(network_context, &nn_in, (stai_size *)&info.n_inputs);
  assert(ret == STAI_SUCCESS);

  /* Get the output buffers size & address */
  ret = stai_network_get_outputs(network_context, nn_out, number_output);
  assert(ret == STAI_SUCCESS);
  for (int i = 0; i < *number_output; i++)
  {
    nn_out_len[i] = info.outputs[i].size_bytes;
  }
}

static void NPURam_enable(void)
{
  __HAL_RCC_NPU_CLK_ENABLE();
  __HAL_RCC_NPU_FORCE_RESET();
  __HAL_RCC_NPU_RELEASE_RESET();

  /* Enable NPU RAMs (4x448KB) */
  __HAL_RCC_AXISRAM3_MEM_CLK_ENABLE();
  __HAL_RCC_AXISRAM4_MEM_CLK_ENABLE();
  __HAL_RCC_AXISRAM5_MEM_CLK_ENABLE();
  __HAL_RCC_AXISRAM6_MEM_CLK_ENABLE();
  __HAL_RCC_RAMCFG_CLK_ENABLE();
  RAMCFG_HandleTypeDef hramcfg = {0};
  hramcfg.Instance =  RAMCFG_SRAM3_AXI;
  HAL_RAMCFG_EnableAXISRAM(&hramcfg);
  hramcfg.Instance =  RAMCFG_SRAM4_AXI;
  HAL_RAMCFG_EnableAXISRAM(&hramcfg);
  hramcfg.Instance =  RAMCFG_SRAM5_AXI;
  HAL_RAMCFG_EnableAXISRAM(&hramcfg);
  hramcfg.Instance =  RAMCFG_SRAM6_AXI;
  HAL_RAMCFG_EnableAXISRAM(&hramcfg);
}

static void set_clk_sleep_mode(void)
{
  /*** Enable sleep mode support during NPU inference *************************/
  /* Configure peripheral clocks to remain active during sleep mode */
  /* Keep all IP's enabled during WFE so they can wake up CPU. Fine tune
   * this if you want to save maximum power
   */
  __HAL_RCC_XSPI1_CLK_SLEEP_ENABLE();    /* For display frame buffer */
  __HAL_RCC_XSPI2_CLK_SLEEP_ENABLE();    /* For NN weights */
  __HAL_RCC_NPU_CLK_SLEEP_ENABLE();      /* For NN inference */
  __HAL_RCC_CACHEAXI_CLK_SLEEP_ENABLE(); /* For NN inference */
  __HAL_RCC_LTDC_CLK_SLEEP_ENABLE();     /* For display */
  __HAL_RCC_DMA2D_CLK_SLEEP_ENABLE();    /* For display */
  __HAL_RCC_DCMIPP_CLK_SLEEP_ENABLE();   /* For camera configuration retention */
  __HAL_RCC_CSI_CLK_SLEEP_ENABLE();      /* For camera configuration retention */

  __HAL_RCC_FLEXRAM_MEM_CLK_SLEEP_ENABLE();
  __HAL_RCC_AXISRAM1_MEM_CLK_SLEEP_ENABLE();
  __HAL_RCC_AXISRAM2_MEM_CLK_SLEEP_ENABLE();
  __HAL_RCC_AXISRAM3_MEM_CLK_SLEEP_ENABLE();
  __HAL_RCC_AXISRAM4_MEM_CLK_SLEEP_ENABLE();
  __HAL_RCC_AXISRAM5_MEM_CLK_SLEEP_ENABLE();
  __HAL_RCC_AXISRAM6_MEM_CLK_SLEEP_ENABLE(); 

}

static void NPUCache_config(void)
{
  npu_cache_enable();
}

static void Security_Config(void)
{
  __HAL_RCC_RIFSC_CLK_ENABLE();
  RIMC_MasterConfig_t RIMC_master = {0};
  RIMC_master.MasterCID = RIF_CID_1;
  RIMC_master.SecPriv = RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV;
  HAL_RIF_RIMC_ConfigMasterAttributes(RIF_MASTER_INDEX_NPU, &RIMC_master);
  HAL_RIF_RIMC_ConfigMasterAttributes(RIF_MASTER_INDEX_DMA2D, &RIMC_master);
  HAL_RIF_RIMC_ConfigMasterAttributes(RIF_MASTER_INDEX_DCMIPP, &RIMC_master);
  HAL_RIF_RIMC_ConfigMasterAttributes(RIF_MASTER_INDEX_LTDC1 , &RIMC_master);
  HAL_RIF_RIMC_ConfigMasterAttributes(RIF_MASTER_INDEX_LTDC2 , &RIMC_master);
  HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_NPU , RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV);
  HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_DMA2D , RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV);
  HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_CSI    , RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV);
  HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_DCMIPP , RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV);
  HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_LTDC   , RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV);
  HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_LTDCL1 , RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV);
  HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_LTDCL2 , RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV);
}

static void IAC_Config
(void)
{
/* Configure IAC to trap illegal access events */
  __HAL_RCC_IAC_CLK_ENABLE();
  __HAL_RCC_IAC_FORCE_RESET();
  __HAL_RCC_IAC_RELEASE_RESET();
}

void IAC_IRQHandler(void)
{
  while (1)
  {
  }
}

/* ---------------------------------------------------------------------------
 * Display (800x480): three zones
 *   left band  (0-159)   : test status  - last label typed, frame number, fps, threshold
 *   centre     (160-639) : camera preview with the framing guide. Display and network use the same
 *                          square crop of the sensor, so one network-input pixel = 15x15 screen pixels:
 *                          green box = MNIST-like digit size (20 of 32 px), red box = firmware frame
 *   right band (640-799) : decision (digit in green, or "?" when abstaining) and the 32x32 network input
 * ------------------------------------------------------------------------- */
#define CAM_X0      ((LCD_FG_WIDTH - LCD_FG_HEIGHT) / 2)        /* 160 */
#define NN_PX       (LCD_FG_HEIGHT / STAI_NETWORK_IN_1_HEIGHT)  /* 15 screen px per network-input px */
#define GUIDE_SIZE  (20 * NN_PX)                                /* 300 */
#define RIGHT_X0    (CAM_X0 + LCD_FG_HEIGHT)                    /* 640 */
#define INPUT_ZOOM  4                                           /* 32x32 input shown as 128x128 */
#define ARGB4444_GREEN 0xF0F0
#define ARGB4444_GREY  0xF999
#define ARGB4444_WHITE 0xFFFF

/* Fill a rectangle of the foreground buffer being drawn (ARGB4444) */
static void Fg_FillBlock(int x, int y, int w, int h, uint16_t color)
{
  uint16_t *fb = (uint16_t *)lcd_fg_buffer[lcd_fg_buffer_rd_idx];
  for (int j = y; j < y + h; j++)
    for (int i = x; i < x + w; i++)
      fb[j * LCD_FG_WIDTH + i] = color;
}

/* Draw a Font24 character enlarged 'scale' times (Font24 is the largest font available) */
static void Fg_DrawBigChar(int x, int y, char c, int scale, uint16_t color)
{
  const sFONT *f = &Font24;
  const int bytes_per_row = (f->Width + 7) / 8;
  const uint8_t *glyph = &f->table[(c - ' ') * f->Height * bytes_per_row];
  for (int r = 0; r < f->Height; r++)
    for (int col = 0; col < f->Width; col++)
      if (glyph[r * bytes_per_row + col / 8] & (0x80 >> (col % 8)))
        Fg_FillBlock(x + col * scale, y + r * scale, scale, scale, color);
}

static void Display_NetworkOutput(uint32_t frame_id, float fps, char last_label, const uint8_t *net_img)
{
  int ret;

  ret = HAL_LTDC_SetAddress_NoReload(&hlcd_ltdc, (uint32_t) lcd_fg_buffer[lcd_fg_buffer_rd_idx], LTDC_LAYER_2);
  assert(ret == HAL_OK);
  UTIL_LCD_Clear(0);
  UTIL_LCD_SetFont(&Font20);

  /* Centre: framing guide and firmware frame */
  const int gx = CAM_X0 + (LCD_FG_HEIGHT - GUIDE_SIZE) / 2, gy = (LCD_FG_HEIGHT - GUIDE_SIZE) / 2;
  UTIL_LCD_DrawRect(gx, gy, GUIDE_SIZE, GUIDE_SIZE, UTIL_LCD_COLOR_GREEN);
  UTIL_LCD_DrawRect(gx + 1, gy + 1, GUIDE_SIZE - 2, GUIDE_SIZE - 2, UTIL_LCD_COLOR_GREEN);
  const int fr = PREPROC_BORDER * NN_PX;
  UTIL_LCD_DrawRect(CAM_X0 + fr, fr, LCD_FG_HEIGHT - 2 * fr, LCD_FG_HEIGHT - 2 * fr, UTIL_LCD_COLOR_RED);

  /* Left band: test status */
  UTIL_LCDEx_PrintfAt(10, 20, LEFT_MODE, "LABEL");
  Fg_DrawBigChar(40, 50, last_label, 3, ARGB4444_WHITE);
  UTIL_LCDEx_PrintfAt(10, 160, LEFT_MODE, "FRAME");
  UTIL_LCDEx_PrintfAt(10, 185, LEFT_MODE, "%lu", (unsigned long)frame_id);
  UTIL_LCDEx_PrintfAt(10, 230, LEFT_MODE, "%.1f fps", fps);
  UTIL_LCDEx_PrintfAt(10, 275, LEFT_MODE, "thr %.2f", ACCEPT_THRESHOLD);

  /* Right band: decision */
  const int pct = (int)(nn_top1_output_class_proba * 100.0f + 0.5f);
  if (nn_top1_output_class_proba >= ACCEPT_THRESHOLD)
  {
    Fg_DrawBigChar(RIGHT_X0 + 37, 20, (char)('0' + nn_ranking[0]), 5, ARGB4444_GREEN);
    UTIL_LCDEx_PrintfAt(RIGHT_X0 + 45, 150, LEFT_MODE, "%d%%", pct);
  }
  else
  {
    Fg_DrawBigChar(RIGHT_X0 + 37, 20, '?', 5, ARGB4444_GREY);
    UTIL_LCDEx_PrintfAt(RIGHT_X0 + 10, 150, LEFT_MODE, "ABSTAIN");
    UTIL_LCDEx_PrintfAt(RIGHT_X0 + 10, 175, LEFT_MODE, "max %d%%", pct);
  }

  /* Right band: the 32x32 network input, enlarged */
  UTIL_LCDEx_PrintfAt(RIGHT_X0 + 10, 260, LEFT_MODE, "NET INPUT");
  const int ix = RIGHT_X0 + (160 - 32 * INPUT_ZOOM) / 2, iy = 290;
  for (int y = 0; y < 32; y++)
    for (int x = 0; x < 32; x++)
    {
      uint16_t n = net_img[y * 32 + x] >> 4;
      Fg_FillBlock(ix + x * INPUT_ZOOM, iy + y * INPUT_ZOOM, INPUT_ZOOM, INPUT_ZOOM,
                   (uint16_t)(0xF000 | (n << 8) | (n << 4) | n));
    }
  UTIL_LCD_DrawRect(ix - 1, iy - 1, 32 * INPUT_ZOOM + 2, 32 * INPUT_ZOOM + 2, UTIL_LCD_COLOR_WHITE);

  SCB_CleanDCache_by_Addr(lcd_fg_buffer[lcd_fg_buffer_rd_idx], LCD_FG_FRAMEBUFFER_SIZE);
  ret = HAL_LTDC_ReloadLayer(&hlcd_ltdc, LTDC_RELOAD_VERTICAL_BLANKING, LTDC_LAYER_2);
  assert(ret == HAL_OK);
  lcd_fg_buffer_rd_idx = 1 - lcd_fg_buffer_rd_idx;
}

/**
 * @brief Run post-processing operation
 */
void Network_Postprocess(void)
{
  int ranking[NB_CLASSES];

  /**Perform ranking**/
  for (int i = 0; i < NB_CLASSES; i++)
  {
    ranking[i] = i;
  }

  Bubblesort((float *) (pp_input), ranking, NB_CLASSES);

  nn_top1_output_class_name  = classes_table[ranking[0]];
  nn_top1_output_class_proba = ((float *)(pp_input))[0];
  for (int i = 0; i < NB_CLASSES; i++)
    nn_ranking[i] = ranking[i];

  if (nn_top1_output_class_proba < ACCEPT_THRESHOLD)
  {
    nn_top1_output_class_name = "Failed to classify the actual digit";
  }
}

/**
 * @brief Bubble sorting algorithm on probabilities
 * @param prob pointer to probabilities buffer
 * @param classes pointer to classes buffer
 * @param size numer of values
 */
static void Bubblesort(float *prob, int *classes, int size)
{
  float p;
  int c;

  for (int i = 0; i < size; i++)
  {
    for (int ii = 0; ii < size - i - 1; ii++)
    {
      if (prob[ii] < prob[ii + 1])
      {
        p = prob[ii];
        prob[ii] = prob[ii + 1];
        prob[ii + 1] = p;
        c = classes[ii];
        classes[ii] = classes[ii + 1];
        classes[ii + 1] = c;
      }
    }
  }
}

#if DEBUG_DUMP_MS
/**
  * @brief  Print the exact 32x32 images of one frame, so that they can be re-run on the PC:
  *         RAW = camera luminance (0-255, before pre-processing), INP = network input (int8 + 128).
  *         One line each, 1024 bytes as 2048 hex digits (about 0.18 s per line at 115200 baud).
  */
static void Dump_Inputs(uint32_t frame_id, const uint8_t *raw_rgb, const uint8_t *net_img)
{
  static const char hex[] = "0123456789ABCDEF";
  static char line[2 * 32 * 32 + 1];
  const int n = STAI_NETWORK_IN_1_WIDTH * STAI_NETWORK_IN_1_HEIGHT;

  for (int i = 0; i < n; i++)
  {
    const uint8_t *px = &raw_rgb[3 * i];
    int gray = (299 * px[0] + 587 * px[1] + 114 * px[2]) / 1000;
    line[2 * i] = hex[gray >> 4]; line[2 * i + 1] = hex[gray & 15];
  }
  line[2 * n] = 0;
  printf("RAW,%lu,%s\r\n", (unsigned long)frame_id, line);

  for (int i = 0; i < n; i++)
  {
    line[2 * i] = hex[net_img[i] >> 4]; line[2 * i + 1] = hex[net_img[i] & 15];
  }
  printf("INP,%lu,%s\r\n", (unsigned long)frame_id, line);
}
#endif

static void LCD_init(void)
{
  BSP_LCD_Init(0, LCD_ORIENTATION_LANDSCAPE);

  /* Preview layer Init */
  LayerConfig.X0          = lcd_bg_area.X0;
  LayerConfig.Y0          = lcd_bg_area.Y0;
  LayerConfig.X1          = lcd_bg_area.X0 + lcd_bg_area.XSize;
  LayerConfig.Y1          = lcd_bg_area.Y0 + lcd_bg_area.YSize;
  LayerConfig.PixelFormat = LCD_PIXEL_FORMAT_RGB565;
  LayerConfig.Address     = (uint32_t) lcd_bg_buffer;

  BSP_LCD_ConfigLayer(0, LTDC_LAYER_1, &LayerConfig);

  LayerConfig.X0 = lcd_fg_area.X0;
  LayerConfig.Y0 = lcd_fg_area.Y0;
  LayerConfig.X1 = lcd_fg_area.X0 + lcd_fg_area.XSize;
  LayerConfig.Y1 = lcd_fg_area.Y0 + lcd_fg_area.YSize;
  LayerConfig.PixelFormat = LCD_PIXEL_FORMAT_ARGB4444;
  LayerConfig.Address = (uint32_t) lcd_fg_buffer; /* External XSPI1 PSRAM */

  BSP_LCD_ConfigLayer(0, LTDC_LAYER_2, &LayerConfig);
  UTIL_LCD_SetFuncDriver(&LCD_Driver);
  UTIL_LCD_SetLayer(LTDC_LAYER_2);
  UTIL_LCD_Clear(0x00000000);
  UTIL_LCD_SetFont(&Font20);
  UTIL_LCD_SetBackColor(0x40000000);
  UTIL_LCD_SetTextColor(UTIL_LCD_COLOR_WHITE);
}


/**
  * @brief  DCMIPP Clock Config for DCMIPP.
  * @param  hdcmipp  DCMIPP Handle
  *         Being __weak it can be overwritten by the application
  * @retval HAL_status
  */
HAL_StatusTypeDef MX_DCMIPP_ClockConfig(DCMIPP_HandleTypeDef *hdcmipp)
{
  RCC_PeriphCLKInitTypeDef RCC_PeriphCLKInitStruct = {0};
  HAL_StatusTypeDef ret = HAL_OK;

  RCC_PeriphCLKInitStruct.PeriphClockSelection = RCC_PERIPHCLK_DCMIPP;
  RCC_PeriphCLKInitStruct.DcmippClockSelection = RCC_DCMIPPCLKSOURCE_IC17;
  RCC_PeriphCLKInitStruct.ICSelection[RCC_IC17].ClockSelection = RCC_ICCLKSOURCE_PLL2;
  RCC_PeriphCLKInitStruct.ICSelection[RCC_IC17].ClockDivider = 3;
  ret = HAL_RCCEx_PeriphCLKConfig(&RCC_PeriphCLKInitStruct);
  if (ret)
  {
    return ret;
  }

  RCC_PeriphCLKInitStruct.PeriphClockSelection = RCC_PERIPHCLK_CSI;
  RCC_PeriphCLKInitStruct.ICSelection[RCC_IC18].ClockSelection = RCC_ICCLKSOURCE_PLL1;
  RCC_PeriphCLKInitStruct.ICSelection[RCC_IC18].ClockDivider = 40;
  ret = HAL_RCCEx_PeriphCLKConfig(&RCC_PeriphCLKInitStruct);
  if (ret)
  {
    return ret;
  }

  return ret;
}

static void SystemClock_Config(void)
{
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_PeriphCLKInitTypeDef RCC_PeriphCLKInitStruct = {0};

  /* Ensure VDDCORE=0.9V before increasing the system frequency */
  BSP_SMPS_Init(SMPS_VOLTAGE_OVERDRIVE);

  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_NONE;

  /* PLL1 = 64 x 25 / 2 = 800MHz */
  RCC_OscInitStruct.PLL1.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL1.PLLSource = RCC_PLLSOURCE_HSI;
  RCC_OscInitStruct.PLL1.PLLM = 2;
  RCC_OscInitStruct.PLL1.PLLN = 25;
  RCC_OscInitStruct.PLL1.PLLFractional = 0;
  RCC_OscInitStruct.PLL1.PLLP1 = 1;
  RCC_OscInitStruct.PLL1.PLLP2 = 1;

  /* PLL2 = 64 x 125 / 8 = 1000MHz */
  RCC_OscInitStruct.PLL2.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL2.PLLSource = RCC_PLLSOURCE_HSI;
  RCC_OscInitStruct.PLL2.PLLM = 8;
  RCC_OscInitStruct.PLL2.PLLFractional = 0;
  RCC_OscInitStruct.PLL2.PLLN = 125;
  RCC_OscInitStruct.PLL2.PLLP1 = 1;
  RCC_OscInitStruct.PLL2.PLLP2 = 1;

  /* PLL3 = (64 x 225 / 8) / (1 * 2) = 900MHz */
  RCC_OscInitStruct.PLL3.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL3.PLLSource = RCC_PLLSOURCE_HSI;
  RCC_OscInitStruct.PLL3.PLLM = 8;
  RCC_OscInitStruct.PLL3.PLLN = 225;
  RCC_OscInitStruct.PLL3.PLLFractional = 0;
  RCC_OscInitStruct.PLL3.PLLP1 = 1;
  RCC_OscInitStruct.PLL3.PLLP2 = 2;

  /* PLL4 = (64 x 225 / 8) / (6 * 6) = 50 MHz */
  RCC_OscInitStruct.PLL4.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL4.PLLSource = RCC_PLLSOURCE_HSI;
  RCC_OscInitStruct.PLL4.PLLM = 8;
  RCC_OscInitStruct.PLL4.PLLFractional = 0;
  RCC_OscInitStruct.PLL4.PLLN = 225;
  RCC_OscInitStruct.PLL4.PLLP1 = 6;
  RCC_OscInitStruct.PLL4.PLLP2 = 6;

  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    while(1);
  }

  RCC_ClkInitStruct.ClockType = (RCC_CLOCKTYPE_CPUCLK | RCC_CLOCKTYPE_SYSCLK |
                                 RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_PCLK1 |
                                 RCC_CLOCKTYPE_PCLK2 | RCC_CLOCKTYPE_PCLK4 |
                                 RCC_CLOCKTYPE_PCLK5);

  /* CPU CLock (sysa_ck) = ic1_ck = PLL1 output/ic1_divider = 800 MHz */
  RCC_ClkInitStruct.CPUCLKSource = RCC_CPUCLKSOURCE_IC1;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_IC2_IC6_IC11;
  RCC_ClkInitStruct.IC1Selection.ClockSelection = RCC_ICCLKSOURCE_PLL1;
  RCC_ClkInitStruct.IC1Selection.ClockDivider = 1;

  /* AXI Clock (sysb_ck) = ic2_ck = PLL1 output/ic2_divider = 400 MHz */
  RCC_ClkInitStruct.IC2Selection.ClockSelection = RCC_ICCLKSOURCE_PLL1;
  RCC_ClkInitStruct.IC2Selection.ClockDivider = 2;

  /* NPU Clock (sysc_ck) = ic6_ck = PLL2 output/ic6_divider = 1000 MHz */
  RCC_ClkInitStruct.IC6Selection.ClockSelection = RCC_ICCLKSOURCE_PLL2;
  RCC_ClkInitStruct.IC6Selection.ClockDivider = 1;

  /* AXISRAM3/4/5/6 Clock (sysd_ck) = ic11_ck = PLL3 output/ic11_divider = 900 MHz */
  RCC_ClkInitStruct.IC11Selection.ClockSelection = RCC_ICCLKSOURCE_PLL3;
  RCC_ClkInitStruct.IC11Selection.ClockDivider = 1;

  /* HCLK = sysb_ck / HCLK divider = 200 MHz */
  RCC_ClkInitStruct.AHBCLKDivider = RCC_HCLK_DIV2;

  /* PCLKx = HCLK / PCLKx divider = 200 MHz */
  RCC_ClkInitStruct.APB1CLKDivider = RCC_APB1_DIV1;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_APB2_DIV1;
  RCC_ClkInitStruct.APB4CLKDivider = RCC_APB4_DIV1;
  RCC_ClkInitStruct.APB5CLKDivider = RCC_APB5_DIV1;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct) != HAL_OK)
  {
    while(1);
  }

  RCC_PeriphCLKInitStruct.PeriphClockSelection = 0;

  /* XSPI1 kernel clock (ck_ker_xspi1) = HCLK = 200MHz */
  RCC_PeriphCLKInitStruct.PeriphClockSelection |= RCC_PERIPHCLK_XSPI1;
  RCC_PeriphCLKInitStruct.Xspi1ClockSelection = RCC_XSPI1CLKSOURCE_HCLK;

  /* XSPI2 kernel clock (ck_ker_xspi1) = HCLK =  200MHz */
  RCC_PeriphCLKInitStruct.PeriphClockSelection |= RCC_PERIPHCLK_XSPI2;
  RCC_PeriphCLKInitStruct.Xspi2ClockSelection = RCC_XSPI2CLKSOURCE_HCLK;

  if (HAL_RCCEx_PeriphCLKConfig(&RCC_PeriphCLKInitStruct) != HAL_OK)
  {
    while (1);
  }
}

static void CONSOLE_Config()
{
  GPIO_InitTypeDef gpio_init;

  __HAL_RCC_USART1_CLK_ENABLE();
  __HAL_RCC_GPIOE_CLK_ENABLE();

 /* DISCO & NUCLEO USART1 (PE5/PE6) */
  gpio_init.Mode      = GPIO_MODE_AF_PP;
  gpio_init.Pull      = GPIO_PULLUP;
  gpio_init.Speed     = GPIO_SPEED_FREQ_HIGH;
  gpio_init.Pin       = GPIO_PIN_5 | GPIO_PIN_6;
  gpio_init.Alternate = GPIO_AF7_USART1;
  HAL_GPIO_Init(GPIOE, &gpio_init);

  huart1.Instance          = USART1;
  huart1.Init.BaudRate     = 115200;
  huart1.Init.Mode         = UART_MODE_TX_RX;
  huart1.Init.Parity       = UART_PARITY_NONE;
  huart1.Init.WordLength   = UART_WORDLENGTH_8B;
  huart1.Init.StopBits     = UART_STOPBITS_1;
  huart1.Init.HwFlowCtl    = UART_HWCONTROL_NONE;
  huart1.Init.OverSampling = UART_OVERSAMPLING_8;
  if (HAL_UART_Init(&huart1) != HAL_OK)
  {
    while (1);
  }
}

int _write(int file, char *ptr, int len)
{
  HAL_StatusTypeDef status;

  if ((file != STDOUT_FILENO) && (file != STDERR_FILENO)) {
      errno = EBADF;
      return -1;
  }

  status = HAL_UART_Transmit(&huart1, (uint8_t*)ptr, len, ~0);

  return (status == HAL_OK ? len : 0);
}

void npu_cache_enable_clocks_and_reset(void)
{
  __HAL_RCC_CACHEAXIRAM_MEM_CLK_ENABLE();
  __HAL_RCC_CACHEAXI_CLK_ENABLE();
  __HAL_RCC_CACHEAXI_FORCE_RESET();
  __HAL_RCC_CACHEAXI_RELEASE_RESET();
}

void npu_cache_disable_clocks_and_reset(void)
{
  __HAL_RCC_CACHEAXIRAM_MEM_CLK_DISABLE();
  __HAL_RCC_CACHEAXI_CLK_DISABLE();
  __HAL_RCC_CACHEAXI_FORCE_RESET();
}

#ifdef  USE_FULL_ASSERT

/**
  * @brief  Reports the name of the source file and the source line number
  *         where the assert_param error has occurred.
  * @param  file: pointer to the source file name
  * @param  line: assert_param error line source number
  * @retval None
  */
void assert_failed(uint8_t* file, uint32_t line)
{
  UNUSED(file);
  UNUSED(line);
  __BKPT(0);
  while (1)
  {
  }
}

#endif

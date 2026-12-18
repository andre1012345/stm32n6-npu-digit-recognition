/**
 * @file    preprocess.c
 * @brief   Pre-processing of the camera image into an MNIST-like network input (thesis, Section 4.4).
 *          The same steps are implemented in Python in Training/scripts/lib/preprocess.py, which reproduces this
 *          code exactly and is used for every simulation of the thesis.
 */
#include "preprocess.h"
#include "app_settings.h"

#define W  STAI_NETWORK_IN_1_WIDTH
#define H  STAI_NETWORK_IN_1_HEIGHT
#define N  (W * H)

/* In both modes: val = inverted luminance in [0, 1] (ink -> close to 1, paper -> close to 0), and the result v in
   [0, 1] is written to the three int8 channels as (int)(255 v) - 128. The arithmetic is written out in the loops:
   the firmware is built with -Os, which does not inline helper functions, and the time of this step is measured. */

/* Mode 0 (first firmware): one global threshold halfway between the darkest and the brightest pixel */
static void Preprocess_Global(const uint8_t *src, int8_t *dst)
{
  float vmin = 1.0f, vmax = 0.0f;
  for (int i = 0; i < N; i++)
  {
    float gray = 0.299f * src[3 * i] + 0.587f * src[3 * i + 1] + 0.114f * src[3 * i + 2];
    float val  = (255.0f - gray) / 255.0f;
    if (val < vmin) vmin = val;
    if (val > vmax) vmax = val;
  }
  float midpt = (vmin + vmax) * 0.5f;
  float hi_range = vmax - midpt;
  if (hi_range < 0.005f) hi_range = 0.005f;

  for (int i = 0; i < N; i++)
  {
    float gray = 0.299f * src[3 * i] + 0.587f * src[3 * i + 1] + 0.114f * src[3 * i + 2];
    float val  = (255.0f - gray) / 255.0f;
    float v = (val <= midpt) ? 0.0f : (val - midpt) / hi_range;
    if (v > 1.0f) v = 1.0f;
    dst[3 * i] = dst[3 * i + 1] = dst[3 * i + 2] = (int8_t)((int)(v * 255.0f) - 128);
  }
}

/* Mode 1: the background of each pixel is the mean of a (2R+1)x(2R+1) window around it, computed with an integral
   image and cut at the image border. Subtracting it removes slow shading such as the darkening of the corners and
   keeps the thin strokes. Small residuals and the frame are set to zero; the rest is stretched to [0, 1]. */
static void Preprocess_Local(const uint8_t *src, int8_t *dst)
{
  static float val[N];
  static float integ[(W + 1) * (H + 1)];

  for (int i = 0; i < N; i++)
  {
    float gray = 0.299f * src[3 * i] + 0.587f * src[3 * i + 1] + 0.114f * src[3 * i + 2];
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
      float bg = sum / (float)((y1 - y0 + 1) * (x1 - x0 + 1));
      float d = val[y * W + x] - bg;
      if (d < PREPROC_MIN_CONTRAST) d = 0.0f;
      if (x < PREPROC_BORDER || x >= W - PREPROC_BORDER ||
          y < PREPROC_BORDER || y >= H - PREPROC_BORDER) d = 0.0f;   /* empty frame, as in MNIST */
      val[y * W + x] = d;                                               /* val now holds the residual */
      if (d > dmax) dmax = d;
    }
  }

  /* No stroke found (flat scene): the input stays black */
  float scale = (dmax < 0.05f) ? 0.0f : 1.0f / (PREPROC_STRETCH * dmax);
  for (int i = 0; i < N; i++)
  {
    float v = val[i] * scale;
    if (v > 1.0f) v = 1.0f;
    dst[3 * i] = dst[3 * i + 1] = dst[3 * i + 2] = (int8_t)((int)(v * 255.0f) - 128);
  }
}

void Preprocess(const uint8_t *src, int8_t *dst, int mode)
{
  if (mode == 0)
    Preprocess_Global(src, dst);
  else
    Preprocess_Local(src, dst);
}

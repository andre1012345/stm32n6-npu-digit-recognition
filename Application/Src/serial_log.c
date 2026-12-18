/**
 * @file    serial_log.c
 * @brief   Lines written on the serial port in camera mode (format in serial_log.h). The logs are read by
 *          Training/scripts/lib/logs.py.
 */
#include <stdio.h>
#include <string.h>
#include "serial_log.h"
#include "app_settings.h"

void Log_Frame(uint32_t frame_id, Decision_t d, uint32_t npu_us)
{
  printf("FRM,%lu,%d,%.3f,%d,%lu\r\n", (unsigned long)frame_id, d.digit, d.prob, d.answered, (unsigned long)npu_us);
}

/* The exact 32x32 images of one frame, so that they can be run again on the PC. One line each, 1024 bytes as
   2048 hex digits (about 0.18 s per line at 115200 baud). */
void Log_Images(uint32_t frame_id, const uint8_t *raw_rgb, const uint8_t *net_img)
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

/* Adds one frame; every TIMING_PERIOD_FRAMES frames writes the TIM line and starts again. The image dumps, when
   on, are outside the stages and only lower the fps. */
void Log_StageTimes(StageTimes_t *t, const uint32_t stage_cycles[N_STAGES], uint32_t frame_id, int dump_on)
{
  for (int k = 0; k < N_STAGES; k++)
    Stat_Add(&t->st[k], stage_cycles[k]);
  if (t->st[STAGE_TOTAL].n < TIMING_PERIOD_FRAMES)
    return;

  uint32_t el_ms = HAL_GetTick() - t->t0_ms;
  uint32_t n = t->st[STAGE_TOTAL].n;
  printf("TIM,%lu,%lu,%lu,%.2f,%d", (unsigned long)frame_id, (unsigned long)n, (unsigned long)el_ms,
         n * 1000.0f / (float)el_ms, dump_on);
  for (int k = 0; k < N_STAGES; k++)
    printf(",%.1f", Cycles_To_Us((double)t->st[k].sum / t->st[k].n));
  printf("\r\n");
  memset(t->st, 0, sizeof(t->st));
  t->t0_ms = HAL_GetTick();
}

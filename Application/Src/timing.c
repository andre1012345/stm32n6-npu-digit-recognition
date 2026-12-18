/**
 * @file    timing.c
 * @brief   Time measurement with the cycle counter (DWT) of the Cortex-M55.
 */
#include <stdio.h>
#include "timing.h"

uint32_t cpu_hz;

void Timing_Init(void)
{
  DCB->DEMCR |= DCB_DEMCR_TRCENA_Msk;
  DWT->CYCCNT = 0;
  DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
  cpu_hz = HAL_RCC_GetCpuClockFreq();
}

void Stat_Add(Stat_t *s, uint32_t cycles)
{
  if (s->n == 0 || cycles < s->min) s->min = cycles;
  if (cycles > s->max) s->max = cycles;
  s->sum += cycles;
  s->n++;
}

float Cycles_To_Us(double cycles)
{
  return (float)(cycles * 1e6 / (double)cpu_hz);
}

void Stat_Print(const char *name, const Stat_t *s)
{
  if (s->n == 0) return;
  printf("[BENCH] %-10s avg=%8.1f us  min=%8.1f us  max=%8.1f us  (n=%lu)\r\n", name,
         Cycles_To_Us((double)s->sum / s->n), Cycles_To_Us(s->min), Cycles_To_Us(s->max), (unsigned long)s->n);
}

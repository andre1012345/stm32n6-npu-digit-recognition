/**
 * @file    timing.h
 * @brief   Time measurement with the cycle counter (DWT) of the Cortex-M55: one CPU cycle of resolution.
 */
#ifndef TIMING_H
#define TIMING_H

#include <stdint.h>
#include "stm32n6xx_hal.h"

/* Running statistics of a time, in CPU cycles */
typedef struct { uint64_t sum; uint32_t min, max, n; } Stat_t;

extern uint32_t cpu_hz;   /* CPU clock, set by Timing_Init */

void  Timing_Init(void);
void  Stat_Add(Stat_t *s, uint32_t cycles);
float Cycles_To_Us(double cycles);
void  Stat_Print(const char *name, const Stat_t *s);   /* [BENCH] line: mean, min and max in microseconds */

static inline uint32_t Cycles_Now(void) { return DWT->CYCCNT; }

#endif /* TIMING_H */

/**
 * @file    hardware.h
 * @brief   Start-up of the board (code of the ST example, in hardware.c).
 */
#ifndef HARDWARE_H
#define HARDWARE_H

#include <stdint.h>
#include "stm32n6xx_hal.h"

void Hardware_Init(void);            /* clocks, caches, NPU memories, external RAM and flash, security, console */
int  Console_ReadKey(uint8_t *key);  /* 1 if a key was typed in the serial terminal (does not wait) */

#endif /* HARDWARE_H */

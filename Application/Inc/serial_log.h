/**
 * @file    serial_log.h
 * @brief   Lines written on the serial port in camera mode, one event per line, comma separated, fixed prefix
 *          (thesis, Section 5.1, Table 5.1):
 *            LOG,frame,setting=value...                settings at start-up, and every change made with a key
 *            LBL,frame,key                             key typed by the tester (ground truth, ignored by the algorithm)
 *            FRM,frame,digit,prob,answered,npu_us      every frame
 *            RAW,frame,<1024 bytes in hex>             32x32 camera luminance, every DUMP_PERIOD_MS
 *            INP,frame,<1024 bytes in hex>             32x32 network input (int8 + 128), same frames as RAW
 *            TIM,frame,frames,ms,fps,dump,<8 times>    mean time of each stage in us, every TIMING_PERIOD_FRAMES
 *            UPD,... and BEN,...                       last-layer training only (last_layer_training.c)
 */
#ifndef SERIAL_LOG_H
#define SERIAL_LOG_H

#include <stdint.h>
#include "nn.h"
#include "timing.h"

/* Stages of the camera loop, in order; the time of each is the difference between consecutive timestamps */
enum { STAGE_ISP, STAGE_CAPTURE, STAGE_PREPROC, STAGE_NPU, STAGE_POSTPROC, STAGE_DISPLAY, STAGE_UART, STAGE_TOTAL,
       N_STAGES };

typedef struct
{
  Stat_t   st[N_STAGES];
  uint32_t t0_ms;
} StageTimes_t;

void Log_Frame(uint32_t frame_id, Decision_t d, uint32_t npu_us);
void Log_Images(uint32_t frame_id, const uint8_t *raw_rgb, const uint8_t *net_img);
void Log_StageTimes(StageTimes_t *t, const uint32_t stage_cycles[N_STAGES], uint32_t frame_id, int dump_on);

#endif /* SERIAL_LOG_H */

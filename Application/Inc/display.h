/**
 * @file    display.h
 * @brief   The 800x480 display: camera preview with the framing guide, test status and decision (thesis, Section 4.3.5).
 */
#ifndef DISPLAY_H
#define DISPLAY_H

#include <stdint.h>
#include "nn.h"

void     Display_Init(uint32_t camera_width, uint32_t camera_height);
uint8_t *Display_CameraBuffer(void);   /* buffer of the camera preview, filled by the display pipe of the camera */
void     Display_Update(uint32_t frame_id, float fps, char label, Decision_t d, const uint8_t *net_img);

#endif /* DISPLAY_H */

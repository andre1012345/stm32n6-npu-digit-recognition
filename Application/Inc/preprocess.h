/**
 * @file    preprocess.h
 * @brief   Pre-processing: turns the 32x32 camera image (dark ink on white paper) into an MNIST-like network input
 *          (bright ink on a black background), quantised to int8. Thesis, Section 4.4.
 */
#ifndef PREPROCESS_H
#define PREPROCESS_H

#include <stdint.h>

/**
 * @param src   32x32 RGB888 image, 3 bytes per pixel
 * @param dst   network input, 32x32x3 int8 (the three channels are equal), value = round_down(255 v) - 128
 * @param mode  1 = local background subtraction (used on the board); 0 = global threshold of the first firmware
 */
void Preprocess(const uint8_t *src, int8_t *dst, int mode);

#endif /* PREPROCESS_H */

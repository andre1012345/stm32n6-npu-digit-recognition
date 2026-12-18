/**
 * @file    last_layer_training.h
 * @brief   Last layer of the network computed and trained on the CPU of the board (thesis, Section 7.3).
 *          Used only with the feature_extractor model (LAST_LAYER_ON_CPU): the NPU computes the 64 values that enter
 *          the last layer, and the CPU turns them into the probabilities of the ten digits. The starting weights
 *          are those of the baseline network (Model/last_layer.h, written by install_model.bat).
 */
#ifndef LAST_LAYER_TRAINING_H
#define LAST_LAYER_TRAINING_H

#include <stdint.h>
#include "nn.h"

void     LL_Reset(void);                                 /* weights back to the baseline (key r) */
void     LL_Forward(const int8_t *features, float p[NB_CLASSES]);
int      LL_ToggleTraining(void);                        /* key t: training on/off, returns the new state */
void     LL_NewSheet(void);                              /* a label key was typed: a new sheet starts */
void     LL_OnFrame(uint32_t frame_id, char label, Decision_t d);   /* one update if the rule says so */
void     LL_Benchmark(void);                             /* key b: the 500 MNIST images with the current weights */

#endif /* LAST_LAYER_TRAINING_H */

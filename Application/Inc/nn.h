/**
 * @file    nn.h
 * @brief   The network on the NPU: initialisation, one inference, and the conversion of its output into the
 *          probabilities of the ten digits.
 */
#ifndef NN_H
#define NN_H

#include <stdint.h>
#include "stai.h"
#include "app_config.h"

/* Decision on one image */
typedef struct
{
  int   digit;      /* most likely digit */
  float prob;       /* its probability */
  int   answered;   /* 1 if prob >= ACCEPT_THRESHOLD, 0 if the system abstains */
} Decision_t;

void          NN_Init(void);
int8_t       *NN_Input(void);    /* input buffer, 32x32x3 int8: inside the working memory of the NPU, overwritten by
                                    the inference, so it must be copied first if it is needed afterwards */
uint32_t      NN_Run(void);      /* one inference on the content of NN_Input(); returns its time in CPU cycles */
const int8_t *NN_Output(void);   /* raw int8 output of the last inference (10 values, or 64 with LAST_LAYER_ON_CPU) */

/* Probabilities of the ten digits for the last inference, in digit order */
void          NN_Probabilities(float p[NB_CLASSES]);
Decision_t    NN_Decide(const float p[NB_CLASSES]);

#endif /* NN_H */

/**
 * @file    benchmark.h
 * @brief   Benchmark mode (TEST_MODE 2): the first 500 MNIST test images, stored in the firmware, through the
 *          network on the NPU, with no camera (thesis, Sections 4.3.3, 6.2 and 6.4).
 */
#ifndef BENCHMARK_H
#define BENCHMARK_H

void Benchmark_Run(void);

#endif /* BENCHMARK_H */

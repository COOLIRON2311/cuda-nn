#pragma once
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#ifdef __INTELLISENSE__
#define CUDA_KERNEL(...)
#else
#define CUDA_KERNEL(...) <<< __VA_ARGS__ >>>
#endif

void invoke_sigmoid_kernel(size_t BLK, size_t TPB, float* sigmoid, size_t len);
void invoke_diff_kernel(size_t BLK, size_t TPB, const float* fc2, const float* y, float* diff, size_t len);
void invoke_w2_dsigma_kernel(size_t BLK, size_t TPB, const float* w2, float* sigmoid, size_t rows, size_t cols);
void invoke_einsum_kernel(dim3 BLK, dim3 TPB, const float* w2_sigma, const float* x1, float* grad_fc2_w1, size_t batch_size, size_t groups, size_t group_size);
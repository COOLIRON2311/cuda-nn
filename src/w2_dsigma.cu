#include "kernels.h"

__device__ float __fmul_rn(float x, float y);

__global__ void w2_dsigma_kernel(const float* w2, float* sigmoid, size_t rows, size_t cols)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < rows * cols)
	{
		//float sigma = sigmoid[i];
		//sigma *= w2[i / rows] * (1.0f - sigma);
		//sigmoid[i] = sigma;

		float sigma = sigmoid[i];
		float w2_j = w2[i / rows];
		float dsigma = __fmul_rn(sigma, 1.0f - sigma);
		sigmoid[i] = __fmul_rn(w2_j, dsigma);
	}
}

void invoke_w2_dsigma_kernel(size_t BLK, size_t TPB, const float* w2, float* sigmoid, size_t rows, size_t cols)
{
	w2_dsigma_kernel CUDA_KERNEL(BLK, TPB) (w2, sigmoid, rows, cols);
}
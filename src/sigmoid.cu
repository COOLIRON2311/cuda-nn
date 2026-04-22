#include "kernels.h"
//#include <cmath>

__device__ float __expf(float x);
__device__ float __frcp_rn(float x);

__global__ void sigmoid_kernel(float* sigmoid, size_t len)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < len)
	{
		//sigmoid[i] = 1.0f / (1.0f + exp(-sigmoid[i]));
		float tau = sigmoid[i];
		sigmoid[i] = __frcp_rn(1.0f + __expf(-tau));
	}
}

void invoke_sigmoid_kernel(size_t BLK, size_t TPB, float* sigmoid, size_t len)
{
	sigmoid_kernel CUDA_KERNEL(BLK, TPB) (sigmoid, len);
}
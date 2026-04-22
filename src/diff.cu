#include "kernels.h"

__device__ float __fsub_rn(float x, float y);

__global__ void diff_kernel(const float* fc2, const float* y, float* diff, size_t len)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < len)
	{
		//diff[i] = fc2[i] - y[i];
		float _fc2 = fc2[i];
		float _y = y[i];
		diff[i] = __fsub_rn(_fc2, _y);
	}
}

void invoke_diff_kernel(size_t BLK, size_t TPB, const float* fc2, const float* y, float* diff, size_t len)
{
	diff_kernel CUDA_KERNEL(BLK, TPB) (fc2, y, diff, len);
}
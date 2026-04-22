#include "kernels.h"

__global__ void einsum_kernel(const float* w2_sigma, const float* x1, float* grad_fc2_w1, size_t batch_size, size_t groups, size_t group_size)
{
	int b = blockIdx.x * blockDim.x + threadIdx.x;
	int s = blockIdx.y * blockDim.y + threadIdx.y;
	
	// grad_fc2_w1 = np.einsum('bg,bgs->bs', w2_dsigma, self.x1)
	// for b in batch: grad_fc2_w1[b] = groups *dot* groups x group_size
	// batch x groups *dot* batch x groups x group_size
	float acc = 0;
	for (size_t g = 0; g < groups; g++) 
	{
		acc += w2_sigma[b + g * batch_size] * x1[b + g*batch_size + s * batch_size * groups];
	}
	grad_fc2_w1[b + s * batch_size] = acc;
}

void invoke_einsum_kernel(dim3 BLK, dim3 TPB, const float* w2_sigma, const float* x1, float* grad_fc2_w1, size_t batch_size, size_t groups, size_t group_size)
{
	einsum_kernel CUDA_KERNEL(BLK, TPB)(w2_sigma, x1, grad_fc2_w1, batch_size, groups, group_size);
}
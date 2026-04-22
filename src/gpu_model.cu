#include <cublas_v2.h>
#include "kernels.h"
#include <fstream>
#include "gpu_model.h"
#include "util.h"

GPUModel::GPUModel(bool randomize)
{
	cudaMalloc(&w1, group_size * sizeof(float));
	cudaMalloc(&w2, groups * sizeof(float));

	x1 = nullptr;
	fc2 = nullptr;
	cudaMalloc(&sigmoid, batch_size * groups * sizeof(float));
	cudaMalloc(&diff, batch_size * sizeof(float));
	cudaMalloc(&grad_fc2_w1, batch_size * group_size * sizeof(float));

	if (randomize)
		init_random_w_gpu(w1, w2);
	else
		load_weights("weights/w1.bin", "weights/w2.bin");
	cublasCreate(&cublasHandle);
	cublasSetMathMode(cublasHandle, CUBLAS_TENSOR_OP_MATH);
}

GPUModel::~GPUModel()
{
	cudaFree(w1);
	cudaFree(w2);
	cudaFree(sigmoid);
	cudaFree(diff);
	cudaFree(grad_fc2_w1);
}

void GPUModel::forward(float* x, float* y)
{
	x1 = x;

	// self.fc1 = np.dot(self.x1, self.w1)
	cublasSgemm(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N,
		batch_size * groups, 1, group_size, &one, x1, batch_size * groups, w1, group_size, &zero, sigmoid, batch_size * groups
	);

	// self.sigmoid = 1 / (1 + np.exp(-self.fc1))
	constexpr int dim_sigmoid = batch_size * groups;
	invoke_sigmoid_kernel((dim_sigmoid + 255) / 256, 256, sigmoid, dim_sigmoid);

	fc2 = y;

	// self.fc2 = np.dot(self.sigmoid, self.w2)
	cublasSgemm(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N,
		batch_size, 1, groups, &one, sigmoid, batch_size, w2, groups, &zero, fc2, batch_size
	);
}

void GPUModel::backward(float* y, float* grad_loss_w1, float* grad_loss_w2)
{
	// diff = self.fc2 - y
	invoke_diff_kernel((batch_size + 255) / 256, 256, fc2, y, diff, batch_size);

	// grad_loss_w2 = 2 * np.dot(diff, self.sigmoid)
	cublasSgemm(cublasHandle, CUBLAS_OP_T, CUBLAS_OP_N,
		1, groups, batch_size, &two, diff, batch_size, sigmoid, batch_size, &zero, grad_loss_w2, 1
	);

	// dsigma = self.sigmoid * (1 - self.sigmoid)
	// w2_dsigma = self.w2.reshape((1, groups)) * dsigma
	constexpr int dim_sigmoid = batch_size * groups;
	invoke_w2_dsigma_kernel((dim_sigmoid + 255) / 256, 256, w2, sigmoid, batch_size, groups);

	// grad_fc2_w1 = np.einsum('bg,bgs->bs', w2_dsigma, self.x1)
	invoke_einsum_kernel(dim3((batch_size + 15) / 16, (group_size + 15) / 16, 1), dim3(16, 16, 1), sigmoid, x1, grad_fc2_w1, batch_size, groups, group_size);

	cublasSgemm(cublasHandle, CUBLAS_OP_T, CUBLAS_OP_N,
		1, group_size, batch_size, &two, diff, batch_size, grad_fc2_w1, batch_size, &zero, grad_loss_w1, 1);
}

void GPUModel::load_weights(const std::string& w1_path, const std::string& w2_path)
{
	float* h_w1 = new float[group_size];
	float* h_w2 = new float[groups];

	std::ifstream f1(w1_path, std::ios::binary);
	if (f1.is_open())
	{
		f1.read(reinterpret_cast<char*>(h_w1), group_size * sizeof(float));
	}

	std::ifstream f2(w2_path, std::ios::binary);
	if (f2.is_open())
	{
		f2.read(reinterpret_cast<char*>(h_w2), groups * sizeof(float));
	}

	cudaMemcpy(w1, h_w1, group_size * sizeof(float), cudaMemcpyHostToDevice);
	cudaMemcpy(w2, h_w2, groups * sizeof(float), cudaMemcpyHostToDevice);

	delete[] h_w1;
	delete[] h_w2;
}

void GPUModel::init_random_w_gpu(float* w1, float* w2)
{
	float* h_w1 = new float[group_size];
	float* h_w2 = new float[groups];

	init_random_w(h_w1, h_w2);

	cudaMemcpy(w1, h_w1, group_size * sizeof(float), cudaMemcpyHostToDevice);
	cudaMemcpy(w2, h_w2, groups * sizeof(float), cudaMemcpyHostToDevice);

	delete[] h_w1;
	delete[] h_w2;
}

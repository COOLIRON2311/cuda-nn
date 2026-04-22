#include <iostream>
#include <chrono>
#include <format>
#include "demo.h"
#include "util.h"
#include "kernels.h"
#include "cpu_model.h"
#include "gpu_model.h"

using namespace std;
using namespace std::chrono;

void compare_to_python()
{
	CPUModel model;
	cout << "================================ Compare to Python ================================" << endl;

	float* ds = new float[batch_size * dim_x];
	load_matrix("data/data.bin", ds, batch_size, dim_x);

	float* x = new float[batch_size * dim_x];
	convert_rm2d_to_cm3d(ds, batch_size, dim_x, x, batch_size, groups, group_size);
	delete[] ds;

	float* y0 = new float[batch_size];
	load_matrix("data/y0.bin", y0, 1, batch_size);

	cout << "Comparing... ";

	// Forward
	float* y_pred = new float[batch_size];
	model.forward(x, y_pred);
	//cout << "y_pred_cpu:" << endl;
	//print_mat_cm(y_pred, 1, batch_size);

	float epsilon = 1e-3;
	for (size_t i = 0; i < batch_size; i++)
	{
		if (abs(y0[i] - y_pred[i]) > epsilon)
			cout << std::format("Mismatch: y0 = {}, y_pred = {}", y0[i], y_pred[i]) << endl;
	}

	cout << "OK" << endl;

	// Backward
	float* y_true = new float[batch_size];
	for (size_t i = 0; i < batch_size; i++)
		y_true[i] = 1.0f;

	float* grad_loss_w2 = new float[groups];
	float* grad_loss_w1 = new float[group_size];
	model.backward(y_true, grad_loss_w1, grad_loss_w2);
	//cout << "grad_w2_cpu:" << endl;
	//print_mat_cm(grad_loss_w2, 1, groups);

	//cout << "grad_w1_cpu:" << endl;
	//print_mat_cm(grad_loss_w1, 1, group_size);


	delete[] x;
	delete[] y0;
	delete[] y_pred;
	delete[] y_true;
	delete[] grad_loss_w1;
	delete[] grad_loss_w2;
}

void compare_gpu_to_cpu()
{
	CPUModel cpu_model;
	GPUModel gpu_model;
	cout << "================================ Compare GPU to CPU ================================" << endl;

	cudaEvent_t startCUDA, stopCUDA;
	std::chrono::steady_clock::time_point startCPU, stopCPU;
	cudaEventCreate(&startCUDA);
	cudaEventCreate(&stopCUDA);
	float elapsedTimeCUDA;

	float* ds = new float[batch_size * dim_x];
	load_matrix("data/data.bin", ds, batch_size, dim_x);

#pragma region Forward_CPU
	float* h_x = new float[batch_size * dim_x];
	convert_rm2d_to_cm3d(ds, batch_size, dim_x, h_x, batch_size, groups, group_size);
	float* y_pred_cpu = new float[batch_size];
	delete[] ds;

	startCPU = high_resolution_clock::now();
	cpu_model.forward(h_x, y_pred_cpu);
	stopCPU = high_resolution_clock::now();
#pragma endregion

#pragma region Forward_GPU
	float* d_x, * y_pred_gpu_d;
	cudaMalloc(&d_x, batch_size * dim_x * sizeof(float));
	cudaMemcpy(d_x, h_x, batch_size * dim_x * sizeof(float), cudaMemcpyHostToDevice);
	cudaMalloc(&y_pred_gpu_d, batch_size * sizeof(float));

	cudaEventRecord(startCUDA, 0);
	gpu_model.forward(d_x, y_pred_gpu_d);
	cudaEventRecord(stopCUDA, 0);
	cudaEventSynchronize(stopCUDA);
	cudaEventElapsedTime(&elapsedTimeCUDA, startCUDA, stopCUDA);

	float* y_pred_gpu_h = new float[batch_size];
	cudaMemcpy(y_pred_gpu_h, y_pred_gpu_d, batch_size * sizeof(float), cudaMemcpyDeviceToHost);
	//cout << "y_pred_gpu:" << endl;
	//print_mat_cm(y_pred_gpu_h, 1, batch_size);
#pragma endregion

	float epsilon = 1e-3;
	for (size_t i = 0; i < batch_size; i++)
	{
		if (abs(y_pred_cpu[i] - y_pred_gpu_h[i]) > epsilon)
			cout << std::format("Mismatch: y_pred_cpu = {}, y_pred_gpu = {}", y_pred_cpu[i], y_pred_gpu_h[i]) << endl;
	}

	cout << std::format("CPU forward time = {} ms", duration_cast<milliseconds>(stopCPU - startCPU).count()) << endl;
	cout << std::format("GPU forward time = {} ms", elapsedTimeCUDA) << endl;
	cout << endl;

#pragma region Backward_CPU
	float* grad_loss_w1_cpu = new float[group_size];
	float* grad_loss_w2_cpu = new float[groups];
	float* y_true_h = new float[batch_size];
	for (size_t i = 0; i < batch_size; i++)
		y_true_h[i] = 1.0f;

	startCPU = high_resolution_clock::now();
	cpu_model.backward(y_true_h, grad_loss_w1_cpu, grad_loss_w2_cpu);
	stopCPU = high_resolution_clock::now();
#pragma endregion

#pragma region Backward_GPU
	float* y_true_d, * grad_loss_w1_gpu_d, * grad_loss_w2_gpu_d;
	cudaMalloc(&y_true_d, batch_size * sizeof(float));
	cudaMemcpy(y_true_d, y_true_h, batch_size * sizeof(float), cudaMemcpyHostToDevice);
	cudaMalloc(&grad_loss_w1_gpu_d, group_size * sizeof(float));
	cudaMalloc(&grad_loss_w2_gpu_d, groups * sizeof(float));

	cudaEventRecord(startCUDA, 0);
	gpu_model.backward(y_true_d, grad_loss_w1_gpu_d, grad_loss_w2_gpu_d);
	cudaEventRecord(stopCUDA, 0);
	cudaEventSynchronize(stopCUDA);
	cudaEventElapsedTime(&elapsedTimeCUDA, startCUDA, stopCUDA);

	float* grad_loss_w1_gpu_h = new float[group_size];
	float* grad_loss_w2_gpu_h = new float[groups];
	cudaMemcpy(grad_loss_w1_gpu_h, grad_loss_w1_gpu_d, group_size * sizeof(float), cudaMemcpyDeviceToHost);
	cudaMemcpy(grad_loss_w2_gpu_h, grad_loss_w2_gpu_d, groups * sizeof(float), cudaMemcpyDeviceToHost);

	//cout << "grad_w2_gpu:" << endl;
	//print_mat_cm(grad_loss_w2_gpu_h, 1, groups);

	//cout << "grad_w1_gpu:" << endl;
	//print_mat_cm(grad_loss_w1_gpu_h, 1, group_size);
#pragma endregion

	for (size_t i = 0; i < group_size; i++)
	{
		if (abs(grad_loss_w1_cpu[i] - grad_loss_w1_gpu_h[i]) > epsilon)
			cout << std::format("Mismatch: grad_loss_w1_cpu = {}, grad_loss_w1_gpu = {}", grad_loss_w1_cpu[i], grad_loss_w1_gpu_h[i]) << endl;
	}

	for (size_t i = 0; i < groups; i++)
	{
		if (abs(grad_loss_w2_cpu[i] - grad_loss_w2_gpu_h[i]) > epsilon)
			cout << std::format("Mismatch: grad_loss_w2_cpu = {}, grad_loss_w2_gpu = {}", grad_loss_w2_cpu[i], grad_loss_w2_gpu_h[i]) << endl;
	}

	cout << std::format("CPU backward time = {} ms", duration_cast<milliseconds>(stopCPU - startCPU).count()) << endl;
	cout << std::format("GPU backward time = {} ms", elapsedTimeCUDA) << endl;

	delete[] h_x;
	delete[] y_pred_cpu;

	cudaFree(d_x);
	cudaFree(y_pred_gpu_d);
	delete[] y_pred_gpu_h;

	delete[] grad_loss_w1_cpu;
	delete[] grad_loss_w2_cpu;

	delete[] y_true_h;
	cudaFree(y_true_d);

	cudaFree(grad_loss_w1_gpu_d);
	cudaFree(grad_loss_w2_gpu_d);

	delete[] grad_loss_w1_gpu_h;
	delete[] grad_loss_w2_gpu_h;
}

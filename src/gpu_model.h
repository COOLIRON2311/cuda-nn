#pragma once
#include <string>
#include <cublas_v2.h>

class GPUModel
{
	cublasHandle_t cublasHandle;
public:
	float* w1;
	float* w2;
	float* x1;
	float* sigmoid;
	float* fc2;
	float* diff;
	float* grad_fc2_w1;

	GPUModel(bool randomize = false);
	~GPUModel();

	void forward(float* x, float* y);
	void backward(float* y, float* grad_loss_w1, float* grad_loss_w2);

private:
	void load_weights(const std::string& w1_path, const std::string& w2_path);
	void init_random_w_gpu(float* w1, float* w2);
};
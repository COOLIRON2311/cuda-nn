#include <cblas.h>
#include <immintrin.h>
#include <cmath>
#include <fstream>
#include "cpu_model.h"
#include "util.h"

CPUModel::CPUModel(bool randomize)
{
	w1 = new float[group_size];
	w2 = new float[groups];

	x1 = nullptr;
	fc2 = nullptr;
	sigmoid = new float[batch_size * groups];
	diff = new float[batch_size];
	grad_fc2_w1 = new float[batch_size * group_size];

	if (randomize)
		init_random_w(w1, w2);
	else
		load_weights("weights/w1.bin", "weights/w2.bin");
}

CPUModel::~CPUModel()
{
	delete[] w1;
	delete[] w2;
	delete[] sigmoid;
	delete[] diff;
	delete[] grad_fc2_w1;
}

void CPUModel::forward(float* x, float* y)
{
	x1 = x;

	// self.fc1 = np.dot(self.x1, self.w1)
	cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
		batch_size * groups, 1, group_size, one, x1, batch_size * groups, w1, group_size, zero, sigmoid, batch_size * groups
	);

	// self.sigmoid = 1 / (1 + np.exp(-self.fc1))
	__m256 zeros = _mm256_setzero_ps();
	__m256 ones = _mm256_set1_ps(1.0f);
	for (size_t i = 0; i < batch_size * groups; /*i++*/ i += 8)
	{
		sigmoid[i] = 1.0f / (1.0f + expf(-sigmoid[i]));
		// __m256 sigma = _mm256_load_ps(&sigmoid[i]); // load 8 floats
		// sigma = _mm256_sub_ps(zeros, sigma);        // -sigmoid
		// // sigma = _mm256_exp_ps(sigma);			    // exp(-sigmoid)
		// sigma = _mm256_add_ps(ones, sigma);         // 1 + exp(-sigmoid)
		// //sigma = _mm256_rcp_ps(sigma);             // approx 1 / (1 + exp(-sigmoid))
		// sigma = _mm256_div_ps(ones, sigma);         // precise 1 / (1 + exp(-sigmoid))
		// _mm256_store_ps(&sigmoid[i], sigma);        // store results
	}

	fc2 = y;

	// self.fc2 = np.dot(self.sigmoid, self.w2)
	cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
		batch_size, 1, groups, one, sigmoid, batch_size, w2, groups, zero, fc2, batch_size
	);
}

void CPUModel::backward(float* y, float* grad_loss_w1, float* grad_loss_w2)
{
	// diff = self.fc2 - y
	for (size_t i = 0; i < batch_size; /*i++*/ i += 8)
	{
		//diff[i] = fc2[i] - y[i];
		__m256 _fc2 = _mm256_load_ps(&fc2[i]);
		__m256 _y = _mm256_load_ps(&y[i]);
		__m256 delta = _mm256_sub_ps(_fc2, _y);
		_mm256_store_ps(&diff[i], delta);
	}

	// grad_loss_w2 = 2 * np.dot(diff, self.sigmoid)
	cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans,
		1, groups, batch_size, two, diff, batch_size, sigmoid, batch_size, zero, grad_loss_w2, 1
	);

	// dsigma and w2_dsigma
	__m256 ones = _mm256_set1_ps(1.0f);
	for (int j = 0; j < groups; j++)
	{
		__m256 w2_j = _mm256_set1_ps(w2[j]);
		for (size_t i = 0; i < batch_size; /*i++*/ i += 8)
		{
			//float sigma = sigmoid[j * batch_size + i];
			//sigmoid[j * batch_size + i] = w2[j] * sigma * (1.0f - sigma);

			// dsigma = self.sigmoid * (1 - self.sigmoid)
			__m256 sigma = _mm256_load_ps(&sigmoid[j * batch_size + i]); // sigma
			__m256 dsigma = _mm256_sub_ps(ones, sigma);                  // 1 - sigma
			dsigma = _mm256_mul_ps(sigma, dsigma);                       // sigma * (1 - sigma) [derivative] => sigma'

			// w2_dsigma = self.w2.reshape((1, groups)) * dsigma
			__m256 w2_dsigma = _mm256_mul_ps(w2_j, dsigma);              // w2 * sigma'
			_mm256_store_ps(&sigmoid[j * batch_size + i], w2_dsigma);    // store results
		}
	}

	// grad_fc2_w1 = np.einsum('bg,bgs->bs', w2_dsigma, self.x1)
#pragma omp parallel for
	for (int b = 0; b < batch_size; b++)
	{
		for (size_t s = 0; s < group_size; s++)
		{
			float acc = 0;
			for (size_t g = 0; g < groups; g++)
			{
				acc += sigmoid[b + g * batch_size] * x1[b + g * batch_size + s * batch_size * groups];
			}
			grad_fc2_w1[b + s * batch_size] = acc;
		}
	}

	// grad_loss_w1 = 2 * np.dot(diff, grad_fc2_w1)
	cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans,
		1, group_size, batch_size, two, diff, batch_size, grad_fc2_w1, batch_size, zero, grad_loss_w1, 1
	);
}

void CPUModel::load_weights(const std::string& w1_path, const std::string& w2_path)
{
	std::ifstream f1(w1_path, std::ios::binary);
	if (f1.is_open())
	{
		f1.read(reinterpret_cast<char*>(w1), group_size * sizeof(float));
	}

	std::ifstream f2(w2_path, std::ios::binary);
	if (f2.is_open())
	{
		f2.read(reinterpret_cast<char*>(w2), groups * sizeof(float));
	}
}

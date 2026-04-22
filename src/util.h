#pragma once
#include <fstream>

constexpr int64_t batch_size = 256;
constexpr int64_t dim_x = 128 * 1024;
constexpr int64_t groups = 32;
constexpr int64_t group_size = dim_x / groups;

const float one = 1, zero = 0, two = 2;

float frand();
void init_random_w(float* w1, float* w2);
void print_mat_rm(float* a, size_t rows, size_t cols);
void print_mat_cm(float* a, size_t rows, size_t cols);

template<typename T>
void load_matrix(const std::string& path, T* a, size_t rows, size_t cols)
{
	std::ifstream f(path, std::ios::binary);
	if (!f.is_open())
		return;

	f.read(reinterpret_cast<char*>(a), rows * cols * sizeof(T));
}
void convert_rm2d_to_cm3d(const float* a, size_t rows, size_t cols, float* b, size_t dim1, size_t dim2, size_t dim3);


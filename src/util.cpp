#include <iostream>
#include <iomanip>
#include <cstdlib>
#include "util.h"

/// <summary>
/// Generate random floating point number in [-1, 1] range
/// </summary>
float frand()
{
	return ((double)rand()) / RAND_MAX * 2 - 1;
}

void init_random_w(float* w1, float* w2)
{
	for (size_t i = 0; i < dim_x / groups; i++)
	{
		w1[i] = frand();
	}

	for (size_t i = 0; i < groups; i++)
	{
		w2[i] = frand();
	}
}

void print_mat_rm(float* a, size_t rows, size_t cols)
{
	for (size_t i = 0; i < rows; i++)
	{
		for (size_t j = 0; j < cols; j++)
		{
			std::cout << std::setw(9) << std::fixed << std::setprecision(4) << a[i * cols + j];
		}
		std::cout << std::endl;
	}
	std::cout << std::endl;
}

void print_mat_cm(float* a, size_t rows, size_t cols)
{
	for (size_t i = 0; i < rows; i++)
	{
		for (size_t j = 0; j < cols; j++)
		{
			std::cout << std::setw(9) << std::fixed << std::setprecision(4) << a[j * rows + i];
		}
		std::cout << std::endl;
	}
	std::cout << std::endl;
}

/// <summary>
/// Преобразует двумерную матрицу в формате row-major в трехмерную матрицу в формате column-major
/// </summary>
void convert_rm2d_to_cm3d(const float* a, size_t rows, size_t cols, float* b, size_t dim1, size_t dim2, size_t dim3)
{
	if (rows * cols != dim1 * dim2 * dim3) {
		std::cerr << rows << " * " << cols << " != " << dim1 << " * " << dim2 << " * " << dim3 << std::endl;
		return;
	}

	for (int i = 0; i < dim1; ++i)
	{
		for (int j = 0; j < dim2; ++j)
		{
			for (int k = 0; k < dim3; ++k)
			{
				// Индекс в трехмерной column-major матрице
				int colMajorIndex = i + dim1 * (j + dim2 * k);

				// Индекс в двумерной row-major матрице
				int rowMajorIndex = (i * dim2 + j) * dim3 + k;

				// Чёрная магия
				b[colMajorIndex] = a[rowMajorIndex];
			}
		}
	}
}


#pragma once
int sgemm(const char* transa, const char* transb, int m, int n, int k,
	const float* alpha, float* a, int lda, float* b, int ldb, const float* beta, float* c, int ldc);
/* A miniature CBLAS provider for the device tests.
 *
 * VicLLM resolves cblas_sgemv/cblas_sgemm through dlopen; pointing
 * VIC_BLAS_LIB at this shared object exercises the real dispatch, buffer and
 * validation code without needing OpenBLAS on the machine. With
 * BLAS_SHIM_WRONG=1 it returns wrong numbers, which the self-test must catch.
 */
#include <stdlib.h>
#include <string.h>

#define ROW_MAJOR 101
#define NO_TRANS 111
#define TRANS 112

static int wrong(void) {
    const char* flag = getenv("BLAS_SHIM_WRONG");
    return flag != NULL && flag[0] == '1';
}

void cblas_sgemv(int order, int trans, int m, int n, float alpha, const float* a, int lda, const float* x,
                 int incx, float beta, float* y, int incy) {
    if (order != ROW_MAJOR || trans != NO_TRANS) return;
    for (int r = 0; r < m; ++r) {
        float acc = 0.0f;
        for (int c = 0; c < n; ++c) acc += a[(size_t)r * lda + c] * x[(size_t)c * incx];
        y[(size_t)r * incy] = alpha * acc + (beta != 0.0f ? beta * y[(size_t)r * incy] : 0.0f);
    }
    if (wrong()) y[0] += 1.0f;
}

void cblas_sgemm(int order, int transa, int transb, int m, int n, int k, float alpha, const float* a, int lda,
                 const float* b, int ldb, float beta, float* c, int ldc) {
    if (order != ROW_MAJOR || transa != NO_TRANS) return;
    for (int r = 0; r < m; ++r) {
        for (int col = 0; col < n; ++col) {
            float acc = 0.0f;
            for (int i = 0; i < k; ++i) {
                const float bv = transb == TRANS ? b[(size_t)col * ldb + i] : b[(size_t)i * ldb + col];
                acc += a[(size_t)r * lda + i] * bv;
            }
            c[(size_t)r * ldc + col] = alpha * acc + (beta != 0.0f ? beta * c[(size_t)r * ldc + col] : 0.0f);
        }
    }
    if (wrong()) c[0] += 1.0f;
}

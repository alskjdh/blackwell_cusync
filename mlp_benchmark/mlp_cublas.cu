#include "mlp_cublas.h"
#include <stdexcept>
#include <string>

// Independent name avoids assuming which macros your existing helper provides.
inline void check_blas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": cuBLAS status " +
                                 std::to_string(static_cast<int>(status)));
}

CublasContext::CublasContext(cudaStream_t stream) {
    check_blas(cublasCreate(&handle_), "cublasCreate");
    try {
        check_blas(cublasSetStream(handle_, stream), "cublasSetStream");
        check_blas(cublasSetPointerMode(handle_, CUBLAS_POINTER_MODE_HOST),
                   "cublasSetPointerMode");
        check_blas(cublasSetMathMode(handle_, CUBLAS_PEDANTIC_MATH),
                   "cublasSetMathMode");
    } catch (...) {
        cublasDestroy(handle_);
        throw;
    }
}
CublasContext::~CublasContext() { cublasDestroy(handle_); }

// Row-major C[rows,cols] = A[rows,inner] * B[inner,cols].
// The same bytes represent column-major C^T = B^T * A^T.
// Swap operands and output dimensions; no transpose/copy kernel is required.
void gemm_cublas_row_major(cublasHandle_t handle,
                          const float* A, const float* B, float* C,
                          int rows, int cols, int inner) {
    const float alpha = 1.0f, beta = 0.0f;
    check_blas(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                          cols, rows, inner,
                          &alpha, B, cols, A, inner, &beta, C, cols),
               "cublasSgemm");
}

// handle must already be bound to stream by CublasContext.
void mlp_cublas(cublasHandle_t handle, const Shape& s,
                const float* X, const float* W1, const float* W2,
                float* A, float* B, float* Y, cudaStream_t stream) {
    gemm_cublas_row_major(handle, X, W1, A, s.M, s.F, s.H);
    const std::size_t count = std::size_t(s.M) * s.F;
    constexpr int threads = 256;
    const int blocks = static_cast<int>((count + threads - 1) / threads);
    gelu_kernel<<<blocks, threads, 0, stream>>>(A, B, count);
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("gelu_kernel launch: ") +
                                 cudaGetErrorString(status));
    gemm_cublas_row_major(handle, B, W2, Y, s.M, s.H, s.F);
}


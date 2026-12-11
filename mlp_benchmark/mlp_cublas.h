#pragma once
#include "mlp_common.h"
#include <cublas_v2.h>

class CublasContext {
public:
    explicit CublasContext(cudaStream_t stream);
    ~CublasContext();
    CublasContext(const CublasContext&) = delete;
    CublasContext& operator=(const CublasContext&) = delete;
    cublasHandle_t handle() const { return handle_; }
private:
    cublasHandle_t handle_ = nullptr;
};

void mlp_cublas(cublasHandle_t handle, const Shape& s,
                const float* X, const float* W1, const float* W2,
                float* A, float* B, float* Y, cudaStream_t stream);

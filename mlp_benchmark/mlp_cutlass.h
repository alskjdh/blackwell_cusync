#pragma once
#include "mlp_common.h"
#include <memory>

// Binds fixed shapes, buffers, and stream once. Buffers must outlive this object.
// CUTLASS template definitions stay private to mlp_cutlass.cu.
class CutlassContext {
public:
    CutlassContext(const Shape& shape, const float* X, const float* W1,
                   const float* W2, float* A, float* B, float* Y,
                   cudaStream_t stream);
    ~CutlassContext();
    CutlassContext(const CutlassContext&) = delete;
    CutlassContext& operator=(const CutlassContext&) = delete;
    void run();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

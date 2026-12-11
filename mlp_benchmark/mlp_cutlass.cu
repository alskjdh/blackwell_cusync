#include "mlp_cutlass.h"
#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/layout/matrix.h>
#include <stdexcept>
#include <string>

namespace {

void check_cutlass(cutlass::Status status, const char* operation) {
    if (status != cutlass::Status::kSuccess)
        throw std::runtime_error(std::string(operation) + ": " +
                                 cutlass::cutlassGetStatusString(status));
}

// Deliberately use CUDA-core FP32 FMA, not TF32/FP16/FP4 Tensor Core arithmetic.
// Sm50 is a CUTLASS kernel implementation tag, NOT the nvcc compilation target.
// Compile for the actual GPU (e.g. -arch=native on the GB10 server).
// This is a starting configuration, not an autotuned replacement for cuBLAS.
using Gemm = cutlass::gemm::device::Gemm<
    float, cutlass::layout::RowMajor,       // A
    float, cutlass::layout::RowMajor,       // B
    float, cutlass::layout::RowMajor,       // C/D
    float,                                // FP32 accumulator
    cutlass::arch::OpClassSimt,
    cutlass::arch::Sm50,
    cutlass::gemm::GemmShape<64, 64, 8>,    // CTA tile: M, N, K
    cutlass::gemm::GemmShape<32, 32, 8>,    // warp tile
    cutlass::gemm::GemmShape<1, 1, 1>,      // scalar FMA
    cutlass::epilogue::thread::LinearCombination<float, 1, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    2,                                    // two pipeline stages
    1, 1,                                 // A/B alignment in elements
    false>;                               // no split-K

void initialize_gemm(Gemm& gemm, const float* A, const float* B, float* C,
                     int rows, int cols, int inner, cudaStream_t stream) {
    // CUTLASS accepts row-major directly: leading dimensions are row strides.
    Gemm::Arguments args(
        {rows, cols, inner},
        {A, inner}, {B, cols},
        {C, cols}, {C, cols},
        {1.0f, 0.0f}, 1);                  // alpha=1, beta=0, split_k_slices=1
    check_cutlass(Gemm::can_implement(args), "CUTLASS can_implement");
    // This particular non-split-K operator needs no workspace. Fail explicitly
    // if a future configuration changes that assumption.
    if (Gemm::get_workspace_size(args) != 0)
        throw std::runtime_error("CUTLASS configuration requires workspace setup");
    check_cutlass(gemm.initialize(args, nullptr, stream), "CUTLASS initialize");
}

}  // namespace

struct CutlassContext::Impl {
    Gemm first, second;
    float* A;
    float* B;
    std::size_t hidden_count;
    cudaStream_t stream;

    Impl(const Shape& s, const float* X, const float* W1, const float* W2,
         float* a, float* b, float* Y, cudaStream_t execution_stream)
        : A(a), B(b), hidden_count(std::size_t(s.M) * s.F), stream(execution_stream) {
        initialize_gemm(first, X, W1, A, s.M, s.F, s.H, stream);
        initialize_gemm(second, B, W2, Y, s.M, s.H, s.F, stream);
    }

    void run() {
        check_cutlass(first.run(stream), "CUTLASS GEMM 1");
        constexpr int threads = 256;
        const int blocks = static_cast<int>((hidden_count + threads - 1) / threads);
        gelu_kernel<<<blocks, threads, 0, stream>>>(A, B, hidden_count);
        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess)
            throw std::runtime_error(std::string("gelu_kernel launch: ") +
                                     cudaGetErrorString(status));
        check_cutlass(second.run(stream), "CUTLASS GEMM 2");
    }
};

CutlassContext::CutlassContext(const Shape& s, const float* X, const float* W1,
                               const float* W2, float* A, float* B, float* Y,
                               cudaStream_t stream)
    : impl_(std::make_unique<Impl>(s, X, W1, W2, A, B, Y, stream)) {}

CutlassContext::~CutlassContext() = default;
void CutlassContext::run() { impl_->run(); }

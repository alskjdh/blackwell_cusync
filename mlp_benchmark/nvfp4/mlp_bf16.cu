// BF16 baseline for the NVFP4 MLP:  Y = GELU(X * W1 + b1) * W2  with cuBLASLt.
// Same shapes, storage and fusion as mlp_nvfp4.cu, so the only difference is precision:
//   GEMM 1: BF16 x BF16, epilogue GELU(acc + bias) fused (CUBLASLT_EPILOGUE_GELU_BIAS) -> BF16
//   GEMM 2: BF16 x BF16 -> BF16
// Row-major X[M,H], W1 stored [F,H], W2 stored [H,F] (K contiguous, like the NVFP4 version).
//
// Build: nvcc -std=c++17 -O3 mlp_bf16.cu -lcublasLt -o mlp_bf16
// Run:   ./mlp_bf16 --m=1024 --h=12288 --f=6144

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); std::exit(1); } } while (0)
#define LK(x) do { cublasStatus_t st_ = (x); if (st_ != CUBLAS_STATUS_SUCCESS) { \
  std::fprintf(stderr, "cuBLASLt status %d at %s:%d\n", int(st_), __FILE__, __LINE__); std::exit(1); } } while (0)

struct Opts { int m = 256, h = 1024, f = 4096, iterations = 100, warmup = 10; };

static Opts parse(int argc, char** argv) {
  Opts o;
  for (int i = 1; i < argc; ++i) {
    auto get = [&](const char* key, int& v) {
      size_t n = std::strlen(key);
      if (std::strncmp(argv[i], key, n) == 0) v = std::atoi(argv[i] + n);
    };
    get("--m=", o.m); get("--h=", o.h); get("--f=", o.f);
    get("--iterations=", o.iterations); get("--warmup=", o.warmup);
  }
  return o;
}

// One GEMM in column-major terms: C[m,n] = op(A)[m,k] * B[k,n] with A stored k x m (transposed).
// A row-major [rows, K] buffer is exactly a column-major K x rows matrix, so:
//   row-major out[M,N] = in[M,K] * W^T, W stored [N,K]   <=>   col-major out^T[N,M] = W(T) * in^T
struct LtGemm {
  cublasLtMatmulDesc_t op{};
  cublasLtMatrixLayout_t a{}, b{}, c{};
  cublasLtMatmulAlgo_t algo{};

  void init(cublasLtHandle_t lt, int m, int n, int k, bool gelu_bias, const void* bias,
            size_t ws_bytes) {
    LK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    LK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    LK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    if (gelu_bias) {
      cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_GELU_BIAS;
      cudaDataType_t bt = CUDA_R_16BF;
      LK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)));
      LK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
      LK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof(bt)));
    }
    LK(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, k, m, k));
    LK(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, n, k));
    LK(cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, m, n, m));

    cublasLtMatmulPreference_t pref;
    LK(cublasLtMatmulPreferenceCreate(&pref));
    LK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                            &ws_bytes, sizeof(ws_bytes)));
    cublasLtMatmulHeuristicResult_t res{};
    int found = 0;
    LK(cublasLtMatmulAlgoGetHeuristic(lt, op, a, b, c, c, pref, 1, &res, &found));
    if (!found) { std::fprintf(stderr, "No cuBLASLt algorithm for this GEMM\n"); std::exit(1); }
    algo = res.algo;
    cublasLtMatmulPreferenceDestroy(pref);
  }

  void run(cublasLtHandle_t lt, const void* A, const void* B, void* C, void* ws, size_t ws_bytes,
           cudaStream_t s) const {
    const float alpha = 1.f, beta = 0.f;
    LK(cublasLtMatmul(lt, op, &alpha, A, a, B, b, &beta, C, c, C, c, &algo, ws, ws_bytes, s));
  }
};

static float gelu_tanh(float x) {   // cuBLASLt's GELU epilogue uses the tanh approximation
  return 0.5f * x * (1.f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
}

int main(int argc, char** argv) {
  Opts o = parse(argc, argv);
  const int M = o.m, H = o.h, F = o.f;
  std::printf("BF16 cuBLASLt MLP: M=%d H=%d F=%d\n", M, H, F);

  // Same random data distribution as mlp_nvfp4.cu
  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> uni(-1.f, 1.f);
  std::vector<__nv_bfloat16> x(size_t(M) * H), w1(size_t(F) * H), w2(size_t(H) * F), b1(F);
  for (auto& v : x)  v = __float2bfloat16(uni(rng));
  for (auto& v : w1) v = __float2bfloat16(uni(rng) / std::sqrt(float(H)));
  for (auto& v : w2) v = __float2bfloat16(uni(rng) / std::sqrt(float(F)));
  for (auto& v : b1) v = __float2bfloat16(0.1f * uni(rng));

  __nv_bfloat16 *dX, *dW1, *dW2, *dB1, *dHid, *dY;
  CK(cudaMalloc(&dX,  x.size()  * 2));  CK(cudaMalloc(&dW1, w1.size() * 2));
  CK(cudaMalloc(&dW2, w2.size() * 2));  CK(cudaMalloc(&dB1, b1.size() * 2));
  CK(cudaMalloc(&dHid, size_t(M) * F * 2));  CK(cudaMalloc(&dY, size_t(M) * H * 2));
  CK(cudaMemcpy(dX,  x.data(),  x.size()  * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dW1, w1.data(), w1.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dW2, w2.data(), w2.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dB1, b1.data(), b1.size() * 2, cudaMemcpyHostToDevice));

  cublasLtHandle_t lt;
  LK(cublasLtCreate(&lt));
  size_t ws_bytes = size_t(64) << 20;
  void* ws;
  CK(cudaMalloc(&ws, ws_bytes));
  cudaStream_t s;
  CK(cudaStreamCreate(&s));

  LtGemm g1, g2;
  g1.init(lt, F, M, H, true,  dB1, ws_bytes);   // hidden^T[F,M] = W1(T) * X^T, GELU(+bias)
  g2.init(lt, H, M, F, false, nullptr, ws_bytes); // Y^T[H,M] = W2(T) * hidden^T

  auto gemm1 = [&] { g1.run(lt, dW1, dX, dHid, ws, ws_bytes, s); };
  auto gemm2 = [&] { g2.run(lt, dW2, dHid, dY, ws, ws_bytes, s); };
  auto forward = [&] { gemm1(); gemm2(); };

  // Spot check: 4 rows x 16 columns of Y against a host reference (catches layout mistakes).
  forward();
  CK(cudaStreamSynchronize(s));
  {
    std::vector<__nv_bfloat16> y(size_t(M) * H), hid(size_t(M) * F);
    CK(cudaMemcpy(y.data(), dY, y.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hid.data(), dHid, hid.size() * 2, cudaMemcpyDeviceToHost));
    double num = 0, den = 0;
    for (int r = 0; r < 4; ++r) {
      int m = (r * 7919) % M;
      std::vector<float> hrow(F);
      for (int n = 0; n < F; ++n) {
        double acc = 0;
        for (int k = 0; k < H; ++k)
          acc += double(__bfloat162float(x[size_t(m) * H + k])) * __bfloat162float(w1[size_t(n) * H + k]);
        hrow[n] = __bfloat162float(__float2bfloat16(gelu_tanh(float(acc) + __bfloat162float(b1[n]))));
      }
      for (int c = 0; c < 16; ++c) {
        int n = (c * 104729) % H;
        double acc = 0;
        for (int k = 0; k < F; ++k) acc += double(hrow[k]) * __bfloat162float(w2[size_t(n) * F + k]);
        double d = double(__bfloat162float(y[size_t(m) * H + n])) - acc;
        num += d * d; den += acc * acc;
      }
    }
    double rel = std::sqrt(num / (den > 0 ? den : 1));
    std::printf("Spot check vs host (64 outputs): relative L2 error = %.4g  -> %s\n",
                rel, rel < 2e-2 ? "Passed" : "Failed");
    if (rel >= 2e-2) return 1;
  }

  cudaEvent_t start, stop;
  CK(cudaEventCreate(&start));
  CK(cudaEventCreate(&stop));
  auto time_us = [&](auto&& fn) {
    for (int i = 0; i < o.warmup; ++i) fn();
    CK(cudaEventRecord(start, s));
    for (int i = 0; i < o.iterations; ++i) fn();
    CK(cudaEventRecord(stop, s));
    CK(cudaEventSynchronize(stop));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, start, stop));
    return 1000.0 * ms / o.iterations;
  };
  double t1 = time_us(gemm1), t2 = time_us(gemm2), tf = time_us(forward);
  double flop = 2.0 * double(M) * H * F;
  std::printf("  GEMM 1 (BF16, GELU+bias fused): %.1f us, %.1f TFLOP/s\n", t1, flop / (t1 * 1e6));
  std::printf("  GEMM 2 (BF16)                 : %.1f us, %.1f TFLOP/s\n", t2, flop / (t2 * 1e6));
  std::printf("  Forward                       : %.1f us, %.1f TFLOP/s\n", tf, 2 * flop / (tf * 1e6));
  std::printf("CSV,precision,m,h,f,gemm1_us,gemm2_us,forward_us\n");
  std::printf("CSV,bf16,%d,%d,%d,%.2f,%.2f,%.2f\n", M, H, F, t1, t2, tf);
  return 0;
}

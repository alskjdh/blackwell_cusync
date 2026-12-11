/***************************************************************************************************
 * NVFP4 MLP on Blackwell GeForce / GB10 (SM120 / SM121):  Y = GELU(X * W1 + b1) * W2
 *
 * Built from CUTLASS examples 79a (NVFP4 -> BF16) and 79b (NVFP4 -> NVFP4).
 *
 *   GEMM 1 (79b-style): X[M,H] (NVFP4) x W1 (NVFP4, stored [F,H])
 *                       epilogue = GELU(acc + bias) -> quantized to NVFP4 + UE4M3 scale factors
 *   GEMM 2 (79a-style): H1[M,F] (NVFP4, GEMM 1's output used directly) x W2 (NVFP4, stored [H,F])
 *                       epilogue = alpha * acc -> BF16, alpha = 1 / norm_constant
 *
 * Quantization recipe of the SM120 epilogue (sm120_visitor_store_tma_warpspecialized.hpp):
 *   SF = ue4m3(amax_16 * norm / 6),  D = e2m1(x * norm / SF)   =>   x ~= D * SF / norm
 * so GEMM 2 must use alpha = 1 / norm.
 *
 * Usage:
 *   ./mlp_nvfp4 --m=256 --h=1024 --f=4096                 (verifies against a host reference)
 *   ./mlp_nvfp4 --m=1024 --h=12288 --f=6144 --verify=0    (large shapes: timing only)
 *   options: --norm=<f32> --iterations=<int> --warmup=<int> --seed=<int>
 **************************************************************************************************/

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/tensor_ref.h"
#include "cutlass/numeric_conversion.h"
#include "cutlass/epilogue/thread/activation.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/kernel/tile_scheduler_params.h"
#include "cutlass/util/command_line.h"
#include "cutlass/util/host_tensor.h"
#include "cutlass/util/packed_stride.hpp"

#include "helper.h"

using namespace cute;

#if defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED) || defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED)

/////////////////////////////////////////////////////////////////////////////////////////////////
// Shared types
/////////////////////////////////////////////////////////////////////////////////////////////////

using ElementIn   = cutlass::nv_float4_t<cutlass::float_e2m1_t>;   // NVFP4 operand (data + UE4M3 scale)
using DataT       = ElementIn::DataType;                            // float_e2m1_t
using SfT         = ElementIn::ScaleFactorType;                     // float_ue4m3_t
using Bf16        = cutlass::bfloat16_t;
using ArchTag     = cutlass::arch::Sm120;
using OpClass     = cutlass::arch::OpClassBlockScaledTensorOp;
// Tile and schedule are compile-time knobs for tuning:
//   -DMLP_TILE_N=<64|128|256> -DMLP_TILE_K=<128|256> -DMLP_COOPERATIVE=<0|1>
#ifndef MLP_TILE_N
#define MLP_TILE_N 128
#endif
#ifndef MLP_TILE_K
#define MLP_TILE_K 128
#endif
#ifndef MLP_COOPERATIVE
#define MLP_COOPERATIVE 0
#endif
using TileShape   = Shape<_128, Int<MLP_TILE_N>, Int<MLP_TILE_K>>;
using MainSchedule = cute::conditional_t<MLP_COOPERATIVE,
                                         cutlass::gemm::KernelTmaWarpSpecializedCooperative,
                                         cutlass::gemm::KernelTmaWarpSpecializedPingpong>;
using ClusterShape= Shape<_1,_1,_1>;                                // GeForce/GB10: no multicast
constexpr int SFVec      = 16;
constexpr int AlignIn    = 32;                                      // 32 x 4 bit = 16 bytes

/////////////////////////////////////////////////////////////////////////////////////////////////
// GEMM 1: NVFP4 x NVFP4 -> GELU(acc + bias) -> NVFP4 + scale factors   (based on 79b)
/////////////////////////////////////////////////////////////////////////////////////////////////
namespace g1 {
using ElementD   = cutlass::float_e2m1_t;
using ElementSFD = SfT;        // 79b uses ue8m0; GEMM 2's nv_float4_t operand needs ue4m3
using ElementC   = Bf16;       // unused source (beta = 0)

using Fusion = cutlass::epilogue::fusion::LinCombPerColBiasEltActBlockScaleFactor<
    cutlass::epilogue::thread::GELU,   // activation, erf-based
    SFVec, ElementD, float, ElementSFD,
    cutlass::layout::RowMajor,         // scale factors follow row-major D
    Bf16,                              // bias element (per output column = per hidden feature)
    ElementC>;

using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    ArchTag, OpClass, TileShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    float, float,
    ElementC, cutlass::layout::RowMajor, 128 / cutlass::sizeof_bits<ElementC>::value,
    ElementD, cutlass::layout::RowMajor, 128 / cutlass::sizeof_bits<ElementD>::value,
    cutlass::epilogue::collective::EpilogueScheduleAuto,
    Fusion>::CollectiveOp;

using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag, OpClass,
    ElementIn, cutlass::layout::RowMajor, AlignIn,
    ElementIn, cutlass::layout::ColumnMajor, AlignIn,
    float, TileShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
    MainSchedule>::CollectiveOp;

using GemmKernel = cutlass::gemm::kernel::GemmUniversal<Shape<int,int,int,int>, CollectiveMainloop, CollectiveEpilogue, void>;
using Gemm       = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
using SfdCfg     = cutlass::detail::Sm1xxBlockScaledOutputConfig<SFVec>;
static_assert(Gemm::EpilogueOutputOp::IsBlockScaleSupported, "GEMM 1 epilogue must emit block scale factors");
} // namespace g1

/////////////////////////////////////////////////////////////////////////////////////////////////
// GEMM 2: NVFP4 x NVFP4 -> BF16   (79a unchanged)
/////////////////////////////////////////////////////////////////////////////////////////////////
namespace g2 {
using ElementD = Bf16;
using ElementC = Bf16;

using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    ArchTag, OpClass, TileShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    float, float,
    ElementC, cutlass::layout::RowMajor, 128 / cutlass::sizeof_bits<ElementC>::value,
    ElementD, cutlass::layout::RowMajor, 128 / cutlass::sizeof_bits<ElementD>::value,
    cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;

using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag, OpClass,
    ElementIn, cutlass::layout::RowMajor, AlignIn,
    ElementIn, cutlass::layout::ColumnMajor, AlignIn,
    float, TileShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
    MainSchedule>::CollectiveOp;

using GemmKernel = cutlass::gemm::kernel::GemmUniversal<Shape<int,int,int,int>, CollectiveMainloop, CollectiveEpilogue, void>;
using Gemm       = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
} // namespace g2

// Stride / layout types of a GEMM
template <class Gemm>
struct GemmTypes {
  using StrideA   = typename Gemm::GemmKernel::StrideA;
  using StrideB   = typename Gemm::GemmKernel::StrideB;
  using StrideC   = typename Gemm::GemmKernel::StrideC;
  using StrideD   = typename Gemm::GemmKernel::StrideD;
  using LayoutSFA = typename Gemm::GemmKernel::CollectiveMainloop::LayoutSFA;
  using LayoutSFB = typename Gemm::GemmKernel::CollectiveMainloop::LayoutSFB;
  using SfCfg     = typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
};
using T1 = GemmTypes<g1::Gemm>;
using T2 = GemmTypes<g2::Gemm>;

template <typename T>
auto make_iterator(T* ptr) { return cute::recast_ptr<T>(ptr); }

/////////////////////////////////////////////////////////////////////////////////////////////////
// Options
/////////////////////////////////////////////////////////////////////////////////////////////////
struct Options {
  bool help = false;
  int m = 256, h = 1024, f = 4096;
  int iterations = 100, warmup = 10;
  int verify = 1;
  int seed = 2026;
  float norm = 1.0f;

  void parse(int argc, char const** args) {
    cutlass::CommandLine cmd(argc, args);
    if (cmd.check_cmd_line_flag("help")) { help = true; return; }
    cmd.get_cmd_line_argument("m", m);
    cmd.get_cmd_line_argument("h", h);
    cmd.get_cmd_line_argument("f", f);
    cmd.get_cmd_line_argument("iterations", iterations);
    cmd.get_cmd_line_argument("warmup", warmup);
    cmd.get_cmd_line_argument("verify", verify);
    cmd.get_cmd_line_argument("seed", seed);
    cmd.get_cmd_line_argument("norm", norm);
  }

  std::ostream& print_usage(std::ostream& out) const {
    out << "mlp_nvfp4: Y = GELU(X*W1 + b1) * W2 with NVFP4 operands on SM120/SM121\n\n"
        << "  --m=<int>           tokens (batch)            default 256\n"
        << "  --h=<int>           model dim (GEMM 1 K)      default 1024, multiple of 128\n"
        << "  --f=<int>           hidden dim (GEMM 1 N)     default 4096, multiple of 128\n"
        << "  --norm=<f32>        GEMM 1 output global scale; ~ 6*448/amax(hidden). default 1\n"
        << "  --verify=<0|1>      host reference check (slow for big shapes). default 1\n"
        << "  --iterations=<int>  timed forward passes. default 100\n"
        << "  --warmup=<int>      untimed forward passes. default 10\n";
    return out;
  }
};

/////////////////////////////////////////////////////////////////////////////////////////////////
// Host helpers
/////////////////////////////////////////////////////////////////////////////////////////////////
static cutlass::NumericConverter<DataT, float> to_fp4;
static cutlass::NumericConverter<float, DataT> from_fp4;
static cutlass::NumericConverter<SfT, float>   to_sf;
static cutlass::NumericConverter<float, SfT>   from_sf;

static float gelu_ref(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752f)); }

// Quantize a row-major [rows, K] float matrix into NVFP4 data + UE4M3 scales, using the
// operand layouts CUTLASS expects. Writes the dequantized values to `deq`.
template <class TensorQ, class TensorSF>
void quantize_rows(std::vector<float> const& src, int rows, int K,
                   TensorQ tq, TensorSF tsf, std::vector<float>& deq) {
  deq.assign(size_t(rows) * K, 0.f);
  for (int r = 0; r < rows; ++r) {
    for (int kb = 0; kb < K; kb += SFVec) {
      float amax = 0.f;
      for (int j = 0; j < SFVec; ++j) amax = std::max(amax, std::fabs(src[size_t(r) * K + kb + j]));
      SfT sf = to_sf(amax / 6.0f);                 // 6 = largest e2m1 magnitude
      float s = from_sf(sf);
      float inv = s > 0.f ? 1.0f / s : 0.f;
      tsf(r, kb, 0) = sf;                          // same scale for all 16 k in this block
      for (int j = 0; j < SFVec; ++j) {
        int k = kb + j;
        DataT q = to_fp4(src[size_t(r) * K + k] * inv);
        tq(r, k, 0) = q;
        deq[size_t(r) * K + k] = from_fp4(q) * s;
      }
    }
  }
}

static double rel_l2(std::vector<float> const& a, std::vector<float> const& ref) {
  double num = 0, den = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    double d = double(a[i]) - double(ref[i]);
    num += d * d;
    den += double(ref[i]) * double(ref[i]);
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

/////////////////////////////////////////////////////////////////////////////////////////////////
// Run
/////////////////////////////////////////////////////////////////////////////////////////////////
int run(Options const& o) {
  int const M = o.m, H = o.h, F = o.f;
  if (H % 128 || F % 128 || M <= 0) {
    std::cerr << "h and f must be multiples of 128, m must be positive\n";
    return -1;
  }

  // ---------------- layouts ----------------
  // GEMM 1: (M, N=F, K=H)      GEMM 2: (M, N=H, K=F)
  auto sA1 = cutlass::make_cute_packed_stride(typename T1::StrideA{}, {M, H, 1});
  auto sB1 = cutlass::make_cute_packed_stride(typename T1::StrideB{}, {F, H, 1});
  auto sC1 = cutlass::make_cute_packed_stride(typename T1::StrideC{}, {M, F, 1});
  auto sD1 = cutlass::make_cute_packed_stride(typename T1::StrideD{}, {M, F, 1});
  auto sA2 = cutlass::make_cute_packed_stride(typename T2::StrideA{}, {M, F, 1});
  auto sB2 = cutlass::make_cute_packed_stride(typename T2::StrideB{}, {H, F, 1});
  auto sC2 = cutlass::make_cute_packed_stride(typename T2::StrideC{}, {M, H, 1});
  auto sD2 = cutlass::make_cute_packed_stride(typename T2::StrideD{}, {M, H, 1});

  auto lA1 = make_layout(make_shape(M, H, 1), sA1);
  auto lB1 = make_layout(make_shape(F, H, 1), sB1);
  auto lD1 = make_layout(make_shape(M, F, 1), sD1);
  auto lB2 = make_layout(make_shape(H, F, 1), sB2);
  auto lD2 = make_layout(make_shape(M, H, 1), sD2);

  auto lSFA1 = T1::SfCfg::tile_atom_to_shape_SFA(make_shape(M, F, H, 1));
  auto lSFB1 = T1::SfCfg::tile_atom_to_shape_SFB(make_shape(M, F, H, 1));
  auto lSFD1 = g1::SfdCfg::tile_atom_to_shape_SFD(make_shape(M, F, H, 1));
  auto lSFA2 = T2::SfCfg::tile_atom_to_shape_SFA(make_shape(M, H, F, 1));
  auto lSFB2 = T2::SfCfg::tile_atom_to_shape_SFB(make_shape(M, H, F, 1));

  // GEMM 1's output scale factors are read by GEMM 2 as its A scale factors: layouts must agree.
  {
    bool same = size(filter_zeros(lSFD1)) == size(filter_zeros(lSFA2));
    for (int m = 0; m < M && same; ++m)
      for (int k = 0; k < F && same; k += SFVec)
        same = (lSFD1(m, k, 0) == lSFA2(m, k, 0));
    if (!same) {
      std::cerr << "ERROR: GEMM 1 SFD layout != GEMM 2 SFA layout; cannot chain without a re-layout kernel\n";
      return -1;
    }
    std::cout << "Scale-factor layout check (GEMM 1 output == GEMM 2 input): OK\n";
  }

  // ---------------- tensors ----------------
  cutlass::HostTensor<DataT, cutlass::layout::PackedVectorLayout> X, W1, W2, D1;
  cutlass::HostTensor<SfT,   cutlass::layout::PackedVectorLayout> SFX, SFW1, SFW2, SFD1;
  cutlass::HostTensor<Bf16,  cutlass::layout::PackedVectorLayout> bias, C1, C2, Y;
  cutlass::HostTensor<float, cutlass::layout::PackedVectorLayout> norm;

  X.reset(cutlass::make_Coord(size(lA1)));
  W1.reset(cutlass::make_Coord(size(lB1)));
  W2.reset(cutlass::make_Coord(size(lB2)));
  D1.reset(cutlass::make_Coord(size(lD1)));
  SFX.reset(cutlass::make_Coord(size(filter_zeros(lSFA1))));
  SFW1.reset(cutlass::make_Coord(size(filter_zeros(lSFB1))));
  SFW2.reset(cutlass::make_Coord(size(filter_zeros(lSFB2))));
  SFD1.reset(cutlass::make_Coord(size(filter_zeros(lSFD1))));
  bias.reset(cutlass::make_Coord(F));
  C1.reset(cutlass::make_Coord(size_t(M) * F));
  C2.reset(cutlass::make_Coord(size_t(M) * H));
  Y.reset(cutlass::make_Coord(size(lD2)));
  norm.reset(cutlass::make_Coord(1));

  // ---------------- data: random X, W1, W2, bias; quantize to NVFP4 ----------------
  std::mt19937 rng(o.seed);
  std::uniform_real_distribution<float> uni(-1.f, 1.f);
  std::vector<float> x(size_t(M) * H), w1(size_t(F) * H), w2(size_t(H) * F), b(F);
  for (auto& v : x)  v = uni(rng);
  for (auto& v : w1) v = uni(rng) / std::sqrt(float(H));   // keep activations O(1)
  for (auto& v : w2) v = uni(rng) / std::sqrt(float(F));
  for (int i = 0; i < F; ++i) {
    bias.host_data()[i] = Bf16(0.1f * uni(rng));
    b[i] = float(bias.host_data()[i]);
  }

  std::vector<float> xq, w1q, w2q;   // dequantized NVFP4 values (what the tensor cores see)
  quantize_rows(x,  M, H, make_tensor(make_iterator(X.host_data()),  lA1), make_tensor(SFX.host_data(),  lSFA1), xq);
  quantize_rows(w1, F, H, make_tensor(make_iterator(W1.host_data()), lB1), make_tensor(SFW1.host_data(), lSFB1), w1q);
  quantize_rows(w2, H, F, make_tensor(make_iterator(W2.host_data()), lB2), make_tensor(SFW2.host_data(), lSFB2), w2q);
  norm.host_data()[0] = o.norm;

  X.sync_device(); W1.sync_device(); W2.sync_device();
  SFX.sync_device(); SFW1.sync_device(); SFW2.sync_device();
  bias.sync_device(); C1.sync_device(); C2.sync_device(); norm.sync_device();

  // ---------------- GEMM arguments ----------------
  typename g1::Gemm::Arguments args1{
    cutlass::gemm::GemmUniversalMode::kGemm,
    {M, F, H, 1},
    {X.device_data(), sA1, W1.device_data(), sB1, SFX.device_data(), lSFA1, SFW1.device_data(), lSFB1},
    {{}, C1.device_data(), sC1, D1.device_data(), sD1}
  };
  args1.epilogue.thread.alpha = 1.0f;
  args1.epilogue.thread.beta  = 0.0f;
  args1.epilogue.thread.bias_ptr               = bias.device_data();
  args1.epilogue.thread.block_scale_factor_ptr = SFD1.device_data();
  args1.epilogue.thread.norm_constant_ptr      = norm.device_data();

  typename g2::Gemm::Arguments args2{
    cutlass::gemm::GemmUniversalMode::kGemm,
    {M, H, F, 1},
    {D1.device_data(), sA2, W2.device_data(), sB2, SFD1.device_data(), lSFA2, SFW2.device_data(), lSFB2},
    {{1.0f / o.norm, 0.0f}, C2.device_data(), sC2, Y.device_data(), sD2}
  };

  g1::Gemm gemm1;
  g2::Gemm gemm2;
  cutlass::device_memory::allocation<uint8_t> ws1(g1::Gemm::get_workspace_size(args1));
  cutlass::device_memory::allocation<uint8_t> ws2(g2::Gemm::get_workspace_size(args2));
  CUTLASS_CHECK(gemm1.can_implement(args1));
  CUTLASS_CHECK(gemm2.can_implement(args2));
  CUTLASS_CHECK(gemm1.initialize(args1, ws1.get()));
  CUTLASS_CHECK(gemm2.initialize(args2, ws2.get()));

  auto forward = [&]() {
    CUTLASS_CHECK(gemm1.run());
    CUTLASS_CHECK(gemm2.run());
  };

  // ---------------- correctness ----------------
  forward();
  CUDA_CHECK(cudaDeviceSynchronize());

  if (o.verify) {
    D1.sync_host(); SFD1.sync_host(); Y.sync_host();
    auto tD1  = make_tensor(make_iterator(D1.host_data()), lD1);
    auto tSF1 = make_tensor(SFD1.host_data(), lSFD1);
    auto tY   = make_tensor(Y.host_data(), lD2);

    // Host reference for GEMM 1 on the same quantized inputs, no output quantization.
    std::vector<float> h_ref(size_t(M) * F), h_gpu(size_t(M) * F);
    float amax_h = 0.f;
    #pragma omp parallel for reduction(max:amax_h)
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < F; ++n) {
        double acc = 0;
        for (int k = 0; k < H; ++k) acc += double(xq[size_t(m) * H + k]) * w1q[size_t(n) * H + k];
        float v = gelu_ref(float(acc) + b[n]);
        h_ref[size_t(m) * F + n] = v;
        amax_h = std::max(amax_h, std::fabs(v));
      }
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < F; ++n)
        h_gpu[size_t(m) * F + n] = from_fp4(tD1(m, n, 0)) * from_sf(tSF1(m, n, 0)) / o.norm;

    // GEMM 2 references: (a) on the GPU's own FP4 intermediate, (b) on the unquantized intermediate.
    std::vector<float> y_gpu(size_t(M) * H), y_chain(size_t(M) * H), y_ref(size_t(M) * H);
    #pragma omp parallel for
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < H; ++n) {
        double a = 0, r = 0;
        for (int k = 0; k < F; ++k) {
          double w = w2q[size_t(n) * F + k];
          a += double(h_gpu[size_t(m) * F + k]) * w;
          r += double(h_ref[size_t(m) * F + k]) * w;
        }
        y_chain[size_t(m) * H + n] = float(a);
        y_ref[size_t(m) * H + n]   = float(r);
      }
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < H; ++n)
        y_gpu[size_t(m) * H + n] = float(tY(m, n, 0));

    double e_h     = rel_l2(h_gpu, h_ref);
    double e_chain = rel_l2(y_gpu, y_chain);
    double e_total = rel_l2(y_gpu, y_ref);
    bool passed = e_chain < 1e-2 && e_h < 0.5;

    std::cout << "Verification (relative L2 error)\n"
              << "  hidden: GPU NVFP4 vs exact GELU(XW1+b)        = " << e_h     << "   (FP4 quantization error of the intermediate)\n"
              << "  output: GPU vs host on GPU's FP4 intermediate = " << e_chain << "   (must be < 1e-2: checks both GEMMs, layouts, alpha)\n"
              << "  output: GPU vs unquantized intermediate       = " << e_total << "   (end-to-end cost of quantizing the intermediate)\n"
              << "  amax(hidden) = " << amax_h << ", suggested --norm ~ " << 6.0f * 448.0f / std::max(amax_h, 1e-6f) << "\n"
              << "  Disposition: " << (passed ? "Passed" : "Failed") << "\n";
    if (!passed) return -1;
  }

  // ---------------- timing ----------------
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  auto time_ms = [&](auto&& fn) {
    for (int i = 0; i < o.warmup; ++i) fn();
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < o.iterations; ++i) fn();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    return double(ms) / o.iterations;
  };

  double t1 = time_ms([&] { CUTLASS_CHECK(gemm1.run()); });
  double t2 = time_ms([&] { CUTLASS_CHECK(gemm2.run()); });
  double tf = time_ms(forward);
  double flop = 2.0 * double(M) * H * F;   // per GEMM

  std::cout << "Config: tile 128x" << MLP_TILE_N << "x" << MLP_TILE_K
            << (MLP_COOPERATIVE ? " cooperative" : " pingpong") << "\n";
  std::cout << "Problem: M=" << M << " H=" << H << " F=" << F << " norm=" << o.norm << "\n"
            << "  GEMM 1 (NVFP4 -> GELU -> NVFP4): " << t1 * 1e3 << " us, " << flop / (t1 * 1e9) << " TFLOP/s\n"
            << "  GEMM 2 (NVFP4 -> BF16)        : " << t2 * 1e3 << " us, " << flop / (t2 * 1e9) << " TFLOP/s\n"
            << "  Forward (both, one stream)     : " << tf * 1e3 << " us, " << 2 * flop / (tf * 1e9) << " TFLOP/s\n"
            << "CSV,tile_n,tile_k,coop,m,h,f,gemm1_us,gemm2_us,forward_us\n"
            << "CSV," << MLP_TILE_N << "," << MLP_TILE_K << "," << MLP_COOPERATIVE << "," << M << "," << H << "," << F << "," << t1 * 1e3 << "," << t2 * 1e3 << "," << tf * 1e3 << "\n";

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  return 0;
}

#endif // CUTLASS_ARCH_MMA_SM120_SUPPORTED || CUTLASS_ARCH_MMA_SM121_SUPPORTED

int main(int argc, char const** args) {
  cudaDeviceProp props;
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaGetDeviceProperties(&props, dev));
  if (!(props.major == 12 && (props.minor == 0 || props.minor == 1))) {
    std::cerr << "Needs compute capability 12.0 or 12.1 (found " << props.major << "." << props.minor << ")\n";
    return 0;
  }

  Options options;
  options.parse(argc, args);
  if (options.help) {
    options.print_usage(std::cout);
    return 0;
  }

#if defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED) || defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED)
  return run(options);
#else
  std::cerr << "Built without SM120/SM121 block-scaled MMA support. Compile with "
               "-gencode arch=compute_121a,code=sm_121a (note the trailing 'a').\n";
  return -1;
#endif
}

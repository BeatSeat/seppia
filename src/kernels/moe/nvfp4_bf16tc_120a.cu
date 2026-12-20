#include "kernels/common/arch.cuh"

#if defined(__CUDA_ARCH__) && !SEPPIA_HAS_SM120_FAMILY
#error "nvfp4_bf16tc_120a.cu requires sm_120a, sm_121a, or sm_120f"
#endif

#define SEPPIA_NVFP4_BF16TC_NS sm120a
#include "kernels/moe/nvfp4_bf16tc.cuh"
#include "kernels/moe/wgemm_common.cuh"

#include <cstdint>

namespace seppia::kernels::moe::detail {
namespace {

constexpr int k_terms = 3;
constexpr int k_warps = 2;
constexpr int k_threads = k_warps * 32;
constexpr int k_stages = 3;

template <int K>
struct alignas(16) PackedRow {
    uint32_t codes[k_terms][K / 8];
    uint8_t scales[k_terms][K / 16];
    float factor;
};

__device__ __forceinline__ uint32_t quantize_residual(float (&x)[8], float inv, float scale,
                                                       bool refine) {
#if SEPPIA_HAS_SM120_FAMILY
    const uint32_t q = nvfp4::f32x8_to_e2m1x8(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv,
                                              x[4] * inv, x[5] * inv, x[6] * inv, x[7] * inv);
    if (refine) {
        uint32_t words[4];
        nvfp4::bf16x2_from_e2m1x4(q, words);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[2 * i] = fmaf(-scale, bf16_lo_to_f32(words[i]), x[2 * i]);
            x[2 * i + 1] = fmaf(-scale, bf16_hi_to_f32(words[i]), x[2 * i + 1]);
        }
    }
    return q;
#else
    return 0;
#endif
}

template <int K, bool Build>
__global__ void __launch_bounds__(K / 16)
pack_nvfp4_residual_kernel(const uint16_t* __restrict__ x, PackedRow<K>* __restrict__ packed,
                            const int32_t* __restrict__ idx, int nslots, int top_k,
                            Nvfp4Worklist* __restrict__ wl) {
    static_assert(K / 16 == 32 || K / 16 == 128);
    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    pdl_wait();
    if constexpr (Build) {
        static_assert(K / 16 == 128);
        if (row == 0) {
            build_nvfp4_worklist_cta128(idx, nslots, top_k, wl);
            pdl_trigger();
            return;
        }
    } else if (pdl_load_gpu_relaxed_i32(idx + row) < 0) {
        pdl_trigger();
        return;
    }
    const int offset = row - int(Build);
    auto& dst = packed[offset];
    const auto* src = x + static_cast<std::size_t>(offset) * K + tid * 16;
    float vals[2][8];
    unpack_bf16x8(pdl_load_gpu_relaxed_u4(src), vals[0]);
    unpack_bf16x8(pdl_load_gpu_relaxed_u4(src + 8), vals[1]);
    float inv_factor = 1.0f;
#pragma unroll
    for (int term = 0; term < k_terms; ++term) {
        float peak = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float& v = vals[i >> 3][i & 7];
            if (term == 0 && !isfinite(v)) v = 0.0f;
            peak = fmaxf(peak, fabsf(v));
        }
        if (term == 0) {
            float row_max = warp_reduce_max(peak);
            if constexpr (K / 16 > 32) {
                __shared__ float partial[K / 512];
                if ((tid & 31) == 0) partial[tid >> 5] = row_max;
                __syncthreads();
                row_max = fmaxf(fmaxf(partial[0], partial[1]), fmaxf(partial[2], partial[3]));
            }
            float factor;
            nvfp4::compute_row_factors(row_max, factor, inv_factor);
            if (tid == 0) dst.factor = factor;
        }
        const uint8_t sc = nvfp4::f32_to_ue4m3_rn(peak * inv_factor * (1.0f / nvfp4::k_e2m1_max));
        dst.scales[term][tid] = sc;
        const float scale = fp8x::e4m3_pos_to_f32(sc);
        const float inv = sc == 0 ? 0.0f : __frcp_rn(scale);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (term == 0) {
#pragma unroll
                for (int j = 0; j < 8; ++j) vals[i][j] *= inv_factor;
            }
            dst.codes[term][tid * 2 + i] =
                quantize_residual(vals[i], inv, scale, term != k_terms - 1);
        }
        inv_factor = 1.0f;
    }
    pdl_trigger();
}

struct alignas(128) Stage {
    uint8_t weights[k_warps * 16 * 64];
    uint32_t weight_scales[k_warps * 16][2];
    uint8_t codes[k_terms][8 * 64];
    uint32_t scales[k_terms][8][2];
};

template <int K>
__device__ __forceinline__ void prefetch(Stage& stage, const uint8_t* codes, const uint8_t* scales,
                                         const PackedRow<K>* x, int row, int stride, int token,
                                         int tile) {
    const int tid = threadIdx.x;
    const int r = tid >> 2;
    const int c = tid & 3;
    const int wr = (tid >> 5) * 16 + (r & 7);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int out = wr + half * 8;
        const int src_row = row + half * stride;
        cp_async16_256b(smem_addr(stage.weights + swizzle_a64(out, c)),
                        codes + static_cast<std::size_t>(src_row) * (K / 2) + tile * 64 + c * 16);
        if (c == 0) {
            cp_async8(stage.weight_scales[out],
                      scales + static_cast<std::size_t>(src_row) * (K / 16) + tile * 8);
        }
    }
    for (int j = r; j < 8 * k_terms; j += k_threads / 4) {
        const int t = j >> 3;
        const int i = j & 7;
        cp_async_ca16(stage.codes[t] + swizzle_a64(i, c), x[token].codes[t] + tile * 16 + c * 4);
        if (c == 0) cp_async8(stage.scales[t][i], x[token].scales[t] + tile * 8);
    }
}

__device__ __forceinline__ void accumulate(const Stage& stage, float (&d)[4]) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int r = warp * 16 + (lane & 15);
    const int sr = warp * 16 + g + (lane & 1) * 8;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        uint32_t a[4];
        ldmatrix_x4(a, stage.weights + swizzle_a64(r, 2 * half + (lane >> 4)));
        const uint32_t sfa = stage.weight_scales[sr][half];
#pragma unroll
        for (int t = 0; t < k_terms; ++t) {
            uint32_t b[2];
            ldmatrix_x2(b, stage.codes[t] + swizzle_a64(lane & 7, 2 * half + ((lane >> 3) & 1)));
            const uint32_t sfb = stage.scales[t][g][half];
#if SEPPIA_HAS_SM120_FAMILY
            mma_m16n8k64_nvfp4<0, 0, 0, 0>(d, a, b[0], b[1], sfa, sfb);
#endif
        }
    }
}

template <bool Up, int K, int N>
__global__ void __launch_bounds__(k_threads, 4)
moe_nvfp4_residual_kernel(const PackedRow<K>* __restrict__ x, const Nvfp4Worklist* __restrict__ wl,
                          const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                          const float* __restrict__ factors, const float* __restrict__ weights,
                          const float2* __restrict__ delta, uint16_t* __restrict__ act,
                          float* __restrict__ slots, bool split, bool softcap, float limit) {
    constexpr int k_rows = 16 * k_warps;
    constexpr int k_tiles = N / k_rows;
    constexpr int k_steps = K / 128;
    static_assert(N % k_rows == 0 && K % 128 == 0 && k_steps >= k_stages - 1);
    __shared__ Stage stages[k_stages];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int ch = blockIdx.x / k_tiles;
    pdl_wait();
    if (ch >= pdl_load_gpu_relaxed_i32(&wl->n_chunks)) {
        pdl_trigger();
        return;
    }
    const int count = pdl_load_gpu_relaxed_i32(wl->chunk_cnt + ch);
    const int start = pdl_load_gpu_relaxed_i32(wl->chunk_start + ch);
    const int expert = pdl_load_gpu_relaxed_i32(wl->chunk_exp + ch);
    const int pos = start + min(g, count - 1);
    const int my_slot = pdl_load_gpu_relaxed_i32(wl->sorted_slot + pos);
    const int src = Up ? pdl_load_gpu_relaxed_i32(wl->sorted_tok + pos) : my_slot;
    const int tile = blockIdx.x % k_tiles;
    const int base = tile * (k_rows / 2) + warp * 8;
    const int r0 = Up ? (split ? base + g : 2 * (base + g)) : tile * k_rows + warp * 16 + g;
    const int stride = Up ? (split ? N / 2 : 1) : 8;
    const int row = expert * N + r0;
    const float wf = ld_ro_weight_f32(factors + expert);
    const float af = pdl_load_gpu_relaxed_f32(&x[src].factor);
    const float my_weight = Up ? 0.0f : pdl_load_gpu_relaxed_f32(weights + my_slot);
    float d[4]{};
#pragma unroll
    for (int step = 0; step < k_stages - 1; ++step) {
        prefetch(stages[step], codes, scales, x, row, stride, src, step);
        cp_async_commit();
    }
#pragma unroll 1
    for (int step = 0; step < k_steps; ++step) {
        cp_async_wait<k_stages - 2>();
        __syncthreads();
        const int next = step + k_stages - 1;
        if (next < k_steps) {
            prefetch(stages[next % k_stages], codes, scales, x, row, stride, src, next);
        }
        cp_async_commit();
        accumulate(stages[step % k_stages], d);
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int j = 2 * t + i;
        const int slot = __shfl_sync(0xffffffffu, my_slot, j * 4);
        const float factor = wf * __shfl_sync(0xffffffffu, af, j * 4);
        const float weight = __shfl_sync(0xffffffffu, my_weight, j * 4);
        if (j < count) {
            const float a = d[i] * factor;
            const float b = d[i + 2] * factor;
            if constexpr (Up) {
                const auto dst = static_cast<std::size_t>(slot) * (N / 2) + base + g;
                if (softcap) store_bf16tc_swiglu<true>(dst, a, b, delta, act, limit);
                else store_bf16tc_swiglu<false>(dst, a, b, delta, act, limit);
            } else {
                const auto dst = static_cast<std::size_t>(slot) * N + tile * k_rows + warp * 16 + g;
                slots[dst] = __fmul_rn(weight, round_bf16(a));
                slots[dst + 8] = __fmul_rn(weight, round_bf16(b));
            }
        }
    }
    pdl_trigger();
}

}  // namespace

void up_down_nvfp4_120a(const uint16_t* x, int m, const int32_t* idx, const float* wts,
                        const Expert& expert, Nvfp4Worklist* wl, float* slots, uint16_t* act,
                        const LaunchPolicy& policy, const Shape& shape, cudaStream_t stream,
                        const float2* delta_gu) {
    using Dims = MoeDims<2048, 512, 256>;
    constexpr int k_hidden = Dims::k_h;
    constexpr int k_inter = Dims::k_i;
    constexpr int k_rows = 16 * k_warps;
    static_assert(sizeof(PackedRow<k_inter>) <= k_inter * sizeof(uint16_t));
    static_assert(sizeof(PackedRow<k_hidden>) + k_inter * sizeof(uint16_t) <= k_hidden * sizeof(float));
    const int nslots = m * shape.top_k;
    auto* xp = reinterpret_cast<PackedRow<k_hidden>*>(slots);
    auto* mid = reinterpret_cast<uint16_t*>(xp + m);
    auto* ap = reinterpret_cast<PackedRow<k_inter>*>(act);
    CUDA_CHECK(pdl_launch(pack_nvfp4_residual_kernel<k_hidden, true>, dim3(m + 1), dim3(k_hidden / 16), 0,
                          stream, policy.pdl, x, xp, idx, nslots, shape.top_k, wl));
    CUDA_CHECK(pdl_launch(moe_nvfp4_residual_kernel<true, k_hidden, 2 * k_inter>,
                          dim3(nslots * (2 * k_inter / k_rows)), dim3(k_threads), 0, stream, policy.pdl,
                          xp, wl, static_cast<const uint8_t*>(expert.w13),
                          static_cast<const uint8_t*>(expert.w13_scale), expert.w13_factor,
                          nullptr, delta_gu, mid, nullptr, expert.gate_up == GateUpLayout::split,
                          shape.softcap_act, shape.swiglu_limit));
    CUDA_CHECK(pdl_launch(pack_nvfp4_residual_kernel<k_inter, false>, dim3(nslots), dim3(k_inter / 16), 0,
                          stream, policy.pdl, mid, ap, idx, nslots, shape.top_k, nullptr));
    CUDA_CHECK(pdl_launch(moe_nvfp4_residual_kernel<false, k_inter, k_hidden>,
                          dim3(nslots * (k_hidden / k_rows)), dim3(k_threads), 0, stream, policy.pdl,
                          ap, wl, static_cast<const uint8_t*>(expert.w2),
                          static_cast<const uint8_t*>(expert.w2_scale), expert.w2_factor, wts,
                          nullptr, nullptr, slots, false, false, 0.0f));
}

void up_nvfp4_bf16tc_120a(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
                          uint16_t* out_bf16, const Nvfp4Worklist* wl, const LaunchPolicy& policy,
                          const Shape& shape, cudaStream_t stream, const float2* delta_gu) {
    launch_up_nvfp4_bf16tc_impl(x_bf16, m, idx, expert, out_bf16, wl, policy, shape, stream,
                                delta_gu);
}

void down_nvfp4_bf16tc_120a(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                            const Expert& expert, const float* conv_w, float* conv_state,
                            float* out_f32, float* conv_hist_f32, const uint8_t* tree_mask,
                            const float* y_shared, const Workspace& ws, const LaunchPolicy& policy,
                            const Shape& shape, cudaStream_t stream) {
    launch_down_nvfp4_bf16tc_default_impl(act_bf16, m, idx, wts, expert, conv_w, conv_state,
                                          out_f32, conv_hist_f32, tree_mask, y_shared, ws, policy,
                                          shape, stream);
}

void down_nvfp4_bf16tc_slots_120a(const uint16_t* act_bf16, int m, const int32_t* idx,
                                  const Nvfp4Worklist* wl, const float* wts, const Expert& expert,
                                  float* slots_f32, const LaunchPolicy& policy, const Shape& shape,
                                  cudaStream_t stream) {
    launch_down_nvfp4_bf16tc_slots_impl(act_bf16, m, idx, wl, wts, expert, slots_f32, policy, shape,
                                        stream);
}

void down_nvfp4_bf16tc_residual_120a(const uint16_t* act_bf16, int m, const int32_t* idx,
                                     const float* wts, const Expert& expert, float* dst_f32,
                                     const float* y_shared, const float* scale, const Workspace& ws,
                                     const LaunchPolicy& policy, const Shape& shape,
                                     cudaStream_t stream) {
    launch_down_nvfp4_bf16tc_epilogue(
        act_bf16, m, idx, wts, expert, ws, policy, shape, stream,
        nvfp4_epilogue::ScaledResidualAdd{dst_f32, y_shared, scale});
}

void down_nvfp4_bf16tc_sigmoid_gate_120a(const uint16_t* act_bf16, int m, const int32_t* idx,
                                         const float* wts, const Expert& expert, float* dst_f32,
                                         const float* y_shared, const float* gate,
                                         bool per_token_gate, const Workspace& ws,
                                         const LaunchPolicy& policy, const Shape& shape,
                                         cudaStream_t stream) {
    launch_down_nvfp4_bf16tc_epilogue(
        act_bf16, m, idx, wts, expert, ws, policy, shape, stream,
        nvfp4_epilogue::SigmoidGateAdd{dst_f32, y_shared, gate, per_token_gate});
}

void down_nvfp4_bf16tc_hc_write_120a(const uint16_t* act_bf16, int m, const int32_t* idx,
                                     const float* wts, const Expert& expert, const HcWrite& hc,
                                     const Workspace& ws, const LaunchPolicy& policy,
                                     const Shape& shape, cudaStream_t stream) {
    launch_down_nvfp4_bf16tc_hc_write_impl(act_bf16, m, idx, wts, expert, hc, ws, policy, shape,
                                           stream);
}

}  // namespace seppia::kernels::moe::detail

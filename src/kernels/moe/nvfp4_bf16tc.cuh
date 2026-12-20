#pragma once

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/arch.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/nvfp4_quant.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/moe/common.cuh"
#include "kernels/moe/nvfp4_decode.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

#ifndef SEPPIA_NVFP4_BF16TC_NS
#define SEPPIA_NVFP4_BF16TC_NS portable
#endif

namespace seppia::kernels::moe {

namespace nvfp4_epilogue {

struct StoreF32 {
    static constexpr bool k_is_slots = false;
    static constexpr bool k_is_conv = false;
    float* out = nullptr;
    const float* y_shared = nullptr;

    __device__ __forceinline__ void operator()(int n, int ch, int hidden, float acc) const {
        const std::size_t off = static_cast<std::size_t>(n) * hidden + ch;
        if (y_shared != nullptr) acc += pdl_load_gpu_relaxed_f32(y_shared + off);
        out[off] = round_bf16(acc);
    }
};

struct StoreSlotsF32 {
    static constexpr bool k_is_slots = true;
    static constexpr bool k_is_conv = false;
    float* slots_f32 = nullptr;

    __device__ __forceinline__ void store_slot(int slot, int ch, int hidden, float val) const {
        slots_f32[static_cast<std::size_t>(slot) * hidden + ch] = val;
    }
};

struct ScaledResidualAdd {
    static constexpr bool k_is_slots = false;
    static constexpr bool k_is_conv = false;
    float* dst = nullptr;
    const float* y_shared = nullptr;
    const float* scale = nullptr;

    __device__ __forceinline__ void operator()(int n, int ch, int hidden, float acc) const {
        const std::size_t off = static_cast<std::size_t>(n) * hidden + ch;
        if (y_shared != nullptr) acc += pdl_load_gpu_relaxed_f32(y_shared + off);
        const float s = scale != nullptr ? pdl_load_gpu_relaxed_f32(scale + n) : 1.0f;
        dst[off] = fmaf(s, acc, pdl_load_gpu_relaxed_f32(dst + off));
    }
};

struct SigmoidGateAdd {
    static constexpr bool k_is_slots = false;
    static constexpr bool k_is_conv = false;
    float* dst = nullptr;
    const float* y_shared = nullptr;
    const float* gate = nullptr;
    bool per_token_gate = true;

    __device__ __forceinline__ void operator()(int n, int ch, int hidden, float acc) const {
        const std::size_t off = static_cast<std::size_t>(n) * hidden + ch;
        if (y_shared != nullptr) acc += pdl_load_gpu_relaxed_f32(y_shared + off);
        const float logit = per_token_gate ? pdl_load_gpu_relaxed_f32(gate + n)
                                           : pdl_load_gpu_relaxed_f32(gate + off);
        const float g = 1.0f / (1.0f + expf(-logit));
        dst[off] = fmaf(g, acc, pdl_load_gpu_relaxed_f32(dst + off));
    }
};

template <bool DstIsF32>
struct HcWrite {
    static constexpr bool k_is_slots = false;
    static constexpr bool k_is_conv = false;
    void* hc_state = nullptr;
    const float* hc_inject = nullptr;
    const void* y_shared = nullptr;
    const void* shared_gate = nullptr;
    int hc_count = 4;
    bool y_shared_is_f32 = false;
    bool shared_gate_is_f32 = false;

    __device__ __forceinline__ void operator()(int n, int ch, int hidden, float acc) const {
        float val = acc;
        if (y_shared != nullptr) {
            const std::size_t off = static_cast<std::size_t>(n) * hidden + ch;
            const float sh_v =
                y_shared_is_f32
                    ? pdl_load_gpu_relaxed_f32(static_cast<const float*>(y_shared) + off)
                    : bf16_bits_to_f32(
                          pdl_load_gpu_relaxed_u16(static_cast<const uint16_t*>(y_shared) + off));
            if (shared_gate != nullptr) {
                const float logit =
                    shared_gate_is_f32
                        ? pdl_load_gpu_relaxed_f32(static_cast<const float*>(shared_gate) + n)
                        : bf16_bits_to_f32(pdl_load_gpu_relaxed_u16(
                              static_cast<const uint16_t*>(shared_gate) + n));
                const float sh_g = 1.0f / (1.0f + expf(-logit));
                val = DstIsF32 ? fmaf(sh_g, sh_v, val) : round_bf16(fmaf(sh_g, sh_v, val));
            } else {
                val = DstIsF32 ? (val + sh_v) : round_bf16(val + sh_v);
            }
        }
        const float* injp = hc_inject + static_cast<std::size_t>(n) * hc_count;
        const std::size_t tok_base =
            static_cast<std::size_t>(n) * static_cast<std::size_t>(hc_count) * hidden + ch;
        if constexpr (DstIsF32) {
            auto* dst = static_cast<float*>(hc_state);
            if (hc_count == 4) {
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const float inj = pdl_load_gpu_relaxed_f32(injp + s);
                    const std::size_t off = tok_base + static_cast<std::size_t>(s) * hidden;
                    dst[off] = fmaf(inj, val, pdl_load_gpu_relaxed_f32(dst + off));
                }
            } else {
                for (int s = 0; s < hc_count; ++s) {
                    const float inj = pdl_load_gpu_relaxed_f32(injp + s);
                    const std::size_t off = tok_base + static_cast<std::size_t>(s) * hidden;
                    dst[off] = fmaf(inj, val, pdl_load_gpu_relaxed_f32(dst + off));
                }
            }
        } else {
            auto* dst = static_cast<uint16_t*>(hc_state);
            if (hc_count == 4) {
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const float inj = pdl_load_gpu_relaxed_f32(injp + s);
                    const std::size_t off = tok_base + static_cast<std::size_t>(s) * hidden;
                    const float prev = bf16_bits_to_f32(pdl_load_gpu_relaxed_u16(dst + off));
                    dst[off] = f32_to_bf16_bits(fmaf(inj, val, prev));
                }
            } else {
                for (int s = 0; s < hc_count; ++s) {
                    const float inj = pdl_load_gpu_relaxed_f32(injp + s);
                    const std::size_t off = tok_base + static_cast<std::size_t>(s) * hidden;
                    const float prev = bf16_bits_to_f32(pdl_load_gpu_relaxed_u16(dst + off));
                    dst[off] = f32_to_bf16_bits(fmaf(inj, val, prev));
                }
            }
        }
    }
};

template <bool Tree>
struct Conv4Residual {
    static constexpr bool k_is_slots = false;
    static constexpr bool k_is_conv = true;
    const float* conv_w = nullptr;
    float* conv_state = nullptr;
    float* out = nullptr;
    float* conv_hist = nullptr;
    const uint8_t* tree_mask = nullptr;

    __device__ __forceinline__ void apply(int tile, int m, int hidden,
                                          const float (&sbuf)[detail::k_max_m][detail::k_tile]) const {
        detail::apply_down_epilogue<detail::k_tile, Tree, 0>(tile, m, sbuf, conv_w, conv_state, out,
                                                             conv_hist, tree_mask, hidden);
    }
};

}  // namespace nvfp4_epilogue

namespace detail {

struct alignas(16) Nvfp4Worklist {
    int32_t n_chunks;
    int32_t pad[3];
    int32_t chunk_exp[k_nvfp4_max_slots];
    int32_t chunk_start[k_nvfp4_max_slots];
    int32_t chunk_cnt[k_nvfp4_max_slots];
    int32_t sorted_tok[k_nvfp4_max_slots];
    int32_t sorted_slot[k_nvfp4_max_slots];
};
static_assert(sizeof(Nvfp4Worklist) <= k_nvfp4_wl_bytes);

struct Nvfp4Chunk {
    uint4 q;
    uint16_t s;
};

struct Nvfp4WeightPair {
    Nvfp4Chunk r0;
    Nvfp4Chunk r1;
};

template <l2::Evict E>
__device__ __forceinline__ Nvfp4Chunk load_nvfp4_chunk(const uint8_t* codes, const uint8_t* scales,
                                                       int c, uint64_t pol) {
    Nvfp4Chunk ch;
    ch.q = l2::ld_stream_256b<E>(codes + static_cast<std::size_t>(c) * 16u, pol);
    ch.s = l2::ld_u16_hinted<E>(scales + static_cast<std::size_t>(c) * 2u, pol);
    return ch;
}

// Streams one 32-bit code word (8 weights = 2 MMAs) at a time to keep live registers minimal.
__device__ __forceinline__ void mma_nvfp4_bf16_word(uint32_t w0, uint32_t w1, __nv_bfloat162 sc0,
                                                    __nv_bfloat162 sc1, const uint4& xw,
                                                    float (&d)[4]) {
#if SEPPIA_HAS_BLACKWELL_CVT
    uint32_t a[4];
    uint32_t b[4];
    nvfp4::bf16x2_from_e2m1x4(w0, a);
    nvfp4::bf16x2_from_e2m1x4(w1, b);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const __nv_bfloat162 ca = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a[k]), sc0);
        const __nv_bfloat162 cb = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b[k]), sc1);
        a[k] = *reinterpret_cast<const uint32_t*>(&ca);
        b[k] = *reinterpret_cast<const uint32_t*>(&cb);
    }
    const uint32_t am0[4] = {a[0], b[0], a[1], b[1]};
    mma_m16n8k16_bf16(d, am0, xw.x, xw.y);
    const uint32_t am1[4] = {a[2], b[2], a[3], b[3]};
    mma_m16n8k16_bf16(d, am1, xw.z, xw.w);
#else
    uint32_t a0;
    uint32_t a1;
    uint32_t b0;
    uint32_t b1;
    nvfp4::bf16x2_from_e2m1x2_pair_sw(w0, a0, a1);
    nvfp4::bf16x2_from_e2m1x2_pair_sw(w1, b0, b1);
    const __nv_bfloat162 ca0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a0), sc0);
    const __nv_bfloat162 ca1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a1), sc0);
    const __nv_bfloat162 cb0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b0), sc1);
    const __nv_bfloat162 cb1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b1), sc1);
    const uint32_t am0[4] = {
        *reinterpret_cast<const uint32_t*>(&ca0),
        *reinterpret_cast<const uint32_t*>(&cb0),
        *reinterpret_cast<const uint32_t*>(&ca1),
        *reinterpret_cast<const uint32_t*>(&cb1),
    };
    mma_m16n8k16_bf16(d, am0, xw.x, xw.y);

    nvfp4::bf16x2_from_e2m1x2_pair_sw(w0 >> 16, a0, a1);
    nvfp4::bf16x2_from_e2m1x2_pair_sw(w1 >> 16, b0, b1);
    const __nv_bfloat162 ca2 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a0), sc0);
    const __nv_bfloat162 ca3 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a1), sc0);
    const __nv_bfloat162 cb2 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b0), sc1);
    const __nv_bfloat162 cb3 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b1), sc1);
    const uint32_t am1[4] = {
        *reinterpret_cast<const uint32_t*>(&ca2),
        *reinterpret_cast<const uint32_t*>(&cb2),
        *reinterpret_cast<const uint32_t*>(&ca3),
        *reinterpret_cast<const uint32_t*>(&cb3),
    };
    mma_m16n8k16_bf16(d, am1, xw.z, xw.w);
#endif
}

__device__ __forceinline__ void mma_nvfp4_bf16_stream_x(const Nvfp4Chunk& r0, const Nvfp4Chunk& r1,
                                                        const uint16_t* xrow, int c,
                                                        float (&d)[4]) {
    __nv_bfloat162 s0_lo;
    __nv_bfloat162 s0_hi;
    __nv_bfloat162 s1_lo;
    __nv_bfloat162 s1_hi;
    nvfp4::e4m3x2_to_bf16x2_splat(r0.s, s0_lo, s0_hi);
    nvfp4::e4m3x2_to_bf16x2_splat(r1.s, s1_lo, s1_hi);
    const auto* xp =
        xrow != nullptr ? reinterpret_cast<const uint8_t*>(xrow + static_cast<std::size_t>(c) * 32u)
                        : nullptr;
    const uint4 x0 = xp != nullptr ? pdl_load_dep_u4(xp + 0) : make_uint4(0u, 0u, 0u, 0u);
    mma_nvfp4_bf16_word(r0.q.x, r1.q.x, s0_lo, s1_lo, x0, d);
    const uint4 x1 = xp != nullptr ? pdl_load_dep_u4(xp + 16) : make_uint4(0u, 0u, 0u, 0u);
    mma_nvfp4_bf16_word(r0.q.y, r1.q.y, s0_lo, s1_lo, x1, d);
    const uint4 x2 = xp != nullptr ? pdl_load_dep_u4(xp + 32) : make_uint4(0u, 0u, 0u, 0u);
    mma_nvfp4_bf16_word(r0.q.z, r1.q.z, s0_hi, s1_hi, x2, d);
    const uint4 x3 = xp != nullptr ? pdl_load_dep_u4(xp + 48) : make_uint4(0u, 0u, 0u, 0u);
    mma_nvfp4_bf16_word(r0.q.w, r1.q.w, s0_hi, s1_hi, x3, d);
}

__device__ __forceinline__ void mma_nvfp4_bf16_u4(const Nvfp4Chunk& r0, const Nvfp4Chunk& r1,
                                                  const uint4& x0, const uint4& x1,
                                                  const uint4& x2, const uint4& x3,
                                                  float (&d)[4]) {
    __nv_bfloat162 s0_lo;
    __nv_bfloat162 s0_hi;
    __nv_bfloat162 s1_lo;
    __nv_bfloat162 s1_hi;
    nvfp4::e4m3x2_to_bf16x2_splat(r0.s, s0_lo, s0_hi);
    nvfp4::e4m3x2_to_bf16x2_splat(r1.s, s1_lo, s1_hi);
    mma_nvfp4_bf16_word(r0.q.x, r1.q.x, s0_lo, s1_lo, x0, d);
    mma_nvfp4_bf16_word(r0.q.y, r1.q.y, s0_lo, s1_lo, x1, d);
    mma_nvfp4_bf16_word(r0.q.z, r1.q.z, s0_hi, s1_hi, x2, d);
    mma_nvfp4_bf16_word(r0.q.w, r1.q.w, s0_hi, s1_hi, x3, d);
}

__device__ __forceinline__ void build_nvfp4_worklist_cta128(const int32_t* __restrict__ idx,
                                                            int nslots, int top_k,
                                                            Nvfp4Worklist* wl) {
    __shared__ int32_t s_e[k_nvfp4_max_slots];
    __shared__ int32_t s_cnt[k_nvfp4_max_slots];
    __shared__ int32_t s_pos[k_nvfp4_max_slots];
    __shared__ int32_t s_warp_c[4];
    __shared__ int32_t s_warp_k[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int e0_in = (tid < nslots) ? pdl_load_gpu_relaxed_i32(idx + tid) : -1;
    const int e1_in = (tid + 128 < nslots) ? pdl_load_gpu_relaxed_i32(idx + tid + 128) : -1;
    s_e[tid] = e0_in;
    s_e[tid + 128] = e1_in;
    s_cnt[tid] = 0;
    s_cnt[tid + 128] = 0;
    const bool all_lt_256 = (__syncthreads_and(e0_in < 256 && e1_in < 256) != 0);

    if (all_lt_256) {
        int rank0 = -1;
        int rank1 = -1;
        if (tid < nslots && e0_in >= 0) rank0 = atomicAdd(&s_cnt[e0_in], 1);
        if (tid + 128 < nslots && e1_in >= 0) rank1 = atomicAdd(&s_cnt[e1_in], 1);
        __syncthreads();

        const int exp0 = 2 * tid;
        const int exp1 = exp0 + 1;
        const int c0 = s_cnt[exp0];
        const int c1 = s_cnt[exp1];
        const int k0 = (c0 + 7) >> 3;
        const int k1 = (c1 + 7) >> 3;
        const int sum_c = c0 + c1;
        const int sum_k = k0 + k1;
        int sc_c = sum_c;
        int sc_k = sum_k;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int pc = __shfl_up_sync(0xFFFFFFFFu, sc_c, off);
            const int pk = __shfl_up_sync(0xFFFFFFFFu, sc_k, off);
            if (lane >= off) {
                sc_c += pc;
                sc_k += pk;
            }
        }
        if (lane == 31) {
            s_warp_c[wid] = sc_c;
            s_warp_k[wid] = sc_k;
        }
        __syncthreads();

        if (wid == 0 && lane < 4) {
            int wc = s_warp_c[lane];
            int wk = s_warp_k[lane];
#pragma unroll
            for (int off = 1; off < 4; off <<= 1) {
                const int pc = __shfl_up_sync(0xFu, wc, off);
                const int pk = __shfl_up_sync(0xFu, wk, off);
                if (lane >= off) {
                    wc += pc;
                    wk += pk;
                }
            }
            s_warp_c[lane] = wc;
            s_warp_k[lane] = wk;
        }
        __syncthreads();

        const int woff_c = (wid > 0) ? s_warp_c[wid - 1] : 0;
        const int woff_k = (wid > 0) ? s_warp_k[wid - 1] : 0;
        const int base_pos0 = woff_c + sc_c - sum_c;
        const int base_pos1 = base_pos0 + c0;
        const int base_chk0 = woff_k + sc_k - sum_k;
        const int base_chk1 = base_chk0 + k0;
        s_pos[exp0] = base_pos0;
        s_pos[exp1] = base_pos1;
        for (int ci = 0; ci < k0; ++ci) {
            wl->chunk_exp[base_chk0 + ci] = exp0;
            wl->chunk_start[base_chk0 + ci] = base_pos0 + ci * 8;
            wl->chunk_cnt[base_chk0 + ci] = min(8, c0 - ci * 8);
        }
        for (int ci = 0; ci < k1; ++ci) {
            wl->chunk_exp[base_chk1 + ci] = exp1;
            wl->chunk_start[base_chk1 + ci] = base_pos1 + ci * 8;
            wl->chunk_cnt[base_chk1 + ci] = min(8, c1 - ci * 8);
        }
        if (tid == 127) wl->n_chunks = s_warp_k[3];
        __syncthreads();

        if (rank0 >= 0) {
            const int p = s_pos[e0_in] + rank0;
            wl->sorted_tok[p] = tid / top_k;
            wl->sorted_slot[p] = tid;
        }
        if (rank1 >= 0) {
            const int p = s_pos[e1_in] + rank1;
            wl->sorted_tok[p] = (tid + 128) / top_k;
            wl->sorted_slot[p] = tid + 128;
        }
        __syncthreads();
        return;
    }

    if (tid == 0) {
        int n_chunks = 0;
        int pos = 0;
        for (int i = 0; i < nslots; ++i) {
            const int e = s_e[i];
            if (e < 0 || s_cnt[i] != 0) continue;
            const int start = pos;
            for (int j = i; j < nslots; ++j) {
                if (s_e[j] == e) {
                    s_cnt[j] = 1;
                    wl->sorted_tok[pos] = j / top_k;
                    wl->sorted_slot[pos] = j;
                    ++pos;
                }
            }
            const int cnt = pos - start;
            for (int off = 0; off < cnt; off += 8) {
                wl->chunk_exp[n_chunks] = e;
                wl->chunk_start[n_chunks] = start + off;
                wl->chunk_cnt[n_chunks] = min(8, cnt - off);
                ++n_chunks;
            }
        }
        wl->n_chunks = n_chunks;
    }
    __syncthreads();
}

// Stride 34 u4s per v-plane avoids bank conflicts on cooperative stores and warp MMA reads.
__device__ __forceinline__ void load_bf16_tile128_to_smem(
    const uint16_t* __restrict__ src, const int32_t* __restrict__ row_idx, int m_chunk, int k_cols,
    int k_base, uint4 (&smem_x)[4][34]) {
    const int tid = static_cast<int>(threadIdx.x);
    const int row = tid >> 4;
    const int hl = tid & 15;
    const int t = hl >> 2;
    const int v = hl & 3;
    if (row < m_chunk) {
        const int k_off = k_base + hl * 8;
        smem_x[v][row * 4 + t] =
            (k_off < k_cols)
                ? pdl_load_dep_u4(src + static_cast<std::size_t>(row_idx[row]) * k_cols + k_off)
                : make_uint4(0u, 0u, 0u, 0u);
    } else {
        smem_x[v][row * 4 + t] = make_uint4(0u, 0u, 0u, 0u);
    }
}

template <bool k_softcap>
__device__ __forceinline__ void store_bf16tc_swiglu(std::size_t oi, float ag, float au,
                                                    const float2* __restrict__ delta_gu,
                                                    uint16_t* __restrict__ out,
                                                    float swiglu_limit) {
    if (delta_gu != nullptr) {
        const float2 dg = pdl_load_gpu_relaxed_f32x2(delta_gu + oi);
        ag += dg.x;
        au += dg.y;
    }
    out[oi] = f32_to_bf16_bits(swiglu_act<k_softcap>(ag, au, swiglu_limit));
}

void launch_nvfp4_build_worklist(const int32_t* idx, int m, int top_k, Nvfp4Worklist* wl,
                                 bool enable_pdl, cudaStream_t stream);

#ifdef SEPPIA_HAS_SM120A
void up_down_nvfp4_120a(const uint16_t* x, int m, const int32_t* idx, const float* wts,
                        const Expert& expert, Nvfp4Worklist* wl, float* slots, uint16_t* act,
                        const LaunchPolicy& policy, const Shape& shape, cudaStream_t stream,
                        const float2* delta_gu);

void up_nvfp4_bf16tc_120a(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
                          uint16_t* out_bf16, const Nvfp4Worklist* wl, const LaunchPolicy& policy,
                          const Shape& shape, cudaStream_t stream, const float2* delta_gu);

void down_nvfp4_bf16tc_120a(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                            const Expert& expert, const float* conv_w, float* conv_state,
                            float* out_f32, float* conv_hist_f32, const uint8_t* tree_mask,
                            const float* y_shared, const Workspace& ws, const LaunchPolicy& policy,
                            const Shape& shape, cudaStream_t stream);

void down_nvfp4_bf16tc_slots_120a(const uint16_t* act_bf16, int m, const int32_t* idx,
                                  const Nvfp4Worklist* wl, const float* wts, const Expert& expert,
                                  float* slots_f32, const LaunchPolicy& policy, const Shape& shape,
                                  cudaStream_t stream);

void down_nvfp4_bf16tc_residual_120a(const uint16_t* act_bf16, int m, const int32_t* idx,
                                     const float* wts, const Expert& expert, float* dst_f32,
                                     const float* y_shared, const float* scale, const Workspace& ws,
                                     const LaunchPolicy& policy, const Shape& shape,
                                     cudaStream_t stream);

void down_nvfp4_bf16tc_sigmoid_gate_120a(const uint16_t* act_bf16, int m, const int32_t* idx,
                                         const float* wts, const Expert& expert, float* dst_f32,
                                         const float* y_shared, const float* gate,
                                         bool per_token_gate, const Workspace& ws,
                                         const LaunchPolicy& policy, const Shape& shape,
                                         cudaStream_t stream);

void down_nvfp4_bf16tc_hc_write_120a(const uint16_t* act_bf16, int m, const int32_t* idx,
                                     const float* wts, const Expert& expert, const HcWrite& hc,
                                     const Workspace& ws, const LaunchPolicy& policy,
                                     const Shape& shape, cudaStream_t stream);
#endif

namespace SEPPIA_NVFP4_BF16TC_NS {

inline constexpr int k_up_warps_bf16tc = 4;
inline constexpr int k_down_groups_bf16tc = 4;

template <bool k_split, bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__(k_up_warps_bf16tc * 32, 8)
moe_up_nvfp4_bf16tc_decode_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                                  const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                                  const float* __restrict__ wfactor, int m, int hidden, int inter,
                                  int top_k, uint16_t* __restrict__ out,
                                  const float2* __restrict__ delta_gu, float swiglu_limit) {
    __shared__ float red[k_up_warps_bf16tc][32][4];
    __shared__ uint64_t s_mask;
    __shared__ int s_expert;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = static_cast<int>(blockIdx.x);
    const int slot = static_cast<int>(blockIdx.y);
    const int nslots = m * top_k;

    pdl_wait();
    pdl_trigger();
    const int lo = lane < nslots ? pdl_load_gpu_relaxed_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_gpu_relaxed_i32(idx + lane + 32) : -1;
    const int e = pdl_load_gpu_relaxed_i32(idx + slot);
    if (e < 0) return;
    const uint64_t mask = slot_mask(e, lo, hi);
    if (__ffsll(static_cast<long long>(mask)) - 1 != slot) return;
    if (threadIdx.x == 0) {
        s_mask = mask;
        s_expert = e;
    }

    const int n_chunks = hidden >> 5;
    const std::size_t row_cb = static_cast<std::size_t>(hidden >> 1);
    const std::size_t row_sb = static_cast<std::size_t>(hidden >> 4);
    const std::size_t exp_base =
        static_cast<std::size_t>(e) * (2 * static_cast<std::size_t>(inter));
    const int r0_local = k_split ? (tile * 8 + g) : (tile * 16 + g);
    const int r1_local = k_split ? (inter + r0_local) : (r0_local + 8);
    const bool v0 = k_split ? (r0_local < inter) : (r0_local < 2 * inter);
    const bool v1 = k_split ? v0 : (r1_local < 2 * inter);
    const uint8_t* w0 = w + (exp_base + static_cast<std::size_t>(r0_local)) * row_cb;
    const uint8_t* s0 = ws + (exp_base + static_cast<std::size_t>(r0_local)) * row_sb;
    const uint8_t* w1 = w + (exp_base + static_cast<std::size_t>(r1_local)) * row_cb;
    const uint8_t* s1 = ws + (exp_base + static_cast<std::size_t>(r1_local)) * row_sb;

    const uint64_t tok_bits = (1ULL << top_k) - 1ULL;
    const bool on = (g < m) && (((mask >> (g * top_k)) & tok_bits) != 0ULL);
    const uint16_t* xrow = on ? (x + static_cast<std::size_t>(g) * hidden) : nullptr;
    const uint64_t wpol = l2::policy<E>();

    auto load_wp = [&](Nvfp4WeightPair& f, int c) {
        f.r0 = v0 ? load_nvfp4_chunk<E>(w0, s0, c, wpol)
                  : Nvfp4Chunk{make_uint4(0u, 0u, 0u, 0u), 0u};
        f.r1 = v1 ? load_nvfp4_chunk<E>(w1, s1, c, wpol)
                  : Nvfp4Chunk{make_uint4(0u, 0u, 0u, 0u), 0u};
    };

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int c = 4 * warp + t;
    Nvfp4WeightPair nxt;
    if (c < n_chunks) load_wp(nxt, c);
#pragma unroll 1
    while (c < n_chunks) {
        const Nvfp4WeightPair cur = nxt;
        const int cn = c + 4 * k_up_warps_bf16tc;
        if (cn < n_chunks) load_wp(nxt, cn);
        mma_nvfp4_bf16_stream_x(cur.r0, cur.r1, xrow, c, d);
        c = cn;
    }

#pragma unroll
    for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[v];
    __syncthreads();
    if (warp != 0) return;

    const int exp_id = s_expert;
    const uint64_t smask = s_mask;
    const float factor = ld_ro_weight_f32(wfactor + exp_id);
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int ww = 0; ww < k_up_warps_bf16tc; ++ww) {
#pragma unroll
        for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
    }
#pragma unroll
    for (int v = 0; v < 4; ++v) s[v] *= factor;

    const int n0 = 2 * t;
    const int n1 = 2 * t + 1;
    if constexpr (!k_split) {
        const float u0 = __shfl_xor_sync(0xFFFFFFFFu, s[0], 4);
        const float u1 = __shfl_xor_sync(0xFFFFFFFFu, s[1], 4);
        const float u2 = __shfl_xor_sync(0xFFFFFFFFu, s[2], 4);
        const float u3 = __shfl_xor_sync(0xFFFFFFFFu, s[3], 4);
        if ((g & 1) == 0) {
            const int p0 = tile * 8 + (g >> 1);
            const int p1 = p0 + 4;
            auto emit_tok = [&](int n, float g0, float up0, float g1, float up1) {
                uint32_t km =
                    n < m ? static_cast<uint32_t>((smask >> (n * top_k)) & tok_bits) : 0u;
                if (km == 0u) return;
                if (delta_gu == nullptr) {
                    const uint16_t a0 =
                        f32_to_bf16_bits(swiglu_act<k_softcap>(g0, up0, swiglu_limit));
                    const uint16_t a1 =
                        f32_to_bf16_bits(swiglu_act<k_softcap>(g1, up1, swiglu_limit));
                    while (km != 0u) {
                        const int k = __ffs(km) - 1;
                        km &= km - 1u;
                        const std::size_t base =
                            (static_cast<std::size_t>(n) * top_k + k) * inter;
                        if (p0 < inter) out[base + p0] = a0;
                        if (p1 < inter) out[base + p1] = a1;
                    }
                } else {
                    while (km != 0u) {
                        const int k = __ffs(km) - 1;
                        km &= km - 1u;
                        const std::size_t base =
                            (static_cast<std::size_t>(n) * top_k + k) * inter;
                        if (p0 < inter) {
                            store_bf16tc_swiglu<k_softcap>(base + p0, g0, up0, delta_gu, out,
                                                           swiglu_limit);
                        }
                        if (p1 < inter) {
                            store_bf16tc_swiglu<k_softcap>(base + p1, g1, up1, delta_gu, out,
                                                           swiglu_limit);
                        }
                    }
                }
            };
            emit_tok(n0, s[0], u0, s[2], u2);
            emit_tok(n1, s[1], u1, s[3], u3);
        }
    } else {
        const int p = tile * 8 + g;
        if (p < inter) {
            auto emit_split_tok = [&](int n, float gv, float uv) {
                uint32_t km =
                    n < m ? static_cast<uint32_t>((smask >> (n * top_k)) & tok_bits) : 0u;
                if (km == 0u) return;
                if (delta_gu == nullptr) {
                    const uint16_t a =
                        f32_to_bf16_bits(swiglu_act<k_softcap>(gv, uv, swiglu_limit));
                    while (km != 0u) {
                        const int k = __ffs(km) - 1;
                        km &= km - 1u;
                        out[(static_cast<std::size_t>(n) * top_k + k) * inter + p] = a;
                    }
                } else {
                    while (km != 0u) {
                        const int k = __ffs(km) - 1;
                        km &= km - 1u;
                        store_bf16tc_swiglu<k_softcap>(
                            (static_cast<std::size_t>(n) * top_k + k) * inter + p, gv, uv,
                            delta_gu, out, swiglu_limit);
                    }
                }
            };
            emit_split_tok(n0, s[0], s[2]);
            emit_split_tok(n1, s[1], s[3]);
        }
    }
}

template <int kMaxM, int kDownPar, bool kSingleK512, l2::Evict E, class Epilogue>
__global__ void __launch_bounds__(k_down_groups_bf16tc * kDownPar * 32, kDownPar == 4 ? 1 : 2)
moe_down_nvfp4_bf16tc_combine_kernel(const uint16_t* __restrict__ act,
                                     const int32_t* __restrict__ idx,
                                     const float* __restrict__ wts,
                                     const uint8_t* __restrict__ w,
                                     const uint8_t* __restrict__ ws,
                                     const float* __restrict__ wfactor, int m, int hidden,
                                     int inter, int top_k, Epilogue epilogue) {
    constexpr int k_down_warps = k_down_groups_bf16tc * kDownPar;
    constexpr int k_part_stages = 2;
    constexpr int k_topk_cap = 8;
    // Stride 18 floats -> 8*18=144=16 mod 32 -> bank-conflict-free epilogue reads.
    constexpr int k_ybuf_stride = k_tile + 2;
    // [4][32] layout gives conflict-free warp writes and 4-way warp-parallel reductions.
    __shared__ float part[k_part_stages][k_down_warps][4][32];
    __shared__ float ybuf[kMaxM][k_topk_cap][k_ybuf_stride];
    __shared__ int uexp[k_topk_cap * kMaxM];
    __shared__ unsigned long long umask[k_topk_cap * kMaxM];
    __shared__ float swts[k_topk_cap * kMaxM];
    __shared__ uint64_t s_valid_mask;
    __shared__ int nuniq;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = static_cast<int>(blockIdx.x);
    const int nslots = m * top_k;

    if (warp == 0) {
        // Pre-pdl_wait gpu-scope reads bypass stale L1 lines so W2 prefetches over moe_up.
        const int lo = lane < nslots ? pdl_load_gpu_relaxed_i32(idx + lane) : -1;
        const int hi =
            (kMaxM > 4 && lane + 32 < nslots) ? pdl_load_gpu_relaxed_i32(idx + lane + 32) : -1;
        if (lane < nslots) swts[lane] = pdl_load_gpu_relaxed_f32(wts + lane);
        if (kMaxM > 4 && lane + 32 < nslots) {
            swts[lane + 32] = pdl_load_gpu_relaxed_f32(wts + lane + 32);
        }
        const uint64_t valid_mask =
            static_cast<uint64_t>(__ballot_sync(0xFFFFFFFFu, lo >= 0)) |
            (static_cast<uint64_t>(__ballot_sync(0xFFFFFFFFu, hi >= 0)) << 32);
        uint64_t remaining = valid_mask;
        int u = 0;
        for (; remaining != 0ULL; ++u) {
            const int s = __ffsll(static_cast<long long>(remaining)) - 1;
            const int e = __shfl_sync(0xFFFFFFFFu, s < 32 ? lo : hi, s & 31);
            const uint64_t mask = slot_mask(e, lo, hi);
            remaining &= ~mask;
            if (lane == 0) {
                uexp[u] = e;
                umask[u] = mask;
            }
        }
        if (lane == 0) {
            nuniq = u;
            s_valid_mask = valid_mask;
        }
    }
    __syncthreads();

    const int u_count = nuniq;
    const int p = warp / k_down_groups_bf16tc;
    const int j_warp = warp & (k_down_groups_bf16tc - 1);
    const int c0 = 4 * j_warp + t;
    const int n_k_chunks = inter >> 5;
    const std::size_t row_cb = static_cast<std::size_t>(inter >> 1);
    const std::size_t row_sb = static_cast<std::size_t>(inter >> 4);
    const int r0_local = tile * k_tile + g;
    const int r1_local = r0_local + 8;
    const bool v0 = r0_local < hidden;
    const bool v1 = r1_local < hidden;
    const uint64_t wpol = l2::policy<E>();
    const uint32_t tok_bits = (1u << top_k) - 1u;

    auto xrow = [&](int u) -> const uint16_t* {
        const uint32_t kmask =
            (g < m) ? static_cast<uint32_t>((umask[u] >> (g * top_k)) & tok_bits) : 0u;
        return kmask != 0u
                   ? (act + (static_cast<std::size_t>(g) * top_k + (__ffs(kmask) - 1)) * inter)
                   : nullptr;
    };
    auto load_w = [&](int u, int c, Nvfp4WeightPair& f) {
        const std::size_t ebase = static_cast<std::size_t>(uexp[u]) * hidden;
        const std::size_t row0 = ebase + static_cast<std::size_t>(r0_local);
        const std::size_t row1 = ebase + static_cast<std::size_t>(r1_local);
        f.r0 = v0 ? load_nvfp4_chunk<E>(w + row0 * row_cb, ws + row0 * row_sb, c, wpol)
                  : Nvfp4Chunk{make_uint4(0u, 0u, 0u, 0u), 0u};
        f.r1 = v1 ? load_nvfp4_chunk<E>(w + row1 * row_cb, ws + row1 * row_sb, c, wpol)
                  : Nvfp4Chunk{make_uint4(0u, 0u, 0u, 0u), 0u};
    };

    Nvfp4WeightPair nxt;
    if (p < u_count && (kSingleK512 || c0 < n_k_chunks)) load_w(p, c0, nxt);
    pdl_wait();
    pdl_trigger();

    int stage = 0;
#pragma unroll 1
    for (int base = 0; base < u_count; base += kDownPar) {
        const int st = k_part_stages > 1 ? stage : 0;
        const int u = base + p;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (kSingleK512) {
            const Nvfp4WeightPair cur = nxt;
            if (u + kDownPar < u_count) load_w(u + kDownPar, c0, nxt);
            if (u < u_count) mma_nvfp4_bf16_stream_x(cur.r0, cur.r1, xrow(u), c0, d);
        } else {
            if (u < u_count) {
                const uint16_t* xr = xrow(u);
                int c = c0;
#pragma unroll 1
                while (c < n_k_chunks) {
                    const Nvfp4WeightPair cur = nxt;
                    const int cn = c + 16;
                    if (cn < n_k_chunks) {
                        load_w(u, cn, nxt);
                    } else if (u + kDownPar < u_count && c0 < n_k_chunks) {
                        load_w(u + kDownPar, c0, nxt);
                    }
                    mma_nvfp4_bf16_stream_x(cur.r0, cur.r1, xr, c, d);
                    c = cn;
                }
            }
        }
#pragma unroll
        for (int v = 0; v < 4; ++v) part[st][warp][v][lane] = d[v];
        __syncthreads();
        if (u < u_count) {
            float sum = 0.0f;
#pragma unroll
            for (int grp = 0; grp < k_down_groups_bf16tc; ++grp) {
                sum += part[st][p * k_down_groups_bf16tc + grp][j_warp][lane];
            }
            sum = round_bf16(sum * ld_ro_weight_f32(wfactor + uexp[u]));
            const int n = 2 * t + (j_warp & 1);
            const int ch_local = g + ((j_warp >> 1) << 3);
            if (n < m) {
                uint32_t km = static_cast<uint32_t>((umask[u] >> (n * top_k)) & tok_bits);
                while (km != 0u) {
                    const int k = __ffs(km) - 1;
                    km &= km - 1u;
                    ybuf[n][k][ch_local] = sum;
                }
            }
        }
        stage ^= 1;
    }
    __syncthreads();

    const uint64_t valid_mask = s_valid_mask;
    if constexpr (Epilogue::k_is_slots) {
        const int total = nslots * k_tile;
        for (int idx_o = static_cast<int>(threadIdx.x); idx_o < total;
             idx_o += static_cast<int>(blockDim.x)) {
            const int r = idx_o & (k_tile - 1);
            const int sl = idx_o >> 4;
            const int n = sl / top_k;
            const int k = sl - n * top_k;
            const int ch = tile * k_tile + r;
            if (ch < hidden) {
                const float val =
                    (((valid_mask >> sl) & 1ULL) != 0ULL) ? __fmul_rn(swts[sl], ybuf[n][k][r])
                                                          : 0.0f;
                epilogue.store_slot(sl, ch, hidden, val);
            }
        }
    } else if constexpr (Epilogue::k_is_conv) {
        __shared__ float sbuf[k_max_m][k_tile];
        if (static_cast<int>(threadIdx.x) < k_tile * m) {
            const int r = static_cast<int>(threadIdx.x) & (k_tile - 1);
            const int n = static_cast<int>(threadIdx.x) >> 4;
            float acc = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                const int sl = n * top_k + k;
                if (((valid_mask >> sl) & 1ULL) != 0ULL) {
                    acc = __fadd_rn(acc, __fmul_rn(swts[sl], ybuf[n][k][r]));
                }
            }
            sbuf[n][r] = round_bf16(acc);
        }
        __syncthreads();
        epilogue.apply(tile, m, hidden, sbuf);
    } else {
        if (static_cast<int>(threadIdx.x) < k_tile * m) {
            const int r = static_cast<int>(threadIdx.x) & (k_tile - 1);
            const int n = static_cast<int>(threadIdx.x) >> 4;
            const int ch = tile * k_tile + r;
            if (ch < hidden) {
                float acc = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    const int sl = n * top_k + k;
                    if (((valid_mask >> sl) & 1ULL) != 0ULL) {
                        acc = __fadd_rn(acc, __fmul_rn(swts[sl], ybuf[n][k][r]));
                    }
                }
                epilogue(n, ch, hidden, acc);
            }
        }
    }
}

template <bool k_split, bool k_softcap, bool k_smem_wl, l2::Evict E>
__global__ void __launch_bounds__(128, 4)
moe_up_nvfp4_bf16tc_persistent_kernel(const uint16_t* __restrict__ x,
                                      const int32_t* __restrict__ idx,
                                      const Nvfp4Worklist* __restrict__ wl,
                                      const uint8_t* __restrict__ w,
                                      const uint8_t* __restrict__ ws,
                                      const float* __restrict__ wfactor, int m, int hidden,
                                      int inter, int top_k, uint16_t* __restrict__ out,
                                      const float2* __restrict__ delta_gu, float swiglu_limit) {
    union SmemBuf {
        uint4 x[2][4][34];
        float gu[32][8];
    };
    __shared__ SmemBuf smem;
    __shared__ int32_t s_tok[8];
    __shared__ int32_t s_slot[8];
    __shared__ std::conditional_t<k_smem_wl, Nvfp4Worklist, int32_t> smem_wl;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int grid_x = static_cast<int>(gridDim.x);
    const int n_col_tiles = (inter + 31) >> 5;
    const int n_k_chunks = hidden >> 5;
    const std::size_t row_cb = static_cast<std::size_t>(hidden >> 1);
    const std::size_t row_sb = static_cast<std::size_t>(hidden >> 4);
    const uint64_t wpol = l2::policy<E>();

    pdl_wait();
    const Nvfp4Worklist* active_wl = wl;
    if constexpr (k_smem_wl) {
        build_nvfp4_worklist_cta128(idx, m * top_k, top_k, &smem_wl);
        active_wl = &smem_wl;
    } else {
        (void)idx;
        (void)m;
        (void)top_k;
    }

    const int n_chunks =
        k_smem_wl ? active_wl->n_chunks : pdl_load_gpu_relaxed_i32(&active_wl->n_chunks);
    const int total_work = n_chunks * n_col_tiles;

#pragma unroll 1
    for (int work = static_cast<int>(blockIdx.x); work < total_work; work += grid_x) {
        const int ch = work / n_col_tiles;
        const int col_tile = work - ch * n_col_tiles;
        const int e = k_smem_wl ? active_wl->chunk_exp[ch]
                                : pdl_load_gpu_relaxed_i32(&active_wl->chunk_exp[ch]);
        const int start = k_smem_wl ? active_wl->chunk_start[ch]
                                    : pdl_load_gpu_relaxed_i32(&active_wl->chunk_start[ch]);
        const int m_chunk = k_smem_wl ? active_wl->chunk_cnt[ch]
                                      : pdl_load_gpu_relaxed_i32(&active_wl->chunk_cnt[ch]);

        if (tid < m_chunk) {
            s_tok[tid] = k_smem_wl ? active_wl->sorted_tok[start + tid]
                                   : pdl_load_gpu_relaxed_i32(&active_wl->sorted_tok[start + tid]);
            s_slot[tid] = k_smem_wl
                              ? active_wl->sorted_slot[start + tid]
                              : pdl_load_gpu_relaxed_i32(&active_wl->sorted_slot[start + tid]);
        }
        __syncthreads();

        int local_r0 = 0;
        int local_r1 = 0;
        bool valid0 = false;
        bool valid1 = false;
        if constexpr (k_split) {
            const int is_up = wid >> 1;
            const int local_ch0 = col_tile * 32 + (wid & 1) * 16 + g;
            const int local_ch1 = local_ch0 + 8;
            valid0 = local_ch0 < inter;
            valid1 = local_ch1 < inter;
            local_r0 = is_up ? (inter + local_ch0) : local_ch0;
            local_r1 = is_up ? (inter + local_ch1) : local_ch1;
        } else {
            local_r0 = col_tile * 64 + wid * 16 + g;
            local_r1 = local_r0 + 8;
            valid0 = local_r0 < 2 * inter;
            valid1 = local_r1 < 2 * inter;
        }
        const std::size_t exp_base =
            static_cast<std::size_t>(e) * (2 * static_cast<std::size_t>(inter));
        const uint8_t* w0 = w + (exp_base + static_cast<std::size_t>(local_r0)) * row_cb;
        const uint8_t* s0 = ws + (exp_base + static_cast<std::size_t>(local_r0)) * row_sb;
        const uint8_t* w1 = w + (exp_base + static_cast<std::size_t>(local_r1)) * row_cb;
        const uint8_t* s1 = ws + (exp_base + static_cast<std::size_t>(local_r1)) * row_sb;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int stage = 0;
        if (hidden > 0) {
            load_bf16_tile128_to_smem(x, s_tok, m_chunk, hidden, 0, smem.x[0]);
            __syncthreads();
        }
#pragma unroll 1
        for (int k_base = 0; k_base < hidden; k_base += 128) {
            const int c = (k_base >> 5) + t;
            Nvfp4Chunk r0{make_uint4(0u, 0u, 0u, 0u), 0u};
            Nvfp4Chunk r1{make_uint4(0u, 0u, 0u, 0u), 0u};
            if (c < n_k_chunks) {
                if (valid0) r0 = load_nvfp4_chunk<E>(w0, s0, c, wpol);
                if (valid1) r1 = load_nvfp4_chunk<E>(w1, s1, c, wpol);
            }
            const int next_k = k_base + 128;
            const int next_stage = stage ^ 1;
            if (next_k < hidden) {
                load_bf16_tile128_to_smem(x, s_tok, m_chunk, hidden, next_k, smem.x[next_stage]);
            }
            mma_nvfp4_bf16_u4(r0, r1, smem.x[stage][0][g * 4 + t], smem.x[stage][1][g * 4 + t],
                              smem.x[stage][2][g * 4 + t], smem.x[stage][3][g * 4 + t], acc);
            if (next_k < hidden) __syncthreads();
            stage = next_stage;
        }
        if constexpr (k_split) __syncthreads();

        const float wfac = ld_ro_weight_f32(wfactor + e);
        const int t0 = 2 * t;
        const int t1 = t0 + 1;
        if constexpr (!k_split) {
            const float a0 = acc[0] * wfac;
            const float a1 = acc[1] * wfac;
            const float a2 = acc[2] * wfac;
            const float a3 = acc[3] * wfac;
            const float u0 = __shfl_xor_sync(0xFFFFFFFFu, a0, 4);
            const float u1 = __shfl_xor_sync(0xFFFFFFFFu, a1, 4);
            const float u2 = __shfl_xor_sync(0xFFFFFFFFu, a2, 4);
            const float u3 = __shfl_xor_sync(0xFFFFFFFFu, a3, 4);
            if ((g & 1) == 0) {
                const int ch0 = col_tile * 32 + wid * 8 + (g >> 1);
                const int ch1 = ch0 + 4;
                if (t0 < m_chunk) {
                    const std::size_t sb = static_cast<std::size_t>(s_slot[t0]) * inter;
                    if (ch0 < inter) {
                        store_bf16tc_swiglu<k_softcap>(sb + ch0, a0, u0, delta_gu, out,
                                                       swiglu_limit);
                    }
                    if (ch1 < inter) {
                        store_bf16tc_swiglu<k_softcap>(sb + ch1, a2, u2, delta_gu, out,
                                                       swiglu_limit);
                    }
                }
                if (t1 < m_chunk) {
                    const std::size_t sb = static_cast<std::size_t>(s_slot[t1]) * inter;
                    if (ch0 < inter) {
                        store_bf16tc_swiglu<k_softcap>(sb + ch0, a1, u1, delta_gu, out,
                                                       swiglu_limit);
                    }
                    if (ch1 < inter) {
                        store_bf16tc_swiglu<k_softcap>(sb + ch1, a3, u3, delta_gu, out,
                                                       swiglu_limit);
                    }
                }
            }
        } else {
            if (wid < 2) {
                const int gr0 = wid * 16 + g;
                const int gr1 = gr0 + 8;
                smem.gu[gr0][t0] = acc[0] * wfac;
                smem.gu[gr0][t1] = acc[1] * wfac;
                smem.gu[gr1][t0] = acc[2] * wfac;
                smem.gu[gr1][t1] = acc[3] * wfac;
            }
            __syncthreads();
            if (wid >= 2) {
                const int lr0 = (wid - 2) * 16 + g;
                const int lr1 = lr0 + 8;
                const int ch0 = col_tile * 32 + lr0;
                const int ch1 = col_tile * 32 + lr1;
                if (t0 < m_chunk) {
                    const std::size_t sb = static_cast<std::size_t>(s_slot[t0]) * inter;
                    if (ch0 < inter) {
                        store_bf16tc_swiglu<k_softcap>(sb + ch0, smem.gu[lr0][t0], acc[0] * wfac,
                                                       delta_gu, out, swiglu_limit);
                    }
                    if (ch1 < inter) {
                        store_bf16tc_swiglu<k_softcap>(sb + ch1, smem.gu[lr1][t0], acc[2] * wfac,
                                                       delta_gu, out, swiglu_limit);
                    }
                }
                if (t1 < m_chunk) {
                    const std::size_t sb = static_cast<std::size_t>(s_slot[t1]) * inter;
                    if (ch0 < inter) {
                        store_bf16tc_swiglu<k_softcap>(sb + ch0, smem.gu[lr0][t1], acc[1] * wfac,
                                                       delta_gu, out, swiglu_limit);
                    }
                    if (ch1 < inter) {
                        store_bf16tc_swiglu<k_softcap>(sb + ch1, smem.gu[lr1][t1], acc[3] * wfac,
                                                       delta_gu, out, swiglu_limit);
                    }
                }
            }
        }
        if (work + grid_x < total_work) __syncthreads();
    }
    pdl_trigger();
}

template <l2::Evict E>
__global__ void __launch_bounds__(128, 4)
moe_down_nvfp4_bf16tc_slots_persistent_kernel(const uint16_t* __restrict__ act,
                                              const Nvfp4Worklist* __restrict__ wl,
                                              const float* __restrict__ wts,
                                              const uint8_t* __restrict__ w,
                                              const uint8_t* __restrict__ ws,
                                              const float* __restrict__ wfactor, int hidden,
                                              int inter, float* __restrict__ slots_f32) {
    __shared__ uint4 smem_x[2][4][34];
    __shared__ int32_t s_slot[8];
    __shared__ float s_tw[8];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int grid_x = static_cast<int>(gridDim.x);
    const int n_row_tiles = (hidden + 63) >> 6;
    const int n_k_chunks = inter >> 5;
    const std::size_t row_cb = static_cast<std::size_t>(inter >> 1);
    const std::size_t row_sb = static_cast<std::size_t>(inter >> 4);
    const uint64_t wpol = l2::policy<E>();

    pdl_wait();
    const int n_chunks = pdl_load_gpu_relaxed_i32(&wl->n_chunks);
    const int total_work = n_chunks * n_row_tiles;

#pragma unroll 1
    for (int work = static_cast<int>(blockIdx.x); work < total_work; work += grid_x) {
        const int ch = work / n_row_tiles;
        const int row_tile = work - ch * n_row_tiles;
        const int e = pdl_load_gpu_relaxed_i32(&wl->chunk_exp[ch]);
        const int start = pdl_load_gpu_relaxed_i32(&wl->chunk_start[ch]);
        const int m_chunk = pdl_load_gpu_relaxed_i32(&wl->chunk_cnt[ch]);

        if (tid < m_chunk) {
            const int sl = pdl_load_gpu_relaxed_i32(&wl->sorted_slot[start + tid]);
            s_slot[tid] = sl;
            s_tw[tid] = pdl_load_gpu_relaxed_f32(wts + sl);
        }
        __syncthreads();

        const int r0 = row_tile * 64 + wid * 16 + g;
        const int r1 = r0 + 8;
        const bool valid0 = r0 < hidden;
        const bool valid1 = r1 < hidden;
        const std::size_t exp_base = static_cast<std::size_t>(e) * static_cast<std::size_t>(hidden);
        const uint8_t* w0 = w + (exp_base + static_cast<std::size_t>(r0)) * row_cb;
        const uint8_t* s0 = ws + (exp_base + static_cast<std::size_t>(r0)) * row_sb;
        const uint8_t* w1 = w + (exp_base + static_cast<std::size_t>(r1)) * row_cb;
        const uint8_t* s1 = ws + (exp_base + static_cast<std::size_t>(r1)) * row_sb;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int stage = 0;
        if (inter > 0) {
            load_bf16_tile128_to_smem(act, s_slot, m_chunk, inter, 0, smem_x[0]);
            __syncthreads();
        }
#pragma unroll 1
        for (int k_base = 0; k_base < inter; k_base += 128) {
            const int c = (k_base >> 5) + t;
            Nvfp4Chunk rw0{make_uint4(0u, 0u, 0u, 0u), 0u};
            Nvfp4Chunk rw1{make_uint4(0u, 0u, 0u, 0u), 0u};
            if (c < n_k_chunks) {
                if (valid0) rw0 = load_nvfp4_chunk<E>(w0, s0, c, wpol);
                if (valid1) rw1 = load_nvfp4_chunk<E>(w1, s1, c, wpol);
            }
            const int next_k = k_base + 128;
            const int next_stage = stage ^ 1;
            if (next_k < inter) {
                load_bf16_tile128_to_smem(act, s_slot, m_chunk, inter, next_k, smem_x[next_stage]);
            }
            mma_nvfp4_bf16_u4(rw0, rw1, smem_x[stage][0][g * 4 + t], smem_x[stage][1][g * 4 + t],
                              smem_x[stage][2][g * 4 + t], smem_x[stage][3][g * 4 + t], acc);
            if (next_k < inter) __syncthreads();
            stage = next_stage;
        }

        const float wfac = ld_ro_weight_f32(wfactor + e);
        const int t0 = 2 * t;
        const int t1 = t0 + 1;
        if (t0 < m_chunk) {
            const std::size_t base = static_cast<std::size_t>(s_slot[t0]) * hidden;
            const float tw = s_tw[t0];
            if (valid0) slots_f32[base + r0] = __fmul_rn(tw, round_bf16(acc[0] * wfac));
            if (valid1) slots_f32[base + r1] = __fmul_rn(tw, round_bf16(acc[2] * wfac));
        }
        if (t1 < m_chunk) {
            const std::size_t base = static_cast<std::size_t>(s_slot[t1]) * hidden;
            const float tw = s_tw[t1];
            if (valid0) slots_f32[base + r0] = __fmul_rn(tw, round_bf16(acc[1] * wfac));
            if (valid1) slots_f32[base + r1] = __fmul_rn(tw, round_bf16(acc[3] * wfac));
        }
        if (work + grid_x < total_work) __syncthreads();
    }
    pdl_trigger();
}

inline bool nvfp4_res2_mma_enabled() noexcept {
    static const bool enabled = []() noexcept {
        if (const char* ev = std::getenv("SEPPIA_NVFP4_RES2_MMA")) {
            return ev[0] != '0';
        }
        return true;
    }();
    return enabled;
}

#ifdef SEPPIA_NVFP4_RES2_SM120A
__device__ __forceinline__ void mma_m16n8k64_nvfp4_s00(float (&d)[4], const uint32_t (&a)[4],
                                                       uint32_t b0, uint32_t b1, uint32_t sfa,
                                                       uint32_t sfb) {
#if SEPPIA_HAS_SM120_FAMILY
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col"
        ".f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "%10, {%11,%12}, %13, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sfa), "n"(0), "n"(0), "r"(sfb), "n"(0), "n"(0));
#else
    (void)d;
    (void)a;
    (void)b0;
    (void)b1;
    (void)sfa;
    (void)sfb;
#endif
}

struct alignas(16) Nvfp4Res2Tile {
    uint32_t q1[8][17];
    uint32_t q2[8][17];
    alignas(4) uint8_t s1[8][8];
    alignas(4) uint8_t s2[8][8];
    float inv_scale[8];
};

__device__ __forceinline__ void load_nvfp4_res2_tile128_to_smem(
    const uint16_t* __restrict__ src, const int32_t* __restrict__ row_idx, int m_chunk, int k_cols,
    int k_base, Nvfp4Res2Tile& tile) {
    const int tid = static_cast<int>(threadIdx.x);
    const int row = tid >> 4;
    const int hl = tid & 15;
    float f[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (row < m_chunk) {
        const int k_off = k_base + hl * 8;
        if (k_off < k_cols) {
            const uint4 v =
                pdl_load_dep_u4(src + static_cast<std::size_t>(row_idx[row]) * k_cols + k_off);
            unpack_bf16x8(v, f);
        }
    }
    float f_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float af = fabsf(f[i]);
        if (isfinite(af)) {
            f_max = fmaxf(f_max, af);
        } else {
            f[i] = 0.0f;
        }
    }
    const float blk_amax1 = fmaxf(f_max, __shfl_xor_sync(0xFFFFFFFFu, f_max, 1));
    float row_amax = blk_amax1;
    row_amax = fmaxf(row_amax, __shfl_xor_sync(0xFFFFFFFFu, row_amax, 2));
    row_amax = fmaxf(row_amax, __shfl_xor_sync(0xFFFFFFFFu, row_amax, 4));
    row_amax = fmaxf(row_amax, __shfl_xor_sync(0xFFFFFFFFu, row_amax, 8));

    const bool active = (row < m_chunk) && (row_amax > nvfp4::k_amax_floor);
    const float row_scale = active ? (2048.0f / row_amax) : 0.0f;
    const float inv_row_scale = active ? (row_amax * (1.0f / 2048.0f)) : 0.0f;
    if (hl == 0) tile.inv_scale[row] = inv_row_scale;

    const uint8_t s1_u8 =
        active ? nvfp4::f32_to_ue4m3_rn(blk_amax1 * row_scale * (1.0f / nvfp4::k_e2m1_max)) : 0u;
    const float s1_deq = fp8x::e4m3_pos_to_f32(s1_u8);
    const float inv_q1 = (s1_u8 > 0u && s1_deq > 0.0f) ? (row_scale / s1_deq) : 0.0f;
#if SEPPIA_HAS_SM120_FAMILY
    const uint32_t q1 = nvfp4::f32x8_to_e2m1x8(f[0] * inv_q1, f[1] * inv_q1, f[2] * inv_q1,
                                               f[3] * inv_q1, f[4] * inv_q1, f[5] * inv_q1,
                                               f[6] * inv_q1, f[7] * inv_q1);
#else
    (void)inv_q1;
    const uint32_t q1 = 0u;
#endif
    tile.q1[row][hl] = q1;
    if ((hl & 1) == 0) tile.s1[row][hl >> 1] = s1_u8;

    uint32_t bdeq[4];
    nvfp4::bf16x2_from_e2m1x4(q1, bdeq);
    float r[8];
    float r_max = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 d2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bdeq[j]));
        const float r0 = (f[2 * j] * row_scale - s1_deq * d2.x) * 8.0f;
        const float r1 = (f[2 * j + 1] * row_scale - s1_deq * d2.y) * 8.0f;
        r[2 * j] = r0;
        r[2 * j + 1] = r1;
        r_max = fmaxf(r_max, fmaxf(fabsf(r0), fabsf(r1)));
    }
    const float blk_amax2 = fmaxf(r_max, __shfl_xor_sync(0xFFFFFFFFu, r_max, 1));
    const uint8_t s2_u8 =
        active ? nvfp4::f32_to_ue4m3_rn(blk_amax2 * (1.0f / nvfp4::k_e2m1_max)) : 0u;
    const float s2_deq = fp8x::e4m3_pos_to_f32(s2_u8);
    const float inv_q2 = (s2_u8 > 0u && s2_deq > 0.0f) ? __frcp_rn(s2_deq) : 0.0f;
#if SEPPIA_HAS_SM120_FAMILY
    const uint32_t q2 = nvfp4::f32x8_to_e2m1x8(r[0] * inv_q2, r[1] * inv_q2, r[2] * inv_q2,
                                               r[3] * inv_q2, r[4] * inv_q2, r[5] * inv_q2,
                                               r[6] * inv_q2, r[7] * inv_q2);
#else
    (void)inv_q2;
    const uint32_t q2 = 0u;
#endif
    tile.q2[row][hl] = q2;
    if ((hl & 1) == 0) tile.s2[row][hl >> 1] = s2_u8;
}

template <l2::Evict E>
__device__ __forceinline__ void load_nvfp4_w128_regs(
    const uint8_t* w0, const uint8_t* s0, const uint8_t* w1, const uint8_t* s1, bool valid0,
    bool valid1, int k_base, int t, uint64_t wpol, uint32_t (&a_lo)[4], uint32_t (&a_hi)[4],
    uint32_t& sfa_lo, uint32_t& sfa_hi) {
    const std::size_t wb = static_cast<std::size_t>(k_base >> 1);
    const std::size_t sb = static_cast<std::size_t>(k_base >> 4);
    const std::size_t toff = static_cast<std::size_t>(t) * 4u;
    if (valid0) {
        a_lo[0] = __ldg(reinterpret_cast<const uint32_t*>(w0 + wb + 0u + toff));
        a_lo[2] = __ldg(reinterpret_cast<const uint32_t*>(w0 + wb + 16u + toff));
        a_hi[0] = __ldg(reinterpret_cast<const uint32_t*>(w0 + wb + 32u + toff));
        a_hi[2] = __ldg(reinterpret_cast<const uint32_t*>(w0 + wb + 48u + toff));
    } else {
        a_lo[0] = a_lo[2] = a_hi[0] = a_hi[2] = 0u;
    }
    if (valid1) {
        a_lo[1] = __ldg(reinterpret_cast<const uint32_t*>(w1 + wb + 0u + toff));
        a_lo[3] = __ldg(reinterpret_cast<const uint32_t*>(w1 + wb + 16u + toff));
        a_hi[1] = __ldg(reinterpret_cast<const uint32_t*>(w1 + wb + 32u + toff));
        a_hi[3] = __ldg(reinterpret_cast<const uint32_t*>(w1 + wb + 48u + toff));
    } else {
        a_lo[1] = a_lo[3] = a_hi[1] = a_hi[3] = 0u;
    }
    sfa_lo = 0u;
    sfa_hi = 0u;
    if (t == 0 && valid0) {
        const uint2 u = l2::ld_stream_u2_256b<E>(s0 + sb, wpol);
        sfa_lo = u.x;
        sfa_hi = u.y;
    } else if (t == 1 && valid1) {
        const uint2 u = l2::ld_stream_u2_256b<E>(s1 + sb, wpol);
        sfa_lo = u.x;
        sfa_hi = u.y;
    }
}

__device__ __forceinline__ void mma_nvfp4_res2_tile128(const Nvfp4Res2Tile& tile,
                                                       const uint32_t (&a_lo)[4],
                                                       const uint32_t (&a_hi)[4], uint32_t sfa_lo,
                                                       uint32_t sfa_hi, int g, int t,
                                                       float (&acc)[4]) {
    float tacc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float tacc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t sfb1_lo = *reinterpret_cast<const uint32_t*>(&tile.s1[g][0]);
    const uint32_t sfb2_lo = *reinterpret_cast<const uint32_t*>(&tile.s2[g][0]);
    mma_m16n8k64_nvfp4_s00(tacc1, a_lo, tile.q1[g][t], tile.q1[g][4 + t], sfa_lo, sfb1_lo);
    mma_m16n8k64_nvfp4_s00(tacc2, a_lo, tile.q2[g][t], tile.q2[g][4 + t], sfa_lo, sfb2_lo);

    const uint32_t sfb1_hi = *reinterpret_cast<const uint32_t*>(&tile.s1[g][4]);
    const uint32_t sfb2_hi = *reinterpret_cast<const uint32_t*>(&tile.s2[g][4]);
    mma_m16n8k64_nvfp4_s00(tacc1, a_hi, tile.q1[g][8 + t], tile.q1[g][12 + t], sfa_hi, sfb1_hi);
    mma_m16n8k64_nvfp4_s00(tacc2, a_hi, tile.q2[g][8 + t], tile.q2[g][12 + t], sfa_hi, sfb2_hi);

    const float is0 = tile.inv_scale[2 * t];
    const float is1 = tile.inv_scale[2 * t + 1];
    acc[0] = fmaf(fmaf(0.125f, tacc2[0], tacc1[0]), is0, acc[0]);
    acc[1] = fmaf(fmaf(0.125f, tacc2[1], tacc1[1]), is1, acc[1]);
    acc[2] = fmaf(fmaf(0.125f, tacc2[2], tacc1[2]), is0, acc[2]);
    acc[3] = fmaf(fmaf(0.125f, tacc2[3], tacc1[3]), is1, acc[3]);
}

template <bool k_split, bool k_softcap, bool k_smem_wl, l2::Evict E>
__global__ void __launch_bounds__(128, 4)
moe_up_nvfp4_res2_120a_persistent_kernel(const uint16_t* __restrict__ x,
                                         const int32_t* __restrict__ idx,
                                         const Nvfp4Worklist* __restrict__ wl,
                                         const uint8_t* __restrict__ w,
                                         const uint8_t* __restrict__ ws,
                                         const float* __restrict__ wfactor, int m, int hidden,
                                         int inter, int top_k, uint16_t* __restrict__ out,
                                         const float2* __restrict__ delta_gu, float swiglu_limit) {
    union SmemBuf {
        Nvfp4Res2Tile x[2];
        float gu[32][8];
    };
    __shared__ SmemBuf smem;
    __shared__ int32_t s_tok[8];
    __shared__ int32_t s_slot[8];
    __shared__ std::conditional_t<k_smem_wl, Nvfp4Worklist, int32_t> smem_wl;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int grid_x = static_cast<int>(gridDim.x);
    const int n_col_tiles = (inter + 31) >> 5;
    const std::size_t row_cb = static_cast<std::size_t>(hidden >> 1);
    const std::size_t row_sb = static_cast<std::size_t>(hidden >> 4);
    const uint64_t wpol = l2::policy<E>();

    pdl_wait();
    const Nvfp4Worklist* active_wl = wl;
    if constexpr (k_smem_wl) {
        build_nvfp4_worklist_cta128(idx, m * top_k, top_k, &smem_wl);
        active_wl = &smem_wl;
    } else {
        (void)idx;
        (void)m;
        (void)top_k;
    }

    const int n_chunks =
        k_smem_wl ? active_wl->n_chunks : pdl_load_gpu_relaxed_i32(&active_wl->n_chunks);
    const int total_work = n_chunks * n_col_tiles;

#pragma unroll 1
    for (int work = static_cast<int>(blockIdx.x); work < total_work; work += grid_x) {
        const int ch = work / n_col_tiles;
        const int col_tile = work - ch * n_col_tiles;
        const int e = k_smem_wl ? active_wl->chunk_exp[ch]
                                : pdl_load_gpu_relaxed_i32(&active_wl->chunk_exp[ch]);
        const int start = k_smem_wl ? active_wl->chunk_start[ch]
                                    : pdl_load_gpu_relaxed_i32(&active_wl->chunk_start[ch]);
        const int m_chunk = k_smem_wl ? active_wl->chunk_cnt[ch]
                                      : pdl_load_gpu_relaxed_i32(&active_wl->chunk_cnt[ch]);

        if (tid < m_chunk) {
            s_tok[tid] = k_smem_wl ? active_wl->sorted_tok[start + tid]
                                   : pdl_load_gpu_relaxed_i32(&active_wl->sorted_tok[start + tid]);
            s_slot[tid] = k_smem_wl
                              ? active_wl->sorted_slot[start + tid]
                              : pdl_load_gpu_relaxed_i32(&active_wl->sorted_slot[start + tid]);
        }
        __syncthreads();

        int local_r0 = 0;
        int local_r1 = 0;
        bool valid0 = false;
        bool valid1 = false;
        if constexpr (k_split) {
            const int is_up = wid >> 1;
            const int local_ch0 = col_tile * 32 + (wid & 1) * 16 + g;
            const int local_ch1 = local_ch0 + 8;
            valid0 = local_ch0 < inter;
            valid1 = local_ch1 < inter;
            local_r0 = is_up ? (inter + local_ch0) : local_ch0;
            local_r1 = is_up ? (inter + local_ch1) : local_ch1;
        } else {
            local_r0 = col_tile * 64 + wid * 16 + g;
            local_r1 = local_r0 + 8;
            valid0 = local_r0 < 2 * inter;
            valid1 = local_r1 < 2 * inter;
        }
        const std::size_t exp_base =
            static_cast<std::size_t>(e) * (2 * static_cast<std::size_t>(inter));
        const uint8_t* w0 = w + (exp_base + static_cast<std::size_t>(local_r0)) * row_cb;
        const uint8_t* s0 = ws + (exp_base + static_cast<std::size_t>(local_r0)) * row_sb;
        const uint8_t* w1 = w + (exp_base + static_cast<std::size_t>(local_r1)) * row_cb;
        const uint8_t* s1 = ws + (exp_base + static_cast<std::size_t>(local_r1)) * row_sb;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int stage = 0;
        if (hidden > 0) {
            load_nvfp4_res2_tile128_to_smem(x, s_tok, m_chunk, hidden, 0, smem.x[0]);
            __syncthreads();
        }
#pragma unroll 1
        for (int k_base = 0; k_base < hidden; k_base += 128) {
            uint32_t a_lo[4], a_hi[4];
            uint32_t sfa_lo, sfa_hi;
            load_nvfp4_w128_regs<E>(w0, s0, w1, s1, valid0, valid1, k_base, t, wpol, a_lo, a_hi,
                                    sfa_lo, sfa_hi);
            const int next_k = k_base + 128;
            const int next_stage = stage ^ 1;
            if (next_k < hidden) {
                load_nvfp4_res2_tile128_to_smem(x, s_tok, m_chunk, hidden, next_k,
                                                smem.x[next_stage]);
            }
            mma_nvfp4_res2_tile128(smem.x[stage], a_lo, a_hi, sfa_lo, sfa_hi, g, t, acc);
            if (next_k < hidden) __syncthreads();
            stage = next_stage;
        }
        if constexpr (k_split) __syncthreads();

        const float wfac = ld_ro_weight_f32(wfactor + e);
        const int t0 = 2 * t;
        const int t1 = t0 + 1;
        if constexpr (!k_split) {
            const float a0 = acc[0] * wfac;
            const float a1 = acc[1] * wfac;
            const float a2 = acc[2] * wfac;
            const float a3 = acc[3] * wfac;
            const float u0 = __shfl_xor_sync(0xFFFFFFFFu, a0, 4);
            const float u1 = __shfl_xor_sync(0xFFFFFFFFu, a1, 4);
            const float u2 = __shfl_xor_sync(0xFFFFFFFFu, a2, 4);
            const float u3 = __shfl_xor_sync(0xFFFFFFFFu, a3, 4);
            if ((g & 1) == 0) {
                const int ch0 = col_tile * 32 + wid * 8 + (g >> 1);
                const int ch1 = ch0 + 4;
                if (t0 < m_chunk) {
                    const std::size_t sb = static_cast<std::size_t>(s_slot[t0]) * inter;
                    if (ch0 < inter) {
                        store_bf16tc_swiglu<k_softcap>(sb + ch0, a0, u0, delta_gu, out,
                                                       swiglu_limit);
                    }
                    if (ch1 < inter) {
                        store_bf16tc_swiglu<k_softcap>(sb + ch1, a2, u2, delta_gu, out,
                                                       swiglu_limit);
                    }
                }
                if (t1 < m_chunk) {
                    const std::size_t sb = static_cast<std::size_t>(s_slot[t1]) * inter;
                    if (ch0 < inter) {
                        store_bf16tc_swiglu<k_softcap>(sb + ch0, a1, u1, delta_gu, out,
                                                       swiglu_limit);
                    }
                    if (ch1 < inter) {
                        store_bf16tc_swiglu<k_softcap>(sb + ch1, a3, u3, delta_gu, out,
                                                       swiglu_limit);
                    }
                }
            }
        } else {
            if (wid < 2) {
                const int gr0 = wid * 16 + g;
                const int gr1 = gr0 + 8;
                smem.gu[gr0][t0] = acc[0] * wfac;
                smem.gu[gr0][t1] = acc[1] * wfac;
                smem.gu[gr1][t0] = acc[2] * wfac;
                smem.gu[gr1][t1] = acc[3] * wfac;
            }
            __syncthreads();
            if (wid >= 2) {
                const int lr0 = (wid - 2) * 16 + g;
                const int lr1 = lr0 + 8;
                const int ch0 = col_tile * 32 + lr0;
                const int ch1 = col_tile * 32 + lr1;
                if (t0 < m_chunk) {
                    const std::size_t sb = static_cast<std::size_t>(s_slot[t0]) * inter;
                    if (ch0 < inter) {
                        store_bf16tc_swiglu<k_softcap>(sb + ch0, smem.gu[lr0][t0], acc[0] * wfac,
                                                       delta_gu, out, swiglu_limit);
                    }
                    if (ch1 < inter) {
                        store_bf16tc_swiglu<k_softcap>(sb + ch1, smem.gu[lr1][t0], acc[2] * wfac,
                                                       delta_gu, out, swiglu_limit);
                    }
                }
                if (t1 < m_chunk) {
                    const std::size_t sb = static_cast<std::size_t>(s_slot[t1]) * inter;
                    if (ch0 < inter) {
                        store_bf16tc_swiglu<k_softcap>(sb + ch0, smem.gu[lr0][t1], acc[1] * wfac,
                                                       delta_gu, out, swiglu_limit);
                    }
                    if (ch1 < inter) {
                        store_bf16tc_swiglu<k_softcap>(sb + ch1, smem.gu[lr1][t1], acc[3] * wfac,
                                                       delta_gu, out, swiglu_limit);
                    }
                }
            }
        }
        if (work + grid_x < total_work) __syncthreads();
    }
    pdl_trigger();
}

template <l2::Evict E>
__global__ void __launch_bounds__(128, 4)
moe_down_nvfp4_res2_120a_slots_persistent_kernel(const uint16_t* __restrict__ act,
                                                 const Nvfp4Worklist* __restrict__ wl,
                                                 const float* __restrict__ wts,
                                                 const uint8_t* __restrict__ w,
                                                 const uint8_t* __restrict__ ws,
                                                 const float* __restrict__ wfactor, int hidden,
                                                 int inter, float* __restrict__ slots_f32) {
    __shared__ Nvfp4Res2Tile smem_x[2];
    __shared__ int32_t s_slot[8];
    __shared__ float s_tw[8];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int grid_x = static_cast<int>(gridDim.x);
    const int n_row_tiles = (hidden + 63) >> 6;
    const std::size_t row_cb = static_cast<std::size_t>(inter >> 1);
    const std::size_t row_sb = static_cast<std::size_t>(inter >> 4);
    const uint64_t wpol = l2::policy<E>();

    pdl_wait();
    const int n_chunks = pdl_load_gpu_relaxed_i32(&wl->n_chunks);
    const int total_work = n_chunks * n_row_tiles;

#pragma unroll 1
    for (int work = static_cast<int>(blockIdx.x); work < total_work; work += grid_x) {
        const int ch = work / n_row_tiles;
        const int row_tile = work - ch * n_row_tiles;
        const int e = pdl_load_gpu_relaxed_i32(&wl->chunk_exp[ch]);
        const int start = pdl_load_gpu_relaxed_i32(&wl->chunk_start[ch]);
        const int m_chunk = pdl_load_gpu_relaxed_i32(&wl->chunk_cnt[ch]);

        if (tid < m_chunk) {
            const int sl = pdl_load_gpu_relaxed_i32(&wl->sorted_slot[start + tid]);
            s_slot[tid] = sl;
            s_tw[tid] = pdl_load_gpu_relaxed_f32(wts + sl);
        }
        __syncthreads();

        const int r0 = row_tile * 64 + wid * 16 + g;
        const int r1 = r0 + 8;
        const bool valid0 = r0 < hidden;
        const bool valid1 = r1 < hidden;
        const std::size_t exp_base = static_cast<std::size_t>(e) * static_cast<std::size_t>(hidden);
        const uint8_t* w0 = w + (exp_base + static_cast<std::size_t>(r0)) * row_cb;
        const uint8_t* s0 = ws + (exp_base + static_cast<std::size_t>(r0)) * row_sb;
        const uint8_t* w1 = w + (exp_base + static_cast<std::size_t>(r1)) * row_cb;
        const uint8_t* s1 = ws + (exp_base + static_cast<std::size_t>(r1)) * row_sb;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int stage = 0;
        if (inter > 0) {
            load_nvfp4_res2_tile128_to_smem(act, s_slot, m_chunk, inter, 0, smem_x[0]);
            __syncthreads();
        }
#pragma unroll 1
        for (int k_base = 0; k_base < inter; k_base += 128) {
            uint32_t a_lo[4], a_hi[4];
            uint32_t sfa_lo, sfa_hi;
            load_nvfp4_w128_regs<E>(w0, s0, w1, s1, valid0, valid1, k_base, t, wpol, a_lo, a_hi,
                                    sfa_lo, sfa_hi);
            const int next_k = k_base + 128;
            const int next_stage = stage ^ 1;
            if (next_k < inter) {
                load_nvfp4_res2_tile128_to_smem(act, s_slot, m_chunk, inter, next_k,
                                                smem_x[next_stage]);
            }
            mma_nvfp4_res2_tile128(smem_x[stage], a_lo, a_hi, sfa_lo, sfa_hi, g, t, acc);
            if (next_k < inter) __syncthreads();
            stage = next_stage;
        }

        const float wfac = ld_ro_weight_f32(wfactor + e);
        const int t0 = 2 * t;
        const int t1 = t0 + 1;
        if (t0 < m_chunk) {
            const std::size_t base = static_cast<std::size_t>(s_slot[t0]) * hidden;
            const float tw = s_tw[t0];
            if (valid0) slots_f32[base + r0] = __fmul_rn(tw, round_bf16(acc[0] * wfac));
            if (valid1) slots_f32[base + r1] = __fmul_rn(tw, round_bf16(acc[2] * wfac));
        }
        if (t1 < m_chunk) {
            const std::size_t base = static_cast<std::size_t>(s_slot[t1]) * hidden;
            const float tw = s_tw[t1];
            if (valid0) slots_f32[base + r0] = __fmul_rn(tw, round_bf16(acc[1] * wfac));
            if (valid1) slots_f32[base + r1] = __fmul_rn(tw, round_bf16(acc[3] * wfac));
        }
        if (work + grid_x < total_work) __syncthreads();
    }
    pdl_trigger();
}
#endif

template <class Epilogue>
__global__ void __launch_bounds__(128)
nvfp4_down_reduce_epilogue_kernel(const float* __restrict__ slots_f32,
                                  const int32_t* __restrict__ idx, int m, int hidden, int top_k,
                                  Epilogue epilogue) {
    const int tid = static_cast<int>(threadIdx.x);
    const int tile = static_cast<int>(blockIdx.x);
    const int mi = static_cast<int>(blockIdx.y) * k_max_m + (tid >> 4);
    const int r = tid & 15;
    const int ch = tile * 16 + r;

    pdl_wait();
    pdl_launch_dependents();
    if constexpr (Epilogue::k_is_conv) {
        __shared__ float sbuf[k_max_m][16];
        if (mi < m && ch < hidden) {
            float acc = 0.0f;
            const int slot_base = mi * top_k;
#pragma unroll 1
            for (int k = 0; k < top_k; ++k) {
                if (idx != nullptr && pdl_load_gpu_relaxed_i32(idx + slot_base + k) < 0) continue;
                acc = __fadd_rn(
                    acc, pdl_load_gpu_relaxed_f32(
                             slots_f32 + static_cast<std::size_t>(slot_base + k) * hidden + ch));
            }
            sbuf[tid >> 4][r] = round_bf16(acc);
        }
        __syncthreads();
        epilogue.apply(tile, m, hidden, sbuf);
    } else {
        if (mi < m && ch < hidden) {
            float acc = 0.0f;
            const int slot_base = mi * top_k;
#pragma unroll 1
            for (int k = 0; k < top_k; ++k) {
                if (idx != nullptr && pdl_load_gpu_relaxed_i32(idx + slot_base + k) < 0) continue;
                acc = __fadd_rn(
                    acc, pdl_load_gpu_relaxed_f32(
                             slots_f32 + static_cast<std::size_t>(slot_base + k) * hidden + ch));
            }
            epilogue(mi, ch, hidden, acc);
        }
    }
}

inline void launch_up_nvfp4_bf16tc_impl(const uint16_t* x, int m, const int32_t* idx,
                                        const Expert& expert, uint16_t* out,
                                        const Nvfp4Worklist* wl, const LaunchPolicy& policy,
                                        const Shape& shape, cudaStream_t stream,
                                        const float2* delta_gu) {
    const auto* w = static_cast<const uint8_t*>(expert.w13);
    const auto* ws = static_cast<const uint8_t*>(expert.w13_scale);
    const float* wf = expert.w13_factor;
    const bool split = expert.gate_up == GateUpLayout::split;
    // On Blackwell SM120a (188 SMs), decode_kernel saturates at m=1..2 but drops to ~56% HBM BW
    // at m=4..8 due to duplicate-slot CTAs and 8-channel tiles; persistent_kernel hits ~95% D2D!
    const int decode_max_m = policy.block_scaled_mma ? 2 : 1;
    if (m <= decode_max_m && shape.top_k <= 8) {
        const dim3 grid(static_cast<unsigned>((shape.inter + 7) >> 3),
                        static_cast<unsigned>(m * shape.top_k));
        for_bools(
            [&](auto split_c, auto soft_c, auto evict_c) {
                constexpr bool k_sp = std::decay_t<decltype(split_c)>::value;
                constexpr bool k_sc = std::decay_t<decltype(soft_c)>::value;
                constexpr l2::Evict k_ev =
                    std::decay_t<decltype(evict_c)>::value ? l2::Evict::first : l2::Evict::none;
                CUDA_CHECK(pdl_launch(
                    moe_up_nvfp4_bf16tc_decode_kernel<k_sp, k_sc, k_ev>, grid,
                    dim3(k_up_warps_bf16tc * 32), 0, stream, policy.pdl, x, idx, w, ws, wf, m,
                    shape.hidden, shape.inter, shape.top_k, out, delta_gu, shape.swiglu_limit));
            },
            split, shape.softcap_act, policy.l2_evict_first);
        return;
    }

    const int sms = policy.sms > 0 ? policy.sms : 82;
    const int n_col_tiles = (shape.inter + 31) >> 5;
    const int max_chunks = m * shape.top_k;
    const int grid_x = std::max(1, std::min(max_chunks * n_col_tiles, sms * 8));
    const bool smem_wl = (wl == nullptr);
#ifdef SEPPIA_NVFP4_RES2_SM120A
    if (nvfp4_res2_mma_enabled() && (shape.hidden % 128) == 0 && (shape.inter % 16) == 0) {
        for_bools(
            [&](auto split_c, auto soft_c, auto smem_c, auto evict_c) {
                constexpr bool k_sp = std::decay_t<decltype(split_c)>::value;
                constexpr bool k_sc = std::decay_t<decltype(soft_c)>::value;
                constexpr bool k_sm = std::decay_t<decltype(smem_c)>::value;
                constexpr l2::Evict k_ev =
                    std::decay_t<decltype(evict_c)>::value ? l2::Evict::first : l2::Evict::none;
                CUDA_CHECK(pdl_launch(
                    moe_up_nvfp4_res2_120a_persistent_kernel<k_sp, k_sc, k_sm, k_ev>, dim3(grid_x),
                    dim3(128), 0, stream, policy.pdl, x, idx, wl, w, ws, wf, m, shape.hidden,
                    shape.inter, shape.top_k, out, delta_gu, shape.swiglu_limit));
            },
            split, shape.softcap_act, smem_wl, policy.l2_evict_first);
        return;
    }
#endif
    for_bools(
        [&](auto split_c, auto soft_c, auto smem_c, auto evict_c) {
            constexpr bool k_sp = std::decay_t<decltype(split_c)>::value;
            constexpr bool k_sc = std::decay_t<decltype(soft_c)>::value;
            constexpr bool k_sm = std::decay_t<decltype(smem_c)>::value;
            constexpr l2::Evict k_ev =
                std::decay_t<decltype(evict_c)>::value ? l2::Evict::first : l2::Evict::none;
            CUDA_CHECK(pdl_launch(
                moe_up_nvfp4_bf16tc_persistent_kernel<k_sp, k_sc, k_sm, k_ev>, dim3(grid_x),
                dim3(128), 0, stream, policy.pdl, x, idx, wl, w, ws, wf, m, shape.hidden,
                shape.inter, shape.top_k, out, delta_gu, shape.swiglu_limit));
        },
        split, shape.softcap_act, smem_wl, policy.l2_evict_first);
}

template <class Epilogue>
inline void launch_down_nvfp4_bf16tc_combine_epilogue(const uint16_t* act, int m,
                                                      const int32_t* idx, const float* wts,
                                                      const Expert& expert,
                                                      const LaunchPolicy& policy,
                                                      const Shape& shape, cudaStream_t stream,
                                                      const Epilogue& epilogue) {
    const auto* w = static_cast<const uint8_t*>(expert.w2);
    const auto* sc = static_cast<const uint8_t*>(expert.w2_scale);
    const float* wf = expert.w2_factor;
    const dim3 grid(static_cast<unsigned>(down_tiles(shape.hidden)));
    const bool m1 = (m == 1);
    const bool par4 = (policy.cc >= 90 || policy.has_clusters);
    const bool single_k512 = (shape.inter == 512);
    for_bools(
        [&](auto m1_c, auto par4_c, auto k512_c, auto evict_c) {
            constexpr int k_max_m_t = std::decay_t<decltype(m1_c)>::value ? 1 : k_max_decode_m;
            constexpr int k_par = std::decay_t<decltype(par4_c)>::value ? 4 : 2;
            constexpr bool k_single = std::decay_t<decltype(k512_c)>::value;
            constexpr l2::Evict k_ev =
                std::decay_t<decltype(evict_c)>::value ? l2::Evict::first : l2::Evict::none;
            CUDA_CHECK(pdl_launch(
                moe_down_nvfp4_bf16tc_combine_kernel<k_max_m_t, k_par, k_single, k_ev, Epilogue>,
                grid, dim3(k_down_groups_bf16tc * k_par * 32), 0, stream, policy.pdl, act, idx, wts,
                w, sc, wf, m, shape.hidden, shape.inter, shape.top_k, epilogue));
        },
        m1, par4, single_k512, policy.l2_evict_first);
}

inline void launch_down_nvfp4_bf16tc_slots_persistent_impl(
    const uint16_t* act, int m, const Nvfp4Worklist* wl, const float* wts, const Expert& expert,
    float* slots_f32, const LaunchPolicy& policy, const Shape& shape, cudaStream_t stream) {
    const auto* w = static_cast<const uint8_t*>(expert.w2);
    const auto* sc = static_cast<const uint8_t*>(expert.w2_scale);
    const float* wf = expert.w2_factor;
    const int sms = policy.sms > 0 ? policy.sms : 82;
    const int n_row_tiles = (shape.hidden + 63) >> 6;
    const int max_chunks = m * shape.top_k;
    const int grid_x = std::max(1, std::min(max_chunks * n_row_tiles, sms * 8));
#ifdef SEPPIA_NVFP4_RES2_SM120A
    if (nvfp4_res2_mma_enabled() && (shape.inter % 128) == 0 && (shape.hidden % 16) == 0) {
        dispatch_evict(policy.l2_evict_first, [&](auto evict_c) {
            constexpr l2::Evict k_ev = std::decay_t<decltype(evict_c)>::value;
            CUDA_CHECK(pdl_launch(moe_down_nvfp4_res2_120a_slots_persistent_kernel<k_ev>,
                                  dim3(grid_x), dim3(128), 0, stream, policy.pdl, act, wl, wts, w,
                                  sc, wf, shape.hidden, shape.inter, slots_f32));
        });
        return;
    }
#endif
    dispatch_evict(policy.l2_evict_first, [&](auto evict_c) {
        constexpr l2::Evict k_ev = std::decay_t<decltype(evict_c)>::value;
        CUDA_CHECK(pdl_launch(moe_down_nvfp4_bf16tc_slots_persistent_kernel<k_ev>, dim3(grid_x),
                              dim3(128), 0, stream, policy.pdl, act, wl, wts, w, sc, wf,
                              shape.hidden, shape.inter, slots_f32));
    });
}

template <class Epilogue>
inline void launch_down_nvfp4_bf16tc_epilogue(const uint16_t* act, int m, const int32_t* idx,
                                              const float* wts, const Expert& expert,
                                              const Workspace& ws, const LaunchPolicy& policy,
                                              const Shape& shape, cudaStream_t stream,
                                              const Epilogue& epilogue) {
    if (m <= k_max_decode_m && shape.top_k <= 8) {
        launch_down_nvfp4_bf16tc_combine_epilogue(act, m, idx, wts, expert, policy, shape, stream,
                                                  epilogue);
        return;
    }
    const std::size_t need = nvfp4_down_slots_scratch_bytes(m, shape);
    SEPPIA_CHECK(ws.scratch != nullptr && ws.scratch_bytes >= need,
                 "moe::down_nvfp4_bf16tc: wide decode requires workspace scratch");
    auto* base = static_cast<uint8_t*>(ws.scratch);
    auto* wl = reinterpret_cast<Nvfp4Worklist*>(base);
    const std::size_t wl_off = math::align_up(k_nvfp4_wl_bytes, k_workspace_align_bytes);
    auto* slots_f32 = reinterpret_cast<float*>(base + wl_off);
    launch_nvfp4_build_worklist(idx, m, shape.top_k, wl, policy.pdl, stream);
    launch_down_nvfp4_bf16tc_slots_persistent_impl(act, m, wl, wts, expert, slots_f32, policy,
                                                   shape, stream);
    const int n_tiles = down_tiles(shape.hidden);
    const unsigned gy = static_cast<unsigned>(
        Epilogue::k_is_conv ? 1 : ((m + k_max_decode_m - 1) / k_max_decode_m));
    CUDA_CHECK(pdl_launch(nvfp4_down_reduce_epilogue_kernel<Epilogue>,
                          dim3(static_cast<unsigned>(n_tiles), gy), dim3(128), 0, stream,
                          policy.pdl, slots_f32, idx, m, shape.hidden, shape.top_k, epilogue));
}

inline void launch_down_nvfp4_bf16tc_slots_impl(const uint16_t* act, int m, const int32_t* idx,
                                                const Nvfp4Worklist* wl, const float* wts,
                                                const Expert& expert, float* slots_f32,
                                                const LaunchPolicy& policy, const Shape& shape,
                                                cudaStream_t stream) {
    if (m <= k_max_decode_m && shape.top_k <= 8) {
        launch_down_nvfp4_bf16tc_combine_epilogue(act, m, idx, wts, expert, policy, shape, stream,
                                                  nvfp4_epilogue::StoreSlotsF32{slots_f32});
        return;
    }
    SEPPIA_CHECK(wl != nullptr, "moe::down_nvfp4_bf16tc_slots: wide decode requires worklist");
    launch_down_nvfp4_bf16tc_slots_persistent_impl(act, m, wl, wts, expert, slots_f32, policy,
                                                   shape, stream);
}

inline void launch_down_nvfp4_bf16tc_default_impl(
    const uint16_t* act, int m, const int32_t* idx, const float* wts, const Expert& expert,
    const float* conv_w, float* conv_state, float* out_f32, float* conv_hist_f32,
    const uint8_t* tree_mask, const float* y_shared, const Workspace& ws,
    const LaunchPolicy& policy, const Shape& shape, cudaStream_t stream) {
    if (conv_w != nullptr) {
        const bool use_tree = (tree_mask != nullptr && m > 1);
        if (use_tree) {
            launch_down_nvfp4_bf16tc_epilogue(
                act, m, idx, wts, expert, ws, policy, shape, stream,
                nvfp4_epilogue::Conv4Residual<true>{conv_w, conv_state, out_f32, conv_hist_f32,
                                                    tree_mask});
        } else {
            launch_down_nvfp4_bf16tc_epilogue(
                act, m, idx, wts, expert, ws, policy, shape, stream,
                nvfp4_epilogue::Conv4Residual<false>{conv_w, conv_state, out_f32, conv_hist_f32,
                                                     nullptr});
        }
        return;
    }
    launch_down_nvfp4_bf16tc_epilogue(act, m, idx, wts, expert, ws, policy, shape, stream,
                                      nvfp4_epilogue::StoreF32{out_f32, y_shared});
}

inline void launch_down_nvfp4_bf16tc_hc_write_impl(const uint16_t* act, int m, const int32_t* idx,
                                                   const float* wts, const Expert& expert,
                                                   const HcWrite& hc, const Workspace& ws,
                                                   const LaunchPolicy& policy, const Shape& shape,
                                                   cudaStream_t stream) {
    if (hc.state_is_f32) {
        launch_down_nvfp4_bf16tc_epilogue(
            act, m, idx, wts, expert, ws, policy, shape, stream,
            nvfp4_epilogue::HcWrite<true>{hc.hc_state, hc.hc_inject, hc.y_shared, hc.shared_gate,
                                          hc.hc_count, hc.y_shared_is_f32, hc.shared_gate_is_f32});
    } else {
        launch_down_nvfp4_bf16tc_epilogue(
            act, m, idx, wts, expert, ws, policy, shape, stream,
            nvfp4_epilogue::HcWrite<false>{hc.hc_state, hc.hc_inject, hc.y_shared, hc.shared_gate,
                                           hc.hc_count, hc.y_shared_is_f32, hc.shared_gate_is_f32});
    }
}

}  // namespace SEPPIA_NVFP4_BF16TC_NS
using namespace SEPPIA_NVFP4_BF16TC_NS;

}  // namespace detail
}  // namespace seppia::kernels::moe

/* r4d_hca_mf.hip -- radmath Multi-Kernel Fusions for ERNIE-5.5 (HCA + DSA) on RDNA4 (gfx1201):
 *   - r4d_rad_hca_kv_norm_rope_store        (3-Op: RMSNorm(512) -> YaRN RoPE -> Paged KV Store BF16)
 *   - r4d_rad_hca_q_norm_rope               (2-Op: RMSNorm_P(512) -> Shared-Angle YaRN RoPE)
 *   - r4d_rad_hca_irope_vha_partial         (2-Op: Inverse YaRN RoPE -> VHA_Postmix_Partial; VALU M<64 | WMMA M>=64 TP2/TP4)
 *   - r4d_rad_vha_finish_had_quant_i8g      (2-Op: VHA_Postmix_Finish -> FWHT128_HadQuant_I8G; VALU M<64 | Ozaki-BF16x3 WMMA M>=64 TP2/TP4)
 *   - r4d_rad_vha_finish_gate_had_quant_i8g (3-Op: VHA_Postmix_Finish -> Sigmoid_Gate -> FWHT128_HadQuant_I8G; VALU M<64 | Ozaki-BF16x3 WMMA M>=64 TP2/TP4)
 */
#include "r4d_common.h"
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_plugin.h"
#include "rad_yarn.h"
#include "r4d_emit.h"
#include "r4d_fwht.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

static inline bool is_bf16(const RadTensor* t) { return t && t->dtype == (uint32_t)RAD_BF16; }
static inline bool is_f32(const RadTensor* t)  { return t && t->dtype == (uint32_t)RAD_F32; }
static inline bool is_i32(const RadTensor* t)  { return t && t->dtype == (uint32_t)RAD_I32; }

static bool parse_head_mat_bf16(const RadTensor* t, long rows, long heads, long dim,
                                long* rs, long* hs) {
    if (!is_bf16(t) || t->shape[0] < rows) return false;
    if (t->rank == 3) {
        if (t->shape[1] != heads || t->shape[2] != dim) return false;
        if (t->stride[2] != 1 || t->stride[1] < dim || t->stride[0] < heads * t->stride[1])
            return false;
        *rs = (long)t->stride[0];
        *hs = (long)t->stride[1];
        return true;
    }
    if (t->rank == 2) {
        if (t->shape[1] != heads * dim) return false;
        if (t->stride[1] != 1 || t->stride[0] < heads * dim) return false;
        *rs = (long)t->stride[0];
        *hs = dim;
        return true;
    }
    return false;
}

static bool parse_head_mat_f32(const RadTensor* t, long rows, long heads, long dim,
                               long* rs, long* hs) {
    if (!is_f32(t) || t->shape[0] < rows) return false;
    if (t->rank == 3) {
        if (t->shape[1] != heads || t->shape[2] != dim) return false;
        if (t->stride[2] != 1 || t->stride[1] < dim || t->stride[0] < heads * t->stride[1])
            return false;
        *rs = (long)t->stride[0];
        *hs = (long)t->stride[1];
        return true;
    }
    if (t->rank == 2) {
        if (t->shape[1] != heads * dim) return false;
        if (t->stride[1] != 1 || t->stride[0] < heads * dim) return false;
        *rs = (long)t->stride[0];
        *hs = dim;
        return true;
    }
    return false;
}

static bool parse_inner_contig_bf16(const RadTensor* t, long min_rows, long width, long* ps) {
    if (!is_bf16(t) || t->rank < 2 || t->shape[0] < min_rows) return false;
    long long prod = 1;
    long long expected = 1;
    for (int d = (int)t->rank - 1; d >= 1; --d) {
        if (t->shape[d] <= 0 || t->stride[d] != expected) return false;
        prod *= t->shape[d];
        expected *= t->shape[d];
    }
    if (prod != width || t->stride[0] < width) return false;
    *ps = (long)t->stride[0];
    return true;
}

typedef short radmath_v8s __attribute__((ext_vector_type(8)));
typedef float radmath_v8f __attribute__((ext_vector_type(8)));

__device__ __forceinline__ void radmath_ozaki_bf16x3_pair(
    float va, float vb, unsigned& p0, unsigned& p1, unsigned& p2) {
    const uint16_t a0 = f32_to_bf16(va);
    const float fa0 = bf16_to_f32(a0);
    const float ra1 = __builtin_isfinite(fa0) ? (va - fa0) : 0.0f;
    const uint16_t a1 = f32_to_bf16(ra1);
    const float ra2 = ra1 - bf16_to_f32(a1);
    const uint16_t a2 = f32_to_bf16(ra2);

    const uint16_t b0 = f32_to_bf16(vb);
    const float fb0 = bf16_to_f32(b0);
    const float rb1 = __builtin_isfinite(fb0) ? (vb - fb0) : 0.0f;
    const uint16_t b1 = f32_to_bf16(rb1);
    const float rb2 = rb1 - bf16_to_f32(b1);
    const uint16_t b2 = f32_to_bf16(rb2);

    p0 = (unsigned)a0 | ((unsigned)b0 << 16);
    p1 = (unsigned)a1 | ((unsigned)b1 << 16);
    p2 = (unsigned)a2 | ((unsigned)b2 << 16);
}

/* 1. 3-Stage Fused KV Norm + YaRN RoPE + Paged KV Store BF16 */
template <bool WF32, class CH = R4dUnchained>
__global__ __launch_bounds__(256) void radmath_hca_kv_norm_rope_store_kernel(
    const uint16_t* __restrict__ kv_tmp,
    const void* __restrict__ w_norm,
    const int32_t* __restrict__ pos,
    const int32_t* __restrict__ slot_mapping,
    uint16_t* __restrict__ kv_cache,
    uint32_t M,
    uint32_t kv_ld,
    long pos_stride,
    uint32_t block_size,
    uint32_t n_blocks,
    float eps,
    float theta,
    float rscale,
    RadYarn yarn) {
    if constexpr (CH::on) r4d_chain_wait();
    __shared__ float s_red[8];
    __shared__ uint16_t s_row[512];

    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    if (m < M) {
        const uint16_t* __restrict__ xr = kv_tmp + (size_t)m * kv_ld;
        const float x0 = bf16_to_f32(xr[tid]);
        const float x1 = bf16_to_f32(xr[tid + 256u]);
        float ss = x0 * x0 + x1 * x1;
        ss = r4d_wave_sum(ss);
        if (lane == 0u) s_red[wave] = ss;
        __syncthreads();

        float total_ss = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < 8u; ++w) total_ss += s_red[w];
        const float inv_rms = rsqrtf(total_ss / 512.0f + eps);

        const float g0 = WF32 ? ((const float*)w_norm)[tid] : bf16_to_f32(((const uint16_t*)w_norm)[tid]);
        const float g1 = WF32 ? ((const float*)w_norm)[tid + 256u] : bf16_to_f32(((const uint16_t*)w_norm)[tid + 256u]);
        s_row[tid]        = f32_to_bf16(x0 * inv_rms * g0);
        s_row[tid + 256u] = f32_to_bf16(x1 * inv_rms * g1);
        __syncthreads();

        if (tid < 32u) {
            const float div = rscale != 0.0f ? rscale : 1.0f;
            const float p0 = (float)pos[(long)m * pos_stride] / div;
            float inv = 1.0f / powf(theta, (float)(2u * tid) / 64.0f);
            inv = yarn.frequency(inv, (int)tid);
            float sn, cs;
            sincosf(p0 * inv, &sn, &cs);
            if (yarn.factor != 0.0f) { cs *= yarn.magnitude; sn *= yarn.magnitude; }
            const uint32_t idx0 = 448u + 2u * tid;
            const float r0 = bf16_to_f32(s_row[idx0]);
            const float r1 = bf16_to_f32(s_row[idx0 + 1u]);
            s_row[idx0]      = f32_to_bf16(r0 * cs - r1 * sn);
            s_row[idx0 + 1u] = f32_to_bf16(r0 * sn + r1 * cs);
        }
        __syncthreads();

        const int32_t s = slot_mapping[m];
        if (s >= 0 && (uint32_t)s / block_size < n_blocks) {
            const uint32_t blk = (uint32_t)s / block_size;
            const uint32_t off = (uint32_t)s % block_size;
            uint16_t* __restrict__ dst = kv_cache + ((size_t)blk * block_size + (size_t)off) * 512u;
            dst[tid]        = s_row[tid];
            dst[256u + tid] = s_row[256u + tid];
        }
    }
    if constexpr (CH::on) r4d_chain_done();
}

/* 2. 2-Stage Fused Query RMSNorm_P + Shared-Angle YaRN RoPE */
template <int HEADS_PER_CTA = 4, class CH = R4dUnchained>
__global__ __launch_bounds__(256) void radmath_hca_q_norm_rope_kernel(
    const uint16_t* __restrict__ q_raw,
    const int32_t* __restrict__ pos,
    uint16_t* __restrict__ q_out,
    uint32_t M,
    uint32_t n_heads,
    uint32_t q_raw_rs,
    uint32_t q_out_rs,
    long pos_stride,
    float eps,
    float theta,
    float rscale,
    RadYarn yarn) {
    if constexpr (CH::on) r4d_chain_wait();
    __shared__ float s_red[8];
    __shared__ float s_cs[2][32];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t m    = blockIdx.y;
    const uint32_t h0   = blockIdx.x * HEADS_PER_CTA;

    if (m < M) {
        if (tid < 32u) {
            const float div = rscale != 0.0f ? rscale : 1.0f;
            const float p0  = (float)pos[(long)m * pos_stride] / div;
            float inv = 1.0f / powf(theta, (float)(2u * tid) / 64.0f);
            inv = yarn.frequency(inv, (int)tid);
            float sn, cs;
            sincosf(p0 * inv, &sn, &cs);
            if (yarn.factor != 0.0f) { cs *= yarn.magnitude; sn *= yarn.magnitude; }
            s_cs[0][tid] = cs;
            s_cs[1][tid] = sn;
        }
        __syncthreads();

        for (uint32_t lh = 0; lh < HEADS_PER_CTA; ++lh) {
            const uint32_t h = h0 + lh;
            if (h >= n_heads) break;
            const uint16_t* __restrict__ xr = q_raw + (size_t)m * q_raw_rs + (size_t)h * 512u;
            uint16_t* __restrict__ yr       = q_out + (size_t)m * q_out_rs + (size_t)h * 512u;

            const float v0 = bf16_to_f32(xr[tid]);
            const float v1 = bf16_to_f32(xr[tid + 256u]);
            float ss = v0 * v0 + v1 * v1;
            ss = r4d_wave_sum(ss);
            if (lane == 0u) s_red[wave] = ss;
            __syncthreads();

            float tot = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < 8u; ++w) tot += s_red[w];
            const float inv_rms = rsqrtf(tot / 512.0f + eps);

            yr[tid] = f32_to_bf16(v0 * inv_rms);
            if (tid < 192u) yr[tid + 256u] = f32_to_bf16(v1 * inv_rms);
            if (tid < 32u) {
                const uint32_t c0 = 448u + 2u * tid;
                const uint16_t b0 = f32_to_bf16(bf16_to_f32(xr[c0]) * inv_rms);
                const uint16_t b1 = f32_to_bf16(bf16_to_f32(xr[c0 + 1u]) * inv_rms);
                const float x0 = bf16_to_f32(b0), x1 = bf16_to_f32(b1);
                const float cs = s_cs[0][tid], sn = s_cs[1][tid];
                yr[c0]      = f32_to_bf16(x0 * cs - x1 * sn);
                yr[c0 + 1u] = f32_to_bf16(x0 * sn + x1 * cs);
            }
            if (lh + 1u < HEADS_PER_CTA) __syncthreads();
        }
    }
    if constexpr (CH::on) r4d_chain_done();
}

/* 3. 2-Stage Fused Inverse YaRN RoPE + VHA_Postmix_Partial (Decode VALU M<64 + Prefill WMMA M>=64 TP2/TP4) */
template <int HEADS, int RANK, class CH = R4dUnchained>
__global__ __launch_bounds__(256) void radmath_hca_irope_vha_partial_kernel(
    uint16_t* __restrict__ x,
    const int32_t* __restrict__ pos,
    const uint16_t* __restrict__ u,
    float* __restrict__ part,
    int M,
    int rows_per_block,
    int hd,
    long x_rs,
    long x_hs,
    long pos_stride,
    long u_rs,
    long u_ds,
    long p_rs,
    long p_hs,
    float theta,
    float rscale,
    RadYarn yarn) {
    if constexpr (CH::on) r4d_chain_wait();
    constexpr int kTile = 16;
    constexpr int kStride = 17;
    __shared__ float sm_x[HEADS * kStride];
    __shared__ float sm_u[HEADS * kStride];
    __shared__ float s_cs[2][8];

    const int m0   = (int)blockIdx.y * rows_per_block;
    const int col0 = (int)blockIdx.x * kTile;
    const int tid  = (int)threadIdx.x;

    for (int idx = tid; idx < HEADS * RANK; idx += 256) {
        const int h = idx / RANK, k = idx % RANK;
        sm_u[h * kStride + k] = bf16_to_f32(u[(long)h * u_rs + (long)k * u_ds]);
    }

    const int m_end = min(M, m0 + rows_per_block);
    for (int m = m0; m < m_end; ++m) {
        if (col0 >= 448 && col0 < 512) {
            if (tid < 8) {
                const int pair_i = ((col0 - 448) >> 1) + tid;
                const float div = rscale != 0.0f ? rscale : 1.0f;
                const float p0  = (float)pos[(long)m * pos_stride] / div;
                float inv = 1.0f / powf(theta, (float)(2 * pair_i) / 64.0f);
                inv = yarn.frequency(inv, pair_i);
                float sn, cs;
                sincosf(p0 * inv, &sn, &cs);
                if (yarn.factor != 0.0f) { cs *= yarn.magnitude; sn *= yarn.magnitude; }
                sn = -sn;
                s_cs[0][tid] = cs;
                s_cs[1][tid] = sn;
            }
            __syncthreads();
            if (tid < HEADS * 8) {
                const int j = tid >> 3, p = tid & 7;
                const int d0 = col0 + 2 * p;
                uint16_t* __restrict__ xp = x + (long)m * x_rs + (long)j * x_hs + d0;
                const float x0 = bf16_to_f32(xp[0]), x1 = bf16_to_f32(xp[1]);
                const float cs = s_cs[0][p], sn = s_cs[1][p];
                const uint16_t r0 = f32_to_bf16(x0 * cs - x1 * sn);
                const uint16_t r1 = f32_to_bf16(x0 * sn + x1 * cs);
                xp[0] = r0;
                xp[1] = r1;
                sm_x[j * kStride + 2 * p]     = bf16_to_f32(r0);
                sm_x[j * kStride + 2 * p + 1] = bf16_to_f32(r1);
            }
        } else {
            for (int idx = tid; idx < HEADS * kTile; idx += 256) {
                const int j = idx / kTile, c = idx % kTile, d = col0 + c;
                sm_x[j * kStride + c] = d < hd ? bf16_to_f32(x[(long)m * x_rs + (long)j * x_hs + d]) : 0.0f;
            }
        }
        __syncthreads();

        if (tid < RANK * kTile) {
            const int k = tid / kTile, c = tid % kTile, d = col0 + c;
            if (d < hd) {
                float acc = 0.0f;
#pragma unroll
                for (int j = 0; j < HEADS; ++j)
                    acc += sm_x[j * kStride + c] * sm_u[j * kStride + k];
                part[(long)m * p_rs + (long)k * p_hs + d] = acc;
            }
        }
        if (m + 1 < m_end) __syncthreads();
    }
    if constexpr (CH::on) r4d_chain_done();
}

template <int H>
__global__ __launch_bounds__(128) void radmath_hca_irope_vha_partial_wmma_kernel(
    uint16_t* __restrict__ x,
    const int32_t* __restrict__ pos,
    const uint16_t* __restrict__ u,
    float* __restrict__ part,
    int M,
    long x_rs,
    long x_hs,
    long pos_stride,
    long u_rs,
    long u_ds,
    long p_rs,
    long p_hs,
    float theta,
    float rscale,
    RadYarn yarn) {
    static_assert(H == 16 || H == 32, "H must be 16 (TP=4) or 32 (TP=2)");
    constexpr int kHG = H / 16;
    constexpr int kWRows = 16;
    constexpr int kWCols = 64;
    constexpr int kPitch = 40;

    __shared__ __align__(16) uint16_t s_ut[16 * kPitch];
    __shared__ __align__(16) uint16_t s_xt[kWCols * kPitch];
    __shared__ float s_cs_c[kWRows][32];
    __shared__ float s_cs_s[kWRows][32];

    const int m0   = (int)blockIdx.y * kWRows;
    const int col0 = (int)blockIdx.x * kWCols;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int n    = lane & 15, hh = lane >> 4;
    const int m_end  = min(M, m0 + kWRows);
    const int n_rows = m_end - m0;

    for (int idx = tid; idx < H * 16; idx += 128) {
        const int j = idx >> 4, k = idx & 15;
        s_ut[k * kPitch + j] = u[(long)j * u_rs + (long)k * u_ds];
    }
    if (col0 == 448 && n_rows > 0) {
        const int pair_i = lane;
        const int r_init = wave;
        const float div = rscale != 0.0f ? rscale : 1.0f;
        float inv = 1.0f / powf(theta, (float)(2 * pair_i) / 64.0f);
        inv = yarn.frequency(inv, pair_i);
        for (int r = r_init; r < n_rows; r += 4) {
            const float p0 = (float)pos[(long)(m0 + r) * pos_stride] / div;
            float sn = 0.0f, cs = 0.0f;
            sincosf(p0 * inv, &sn, &cs);
            if (yarn.factor != 0.0f) { cs *= yarn.magnitude; sn *= yarn.magnitude; }
            s_cs_c[r][pair_i] = cs;
            s_cs_s[r][pair_i] = -sn;
        }
    }
    __syncthreads();

    radmath_v8s uf[kHG];
#pragma unroll
    for (int kc = 0; kc < kHG; ++kc)
        uf[kc] = __builtin_bit_cast(
            radmath_v8s, *(const uint4*)(s_ut + n * kPitch + kc * 16 + 8 * hh));

    uint4 pa = make_uint4(0, 0, 0, 0), pb = make_uint4(0, 0, 0, 0);
    auto fetch = [&](int m) __attribute__((always_inline)) {
        if (tid < 4 * H) {
            const int q = tid & 7, jp = tid >> 3;
            uint16_t* xp = x + (long)m * x_rs + (long)(2 * jp) * x_hs + col0 + 8 * q;
            pa = *(const uint4*)xp;
            pb = *(const uint4*)(xp + x_hs);
            if (col0 == 448) {
                const int r_loc = m - m0;
                unsigned a4[4] = {pa.x, pa.y, pa.z, pa.w};
                unsigned b4[4] = {pb.x, pb.y, pb.z, pb.w};
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const float cs = s_cs_c[r_loc][4 * q + w];
                    const float sn = s_cs_s[r_loc][4 * q + w];
                    {
                        const float x0 = bf16_to_f32((uint16_t)(a4[w] & 0xffffu));
                        const float x1 = bf16_to_f32((uint16_t)(a4[w] >> 16));
                        a4[w] = (unsigned)f32_to_bf16(x0 * cs - x1 * sn) |
                                ((unsigned)f32_to_bf16(x0 * sn + x1 * cs) << 16);
                    }
                    {
                        const float x0 = bf16_to_f32((uint16_t)(b4[w] & 0xffffu));
                        const float x1 = bf16_to_f32((uint16_t)(b4[w] >> 16));
                        b4[w] = (unsigned)f32_to_bf16(x0 * cs - x1 * sn) |
                                ((unsigned)f32_to_bf16(x0 * sn + x1 * cs) << 16);
                    }
                }
                pa = make_uint4(a4[0], a4[1], a4[2], a4[3]);
                pb = make_uint4(b4[0], b4[1], b4[2], b4[3]);
                *(uint4*)xp = pa;
                *(uint4*)(xp + x_hs) = pb;
            }
        }
    };

    if (m0 < m_end) fetch(m0);
    for (int m = m0; m < m_end; ++m) {
        __syncthreads();
        if (tid < 4 * H) {
            const int q = tid & 7, jp = tid >> 3;
            const unsigned a4[4] = {pa.x, pa.y, pa.z, pa.w};
            const unsigned b4[4] = {pb.x, pb.y, pb.z, pb.w};
            unsigned* col = (unsigned*)s_xt + (8 * q) * (kPitch / 2) + jp;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                col[(2 * w) * (kPitch / 2)]     = (a4[w] & 0xffffu) | (b4[w] << 16);
                col[(2 * w + 1) * (kPitch / 2)] = (a4[w] >> 16) | (b4[w] & 0xffff0000u);
            }
        }
        __syncthreads();
        if (m + 1 < m_end) fetch(m + 1);

        radmath_v8s xf[kHG];
#pragma unroll
        for (int kc = 0; kc < kHG; ++kc)
            xf[kc] = __builtin_bit_cast(
                radmath_v8s, *(const uint4*)(s_xt + (wave * 16 + n) * kPitch + kc * 16 + 8 * hh));
        radmath_v8f acc;
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
#pragma unroll
        for (int kc = 0; kc < kHG; ++kc)
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xf[kc], uf[kc], acc);

        float* pp = part + (long)m * p_rs + (long)n * p_hs + col0 + wave * 16 + 8 * hh;
        *(float4*)pp       = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *(float4*)(pp + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
}

/* 4 & 5. 2-Stage (HCA) & 3-Stage (DSA Gated) VHA_Finish + FWHT128_HadQuant_I8G (Decode VALU M<64 + Ozaki-BF16x3 WMMA M>=64 TP2/TP4) */
template <int RANK, bool GATED, class CH = R4dUnchained>
__global__ __launch_bounds__(256) void radmath_vha_finish_opt_gate_had_quant_i8g_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ v,
    const float* __restrict__ part,
    const uint16_t* __restrict__ gate,
    long g_rs,
    uint8_t* __restrict__ q,
    float* __restrict__ s,
    int M,
    int heads,
    int hd,
    long x_rs,
    long x_hs,
    long v_rs,
    long v_ds,
    long p_rs,
    long p_hs,
    uint32_t q_ld,
    uint32_t s_ld) {
    if constexpr (CH::on) r4d_chain_wait();
    __shared__ float sm_p[RANK][257];
    __shared__ float sm_v[8][RANK + 1];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const int n_col_blocks = hd / 256;
    const int blk_x = (int)blockIdx.x;
    const int hg = blk_x / n_col_blocks;
    const int c256 = (blk_x % n_col_blocks) * 256;
    const int m = (int)blockIdx.y;
    const int head0 = hg * 8;
    const int head = head0 + (int)wave;

    if (m < M) {
        for (int idx = (int)tid; idx < 8 * RANK; idx += 256) {
            const int lh = idx / RANK, k = idx % RANK;
            sm_v[lh][k] = (head0 + lh < heads)
                ? bf16_to_f32(v[(long)(head0 + lh) * v_rs + (long)k * v_ds])
                : 0.0f;
        }
#pragma unroll
        for (int k = 0; k < RANK; ++k)
            sm_p[k][tid] = part[(long)m * p_rs + (long)k * p_hs + c256 + (int)tid];
        __syncthreads();

        if (head < heads) {
            float fv[2][4];
            float amax = 0.0f;
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int c_off = sub * 128 + (int)lane * 4;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = c_off + j;
                    const int d = c256 + c;
                    float acc = bf16_to_f32(x[(long)m * x_rs + (long)head * x_hs + d]);
#pragma unroll
                    for (int k = 0; k < RANK; ++k) acc += sm_v[wave][k] * sm_p[k][c];
                    uint16_t h = f32_to_bf16(acc);
                    if constexpr (GATED) {
                        const float gv = bf16_to_f32(gate[(long)m * g_rs + (long)head * hd + d]);
                        const uint16_t ab = f32_to_bf16(1.0f / (1.0f + expf(-gv)));
                        h = f32_to_bf16(bf16_to_f32(ab) * bf16_to_f32(h));
                    }
                    fv[sub][j] = bf16_to_f32(h);
                }
                r4d_fwht_wave<128>(fv[sub], (int)lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(fv[sub][j]));
            }

            amax = r4d_wave_max(amax);
            const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
            const uint32_t kb = (uint32_t)((head * hd + c256) / 256);
            if (lane == 0u) s[(size_t)m * s_ld + kb] = sc;
            const float inv = 1.0f / sc;

            uint8_t* __restrict__ qr = q + (size_t)m * q_ld + (size_t)head * hd + c256;
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                uint32_t packed = 0u;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int qi = (int)rintf(fminf(fmaxf(fv[sub][j] * inv, -127.0f), 127.0f));
                    packed |= ((uint32_t)qi & 0xFFu) << (8 * j);
                }
                *(uint32_t*)(qr + sub * 128 + lane * 4u) = packed;
            }
        }
    }
    if constexpr (CH::on) r4d_chain_done();
}

template <int H, bool GATED>
__global__ __launch_bounds__(128) void radmath_vha_finish_opt_gate_had_quant_i8g_wmma_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ v,
    const float* __restrict__ part,
    const uint16_t* __restrict__ gate,
    long g_rs,
    uint8_t* __restrict__ q,
    float* __restrict__ s,
    int M,
    int rows_per_block,
    int hd,
    long x_rs,
    long x_hs,
    long v_rs,
    long v_ds,
    long p_rs,
    long p_hs,
    uint32_t q_ld,
    uint32_t s_ld) {
    static_assert(H == 16 || H == 32, "H must be 16 (TP=4) or 32 (TP=2)");
    constexpr int kHG = H / 16;
    constexpr int kVPitch = 24;
    constexpr int kOutPitch = 264;

    __shared__ __align__(16) uint16_t s_pt[3][64 * kVPitch];
    __shared__ __align__(16) uint16_t s_out[H * kOutPitch];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int n    = lane & 15;
    const int hh   = lane >> 4;
    const int c256 = (int)blockIdx.x * 256;
    const int m0   = (int)blockIdx.y * rows_per_block;

    for (int idx = tid; idx < H * 16; idx += 128) {
        const int h = idx >> 4, k = idx & 15;
        s_pt[0][h * kVPitch + k] = v[(long)h * v_rs + (long)k * v_ds];
    }
    __syncthreads();

    radmath_v8s vf[kHG];
#pragma unroll
    for (int ic = 0; ic < kHG; ++ic)
        vf[ic] = __builtin_bit_cast(
            radmath_v8s, *(const uint4*)(s_pt[0] + (ic * 16 + n) * kVPitch + 8 * hh));

    const int m_end = min(M, m0 + rows_per_block);
    const int q4 = tid & 15;
    const int kp = tid >> 4;
    for (int m = m0; m < m_end; ++m) {
        for (int c64 = 0; c64 < 256; c64 += 64) {
            __syncthreads();
            const float* pa_ptr = part + (long)m * p_rs + (long)(2 * kp) * p_hs + c256 + c64 + 4 * q4;
            const float4 fa = *(const float4*)pa_ptr;
            const float4 fb = *(const float4*)(pa_ptr + p_hs);
            const float va[4] = {fa.x, fa.y, fa.z, fa.w};
            const float vb[4] = {fb.x, fb.y, fb.z, fb.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                unsigned u0, u1, u2;
                radmath_ozaki_bf16x3_pair(va[e], vb[e], u0, u1, u2);
                const int row_off = (4 * q4 + e) * (kVPitch / 2) + kp;
                ((unsigned*)s_pt[0])[row_off] = u0;
                ((unsigned*)s_pt[1])[row_off] = u1;
                ((unsigned*)s_pt[2])[row_off] = u2;
            }
            __syncthreads();

            const int r_pt = wave * 16 + n;
            const radmath_v8s pf0 = __builtin_bit_cast(radmath_v8s, *(const uint4*)(s_pt[0] + r_pt * kVPitch + 8 * hh));
            const radmath_v8s pf1 = __builtin_bit_cast(radmath_v8s, *(const uint4*)(s_pt[1] + r_pt * kVPitch + 8 * hh));
            const radmath_v8s pf2 = __builtin_bit_cast(radmath_v8s, *(const uint4*)(s_pt[2] + r_pt * kVPitch + 8 * hh));

#pragma unroll
            for (int ic = 0; ic < kHG; ++ic) {
                radmath_v8f acc;
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(pf2, vf[ic], acc);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(pf1, vf[ic], acc);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(pf0, vf[ic], acc);

                const int head_i = ic * 16 + n;
                const int col_l  = c64 + wave * 16 + 8 * hh;
                const uint4 xv   = *(const uint4*)(x + (long)m * x_rs + (long)head_i * x_hs + c256 + col_l);
                const unsigned xw[4] = {xv.x, xv.y, xv.z, xv.w};
                uint16_t hb[8];
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    hb[2 * w]     = f32_to_bf16(acc[2 * w]     + bf16_to_f32((uint16_t)(xw[w] & 0xffffu)));
                    hb[2 * w + 1] = f32_to_bf16(acc[2 * w + 1] + bf16_to_f32((uint16_t)(xw[w] >> 16)));
                }
                if constexpr (GATED) {
                    const uint4 gv = *(const uint4*)(gate + (long)m * g_rs + (long)head_i * hd + c256 + col_l);
                    const unsigned gw[4] = {gv.x, gv.y, gv.z, gv.w};
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const float g0 = bf16_to_f32((uint16_t)(gw[w] & 0xffffu));
                        const float g1 = bf16_to_f32((uint16_t)(gw[w] >> 16));
                        const uint16_t ab0 = f32_to_bf16(1.0f / (1.0f + expf(-g0)));
                        const uint16_t ab1 = f32_to_bf16(1.0f / (1.0f + expf(-g1)));
                        hb[2 * w]     = f32_to_bf16(bf16_to_f32(ab0) * bf16_to_f32(hb[2 * w]));
                        hb[2 * w + 1] = f32_to_bf16(bf16_to_f32(ab1) * bf16_to_f32(hb[2 * w + 1]));
                    }
                }
                *(uint4*)(s_out + head_i * kOutPitch + col_l) = make_uint4(
                    (unsigned)hb[0] | ((unsigned)hb[1] << 16),
                    (unsigned)hb[2] | ((unsigned)hb[3] << 16),
                    (unsigned)hb[4] | ((unsigned)hb[5] << 16),
                    (unsigned)hb[6] | ((unsigned)hb[7] << 16));
            }
        }
        __syncthreads();

        for (int h = wave; h < H; h += 4) {
            const uint16_t* row_out = s_out + h * kOutPitch;
            float fv[2][4];
            float amax = 0.0f;
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const uint2 u2 = *(const uint2*)(row_out + sub * 128 + lane * 4);
                fv[sub][0] = bf16_to_f32((uint16_t)(u2.x & 0xffffu));
                fv[sub][1] = bf16_to_f32((uint16_t)(u2.x >> 16));
                fv[sub][2] = bf16_to_f32((uint16_t)(u2.y & 0xffffu));
                fv[sub][3] = bf16_to_f32((uint16_t)(u2.y >> 16));
                r4d_fwht_wave<128>(fv[sub], lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(fv[sub][j]));
            }
            amax = r4d_wave_max(amax);
            const float sc_v = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
            const uint32_t kb = (uint32_t)((h * hd + c256) / 256);
            if (lane == 0) s[(size_t)m * s_ld + kb] = sc_v;
            const float inv = 1.0f / sc_v;
            uint8_t* __restrict__ qr = q + (size_t)m * q_ld + (size_t)h * hd + c256;
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                uint32_t packed = 0u;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int qi = (int)rintf(fminf(fmaxf(fv[sub][j] * inv, -127.0f), 127.0f));
                    packed |= ((uint32_t)qi & 0xFFu) << (8 * j);
                }
                *(uint32_t*)(qr + sub * 128 + lane * 4) = packed;
            }
        }
    }
}

} // namespace

extern "C" int r4d_rad_hca_kv_norm_rope_store(const RadArgs* a, RadStream s) {
    const RadTensor* kv_tmp = r4d_opt(a, 0);
    const RadTensor* w_norm = r4d_opt(a, 1);
    const RadTensor* pos    = r4d_opt(a, 2);
    const RadTensor* sm     = r4d_opt(a, 3);
    const RadTensor* kv     = r4d_opt(a, 4);
    if (!kv_tmp || !w_norm || !pos || !sm || !kv) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(kv_tmp) || !is_bf16(kv) || !is_i32(sm) || !is_i32(pos) ||
        (!is_f32(w_norm) && !is_bf16(w_norm)))
        return R4D_NO(RAD_E_DTYPE);
    const long n  = (long)r4d_geti_or(a, "n", 512);
    const long bs = (long)r4d_geti_or(a, "block_size", 16);
    const long M  = (long)r4d_numel(sm);
    long kv_ld = 0;
    if (n != 512 || bs < 1 || M < 1 || M > 65535) return R4D_NO(RAD_E_UNSUPPORTED);
    if (!parse_inner_contig_bf16(kv_tmp, M, 512, &kv_ld)) return R4D_NO(RAD_E_SHAPE);
    if ((long)r4d_numel(w_norm) < 512 || !r4d_contig(w_norm) || !r4d_contig(sm) || !r4d_contig(kv))
        return R4D_NO(RAD_E_STRIDE);
    if (kv->rank != 4 || kv->shape[1] != 1 || kv->shape[2] != bs || kv->shape[3] != 512)
        return R4D_NO(RAD_E_SHAPE);
    const long Mp = pos->rank >= 2 ? (long)pos->shape[1] : (long)r4d_numel(pos);
    if (Mp < M) return R4D_NO(RAD_E_SHAPE);
    const long pos_s   = pos->rank >= 2 ? (long)pos->stride[1] : (long)pos->stride[0];
    const float eps    = (float)r4d_getf(a, "eps", 1e-6);
    const float theta  = (float)r4d_getf(a, "theta", 160000.0);
    const float rscale = (float)r4d_getf(a, "scale", 1.0);
    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn)) return R4D_NO(RAD_E_INVAL);
    const bool wf32    = is_f32(w_norm);
    const bool chain   = r4d_geti_or(a, "chain", 0) != 0 && M <= 64;
    if (wf32) {
        return chain
            ? R4D_EMIT(s, (radmath_hca_kv_norm_rope_store_kernel<true, r4dchain>), dim3((uint32_t)M), dim3(256), 0,
                       (const uint16_t*)kv_tmp->data, w_norm->data, (const int32_t*)pos->data,
                       (const int32_t*)sm->data, (uint16_t*)kv->data, (uint32_t)M, (uint32_t)kv_ld,
                       pos_s, (uint32_t)bs, (uint32_t)kv->shape[0], eps, theta, rscale, yarn)
            : R4D_EMIT(s, (radmath_hca_kv_norm_rope_store_kernel<true, R4dUnchained>), dim3((uint32_t)M), dim3(256), 0,
                       (const uint16_t*)kv_tmp->data, w_norm->data, (const int32_t*)pos->data,
                       (const int32_t*)sm->data, (uint16_t*)kv->data, (uint32_t)M, (uint32_t)kv_ld,
                       pos_s, (uint32_t)bs, (uint32_t)kv->shape[0], eps, theta, rscale, yarn);
    }
    return chain
        ? R4D_EMIT(s, (radmath_hca_kv_norm_rope_store_kernel<false, r4dchain>), dim3((uint32_t)M), dim3(256), 0,
                   (const uint16_t*)kv_tmp->data, w_norm->data, (const int32_t*)pos->data,
                   (const int32_t*)sm->data, (uint16_t*)kv->data, (uint32_t)M, (uint32_t)kv_ld,
                   pos_s, (uint32_t)bs, (uint32_t)kv->shape[0], eps, theta, rscale, yarn)
        : R4D_EMIT(s, (radmath_hca_kv_norm_rope_store_kernel<false, R4dUnchained>), dim3((uint32_t)M), dim3(256), 0,
                   (const uint16_t*)kv_tmp->data, w_norm->data, (const int32_t*)pos->data,
                   (const int32_t*)sm->data, (uint16_t*)kv->data, (uint32_t)M, (uint32_t)kv_ld,
                   pos_s, (uint32_t)bs, (uint32_t)kv->shape[0], eps, theta, rscale, yarn);
}

extern "C" int r4d_rad_hca_q_norm_rope(const RadArgs* a, RadStream s) {
    const RadTensor* q_raw = r4d_opt(a, 0);
    const RadTensor* pos   = r4d_opt(a, 1);
    const RadTensor* q_out = r4d_opt(a, 2);
    if (!q_raw || !pos || !q_out) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(q_raw) || !is_bf16(q_out) || !is_i32(pos)) return R4D_NO(RAD_E_DTYPE);
    const long n_heads = (long)r4d_geti_or(a, "n_head", 0);
    const long hd      = (long)r4d_geti_or(a, "head_dim", 0);
    const long M_pos   = pos->rank >= 2 ? (long)pos->shape[1] : (long)r4d_numel(pos);
    const long M       = std::min(M_pos, (long)r4d_geti_or(a, "M", M_pos));
    if (M < 1 || M > 65535 || hd != 512 || n_heads < 1 || n_heads > 64)
        return R4D_NO(RAD_E_UNSUPPORTED);
    long qr_rs = 0, qr_hs = 0, qo_rs = 0, qo_hs = 0;
    if (!parse_head_mat_bf16(q_raw, M, n_heads, 512, &qr_rs, &qr_hs)) return R4D_NO(RAD_E_SHAPE);
    if (!parse_head_mat_bf16(q_out, M, n_heads, 512, &qo_rs, &qo_hs)) return R4D_NO(RAD_E_SHAPE);
    if (qr_hs != 512 || qo_hs != 512) return R4D_NO(RAD_E_STRIDE);
    const long pos_s   = pos->rank >= 2 ? (long)pos->stride[1] : (long)pos->stride[0];
    const float eps    = (float)r4d_getf(a, "eps", 1e-6);
    const float theta  = (float)r4d_getf(a, "theta", 160000.0);
    const float rscale = (float)r4d_getf(a, "scale", 1.0);
    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn)) return R4D_NO(RAD_E_INVAL);
    const dim3 grid((uint32_t)((n_heads + 3) / 4), (uint32_t)M);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && (uint64_t)grid.x * grid.y <= 64u;
    return chain
        ? R4D_EMIT(s, (radmath_hca_q_norm_rope_kernel<4, r4dchain>), grid, dim3(256), 0,
                   (const uint16_t*)q_raw->data, (const int32_t*)pos->data, (uint16_t*)q_out->data,
                   (uint32_t)M, (uint32_t)n_heads, (uint32_t)qr_rs, (uint32_t)qo_rs,
                   pos_s, eps, theta, rscale, yarn)
        : R4D_EMIT(s, (radmath_hca_q_norm_rope_kernel<4, R4dUnchained>), grid, dim3(256), 0,
                   (const uint16_t*)q_raw->data, (const int32_t*)pos->data, (uint16_t*)q_out->data,
                   (uint32_t)M, (uint32_t)n_heads, (uint32_t)qr_rs, (uint32_t)qo_rs,
                   pos_s, eps, theta, rscale, yarn);
}

extern "C" int r4d_rad_hca_irope_vha_partial(const RadArgs* a, RadStream s) {
    const RadTensor* x    = r4d_opt(a, 0);
    const RadTensor* pos  = r4d_opt(a, 1);
    const RadTensor* u    = r4d_opt(a, 2);
    const RadTensor* part = r4d_opt(a, 3);
    if (!x || !pos || !u || !part) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_i32(pos) || !is_bf16(u) || !is_f32(part)) return R4D_NO(RAD_E_DTYPE);
    const long heads = (long)r4d_geti_or(a, "heads", 0);
    const long hd    = (long)r4d_geti_or(a, "head_dim", 0);
    const long rank  = (long)r4d_geti_or(a, "rank", 0);
    const long M_pos = pos->rank >= 2 ? (long)pos->shape[1] : (long)r4d_numel(pos);
    const long M_t   = x->rank >= 2 ? (long)x->shape[0] : 0;
    const long M     = std::min(std::min(M_t, M_pos), (long)r4d_geti_or(a, "M", M_t));
    if (M < 1 || M > 65535 || (heads != 32 && heads != 16) || hd != 512 || rank != 16)
        return R4D_NO(RAD_E_UNSUPPORTED);
    long x_rs = 0, x_hs = 0, p_rs = 0, p_hs = 0;
    if (!parse_head_mat_bf16(x, M, heads, hd, &x_rs, &x_hs)) return R4D_NO(RAD_E_SHAPE);
    if (!parse_head_mat_f32(part, M, rank, hd, &p_rs, &p_hs)) return R4D_NO(RAD_E_SHAPE);
    if (u->rank != 2 || u->shape[0] != heads || u->shape[1] != rank) return R4D_NO(RAD_E_SHAPE);
    const float theta  = (float)r4d_getf(a, "theta", 160000.0);
    const float rscale = (float)r4d_getf(a, "scale", 1.0);
    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn)) return R4D_NO(RAD_E_INVAL);
    const long pos_s   = pos->rank >= 2 ? (long)pos->stride[1] : (long)pos->stride[0];
    if (M >= 64 && (((uintptr_t)x->data | (uintptr_t)part->data) & 15u) == 0u &&
        ((x_rs | x_hs) & 7l) == 0l && ((p_rs | p_hs) & 3l) == 0l) {
        const dim3 wgrid((uint32_t)(hd / 64), (uint32_t)((M + 15) / 16));
        return (heads == 32)
            ? R4D_EMIT(s, (radmath_hca_irope_vha_partial_wmma_kernel<32>), wgrid, dim3(128), 0,
                       (uint16_t*)x->data, (const int32_t*)pos->data, (const uint16_t*)u->data, (float*)part->data,
                       (int)M, x_rs, x_hs, pos_s, (long)u->stride[0], (long)u->stride[1], p_rs, p_hs,
                       theta, rscale, yarn)
            : R4D_EMIT(s, (radmath_hca_irope_vha_partial_wmma_kernel<16>), wgrid, dim3(128), 0,
                       (uint16_t*)x->data, (const int32_t*)pos->data, (const uint16_t*)u->data, (float*)part->data,
                       (int)M, x_rs, x_hs, pos_s, (long)u->stride[0], (long)u->stride[1], p_rs, p_hs,
                       theta, rscale, yarn);
    }
    const int rows_per_block = (M <= 2) ? 1 : ((M <= 8) ? (int)((M + 1) / 2) : 8);
    const dim3 grid((uint32_t)(hd / 16), (uint32_t)((M + rows_per_block - 1) / rows_per_block));
    const bool chain   = r4d_geti_or(a, "chain", 0) != 0 && (uint64_t)grid.x * grid.y <= 64u;
    if (heads == 32) {
        return chain
            ? R4D_EMIT(s, (radmath_hca_irope_vha_partial_kernel<32, 16, r4dchain>), grid, dim3(256), 0,
                       (uint16_t*)x->data, (const int32_t*)pos->data, (const uint16_t*)u->data, (float*)part->data,
                       (int)M, rows_per_block, (int)hd, x_rs, x_hs, pos_s,
                       (long)u->stride[0], (long)u->stride[1], p_rs, p_hs, theta, rscale, yarn)
            : R4D_EMIT(s, (radmath_hca_irope_vha_partial_kernel<32, 16, R4dUnchained>), grid, dim3(256), 0,
                       (uint16_t*)x->data, (const int32_t*)pos->data, (const uint16_t*)u->data, (float*)part->data,
                       (int)M, rows_per_block, (int)hd, x_rs, x_hs, pos_s,
                       (long)u->stride[0], (long)u->stride[1], p_rs, p_hs, theta, rscale, yarn);
    }
    return chain
        ? R4D_EMIT(s, (radmath_hca_irope_vha_partial_kernel<16, 16, r4dchain>), grid, dim3(256), 0,
                   (uint16_t*)x->data, (const int32_t*)pos->data, (const uint16_t*)u->data, (float*)part->data,
                   (int)M, rows_per_block, (int)hd, x_rs, x_hs, pos_s,
                   (long)u->stride[0], (long)u->stride[1], p_rs, p_hs, theta, rscale, yarn)
        : R4D_EMIT(s, (radmath_hca_irope_vha_partial_kernel<16, 16, R4dUnchained>), grid, dim3(256), 0,
                   (uint16_t*)x->data, (const int32_t*)pos->data, (const uint16_t*)u->data, (float*)part->data,
                   (int)M, rows_per_block, (int)hd, x_rs, x_hs, pos_s,
                   (long)u->stride[0], (long)u->stride[1], p_rs, p_hs, theta, rscale, yarn);
}

extern "C" int r4d_rad_vha_finish_had_quant_i8g(const RadArgs* a, RadStream s) {
    const RadTensor* x    = r4d_opt(a, 0);
    const RadTensor* v    = r4d_opt(a, 1);
    const RadTensor* part = r4d_opt(a, 2);
    const RadTensor* q    = r4d_opt(a, 3);
    const RadTensor* sc   = r4d_opt(a, 4);
    if (!x || !v || !part || !q || !sc) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(v) || !is_f32(part) || !is_f32(sc) ||
        (q->dtype != (uint32_t)RAD_I8 && q->dtype != (uint32_t)RAD_U8))
        return R4D_NO(RAD_E_DTYPE);
    const long heads = (long)r4d_geti_or(a, "heads", 0);
    const long hd    = (long)r4d_geti_or(a, "head_dim", 0);
    const long rank  = (long)r4d_geti_or(a, "rank", 0);
    const long grp   = (long)r4d_geti_or(a, "group", 256);
    const long M_t   = x->rank >= 2 ? (long)x->shape[0] : 0;
    const long M     = std::min(M_t, (long)r4d_geti_or(a, "M", M_t));
    if (M < 1 || M > 65535 || rank != 16 || grp != 256 || (hd % 256) != 0 || heads < 1 || heads > 64)
        return R4D_NO(RAD_E_UNSUPPORTED);
    long x_rs = 0, x_hs = 0, p_rs = 0, p_hs = 0;
    if (!parse_head_mat_bf16(x, M, heads, hd, &x_rs, &x_hs)) return R4D_NO(RAD_E_SHAPE);
    if (!parse_head_mat_f32(part, M, rank, hd, &p_rs, &p_hs)) return R4D_NO(RAD_E_SHAPE);
    if (v->rank != 2 || v->shape[0] != heads || v->shape[1] != rank) return R4D_NO(RAD_E_SHAPE);
    if (q->rank != 2 || q->shape[0] < M || q->shape[1] != heads * hd || q->stride[1] != 1)
        return R4D_NO(RAD_E_SHAPE);
    if (sc->rank != 2 || sc->shape[0] < M || sc->shape[1] != (heads * hd) / 256 || sc->stride[1] != 1)
        return R4D_NO(RAD_E_SHAPE);
    if (M >= 64 && (heads == 32 || heads == 16) &&
        (((uintptr_t)x->data | (uintptr_t)part->data) & 15u) == 0u &&
        ((x_rs | x_hs) & 7l) == 0l && ((p_rs | p_hs) & 3l) == 0l) {
        const int rpb = (M >= 256) ? 4 : 2;
        const dim3 wgrid((uint32_t)(hd / 256), (uint32_t)((M + rpb - 1) / rpb));
        return (heads == 32)
            ? R4D_EMIT(s, (radmath_vha_finish_opt_gate_had_quant_i8g_wmma_kernel<32, false>), wgrid, dim3(128), 0,
                       (const uint16_t*)x->data, (const uint16_t*)v->data, (const float*)part->data,
                       nullptr, 0L, (uint8_t*)q->data, (float*)sc->data, (int)M, rpb, (int)hd,
                       x_rs, x_hs, (long)v->stride[0], (long)v->stride[1], p_rs, p_hs,
                       (uint32_t)q->stride[0], (uint32_t)sc->stride[0])
            : R4D_EMIT(s, (radmath_vha_finish_opt_gate_had_quant_i8g_wmma_kernel<16, false>), wgrid, dim3(128), 0,
                       (const uint16_t*)x->data, (const uint16_t*)v->data, (const float*)part->data,
                       nullptr, 0L, (uint8_t*)q->data, (float*)sc->data, (int)M, rpb, (int)hd,
                       x_rs, x_hs, (long)v->stride[0], (long)v->stride[1], p_rs, p_hs,
                       (uint32_t)q->stride[0], (uint32_t)sc->stride[0]);
    }
    const dim3 grid((uint32_t)((hd / 256) * ((heads + 7) / 8)), (uint32_t)M);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && (uint64_t)grid.x * grid.y <= 64u;
    return chain
        ? R4D_EMIT(s, (radmath_vha_finish_opt_gate_had_quant_i8g_kernel<16, false, r4dchain>), grid, dim3(256), 0,
                   (const uint16_t*)x->data, (const uint16_t*)v->data, (const float*)part->data,
                   nullptr, 0L, (uint8_t*)q->data, (float*)sc->data, (int)M, (int)heads, (int)hd,
                   x_rs, x_hs, (long)v->stride[0], (long)v->stride[1], p_rs, p_hs,
                   (uint32_t)q->stride[0], (uint32_t)sc->stride[0])
        : R4D_EMIT(s, (radmath_vha_finish_opt_gate_had_quant_i8g_kernel<16, false, R4dUnchained>), grid, dim3(256), 0,
                   (const uint16_t*)x->data, (const uint16_t*)v->data, (const float*)part->data,
                   nullptr, 0L, (uint8_t*)q->data, (float*)sc->data, (int)M, (int)heads, (int)hd,
                   x_rs, x_hs, (long)v->stride[0], (long)v->stride[1], p_rs, p_hs,
                   (uint32_t)q->stride[0], (uint32_t)sc->stride[0]);
}

extern "C" int r4d_rad_vha_finish_gate_had_quant_i8g(const RadArgs* a, RadStream s) {
    const RadTensor* x    = r4d_opt(a, 0);
    const RadTensor* v    = r4d_opt(a, 1);
    const RadTensor* part = r4d_opt(a, 2);
    const RadTensor* gate = r4d_opt(a, 3);
    const RadTensor* q    = r4d_opt(a, 4);
    const RadTensor* sc   = r4d_opt(a, 5);
    if (!x || !v || !part || !gate || !q || !sc) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(v) || !is_f32(part) || !is_bf16(gate) || !is_f32(sc) ||
        (q->dtype != (uint32_t)RAD_I8 && q->dtype != (uint32_t)RAD_U8))
        return R4D_NO(RAD_E_DTYPE);
    const long heads = (long)r4d_geti_or(a, "heads", 0);
    const long hd    = (long)r4d_geti_or(a, "head_dim", 0);
    const long rank  = (long)r4d_geti_or(a, "rank", 0);
    const long grp   = (long)r4d_geti_or(a, "group", 256);
    const long M_t   = x->rank >= 2 ? (long)x->shape[0] : 0;
    const long M     = std::min(M_t, (long)r4d_geti_or(a, "M", M_t));
    if (M < 1 || M > 65535 || rank != 16 || grp != 256 || (hd % 256) != 0 || heads < 1 || heads > 64)
        return R4D_NO(RAD_E_UNSUPPORTED);
    long x_rs = 0, x_hs = 0, p_rs = 0, p_hs = 0, g_rs = 0;
    if (!parse_head_mat_bf16(x, M, heads, hd, &x_rs, &x_hs)) return R4D_NO(RAD_E_SHAPE);
    if (!parse_head_mat_f32(part, M, rank, hd, &p_rs, &p_hs)) return R4D_NO(RAD_E_SHAPE);
    if (!parse_inner_contig_bf16(gate, M, heads * hd, &g_rs)) return R4D_NO(RAD_E_SHAPE);
    if (v->rank != 2 || v->shape[0] != heads || v->shape[1] != rank) return R4D_NO(RAD_E_SHAPE);
    if (q->rank != 2 || q->shape[0] < M || q->shape[1] != heads * hd || q->stride[1] != 1)
        return R4D_NO(RAD_E_SHAPE);
    if (sc->rank != 2 || sc->shape[0] < M || sc->shape[1] != (heads * hd) / 256 || sc->stride[1] != 1)
        return R4D_NO(RAD_E_SHAPE);
    if (M >= 64 && (heads == 32 || heads == 16) &&
        (((uintptr_t)x->data | (uintptr_t)part->data | (uintptr_t)gate->data) & 15u) == 0u &&
        ((x_rs | x_hs | g_rs | hd) & 7l) == 0l && ((p_rs | p_hs) & 3l) == 0l) {
        const int rpb = 2;
        const dim3 wgrid((uint32_t)(hd / 256), (uint32_t)((M + rpb - 1) / rpb));
        return (heads == 32)
            ? R4D_EMIT(s, (radmath_vha_finish_opt_gate_had_quant_i8g_wmma_kernel<32, true>), wgrid, dim3(128), 0,
                       (const uint16_t*)x->data, (const uint16_t*)v->data, (const float*)part->data,
                       (const uint16_t*)gate->data, g_rs,
                       (uint8_t*)q->data, (float*)sc->data, (int)M, rpb, (int)hd,
                       x_rs, x_hs, (long)v->stride[0], (long)v->stride[1], p_rs, p_hs,
                       (uint32_t)q->stride[0], (uint32_t)sc->stride[0])
            : R4D_EMIT(s, (radmath_vha_finish_opt_gate_had_quant_i8g_wmma_kernel<16, true>), wgrid, dim3(128), 0,
                       (const uint16_t*)x->data, (const uint16_t*)v->data, (const float*)part->data,
                       (const uint16_t*)gate->data, g_rs,
                       (uint8_t*)q->data, (float*)sc->data, (int)M, rpb, (int)hd,
                       x_rs, x_hs, (long)v->stride[0], (long)v->stride[1], p_rs, p_hs,
                       (uint32_t)q->stride[0], (uint32_t)sc->stride[0]);
    }
    const dim3 grid((uint32_t)((hd / 256) * ((heads + 7) / 8)), (uint32_t)M);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && (uint64_t)grid.x * grid.y <= 64u;
    return chain
        ? R4D_EMIT(s, (radmath_vha_finish_opt_gate_had_quant_i8g_kernel<16, true, r4dchain>), grid, dim3(256), 0,
                   (const uint16_t*)x->data, (const uint16_t*)v->data, (const float*)part->data,
                   (const uint16_t*)gate->data, g_rs,
                   (uint8_t*)q->data, (float*)sc->data, (int)M, (int)heads, (int)hd,
                   x_rs, x_hs, (long)v->stride[0], (long)v->stride[1], p_rs, p_hs,
                   (uint32_t)q->stride[0], (uint32_t)sc->stride[0])
        : R4D_EMIT(s, (radmath_vha_finish_opt_gate_had_quant_i8g_kernel<16, true, R4dUnchained>), grid, dim3(256), 0,
                   (const uint16_t*)x->data, (const uint16_t*)v->data, (const float*)part->data,
                   (const uint16_t*)gate->data, g_rs,
                   (uint8_t*)q->data, (float*)sc->data, (int)M, (int)heads, (int)hd,
                   x_rs, x_hs, (long)v->stride[0], (long)v->stride[1], p_rs, p_hs,
                   (uint32_t)q->stride[0], (uint32_t)sc->stride[0]);
}

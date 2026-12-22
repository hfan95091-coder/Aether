#pragma once
// Aether-Hetero: RDNA3 Wave32 (gfx1151 + gfx1101) Quantization & DP4A GEMV/MMVQ Kernels
// Clean-room implementation supporting F32, F16, BF16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cmath>

namespace aether {

// ============================================================================
// Exact GGML on-disk block formats
// ============================================================================
#pragma pack(push, 1)
struct BlockQ8_0 {
    uint16_t d;      // fp16 scale
    int8_t   qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 size");

struct BlockQ4_0 {
    uint16_t d;      // fp16 scale
    uint8_t  qs[16];
};
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 size");

struct BlockIQ4_NL {
    uint16_t d;      // fp16 scale
    uint8_t  qs[16];
};
static_assert(sizeof(BlockIQ4_NL) == 18, "BlockIQ4_NL size");

struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K size");

struct BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};
static_assert(sizeof(BlockQ5_K) == 176, "BlockQ5_K size");

struct BlockQ6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K size");

struct BlockIQ4_XS {
    uint16_t d;
    uint16_t scales_h;
    uint8_t  scales_l[4];
    uint8_t  qs[128];
};
static_assert(sizeof(BlockIQ4_XS) == 136, "BlockIQ4_XS size");
#pragma pack(pop)

// Runtime activation block (aligned 8 bytes, fast DP4A loads)
struct alignas(8) BlockQ8_1 {
    float  d;        // scale = amax / 127
    float  s;        // d * sum(qs) (exact sum of float block for K-quant min correction)
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_1) == 40, "BlockQ8_1 size");

// IQ4_NL lookup table (device + host)
__device__ __constant__ static const int8_t d_iq4nl_lut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};
static constexpr int8_t h_iq4nl_lut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// ============================================================================
// Helpers (FP16/BF16 conversion, Wave32 warp reduction, sdot4)
// ============================================================================
__device__ __forceinline__ float fp16_to_f32(uint16_t h) {
    __half hv;
    memcpy(&hv, &h, 2);
    return __half2float(hv);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

inline float host_fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            float f = ldexpf((float)mant, -24);
            return (h & 0x8000u) ? -f : f;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

__device__ __forceinline__ int sdot4_i8(int a, int b, int c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    return __builtin_amdgcn_sdot4(a, b, c, false);
#endif
}

__device__ __forceinline__ int pack4_i8(int8_t a0, int8_t a1, int8_t a2, int8_t a3) {
    return (int)((uint32_t)(uint8_t)a0 |
                ((uint32_t)(uint8_t)a1 << 8) |
                ((uint32_t)(uint8_t)a2 << 16) |
                ((uint32_t)(uint8_t)a3 << 24));
}

__device__ __forceinline__ int load_i32_unaligned(const void* p) {
    int v;
    memcpy(&v, p, 4);
    return v;
}

// 2-byte aligned 32-bit load (avoids LLVM align-1 byte-load splitting on Q8_0/Q4_0/Q6_K!)
__device__ __forceinline__ uint32_t load_u32_2aligned(const void* p) {
    const uint16_t* p16 = (const uint16_t*)p;
    return (uint32_t)p16[0] | ((uint32_t)p16[1] << 16);
}

// 8-byte aligned 64-bit load (for BlockQ8_1.qs, BlockQ4_K.qs, BlockQ5_K.qs/qh, BlockIQ4_XS.qs)
__device__ __forceinline__ uint2 load_u64_8aligned(const void* p) {
    return *(const uint2*)p;
}

// ============================================================================
// Non-temporal load helpers (__builtin_nontemporal_load -> global_load_* slc dlc)
// Used ONLY for read-once weight matrices W to avoid polluting L3 MALL / Infinity Cache.
// Activations X, GDN ssm_buf, and QSA KV MUST use normal cached loads above.
// ============================================================================
typedef uint32_t u32x2_a2  __attribute__((ext_vector_type(2), aligned(2)));
typedef uint32_t u32x4_a2  __attribute__((ext_vector_type(4), aligned(2)));
typedef uint32_t u32_a2    __attribute__((aligned(2)));
typedef uint32_t u32x2_a8  __attribute__((ext_vector_type(2), aligned(8)));
typedef uint32_t u32x4_a16 __attribute__((ext_vector_type(4), aligned(16)));
typedef float    f32x4_a16 __attribute__((ext_vector_type(4), aligned(16)));

// 16-bit NT load (fp16 scale d) -> global_load_u16 slc dlc
__device__ __forceinline__ uint16_t nt_load_u16(const void* p) {
    return __builtin_nontemporal_load((const uint16_t*)p);
}

// 32-bit NT load from 2-byte-aligned address -> global_load_b32 slc dlc
__device__ __forceinline__ uint32_t nt_load_u32_a2(const void* p) {
    return __builtin_nontemporal_load((const u32_a2*)p);
}

// 64-bit NT load from 2-byte-aligned address -> single global_load_b64 slc dlc
__device__ __forceinline__ uint2 nt_load_u64_a2(const void* p) {
    u32x2_a2 v = __builtin_nontemporal_load((const u32x2_a2*)p);
    return make_uint2(v.x, v.y);
}

// 64-bit NT load from 8-byte-aligned address -> global_load_b64 slc dlc
__device__ __forceinline__ uint2 nt_load_u64_a8(const void* p) {
    u32x2_a8 v = __builtin_nontemporal_load((const u32x2_a8*)p);
    return make_uint2(v.x, v.y);
}

// 128-bit NT load from 16-byte-aligned address -> global_load_b128 slc dlc
__device__ __forceinline__ uint4 nt_load_u128_a16(const void* p) {
    u32x4_a16 v = __builtin_nontemporal_load((const u32x4_a16*)p);
    return make_uint4(v.x, v.y, v.z, v.w);
}

// ============================================================================
// Conditional NT/cached weight load dispatchers: NT_W=true bypasses L3 (slc dlc),
// NT_W=false uses normal cached load (stays in L2/L3 for cross-block reuse at T>1).
// ============================================================================
template <bool NT_W>
__device__ __forceinline__ uint16_t w_load_u16(const void* p) {
    if constexpr (NT_W) return nt_load_u16(p);
    else return *(const uint16_t*)p;
}

template <bool NT_W>
__device__ __forceinline__ uint2 w_load_u64_a2(const void* p) {
    if constexpr (NT_W) return nt_load_u64_a2(p);
    // 2-byte-aligned addresses must NOT be dereferenced as 8-byte-aligned (C++ UB).
    // Use the 2-byte-aligned ext-vector type: still emits a single global_load_b64.
    else { u32x2_a2 v = *(const u32x2_a2*)p; return make_uint2(v.x, v.y); }
}

// 128-bit F32 weight load (router/shgate): direct float4 NT load avoids the
// uint4->memcpy->float4 repack that LLVM lowers into 16 redundant v_perm_b32.
template <bool NT_W>
__device__ __forceinline__ float4 w_load_f32x4_a16(const void* p) {
    if constexpr (NT_W) {
        f32x4_a16 v = __builtin_nontemporal_load((const f32x4_a16*)p);
        return make_float4(v[0], v[1], v[2], v[3]);
    } else {
        return *(const float4*)p;
    }
}

template <bool NT_W>
__device__ __forceinline__ uint4 w_load_u128_a16(const void* p) {
    if constexpr (NT_W) return nt_load_u128_a16(p);
    else return *(const uint4*)p;
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ void unpack_k4_scale_min(int j, const uint8_t* sc, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = sc[j] & 63;
        m = sc[j + 4] & 63;
    } else {
        d = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
        m = (sc[j + 4] >> 4)  | ((sc[j]     >> 6) << 4);
    }
}

// ============================================================================
// Activation Quantizer: F32 [rows, K] -> BlockQ8_1 [rows, K/32]
// 1 Wave32 per 32-element block (4 blocks per 128-thread workgroup)
// ============================================================================
__global__ void k_quantize_f32_to_q8_1(
    const float* __restrict__ x,
    BlockQ8_1*   __restrict__ y,
    int total_blocks
) {
    int bid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (bid >= total_blocks) return;

    float v = x[(size_t)bid * 32 + lane];
    float amax = wave32_max(fabsf(v));
    float d = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    y[bid].qs[lane] = (int8_t)q;
    float qsum = wave32_sum((float)q);
    if (lane == 0) {
        y[bid].d = d;
        y[bid].s = d * qsum;
    }
}

inline void launch_quantize_q8_1(const float* x, BlockQ8_1* y, int n_elems, hipStream_t stream) {
    int n_blocks = n_elems / 32;
    int grid = (n_blocks + 3) / 4;
    hipLaunchKernelGGL(k_quantize_f32_to_q8_1, dim3(grid), dim3(128), 0, stream, x, y, n_blocks);
}

// ============================================================================
// Q8_0 x Q8_1 Wave32 DP4A Multi-Token GEMV/MMVQ (NT = 1..8)
// W: [N, K] Q8_0, X: [NT, K/32] BlockQ8_1, Y: [NT, N] F32
// 4 waves = 128 threads -> 4 output rows per block
// ============================================================================
template <int NT>
__global__ void __launch_bounds__(128) k_mmvq_q8_0(
    const BlockQ8_0* __restrict__ W,
    const BlockQ8_1* __restrict__ X,
    float*           __restrict__ Y,
    int N, int K_blocks
) {
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wave;
    if (row >= N) return;

    const BlockQ8_0* w_row = W + (size_t)row * K_blocks;
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    // 4 lanes per 32-elem block (each lane loads 8 bytes = 2 sdot4), so 32 lanes cover 8 blocks per iter
    int blk_in_group = lane >> 2;       // 0..7
    int sub = (lane & 3) * 8;           // 0, 8, 16, 24

    for (int b = blk_in_group; b < K_blocks; b += 8) {
        const BlockQ8_0* wb = w_row + b;
        float dw = fp16_to_f32(nt_load_u16(&wb->d));
        uint2 wv = nt_load_u64_a2(wb->qs + sub);
        int w0 = (int)wv.x;
        int w1 = (int)wv.y;

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const BlockQ8_1* xb = X + (size_t)t * K_blocks + b;
            uint2 xv = load_u64_8aligned(xb->qs + sub);
            int dp = sdot4_i8(w0, (int)xv.x, 0);
            dp = sdot4_i8(w1, (int)xv.y, dp);
            acc[t] += (float)dp * (dw * xb->d);
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float s = wave32_sum(acc[t]);
        if (lane == 0) Y[(size_t)t * N + row] = s;
    }
}

// High-occupancy Split-K Q8_0 MMVQ for narrow N <= 512, wide K >= 2048 (hc_down_inject, beta_alpha, attn_k/v)
// 1 block (128 threads = 4 waves) cooperates on 1 row -> 32 blocks/iter, 4x higher CU occupancy!
template <int NT>
__global__ void __launch_bounds__(128) k_mmvq_q8_0_narrow(
    const BlockQ8_0* __restrict__ W,
    const BlockQ8_1* __restrict__ X,
    float*           __restrict__ Y,
    int N, int K_blocks
) {
    int row  = blockIdx.x;
    if (row >= N) return;
    int tid  = threadIdx.x; // 0..127
    int wave = tid >> 5;    // 0..3
    int lane = tid & 31;

    const BlockQ8_0* w_row = W + (size_t)row * K_blocks;
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    int blk_in_group = tid >> 2;  // 0..31 (4 lanes per block -> 32 blocks per iter!)
    int sub = (tid & 3) * 8;      // 0, 8, 16, 24

    for (int b = blk_in_group; b < K_blocks; b += 32) {
        const BlockQ8_0* wb = w_row + b;
        float dw = fp16_to_f32(nt_load_u16(&wb->d));
        uint2 wv = nt_load_u64_a2(wb->qs + sub);
        int w0 = (int)wv.x;
        int w1 = (int)wv.y;

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const BlockQ8_1* xb = X + (size_t)t * K_blocks + b;
            uint2 xv = load_u64_8aligned(xb->qs + sub);
            int dp = sdot4_i8(w0, (int)xv.x, 0);
            dp = sdot4_i8(w1, (int)xv.y, dp);
            acc[t] += (float)dp * (dw * xb->d);
        }
    }

    __shared__ float sm[4 * NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float ws = wave32_sum(acc[t]);
        if (lane == 0) sm[t * 4 + wave] = ws;
    }
    __syncthreads();
    if (tid < NT) {
        Y[(size_t)tid * N + row] = sm[tid * 4 + 0] + sm[tid * 4 + 1] + sm[tid * 4 + 2] + sm[tid * 4 + 3];
    }
}

inline void launch_mmvq_q8_0(const void* W, const BlockQ8_1* X, float* Y, int N, int K, int T, hipStream_t s) {
    int kb = K / 32;
    const BlockQ8_0* wb = (const BlockQ8_0*)W;
    bool narrow = (N <= 512 && kb >= 64);
    dim3 grid(narrow ? N : (N + 3) / 4);
    dim3 block(128);
    if (narrow) {
        switch (T) {
            case 1: hipLaunchKernelGGL((k_mmvq_q8_0_narrow<1>), grid, block, 0, s, wb, X, Y, N, kb); return;
            case 2: hipLaunchKernelGGL((k_mmvq_q8_0_narrow<2>), grid, block, 0, s, wb, X, Y, N, kb); return;
            case 3: hipLaunchKernelGGL((k_mmvq_q8_0_narrow<3>), grid, block, 0, s, wb, X, Y, N, kb); return;
            case 4: hipLaunchKernelGGL((k_mmvq_q8_0_narrow<4>), grid, block, 0, s, wb, X, Y, N, kb); return;
            case 5: hipLaunchKernelGGL((k_mmvq_q8_0_narrow<5>), grid, block, 0, s, wb, X, Y, N, kb); return;
            case 6: hipLaunchKernelGGL((k_mmvq_q8_0_narrow<6>), grid, block, 0, s, wb, X, Y, N, kb); return;
            case 7: hipLaunchKernelGGL((k_mmvq_q8_0_narrow<7>), grid, block, 0, s, wb, X, Y, N, kb); return;
            case 8: hipLaunchKernelGGL((k_mmvq_q8_0_narrow<8>), grid, block, 0, s, wb, X, Y, N, kb); return;
            default: {
                for (int t = 0; t < T; ++t) {
                    hipLaunchKernelGGL((k_mmvq_q8_0_narrow<1>), grid, block, 0, s, wb, X + (size_t)t * kb, Y + (size_t)t * N, N, kb);
                }
                return;
            }
        }
    }
    switch (T) {
        case 1: hipLaunchKernelGGL((k_mmvq_q8_0<1>), grid, block, 0, s, wb, X, Y, N, kb); break;
        case 2: hipLaunchKernelGGL((k_mmvq_q8_0<2>), grid, block, 0, s, wb, X, Y, N, kb); break;
        case 3: hipLaunchKernelGGL((k_mmvq_q8_0<3>), grid, block, 0, s, wb, X, Y, N, kb); break;
        case 4: hipLaunchKernelGGL((k_mmvq_q8_0<4>), grid, block, 0, s, wb, X, Y, N, kb); break;
        case 5: hipLaunchKernelGGL((k_mmvq_q8_0<5>), grid, block, 0, s, wb, X, Y, N, kb); break;
        case 6: hipLaunchKernelGGL((k_mmvq_q8_0<6>), grid, block, 0, s, wb, X, Y, N, kb); break;
        case 7: hipLaunchKernelGGL((k_mmvq_q8_0<7>), grid, block, 0, s, wb, X, Y, N, kb); break;
        case 8: hipLaunchKernelGGL((k_mmvq_q8_0<8>), grid, block, 0, s, wb, X, Y, N, kb); break;
        default: {
            for (int t = 0; t < T; ++t) {
                hipLaunchKernelGGL((k_mmvq_q8_0<1>), grid, block, 0, s, wb, X + (size_t)t * kb, Y + (size_t)t * N, N, kb);
            }
            break;
        }
    }
}

// ============================================================================
// Q4_0 x Q8_1 Wave32 DP4A Multi-Token GEMV (for pruned Q4_0 draft head)
// ============================================================================
template <int NT>
__global__ void __launch_bounds__(128) k_mmvq_q4_0(
    const BlockQ4_0* __restrict__ W,
    const BlockQ8_1* __restrict__ X,
    float*           __restrict__ Y,
    int N, int K_blocks
) {
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wave;
    if (row >= N) return;

    const BlockQ4_0* w_row = W + (size_t)row * K_blocks;
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    // 1 lane per block -> 32 blocks per iter (K=2048 -> 64 blocks = 2 iters!)
    for (int b = lane; b < K_blocks; b += 32) {
        const BlockQ4_0* wb = w_row + b;
        float dw = fp16_to_f32(nt_load_u16(&wb->d));
        uint2 q01 = nt_load_u64_a2(wb->qs + 0);
        uint2 q23 = nt_load_u64_a2(wb->qs + 8);
        uint32_t q0 = q01.x;
        uint32_t q1 = q01.y;
        uint32_t q2 = q23.x;
        uint32_t q3 = q23.y;

        int lo0 = (int)(q0 & 0x0F0F0F0Fu);
        int lo1 = (int)(q1 & 0x0F0F0F0Fu);
        int lo2 = (int)(q2 & 0x0F0F0F0Fu);
        int lo3 = (int)(q3 & 0x0F0F0F0Fu);
        int hi0 = (int)((q0 >> 4) & 0x0F0F0F0Fu);
        int hi1 = (int)((q1 >> 4) & 0x0F0F0F0Fu);
        int hi2 = (int)((q2 >> 4) & 0x0F0F0F0Fu);
        int hi3 = (int)((q3 >> 4) & 0x0F0F0F0Fu);

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const BlockQ8_1* xb = X + (size_t)t * K_blocks + b;
            uint2 x01 = load_u64_8aligned(xb->qs +  0);
            uint2 x23 = load_u64_8aligned(xb->qs +  8);
            uint2 x45 = load_u64_8aligned(xb->qs + 16);
            uint2 x67 = load_u64_8aligned(xb->qs + 24);
            int dp = 0;
            dp = sdot4_i8(lo0, (int)x01.x, dp);
            dp = sdot4_i8(lo1, (int)x01.y, dp);
            dp = sdot4_i8(lo2, (int)x23.x, dp);
            dp = sdot4_i8(lo3, (int)x23.y, dp);
            dp = sdot4_i8(hi0, (int)x45.x, dp);
            dp = sdot4_i8(hi1, (int)x45.y, dp);
            dp = sdot4_i8(hi2, (int)x67.x, dp);
            dp = sdot4_i8(hi3, (int)x67.y, dp);
            acc[t] += dw * ((float)dp * xb->d - 8.0f * xb->s);
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float s = wave32_sum(acc[t]);
        if (lane == 0) Y[(size_t)t * N + row] = s;
    }
}

inline void launch_mmvq_q4_0(const void* W, const BlockQ8_1* X, float* Y, int N, int K, int T, hipStream_t s) {
    int kb = K / 32;
    dim3 grid((N + 3) / 4);
    dim3 block(128);
    const BlockQ4_0* wb = (const BlockQ4_0*)W;
    switch (T) {
        case 1: hipLaunchKernelGGL((k_mmvq_q4_0<1>), grid, block, 0, s, wb, X, Y, N, kb); break;
        case 2: hipLaunchKernelGGL((k_mmvq_q4_0<2>), grid, block, 0, s, wb, X, Y, N, kb); break;
        case 3: hipLaunchKernelGGL((k_mmvq_q4_0<3>), grid, block, 0, s, wb, X, Y, N, kb); break;
        case 4: hipLaunchKernelGGL((k_mmvq_q4_0<4>), grid, block, 0, s, wb, X, Y, N, kb); break;
        default: {
            for (int t = 0; t < T; ++t) {
                hipLaunchKernelGGL((k_mmvq_q4_0<1>), grid, block, 0, s, wb, X + (size_t)t * kb, Y + (size_t)t * N, N, kb);
            }
            break;
        }
    }
}

// ============================================================================
// BF16 / F32 small-matrix GEMV (for Indexer q_proj/k_proj, PLE key/value, MoE router)
// W: [N, K], X: [T, K] F32, Y: [T, N] F32
// ============================================================================
template <bool NT_W = true>
__global__ void __launch_bounds__(128) k_gemv_bf16_f32(
    const uint16_t* __restrict__ W,
    const float*    __restrict__ X,
    float*          __restrict__ Y,
    int N, int K, int T
) {
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wave;
    int t   = blockIdx.y;
    if (row >= N || t >= T) return;

    const uint16_t* wr = W + (size_t)row * K;
    const float*    xr = X + (size_t)t * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc += bf16_to_f32(w_load_u16<NT_W>(&wr[k])) * xr[k];
    }
    acc = wave32_sum(acc);
    if (lane == 0) Y[(size_t)t * N + row] = acc;
}

template <bool NT_W = true>
__global__ void __launch_bounds__(128) k_gemv_f32(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float*       __restrict__ Y,
    int N, int K, int T
) {
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wave;
    int t   = blockIdx.y;
    if (row >= N || t >= T) return;

    const float* wr = W + (size_t)row * K;
    const float* xr = X + (size_t)t * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        if constexpr (NT_W) acc += __builtin_nontemporal_load(&wr[k]) * xr[k];
        else                acc += wr[k] * xr[k];
    }
    acc = wave32_sum(acc);
    if (lane == 0) Y[(size_t)t * N + row] = acc;
}

// ============================================================================
// Device inline dot-product primitives: 1 Wave32 computes dot(W_row, X_q8_1)
// for Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0 (shared by MoE, MTP, and dense Q5_K!)
// Each super-block has 256 elements = 8 Q8_1 blocks of 32 elements.
// 32 lanes split as: 8 sub-blocks (sb = lane >> 2, 0..7) x 4 lanes/sub-block (q4 = lane & 3 -> 8 elems/lane)
// ============================================================================
template <bool NT_W = true>
__device__ __forceinline__ float dot_row_q4_K_wave32(
    const BlockQ4_K* __restrict__ w_row,
    const BlockQ8_1* __restrict__ x_q8,
    int n_sb, int lane
) {
    int sb  = lane >> 2;      // 0..7 (32-elem sub-block inside 256-elem super-block)
    int sub = (lane & 3) * 8; // 0, 8, 16, 24 inside sub-block
    int pair = sb >> 1;       // 0..3 (pair of 64 elems)
    int is_hi = sb & 1;       // 0 = low nibble, 1 = high nibble
    float sum = 0.0f;

    for (int ib = 0; ib < n_sb; ++ib) {
        const BlockQ4_K* b = w_row + ib;
        float d    = fp16_to_f32(w_load_u16<NT_W>(&b->d));
        float dmin = fp16_to_f32(w_load_u16<NT_W>(&b->dmin));
        uint8_t sc, mn;
        unpack_k4_scale_min(sb, b->scales, sc, mn);

        uint2 qv = w_load_u64_a2<NT_W>(b->qs + pair * 32 + sub);
        int w0 = (int)(is_hi ? ((qv.x >> 4) & 0x0F0F0F0Fu) : (qv.x & 0x0F0F0F0Fu));
        int w1 = (int)(is_hi ? ((qv.y >> 4) & 0x0F0F0F0Fu) : (qv.y & 0x0F0F0F0Fu));

        const BlockQ8_1* xb = x_q8 + ib * 8 + sb;
        uint2 xv = load_u64_8aligned(xb->qs + sub);
        int dp = sdot4_i8(w0, (int)xv.x, 0);
        dp = sdot4_i8(w1, (int)xv.y, dp);

        sum += (d * (float)sc) * ((float)dp * xb->d);
        if ((lane & 3) == 0) {
            sum -= (dmin * (float)mn) * xb->s;
        }
    }
    return wave32_sum(sum);
}

template <bool NT_W = true>
__device__ __forceinline__ float dot_row_q5_K_wave32(
    const BlockQ5_K* __restrict__ w_row,
    const BlockQ8_1* __restrict__ x_q8,
    int n_sb, int lane
) {
    int sb  = lane >> 2;      // 0..7
    int sub = (lane & 3) * 8; // 0, 8, 16, 24
    int pair = sb >> 1;       // 0..3
    int is_hi = sb & 1;
    float sum = 0.0f;

    for (int ib = 0; ib < n_sb; ++ib) {
        const BlockQ5_K* b = w_row + ib;
        float d    = fp16_to_f32(w_load_u16<NT_W>(&b->d));
        float dmin = fp16_to_f32(w_load_u16<NT_W>(&b->dmin));
        uint8_t sc, mn;
        unpack_k4_scale_min(sb, b->scales, sc, mn);

        // BlockQ5_K is 176 bytes (16B aligned): qh at +16, qs at +48 -> both 8-byte aligned!
        uint2 qv = w_load_u64_a2<NT_W>(b->qs + pair * 32 + sub);
        uint2 hv = w_load_u64_a2<NT_W>(b->qh + sub);

        uint32_t lo0 = is_hi ? ((qv.x >> 4) & 0x0F0F0F0Fu) : (qv.x & 0x0F0F0F0Fu);
        uint32_t lo1 = is_hi ? ((qv.y >> 4) & 0x0F0F0F0Fu) : (qv.y & 0x0F0F0F0Fu);
        uint32_t hi0 = ((hv.x >> sb) & 0x01010101u) << 4;
        uint32_t hi1 = ((hv.y >> sb) & 0x01010101u) << 4;
        int w0 = (int)(lo0 | hi0);
        int w1 = (int)(lo1 | hi1);

        const BlockQ8_1* xb = x_q8 + ib * 8 + sb;
        uint2 xv = load_u64_8aligned(xb->qs + sub);
        int dp = sdot4_i8(w0, (int)xv.x, 0);
        dp = sdot4_i8(w1, (int)xv.y, dp);

        sum += (d * (float)sc) * ((float)dp * xb->d);
        if ((lane & 3) == 0) {
            sum -= (dmin * (float)mn) * xb->s;
        }
    }
    return wave32_sum(sum);
}

template <bool NT_W = true>
__device__ __forceinline__ float dot_row_q6_K_wave32(
    const BlockQ6_K* __restrict__ w_row,
    const BlockQ8_1* __restrict__ x_q8,
    int n_sb, int lane
) {
    // Q6_K: two halves of 128 elems; each half has 4 groups of 32 elems (each 32 split into two 16-elem scales)
    int sb  = lane >> 2;      // 0..7 (32-elem sub-block)
    int sub = (lane & 3) * 8; // 0, 8, 16, 24 inside 32-elem sub-block
    int half_i = sb >> 2;     // 0 or 1 (0..127 vs 128..255)
    int q_grp  = sb & 3;      // 0: [0..31], 1: [32..63], 2: [64..95], 3: [96..127]
    int ql_off = half_i * 64 + ((q_grp & 1) ? 32 : 0) + sub;
    int qh_off = half_i * 32 + sub;
    int ql_hi  = (q_grp >= 2);
    int qh_sh  = q_grp * 2;
    int sc_idx = half_i * 8 + q_grp * 2 + (sub >> 4); // sub=0,8 -> +0; sub=16,24 -> +1
    float sum = 0.0f;

    for (int ib = 0; ib < n_sb; ++ib) {
        const BlockQ6_K* b = w_row + ib;
        float d = fp16_to_f32(w_load_u16<NT_W>(&b->d));
        float sc = (float)b->scales[sc_idx];

        // BlockQ6_K is 210 bytes (2B aligned): load 2x u16 -> u32, branchless bias-32 subtraction!
        uint2 ql01 = w_load_u64_a2<NT_W>(b->ql + ql_off);
        uint2 qh01 = w_load_u64_a2<NT_W>(b->qh + qh_off);
        uint32_t ql0 = ql01.x;
        uint32_t ql1 = ql01.y;
        uint32_t qh0 = qh01.x;
        uint32_t qh1 = qh01.y;

        uint32_t l0 = ql_hi ? ((ql0 >> 4) & 0x0F0F0F0Fu) : (ql0 & 0x0F0F0F0Fu);
        uint32_t l1 = ql_hi ? ((ql1 >> 4) & 0x0F0F0F0Fu) : (ql1 & 0x0F0F0F0Fu);
        uint32_t h0 = ((qh0 >> qh_sh) & 0x03030303u) << 4;
        uint32_t h1 = ((qh1 >> qh_sh) & 0x03030303u) << 4;
        int w0 = (int)((((l0 | h0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        int w1 = (int)((((l1 | h1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);

        const BlockQ8_1* xb = x_q8 + ib * 8 + sb;
        uint2 xv = load_u64_8aligned(xb->qs + sub);
        int dp = sdot4_i8(w0, (int)xv.x, 0);
        dp = sdot4_i8(w1, (int)xv.y, dp);

        sum += (d * sc) * ((float)dp * xb->d);
    }
    return wave32_sum(sum);
}

template <bool NT_W = true>
__device__ __forceinline__ float dot_row_iq4_xs_wave32(
    const BlockIQ4_XS* __restrict__ w_row,
    const BlockQ8_1*   __restrict__ x_q8,
    int n_sb, int lane
) {
    // IQ4_XS: 136 bytes (8B aligned), qs at +8 -> 8-byte aligned load!
    int sb  = lane >> 2;      // 0..7
    int seg = lane & 3;       // 0: [0..7], 1: [8..15], 2: [16..23], 3: [24..31]
    int is_hi = seg >> 1;
    int qoff  = (seg & 1) * 8;
    int sub   = seg * 8;
    float sum = 0.0f;

    for (int ib = 0; ib < n_sb; ++ib) {
        const BlockIQ4_XS* b = w_row + ib;
        float d = fp16_to_f32(w_load_u16<NT_W>(&b->d));
        int ls = ((b->scales_l[sb >> 1] >> (4 * (sb & 1))) & 0xF) | (((w_load_u16<NT_W>(&b->scales_h) >> (2 * sb)) & 3) << 4);
        float dl = d * (float)(ls - 32);

        uint2 qv = w_load_u64_a2<NT_W>(b->qs + sb * 16 + qoff);
        uint32_t n0 = is_hi ? ((qv.x >> 4) & 0x0F0F0F0Fu) : (qv.x & 0x0F0F0F0Fu);
        uint32_t n1 = is_hi ? ((qv.y >> 4) & 0x0F0F0F0Fu) : (qv.y & 0x0F0F0F0Fu);
        int w0 = pack4_i8(d_iq4nl_lut[n0 & 0xF], d_iq4nl_lut[(n0 >> 8) & 0xF],
                          d_iq4nl_lut[(n0 >> 16) & 0xF], d_iq4nl_lut[(n0 >> 24) & 0xF]);
        int w1 = pack4_i8(d_iq4nl_lut[n1 & 0xF], d_iq4nl_lut[(n1 >> 8) & 0xF],
                          d_iq4nl_lut[(n1 >> 16) & 0xF], d_iq4nl_lut[(n1 >> 24) & 0xF]);

        const BlockQ8_1* xb = x_q8 + ib * 8 + sb;
        uint2 xv = load_u64_8aligned(xb->qs + sub);
        int dp = sdot4_i8(w0, (int)xv.x, 0);
        dp = sdot4_i8(w1, (int)xv.y, dp);

        sum += dl * ((float)dp * xb->d);
    }
    return wave32_sum(sum);
}

template <bool NT_W = true>
__device__ __forceinline__ float dot_row_q8_0_wave32(
    const BlockQ8_0* __restrict__ w_row,
    const BlockQ8_1* __restrict__ x_q8,
    int K_blocks, int lane
) {
    int blk_in_group = lane >> 2;
    int sub = (lane & 3) * 8;
    float sum = 0.0f;
    for (int b = blk_in_group; b < K_blocks; b += 8) {
        const BlockQ8_0* wb = w_row + b;
        const BlockQ8_1* xb = x_q8 + b;
        float dw = fp16_to_f32(w_load_u16<NT_W>(&wb->d));
        uint2 wv = w_load_u64_a2<NT_W>(wb->qs + sub);
        int w0 = (int)wv.x;
        int w1 = (int)wv.y;
        uint2 xv = load_u64_8aligned(xb->qs + sub);
        int dp = sdot4_i8(w0, (int)xv.x, 0);
        dp = sdot4_i8(w1, (int)xv.y, dp);
        sum += (float)dp * (dw * xb->d);
    }
    return wave32_sum(sum);
}

// Fused dual-row dot products (W_gate + W_up sharing a SINGLE X_q8 load & interleaved MLP!)
template <bool NT_W = true>
__device__ __forceinline__ void dot_row_pair_q4_K_wave32(
    const BlockQ4_K* __restrict__ wg,
    const BlockQ4_K* __restrict__ wu,
    const BlockQ8_1* __restrict__ x_q8,
    int n_sb, int lane, float& out_g, float& out_u
) {
    int sb = lane >> 2, sub = (lane & 3) * 8, pair = sb >> 1, is_hi = sb & 1;
    float sg = 0.0f, su = 0.0f;
    for (int ib = 0; ib < n_sb; ++ib) {
        const BlockQ8_1* xb = x_q8 + ib * 8 + sb;
        uint2 xv = load_u64_8aligned(xb->qs + sub);
        float xd = xb->d, xs = xb->s;

        const BlockQ4_K* bg = wg + ib;
        uint8_t scg, mng; unpack_k4_scale_min(sb, bg->scales, scg, mng);
        float dg = fp16_to_f32(w_load_u16<NT_W>(&bg->d));
        float mg = fp16_to_f32(w_load_u16<NT_W>(&bg->dmin));
        uint2 qg = w_load_u64_a2<NT_W>(bg->qs + pair * 32 + sub);
        int wg0 = (int)(is_hi ? ((qg.x >> 4) & 0x0F0F0F0Fu) : (qg.x & 0x0F0F0F0Fu));
        int wg1 = (int)(is_hi ? ((qg.y >> 4) & 0x0F0F0F0Fu) : (qg.y & 0x0F0F0F0Fu));
        int dpg = sdot4_i8(wg1, (int)xv.y, sdot4_i8(wg0, (int)xv.x, 0));
        sg += (dg * (float)scg) * ((float)dpg * xd);
        if ((lane & 3) == 0) sg -= (mg * (float)mng) * xs;

        const BlockQ4_K* bu = wu + ib;
        uint8_t scu, mnu; unpack_k4_scale_min(sb, bu->scales, scu, mnu);
        float du = fp16_to_f32(w_load_u16<NT_W>(&bu->d));
        float mu = fp16_to_f32(w_load_u16<NT_W>(&bu->dmin));
        uint2 qu = w_load_u64_a2<NT_W>(bu->qs + pair * 32 + sub);
        int wu0 = (int)(is_hi ? ((qu.x >> 4) & 0x0F0F0F0Fu) : (qu.x & 0x0F0F0F0Fu));
        int wu1 = (int)(is_hi ? ((qu.y >> 4) & 0x0F0F0F0Fu) : (qu.y & 0x0F0F0F0Fu));
        int dpu = sdot4_i8(wu1, (int)xv.y, sdot4_i8(wu0, (int)xv.x, 0));
        su += (du * (float)scu) * ((float)dpu * xd);
        if ((lane & 3) == 0) su -= (mu * (float)mnu) * xs;
    }
    out_g = wave32_sum(sg);
    out_u = wave32_sum(su);
}

template <bool NT_W = true>
__device__ __forceinline__ void dot_row_pair_q5_K_wave32(
    const BlockQ5_K* __restrict__ wg,
    const BlockQ5_K* __restrict__ wu,
    const BlockQ8_1* __restrict__ x_q8,
    int n_sb, int lane, float& out_g, float& out_u
) {
    int sb = lane >> 2, sub = (lane & 3) * 8, pair = sb >> 1, is_hi = sb & 1;
    float sg = 0.0f, su = 0.0f;
    for (int ib = 0; ib < n_sb; ++ib) {
        const BlockQ8_1* xb = x_q8 + ib * 8 + sb;
        uint2 xv = load_u64_8aligned(xb->qs + sub);
        float xd = xb->d, xs = xb->s;

        const BlockQ5_K* bg = wg + ib;
        uint8_t scg, mng; unpack_k4_scale_min(sb, bg->scales, scg, mng);
        float dg = fp16_to_f32(w_load_u16<NT_W>(&bg->d));
        float mg = fp16_to_f32(w_load_u16<NT_W>(&bg->dmin));
        uint2 qg = w_load_u64_a2<NT_W>(bg->qs + pair * 32 + sub);
        uint2 hg = w_load_u64_a2<NT_W>(bg->qh + sub);
        int wg0 = (int)((is_hi ? ((qg.x >> 4) & 0x0F0F0F0Fu) : (qg.x & 0x0F0F0F0Fu)) | (((hg.x >> sb) & 0x01010101u) << 4));
        int wg1 = (int)((is_hi ? ((qg.y >> 4) & 0x0F0F0F0Fu) : (qg.y & 0x0F0F0F0Fu)) | (((hg.y >> sb) & 0x01010101u) << 4));
        int dpg = sdot4_i8(wg1, (int)xv.y, sdot4_i8(wg0, (int)xv.x, 0));
        sg += (dg * (float)scg) * ((float)dpg * xd);
        if ((lane & 3) == 0) sg -= (mg * (float)mng) * xs;

        const BlockQ5_K* bu = wu + ib;
        uint8_t scu, mnu; unpack_k4_scale_min(sb, bu->scales, scu, mnu);
        float du = fp16_to_f32(w_load_u16<NT_W>(&bu->d));
        float mu = fp16_to_f32(w_load_u16<NT_W>(&bu->dmin));
        uint2 qu = w_load_u64_a2<NT_W>(bu->qs + pair * 32 + sub);
        uint2 hu = w_load_u64_a2<NT_W>(bu->qh + sub);
        int wu0 = (int)((is_hi ? ((qu.x >> 4) & 0x0F0F0F0Fu) : (qu.x & 0x0F0F0F0Fu)) | (((hu.x >> sb) & 0x01010101u) << 4));
        int wu1 = (int)((is_hi ? ((qu.y >> 4) & 0x0F0F0F0Fu) : (qu.y & 0x0F0F0F0Fu)) | (((hu.y >> sb) & 0x01010101u) << 4));
        int dpu = sdot4_i8(wu1, (int)xv.y, sdot4_i8(wu0, (int)xv.x, 0));
        su += (du * (float)scu) * ((float)dpu * xd);
        if ((lane & 3) == 0) su -= (mu * (float)mnu) * xs;
    }
    out_g = wave32_sum(sg);
    out_u = wave32_sum(su);
}

template <bool NT_W = true>
__device__ __forceinline__ void dot_row_pair_iq4_xs_wave32(
    const BlockIQ4_XS* __restrict__ wg,
    const BlockIQ4_XS* __restrict__ wu,
    const BlockQ8_1*   __restrict__ x_q8,
    int n_sb, int lane, float& out_g, float& out_u
) {
    int sb = lane >> 2, seg = lane & 3, is_hi = seg >> 1, qoff = (seg & 1) * 8, sub = seg * 8;
    float sg = 0.0f, su = 0.0f;
    for (int ib = 0; ib < n_sb; ++ib) {
        const BlockQ8_1* xb = x_q8 + ib * 8 + sb;
        uint2 xv = load_u64_8aligned(xb->qs + sub);
        float xd = xb->d;

        const BlockIQ4_XS* bg = wg + ib;
        float dg = fp16_to_f32(w_load_u16<NT_W>(&bg->d));
        int lsg = ((bg->scales_l[sb >> 1] >> (4 * (sb & 1))) & 0xF) | (((w_load_u16<NT_W>(&bg->scales_h) >> (2 * sb)) & 3) << 4);
        uint2 qg = w_load_u64_a2<NT_W>(bg->qs + sb * 16 + qoff);
        uint32_t ng0 = is_hi ? ((qg.x >> 4) & 0x0F0F0F0Fu) : (qg.x & 0x0F0F0F0Fu);
        uint32_t ng1 = is_hi ? ((qg.y >> 4) & 0x0F0F0F0Fu) : (qg.y & 0x0F0F0F0Fu);
        int wg0 = pack4_i8(d_iq4nl_lut[ng0 & 0xF], d_iq4nl_lut[(ng0 >> 8) & 0xF], d_iq4nl_lut[(ng0 >> 16) & 0xF], d_iq4nl_lut[(ng0 >> 24) & 0xF]);
        int wg1 = pack4_i8(d_iq4nl_lut[ng1 & 0xF], d_iq4nl_lut[(ng1 >> 8) & 0xF], d_iq4nl_lut[(ng1 >> 16) & 0xF], d_iq4nl_lut[(ng1 >> 24) & 0xF]);
        int dpg = sdot4_i8(wg1, (int)xv.y, sdot4_i8(wg0, (int)xv.x, 0));
        sg += (dg * (float)(lsg - 32)) * ((float)dpg * xd);

        const BlockIQ4_XS* bu = wu + ib;
        float du = fp16_to_f32(w_load_u16<NT_W>(&bu->d));
        int lsu = ((bu->scales_l[sb >> 1] >> (4 * (sb & 1))) & 0xF) | (((w_load_u16<NT_W>(&bu->scales_h) >> (2 * sb)) & 3) << 4);
        uint2 qu = w_load_u64_a2<NT_W>(bu->qs + sb * 16 + qoff);
        uint32_t nu0 = is_hi ? ((qu.x >> 4) & 0x0F0F0F0Fu) : (qu.x & 0x0F0F0F0Fu);
        uint32_t nu1 = is_hi ? ((qu.y >> 4) & 0x0F0F0F0Fu) : (qu.y & 0x0F0F0F0Fu);
        int wu0 = pack4_i8(d_iq4nl_lut[nu0 & 0xF], d_iq4nl_lut[(nu0 >> 8) & 0xF], d_iq4nl_lut[(nu0 >> 16) & 0xF], d_iq4nl_lut[(nu0 >> 24) & 0xF]);
        int wu1 = pack4_i8(d_iq4nl_lut[nu1 & 0xF], d_iq4nl_lut[(nu1 >> 8) & 0xF], d_iq4nl_lut[(nu1 >> 16) & 0xF], d_iq4nl_lut[(nu1 >> 24) & 0xF]);
        int dpu = sdot4_i8(wu1, (int)xv.y, sdot4_i8(wu0, (int)xv.x, 0));
        su += (du * (float)(lsu - 32)) * ((float)dpu * xd);
    }
    out_g = wave32_sum(sg);
    out_u = wave32_sum(su);
}

template <bool NT_W = true>
__device__ __forceinline__ void dot_row_pair_q8_0_wave32(
    const BlockQ8_0* __restrict__ wg,
    const BlockQ8_0* __restrict__ wu,
    const BlockQ8_1* __restrict__ x_q8,
    int K_blocks, int lane, float& out_g, float& out_u
) {
    int blk_in_group = lane >> 2, sub = (lane & 3) * 8;
    float sg = 0.0f, su = 0.0f;
    for (int b = blk_in_group; b < K_blocks; b += 8) {
        const BlockQ8_1* xb = x_q8 + b;
        uint2 xv = load_u64_8aligned(xb->qs + sub);
        float xd = xb->d;
        float dwg = fp16_to_f32(w_load_u16<NT_W>(&wg[b].d));
        uint2 wgv = w_load_u64_a2<NT_W>(wg[b].qs + sub);
        int wg0 = (int)wgv.x;
        int wg1 = (int)wgv.y;
        float dwu = fp16_to_f32(w_load_u16<NT_W>(&wu[b].d));
        uint2 wuv = w_load_u64_a2<NT_W>(wu[b].qs + sub);
        int wu0 = (int)wuv.x;
        int wu1 = (int)wuv.y;
        int dpg = sdot4_i8(wg1, (int)xv.y, sdot4_i8(wg0, (int)xv.x, 0));
        int dpu = sdot4_i8(wu1, (int)xv.y, sdot4_i8(wu0, (int)xv.x, 0));
        sg += (float)dpg * (dwg * xd);
        su += (float)dpu * (dwu * xd);
    }
    out_g = wave32_sum(sg);
    out_u = wave32_sum(su);
}

// Generic Q5_K dense MMVQ (used by blk.40 MTP dense layers!)
template <bool NT_W = true>
__global__ void __launch_bounds__(128) k_mmvq_q5_K(
    const BlockQ5_K* __restrict__ W,
    const BlockQ8_1* __restrict__ X,
    float*           __restrict__ Y,
    int N, int n_sb, int T
) {
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wave;
    int t   = blockIdx.y;
    if (row >= N || t >= T) return;

    float v = dot_row_q5_K_wave32<NT_W>(W + (size_t)row * n_sb, X + (size_t)t * (n_sb * 8), n_sb, lane);
    if (lane == 0) Y[(size_t)t * N + row] = v;
}

// High-occupancy Split-K Q5_K MMVQ for narrow N <= 512, wide n_sb >= 8 (blk.40 MTP hc_down / attn_k / attn_v)
// 4 waves cooperate on 1 row -> 4x higher CU occupancy on RX 7800 XT!
template <bool NT_W = true>
__global__ void __launch_bounds__(128) k_mmvq_q5_K_narrow(
    const BlockQ5_K* __restrict__ W,
    const BlockQ8_1* __restrict__ X,
    float*           __restrict__ Y,
    int N, int n_sb, int T
) {
    int row  = blockIdx.x;
    int t    = blockIdx.y;
    if (row >= N || t >= T) return;
    int wave = threadIdx.x >> 5; // 0..3
    int lane = threadIdx.x & 31;

    int sb    = lane >> 2;
    int sub   = (lane & 3) * 8;
    int pair  = sb >> 1;
    int is_hi = sb & 1;

    const BlockQ5_K* w_row = W + (size_t)row * n_sb;
    const BlockQ8_1* x_q8  = X + (size_t)t * (n_sb * 8);
    float sum = 0.0f;

    for (int ib = wave; ib < n_sb; ib += 4) {
        const BlockQ5_K* b = w_row + ib;
        float d    = fp16_to_f32(w_load_u16<NT_W>(&b->d));
        float dmin = fp16_to_f32(w_load_u16<NT_W>(&b->dmin));
        uint8_t sc, mn;
        unpack_k4_scale_min(sb, b->scales, sc, mn);

        uint2 qv = w_load_u64_a2<NT_W>(b->qs + pair * 32 + sub);
        uint2 hv = w_load_u64_a2<NT_W>(b->qh + sub);
        int w0 = (int)((is_hi ? ((qv.x >> 4) & 0x0F0F0F0Fu) : (qv.x & 0x0F0F0F0Fu)) | (((hv.x >> sb) & 0x01010101u) << 4));
        int w1 = (int)((is_hi ? ((qv.y >> 4) & 0x0F0F0F0Fu) : (qv.y & 0x0F0F0F0Fu)) | (((hv.y >> sb) & 0x01010101u) << 4));

        const BlockQ8_1* xb = x_q8 + ib * 8 + sb;
        uint2 xv = load_u64_8aligned(xb->qs + sub);
        int dp = sdot4_i8(w1, (int)xv.y, sdot4_i8(w0, (int)xv.x, 0));

        sum += (d * (float)sc) * ((float)dp * xb->d);
        if ((lane & 3) == 0) sum -= (dmin * (float)mn) * xb->s;
    }

    float ws = wave32_sum(sum);
    __shared__ float sm[4];
    if (lane == 0) sm[wave] = ws;
    __syncthreads();
    if (threadIdx.x == 0) {
        Y[(size_t)t * N + row] = sm[0] + sm[1] + sm[2] + sm[3];
    }
}

inline void launch_mmvq_q5_K(const void* W, const BlockQ8_1* X, float* Y, int N, int n_sb, int T, hipStream_t s) {
    const BlockQ5_K* wb = (const BlockQ5_K*)W;
    if (N <= 512 && n_sb >= 8) {
        if (T == 1) hipLaunchKernelGGL((k_mmvq_q5_K_narrow<true>),  dim3(N, T), dim3(128), 0, s, wb, X, Y, N, n_sb, T);
        else        hipLaunchKernelGGL((k_mmvq_q5_K_narrow<false>), dim3(N, T), dim3(128), 0, s, wb, X, Y, N, n_sb, T);
    } else {
        if (T == 1) hipLaunchKernelGGL((k_mmvq_q5_K<true>),  dim3((N + 3) / 4, T), dim3(128), 0, s, wb, X, Y, N, n_sb, T);
        else        hipLaunchKernelGGL((k_mmvq_q5_K<false>), dim3((N + 3) / 4, T), dim3(128), 0, s, wb, X, Y, N, n_sb, T);
    }
}

// GPU-resident 0.002ms EXACT Q5_K token embedding lookup for fused GPU-1 MTP (ZERO quantization loss!)
// Grid: (8 super-blocks of 256 = 2048 dims), Block: 256
__global__ void __launch_bounds__(256) k_dequant_q5_K_embd_lookup(
    const BlockQ5_K* __restrict__ embd_q5k,      // [draft_vocab_n, 8]
    const int32_t*   __restrict__ full_to_draft, // [vocab_size] (-1 if absent)
    const int32_t*   __restrict__ d_tok_id,      // [1] full vocab token id
    float*           __restrict__ out_embd       // [2048]
) {
    int ib  = blockIdx.x;  // 0..7
    int tid = threadIdx.x; // 0..255
    int tok = *d_tok_id;
    int slot = (tok >= 0) ? full_to_draft[tok] : -1;
    if (slot < 0) {
        out_embd[ib * 256 + tid] = 0.0f;
        return;
    }
    const BlockQ5_K* b = embd_q5k + (size_t)slot * 8 + ib;
    int sb = tid >> 5;
    int l  = tid & 31;
    int pair = sb >> 1;
    int is_hi = sb & 1;
    uint8_t sc, mn;
    unpack_k4_scale_min(sb, b->scales, sc, mn);
    uint8_t qbyte = b->qs[pair * 32 + l];
    uint8_t q4 = is_hi ? (qbyte >> 4) : (qbyte & 0xF);
    uint8_t q5 = q4 + ((b->qh[l] & (1u << sb)) ? 16 : 0);
    out_embd[ib * 256 + tid] = fp16_to_f32(b->d) * (float)sc * (float)q5 - fp16_to_f32(b->dmin) * (float)mn;
}

// GPU-resident 0.002ms token embedding dequantizer for chained GPU-1 MTP (zero USB4 round-trip between drafts!)
// Looks up draft_idx = full_to_draft[*d_tok_id]; if valid, dequantizes Q4_0 row [2048] into out_embd!
// Grid: (16), Block: 128 (2048 threads = 1 thread per dim; 64 blocks of 32!)
__global__ void __launch_bounds__(128) k_dequant_q4_0_embd_lookup(
    const BlockQ4_0* __restrict__ embd_q4,       // [draft_vocab_n, 64]
    const int32_t*   __restrict__ full_to_draft, // [vocab_size] (-1 if absent)
    const int32_t*   __restrict__ d_tok_id,      // [1] full vocab token id
    float*           __restrict__ out_embd       // [2048]
) {
    int tid = blockIdx.x * 128 + threadIdx.x; // 0..2047
    int tok = *d_tok_id;
    int slot = (tok >= 0) ? full_to_draft[tok] : -1;
    if (slot < 0) {
        out_embd[tid] = 0.0f;
        return;
    }
    int blk = tid >> 5;   // 0..63
    int lane = tid & 31;  // 0..31
    const BlockQ4_0* b = embd_q4 + (size_t)slot * 64 + blk;
    float d = fp16_to_f32(b->d);
    uint8_t byte = b->qs[lane & 15];
    int q = (lane < 16) ? (byte & 0xF) : (byte >> 4);
    out_embd[tid] = d * (float)(q - 8);
}

// ============================================================================
// Fast Dequantization to FP16 for rocBLAS WMMA Batched Prefill (T >= 16)
// ============================================================================
__global__ void k_dequant_q8_0_to_f16(const BlockQ8_0* __restrict__ src, __half* __restrict__ dst, int n_blocks) {
    int bid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (bid >= n_blocks) return;
    float d = fp16_to_f32(src[bid].d);
    dst[(size_t)bid * 32 + lane] = __float2half(d * (float)src[bid].qs[lane]);
}

// Vectorized Q8_0 -> F16 dequantizer: 8 threads per 32-element block (4 int8 -> 4 fp16 per
// thread, single uint2 store). Source weights use NT loads (slc dlc, no L3 pollution) so the
// freshly written FP16 stays resident in L3 MALL / Infinity Cache for the WMMA GEMM to consume.
// Stage 1 measured GPU0 1.27x / GPU1 4.04x vs the scalar version above.
__global__ void __launch_bounds__(256) k_dequant_q8_0_to_f16_vec_nt(
    const BlockQ8_0* __restrict__ src,
    __half*          __restrict__ dst,
    int n_blocks
) {
    int tid = threadIdx.x;
    int bid = blockIdx.x * 32 + (tid >> 3);
    int sub = (tid & 7) * 4;
    if (bid >= n_blocks) return;
    const BlockQ8_0* b = src + bid;
    float d = fp16_to_f32(nt_load_u16(&b->d));
    uint32_t q4 = nt_load_u32_a2(b->qs + sub);
    __half2 h01 = __halves2half2(__float2half(d * (float)(int8_t)(q4)),
                                 __float2half(d * (float)(int8_t)(q4 >> 8)));
    __half2 h23 = __halves2half2(__float2half(d * (float)(int8_t)(q4 >> 16)),
                                 __float2half(d * (float)(int8_t)(q4 >> 24)));
    uint2 out;
    memcpy(&out.x, &h01, 4);
    memcpy(&out.y, &h23, 4);
    *(uint2*)(dst + (size_t)bid * 32 + sub) = out;
}

__global__ void k_dequant_q4_K_to_f16(const BlockQ4_K* __restrict__ src, __half* __restrict__ dst, int n_sb) {
    int ib = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    if (ib >= n_sb) return;
    const BlockQ4_K* b = src + ib;
    int sb = tid >> 5;
    int l  = tid & 31;
    int pair = sb >> 1;
    int is_hi = sb & 1;
    uint8_t sc, mn;
    unpack_k4_scale_min(sb, b->scales, sc, mn);
    uint8_t qbyte = b->qs[pair * 32 + l];
    uint8_t q = is_hi ? (qbyte >> 4) : (qbyte & 0xF);
    float val = fp16_to_f32(b->d) * sc * (float)q - fp16_to_f32(b->dmin) * mn;
    dst[(size_t)ib * 256 + tid] = __float2half(val);
}

__global__ void k_dequant_q5_K_to_f16(const BlockQ5_K* __restrict__ src, __half* __restrict__ dst, int n_sb) {
    int ib = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    if (ib >= n_sb) return;
    const BlockQ5_K* b = src + ib;
    int sb = tid >> 5;
    int l  = tid & 31;
    int pair = sb >> 1;
    int is_hi = sb & 1;
    uint8_t sc, mn;
    unpack_k4_scale_min(sb, b->scales, sc, mn);
    uint8_t qbyte = b->qs[pair * 32 + l];
    uint8_t q4 = is_hi ? (qbyte >> 4) : (qbyte & 0xF);
    uint8_t q5 = q4 + ((b->qh[l] & (1u << sb)) ? 16 : 0);
    float val = fp16_to_f32(b->d) * sc * (float)q5 - fp16_to_f32(b->dmin) * mn;
    dst[(size_t)ib * 256 + tid] = __float2half(val);
}

__global__ void k_dequant_q6_K_to_f16(const BlockQ6_K* __restrict__ src, __half* __restrict__ dst, int n_sb) {
    int ib = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    if (ib >= n_sb) return;
    const BlockQ6_K* b = src + ib;
    int half_i = tid >> 7;
    int in_half = tid & 127;
    int q_grp = in_half >> 5; // 0..3
    int l = in_half & 31;
    int ql_off = half_i * 64 + ((q_grp & 1) ? 32 : 0) + l;
    int qh_off = half_i * 32 + l;
    uint8_t ql = (q_grp >= 2) ? (b->ql[ql_off] >> 4) : (b->ql[ql_off] & 0xF);
    uint8_t qh = (b->qh[qh_off] >> (q_grp * 2)) & 3;
    int8_t q = (int8_t)((ql | (qh << 4)) - 32);
    int sc_idx = half_i * 8 + q_grp * 2 + (l >> 4);
    float val = fp16_to_f32(b->d) * (float)b->scales[sc_idx] * (float)q;
    dst[(size_t)ib * 256 + tid] = __float2half(val);
}

__global__ void k_dequant_iq4_xs_to_f16(const BlockIQ4_XS* __restrict__ src, __half* __restrict__ dst, int n_sb) {
    int ib = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    if (ib >= n_sb) return;
    const BlockIQ4_XS* b = src + ib;
    int sb = tid >> 5;
    int l  = tid & 31;
    int ls = ((b->scales_l[sb >> 1] >> (4 * (sb & 1))) & 0xF) | (((b->scales_h >> (2 * sb)) & 3) << 4);
    uint8_t qbyte = b->qs[sb * 16 + (l & 15)];
    uint8_t nib = (l >= 16) ? (qbyte >> 4) : (qbyte & 0xF);
    float val = fp16_to_f32(b->d) * (float)(ls - 32) * (float)d_iq4nl_lut[nib];
    dst[(size_t)ib * 256 + tid] = __float2half(val);
}

__device__ __forceinline__ float4 load_f16x4_as_f32(const __half* src) {
    uint2 packed = *(const uint2*)src;
    __half2 h01, h23;
    memcpy(&h01, &packed.x, sizeof(uint32_t));
    memcpy(&h23, &packed.y, sizeof(uint32_t));
    return make_float4(__half2float(__low2half(h01)), __half2float(__high2half(h01)),
                       __half2float(__low2half(h23)), __half2float(__high2half(h23)));
}

__device__ __forceinline__ void store_f16x4_from_f32(__half* dst, float4 v) {
    __half2 h01 = __halves2half2(__float2half(v.x), __float2half(v.y));
    __half2 h23 = __halves2half2(__float2half(v.z), __float2half(v.w));
    uint2 packed;
    memcpy(&packed.x, &h01, sizeof(uint32_t));
    memcpy(&packed.y, &h23, sizeof(uint32_t));
    *(uint2*)dst = packed;
}

__global__ void k_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int n) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 4 <= n) {
        store_f16x4_from_f32(dst + i, *(const float4*)(src + i));
    } else {
        for (int j = i; j < n; ++j) dst[j] = __float2half(src[j]);
    }
}

__global__ void k_f16_to_f32(const __half* __restrict__ src, float* __restrict__ dst, int n) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 4 <= n) {
        *(float4*)(dst + i) = load_f16x4_as_f32(src + i);
    } else {
        for (int j = i; j < n; ++j) dst[j] = __half2float(src[j]);
    }
}

// Strided F16->F32 conversion for L3-tiled prefill GEMM: copies a [T, Ns] tile from a
// contiguous [T_pad, Ns] FP16 buffer into a [T, N_full] F32 output at a per-tile column base.
__global__ void k_f16_to_f32_strided(
    const __half* __restrict__ src, // [T_pad, Ns] (ldc = Ns)
    float*        __restrict__ dst, // base = Y_f32 + tile * Ns
    int Ns, int N_full, int T
) {
    if ((Ns & 3) == 0 && (N_full & 3) == 0) {
        int t = blockIdx.y;
        int c = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
        if (t < T && c < Ns) {
            *(float4*)(dst + (size_t)t * N_full + c) = load_f16x4_as_f32(src + (size_t)t * Ns + c);
        }
        return;
    }
    int idx = blockIdx.x * 256 + threadIdx.x;
    int tot = Ns * T;
    if (idx >= tot) return;
    int t = idx / Ns;
    int c = idx - t * Ns;
    dst[(size_t)t * N_full + c] = __half2float(src[idx]);
}

// Fallback Wave32 FP16xFP16->F32 GEMM (used only if hipBLASLt returns 0 algos on an unusual shape)
__global__ void __launch_bounds__(128) k_gemm_f16_tn_fallback(
    const __half* __restrict__ A_nk, // [N, K]
    const __half* __restrict__ B_tk, // [T, K]
    float*        __restrict__ Y_tn, // [T, N]
    int N, int T, int K
) {
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wave;
    int t   = blockIdx.y;
    if (row >= N || t >= T) return;
    const __half* ap = A_nk + (size_t)row * K;
    const __half* bp = B_tk + (size_t)t * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc += __half2float(ap[k]) * __half2float(bp[k]);
    }
    acc = wave32_sum(acc);
    if (lane == 0) Y_tn[(size_t)t * N + row] = acc;
}

__global__ void k_bf16_to_f16(const uint16_t* __restrict__ src, __half* __restrict__ dst, int n) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 4 <= n) {
        uint2 packed = nt_load_u64_a8(src + i);
        float4 v = make_float4(bf16_to_f32((uint16_t)packed.x),
                               bf16_to_f32((uint16_t)(packed.x >> 16)),
                               bf16_to_f32((uint16_t)packed.y),
                               bf16_to_f32((uint16_t)(packed.y >> 16)));
        store_f16x4_from_f32(dst + i, v);
    } else {
        for (int j = i; j < n; ++j) dst[j] = __float2half(bf16_to_f32(src[j]));
    }
}

// Host dequantizers for token_embd (Q5_K) and PLE table (IQ4_NL)
inline void host_dequant_q5_K_row(const void* row_ptr, float* out, int K) {
    const BlockQ5_K* blks = (const BlockQ5_K*)row_ptr;
    int nb = K / 256;
    for (int i = 0; i < nb; ++i) {
        float d   = host_fp16_to_f32(blks[i].d);
        float min = host_fp16_to_f32(blks[i].dmin);
        const uint8_t* ql = blks[i].qs;
        const uint8_t* qh = blks[i].qh;
        uint8_t u1 = 1, u2 = 2;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            if (is < 4) { sc1 = blks[i].scales[is] & 63; m1 = blks[i].scales[is+4] & 63; }
            else { sc1 = (blks[i].scales[is+4] & 0xF) | ((blks[i].scales[is-4] >> 6) << 4);
                   m1  = (blks[i].scales[is+4] >> 4)  | ((blks[i].scales[is]   >> 6) << 4); }
            int is1 = is + 1;
            if (is1 < 4) { sc2 = blks[i].scales[is1] & 63; m2 = blks[i].scales[is1+4] & 63; }
            else { sc2 = (blks[i].scales[is1+4] & 0xF) | ((blks[i].scales[is1-4] >> 6) << 4);
                   m2  = (blks[i].scales[is1+4] >> 4)  | ((blks[i].scales[is1]   >> 6) << 4); }
            float d1 = d * sc1, mn1 = min * m1;
            float d2 = d * sc2, mn2 = min * m2;
            for (int l = 0; l < 32; ++l) *out++ = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - mn1;
            for (int l = 0; l < 32; ++l) *out++ = d2 * ((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - mn2;
            ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
}

inline void host_dequant_iq4_nl_row(const void* row_ptr, float* out, int K) {
    const BlockIQ4_NL* blks = (const BlockIQ4_NL*)row_ptr;
    int nb = K / 32;
    for (int i = 0; i < nb; ++i) {
        float d = host_fp16_to_f32(blks[i].d);
        const uint8_t* qs = blks[i].qs;
        for (int j = 0; j < 16; ++j) {
            out[j]      = d * (float)h_iq4nl_lut[qs[j] & 0xF];
            out[j + 16] = d * (float)h_iq4nl_lut[qs[j] >> 4];
        }
        out += 32;
    }
}

inline uint16_t host_f32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

// Re-quantize a Q8_0 row into Q4_0 on host (used to build our fast pruned 57K Q4_0 draft head!)
inline void host_repack_q8_0_row_to_q4_0(const BlockQ8_0* src, BlockQ4_0* dst, int K) {
    int nb = K / 32;
    for (int i = 0; i < nb; ++i) {
        float d8 = host_fp16_to_f32(src[i].d);
        float vals[32];
        float amax = 0.0f, maxv = 0.0f;
        for (int j = 0; j < 32; ++j) {
            vals[j] = d8 * (float)src[i].qs[j];
            if (fabsf(vals[j]) > amax) { amax = fabsf(vals[j]); maxv = vals[j]; }
        }
        float d = maxv / -8.0f;
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        dst[i].d = host_f32_to_fp16(d);
        for (int j = 0; j < 16; ++j) {
            int x0 = (int)lrintf(vals[j] * id) + 8;
            int x1 = (int)lrintf(vals[j + 16] * id) + 8;
            x0 = x0 < 0 ? 0 : (x0 > 15 ? 15 : x0);
            x1 = x1 < 0 ? 0 : (x1 > 15 ? 15 : x1);
            dst[i].qs[j] = (uint8_t)(x0 | (x1 << 4));
        }
    }
}

// Quantize an F32 row into Q4_0 on host (for GPU-1 resident chained MTP draft embeddings!)
inline void host_quantize_f32_row_to_q4_0(const float* src, BlockQ4_0* dst, int K) {
    int nb = K / 32;
    for (int i = 0; i < nb; ++i) {
        const float* vals = src + i * 32;
        float amax = 0.0f, maxv = 0.0f;
        for (int j = 0; j < 32; ++j) {
            if (fabsf(vals[j]) > amax) { amax = fabsf(vals[j]); maxv = vals[j]; }
        }
        float d = maxv / -8.0f;
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        dst[i].d = host_f32_to_fp16(d);
        for (int j = 0; j < 16; ++j) {
            int x0 = (int)lrintf(vals[j] * id) + 8;
            int x1 = (int)lrintf(vals[j + 16] * id) + 8;
            x0 = x0 < 0 ? 0 : (x0 > 15 ? 15 : x0);
            x1 = x1 < 0 ? 0 : (x1 > 15 ? 15 : x1);
            dst[i].qs[j] = (uint8_t)(x0 | (x1 << 4));
        }
    }
}

} // namespace aether

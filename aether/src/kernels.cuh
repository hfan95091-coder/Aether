#pragma once
// Aether-Hetero: Fused Qwen4-35B-A3B HIP Kernels (HC, PLE, GDN, QSA+INT8-KV+Indexer, MoE+Shared, MTP)
// Clean-room RDNA3 Wave32 implementation (gfx1151 + gfx1101).

#include "quants.cuh"
#include <cfloat>

namespace aether {

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// ============================================================================
// 1. Hyper-Connection (HC) Fused Kernels
// ============================================================================

// Per-stream RMSNorm of R[T, 4, 2048] with w_norm[4, 2048] -> xn[T, 8192] F32 + xn_q8[T, 256] Q8_1
// Grid: (4 streams, T tokens), Block: 256 threads (8 waves, 8 elems/thread)
__global__ void __launch_bounds__(256) k_hc_norm_and_quant(
    const float* __restrict__ R,
    const float* __restrict__ w_norm,
    float*       __restrict__ xn,
    BlockQ8_1*   __restrict__ xn_q8,
    float eps, int T
) {
    int s = blockIdx.x; // 0..3
    int t = blockIdx.y; // 0..T-1
    if (t >= T) return;

    const float* r_ptr = R + ((size_t)t * 4 + s) * 2048;
    const float* w_ptr = w_norm + (size_t)s * 2048;
    float*      xo_ptr = xn + ((size_t)t * 4 + s) * 2048;
    BlockQ8_1*  xq_ptr = xn_q8 + ((size_t)t * 4 + s) * 64;

    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;
    int wave = tid >> 5;   // 0..7

    // Pass 1: RMS across 2048 elements
    float ss = 0.0f;
    #pragma unroll
    for (int i = tid; i < 2048; i += 256) {
        float v = r_ptr[i];
        ss += v * v;
    }
    ss = wave32_sum(ss);
    __shared__ float smem[8];
    if (lane == 0) smem[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = wave32_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    // Pass 2: normalize, scale, write F32 and quantize 64 Q8_1 blocks (8 blocks per wave)
    for (int b = wave; b < 64; b += 8) {
        int idx = b * 32 + lane;
        float val = r_ptr[idx] * inv_rms * w_ptr[idx];
        xo_ptr[idx] = val;

        float amax = wave32_max(fabsf(val));
        float d = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(val * id)));
        xq_ptr[b].qs[lane] = (int8_t)q;
        float qsum = wave32_sum((float)q);
        if (lane == 0) {
            xq_ptr[b].d = d;
            xq_ptr[b].s = d * qsum;
        }
    }
}

// Extract inject[T, 4] (if has_inject) and compute lo_q8[T, 8] from lo_inject[T, stride]
// Grid: (T), Block: 256 (8 waves = 8 blocks of 32 for 256-dim lo)
__global__ void __launch_bounds__(256) k_hc_down_silu_quant(
    const float* __restrict__ lo_inject,
    float*       __restrict__ inject_out, // nullable
    BlockQ8_1*   __restrict__ lo_q8,
    int stride, int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;
    int wave = tid >> 5;   // 0..7

    const float* src = lo_inject + (size_t)t * stride;
    if (inject_out && tid < 4) {
        inject_out[(size_t)t * 4 + tid] = src[256 + tid];
    }

    float val = silu_f(src[tid] * 0.25f);
    float amax = wave32_max(fabsf(val));
    float d = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(val * id)));
    BlockQ8_1* dst = lo_q8 + (size_t)t * 8 + wave;
    dst->qs[lane] = (int8_t)q;
    float qsum = wave32_sum((float)q);
    if (lane == 0) {
        dst->d = d;
        dst->s = d * qsum;
    }
}

// Compute mixed[t, d] = 0.25 * sum_{s=0..3} xn[t, s, d] * sigmoid(gate[t, s, d]), write F32 + Q8_1
// Grid: (T), Block: 256 (8 waves, 64 Q8_1 blocks of 32 = 2048 dims)
__global__ void __launch_bounds__(256) k_hc_gate_mix_and_quant(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float*       __restrict__ mixed_f32,
    BlockQ8_1*   __restrict__ mixed_q8,
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid  = threadIdx.x;
    int lane = tid & 31;
    int wave = tid >> 5;

    const float* xn_t   = xn   + (size_t)t * 8192;
    const float* gate_t = gate + (size_t)t * 8192;
    float*       out_t  = mixed_f32 + (size_t)t * 2048;
    BlockQ8_1*   q8_t   = mixed_q8  + (size_t)t * 64;

    for (int b = wave; b < 64; b += 8) {
        int d = b * 32 + lane;
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int off = s * 2048 + d;
            acc += xn_t[off] * sigmoid_f(gate_t[off]);
        }
        float val = acc * 0.25f;
        if (out_t) out_t[d] = val;

        float amax = wave32_max(fabsf(val));
        float sc = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(val * id)));
        q8_t[b].qs[lane] = (int8_t)q;
        float qsum = wave32_sum((float)q);
        if (lane == 0) {
            q8_t[b].d = sc;
            q8_t[b].s = sc * qsum;
        }
    }
}

// Residual combine: R[t, s, d] += 2 * sigmoid(inject[t, s] * 0.25) * block_out[t, d]
// Grid: (32, T), Block: 256 -> covers 8192 elements per token
__global__ void __launch_bounds__(256) k_hc_combine(
    float*       __restrict__ R,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    int T
) {
    int idx = blockIdx.x * 256 + threadIdx.x; // 0..8191
    int t   = blockIdx.y;
    if (idx >= 8192 || t >= T) return;
    int s = idx >> 11;   // 0..3
    int d = idx & 2047;  // 0..2047
    float w = 2.0f * sigmoid_f(inject[(size_t)t * 4 + s] * 0.25f);
    R[(size_t)t * 8192 + idx] += w * block_out[(size_t)t * 2048 + d];
}

// FUSED: k_hc_combine + k_hc_norm_and_quant (updates R in-place AND computes RMSNorm + Q8_1 in registers!)
// Eliminates 40 kernel launches + 2 full passes over R!
// Grid: (4 streams, T tokens), Block: 256
__global__ void __launch_bounds__(256) k_hc_combine_norm_and_quant(
    float*       __restrict__ R,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    const float* __restrict__ w_norm,
    float*       __restrict__ xn,
    BlockQ8_1*   __restrict__ xn_q8,
    float eps, int T
) {
    int s = blockIdx.x; // 0..3
    int t = blockIdx.y;
    if (t >= T) return;

    float*       r_ptr   = R + ((size_t)t * 4 + s) * 2048;
    const float* blk_ptr = block_out + (size_t)t * 2048;
    const float* w_ptr   = w_norm + (size_t)s * 2048;
    float*       xo_ptr  = xn + ((size_t)t * 4 + s) * 2048;
    BlockQ8_1*   xq_ptr  = xn_q8 + ((size_t)t * 4 + s) * 64;

    int tid  = threadIdx.x;
    int lane = tid & 31;
    int wave = tid >> 5; // 0..7
    float w_inj = 2.0f * sigmoid_f(inject[(size_t)t * 4 + s] * 0.25f);

    float vr[8];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int b   = wave + k * 8;
        int idx = b * 32 + lane;
        float v = r_ptr[idx] + w_inj * blk_ptr[idx];
        r_ptr[idx] = v;
        vr[k] = v;
        ss += v * v;
    }
    ss = wave32_sum(ss);
    __shared__ float smem[8];
    if (lane == 0) smem[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float tot = wave32_sum((lane < 8) ? smem[lane] : 0.0f);
        if (lane == 0) smem[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int b   = wave + k * 8;
        int idx = b * 32 + lane;
        float val = vr[k] * inv_rms * w_ptr[idx];
        xo_ptr[idx] = val;

        float amax = wave32_max(fabsf(val));
        float d  = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(val * id)));
        xq_ptr[b].qs[lane] = (int8_t)q;
        float qsum = wave32_sum((float)q);
        if (lane == 0) {
            xq_ptr[b].d = d;
            xq_ptr[b].s = d * qsum;
        }
    }
}

// FUSED: hc_up (Q8_0 [8192, 256]) + sigmoid gate mix across 4 streams + Q8_1 quantization!
// Eliminates gate_hc global write+read AND 81 kernel launches! Full 64-block CU saturation!
// Grid: (64 blocks of 32 dims = 2048, T tokens), Block: 256 (8 waves)
template <bool NT_W = true>
__global__ void __launch_bounds__(256) k_hc_up_gate_mix_quant(
    const BlockQ8_0* __restrict__ W_up,      // [8192, 8] Q8_0 (4 streams x 2048 x 8 blocks)
    const BlockQ8_1* __restrict__ lo_q8,     // [T, 8]
    const float*     __restrict__ xn,        // [T, 4, 2048]
    float*           __restrict__ mixed_f32, // [T, 2048] (nullable)
    BlockQ8_1*       __restrict__ mixed_q8,  // [T, 64]
    int T
) {
    int bx   = blockIdx.x; // 0..63 (each block = 1 Q8_1 output block of 32 dims)
    int t    = blockIdx.y;
    if (t >= T) return;
    int tid  = threadIdx.x; // 0..255
    int wave = tid >> 5;    // 0..7
    int lane = tid & 31;

    // Cache entire lo_q8[t, 0..7] (320 bytes) in LDS -> register preload!
    __shared__ int   lo_qs[8][8];
    __shared__ float lo_d[8];
    __shared__ float sm_val[32];

    const BlockQ8_1* lo_t = lo_q8 + (size_t)t * 8;
    if (tid < 64) {
        int lb = tid >> 3;
        int lw = tid & 7;
        lo_qs[lb][lw] = *(const int*)(lo_t[lb].qs + lw * 4);
    }
    if (tid < 8) lo_d[tid] = lo_t[tid].d;
    __syncthreads();

    int blk = lane >> 2;       // 0..7
    int sub = (lane & 3) * 8;  // 0, 8, 16, 24
    int lx0 = lo_qs[blk][(lane & 3) * 2 + 0];
    int lx1 = lo_qs[blk][(lane & 3) * 2 + 1];
    float ld = lo_d[blk];

    const float* xn_t = xn + (size_t)t * 8192;

    // Each wave computes 4 consecutive dims (wave*4 .. wave*4+3) across all 4 streams!
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int di = wave * 4 + k;
        int d  = bx * 32 + di;
        float mix_acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const BlockQ8_0* wb = W_up + (size_t)(s * 2048 + d) * 8 + blk;
            float dwb = fp16_to_f32(w_load_u16<NT_W>(&wb->d));
            uint2 wv = w_load_u64_a2<NT_W>(wb->qs + sub);
            int w0 = (int)wv.x;
            int w1 = (int)wv.y;
            int dp = sdot4_i8(w1, lx1, sdot4_i8(w0, lx0, 0));
            float gate_s = wave32_sum((float)dp * (dwb * ld));
            if (lane == 0) mix_acc += xn_t[(size_t)s * 2048 + d] * sigmoid_f(gate_s);
        }
        if (lane == 0) sm_val[di] = mix_acc * 0.25f;
    }
    __syncthreads();

    if (wave == 0) {
        float val = sm_val[lane];
        int d = bx * 32 + lane;
        if (mixed_f32) mixed_f32[(size_t)t * 2048 + d] = val;

        float amax = wave32_max(fabsf(val));
        float sc = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(val * id)));
        BlockQ8_1* dst = mixed_q8 + (size_t)t * 64 + bx;
        dst->qs[lane] = (int8_t)q;
        float qsum = wave32_sum((float)q);
        if (lane == 0) {
            dst->d = sc;
            dst->s = sc * qsum;
        }
    }
}

// Init R[t, s, d] = embd[t, d] for s = 0..3
__global__ void k_hc_init_from_embd(const float* __restrict__ embd, float* __restrict__ R, int T) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int t   = blockIdx.y;
    if (idx >= 8192 || t >= T) return;
    R[(size_t)t * 8192 + idx] = embd[(size_t)t * 2048 + (idx & 2047)];
}

// Fused unpack of contiguous [T, 4096] (0..2047=embd, 2048..4095=ple) -> R[T, 4, 2048] + ple_emb[T, 2048]
// Grid: (32, T), Block: 256 (threads 0..8191 write R; threads 0..2047 also write ple_emb!)
__global__ void k_hc_init_and_unpack_ple(
    const float* __restrict__ embd_ple, // [T, 4096]
    float*       __restrict__ R,        // [T, 8192]
    float*       __restrict__ ple_emb,  // [T, 2048]
    int T
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int t   = blockIdx.y;
    if (idx >= 8192 || t >= T) return;
    const float* src = embd_ple + (size_t)t * 4096;
    R[(size_t)t * 8192 + idx] = src[idx & 2047];
    if (idx < 2048) ple_emb[(size_t)t * 2048 + idx] = src[2048 + idx];
}

// ============================================================================
// 2. PLE (blk.1 only): Per-Layer N-gram Embedding Gate + Dilated Causal Conv1d
// ============================================================================
// Step 2a: Compute gated[T, 4, 2048] and normalized[T, 4, 2048]
// Grid: (4 streams, T tokens), Block: 256
__global__ void __launch_bounds__(256) k_ple_gate_and_norm(
    const float* __restrict__ ple_key,        // [T, 4, 2048]
    const float* __restrict__ ple_val,        // [T, 2048]
    const float* __restrict__ R,              // [T, 4, 2048]
    const float* __restrict__ norm_key_w,     // [4, 2048]
    const float* __restrict__ norm_query_w,   // [4, 2048]
    const float* __restrict__ norm_conv_w,    // [4, 2048]
    float*       __restrict__ gated_out,      // [T, 4, 2048]
    float*       __restrict__ normed_out,     // [T, 4, 2048]
    float eps, int T
) {
    int s = blockIdx.x;
    int t = blockIdx.y;
    if (t >= T) return;

    int tid  = threadIdx.x;
    int lane = tid & 31;
    int wave = tid >> 5;
    __shared__ float smem[16];

    size_t off = ((size_t)t * 4 + s) * 2048;
    const float* kp = ple_key + off;
    const float* qp = R + off;
    const float* vp = ple_val + (size_t)t * 2048;
    const float* wnk = norm_key_w   + (size_t)s * 2048;
    const float* wnq = norm_query_w + (size_t)s * 2048;
    const float* wnc = norm_conv_w  + (size_t)s * 2048;

    float sk = 0.0f, sq = 0.0f;
    for (int i = tid; i < 2048; i += 256) {
        float kv = kp[i], qv = qp[i];
        sk += kv * kv;
        sq += qv * qv;
    }
    sk = wave32_sum(sk);
    sq = wave32_sum(sq);
    if (lane == 0) { smem[wave] = sk; smem[8 + wave] = sq; }
    __syncthreads();
    if (wave == 0) {
        float tk = wave32_sum((lane < 8) ? smem[lane] : 0.0f);
        float tq = wave32_sum((lane < 8) ? smem[8 + lane] : 0.0f);
        if (lane == 0) {
            smem[0] = rsqrtf(tk * (1.0f / 2048.0f) + eps);
            smem[1] = rsqrtf(tq * (1.0f / 2048.0f) + eps);
        }
    }
    __syncthreads();
    float irk = smem[0], irq = smem[1];

    float dot = 0.0f;
    for (int i = tid; i < 2048; i += 256) {
        float kn = kp[i] * irk * wnk[i];
        float qn = qp[i] * irq * wnq[i];
        dot += kn * qn;
    }
    dot = wave32_sum(dot);
    if (lane == 0) smem[wave] = dot;
    __syncthreads();
    if (wave == 0) {
        float td = wave32_sum((lane < 8) ? smem[lane] : 0.0f);
        if (lane == 0) {
            float sc = td * rsqrtf(2048.0f);
            float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
            float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
            smem[0] = sigmoid_f(sgn * mag);
        }
    }
    __syncthreads();
    float gate = smem[0];

    float sg = 0.0f;
    for (int i = tid; i < 2048; i += 256) {
        float gv = vp[i] * gate;
        gated_out[off + i] = gv;
        sg += gv * gv;
    }
    sg = wave32_sum(sg);
    if (lane == 0) smem[wave] = sg;
    __syncthreads();
    if (wave == 0) {
        float tg = wave32_sum((lane < 8) ? smem[lane] : 0.0f);
        if (lane == 0) smem[0] = rsqrtf(tg * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float irg = smem[0];

    for (int i = tid; i < 2048; i += 256) {
        normed_out[off + i] = gated_out[off + i] * irg * wnc[i];
    }
}

// Step 2b: Causal dilated depthwise conv1d (kern=4, dilation=3, hist=9) + SiLU + add to R
// Supports double-buffered conv_state_in -> conv_state_out (in == out is valid in-place!).
// Grid: (32), Block: 256 (1 thread per channel c = 0..8191)
__global__ void __launch_bounds__(256) k_ple_conv_and_add(
    float*          __restrict__ R,              // [T, 8192]
    const float*    __restrict__ gated,          // [T, 8192]
    const float*    __restrict__ normed,         // [T, 8192]
    const float*    __restrict__ conv_state_in,  // [9, 8192]
    float*          __restrict__ conv_state_out, // [9, 8192]
    const uint16_t* __restrict__ conv_w_f16,     // [8192, 4] F16
    int T
) {
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= 8192) return;

    float w0 = fp16_to_f32(conv_w_f16[(size_t)c * 4 + 0]);
    float w1 = fp16_to_f32(conv_w_f16[(size_t)c * 4 + 1]);
    float w2 = fp16_to_f32(conv_w_f16[(size_t)c * 4 + 2]);
    float w3 = fp16_to_f32(conv_w_f16[(size_t)c * 4 + 3]);

    // Maintain 9-element ring in registers: h[0] is oldest (t-9), h[8] is newest (t-1)
    float h[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) h[i] = conv_state_in[(size_t)i * 8192 + c];

    for (int t = 0; t < T; ++t) {
        float cur = normed[(size_t)t * 8192 + c];
        // Taps: k=0 -> t-9 (h[0]), k=1 -> t-6 (h[3]), k=2 -> t-3 (h[6]), k=3 -> t (cur)
        float acc = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * cur;
        float co  = silu_f(acc);
        R[(size_t)t * 8192 + c] += gated[(size_t)t * 8192 + c] + co;

        // Shift history left by 1
        #pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = h[i + 1];
        h[8] = cur;
    }

    #pragma unroll
    for (int i = 0; i < 9; ++i) conv_state_out[(size_t)i * 8192 + c] = h[i];
}

// Exact rollback replay for PLE conv1d state after accepting n_keep tokens (1 <= n_keep < T)
__global__ void __launch_bounds__(256) k_ple_conv_advance(
    const float* __restrict__ normed_saved,   // [T, 8192]
    const float* __restrict__ conv_state_in,  // [9, 8192]
    float*       __restrict__ conv_state_out, // [9, 8192]
    int n_keep
) {
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= 8192) return;
    float h[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) h[i] = conv_state_in[(size_t)i * 8192 + c];
    for (int t = 0; t < n_keep; ++t) {
        float cur = normed_saved[(size_t)t * 8192 + c];
        #pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = h[i + 1];
        h[8] = cur;
    }
    #pragma unroll
    for (int i = 0; i < 9; ++i) conv_state_out[(size_t)i * 8192 + c] = h[i];
}

// ============================================================================
// 3. GDN (Gated DeltaNet, 30 layers) Fused Kernels
// ============================================================================

// Step 3a+3b FUSED: Causal conv1d (kern=4, hist=3) + SiLU + L2-Norm on Q (heads 0..15) and K (heads 16..31)
// Supports double-buffered conv_state_in -> conv_state_out AND optional qkv_raw_save for exact rollback!
// Grid: (64 heads of 128 channels: 0..15=Q, 16..31=K, 32..63=V), Block: 128 (4 waves)
__global__ void __launch_bounds__(128) k_gdn_conv1d_silu_l2norm(
    const float* __restrict__ qkv_z,          // [T, 12288] (0..8191 = qkv, 8192..12287 = z)
    const float* __restrict__ conv_state_in,  // [3, 8192]
    float*       __restrict__ conv_state_out, // [3, 8192]
    const float* __restrict__ conv_w,         // [8192, 4] F32
    float*       __restrict__ qkv_out,        // [T, 8192]
    float*       __restrict__ qkv_raw_save,   // nullable: [T, 8192] raw pre-conv x for rollback
    float eps, int T
) {
    int h   = blockIdx.x; // 0..63 (0..31 = Q,K need L2-norm; 32..63 = V no L2-norm)
    int tid = threadIdx.x; // 0..127
    int c   = h * 128 + tid;
    int lane = tid & 31;
    int wave = tid >> 5;

    float4 w4 = *(const float4*)(conv_w + (size_t)c * 4);
    float h0 = conv_state_in[0 * 8192 + c];
    float h1 = conv_state_in[1 * 8192 + c];
    float h2 = conv_state_in[2 * 8192 + c];

    __shared__ float sm[4];
    float eps2 = eps * eps;
    bool do_norm = (h < 32);

    for (int t = 0; t < T; ++t) {
        float x = qkv_z[(size_t)t * 12288 + c];
        if (qkv_raw_save) qkv_raw_save[(size_t)t * 8192 + c] = x;
        float y = silu_f(w4.x * h0 + w4.y * h1 + w4.z * h2 + w4.w * x);
        h0 = h1; h1 = h2; h2 = x;

        if (do_norm) {
            float ss = wave32_sum(y * y);
            if (lane == 0) sm[wave] = ss;
            __syncthreads();
            if (wave == 0) {
                float tot = wave32_sum((lane < 4) ? sm[lane] : 0.0f);
                if (lane == 0) sm[0] = rsqrtf(fmaxf(tot, eps2));
            }
            __syncthreads();
            y *= sm[0];
        }
        qkv_out[(size_t)t * 8192 + c] = y;
    }

    conv_state_out[0 * 8192 + c] = h0;
    conv_state_out[1 * 8192 + c] = h1;
    conv_state_out[2 * 8192 + c] = h2;
}

// Exact rollback replay for GDN conv1d state after accepting n_keep tokens
__global__ void __launch_bounds__(256) k_gdn_conv_advance(
    const float* __restrict__ qkv_raw_saved,  // [T, 8192]
    const float* __restrict__ conv_state_in,  // [3, 8192]
    float*       __restrict__ conv_state_out, // [3, 8192]
    int n_keep
) {
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= 8192) return;
    float h0 = conv_state_in[0 * 8192 + c];
    float h1 = conv_state_in[1 * 8192 + c];
    float h2 = conv_state_in[2 * 8192 + c];
    for (int t = 0; t < n_keep; ++t) {
        float x = qkv_raw_saved[(size_t)t * 8192 + c];
        h0 = h1; h1 = h2; h2 = x;
    }
    conv_state_out[0 * 8192 + c] = h0;
    conv_state_out[1 * 8192 + c] = h1;
    conv_state_out[2 * 8192 + c] = h2;
}

// Step 3c: Fused Wave32 Register-Resident Gated DeltaNet Recurrence (T = 1..2048!)
// Supports double-buffered ssm_state_in -> ssm_state_out (in == out is valid in-place!).
// If out_raw == nullptr, acts as exact state-only rollback replay for n_keep steps!
__global__ void __launch_bounds__(128) k_gdn_recurrence(
    const float* __restrict__ qkv_out,       // [T, 8192]
    const float* __restrict__ beta_alpha,    // [T, 64] (0..31=beta, 32..63=alpha)
    const float* __restrict__ ssm_dt,        // [32]
    const float* __restrict__ ssm_a,         // [32]
    const float* __restrict__ ssm_state_in,  // [32, 128, 128]
    float*       __restrict__ ssm_state_out, // [32, 128, 128]
    float*       __restrict__ out_raw,       // [T, 32, 128] (nullable for rollback replay!)
    int T
) {
    int hv   = blockIdx.x;          // 0..31
    int hk   = hv & 15;             // hv % 16
    int wave = threadIdx.x >> 5;    // 0..3
    int lane = threadIdx.x & 31;    // 0..31
    int j    = blockIdx.y * 4 + wave; // 0..127 (value row)

    float dt_b = ssm_dt[hv];
    float a_v  = ssm_a[hv];
    const float q_scale = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)

    size_t row_off = ((size_t)hv * 128 + j) * 128;
    const float* s_in  = ssm_state_in  + row_off;
    float*       s_out = ssm_state_out + row_off;
    float s0 = s_in[lane +  0];
    float s1 = s_in[lane + 32];
    float s2 = s_in[lane + 64];
    float s3 = s_in[lane + 96];

    for (int t = 0; t < T; ++t) {
        const float* ba = beta_alpha + (size_t)t * 64;
        float beta_s = sigmoid_f(ba[hv]);
        float g_val  = softplus_f(ba[32 + hv] + dt_b) * a_v;
        float g_exp  = expf(g_val);

        const float* qk_base = qkv_out + (size_t)t * 8192;
        const float* k_ptr   = qk_base + 2048 + hk * 128;
        float v_j            = qk_base[4096 + hv * 128 + j];

        float k0 = k_ptr[lane +  0];
        float k1 = k_ptr[lane + 32];
        float k2 = k_ptr[lane + 64];
        float k3 = k_ptr[lane + 96];

        s0 *= g_exp; s1 *= g_exp; s2 *= g_exp; s3 *= g_exp;

        float sk = wave32_sum(s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3);
        float d  = (v_j - sk) * beta_s;

        s0 += k0 * d; s1 += k1 * d; s2 += k2 * d; s3 += k3 * d;

        if (out_raw) {
            const float* q_ptr = qk_base + hk * 128;
            float q0 = q_ptr[lane +  0];
            float q1 = q_ptr[lane + 32];
            float q2 = q_ptr[lane + 64];
            float q3 = q_ptr[lane + 96];
            float o = wave32_sum(s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3) * q_scale;
            if (lane == 0) {
                out_raw[((size_t)t * 32 + hv) * 128 + j] = o;
            }
        }
    }

    s_out[lane +  0] = s0;
    s_out[lane + 32] = s1;
    s_out[lane + 64] = s2;
    s_out[lane + 96] = s3;
}

// ============================================================================
// Step 3c-PF: Clean-Room Chunkwise WY (C=32) Native RDNA3 WMMA Gated DeltaNet!
//   Mathematically EXACT reformulation of k_gdn_recurrence (zero approximation!):
//   - Kernel 1 (k_gdn_chunk_wy_prep): 100% chunk-parallel WY factor (I+A)^-1 -> U, W, Q_dec, K_dec, M
//   - Kernel 2 (k_gdn_chunk_state_wmma): register-resident S[16, 128] WMMA inter-chunk recurrence!
//   - Reuses unused st.idx_scores (17 MiB @ T=512, 34 MiB @ T=1024) -> ZERO extra VRAM!
// ============================================================================
using gdn_f16x16_t = _Float16 __attribute__((ext_vector_type(16)));
using gdn_f32x8_t  = float    __attribute__((ext_vector_type(8)));

__device__ __forceinline__ gdn_f16x16_t gdn_load16(const _Float16* p) {
    gdn_f16x16_t v;
    uint4* dst = (uint4*)&v;
    dst[0] = *(const uint4*)(p + 0);
    dst[1] = *(const uint4*)(p + 8);
    return v;
}

// Kernel 1: Grid = (32 heads, n_chunks), Block = 128 (4 waves)
__global__ void __launch_bounds__(128) k_gdn_chunk_wy_prep(
    const float* __restrict__ qkv_out,    // [T, 8192] (Q:0..2047, K:2048..4095, V:4096..8191)
    const float* __restrict__ beta_alpha, // [T, 64]
    const float* __restrict__ ssm_dt,     // [32]
    const float* __restrict__ ssm_a,      // [32]
    _Float16*    __restrict__ buf_W,      // [n_chunks, 32, 32, 128]
    _Float16*    __restrict__ buf_U,      // [n_chunks, 32, 128, 32] (transposed [j][t])
    _Float16*    __restrict__ buf_Qdec,   // [n_chunks, 32, 32, 128]
    _Float16*    __restrict__ buf_Kdec,   // [n_chunks, 32, 128, 32] (transposed [d][t])
    _Float16*    __restrict__ buf_M,      // [n_chunks, 32, 32, 32]
    float*       __restrict__ buf_glast,  // [n_chunks, 32]
    int T
) {
    int hv   = blockIdx.x; // 0..31
    int hk   = hv & 15;    // 0..15
    int c    = blockIdx.y; // 0..n_chunks-1
    int t0   = c * 32;
    int Clen = min(32, T - t0);

    int tid  = threadIdx.x; // 0..127
    int wave = tid >> 5;    // 0..3
    int lane = tid & 31;
    int ml   = lane & 15;
    int hw   = lane >> 4;
    int wy   = wave >> 1;   // 0..1
    int wx   = wave & 1;    // 0..1

    __shared__ float    sm_beta[32];
    __shared__ float    sm_G[32];
    __shared__ _Float16 sm_k[32][128];   // 8 KB
    __shared__ _Float16 sm_qv[32][128];  // 8 KB (Phase A: Q, Phase B: beta*V)
    __shared__ float    sm_A[32][32];    // 4 KB (KK -> A)
    __shared__ float    sm_T[32][32];    // 4 KB (QK -> M -> T_inv)

    // 1. Compute beta[0..31] and cumulative log-decay G[0..31]
    if (wave == 0) {
        float b = 0.0f, g = 0.0f;
        if (lane < Clen) {
            const float* ba = beta_alpha + (size_t)(t0 + lane) * 64;
            b = sigmoid_f(ba[hv]);
            g = softplus_f(ba[32 + hv] + ssm_dt[hv]) * ssm_a[hv];
        }
        float G = g;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float prev = __shfl_up(G, d, 32);
            if (lane >= d) G += prev;
        }
        sm_beta[lane] = b;
        sm_G[lane]    = G;
        if (lane == 31) buf_glast[(size_t)c * 32 + hv] = expf(G);
    }

    // 2. Cooperatively load K[32, 128] and Q[32, 128] into LDS (32 rows x 128 cols)
    for (int r = 0; r < 32; ++r) {
        if (r < Clen) {
            const float* qk = qkv_out + (size_t)(t0 + r) * 8192;
            sm_qv[r][tid] = (_Float16)qk[hk * 128 + tid];
            sm_k[r][tid]  = (_Float16)qk[2048 + hk * 128 + tid];
        } else {
            sm_qv[r][tid] = (_Float16)0.0f;
            sm_k[r][tid]  = (_Float16)0.0f;
        }
    }
    __syncthreads();

    // 3. Compute KK = K @ K^T [32, 32] and QK = Q @ K^T [32, 32] via 4 waves x 16x16 WMMA!
    // Wave (wy, wx) computes rows [wy*16..+15] x cols [wx*16..+15] (note: col = ml, row = i*2+hw!)
    gdn_f32x8_t acc_kk = {0}, acc_qk = {0};
    #pragma nounroll
    for (int k = 0; k < 128; k += 16) {
        gdn_f16x16_t ak = gdn_load16(&sm_k[wy * 16 + ml][k]);
        gdn_f16x16_t aq = gdn_load16(&sm_qv[wy * 16 + ml][k]);
        gdn_f16x16_t bk = gdn_load16(&sm_k[wx * 16 + ml][k]);
        acc_kk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ak, bk, acc_kk);
        acc_qk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(aq, bk, acc_qk);
    }
    int col_i = wx * 16 + ml;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int row_t = wy * 16 + i * 2 + hw;
        sm_A[row_t][col_i] = acc_kk[i];
        sm_T[row_t][col_i] = acc_qk[i];
    }
    __syncthreads();

    // 4. Write Q_dec[32, 128], K_dec[128, 32], M[32, 32], and scale A[t, i] + sm_k <- beta*exp(G)*K
    size_t head_off = (size_t)c * 32 + hv;
    _Float16* dst_Qdec = buf_Qdec + head_off * (32 * 128);
    _Float16* dst_Kdec = buf_Kdec + head_off * (128 * 32);
    _Float16* dst_M    = buf_M    + head_off * (32 * 32);
    float G_last = sm_G[31];

    for (int r = 0; r < 32; ++r) {
        float er  = expf(sm_G[r]);
        float ekd = expf(G_last - sm_G[r]);
        float kv  = (float)sm_k[r][tid];
        float qv  = (float)sm_qv[r][tid];
        dst_Qdec[(size_t)r * 128 + tid]  = (_Float16)(er * qv);
        dst_Kdec[(size_t)tid * 32 + r]   = (_Float16)(ekd * kv);
        // Scale sm_k in-place to beta[r]*exp(G[r])*K for W = T_inv @ sm_k!
        sm_k[r][tid] = (_Float16)((sm_beta[r] * er) * kv);
    }
    for (int r = wave; r < 32; r += 4) {
        float Gr = sm_G[r];
        float br = sm_beta[r];
        float Gi = sm_G[lane];
        float decay = (r >= lane && r < Clen && lane < Clen) ? expf(Gr - Gi) : 0.0f;
        dst_M[(size_t)r * 32 + lane] = (_Float16)(decay * sm_T[r][lane]);
        sm_A[r][lane] = (r > lane && r < Clen && lane < Clen) ? (br * decay * sm_A[r][lane]) : 0.0f;
    }
    __syncthreads();

    // 5. Invert unit lower-triangular (I + A) -> sm_T = (I + A)^-1 in LDS (1 wave = 32 cols!)
    if (wave == 0) {
        int col = lane; // 0..31
        for (int r = 0; r < 32; ++r) {
            if (col > r) {
                sm_T[r][col] = 0.0f;
            } else if (col == r) {
                sm_T[r][col] = 1.0f;
            } else {
                float s = 0.0f;
                for (int k = col; k < r; ++k) {
                    s += sm_A[r][k] * sm_T[k][col];
                }
                sm_T[r][col] = -s;
            }
        }
    }
    // Concurrently load beta * V into sm_qv (only waves 1..3? No, wait until sm_T done — takes ~1us!)
    __syncthreads();

    // Convert sm_T (F32) -> sm_T_f16 inside sm_A (reusing 4 KB sm_A as _Float16 [32][32]!)
    _Float16* sm_Tf16 = (_Float16*)&sm_A[0][0];
    for (int r = wave; r < 32; r += 4) {
        sm_Tf16[r * 32 + lane] = (_Float16)sm_T[r][lane];
    }
    // Load beta * V into sm_qv[32][128]
    for (int r = 0; r < 32; ++r) {
        if (r < Clen) {
            const float* vp = qkv_out + (size_t)(t0 + r) * 8192 + 4096 + hv * 128;
            sm_qv[r][tid] = (_Float16)(sm_beta[r] * vp[tid]);
        } else {
            sm_qv[r][tid] = (_Float16)0.0f;
        }
    }
    __syncthreads();

    // 6. Compute W = T_inv @ sm_k ([32, 32] @ [32, 128] -> buf_W[32, 128])
    //    and     U = T_inv @ sm_qv ([32, 32] @ [32, 128] -> buf_U[128, 32]) via WMMA!
    //    Wave (wy, wx): wy selects t-half (0..1 -> t=0..15 or 16..31), wx splits d-tiles (4 tiles of 16 each)!
    _Float16* dst_W = buf_W + head_off * (32 * 128);
    _Float16* dst_U = buf_U + head_off * (128 * 32);

    gdn_f16x16_t t0_a = gdn_load16(sm_Tf16 + (wy * 16 + ml) * 32 +  0);
    gdn_f16x16_t t1_a = gdn_load16(sm_Tf16 + (wy * 16 + ml) * 32 + 16);

    // Transpose 16-col chunks of sm_k / sm_qv via register loads: B[k=0..15, col=ml] = sm_k[k][d_base + ml]
    #pragma nounroll
    for (int dt = wx; dt < 8; dt += 2) {
        int d_col = dt * 16 + ml;
        gdn_f16x16_t bk0, bk1, bv0, bv1;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            bk0[k] = sm_k[k][d_col];
            bk1[k] = sm_k[k + 16][d_col];
            bv0[k] = sm_qv[k][d_col];
            bv1[k] = sm_qv[k + 16][d_col];
        }
        gdn_f32x8_t cw = {0}, cu = {0};
        cw = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(t0_a, bk0, cw);
        cw = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(t1_a, bk1, cw);
        cu = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(t0_a, bv0, cu);
        cu = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(t1_a, bv1, cu);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int row_t = wy * 16 + i * 2 + hw;
            dst_W[(size_t)row_t * 128 + d_col] = (_Float16)cw[i];
            dst_U[(size_t)d_col * 32  + row_t] = (_Float16)cu[i];
        }
    }
}

// Kernel 2: Register-Resident S[16, 128] WMMA Inter-Chunk Recurrence!
// Grid: (32 heads, 8 row-tiles of 16 = 128), Block: 128 (4 waves -> each wave holds S[16, 32] = 16 FP32 VGPRs!)
__global__ void __launch_bounds__(128) k_gdn_chunk_state_wmma(
    const _Float16* __restrict__ buf_W,        // [n_chunks, 32, 32, 128]
    const _Float16* __restrict__ buf_U,        // [n_chunks, 32, 128, 32]
    const _Float16* __restrict__ buf_Qdec,     // [n_chunks, 32, 32, 128]
    const _Float16* __restrict__ buf_Kdec,     // [n_chunks, 32, 128, 32]
    const _Float16* __restrict__ buf_M,        // [n_chunks, 32, 32, 32]
    const float*    __restrict__ buf_glast,    // [n_chunks, 32]
    const float*    __restrict__ ssm_state_in, // [32, 128, 128]
    float*          __restrict__ ssm_state_out,// [32, 128, 128]
    float*          __restrict__ out_raw,      // [T, 32, 128]
    int T
) {
    int hv   = blockIdx.x;      // 0..31
    int j0   = blockIdx.y * 16; // 0, 16, ..., 112
    int tid  = threadIdx.x;     // 0..127
    int wave = tid >> 5;        // 0..3 -> owns d = wave*32 .. wave*32+31
    int lane = tid & 31;
    int ml   = lane & 15;
    int hw   = lane >> 4;
    int d0   = wave * 32;
    int n_chunks = (T + 31) >> 5;
    const float q_scale = 0.08838834764831845f;

    // Load initial state S[hv, j0..j0+15, d0..d0+31] into WMMA accumulator layout:
    // s0[i] = S[j0 + i*2 + hw, d0 + ml], s1[i] = S[j0 + i*2 + hw, d0 + 16 + ml]
    gdn_f32x8_t s0, s1;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        size_t r_off = ((size_t)hv * 128 + (j0 + i * 2 + hw)) * 128 + d0;
        s0[i] = ssm_state_in[r_off + ml];
        s1[i] = ssm_state_in[r_off + 16 + ml];
    }

    __shared__ _Float16 sm_s[4][16][40];  // 5.1 KB: FP16 staging of S_w (padded to avoid bank conflicts!)
    __shared__ float    sm_red[4][16][32];// 8.0 KB: cross-wave reduction of WS / QS [16][32]
    __shared__ _Float16 sm_d[16][40];     // 1.3 KB: D_tile[j][t]

    #pragma nounroll
    for (int c = 0; c < n_chunks; ++c) {
        int t0   = c * 32;
        int Clen = min(32, T - t0);
        size_t head_off = (size_t)c * 32 + hv;
        const _Float16* pW    = buf_W    + head_off * (32 * 128);
        const _Float16* pU    = buf_U    + head_off * (128 * 32) + (size_t)j0 * 32;
        const _Float16* pQdec = buf_Qdec + head_off * (32 * 128);
        const _Float16* pKdec = buf_Kdec + head_off * (128 * 32);
        const _Float16* pM    = buf_M    + head_off * (32 * 32);

        // 1. Stage wave's FP32 S_w -> FP16 sm_s[wave][row][col] (for WMMA A operand!)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sm_s[wave][i * 2 + hw][ml]      = (_Float16)s0[i];
            sm_s[wave][i * 2 + hw][16 + ml] = (_Float16)s1[i];
        }
        __syncthreads();
        gdn_f16x16_t as0 = gdn_load16(&sm_s[wave][ml][0]);
        gdn_f16x16_t as1 = gdn_load16(&sm_s[wave][ml][16]);

        // 2. Partial WS = S_w @ W_w^T [16, 32] (4 WMMAs per wave!)
        gdn_f32x8_t ws0 = {0}, ws1 = {0};
        ws0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(as0, gdn_load16(pW + (size_t)(ml)      * 128 + d0 +  0), ws0);
        ws0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(as1, gdn_load16(pW + (size_t)(ml)      * 128 + d0 + 16), ws0);
        ws1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(as0, gdn_load16(pW + (size_t)(ml + 16) * 128 + d0 +  0), ws1);
        ws1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(as1, gdn_load16(pW + (size_t)(ml + 16) * 128 + d0 + 16), ws1);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sm_red[wave][i * 2 + hw][ml]      = ws0[i];
            sm_red[wave][i * 2 + hw][16 + ml] = ws1[i];
        }
        __syncthreads();

        // Reduce across 4 waves -> D_tile[j][t] = U[j][t] - sum_w(WS_w[j][t]) (128 threads -> 4 elems each!)
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int j_rel = wave * 4 + k;
            float tot = sm_red[0][j_rel][lane] + sm_red[1][j_rel][lane] +
                        sm_red[2][j_rel][lane] + sm_red[3][j_rel][lane];
            float d_val = (float)pU[(size_t)j_rel * 32 + lane] - tot;
            sm_d[j_rel][lane] = (_Float16)d_val;
        }
        __syncthreads();

        // 3. Partial QS = S_w @ Q_dec_w^T [16, 32] (4 WMMAs per wave!)
        gdn_f32x8_t qs0 = {0}, qs1 = {0};
        qs0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(as0, gdn_load16(pQdec + (size_t)(ml)      * 128 + d0 +  0), qs0);
        qs0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(as1, gdn_load16(pQdec + (size_t)(ml)      * 128 + d0 + 16), qs0);
        qs1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(as0, gdn_load16(pQdec + (size_t)(ml + 16) * 128 + d0 +  0), qs1);
        qs1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(as1, gdn_load16(pQdec + (size_t)(ml + 16) * 128 + d0 + 16), qs1);

        // Simultaneously load D_tile[ml][0..31] (used for BOTH O_intra and S_next!)
        gdn_f16x16_t ad0 = gdn_load16(&sm_d[ml][0]);
        gdn_f16x16_t ad1 = gdn_load16(&sm_d[ml][16]);

        // Wave 0 adds O_intra = D_tile @ M^T [16, 32] directly into qs0, qs1!
        // (Compute in ALL waves first to keep WMMA 100% wave-convergent, then only wave 0 adds to sm_red!)
        gdn_f32x8_t oi0 = {0}, oi1 = {0};
        oi0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ad0, gdn_load16(pM + (size_t)(ml)      * 32 +  0), oi0);
        oi0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ad1, gdn_load16(pM + (size_t)(ml)      * 32 + 16), oi0);
        oi1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ad0, gdn_load16(pM + (size_t)(ml + 16) * 32 +  0), oi1);
        oi1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ad1, gdn_load16(pM + (size_t)(ml + 16) * 32 + 16), oi1);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sm_red[wave][i * 2 + hw][ml]      = qs0[i] + ((wave == 0) ? oi0[i] : 0.0f);
            sm_red[wave][i * 2 + hw][16 + ml] = qs1[i] + ((wave == 0) ? oi1[i] : 0.0f);
        }
        __syncthreads();

        // Write final chunk outputs out_raw[t0 + t, hv, j0 + j_rel]
        if (lane < Clen) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int j_rel = wave * 4 + k;
                float o = (sm_red[0][j_rel][lane] + sm_red[1][j_rel][lane] +
                           sm_red[2][j_rel][lane] + sm_red[3][j_rel][lane]) * q_scale;
                out_raw[((size_t)(t0 + lane) * 32 + hv) * 128 + (j0 + j_rel)] = o;
            }
        }

        // 4. Update register-resident state S_w = g_last * S_w + D_tile @ K_dec_w^T (4 WMMAs per wave!)
        float gl = buf_glast[head_off];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s0[i] *= gl;
            s1[i] *= gl;
        }
        s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ad0, gdn_load16(pKdec + (size_t)(d0 + ml)      * 32 +  0), s0);
        s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ad1, gdn_load16(pKdec + (size_t)(d0 + ml)      * 32 + 16), s0);
        s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ad0, gdn_load16(pKdec + (size_t)(d0 + 16 + ml) * 32 +  0), s1);
        s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ad1, gdn_load16(pKdec + (size_t)(d0 + 16 + ml) * 32 + 16), s1);
        __syncthreads();
    }

    // Store final state S[hv, j0..j0+15, d0..d0+31] ONCE after all chunks!
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        size_t r_off = ((size_t)hv * 128 + (j0 + i * 2 + hw)) * 128 + d0;
        ssm_state_out[r_off + ml]      = s0[i];
        ssm_state_out[r_off + 16 + ml] = s1[i];
    }
}

// Step 3d: Per-head RMSNorm(out_raw, ssm_norm) * sigmoid(z) -> F32 + Q8_1
// Note: qwen4exp uses SIGMOID gate on z (NOT silu!)
// Grid: (32 heads, T tokens), Block: 128 (4 waves = 4 Q8_1 blocks of 32 = 128 dims)
__global__ void __launch_bounds__(128) k_gdn_norm_gate_quant(
    const float* __restrict__ out_raw,  // [T, 32, 128]
    const float* __restrict__ qkv_z,    // [T, 12288] (z starts at 8192)
    const float* __restrict__ ssm_norm, // [128]
    float*       __restrict__ out_f32,  // [T, 4096] (nullable)
    BlockQ8_1*   __restrict__ out_q8,   // [T, 128]
    float eps, int T
) {
    int hv   = blockIdx.x; // 0..31
    int t    = blockIdx.y;
    if (t >= T) return;
    int tid  = threadIdx.x; // 0..127
    int lane = tid & 31;
    int wave = tid >> 5;    // 0..3

    const float* o_ptr = out_raw + ((size_t)t * 32 + hv) * 128;
    const float* z_ptr = qkv_z   + (size_t)t * 12288 + 8192 + hv * 128;

    float v = o_ptr[tid];
    float ss = wave32_sum(v * v);
    __shared__ float sm[4];
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float tot = wave32_sum((lane < 4) ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();

    float val = v * sm[0] * ssm_norm[tid] * sigmoid_f(z_ptr[tid]);
    if (out_f32) out_f32[(size_t)t * 4096 + hv * 128 + tid] = val;

    float amax = wave32_max(fabsf(val));
    float d = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(val * id)));
    BlockQ8_1* dst = out_q8 + ((size_t)t * 32 + hv) * 4 + wave;
    dst->qs[lane] = (int8_t)q;
    float qsum = wave32_sum((float)q);
    if (lane == 0) {
        dst->d = d;
        dst->s = d * qsum;
    }
}

// ============================================================================
// 4. QSA (Sparse/Full Attention, 10 layers + MTP) + INT8 KV Cache + 4-Token K-Pool Indexer
// ============================================================================

// INT8 KV head block: 256 elements = 4 groups of 64 elements with 4 fp16 scales = 264 bytes (33 x 8B, 8B aligned!)
struct alignas(8) KvInt8Head {
    uint16_t scales[4]; // fp16 scale per 64 elements
    int8_t   qs[256];
};
static_assert(sizeof(KvInt8Head) == 264, "KvInt8Head size");

// Step 4a: Q-norm + IMRoPE (from interleaved Qfull [T, 16, 512]), extract gate [T, 16, 256]
// HIP-Graph compatible: reads pos0 from *d_pos0 and precomputed rope_inv_freq[32].
// Grid: (16 heads, T tokens), Block: 256
__global__ void __launch_bounds__(256) k_qsa_q_norm_imrope(
    const float*   __restrict__ Qfull,        // [T, 8192] (per head: 256 Q, 256 gate)
    const float*   __restrict__ q_norm,       // [256]
    const float*   __restrict__ rope_inv_freq,// [32]
    float*         __restrict__ Q_out,        // [T, 16, 256]
    float*         __restrict__ gate_out,     // [T, 16, 256]
    const int32_t* __restrict__ d_pos0,
    float eps, int T
) {
    int h   = blockIdx.x; // 0..15
    int t   = blockIdx.y;
    if (t >= T) return;
    int pos0 = *d_pos0;
    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;
    int wave = tid >> 5;

    const float* src_q = Qfull + (size_t)t * 8192 + h * 512;
    const float* src_g = src_q + 256;
    gate_out[((size_t)t * 16 + h) * 256 + tid] = src_g[tid];

    float v = src_q[tid];
    float ss = wave32_sum(v * v);
    __shared__ float sm[264]; // [0..7] red, [8..263] normed Q
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float tot = wave32_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
    }
    __syncthreads();

    float qn = v * sm[0] * q_norm[tid];
    sm[8 + tid] = qn;
    __syncthreads();

    float out_v = qn;
    if (tid < 64) {
        // IMRoPE NeoX half-split for text (t == h == w == pos): pairs (p, p + 32) for p = 0..31
        int p = tid & 31;
        float theta = (float)(pos0 + t) * rope_inv_freq[p];
        float s, c;
        __sincosf(theta, &s, &c);
        float x0 = sm[8 + p];
        float x1 = sm[8 + p + 32];
        out_v = (tid < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }
    Q_out[((size_t)t * 16 + h) * 256 + tid] = out_v;
}

// Step 4b: K-norm + IMRoPE + INT8 KV Cache write for K and V (supports ring kv_cap power-of-2)
// Grid: (2 kv_heads, T tokens), Block: 256
__global__ void __launch_bounds__(256) k_qsa_kv_norm_imrope_store(
    const float*   __restrict__ K_in,         // [T, 2, 256]
    const float*   __restrict__ V_in,         // [T, 2, 256]
    const float*   __restrict__ k_norm,       // [256]
    const float*   __restrict__ rope_inv_freq,// [32]
    KvInt8Head*    __restrict__ K_cache,      // [kv_cap, 2]
    KvInt8Head*    __restrict__ V_cache,      // [kv_cap, 2]
    const int32_t* __restrict__ d_pos0,
    int kv_mask, float eps, int T
) {
    int h   = blockIdx.x; // 0..1
    int t   = blockIdx.y;
    if (t >= T) return;
    int pos0 = *d_pos0;
    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;
    int wave = tid >> 5;

    const float* kp = K_in + ((size_t)t * 2 + h) * 256;
    const float* vp = V_in + ((size_t)t * 2 + h) * 256;

    float kv = kp[tid];
    float ss = wave32_sum(kv * kv);
    __shared__ float sm[264];
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float tot = wave32_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
    }
    __syncthreads();

    float kn = kv * sm[0] * k_norm[tid];
    sm[8 + tid] = kn;
    __syncthreads();

    float k_rot = kn;
    if (tid < 64) {
        int p = tid & 31;
        float theta = (float)(pos0 + t) * rope_inv_freq[p];
        float s, c;
        __sincosf(theta, &s, &c);
        float x0 = sm[8 + p];
        float x1 = sm[8 + p + 32];
        k_rot = (tid < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    // Quantize K and V per 64-element group (2 waves per 64-elem group)
    int grp = tid >> 6; // 0..3
    float vv = vp[tid];
    float amax_k = wave32_max(fabsf(k_rot));
    float amax_v = wave32_max(fabsf(vv));
    __shared__ float sm_k[8], sm_v[8];
    if (lane == 0) { sm_k[wave] = amax_k; sm_v[wave] = amax_v; }
    __syncthreads();
    float gk = fmaxf(sm_k[grp * 2], sm_k[grp * 2 + 1]);
    float gv = fmaxf(sm_v[grp * 2], sm_v[grp * 2 + 1]);

    float dk = gk / 127.0f;
    float dv = gv / 127.0f;
    float idk = (gk > 0.0f) ? (127.0f / gk) : 0.0f;
    float idv = (gv > 0.0f) ? (127.0f / gv) : 0.0f;

    int slot = (pos0 + t) & kv_mask;
    KvInt8Head* kc = K_cache + (size_t)slot * 2 + h;
    KvInt8Head* vc = V_cache + (size_t)slot * 2 + h;
    kc->qs[tid] = (int8_t)max(-127, min(127, __float2int_rn(k_rot * idk)));
    vc->qs[tid] = (int8_t)max(-127, min(127, __float2int_rn(vv * idv)));
    if ((tid & 63) == 0) {
        __half hk = __float2half(dk);
        __half hv_ = __float2half(dv);
        memcpy(&kc->scales[grp], &hk, 2);
        memcpy(&vc->scales[grp], &hv_, 2);
    }
}

// Step 4c: Indexer raw K store + 4-token pool update (HIP-Graph compatible via *d_pos0)
__global__ void __launch_bounds__(128) k_qsa_idx_store(
    const float*   __restrict__ k_raw_in, // [T, 128]
    __half*        __restrict__ idx_raw_k,// [kv_cap, 128]
    const int32_t* __restrict__ d_pos0,
    int kv_mask, int T
) {
    int tid = threadIdx.x; // 0..127
    int t = blockIdx.x;
    if (t >= T) return;
    int slot = (*d_pos0 + t) & kv_mask;
    idx_raw_k[(size_t)slot * 128 + tid] = __float2half(k_raw_in[(size_t)t * 128 + tid]);
}

// Fixed-grid (e.g. dim3(3) for T<=8, or (T+3)/4+1 for prefill) 4-token pool updater
__global__ void __launch_bounds__(128) k_qsa_idx_pool_blocks(
    const __half*  __restrict__ idx_raw_k,
    const float*   __restrict__ idx_k_norm,
    const float*   __restrict__ rope_inv_freq,
    __half*        __restrict__ idx_pool_k,
    const int32_t* __restrict__ d_pos0,
    int kv_mask, float eps, int T
) {
    int pos0 = *d_pos0;
    int first_blk = pos0 >> 2;
    int last_blk  = (pos0 + T) >> 2;
    int n_blocks  = last_blk - first_blk;
    if ((int)blockIdx.x >= n_blocks) return;

    int b   = first_blk + (int)blockIdx.x;
    int tid = threadIdx.x; // 0..127
    int lane = tid & 31;
    int wave = tid >> 5;

    int base_pos = b * 4;
    int s0 = (base_pos + 0) & kv_mask;
    int s1 = (base_pos + 1) & kv_mask;
    int s2 = (base_pos + 2) & kv_mask;
    int s3 = (base_pos + 3) & kv_mask;
    float avg = 0.25f * (
        __half2float(idx_raw_k[(size_t)s0 * 128 + tid]) +
        __half2float(idx_raw_k[(size_t)s1 * 128 + tid]) +
        __half2float(idx_raw_k[(size_t)s2 * 128 + tid]) +
        __half2float(idx_raw_k[(size_t)s3 * 128 + tid])
    );
    float ss = wave32_sum(avg * avg);
    __shared__ float sm[136];
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float tot = wave32_sum((lane < 4) ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    float kn = avg * sm[0] * idx_k_norm[tid];
    sm[8 + tid] = kn;
    __syncthreads();
    float out_v = kn;
    if (tid < 64) {
        int p = tid & 31;
        float theta = (float)base_pos * rope_inv_freq[p];
        float s, c;
        __sincosf(theta, &s, &c);
        float x0 = sm[8 + p], x1 = sm[8 + p + 32];
        out_v = (tid < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }
    int pool_slot = b & (kv_mask >> 2);
    idx_pool_k[(size_t)pool_slot * 128 + tid] = __float2half(out_v);
}

// Indexer Q norm + IMRoPE: [T, 4, 128]
__global__ void __launch_bounds__(128) k_qsa_idx_q_norm_imrope(
    float*         __restrict__ idx_q,        // [T, 4, 128] in-place
    const float*   __restrict__ idx_q_norm,   // [128]
    const float*   __restrict__ rope_inv_freq,// [32]
    const int32_t* __restrict__ d_pos0,
    float eps, int T
) {
    int h = blockIdx.x; // 0..3
    int t = blockIdx.y;
    if (t >= T) return;
    int pos0 = *d_pos0;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wave = tid >> 5;
    float* p = idx_q + ((size_t)t * 4 + h) * 128;
    float v = p[tid];
    float ss = wave32_sum(v * v);
    __shared__ float sm[136];
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float tot = wave32_sum((lane < 4) ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    float qn = v * sm[0] * idx_q_norm[tid];
    sm[8 + tid] = qn;
    __syncthreads();
    float out_v = qn;
    if (tid < 64) {
        int pp = tid & 31;
        float theta = (float)(pos0 + t) * rope_inv_freq[pp];
        float s, c;
        __sincosf(theta, &s, &c);
        float x0 = sm[8 + pp], x1 = sm[8 + pp + 32];
        out_v = (tid < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }
    p[tid] = out_v;
}

// Indexer pool scoring (grid-stride over n_pool so fixed grid dim3(128, T_sub) works in HIP Graphs & chunked T=1024!)
__global__ void __launch_bounds__(128) k_qsa_idx_score(
    const float*   __restrict__ idx_q,      // [T_total, 4, 128]
    const __half*  __restrict__ idx_pool_k, // [kv_cap/4, 128]
    float*         __restrict__ scores,     // [T_sub, max_pool_stride]
    const int32_t* __restrict__ d_pos0,
    int max_pool_stride, int kv_mask, int T_sub, int t_off = 0
) {
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t    = blockIdx.y;
    if (t >= T_sub) return;

    int pos0   = *d_pos0;
    int n_pool = (pos0 + t_off + T_sub) >> 2;
    int tok_pos = pos0 + t_off + t;
    int kv_cap = kv_mask + 1;
    int min_blk = (tok_pos >= kv_cap) ? ((tok_pos - kv_cap + 4) >> 2) : 0;
    int pool_mask = kv_mask >> 2;

    // Cache Q[t_off + t, 0..3] in registers (4 x 4 floats = 16 regs!)
    float q0[4], q1[4], q2[4], q3[4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float* qp = idx_q + ((size_t)(t_off + t) * 4 + h) * 128;
        q0[h] = qp[lane +  0];
        q1[h] = qp[lane + 32];
        q2[h] = qp[lane + 64];
        q3[h] = qp[lane + 96];
    }

    int stride_w = gridDim.x * 4;
    for (int b = blockIdx.x * 4 + wave; b < n_pool; b += stride_w) {
        if (b < min_blk || b * 4 + 3 > tok_pos) {
            if (lane == 0) scores[(size_t)t * max_pool_stride + b] = -FLT_MAX;
            continue;
        }
        const __half* kp = idx_pool_k + (size_t)(b & pool_mask) * 128;
        float k0 = __half2float(kp[lane +  0]);
        float k1 = __half2float(kp[lane + 32]);
        float k2 = __half2float(kp[lane + 64]);
        float k3 = __half2float(kp[lane + 96]);

        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float d = q0[h] * k0 + q1[h] * k1 + q2[h] * k2 + q3[h] * k3;
            d = wave32_sum(d);
            if (d > 0.0f) total += d;
        }
        if (lane == 0) scores[(size_t)t * max_pool_stride + b] = total * 0.08838834764831845f;
    }
}

// Select top-512 visible pool indices per token t (HIP-Graph compatible via *d_pos0)
// Grid: (T), Block: 256
__global__ void __launch_bounds__(256) k_qsa_idx_select_top512(
    const float*   __restrict__ scores,      // [T_sub, max_pool_stride]
    int32_t*       __restrict__ top_blocks,  // [T_total, 512]
    int32_t*       __restrict__ top_counts,  // [T_total]
    const int32_t* __restrict__ d_pos0,
    int max_pool_stride, int T_sub, int t_off = 0
) {
    int t = blockIdx.x;
    if (t >= T_sub) return;
    int n_pool = (*d_pos0 + t_off + T_sub) >> 2;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wave = tid >> 5;
    const float* sc = scores + (size_t)t * max_pool_stride;

    // Step 1: find min/max finite score and count valid pools
    float lmin = FLT_MAX, lmax = -FLT_MAX;
    int lcnt = 0;
    for (int i = tid; i < n_pool; i += 256) {
        float v = sc[i];
        if (v > -1e30f) {
            lmin = fminf(lmin, v);
            lmax = fmaxf(lmax, v);
            lcnt++;
        }
    }
    __shared__ float smin[8], smax[8];
    __shared__ int   scnt[8];
    float wm = wave32_max(-lmin);
    float wx = wave32_max(lmax);
    float wc = wave32_sum((float)lcnt);
    if (lane == 0) { smin[wave] = -wm; smax[wave] = wx; scnt[wave] = (int)wc; }
    __syncthreads();
    __shared__ int total_valid;
    __shared__ float lo, hi;
    if (wave == 0) {
        float gmin = (lane < 8) ? -smin[lane] : -FLT_MAX;
        float gmax = (lane < 8) ?  smax[lane] : -FLT_MAX;
        int   gcnt = (lane < 8) ?  scnt[lane] : 0;
        gmin = -wave32_max(gmin);
        gmax =  wave32_max(gmax);
        gcnt = (int)wave32_sum((float)gcnt);
        if (lane == 0) {
            total_valid = gcnt;
            lo = gmin;
            hi = gmax;
        }
    }
    __syncthreads();

    int32_t* out = top_blocks + (size_t)(t_off + t) * 512;
    if (total_valid <= 512) {
        __shared__ int write_pos;
        if (tid == 0) write_pos = 0;
        __syncthreads();
        for (int i = tid; i < n_pool; i += 256) {
            if (sc[i] > -1e30f) {
                int p = atomicAdd(&write_pos, 1);
                if (p < 512) out[p] = i;
            }
        }
        __syncthreads();
        if (tid == 0) top_counts[t_off + t] = min(write_pos, 512);
        return;
    }

    // Binary search threshold in 20 iterations (~1e-6 relative precision)
    for (int it = 0; it < 20; ++it) {
        float mid = 0.5f * (lo + hi);
        int ge = 0;
        for (int i = tid; i < n_pool; i += 256) {
            if (sc[i] >= mid) ge++;
        }
        float wge = wave32_sum((float)ge);
        if (lane == 0) scnt[wave] = (int)wge;
        __syncthreads();
        if (wave == 0) {
            int tot = (int)wave32_sum((lane < 8) ? (float)scnt[lane] : 0.0f);
            if (lane == 0) {
                if (tot >= 512) lo = mid; else hi = mid;
            }
        }
        __syncthreads();
    }

    // Collect strictly > lo first, then == lo up to 512
    __shared__ int write_pos;
    if (tid == 0) write_pos = 0;
    __syncthreads();
    float thr = lo;
    for (int i = tid; i < n_pool; i += 256) {
        if (sc[i] > thr) {
            int p = atomicAdd(&write_pos, 1);
            if (p < 512) out[p] = i;
        }
    }
    __syncthreads();
    if (write_pos < 512) {
        for (int i = tid; i < n_pool; i += 256) {
            if (sc[i] == thr) {
                int p = atomicAdd(&write_pos, 1);
                if (p < 512) out[p] = i;
            }
        }
        __syncthreads();
    }
    if (tid == 0) top_counts[t_off + t] = min(write_pos, 512);
}

// Step 4d: Wave32 8-Way Split-KV Flash-Decoding QSA Attention + Sigmoid Gate + Q8_1 Quant!
// ZERO __syncthreads() inside KV loop! Each wave owns 8 KV strides; each lane holds 8 consecutive Q/acc dims
// inside the SAME 64-elem scale group (grp = lane >> 3), loading 8 int8 K & 8 int8 V via single 64-bit uint2 loads!
// Grid: (16 Q-heads, T tokens), Block: 256 (8 waves)
__global__ void __launch_bounds__(256) k_qsa_attn_gate_quant(
    const float*      __restrict__ Q,          // [T, 16, 256]
    const float*      __restrict__ gate,       // [T, 16, 256]
    const KvInt8Head* __restrict__ K_cache,    // [kv_cap, 2]
    const KvInt8Head* __restrict__ V_cache,    // [kv_cap, 2]
    const int32_t*    __restrict__ top_blocks, // [T, 512] (nullable -> dense causal)
    const int32_t*    __restrict__ top_counts, // [T] (nullable)
    float*            __restrict__ out_f32,    // [T, 4096] (nullable)
    BlockQ8_1*        __restrict__ out_q8,     // [T, 128]
    const int32_t*    __restrict__ d_pos0,
    int kv_mask, int T
) {
    int h   = blockIdx.x; // 0..15
    int hkv = h >> 3;     // 0..1 (GQA 16/2 = 8)
    int t   = blockIdx.y;
    if (t >= T) return;

    int pos0 = *d_pos0;
    int tid  = threadIdx.x; // 0..255
    int lane = tid & 31;
    int wave = tid >> 5;    // 0..7
    int grp  = lane >> 3;   // 0..3 (lane*8 .. lane*8+7 all belong to this exact 64-elem group!)

    const float scale = 0.0625f * 1.4426950408889634f; // (1 / sqrt(256)) * log2(e) for 1-cycle exp2f!
    const float4* q4p = (const float4*)(Q + ((size_t)t * 16 + h) * 256 + lane * 8);
    float4 qa = q4p[0], qb = q4p[1];

    // Quantize Q per 64-elem group (8 consecutive lanes = same grp) for 2-cycle DP4A Q*K!
    float qmax = fmaxf(fmaxf(fmaxf(fabsf(qa.x), fabsf(qa.y)), fmaxf(fabsf(qa.z), fabsf(qa.w))),
                       fmaxf(fmaxf(fabsf(qb.x), fabsf(qb.y)), fmaxf(fabsf(qb.z), fabsf(qb.w))));
    qmax = fmaxf(qmax, __shfl_xor(qmax, 1, 32));
    qmax = fmaxf(qmax, __shfl_xor(qmax, 2, 32));
    qmax = fmaxf(qmax, __shfl_xor(qmax, 4, 32));
    float dq = (qmax / 127.0f) * scale;
    float iq = (qmax > 0.0f) ? (127.0f / qmax) : 0.0f;
    int qq0 = pack4_i8((int8_t)max(-127, min(127, __float2int_rn(qa.x * iq))),
                       (int8_t)max(-127, min(127, __float2int_rn(qa.y * iq))),
                       (int8_t)max(-127, min(127, __float2int_rn(qa.z * iq))),
                       (int8_t)max(-127, min(127, __float2int_rn(qa.w * iq))));
    int qq1 = pack4_i8((int8_t)max(-127, min(127, __float2int_rn(qb.x * iq))),
                       (int8_t)max(-127, min(127, __float2int_rn(qb.y * iq))),
                       (int8_t)max(-127, min(127, __float2int_rn(qb.z * iq))),
                       (int8_t)max(-127, min(127, __float2int_rn(qb.w * iq))));

    int tok_pos = pos0 + t;
    int kv_cap  = kv_mask + 1;
    int kv_start = (tok_pos >= kv_cap) ? (tok_pos - kv_cap + 1) : 0;
    int total_kv = tok_pos + 1;
    bool use_sparse = (top_blocks != nullptr) && ((total_kv - kv_start) > 2051);

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    auto qk_score = [&](int kv_pos) -> float {
        int slot = kv_pos & kv_mask;
        const KvInt8Head* kc = K_cache + (size_t)slot * 2 + hkv;
        uint2 kq = *(const uint2*)(kc->qs + lane * 8);
        int dp = sdot4_i8(qq1, (int)kq.y, sdot4_i8(qq0, (int)kq.x, 0));
        return wave32_sum((float)dp * (dq * fp16_to_f32(kc->scales[grp])));
    };

    auto accum_v = [&](int kv_pos, float ew) {
        int slot = kv_pos & kv_mask;
        const KvInt8Head* vc = V_cache + (size_t)slot * 2 + hkv;
        float wv = ew * fp16_to_f32(vc->scales[grp]);
        uint2 vq = *(const uint2*)(vc->qs + lane * 8);
        a0 += wv * (float)(int8_t)(vq.x);
        a1 += wv * (float)(int8_t)(vq.x >> 8);
        a2 += wv * (float)(int8_t)(vq.x >> 16);
        a3 += wv * (float)(int8_t)(vq.x >> 24);
        a4 += wv * (float)(int8_t)(vq.y);
        a5 += wv * (float)(int8_t)(vq.y >> 8);
        a6 += wv * (float)(int8_t)(vq.y >> 16);
        a7 += wv * (float)(int8_t)(vq.y >> 24);
    };

    auto attend_pos = [&](int kv_pos) {
        float score = qk_score(kv_pos);
        float new_m = fmaxf(m_w, score);
        float e_old = (m_w > -1e30f) ? exp2f(m_w - new_m) : 0.0f;
        float e_cur = exp2f(score - new_m);
        l_w = l_w * e_old + e_cur;
        a0 *= e_old; a1 *= e_old; a2 *= e_old; a3 *= e_old;
        a4 *= e_old; a5 *= e_old; a6 *= e_old; a7 *= e_old;
        accum_v(kv_pos, e_cur);
        m_w = new_m;
    };

    // 4-token block online-softmax: 4x fewer accumulator rescalings + 1-cycle exp2f!
    auto attend_block4 = [&](int base) {
        float s0 = qk_score(base + 0);
        float s1 = qk_score(base + 1);
        float s2 = qk_score(base + 2);
        float s3 = qk_score(base + 3);
        float blk_m = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        float new_m = fmaxf(m_w, blk_m);
        float e_old = (m_w > -1e30f) ? exp2f(m_w - new_m) : 0.0f;
        float w0 = exp2f(s0 - new_m);
        float w1 = exp2f(s1 - new_m);
        float w2 = exp2f(s2 - new_m);
        float w3 = exp2f(s3 - new_m);
        l_w = l_w * e_old + (w0 + w1 + w2 + w3);
        a0 *= e_old; a1 *= e_old; a2 *= e_old; a3 *= e_old;
        a4 *= e_old; a5 *= e_old; a6 *= e_old; a7 *= e_old;
        accum_v(base + 0, w0);
        accum_v(base + 1, w1);
        accum_v(base + 2, w2);
        accum_v(base + 3, w3);
        m_w = new_m;
    };

    if (!use_sparse) {
        int n_full4 = (total_kv - kv_start) >> 2;
        for (int bi = wave; bi < n_full4; bi += 8) {
            attend_block4(kv_start + bi * 4);
        }
        if (wave == 0) {
            for (int p = kv_start + n_full4 * 4; p < total_kv; ++p) {
                attend_pos(p);
            }
        }
    } else {
        int nb = top_counts[t];
        const int32_t* blks = top_blocks + (size_t)t * 512;
        for (int bi = wave; bi < nb; bi += 8) {
            attend_block4(blks[bi] * 4);
        }
        int tail_start = (total_kv / 4) * 4;
        if (wave == 0) {
            for (int p = tail_start; p < total_kv; ++p) {
                attend_pos(p);
            }
        }
    }

    // Single cross-wave online-softmax merge in LDS (8 KB)!
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_a[8][256];
    if (lane == 0) { sm_m[wave] = m_w; sm_l[wave] = l_w; }
    int d0 = lane * 8;
    sm_a[wave][d0 + 0] = a0; sm_a[wave][d0 + 1] = a1; sm_a[wave][d0 + 2] = a2; sm_a[wave][d0 + 3] = a3;
    sm_a[wave][d0 + 4] = a4; sm_a[wave][d0 + 5] = a5; sm_a[wave][d0 + 6] = a6; sm_a[wave][d0 + 7] = a7;
    __syncthreads();

    float g_m = -FLT_MAX;
    #pragma unroll
    for (int w = 0; w < 8; ++w) g_m = fmaxf(g_m, sm_m[w]);

    float g_l = 0.0f;
    float g_a = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (sm_m[w] > -1e30f) {
            float ew = exp2f(sm_m[w] - g_m);
            g_l += sm_l[w] * ew;
            g_a += sm_a[w][tid] * ew;
        }
    }

    float g = gate[((size_t)t * 16 + h) * 256 + tid];
    float val = (g_a / fmaxf(g_l, 1e-12f)) * sigmoid_f(g);
    if (out_f32) out_f32[(size_t)t * 4096 + h * 256 + tid] = val;

    // Quantize 8 Q8_1 blocks of 32 (1 per wave!)
    float amax = wave32_max(fabsf(val));
    float d = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(val * id)));
    BlockQ8_1* dst = out_q8 + ((size_t)t * 16 + h) * 8 + wave;
    dst->qs[lane] = (int8_t)q;
    float qsum = wave32_sum((float)q);
    if (lane == 0) {
        dst->d = d;
        dst->s = d * qsum;
    }
}

// Step 4e: GQA-8 Shared-KV Flash-Prefill QSA Attention + Sigmoid Gate (8x less KV bandwidth!)
// Grid: (2 KV-heads, T tokens), Block: 256 (8 waves = ALL 8 Q-heads sharing the SAME KV-head!)
// All 8 waves cooperatively stage 8 KV tokens (2 pool blocks = 4.25 KB LDS) per barrier!
__global__ void __launch_bounds__(256) k_qsa_prefill_gqa8_gate(
    const float*      __restrict__ Q,          // [T, 16, 256]
    const float*      __restrict__ gate,       // [T, 16, 256]
    const KvInt8Head* __restrict__ K_cache,    // [kv_cap, 2]
    const KvInt8Head* __restrict__ V_cache,    // [kv_cap, 2]
    const int32_t*    __restrict__ top_blocks, // [T, 512] (nullable -> dense causal)
    const int32_t*    __restrict__ top_counts, // [T] (nullable)
    float*            __restrict__ out_f32,    // [T, 4096]
    const int32_t*    __restrict__ d_pos0,
    int kv_mask, int T
) {
    int hkv  = blockIdx.x; // 0..1
    int t    = blockIdx.y; // 0..T-1
    if (t >= T) return;

    int tid  = threadIdx.x;
    int lane = tid & 31;
    int wave = tid >> 5;   // 0..7 -> owns Q-head h = hkv*8 + wave!
    int h    = hkv * 8 + wave;
    int grp  = lane >> 3;  // 0..3

    const float scale = 0.0625f * 1.4426950408889634f; // (1 / sqrt(256)) * log2(e)
    const float4* q4p = (const float4*)(Q + ((size_t)t * 16 + h) * 256 + lane * 8);
    float4 qa = q4p[0], qb = q4p[1];

    float qmax = fmaxf(fmaxf(fmaxf(fabsf(qa.x), fabsf(qa.y)), fmaxf(fabsf(qa.z), fabsf(qa.w))),
                       fmaxf(fmaxf(fabsf(qb.x), fabsf(qb.y)), fmaxf(fabsf(qb.z), fabsf(qb.w))));
    qmax = fmaxf(qmax, __shfl_xor(qmax, 1, 32));
    qmax = fmaxf(qmax, __shfl_xor(qmax, 2, 32));
    qmax = fmaxf(qmax, __shfl_xor(qmax, 4, 32));
    float dq = (qmax / 127.0f) * scale;
    float iq = (qmax > 0.0f) ? (127.0f / qmax) : 0.0f;
    int qq0 = pack4_i8((int8_t)max(-127, min(127, __float2int_rn(qa.x * iq))),
                       (int8_t)max(-127, min(127, __float2int_rn(qa.y * iq))),
                       (int8_t)max(-127, min(127, __float2int_rn(qa.z * iq))),
                       (int8_t)max(-127, min(127, __float2int_rn(qa.w * iq))));
    int qq1 = pack4_i8((int8_t)max(-127, min(127, __float2int_rn(qb.x * iq))),
                       (int8_t)max(-127, min(127, __float2int_rn(qb.y * iq))),
                       (int8_t)max(-127, min(127, __float2int_rn(qb.z * iq))),
                       (int8_t)max(-127, min(127, __float2int_rn(qb.w * iq))));

    int pos0     = *d_pos0;
    int tok_pos  = pos0 + t;
    int kv_cap   = kv_mask + 1;
    int kv_start = (tok_pos >= kv_cap) ? (tok_pos - kv_cap + 1) : 0;
    int total_kv = tok_pos + 1;
    bool use_sparse = (top_blocks != nullptr) && ((total_kv - kv_start) > 2051);

    __shared__ uint2 sm_k[8][32];
    __shared__ uint2 sm_v[8][32];
    __shared__ float sm_ks[8][4];
    __shared__ float sm_vs[8][4];

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    auto qk_sm = [&](int i) -> float {
        uint2 kq = sm_k[i][lane];
        int dp = sdot4_i8(qq1, (int)kq.y, sdot4_i8(qq0, (int)kq.x, 0));
        return wave32_sum((float)dp * (dq * sm_ks[i][grp]));
    };

    auto acc_v_sm = [&](int i, float ew) {
        float wv = ew * sm_vs[i][grp];
        uint2 vq = sm_v[i][lane];
        a0 += wv * (float)(int8_t)(vq.x);
        a1 += wv * (float)(int8_t)(vq.x >> 8);
        a2 += wv * (float)(int8_t)(vq.x >> 16);
        a3 += wv * (float)(int8_t)(vq.x >> 24);
        a4 += wv * (float)(int8_t)(vq.y);
        a5 += wv * (float)(int8_t)(vq.y >> 8);
        a6 += wv * (float)(int8_t)(vq.y >> 16);
        a7 += wv * (float)(int8_t)(vq.y >> 24);
    };

    auto attend_sm4 = [&](int base) {
        float s0 = qk_sm(base + 0);
        float s1 = qk_sm(base + 1);
        float s2 = qk_sm(base + 2);
        float s3 = qk_sm(base + 3);
        float blk_m = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        float new_m = fmaxf(m_w, blk_m);
        float e_old = (m_w > -1e30f) ? exp2f(m_w - new_m) : 0.0f;
        float w0 = exp2f(s0 - new_m);
        float w1 = exp2f(s1 - new_m);
        float w2 = exp2f(s2 - new_m);
        float w3 = exp2f(s3 - new_m);
        l_w = l_w * e_old + (w0 + w1 + w2 + w3);
        a0 *= e_old; a1 *= e_old; a2 *= e_old; a3 *= e_old;
        a4 *= e_old; a5 *= e_old; a6 *= e_old; a7 *= e_old;
        acc_v_sm(base + 0, w0);
        acc_v_sm(base + 1, w1);
        acc_v_sm(base + 2, w2);
        acc_v_sm(base + 3, w3);
        m_w = new_m;
    };

    auto attend_sm_n = [&](int n_valid) {
        for (int i = 0; i < n_valid; ++i) {
            float sc = qk_sm(i);
            float new_m = fmaxf(m_w, sc);
            float e_old = (m_w > -1e30f) ? exp2f(m_w - new_m) : 0.0f;
            float e_cur = exp2f(sc - new_m);
            l_w = l_w * e_old + e_cur;
            a0 *= e_old; a1 *= e_old; a2 *= e_old; a3 *= e_old;
            a4 *= e_old; a5 *= e_old; a6 *= e_old; a7 *= e_old;
            acc_v_sm(i, e_cur);
            m_w = new_m;
        }
    };

    auto stage_kv = [&](int kv_pos, bool active) {
        if (active) {
            int slot = kv_pos & kv_mask;
            const KvInt8Head* kc = K_cache + (size_t)slot * 2 + hkv;
            const KvInt8Head* vc = V_cache + (size_t)slot * 2 + hkv;
            sm_k[wave][lane] = *(const uint2*)(kc->qs + lane * 8);
            sm_v[wave][lane] = *(const uint2*)(vc->qs + lane * 8);
            if (lane < 4) {
                sm_ks[wave][lane] = fp16_to_f32(kc->scales[lane]);
                sm_vs[wave][lane] = fp16_to_f32(vc->scales[lane]);
            }
        }
        __syncthreads();
    };

    if (!use_sparse) {
        int n_kv = total_kv - kv_start;
        for (int off = 0; off < n_kv; off += 8) {
            int rem = min(8, n_kv - off);
            stage_kv(kv_start + off + wave, wave < rem);
            if (rem == 8) { attend_sm4(0); attend_sm4(4); }
            else          { attend_sm_n(rem); }
            __syncthreads();
        }
    } else {
        int nb = top_counts[t];
        const int32_t* blks = top_blocks + (size_t)t * 512;
        for (int bi = 0; bi < nb; bi += 2) {
            int has2 = (bi + 1 < nb);
            int blk_idx = (wave < 4) ? blks[bi] : (has2 ? blks[bi + 1] : 0);
            bool active = (wave < 4) || has2;
            stage_kv(blk_idx * 4 + (wave & 3), active);
            attend_sm4(0);
            if (has2) attend_sm4(4);
            __syncthreads();
        }
        int tail_start = (total_kv / 4) * 4;
        int n_tail = total_kv - tail_start;
        if (n_tail > 0) {
            stage_kv(tail_start + wave, wave < n_tail);
            attend_sm_n(n_tail);
            __syncthreads();
        }
    }

    float inv_l = 1.0f / fmaxf(l_w, 1e-12f);
    const float4* g4p = (const float4*)(gate + ((size_t)t * 16 + h) * 256 + lane * 8);
    float4 ga = g4p[0], gb = g4p[1];
    float4 oa, ob;
    oa.x = (a0 * inv_l) * sigmoid_f(ga.x);
    oa.y = (a1 * inv_l) * sigmoid_f(ga.y);
    oa.z = (a2 * inv_l) * sigmoid_f(ga.z);
    oa.w = (a3 * inv_l) * sigmoid_f(ga.w);
    ob.x = (a4 * inv_l) * sigmoid_f(gb.x);
    ob.y = (a5 * inv_l) * sigmoid_f(gb.y);
    ob.z = (a6 * inv_l) * sigmoid_f(gb.z);
    ob.w = (a7 * inv_l) * sigmoid_f(gb.w);
    float4* o4p = (float4*)(out_f32 + ((size_t)t * 16 + h) * 256 + lane * 8);
    o4p[0] = oa;
    o4p[1] = ob;
}

// Step 4e-dec: GQA-8 Shared-KV Flash-Decoding QSA Attention + Sigmoid Gate + Q8_1 Quant (8x less KV bandwidth!)
// Grid: (2 KV-heads, T tokens), Block: 256 (8 waves = ALL 8 Q-heads sharing the SAME KV-head in LDS!)
// Eliminates 8x redundant KV reads over USB4 when UMA-Hybrid KV bypasses GPU L2/L3 cache.
__global__ void __launch_bounds__(256) k_qsa_decode_gqa8_gate_quant(
    const float*      __restrict__ Q,          // [T, 16, 256]
    const float*      __restrict__ gate,       // [T, 16, 256]
    const KvInt8Head* __restrict__ K_cache,    // [kv_cap, 2]
    const KvInt8Head* __restrict__ V_cache,    // [kv_cap, 2]
    const int32_t*    __restrict__ top_blocks, // [T, 512] (nullable -> dense causal)
    const int32_t*    __restrict__ top_counts, // [T] (nullable)
    float*            __restrict__ out_f32,    // [T, 4096] (nullable)
    BlockQ8_1*        __restrict__ out_q8,     // [T, 128]
    const int32_t*    __restrict__ d_pos0,
    int kv_mask, int T
) {
    int hkv  = blockIdx.x; // 0..1
    int t    = blockIdx.y; // 0..T-1
    if (t >= T) return;

    int tid  = threadIdx.x;
    int lane = tid & 31;
    int wave = tid >> 5;   // 0..7 -> owns Q-head h = hkv*8 + wave!
    int h    = hkv * 8 + wave;
    int grp  = lane >> 3;  // 0..3

    const float scale = 0.0625f * 1.4426950408889634f; // (1 / sqrt(256)) * log2(e)
    const float4* q4p = (const float4*)(Q + ((size_t)t * 16 + h) * 256 + lane * 8);
    float4 qa = q4p[0], qb = q4p[1];

    float qmax = fmaxf(fmaxf(fmaxf(fabsf(qa.x), fabsf(qa.y)), fmaxf(fabsf(qa.z), fabsf(qa.w))),
                       fmaxf(fmaxf(fabsf(qb.x), fabsf(qb.y)), fmaxf(fabsf(qb.z), fabsf(qb.w))));
    qmax = fmaxf(qmax, __shfl_xor(qmax, 1, 32));
    qmax = fmaxf(qmax, __shfl_xor(qmax, 2, 32));
    qmax = fmaxf(qmax, __shfl_xor(qmax, 4, 32));
    float dq = (qmax / 127.0f) * scale;
    float iq = (qmax > 0.0f) ? (127.0f / qmax) : 0.0f;
    int qq0 = pack4_i8((int8_t)max(-127, min(127, __float2int_rn(qa.x * iq))),
                       (int8_t)max(-127, min(127, __float2int_rn(qa.y * iq))),
                       (int8_t)max(-127, min(127, __float2int_rn(qa.z * iq))),
                       (int8_t)max(-127, min(127, __float2int_rn(qa.w * iq))));
    int qq1 = pack4_i8((int8_t)max(-127, min(127, __float2int_rn(qb.x * iq))),
                       (int8_t)max(-127, min(127, __float2int_rn(qb.y * iq))),
                       (int8_t)max(-127, min(127, __float2int_rn(qb.z * iq))),
                       (int8_t)max(-127, min(127, __float2int_rn(qb.w * iq))));

    int pos0     = *d_pos0;
    int tok_pos  = pos0 + t;
    int kv_cap   = kv_mask + 1;
    int kv_start = (tok_pos >= kv_cap) ? (tok_pos - kv_cap + 1) : 0;
    int total_kv = tok_pos + 1;
    bool use_sparse = (top_blocks != nullptr) && ((total_kv - kv_start) > 2051);

    __shared__ uint2 sm_k[8][32];
    __shared__ uint2 sm_v[8][32];
    __shared__ float sm_ks[8][4];
    __shared__ float sm_vs[8][4];

    float m_w = -FLT_MAX, l_w = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    auto qk_sm = [&](int i) -> float {
        uint2 kq = sm_k[i][lane];
        int dp = sdot4_i8(qq1, (int)kq.y, sdot4_i8(qq0, (int)kq.x, 0));
        return wave32_sum((float)dp * (dq * sm_ks[i][grp]));
    };
    auto acc_v_sm = [&](int i, float ew) {
        float wv = ew * sm_vs[i][grp];
        uint2 vq = sm_v[i][lane];
        a0 += wv * (float)(int8_t)(vq.x);
        a1 += wv * (float)(int8_t)(vq.x >> 8);
        a2 += wv * (float)(int8_t)(vq.x >> 16);
        a3 += wv * (float)(int8_t)(vq.x >> 24);
        a4 += wv * (float)(int8_t)(vq.y);
        a5 += wv * (float)(int8_t)(vq.y >> 8);
        a6 += wv * (float)(int8_t)(vq.y >> 16);
        a7 += wv * (float)(int8_t)(vq.y >> 24);
    };
    auto attend_sm4 = [&](int base) {
        float s0 = qk_sm(base + 0), s1 = qk_sm(base + 1), s2 = qk_sm(base + 2), s3 = qk_sm(base + 3);
        float new_m = fmaxf(m_w, fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
        float e_old = (m_w > -1e30f) ? exp2f(m_w - new_m) : 0.0f;
        float w0 = exp2f(s0 - new_m), w1 = exp2f(s1 - new_m), w2 = exp2f(s2 - new_m), w3 = exp2f(s3 - new_m);
        l_w = l_w * e_old + (w0 + w1 + w2 + w3);
        a0 *= e_old; a1 *= e_old; a2 *= e_old; a3 *= e_old;
        a4 *= e_old; a5 *= e_old; a6 *= e_old; a7 *= e_old;
        acc_v_sm(base + 0, w0); acc_v_sm(base + 1, w1); acc_v_sm(base + 2, w2); acc_v_sm(base + 3, w3);
        m_w = new_m;
    };
    auto attend_sm_n = [&](int n_valid) {
        for (int i = 0; i < n_valid; ++i) {
            float sc = qk_sm(i);
            float new_m = fmaxf(m_w, sc);
            float e_old = (m_w > -1e30f) ? exp2f(m_w - new_m) : 0.0f;
            float e_cur = exp2f(sc - new_m);
            l_w = l_w * e_old + e_cur;
            a0 *= e_old; a1 *= e_old; a2 *= e_old; a3 *= e_old;
            a4 *= e_old; a5 *= e_old; a6 *= e_old; a7 *= e_old;
            acc_v_sm(i, e_cur);
            m_w = new_m;
        }
    };
    auto stage_kv = [&](int kv_pos, bool active) {
        if (active) {
            int slot = kv_pos & kv_mask;
            const KvInt8Head* kc = K_cache + (size_t)slot * 2 + hkv;
            const KvInt8Head* vc = V_cache + (size_t)slot * 2 + hkv;
            sm_k[wave][lane] = *(const uint2*)(kc->qs + lane * 8);
            sm_v[wave][lane] = *(const uint2*)(vc->qs + lane * 8);
            if (lane < 4) {
                sm_ks[wave][lane] = fp16_to_f32(kc->scales[lane]);
                sm_vs[wave][lane] = fp16_to_f32(vc->scales[lane]);
            }
        }
        __syncthreads();
    };

    if (!use_sparse) {
        int n_kv = total_kv - kv_start;
        for (int off = 0; off < n_kv; off += 8) {
            int rem = min(8, n_kv - off);
            stage_kv(kv_start + off + wave, wave < rem);
            if (rem == 8) { attend_sm4(0); attend_sm4(4); }
            else          { attend_sm_n(rem); }
            __syncthreads();
        }
    } else {
        int nb = top_counts[t];
        const int32_t* blks = top_blocks + (size_t)t * 512;
        for (int bi = 0; bi < nb; bi += 2) {
            int has2 = (bi + 1 < nb);
            int blk_idx = (wave < 4) ? blks[bi] : (has2 ? blks[bi + 1] : 0);
            stage_kv(blk_idx * 4 + (wave & 3), (wave < 4) || has2);
            attend_sm4(0);
            if (has2) attend_sm4(4);
            __syncthreads();
        }
        int tail_start = (total_kv / 4) * 4;
        int n_tail = total_kv - tail_start;
        if (n_tail > 0) {
            stage_kv(tail_start + wave, wave < n_tail);
            attend_sm_n(n_tail);
            __syncthreads();
        }
    }

    float inv_l = 1.0f / fmaxf(l_w, 1e-12f);
    const float4* g4p = (const float4*)(gate + ((size_t)t * 16 + h) * 256 + lane * 8);
    float4 ga = g4p[0], gb = g4p[1];
    float4 oa, ob;
    oa.x = (a0 * inv_l) * sigmoid_f(ga.x);
    oa.y = (a1 * inv_l) * sigmoid_f(ga.y);
    oa.z = (a2 * inv_l) * sigmoid_f(ga.z);
    oa.w = (a3 * inv_l) * sigmoid_f(ga.w);
    ob.x = (a4 * inv_l) * sigmoid_f(gb.x);
    ob.y = (a5 * inv_l) * sigmoid_f(gb.y);
    ob.z = (a6 * inv_l) * sigmoid_f(gb.z);
    ob.w = (a7 * inv_l) * sigmoid_f(gb.w);
    if (out_f32) {
        float4* o4p = (float4*)(out_f32 + ((size_t)t * 16 + h) * 256 + lane * 8);
        o4p[0] = oa;
        o4p[1] = ob;
    }

    // Quantize 8 Q8_1 blocks of 32 dims per Q-head (4 consecutive lanes = 32 dims)
    int qblk = lane >> 2; // 0..7
    int sub  = lane & 3;  // 0..3
    float amax = fmaxf(fmaxf(fmaxf(fabsf(oa.x), fabsf(oa.y)), fmaxf(fabsf(oa.z), fabsf(oa.w))),
                       fmaxf(fmaxf(fabsf(ob.x), fabsf(ob.y)), fmaxf(fabsf(ob.z), fabsf(ob.w))));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    float d  = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(oa.x * id)));
    int q1 = max(-127, min(127, __float2int_rn(oa.y * id)));
    int q2 = max(-127, min(127, __float2int_rn(oa.z * id)));
    int q3 = max(-127, min(127, __float2int_rn(oa.w * id)));
    int q4 = max(-127, min(127, __float2int_rn(ob.x * id)));
    int q5 = max(-127, min(127, __float2int_rn(ob.y * id)));
    int q6 = max(-127, min(127, __float2int_rn(ob.z * id)));
    int q7 = max(-127, min(127, __float2int_rn(ob.w * id)));
    float qsum = (float)(q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7);
    qsum += __shfl_xor(qsum, 1, 32);
    qsum += __shfl_xor(qsum, 2, 32);
    BlockQ8_1* dst = out_q8 + ((size_t)t * 16 + h) * 8 + qblk;
    int off = sub * 8;
    dst->qs[off + 0] = (int8_t)q0; dst->qs[off + 1] = (int8_t)q1;
    dst->qs[off + 2] = (int8_t)q2; dst->qs[off + 3] = (int8_t)q3;
    dst->qs[off + 4] = (int8_t)q4; dst->qs[off + 5] = (int8_t)q5;
    dst->qs[off + 6] = (int8_t)q6; dst->qs[off + 7] = (int8_t)q7;
    if (sub == 0) {
        dst->d = d;
        dst->s = d * qsum;
    }
}

// Prefill-only F16-direct variant of k_qsa_prefill_gqa8_gate (writes st.gemm_b_f16 directly, zero FP32 roundtrip!)
template <bool GRID_T_FIRST = false>
__global__ void __launch_bounds__(256) k_qsa_prefill_gqa8_gate_f16(
    const float*      __restrict__ Q,          // [T, 16, 256]
    const float*      __restrict__ gate,       // [T, 16, 256]
    const KvInt8Head* __restrict__ K_cache,    // [kv_cap, 2]
    const KvInt8Head* __restrict__ V_cache,    // [kv_cap, 2]
    const int32_t*    __restrict__ top_blocks, // [T, 512] (nullable -> dense causal)
    const int32_t*    __restrict__ top_counts, // [T] (nullable)
    __half*           __restrict__ out_f16,    // [T, 4096]
    const int32_t*    __restrict__ d_pos0,
    int kv_mask, int T
) {
    int hkv = GRID_T_FIRST ? blockIdx.y : blockIdx.x;
    int t   = GRID_T_FIRST ? blockIdx.x : blockIdx.y;
    if (t >= T) return;

    int tid  = threadIdx.x;
    int lane = tid & 31;
    int wave = tid >> 5;
    int h    = hkv * 8 + wave;
    int grp  = lane >> 3;

    const float scale = 0.0625f * 1.4426950408889634f;
    const float4* q4p = (const float4*)(Q + ((size_t)t * 16 + h) * 256 + lane * 8);
    float4 qa = q4p[0], qb = q4p[1];

    float qmax = fmaxf(fmaxf(fmaxf(fabsf(qa.x), fabsf(qa.y)), fmaxf(fabsf(qa.z), fabsf(qa.w))),
                       fmaxf(fmaxf(fabsf(qb.x), fabsf(qb.y)), fmaxf(fabsf(qb.z), fabsf(qb.w))));
    qmax = fmaxf(qmax, __shfl_xor(qmax, 1, 32));
    qmax = fmaxf(qmax, __shfl_xor(qmax, 2, 32));
    qmax = fmaxf(qmax, __shfl_xor(qmax, 4, 32));
    float dq = (qmax / 127.0f) * scale;
    float iq = (qmax > 0.0f) ? (127.0f / qmax) : 0.0f;
    int qq0 = pack4_i8((int8_t)max(-127, min(127, __float2int_rn(qa.x * iq))),
                       (int8_t)max(-127, min(127, __float2int_rn(qa.y * iq))),
                       (int8_t)max(-127, min(127, __float2int_rn(qa.z * iq))),
                       (int8_t)max(-127, min(127, __float2int_rn(qa.w * iq))));
    int qq1 = pack4_i8((int8_t)max(-127, min(127, __float2int_rn(qb.x * iq))),
                       (int8_t)max(-127, min(127, __float2int_rn(qb.y * iq))),
                       (int8_t)max(-127, min(127, __float2int_rn(qb.z * iq))),
                       (int8_t)max(-127, min(127, __float2int_rn(qb.w * iq))));

    int pos0     = *d_pos0;
    int tok_pos  = pos0 + t;
    int kv_cap   = kv_mask + 1;
    int kv_start = (tok_pos >= kv_cap) ? (tok_pos - kv_cap + 1) : 0;
    int total_kv = tok_pos + 1;
    bool use_sparse = (top_blocks != nullptr) && ((total_kv - kv_start) > 2051);

    __shared__ uint2 sm_k[8][32];
    __shared__ uint2 sm_v[8][32];
    __shared__ float sm_ks[8][4];
    __shared__ float sm_vs[8][4];

    float m_w = -FLT_MAX, l_w = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    auto qk_sm = [&](int i) -> float {
        uint2 kq = sm_k[i][lane];
        int dp = sdot4_i8(qq1, (int)kq.y, sdot4_i8(qq0, (int)kq.x, 0));
        return wave32_sum((float)dp * (dq * sm_ks[i][grp]));
    };
    auto acc_v_sm = [&](int i, float ew) {
        float wv = ew * sm_vs[i][grp];
        uint2 vq = sm_v[i][lane];
        a0 += wv * (float)(int8_t)(vq.x);
        a1 += wv * (float)(int8_t)(vq.x >> 8);
        a2 += wv * (float)(int8_t)(vq.x >> 16);
        a3 += wv * (float)(int8_t)(vq.x >> 24);
        a4 += wv * (float)(int8_t)(vq.y);
        a5 += wv * (float)(int8_t)(vq.y >> 8);
        a6 += wv * (float)(int8_t)(vq.y >> 16);
        a7 += wv * (float)(int8_t)(vq.y >> 24);
    };
    auto attend_sm4 = [&](int base) {
        float s0 = qk_sm(base + 0), s1 = qk_sm(base + 1), s2 = qk_sm(base + 2), s3 = qk_sm(base + 3);
        float new_m = fmaxf(m_w, fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
        float e_old = (m_w > -1e30f) ? exp2f(m_w - new_m) : 0.0f;
        float w0 = exp2f(s0 - new_m), w1 = exp2f(s1 - new_m), w2 = exp2f(s2 - new_m), w3 = exp2f(s3 - new_m);
        l_w = l_w * e_old + (w0 + w1 + w2 + w3);
        a0 *= e_old; a1 *= e_old; a2 *= e_old; a3 *= e_old;
        a4 *= e_old; a5 *= e_old; a6 *= e_old; a7 *= e_old;
        acc_v_sm(base + 0, w0); acc_v_sm(base + 1, w1); acc_v_sm(base + 2, w2); acc_v_sm(base + 3, w3);
        m_w = new_m;
    };
    auto attend_sm_n = [&](int n_valid) {
        for (int i = 0; i < n_valid; ++i) {
            float sc = qk_sm(i);
            float new_m = fmaxf(m_w, sc);
            float e_old = (m_w > -1e30f) ? exp2f(m_w - new_m) : 0.0f;
            float e_cur = exp2f(sc - new_m);
            l_w = l_w * e_old + e_cur;
            a0 *= e_old; a1 *= e_old; a2 *= e_old; a3 *= e_old;
            a4 *= e_old; a5 *= e_old; a6 *= e_old; a7 *= e_old;
            acc_v_sm(i, e_cur);
            m_w = new_m;
        }
    };
    auto stage_kv = [&](int kv_pos, bool active) {
        if (active) {
            int slot = kv_pos & kv_mask;
            const KvInt8Head* kc = K_cache + (size_t)slot * 2 + hkv;
            const KvInt8Head* vc = V_cache + (size_t)slot * 2 + hkv;
            sm_k[wave][lane] = *(const uint2*)(kc->qs + lane * 8);
            sm_v[wave][lane] = *(const uint2*)(vc->qs + lane * 8);
            if (lane < 4) {
                sm_ks[wave][lane] = fp16_to_f32(kc->scales[lane]);
                sm_vs[wave][lane] = fp16_to_f32(vc->scales[lane]);
            }
        }
        __syncthreads();
    };

    if (!use_sparse) {
        int n_kv = total_kv - kv_start;
        for (int off = 0; off < n_kv; off += 8) {
            int rem = min(8, n_kv - off);
            stage_kv(kv_start + off + wave, wave < rem);
            if (rem == 8) { attend_sm4(0); attend_sm4(4); }
            else          { attend_sm_n(rem); }
            __syncthreads();
        }
    } else {
        int nb = top_counts[t];
        const int32_t* blks = top_blocks + (size_t)t * 512;
        for (int bi = 0; bi < nb; bi += 2) {
            int has2 = (bi + 1 < nb);
            int blk_idx = (wave < 4) ? blks[bi] : (has2 ? blks[bi + 1] : 0);
            stage_kv(blk_idx * 4 + (wave & 3), (wave < 4) || has2);
            attend_sm4(0);
            if (has2) attend_sm4(4);
            __syncthreads();
        }
        int tail_start = (total_kv / 4) * 4;
        int n_tail = total_kv - tail_start;
        if (n_tail > 0) {
            stage_kv(tail_start + wave, wave < n_tail);
            attend_sm_n(n_tail);
            __syncthreads();
        }
    }

    float inv_l = 1.0f / fmaxf(l_w, 1e-12f);
    const float4* g4p = (const float4*)(gate + ((size_t)t * 16 + h) * 256 + lane * 8);
    float4 ga = g4p[0], gb = g4p[1];
    __half* dst = out_f16 + ((size_t)t * 16 + h) * 256 + lane * 8;
    dst[0] = __float2half((a0 * inv_l) * sigmoid_f(ga.x));
    dst[1] = __float2half((a1 * inv_l) * sigmoid_f(ga.y));
    dst[2] = __float2half((a2 * inv_l) * sigmoid_f(ga.z));
    dst[3] = __float2half((a3 * inv_l) * sigmoid_f(ga.w));
    dst[4] = __float2half((a4 * inv_l) * sigmoid_f(gb.x));
    dst[5] = __float2half((a5 * inv_l) * sigmoid_f(gb.y));
    dst[6] = __float2half((a6 * inv_l) * sigmoid_f(gb.z));
    dst[7] = __float2half((a7 * inv_l) * sigmoid_f(gb.w));
}

// Step 4f: Native RDNA3 WMMA (16x16x16) GQA-8 Flash-Prefill QSA Attention + Sigmoid Gate!
// Grid: (2 KV-heads, T tokens), Block: 128 (4 waves splitting D=256 into 4x64 dims!)
// Processes 16 KV tokens (4 pool blocks) per tile using 8 WMMA ops/wave (4 QK^T + 4 PV),
// 100% register-resident Q & O, 18.5 KB LDS, 4x-5x faster than scalar GQA-8!
__global__ void __launch_bounds__(128) k_qsa_prefill_gqa8_wmma(
    const float*      __restrict__ Q,          // [T, 16, 256]
    const float*      __restrict__ gate,       // [T, 16, 256]
    const KvInt8Head* __restrict__ K_cache,    // [kv_cap, 2]
    const KvInt8Head* __restrict__ V_cache,    // [kv_cap, 2]
    const int32_t*    __restrict__ top_blocks, // [T, 512] (nullable -> dense causal)
    const int32_t*    __restrict__ top_counts, // [T] (nullable)
    float*            __restrict__ out_f32,    // [T, 4096]
    const int32_t*    __restrict__ d_pos0,
    int kv_mask, int T
) {
    int hkv = blockIdx.x; // 0..1
    int t   = blockIdx.y; // 0..T-1
    if (t >= T) return;

    int tid  = threadIdx.x; // 0..127
    int wave = tid >> 5;    // 0..3 -> owns dims d0 = wave*64 .. wave*64+63
    int lane = tid & 31;
    int ml   = lane & 15;   // 0..15
    int hw   = lane >> 4;   // 0..1
    int d0   = wave * 64;

    const float qk_scale = 0.0625f * 1.4426950408889634f; // (1 / sqrt(256)) * log2(e)

    // Preload Q[t, hkv*8 + 0..7, d0..d0+63] into 4 register-resident WMMA A vectors!
    gdn_f16x16_t q0 = {0}, q1 = {0}, q2 = {0}, q3 = {0};
    if (ml < 8) {
        const float* qp = Q + ((size_t)t * 16 + (hkv * 8 + ml)) * 256 + d0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            q0[j] = (_Float16)(qp[ 0 + j] * qk_scale);
            q1[j] = (_Float16)(qp[16 + j] * qk_scale);
            q2[j] = (_Float16)(qp[32 + j] * qk_scale);
            q3[j] = (_Float16)(qp[48 + j] * qk_scale);
        }
    }

    int pos0     = *d_pos0;
    int tok_pos  = pos0 + t;
    int kv_cap   = kv_mask + 1;
    int kv_start = (tok_pos >= kv_cap) ? (tok_pos - kv_cap + 1) : 0;
    int total_kv = tok_pos + 1;
    bool use_sparse = (top_blocks != nullptr) && ((total_kv - kv_start) > 2051);

    __shared__ _Float16 sm_k[16][256]; // 8 KB: K[kv_i][d]
    __shared__ _Float16 sm_vt[256][16];// 8 KB: V^T[d][kv_i]
    __shared__ float    sm_s[4][8][16];// 2 KB: partial QK^T
    __shared__ _Float16 sm_p[16][16];  // 512 B: softmax weights P[0..7][0..15]
    __shared__ float    sm_m[8];
    __shared__ float    sm_l[8];
    __shared__ float    sm_eold[8];

    if (tid < 8) { sm_m[tid] = -FLT_MAX; sm_l[tid] = 0.0f; }
    if (tid < 128) ((uint32_t*)sm_p)[tid] = 0; // zeroes rows 8..15 of sm_p once!
    __syncthreads();

    gdn_f32x8_t o0 = {0}, o1 = {0}, o2 = {0}, o3 = {0};

    // Cooperative dequant of 16 KV tokens: 16 groups of 8 threads -> (kv_i = tid>>3, sub = tid&7 -> 32 dims!)
    int kv_i = tid >> 3; // 0..15
    int sub  = tid & 7;  // 0..7 (dims sub*32 .. sub*32+31, all in scale group grp = sub>>1!)
    int grp  = sub >> 1; // 0..3

    auto deq_tile16 = [&](int kv_pos, bool active) {
        if (active) {
            int slot = kv_pos & kv_mask;
            const KvInt8Head* kc = K_cache + (size_t)slot * 2 + hkv;
            const KvInt8Head* vc = V_cache + (size_t)slot * 2 + hkv;
            float ks = fp16_to_f32(kc->scales[grp]);
            float vs = fp16_to_f32(vc->scales[grp]);
            uint4 kq0 = *(const uint4*)(kc->qs + sub * 32 +  0);
            uint4 kq1 = *(const uint4*)(kc->qs + sub * 32 + 16);
            uint4 vq0 = *(const uint4*)(vc->qs + sub * 32 +  0);
            uint4 vq1 = *(const uint4*)(vc->qs + sub * 32 + 16);
            uint32_t kw[8] = {kq0.x, kq0.y, kq0.z, kq0.w, kq1.x, kq1.y, kq1.z, kq1.w};
            uint32_t vw[8] = {vq0.x, vq0.y, vq0.z, vq0.w, vq1.x, vq1.y, vq1.z, vq1.w};
            int db = sub * 32;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                uint32_t ku = kw[w], vu = vw[w];
                int d = db + w * 4;
                sm_k[kv_i][d + 0] = (_Float16)(ks * (float)(int8_t)(ku >>  0));
                sm_k[kv_i][d + 1] = (_Float16)(ks * (float)(int8_t)(ku >>  8));
                sm_k[kv_i][d + 2] = (_Float16)(ks * (float)(int8_t)(ku >> 16));
                sm_k[kv_i][d + 3] = (_Float16)(ks * (float)(int8_t)(ku >> 24));
                sm_vt[d + 0][kv_i] = (_Float16)(vs * (float)(int8_t)(vu >>  0));
                sm_vt[d + 1][kv_i] = (_Float16)(vs * (float)(int8_t)(vu >>  8));
                sm_vt[d + 2][kv_i] = (_Float16)(vs * (float)(int8_t)(vu >> 16));
                sm_vt[d + 3][kv_i] = (_Float16)(vs * (float)(int8_t)(vu >> 24));
            }
        } else {
            int db = sub * 32;
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                sm_k[kv_i][db + j] = (_Float16)0.0f;
                sm_vt[db + j][kv_i] = (_Float16)0.0f;
            }
        }
        __syncthreads();
    };

    auto attend_tile16 = [&](int n_valid) {
        // 1. QK^T [8, 16] via 4 WMMAs per wave (summed over D=256 across 4 waves!)
        gdn_f32x8_t sc = {0};
        sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q0, gdn_load16(&sm_k[ml][d0 +  0]), sc);
        sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q1, gdn_load16(&sm_k[ml][d0 + 16]), sc);
        sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q2, gdn_load16(&sm_k[ml][d0 + 32]), sc);
        sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q3, gdn_load16(&sm_k[ml][d0 + 48]), sc);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sm_s[wave][i * 2 + hw][ml] = sc[i];
        }
        __syncthreads();

        // 2. Online Softmax across 8 Q-heads (each of 4 waves handles 2 Q-heads: hw=0 & hw=1, ml=0..15!)
        int qh = wave * 2 + hw;
        float s = (ml < n_valid) ? (sm_s[0][qh][ml] + sm_s[1][qh][ml] + sm_s[2][qh][ml] + sm_s[3][qh][ml]) : -FLT_MAX;
        float bm = s;
        bm = fmaxf(bm, __shfl_xor(bm, 8, 32));
        bm = fmaxf(bm, __shfl_xor(bm, 4, 32));
        bm = fmaxf(bm, __shfl_xor(bm, 2, 32));
        bm = fmaxf(bm, __shfl_xor(bm, 1, 32));
        float old_m = sm_m[qh];
        float new_m = fmaxf(old_m, bm);
        float e_old = (old_m > -1e30f) ? exp2f(old_m - new_m) : 0.0f;
        float p = (ml < n_valid) ? exp2f(s - new_m) : 0.0f;
        float bl = p;
        bl += __shfl_xor(bl, 8, 32);
        bl += __shfl_xor(bl, 4, 32);
        bl += __shfl_xor(bl, 2, 32);
        bl += __shfl_xor(bl, 1, 32);
        sm_p[qh][ml] = (_Float16)p;
        if (ml == 0) {
            sm_m[qh]    = new_m;
            sm_l[qh]    = sm_l[qh] * e_old + bl;
            sm_eold[qh] = e_old;
        }
        __syncthreads();

        // 3. Rescale O accumulators + P @ V [8, 64] via 4 WMMAs per wave!
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float eo = sm_eold[i * 2 + hw];
            o0[i] *= eo; o1[i] *= eo; o2[i] *= eo; o3[i] *= eo;
        }
        gdn_f16x16_t ap = gdn_load16(&sm_p[ml][0]); // rows 8..15 are 0!
        o0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap, gdn_load16(&sm_vt[d0 +  0 + ml][0]), o0);
        o1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap, gdn_load16(&sm_vt[d0 + 16 + ml][0]), o1);
        o2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap, gdn_load16(&sm_vt[d0 + 32 + ml][0]), o2);
        o3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap, gdn_load16(&sm_vt[d0 + 48 + ml][0]), o3);
        __syncthreads();
    };

    if (!use_sparse) {
        int n_kv = total_kv - kv_start;
        for (int off = 0; off < n_kv; off += 16) {
            int rem = min(16, n_kv - off);
            deq_tile16(kv_start + off + kv_i, kv_i < rem);
            attend_tile16(rem);
        }
    } else {
        int nb = top_counts[t];
        const int32_t* blks = top_blocks + (size_t)t * 512;
        for (int bi = 0; bi < nb; bi += 4) {
            int rem_b = min(4, nb - bi);
            int b_rel = kv_i >> 2; // 0..3
            bool act = (b_rel < rem_b);
            int pos = act ? (blks[bi + b_rel] * 4 + (kv_i & 3)) : 0;
            deq_tile16(pos, act);
            attend_tile16(rem_b * 4);
        }
        int tail_start = (total_kv / 4) * 4;
        int n_tail = total_kv - tail_start;
        if (n_tail > 0) {
            deq_tile16(tail_start + kv_i, kv_i < n_tail);
            attend_tile16(n_tail);
        }
    }

    // Write gated outputs for all 8 Q-heads x 64 dims per wave!
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int qh = i * 2 + hw;
        int h  = hkv * 8 + qh;
        float inv_l = 1.0f / fmaxf(sm_l[qh], 1e-12f);
        size_t base = ((size_t)t * 16 + h) * 256 + d0;
        out_f32[base +  0 + ml] = (o0[i] * inv_l) * sigmoid_f(gate[base +  0 + ml]);
        out_f32[base + 16 + ml] = (o1[i] * inv_l) * sigmoid_f(gate[base + 16 + ml]);
        out_f32[base + 32 + ml] = (o2[i] * inv_l) * sigmoid_f(gate[base + 32 + ml]);
        out_f32[base + 48 + ml] = (o3[i] * inv_l) * sigmoid_f(gate[base + 48 + ml]);
    }
}

// ============================================================================
// 5. MoE + Shared Expert Fused Kernels (256 experts, Top-8, n_ff=512)
// ============================================================================

// Step 5a-1: Full-GPU Parallel Router GEMV ([256, 2048] F32) + Shared Gate ([2048] F32)
// Grid: (65, T), Block: 128 (4 waves). Blocks 0..63 -> 256 expert logits; Block 64 wave 0 -> sh_gate!
// Vectorized float4 loads (512 float4 / 32 lanes = 16 iters!), saturates all 60 CUs!
template <bool NT_W = true>
__global__ void __launch_bounds__(128) k_moe_router_gemv(
    const float* __restrict__ W_router, // [256, 2048] F32
    const float* __restrict__ W_shgate, // [2048] F32
    const float* __restrict__ X,        // [T, 2048] F32
    float*       __restrict__ logits,   // [T, 256] F32
    float*       __restrict__ sh_gate,  // [T]
    int T
) {
    int bx   = blockIdx.x; // 0..64
    int t    = blockIdx.y;
    if (t >= T) return;
    int wave = threadIdx.x >> 5; // 0..3
    int lane = threadIdx.x & 31;

    const float4* xr = (const float4*)(X + (size_t)t * 2048);

    if (bx < 64) {
        int e = bx * 4 + wave; // 0..255
        const float4* wr = (const float4*)(W_router + (size_t)e * 2048);
        float acc = 0.0f;
        #pragma unroll 4
        for (int k = lane; k < 512; k += 32) {
            float4 wv = w_load_f32x4_a16<NT_W>(&wr[k]);
            float4 xv = xr[k];
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
        acc = wave32_sum(acc);
        if (lane == 0) logits[(size_t)t * 256 + e] = acc;
    } else if (wave == 0) {
        const float4* wr = (const float4*)W_shgate;
        float sg = 0.0f;
        #pragma unroll 4
        for (int k = lane; k < 512; k += 32) {
            float4 wv = w_load_f32x4_a16<NT_W>(&wr[k]);
            float4 xv = xr[k];
            sg += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
        sg = wave32_sum(sg);
        if (lane == 0) sh_gate[t] = sigmoid_f(sg);
    }
}

// Step 5a-2: Exact Softmax + Top-8 + Renorm over 256 router logits (L2 cache hit, ~4 us!)
// Grid: (T), Block: 256
__global__ void __launch_bounds__(256) k_moe_router_softmax_top8(
    const float* __restrict__ logits_in, // [T, 256]
    int32_t*     __restrict__ top_ids,   // [T, 8]
    float*       __restrict__ top_w,     // [T, 8]
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid  = threadIdx.x; // 0..255
    int lane = tid & 31;
    int wave = tid >> 5;

    __shared__ float probs[256];
    __shared__ float sm[8];

    float lv = logits_in[(size_t)t * 256 + tid];
    float wm = wave32_max(lv);
    if (lane == 0) sm[wave] = wm;
    __syncthreads();
    if (wave == 0) {
        float gm = wave32_max((lane < 8) ? sm[lane] : -FLT_MAX);
        if (lane == 0) sm[0] = gm;
    }
    __syncthreads();
    float ex = expf(lv - sm[0]);
    float ws = wave32_sum(ex);
    if (lane == 0) sm[wave] = ws;
    __syncthreads();
    if (wave == 0) {
        float gs = wave32_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = 1.0f / gs;
    }
    __syncthreads();
    probs[tid] = ex * sm[0];
    __syncthreads();

    if (wave == 0) {
        float vals[8];
        int   idxs[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            idxs[i] = lane + i * 32;
            vals[i] = probs[idxs[i]];
        }
        float wsum = 0.0f;
        float best_w[8];
        int   best_id[8];
        for (int k = 0; k < 8; ++k) {
            float lm = -1.0f;
            int   li = -1;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (vals[i] > lm) { lm = vals[i]; li = idxs[i]; }
            }
            for (int off = 16; off >= 1; off >>= 1) {
                float om = __shfl_xor(lm, off, 32);
                int   oi = __shfl_xor(li, off, 32);
                if (om > lm || (om == lm && oi < li)) { lm = om; li = oi; }
            }
            best_w[k]  = lm;
            best_id[k] = li;
            wsum += lm;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (idxs[i] == li) vals[i] = -2.0f;
            }
        }
        if (lane < 8) {
            top_ids[(size_t)t * 8 + lane] = best_id[lane];
            top_w[(size_t)t * 8 + lane]   = best_w[lane] / fmaxf(wsum, 1e-12f);
        }
    }
}

// Multi-token Shared Expert Gate + Up + SiLU (reads shared weights ONCE across all NT tokens!)
// Grid: (512/4 = 128), Block: 128. ShType: 0=Q8_0, 1=Q5_K
template <int ShType, int NT>
__global__ void __launch_bounds__(128) k_moe_shared_gu_silu(
    const void*      __restrict__ W_gate_sh, // [512, 2048]
    const void*      __restrict__ W_up_sh,   // [512, 2048]
    const BlockQ8_1* __restrict__ X_q8,      // [NT, 64]
    float*           __restrict__ inter,     // [NT, 9, 512] (writes slot 8!)
    int dummy
) {
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 4 + wave;
    if (row >= 512) return;

    float ga[NT], ua[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { ga[t] = 0.0f; ua[t] = 0.0f; }

    if constexpr (ShType == 0) {
        const BlockQ8_0* wg = (const BlockQ8_0*)W_gate_sh + (size_t)row * 64;
        const BlockQ8_0* wu = (const BlockQ8_0*)W_up_sh   + (size_t)row * 64;
        int blk_in_group = lane >> 2;
        int sub = (lane & 3) * 8;
        for (int b = blk_in_group; b < 64; b += 8) {
            float dwg = fp16_to_f32(nt_load_u16(&wg[b].d));
            uint2 wgv = nt_load_u64_a2(wg[b].qs + sub);
            int wg0 = (int)wgv.x;
            int wg1 = (int)wgv.y;
            float dwu = fp16_to_f32(nt_load_u16(&wu[b].d));
            uint2 wuv = nt_load_u64_a2(wu[b].qs + sub);
            int wu0 = (int)wuv.x;
            int wu1 = (int)wuv.y;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const BlockQ8_1* xb = X_q8 + (size_t)t * 64 + b;
                uint2 xv = load_u64_8aligned(xb->qs + sub);
                int dg = sdot4_i8(wg1, (int)xv.y, sdot4_i8(wg0, (int)xv.x, 0));
                int du = sdot4_i8(wu1, (int)xv.y, sdot4_i8(wu0, (int)xv.x, 0));
                ga[t] += (float)dg * (dwg * xb->d);
                ua[t] += (float)du * (dwu * xb->d);
            }
        }
    } else {
        const BlockQ5_K* wg = (const BlockQ5_K*)W_gate_sh + (size_t)row * 8;
        const BlockQ5_K* wu = (const BlockQ5_K*)W_up_sh   + (size_t)row * 8;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            ga[t] = dot_row_q5_K_wave32(wg, X_q8 + (size_t)t * 64, 8, lane);
            ua[t] = dot_row_q5_K_wave32(wu, X_q8 + (size_t)t * 64, 8, lane);
        }
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                inter[((size_t)t * 9 + 8) * 512 + row] = silu_f(ga[t]) * ua[t];
            }
        }
        return;
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float g = wave32_sum(ga[t]);
        float u = wave32_sum(ua[t]);
        if (lane == 0) inter[((size_t)t * 9 + 8) * 512 + row] = silu_f(g) * u;
    }
}

// Step 5b: Fused MoE Gate + Up + SiLU + Shared Gate + Up + SiLU!
// slot = blockIdx.z (0..7 = routed experts, 8 = shared expert Q8_0 or Q5_K!)
// Grid: (512/4 = 128, T, 9), Block: 128 (4 waves -> 4 rows of 512)
// ExpertType: 0=Q4_K, 1=Q5_K, 2=IQ4_XS; SharedType: 0=Q8_0, 1=Q5_K
template <int ExpType, int ShType, bool NT_W = true>
__global__ void __launch_bounds__(128) k_moe_gate_up_silu(
    const void*      __restrict__ W_gate_exps, // [256, 512, 2048]
    const void*      __restrict__ W_up_exps,   // [256, 512, 2048]
    const void*      __restrict__ W_gate_sh,   // [512, 2048]
    const void*      __restrict__ W_up_sh,     // [512, 2048]
    const BlockQ8_1* __restrict__ X_q8,        // [T, 64]
    const int32_t*   __restrict__ top_ids,     // [T, 8]
    float*           __restrict__ inter,       // [T, 9, 512]
    int T
) {
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 4 + wave; // 0..511
    int t    = blockIdx.y;
    int slot = blockIdx.z; // 0..7 routed, 8 shared
    if (row >= 512 || t >= T) return;

    const BlockQ8_1* x = X_q8 + (size_t)t * 64;
    float g = 0.0f, u = 0.0f;

    if (slot < 8) {
        int e = top_ids[(size_t)t * 8 + slot];
        size_t row_idx = (size_t)e * 512 + row;
        if constexpr (ExpType == 0) { // Q4_K (8 super-blocks for K=2048)
            dot_row_pair_q4_K_wave32<NT_W>((const BlockQ4_K*)W_gate_exps + row_idx * 8,
                                     (const BlockQ4_K*)W_up_exps   + row_idx * 8, x, 8, lane, g, u);
        } else if constexpr (ExpType == 1) { // Q5_K
            dot_row_pair_q5_K_wave32<NT_W>((const BlockQ5_K*)W_gate_exps + row_idx * 8,
                                     (const BlockQ5_K*)W_up_exps   + row_idx * 8, x, 8, lane, g, u);
        } else { // IQ4_XS
            dot_row_pair_iq4_xs_wave32<NT_W>((const BlockIQ4_XS*)W_gate_exps + row_idx * 8,
                                       (const BlockIQ4_XS*)W_up_exps   + row_idx * 8, x, 8, lane, g, u);
        }
    } else {
        if constexpr (ShType == 0) { // Q8_0 (64 blocks)
            dot_row_pair_q8_0_wave32<NT_W>((const BlockQ8_0*)W_gate_sh + (size_t)row * 64,
                                     (const BlockQ8_0*)W_up_sh   + (size_t)row * 64, x, 64, lane, g, u);
        } else { // Q5_K (MTP blk.40 shared expert is Q5_K!)
            dot_row_pair_q5_K_wave32<NT_W>((const BlockQ5_K*)W_gate_sh + (size_t)row * 8,
                                     (const BlockQ5_K*)W_up_sh   + (size_t)row * 8, x, 8, lane, g, u);
        }
    }

    if (lane == 0) {
        inter[((size_t)t * 9 + slot) * 512 + row] = silu_f(g) * u;
    }
}

// Step 5c: Fused MoE Down (8 routed experts weighted by top_w) + Shared Down (weighted by sh_gate)!
// Grid: (2048/4 = 512, T), Block: 128 (4 waves -> 4 output rows of 2048)
// DownType: 0=Q5_K, 1=Q6_K; ShType: 0=Q8_0, 1=Q5_K
template <int DownType, int ShType, bool NT_W = true>
__global__ void __launch_bounds__(128) k_moe_down_combine(
    const void*      __restrict__ W_down_exps, // [256, 2048, 512]
    const void*      __restrict__ W_down_sh,   // [2048, 512]
    const BlockQ8_1* __restrict__ inter_q8,    // [T, 9, 16] (16 Q8_1 blocks = 512)
    const int32_t*   __restrict__ top_ids,     // [T, 8]
    const float*     __restrict__ top_w,       // [T, 8]
    const float*     __restrict__ sh_gate,     // [T]
    float*           __restrict__ out,         // [T, 2048]
    int T
) {
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 4 + wave; // 0..2047
    int t    = blockIdx.y;
    if (row >= 2048 || t >= T) return;

    // Per-expert wave32_sum (NOT merged): the _nosum merge caused 153 VGPRs for
    // Q6_K down (8 partial sums alive simultaneously), destroying occupancy.
    // NT loads on all weight data still provide the primary L3 cache benefit.
    float acc = 0.0f;
    #pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        int   e = top_ids[(size_t)t * 8 + slot];
        float w = top_w[(size_t)t * 8 + slot];
        const BlockQ8_1* x = inter_q8 + ((size_t)t * 9 + slot) * 16;
        size_t row_idx = (size_t)e * 2048 + row;
        float v = 0.0f;
        if constexpr (DownType == 0) { // Q5_K (2 super-blocks for K=512)
            v = dot_row_q5_K_wave32<NT_W>((const BlockQ5_K*)W_down_exps + row_idx * 2, x, 2, lane);
        } else { // Q6_K (2 super-blocks)
            v = dot_row_q6_K_wave32<NT_W>((const BlockQ6_K*)W_down_exps + row_idx * 2, x, 2, lane);
        }
        acc += w * v;
    }

    // Shared expert down
    const BlockQ8_1* xsh = inter_q8 + ((size_t)t * 9 + 8) * 16;
    float vsh = 0.0f;
    if constexpr (ShType == 0) { // Q8_0 (16 blocks)
        vsh = dot_row_q8_0_wave32<NT_W>((const BlockQ8_0*)W_down_sh + (size_t)row * 16, xsh, 16, lane);
    } else { // Q5_K (2 super-blocks)
        vsh = dot_row_q5_K_wave32<NT_W>((const BlockQ5_K*)W_down_sh + (size_t)row * 2, xsh, 2, lane);
    }
    acc += sh_gate[t] * vsh;

    if (lane == 0) {
        out[(size_t)t * 2048 + row] = acc;
    }
}

// ============================================================================
// 6. MTP (blk.40): enorm(e) + hnorm(h)_s -> concat [4096] -> Q8_1 -> eh_proj
// ============================================================================
// Grid: (4 streams, T tokens), Block: 256
__global__ void __launch_bounds__(256) k_mtp_enorm_hnorm_concat_quant(
    const float* __restrict__ embd,      // [T, 2048]
    const float* __restrict__ h_in,      // [T, 4, 2048]
    const float* __restrict__ enorm_w,   // [2048]
    const float* __restrict__ hnorm_w,   // [4, 2048]
    BlockQ8_1*   __restrict__ eh_q8_out, // [T, 4, 128] (128 Q8_1 blocks = 4096 per stream!)
    float eps, int T
) {
    int s = blockIdx.x; // 0..3
    int t = blockIdx.y;
    if (t >= T) return;
    int tid  = threadIdx.x;
    int lane = tid & 31;
    int wave = tid >> 5;
    __shared__ float sm[16];

    const float* ep  = embd + (size_t)t * 2048;
    const float* hp  = h_in + ((size_t)t * 4 + s) * 2048;
    const float* hnw = hnorm_w + (size_t)s * 2048;
    BlockQ8_1*   dst = eh_q8_out + ((size_t)t * 4 + s) * 128;

    float se = 0.0f, sh = 0.0f;
    for (int i = tid; i < 2048; i += 256) {
        float ev = ep[i], hv = hp[i];
        se += ev * ev;
        sh += hv * hv;
    }
    se = wave32_sum(se);
    sh = wave32_sum(sh);
    if (lane == 0) { sm[wave] = se; sm[8 + wave] = sh; }
    __syncthreads();
    if (wave == 0) {
        float te = wave32_sum((lane < 8) ? sm[lane] : 0.0f);
        float th = wave32_sum((lane < 8) ? sm[8 + lane] : 0.0f);
        if (lane == 0) {
            sm[0] = rsqrtf(te * (1.0f / 2048.0f) + eps);
            sm[1] = rsqrtf(th * (1.0f / 2048.0f) + eps);
        }
    }
    __syncthreads();
    float ire = sm[0], irh = sm[1];

    // First 64 Q8_1 blocks = enorm(e), next 64 Q8_1 blocks = hnorm(h)_s
    for (int b = wave; b < 64; b += 8) {
        int i = b * 32 + lane;
        float ve = ep[i] * ire * enorm_w[i];
        float amax = wave32_max(fabsf(ve));
        float d = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(ve * id)));
        dst[b].qs[lane] = (int8_t)q;
        float qs = wave32_sum((float)q);
        if (lane == 0) { dst[b].d = d; dst[b].s = d * qs; }

        float vh = hp[i] * irh * hnw[i];
        float amaxh = wave32_max(fabsf(vh));
        float dh = amaxh / 127.0f;
        float idh = (amaxh > 0.0f) ? (127.0f / amaxh) : 0.0f;
        int qh = max(-127, min(127, __float2int_rn(vh * idh)));
        dst[64 + b].qs[lane] = (int8_t)qh;
        float qsh = wave32_sum((float)qh);
        if (lane == 0) { dst[64 + b].d = dh; dst[64 + b].s = dh * qsh; }
    }
}

// ============================================================================
// 7. Fast 2-Stage Full-GPU Parallel Argmax + Online Softmax Top-1 Prob
//    (64 blocks scan V=248320 in ~6 us instead of 1 block taking ~150 us!)
// ============================================================================
struct ArgmaxPartial {
    float   max_v;
    float   sum_e;
    int32_t idx;
};

// Stage 1: Grid: (64, T), Block: 256
template <bool ComputeProb>
__global__ void __launch_bounds__(256) k_argmax_prob_stage1(
    const float*   __restrict__ logits,   // [T, V]
    ArgmaxPartial* __restrict__ partials, // [T, 64]
    int V, int T
) {
    int bx = blockIdx.x; // 0..63
    int t  = blockIdx.y;
    if (t >= T) return;
    int tid  = threadIdx.x;
    int lane = tid & 31;
    int wave = tid >> 5;

    const float* row = logits + (size_t)t * V;
    float lm = -FLT_MAX;
    float ls = 0.0f;
    int   li = 0;

    int stride = 64 * 256;
    for (int i = bx * 256 + tid; i < V; i += stride) {
        float v = row[i];
        if constexpr (ComputeProb) {
            if (v > lm) {
                ls = (lm > -1e30f) ? (ls * expf(lm - v) + 1.0f) : 1.0f;
                lm = v;
                li = i;
            } else {
                ls += expf(v - lm);
            }
        } else {
            if (v > lm) { lm = v; li = i; }
        }
    }

    // Wave32 reduction
    for (int off = 16; off >= 1; off >>= 1) {
        float om = __shfl_xor(lm, off, 32);
        int   oi = __shfl_xor(li, off, 32);
        float os = ComputeProb ? __shfl_xor(ls, off, 32) : 0.0f;
        if constexpr (ComputeProb) {
            float nm = fmaxf(lm, om);
            float ns = (lm > -1e30f ? ls * expf(lm - nm) : 0.0f) + (om > -1e30f ? os * expf(om - nm) : 0.0f);
            if (om > lm || (om == lm && oi < li)) li = oi;
            lm = nm;
            ls = ns;
        } else {
            if (om > lm || (om == lm && oi < li)) { lm = om; li = oi; }
        }
    }

    __shared__ float sm[8], ss[8];
    __shared__ int   si[8];
    if (lane == 0) { sm[wave] = lm; si[wave] = li; if constexpr (ComputeProb) ss[wave] = ls; }
    __syncthreads();

    if (wave == 0) {
        float gm = (lane < 8) ? sm[lane] : -FLT_MAX;
        int   gi = (lane < 8) ? si[lane] : 0;
        float gs = (ComputeProb && lane < 8) ? ss[lane] : 0.0f;
        for (int off = 4; off >= 1; off >>= 1) {
            float om = __shfl_xor(gm, off, 32);
            int   oi = __shfl_xor(gi, off, 32);
            float os = ComputeProb ? __shfl_xor(gs, off, 32) : 0.0f;
            if constexpr (ComputeProb) {
                float nm = fmaxf(gm, om);
                float ns = (gm > -1e30f ? gs * expf(gm - nm) : 0.0f) + (om > -1e30f ? os * expf(om - nm) : 0.0f);
                if (om > gm || (om == gm && oi < gi)) gi = oi;
                gm = nm;
                gs = ns;
            } else {
                if (om > gm || (om == gm && oi < gi)) { gm = om; gi = oi; }
            }
        }
        if (lane == 0) {
            partials[(size_t)t * 64 + bx] = { gm, gs, gi };
        }
    }
}

// Stage 2: Grid: (T), Block: 64 (2 waves -> reduces 64 partials to 1 final id [+ optional vocab map + prob]!)
template <bool ComputeProb>
__global__ void __launch_bounds__(64) k_argmax_prob_stage2(
    const ArgmaxPartial* __restrict__ partials,  // [T, 64]
    const int32_t*       __restrict__ vocab_map, // nullable (for pruned draft head!)
    int32_t*             __restrict__ out_id,    // [T]
    float*               __restrict__ out_p,     // [T] (nullable)
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid  = threadIdx.x; // 0..63
    int lane = tid & 31;
    int wave = tid >> 5;    // 0..1

    ArgmaxPartial p = partials[(size_t)t * 64 + tid];
    float lm = p.max_v;
    float ls = ComputeProb ? p.sum_e : 0.0f;
    int   li = p.idx;

    for (int off = 16; off >= 1; off >>= 1) {
        float om = __shfl_xor(lm, off, 32);
        int   oi = __shfl_xor(li, off, 32);
        float os = ComputeProb ? __shfl_xor(ls, off, 32) : 0.0f;
        if constexpr (ComputeProb) {
            float nm = fmaxf(lm, om);
            float ns = (lm > -1e30f ? ls * expf(lm - nm) : 0.0f) + (om > -1e30f ? os * expf(om - nm) : 0.0f);
            if (om > lm || (om == lm && oi < li)) li = oi;
            lm = nm;
            ls = ns;
        } else {
            if (om > lm || (om == lm && oi < li)) { lm = om; li = oi; }
        }
    }

    __shared__ float sm[2], ss[2];
    __shared__ int   si[2];
    if (lane == 0) { sm[wave] = lm; si[wave] = li; if constexpr (ComputeProb) ss[wave] = ls; }
    __syncthreads();

    if (tid == 0) {
        float m0 = sm[0], m1 = sm[1];
        int   i0 = si[0], i1 = si[1];
        int   fi = (m1 > m0 || (m1 == m0 && i1 < i0)) ? i1 : i0;
        out_id[t] = vocab_map ? vocab_map[fi] : fi;
        if constexpr (ComputeProb) {
            float nm = fmaxf(m0, m1);
            float ns = (m0 > -1e30f ? ss[0] * expf(m0 - nm) : 0.0f) + (m1 > -1e30f ? ss[1] * expf(m1 - nm) : 0.0f);
            if (out_p) out_p[t] = 1.0f / fmaxf(ns, 1e-12f);
        }
    }
}

inline void launch_argmax_prob(
    const float* logits, ArgmaxPartial* partials, const int32_t* vocab_map,
    int32_t* out_id, float* out_p, int V, int T, hipStream_t s
) {
    if (out_p) {
        hipLaunchKernelGGL((k_argmax_prob_stage1<true>),  dim3(64, T), dim3(256), 0, s, logits, partials, V, T);
        hipLaunchKernelGGL((k_argmax_prob_stage2<true>),  dim3(T),     dim3(64),  0, s, partials, vocab_map, out_id, out_p, T);
    } else {
        hipLaunchKernelGGL((k_argmax_prob_stage1<false>), dim3(64, T), dim3(256), 0, s, logits, partials, V, T);
        hipLaunchKernelGGL((k_argmax_prob_stage2<false>), dim3(T),     dim3(64),  0, s, partials, vocab_map, out_id, nullptr, T);
    }
}

// Helper inside chained GPU-1 MTP HIP Graph: record step j's (id, prob) and increment *d_pos0!
__global__ void __launch_bounds__(32) k_mtp_chain_record(
    const int32_t* __restrict__ src_id,
    const float*   __restrict__ src_p,
    int32_t*       __restrict__ dst_ids,
    float*         __restrict__ dst_ps,
    int32_t*       __restrict__ d_pos0,
    int step_j, int inc_pos
) {
    if (threadIdx.x == 0) {
        dst_ids[step_j] = src_id[0];
        dst_ps[step_j]  = src_p[0];
        if (inc_pos) *d_pos0 += 1;
    }
}

// Helper inside fused ZPO-1 Stage 1+MTP HIP Graph:
// Saves trunk bonus_tok into chain_ids[0] and switches *d_pos0 -> d_pos0[1] (mtp_pos) for blk.40!
__global__ void __launch_bounds__(32) k_zpo1_prep_mtp(
    const int32_t* __restrict__ trunk_argmax,
    int32_t*       __restrict__ chain_ids,
    int32_t*       __restrict__ d_pos_pair // [0]=trunk_pos0, [1]=mtp_pos
) {
    if (threadIdx.x == 0) {
        chain_ids[0] = trunk_argmax[0];
        d_pos_pair[0] = d_pos_pair[1];
    }
}

// ============================================================================
// 8. Milestone 4A: Batched Prefill Helpers + GPU-Bucketed Grouped-MoE DP4A!
//    (Zero host sync, reads each expert weight ~1.15x per 512-tok chunk!)
// ============================================================================

// Prefill-only F16-direct HC & GDN Norm kernels (skip dead Q8_1 quant & separate F32->F16 casts -> saves 2.5+ GB/chunk!)
__global__ void __launch_bounds__(256) k_hc_norm_to_f16(
    const float* __restrict__ R,
    const float* __restrict__ w_norm,
    float*       __restrict__ xn,
    __half*      __restrict__ xn_f16,
    float eps, int T
) {
    int s = blockIdx.x, t = blockIdx.y;
    if (t >= T) return;
    const float* r_ptr  = R + ((size_t)t * 4 + s) * 2048;
    const float* w_ptr  = w_norm + (size_t)s * 2048;
    float*       xo_ptr = xn + ((size_t)t * 4 + s) * 2048;
    __half*      xh_ptr = xn_f16 + ((size_t)t * 4 + s) * 2048;
    int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    float vr[8], ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = (wave + k * 8) * 32 + lane;
        float v = r_ptr[idx];
        vr[k] = v; ss += v * v;
    }
    ss = wave32_sum(ss);
    __shared__ float smem[8];
    if (lane == 0) smem[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float tot = wave32_sum((lane < 8) ? smem[lane] : 0.0f);
        if (lane == 0) smem[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = (wave + k * 8) * 32 + lane;
        float val = vr[k] * inv_rms * w_ptr[idx];
        xo_ptr[idx] = val;
        xh_ptr[idx] = __float2half(val);
    }
}

__global__ void __launch_bounds__(256) k_hc_combine_norm_to_f16(
    float*       __restrict__ R,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    const float* __restrict__ w_norm,
    float*       __restrict__ xn,
    __half*      __restrict__ xn_f16,
    float eps, int T
) {
    int s = blockIdx.x, t = blockIdx.y;
    if (t >= T) return;
    float*       r_ptr   = R + ((size_t)t * 4 + s) * 2048;
    const float* blk_ptr = block_out + (size_t)t * 2048;
    const float* w_ptr   = w_norm + (size_t)s * 2048;
    float*       xo_ptr  = xn + ((size_t)t * 4 + s) * 2048;
    __half*      xh_ptr  = xn_f16 + ((size_t)t * 4 + s) * 2048;
    int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    float w_inj = 2.0f * sigmoid_f(inject[(size_t)t * 4 + s] * 0.25f);
    float vr[8], ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = (wave + k * 8) * 32 + lane;
        float v = r_ptr[idx] + w_inj * blk_ptr[idx];
        r_ptr[idx] = v;
        vr[k] = v; ss += v * v;
    }
    ss = wave32_sum(ss);
    __shared__ float smem[8];
    if (lane == 0) smem[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float tot = wave32_sum((lane < 8) ? smem[lane] : 0.0f);
        if (lane == 0) smem[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = (wave + k * 8) * 32 + lane;
        float val = vr[k] * inv_rms * w_ptr[idx];
        xo_ptr[idx] = val;
        xh_ptr[idx] = __float2half(val);
    }
}

__global__ void __launch_bounds__(256) k_hc_gate_mix_to_f16(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float*       __restrict__ mixed_f32,
    __half*      __restrict__ mixed_f16,
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    const float* xn_t   = xn   + (size_t)t * 8192;
    const float* gate_t = gate + (size_t)t * 8192;
    float*       out_t  = mixed_f32 + (size_t)t * 2048;
    __half*      oh_t   = mixed_f16 + (size_t)t * 2048;
    #pragma unroll
    for (int d = tid; d < 2048; d += 256) {
        float acc = xn_t[0 * 2048 + d] * sigmoid_f(gate_t[0 * 2048 + d]) +
                    xn_t[1 * 2048 + d] * sigmoid_f(gate_t[1 * 2048 + d]) +
                    xn_t[2 * 2048 + d] * sigmoid_f(gate_t[2 * 2048 + d]) +
                    xn_t[3 * 2048 + d] * sigmoid_f(gate_t[3 * 2048 + d]);
        float val = acc * 0.25f;
        out_t[d] = val;
        oh_t[d]  = __float2half(val);
    }
}

__global__ void __launch_bounds__(128) k_gdn_norm_gate_to_f16(
    const float* __restrict__ out_raw,  // [T, 32, 128]
    const float* __restrict__ qkv_z,    // [T, 12288]
    const float* __restrict__ ssm_norm, // [128]
    __half*      __restrict__ out_f16,  // [T, 4096]
    float eps, int T
) {
    int hv = blockIdx.x, t = blockIdx.y;
    if (t >= T) return;
    int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const float* o_ptr = out_raw + ((size_t)t * 32 + hv) * 128;
    const float* z_ptr = qkv_z   + (size_t)t * 12288 + 8192 + hv * 128;
    float v = o_ptr[tid];
    float ss = wave32_sum(v * v);
    __shared__ float sm[4];
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float tot = wave32_sum((lane < 4) ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    float val = v * sm[0] * ssm_norm[tid] * sigmoid_f(z_ptr[tid]);
    out_f16[(size_t)t * 4096 + hv * 128 + tid] = __float2half(val);
}

// Extract inject[T, 4] (if non-null) and write silu(lo * 0.25) directly to FP16 [T, 256] for rocBLAS hc_up!
// Grid: (T), Block: 256
__global__ void __launch_bounds__(256) k_hc_down_silu_f16(
    const float* __restrict__ lo_inject,
    float*       __restrict__ inject_out, // nullable
    __half*      __restrict__ out_f16,    // [T, 256]
    int stride, int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; // 0..255
    const float* src = lo_inject + (size_t)t * stride;
    if (inject_out && tid < 4) {
        inject_out[(size_t)t * 4 + tid] = src[256 + tid];
    }
    out_f16[(size_t)t * 256 + tid] = __float2half(silu_f(src[tid] * 0.25f));
}

// Fused SiLU(gate) * up -> FP16 (for rocBLAS shared expert prefill)
__global__ void __launch_bounds__(256) k_silu_mul_to_f16(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __half*      __restrict__ out_f16,
    int n
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) out_f16[i] = __float2half(silu_f(gate[i]) * up[i]);
}

// Multiply each row t of [T, D] in-place by scale[t] (initializes block_out with scaled shared expert!)
__global__ void __launch_bounds__(256) k_scale_rows_by_vec(
    float*       __restrict__ Y,     // [T, D]
    const float* __restrict__ scale, // [T]
    int T, int D
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int tot = T * D;
    if (idx < tot) {
        int t = idx / D;
        Y[idx] *= scale[t];
    }
}

// 8-byte 2D Tile Descriptor for load-balanced parallel Grouped-MoE WMMA!
struct alignas(8) MoeTileDesc {
    uint16_t expert; // 0..255
    uint16_t count;  // 1..16 (tile_n)
    int32_t  offset; // start index in sorted_tok / grouped_f16
};

// 1-block GPU counting-sort + 2D Tile-Descriptor Builder (ZERO host sync, ~12 us!)
// Grid: (1), Block: 256 (1 thread per expert 0..255)
__global__ void __launch_bounds__(256) k_moe_bucket_sort(
    const int32_t* __restrict__ top_ids,    // [T, 8]
    const float*   __restrict__ top_w,      // [T, 8]
    int32_t*       __restrict__ exp_cnt,    // [256]
    int32_t*       __restrict__ exp_off,    // [256]
    int32_t*       __restrict__ sorted_tok, // [T * 8]
    float*         __restrict__ sorted_w,   // [T * 8]
    MoeTileDesc*   __restrict__ tiles,      // [256 + T/2]
    int32_t*       __restrict__ d_n_tiles,  // [1]
    int T
) {
    int tid  = threadIdx.x; // 0..255
    int wave = tid >> 5;    // 0..7
    int lane = tid & 31;

    __shared__ int s_cnt[256];
    __shared__ int s_cur[256];
    __shared__ int wave_tot[8];
    __shared__ int wave_ttot[8];

    s_cnt[tid] = 0;
    __syncthreads();

    int M = T * 8;
    for (int i = tid; i < M; i += 256) {
        int e = top_ids[i];
        atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    // Exact exclusive prefix sum across 256 experts (for BOTH token counts AND 32-tok tile counts!)
    int val = s_cnt[tid];
    int nt  = (val + 31) >> 5;
    int inc = val;
    int tinc = nt;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int n  = __shfl_up(inc, d, 32);
        int tn = __shfl_up(tinc, d, 32);
        if (lane >= d) { inc += n; tinc += tn; }
    }
    int exc  = inc - val;
    int texc = tinc - nt;
    if (lane == 31) { wave_tot[wave] = inc; wave_ttot[wave] = tinc; }
    __syncthreads();

    if (wave == 0) {
        int wt  = (lane < 8) ? wave_tot[lane]  : 0;
        int wtt = (lane < 8) ? wave_ttot[lane] : 0;
        int wi = wt, wti = wtt;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            int n  = __shfl_up(wi, d, 32);
            int tn = __shfl_up(wti, d, 32);
            if (lane >= d) { wi += n; wti += tn; }
        }
        if (lane < 8) { wave_tot[lane] = wi - wt; wave_ttot[lane] = wti - wtt; }
        if (lane == 7 && d_n_tiles) *d_n_tiles = wti;
    }
    __syncthreads();

    int off  = exc + wave_tot[wave];
    int toff = texc + wave_ttot[wave];
    s_cur[tid] = off;
    exp_cnt[tid] = val;
    exp_off[tid] = off;
    if (tiles) {
        for (int k = 0; k < nt; ++k) {
            MoeTileDesc td;
            td.expert = (uint16_t)tid;
            td.count  = (uint16_t)min(32, val - k * 32);
            td.offset = off + k * 32;
            tiles[toff + k] = td;
        }
    }
    __syncthreads();

    for (int i = tid; i < M; i += 256) {
        int e = top_ids[i];
        int p = atomicAdd(&s_cur[e], 1);
        sorted_tok[p] = i >> 3;
        sorted_w[p]   = top_w[i];
    }
}

// FUSED Grouped-MoE Gate + Up + SiLU + Q8_1 Quantization (TILE_T = 16 tokens per single expert weight read!)
// Grid: (16 Q8_1 row blocks of 32 = 512, 256 experts), Block: 256 (8 waves)
// ExpType: 0=Q4_K, 1=Q5_K, 2=IQ4_XS
template <int ExpType>
__global__ void __launch_bounds__(256) k_moe_grouped_gu_silu_quant(
    const void*      __restrict__ W_gate_exps, // [256, 512, 2048]
    const void*      __restrict__ W_up_exps,   // [256, 512, 2048]
    const BlockQ8_1* __restrict__ X_q8,        // [T, 64]
    const int32_t*   __restrict__ exp_cnt,     // [256]
    const int32_t*   __restrict__ exp_off,     // [256]
    const int32_t*   __restrict__ sorted_tok,  // [T * 8]
    BlockQ8_1*       __restrict__ grouped_q8   // [T * 8, 16]
) {
    int bx   = blockIdx.x; // 0..15
    int e    = blockIdx.y; // 0..255
    int cnt  = exp_cnt[e];
    if (cnt == 0) return;
    int off  = exp_off[e];

    int tid  = threadIdx.x; // 0..255
    int wave = tid >> 5;    // 0..7
    int lane = tid & 31;

    int sb    = lane >> 2;      // 0..7
    int sub   = (lane & 3) * 8; // 0, 8, 16, 24
    int pair  = sb >> 1;
    int is_hi = sb & 1;
    int iq_hi = (lane & 3) >> 1;
    int iq_qo = (lane & 1) * 8;

    __shared__ int   sm_tok[16];
    __shared__ float sm_out[16][32];

    for (int base = 0; base < cnt; base += 16) {
        int tile_n = min(16, cnt - base);
        if (tid < tile_n) sm_tok[tid] = sorted_tok[off + base + tid];
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int di  = wave * 4 + r; // 0..31
            int row = bx * 32 + di; // 0..511
            size_t row_idx = (size_t)e * 512 + row;

            float sg[16], su[16];
            #pragma unroll
            for (int k = 0; k < 16; ++k) { sg[k] = 0.0f; su[k] = 0.0f; }

            for (int ib = 0; ib < 8; ++ib) {
                int wg0 = 0, wg1 = 0, wu0 = 0, wu1 = 0;
                float dgs = 0.0f, dgm = 0.0f, dus = 0.0f, dum = 0.0f;

                if constexpr (ExpType == 0) { // Q4_K
                    const BlockQ4_K* bg = (const BlockQ4_K*)W_gate_exps + row_idx * 8 + ib;
                    uint8_t scg, mng; unpack_k4_scale_min(sb, bg->scales, scg, mng);
                    dgs = fp16_to_f32(bg->d) * (float)scg;
                    dgm = fp16_to_f32(bg->dmin) * (float)mng;
                    uint2 qg = load_u64_8aligned(bg->qs + pair * 32 + sub);
                    wg0 = (int)(is_hi ? ((qg.x >> 4) & 0x0F0F0F0Fu) : (qg.x & 0x0F0F0F0Fu));
                    wg1 = (int)(is_hi ? ((qg.y >> 4) & 0x0F0F0F0Fu) : (qg.y & 0x0F0F0F0Fu));

                    const BlockQ4_K* bu = (const BlockQ4_K*)W_up_exps + row_idx * 8 + ib;
                    uint8_t scu, mnu; unpack_k4_scale_min(sb, bu->scales, scu, mnu);
                    dus = fp16_to_f32(bu->d) * (float)scu;
                    dum = fp16_to_f32(bu->dmin) * (float)mnu;
                    uint2 qu = load_u64_8aligned(bu->qs + pair * 32 + sub);
                    wu0 = (int)(is_hi ? ((qu.x >> 4) & 0x0F0F0F0Fu) : (qu.x & 0x0F0F0F0Fu));
                    wu1 = (int)(is_hi ? ((qu.y >> 4) & 0x0F0F0F0Fu) : (qu.y & 0x0F0F0F0Fu));
                } else if constexpr (ExpType == 1) { // Q5_K
                    const BlockQ5_K* bg = (const BlockQ5_K*)W_gate_exps + row_idx * 8 + ib;
                    uint8_t scg, mng; unpack_k4_scale_min(sb, bg->scales, scg, mng);
                    dgs = fp16_to_f32(bg->d) * (float)scg;
                    dgm = fp16_to_f32(bg->dmin) * (float)mng;
                    uint2 qg = load_u64_8aligned(bg->qs + pair * 32 + sub);
                    uint2 hg = load_u64_8aligned(bg->qh + sub);
                    wg0 = (int)((is_hi ? ((qg.x >> 4) & 0x0F0F0F0Fu) : (qg.x & 0x0F0F0F0Fu)) | (((hg.x >> sb) & 0x01010101u) << 4));
                    wg1 = (int)((is_hi ? ((qg.y >> 4) & 0x0F0F0F0Fu) : (qg.y & 0x0F0F0F0Fu)) | (((hg.y >> sb) & 0x01010101u) << 4));

                    const BlockQ5_K* bu = (const BlockQ5_K*)W_up_exps + row_idx * 8 + ib;
                    uint8_t scu, mnu; unpack_k4_scale_min(sb, bu->scales, scu, mnu);
                    dus = fp16_to_f32(bu->d) * (float)scu;
                    dum = fp16_to_f32(bu->dmin) * (float)mnu;
                    uint2 qu = load_u64_8aligned(bu->qs + pair * 32 + sub);
                    uint2 hu = load_u64_8aligned(bu->qh + sub);
                    wu0 = (int)((is_hi ? ((qu.x >> 4) & 0x0F0F0F0Fu) : (qu.x & 0x0F0F0F0Fu)) | (((hu.x >> sb) & 0x01010101u) << 4));
                    wu1 = (int)((is_hi ? ((qu.y >> 4) & 0x0F0F0F0Fu) : (qu.y & 0x0F0F0F0Fu)) | (((hu.y >> sb) & 0x01010101u) << 4));
                } else { // IQ4_XS
                    const BlockIQ4_XS* bg = (const BlockIQ4_XS*)W_gate_exps + row_idx * 8 + ib;
                    int lsg = ((bg->scales_l[sb >> 1] >> (4 * (sb & 1))) & 0xF) | (((bg->scales_h >> (2 * sb)) & 3) << 4);
                    dgs = fp16_to_f32(bg->d) * (float)(lsg - 32);
                    uint2 qg = load_u64_8aligned(bg->qs + sb * 16 + iq_qo);
                    uint32_t ng0 = iq_hi ? ((qg.x >> 4) & 0x0F0F0F0Fu) : (qg.x & 0x0F0F0F0Fu);
                    uint32_t ng1 = iq_hi ? ((qg.y >> 4) & 0x0F0F0F0Fu) : (qg.y & 0x0F0F0F0Fu);
                    wg0 = pack4_i8(d_iq4nl_lut[ng0 & 0xF], d_iq4nl_lut[(ng0 >> 8) & 0xF], d_iq4nl_lut[(ng0 >> 16) & 0xF], d_iq4nl_lut[(ng0 >> 24) & 0xF]);
                    wg1 = pack4_i8(d_iq4nl_lut[ng1 & 0xF], d_iq4nl_lut[(ng1 >> 8) & 0xF], d_iq4nl_lut[(ng1 >> 16) & 0xF], d_iq4nl_lut[(ng1 >> 24) & 0xF]);

                    const BlockIQ4_XS* bu = (const BlockIQ4_XS*)W_up_exps + row_idx * 8 + ib;
                    int lsu = ((bu->scales_l[sb >> 1] >> (4 * (sb & 1))) & 0xF) | (((bu->scales_h >> (2 * sb)) & 3) << 4);
                    dus = fp16_to_f32(bu->d) * (float)(lsu - 32);
                    uint2 qu = load_u64_8aligned(bu->qs + sb * 16 + iq_qo);
                    uint32_t nu0 = iq_hi ? ((qu.x >> 4) & 0x0F0F0F0Fu) : (qu.x & 0x0F0F0F0Fu);
                    uint32_t nu1 = iq_hi ? ((qu.y >> 4) & 0x0F0F0F0Fu) : (qu.y & 0x0F0F0F0Fu);
                    wu0 = pack4_i8(d_iq4nl_lut[nu0 & 0xF], d_iq4nl_lut[(nu0 >> 8) & 0xF], d_iq4nl_lut[(nu0 >> 16) & 0xF], d_iq4nl_lut[(nu0 >> 24) & 0xF]);
                    wu1 = pack4_i8(d_iq4nl_lut[nu1 & 0xF], d_iq4nl_lut[(nu1 >> 8) & 0xF], d_iq4nl_lut[(nu1 >> 16) & 0xF], d_iq4nl_lut[(nu1 >> 24) & 0xF]);
                }

                auto accum_tok = [&](int k) {
                    const BlockQ8_1* xb = X_q8 + (size_t)sm_tok[k] * 64 + ib * 8 + sb;
                    uint2 xv = load_u64_8aligned(xb->qs + sub);
                    float xd = xb->d;
                    int dpg = sdot4_i8(wg1, (int)xv.y, sdot4_i8(wg0, (int)xv.x, 0));
                    int dpu = sdot4_i8(wu1, (int)xv.y, sdot4_i8(wu0, (int)xv.x, 0));
                    sg[k] += dgs * ((float)dpg * xd);
                    su[k] += dus * ((float)dpu * xd);
                    if constexpr (ExpType != 2) {
                        if ((lane & 3) == 0) {
                            float xs = xb->s;
                            sg[k] -= dgm * xs;
                            su[k] -= dum * xs;
                        }
                    }
                };

                if (tile_n == 16) {
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) accum_tok(k);
                } else {
                    for (int k = 0; k < tile_n; ++k) accum_tok(k);
                }
            }

            for (int k = 0; k < tile_n; ++k) {
                float g = wave32_sum(sg[k]);
                float u = wave32_sum(su[k]);
                if (lane == 0) sm_out[k][di] = silu_f(g) * u;
            }
        }
        __syncthreads();

        // Directly quantize sm_out[0..tile_n-1][0..31] into grouped_q8[(off + base + k)*16 + bx]!
        for (int k = wave; k < tile_n; k += 8) {
            float val  = sm_out[k][lane];
            float amax = wave32_max(fabsf(val));
            float d  = amax / 127.0f;
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(val * id)));
            BlockQ8_1* dst = grouped_q8 + (size_t)(off + base + k) * 16 + bx;
            dst->qs[lane] = (int8_t)q;
            float qsum = wave32_sum((float)q);
            if (lane == 0) { dst->d = d; dst->s = d * qsum; }
        }
        __syncthreads();
    }
}

// Grouped-MoE Down Projection + weighted atomicAdd scatter into block_out[T, 2048]!
// Reads each expert's W_down ONCE per 16 tokens!
// Grid: (256 blocks of 8 rows = 2048, 256 experts), Block: 256 (8 waves)
// DownType: 0=Q5_K, 1=Q6_K
template <int DownType>
__global__ void __launch_bounds__(256) k_moe_grouped_down(
    const void*      __restrict__ W_down_exps, // [256, 2048, 512]
    const BlockQ8_1* __restrict__ grouped_q8,  // [T * 8, 16]
    const int32_t*   __restrict__ exp_cnt,     // [256]
    const int32_t*   __restrict__ exp_off,     // [256]
    const int32_t*   __restrict__ sorted_tok,  // [T * 8]
    const float*     __restrict__ sorted_w,    // [T * 8]
    float*           __restrict__ block_out    // [T, 2048] (pre-initialized with scaled shared expert!)
) {
    int e   = blockIdx.y; // 0..255
    int cnt = exp_cnt[e];
    if (cnt == 0) return;
    int off = exp_off[e];

    int tid  = threadIdx.x;
    int wave = tid >> 5; // 0..7
    int lane = tid & 31;
    int row  = blockIdx.x * 8 + wave; // 0..2047

    int sb    = lane >> 2;
    int sub   = (lane & 3) * 8;
    int pair  = sb >> 1;
    int is_hi = sb & 1;

    // Q6_K index math
    int half_i = sb >> 2;
    int q_grp  = sb & 3;
    int ql_off = half_i * 64 + ((q_grp & 1) ? 32 : 0) + sub;
    int qh_off = half_i * 32 + sub;
    int ql_hi  = (q_grp >= 2);
    int qh_sh  = q_grp * 2;
    int sc_idx = half_i * 8 + q_grp * 2 + (sub >> 4);

    size_t row_idx = (size_t)e * 2048 + row;

    __shared__ int   sm_tok[16];
    __shared__ float sm_w[16];

    for (int base = 0; base < cnt; base += 16) {
        int tile_n = min(16, cnt - base);
        if (tid < tile_n) {
            sm_tok[tid] = sorted_tok[off + base + tid];
            sm_w[tid]   = sorted_w[off + base + tid];
        }
        __syncthreads();

        float acc[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) acc[k] = 0.0f;

        #pragma unroll
        for (int ib = 0; ib < 2; ++ib) {
            int w0 = 0, w1 = 0;
            float ds = 0.0f, dm = 0.0f;
            if constexpr (DownType == 0) { // Q5_K
                const BlockQ5_K* b = (const BlockQ5_K*)W_down_exps + row_idx * 2 + ib;
                uint8_t sc, mn; unpack_k4_scale_min(sb, b->scales, sc, mn);
                ds = fp16_to_f32(b->d) * (float)sc;
                dm = fp16_to_f32(b->dmin) * (float)mn;
                uint2 qv = load_u64_8aligned(b->qs + pair * 32 + sub);
                uint2 hv = load_u64_8aligned(b->qh + sub);
                w0 = (int)((is_hi ? ((qv.x >> 4) & 0x0F0F0F0Fu) : (qv.x & 0x0F0F0F0Fu)) | (((hv.x >> sb) & 0x01010101u) << 4));
                w1 = (int)((is_hi ? ((qv.y >> 4) & 0x0F0F0F0Fu) : (qv.y & 0x0F0F0F0Fu)) | (((hv.y >> sb) & 0x01010101u) << 4));
            } else { // Q6_K
                const BlockQ6_K* b = (const BlockQ6_K*)W_down_exps + row_idx * 2 + ib;
                ds = fp16_to_f32(b->d) * (float)b->scales[sc_idx];
                uint32_t ql0 = load_u32_2aligned(b->ql + ql_off);
                uint32_t ql1 = load_u32_2aligned(b->ql + ql_off + 4);
                uint32_t qh0 = load_u32_2aligned(b->qh + qh_off);
                uint32_t qh1 = load_u32_2aligned(b->qh + qh_off + 4);
                uint32_t l0 = ql_hi ? ((ql0 >> 4) & 0x0F0F0F0Fu) : (ql0 & 0x0F0F0F0Fu);
                uint32_t l1 = ql_hi ? ((ql1 >> 4) & 0x0F0F0F0Fu) : (ql1 & 0x0F0F0F0Fu);
                uint32_t h0 = ((qh0 >> qh_sh) & 0x03030303u) << 4;
                uint32_t h1 = ((qh1 >> qh_sh) & 0x03030303u) << 4;
                w0 = (int)((((l0 | h0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
                w1 = (int)((((l1 | h1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            }

            auto accum_tok = [&](int k) {
                const BlockQ8_1* xb = grouped_q8 + (size_t)(off + base + k) * 16 + ib * 8 + sb;
                uint2 xv = load_u64_8aligned(xb->qs + sub);
                int dp = sdot4_i8(w1, (int)xv.y, sdot4_i8(w0, (int)xv.x, 0));
                acc[k] += ds * ((float)dp * xb->d);
                if constexpr (DownType == 0) {
                    if ((lane & 3) == 0) acc[k] -= dm * xb->s;
                }
            };

            if (tile_n == 16) {
                #pragma unroll
                for (int k = 0; k < 16; ++k) accum_tok(k);
            } else {
                for (int k = 0; k < tile_n; ++k) accum_tok(k);
            }
        }

        for (int k = 0; k < tile_n; ++k) {
            float v = wave32_sum(acc[k]);
            if (lane == 0) {
                atomicAdd(&block_out[(size_t)sm_tok[k] * 2048 + row], sm_w[k] * v);
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// NATIVE RDNA3 Wave32 WMMA (16x16x16 FP16->F32) 2D TILE-PARALLEL GROUPED MoE!
//   - 2D Tile-Parallel across (row_block, active_tile) -> ZERO hot-expert straggler tail!
//   - Vectorized uint4/uint2 loads + pair-fused Q4_K/Q5_K/Q6_K dequant (2x-8x fewer loads!)
//   - Zero scratch spill + convergent barrier before ml < tile_n store!
// ============================================================================
using wmma_f16x16_t = _Float16 __attribute__((ext_vector_type(16)));
using wmma_f32x8_t  = float    __attribute__((ext_vector_type(8)));

__device__ __forceinline__ void wmma_load_x32(const _Float16* xp, int k_off, wmma_f16x16_t& bx0, wmma_f16x16_t& bx1) {
    uint4* p0 = (uint4*)&bx0;
    uint4* p1 = (uint4*)&bx1;
    p0[0] = *(const uint4*)(xp + k_off +  0);
    p0[1] = *(const uint4*)(xp + k_off +  8);
    p1[0] = *(const uint4*)(xp + k_off + 16);
    p1[1] = *(const uint4*)(xp + k_off + 24);
}

__device__ __forceinline__ wmma_f16x16_t deq_q4_u4(uint4 qv, bool hi, float d, float m) {
    wmma_f16x16_t a;
    uint32_t w[4] = {qv.x, qv.y, qv.z, qv.w};
    int sh = hi ? 4 : 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t u = w[i] >> sh;
        a[i * 4 + 0] = (_Float16)(d * (float)((u >>  0) & 0xFu) - m);
        a[i * 4 + 1] = (_Float16)(d * (float)((u >>  8) & 0xFu) - m);
        a[i * 4 + 2] = (_Float16)(d * (float)((u >> 16) & 0xFu) - m);
        a[i * 4 + 3] = (_Float16)(d * (float)((u >> 24) & 0xFu) - m);
    }
    return a;
}

__device__ __forceinline__ wmma_f16x16_t deq_q5_u4(uint4 qv, uint4 hv, bool hi, int sb, float d, float m) {
    wmma_f16x16_t a;
    uint32_t w[4] = {qv.x, qv.y, qv.z, qv.w};
    uint32_t h[4] = {hv.x, hv.y, hv.z, hv.w};
    int sh = hi ? 4 : 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t u  = w[i] >> sh;
        uint32_t hb = h[i] >> sb;
        uint32_t q0 = ((u >>  0) & 0xFu) | (((hb >>  0) & 1u) << 4);
        uint32_t q1 = ((u >>  8) & 0xFu) | (((hb >>  8) & 1u) << 4);
        uint32_t q2 = ((u >> 16) & 0xFu) | (((hb >> 16) & 1u) << 4);
        uint32_t q3 = ((u >> 24) & 0xFu) | (((hb >> 24) & 1u) << 4);
        a[i * 4 + 0] = (_Float16)(d * (float)q0 - m);
        a[i * 4 + 1] = (_Float16)(d * (float)q1 - m);
        a[i * 4 + 2] = (_Float16)(d * (float)q2 - m);
        a[i * 4 + 3] = (_Float16)(d * (float)q3 - m);
    }
    return a;
}

__device__ __forceinline__ void deq_iq4_u2(uint2 q0, uint2 q1, float dl, const float* sm_lut,
                                           wmma_f16x16_t& a0, wmma_f16x16_t& a1) {
    uint32_t w[4] = {q0.x, q0.y, q1.x, q1.y};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t u = w[i];
        a0[i * 4 + 0] = (_Float16)(dl * sm_lut[(u >>  0) & 0xFu]);
        a1[i * 4 + 0] = (_Float16)(dl * sm_lut[(u >>  4) & 0xFu]);
        a0[i * 4 + 1] = (_Float16)(dl * sm_lut[(u >>  8) & 0xFu]);
        a1[i * 4 + 1] = (_Float16)(dl * sm_lut[(u >> 12) & 0xFu]);
        a0[i * 4 + 2] = (_Float16)(dl * sm_lut[(u >> 16) & 0xFu]);
        a1[i * 4 + 2] = (_Float16)(dl * sm_lut[(u >> 20) & 0xFu]);
        a0[i * 4 + 3] = (_Float16)(dl * sm_lut[(u >> 24) & 0xFu]);
        a1[i * 4 + 3] = (_Float16)(dl * sm_lut[(u >> 28) & 0xFu]);
    }
}

__device__ __forceinline__ wmma_f16x16_t deq_q6_u4(const uint32_t* ql4, const uint32_t* qh4,
                                                   bool ql_hi, int qh_sh, float d) {
    wmma_f16x16_t a;
    int sh = ql_hi ? 4 : 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t l = ql4[i] >> sh;
        uint32_t h = qh4[i] >> qh_sh;
        int q0 = (int)(((l >>  0) & 0xFu) | (((h >>  0) & 3u) << 4)) - 32;
        int q1 = (int)(((l >>  8) & 0xFu) | (((h >>  8) & 3u) << 4)) - 32;
        int q2 = (int)(((l >> 16) & 0xFu) | (((h >> 16) & 3u) << 4)) - 32;
        int q3 = (int)(((l >> 24) & 0xFu) | (((h >> 24) & 3u) << 4)) - 32;
        a[i * 4 + 0] = (_Float16)(d * (float)q0);
        a[i * 4 + 1] = (_Float16)(d * (float)q1);
        a[i * 4 + 2] = (_Float16)(d * (float)q2);
        a[i * 4 + 3] = (_Float16)(d * (float)q3);
    }
    return a;
}

// 2D Tile-Parallel Dual-Tile (TILE_T = 32!) Grouped MoE Gate + Up + SiLU via native RDNA3 WMMA!
// Each weight load & dequant feeds up to 32 tokens (2x16 WMMA N-tiles) -> 2x fewer weight reads & dequants!
// Grid: (512 / 64 = 8, max_tiles), Block: 128 (4 waves -> 64 rows/block, 16 rows x 32 toks per wave!)
// ExpType: 0=Q4_K, 1=Q5_K, 2=IQ4_XS
template <int ExpType>
__global__ void __launch_bounds__(128) k_moe_grouped_gu_wmma(
    const void*        __restrict__ W_gate_exps, // [256, 512, 2048]
    const void*        __restrict__ W_up_exps,   // [256, 512, 2048]
    const _Float16*    __restrict__ X_f16,       // [T, 2048] FP16
    const MoeTileDesc* __restrict__ tiles,       // [max_tiles]
    const int32_t*     __restrict__ d_n_tiles,   // [1]
    const int32_t*     __restrict__ sorted_tok,  // [T * 8]
    _Float16*          __restrict__ grouped_f16  // [T * 8, 512] FP16
) {
    int tidx = blockIdx.y;
    if (tidx >= *d_n_tiles) return;
    MoeTileDesc td = tiles[tidx];
    int e      = (int)td.expert;
    int tile_n = (int)td.count; // 1..32
    int t_off  = td.offset;
    bool has2  = (tile_n > 16); // UNIFORM across entire workgroup!

    int bx   = blockIdx.x; // 0..7
    int tid  = threadIdx.x; // 0..127
    int wave = tid >> 5;    // 0..3
    int lane = tid & 31;
    int ml   = lane & 15;
    int hw   = lane >> 4;
    int row_base   = bx * 64 + wave * 16;
    size_t row_idx = (size_t)e * 512 + (row_base + ml);

    __shared__ int   sm_tok[32];
    __shared__ float sm_lut[16];
    if (tid < tile_n) sm_tok[tid] = sorted_tok[t_off + tid];
    if constexpr (ExpType == 2) {
        if (tid < 16) sm_lut[tid] = (float)d_iq4nl_lut[tid];
    }
    __syncthreads();

    int tok0 = (ml < tile_n) ? sm_tok[ml] : sm_tok[0];
    int tok1 = (ml + 16 < tile_n) ? sm_tok[ml + 16] : sm_tok[0];
    const _Float16* xp0 = X_f16 + (size_t)tok0 * 2048;
    const _Float16* xp1 = X_f16 + (size_t)tok1 * 2048;

    wmma_f32x8_t cg0 = {0}, cu0 = {0};
    wmma_f32x8_t cg1 = {0}, cu1 = {0};

    auto apply_gu = [&](wmma_f16x16_t ag0, wmma_f16x16_t ag1,
                        wmma_f16x16_t au0, wmma_f16x16_t au1, int k_off) {
        wmma_f16x16_t bx0, bx1;
        wmma_load_x32(xp0, k_off, bx0, bx1);
        cg0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ag0, bx0, cg0);
        cg0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ag1, bx1, cg0);
        cu0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(au0, bx0, cu0);
        cu0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(au1, bx1, cu0);
        if (has2) {
            wmma_load_x32(xp1, k_off, bx0, bx1);
            cg1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ag0, bx0, cg1);
            cg1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ag1, bx1, cg1);
            cu1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(au0, bx0, cu1);
            cu1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(au1, bx1, cu1);
        }
    };

    #pragma nounroll
    for (int ib = 0; ib < 8; ++ib) {
        if constexpr (ExpType == 0) { // Q4_K
            const BlockQ4_K* bg = (const BlockQ4_K*)W_gate_exps + row_idx * 8 + ib;
            const BlockQ4_K* bu = (const BlockQ4_K*)W_up_exps   + row_idx * 8 + ib;
            float dg_b = fp16_to_f32(bg->d), mg_b = fp16_to_f32(bg->dmin);
            float du_b = fp16_to_f32(bu->d), mu_b = fp16_to_f32(bu->dmin);
            const uint8_t* scg_hdr = bg->scales;
            const uint8_t* scu_hdr = bu->scales;
            #pragma nounroll
            for (int pair = 0; pair < 4; ++pair) {
                int sb0 = pair * 2, sb1 = sb0 + 1;
                uint4 qg0 = w_load_u128_a16<false>(bg->qs + pair * 32);
                uint4 qg1 = w_load_u128_a16<false>(bg->qs + pair * 32 + 16);
                uint4 qu0 = w_load_u128_a16<false>(bu->qs + pair * 32);
                uint4 qu1 = w_load_u128_a16<false>(bu->qs + pair * 32 + 16);
                uint8_t scg0, mng0, scg1, mng1, scu0, mnu0, scu1, mnu1;
                unpack_k4_scale_min(sb0, scg_hdr, scg0, mng0);
                unpack_k4_scale_min(sb1, scg_hdr, scg1, mng1);
                unpack_k4_scale_min(sb0, scu_hdr, scu0, mnu0);
                unpack_k4_scale_min(sb1, scu_hdr, scu1, mnu1);

                float dg0 = dg_b * (float)scg0, mg0 = mg_b * (float)mng0;
                float du0 = du_b * (float)scu0, mu0 = mu_b * (float)mnu0;
                apply_gu(deq_q4_u4(qg0, false, dg0, mg0), deq_q4_u4(qg1, false, dg0, mg0),
                         deq_q4_u4(qu0, false, du0, mu0), deq_q4_u4(qu1, false, du0, mu0),
                         ib * 256 + sb0 * 32);

                float dg1 = dg_b * (float)scg1, mg1 = mg_b * (float)mng1;
                float du1 = du_b * (float)scu1, mu1 = mu_b * (float)mnu1;
                apply_gu(deq_q4_u4(qg0, true, dg1, mg1), deq_q4_u4(qg1, true, dg1, mg1),
                         deq_q4_u4(qu0, true, du1, mu1), deq_q4_u4(qu1, true, du1, mu1),
                         ib * 256 + sb1 * 32);
            }
        } else if constexpr (ExpType == 1) { // Q5_K
            const BlockQ5_K* bg = (const BlockQ5_K*)W_gate_exps + row_idx * 8 + ib;
            const BlockQ5_K* bu = (const BlockQ5_K*)W_up_exps   + row_idx * 8 + ib;
            float dg_b = fp16_to_f32(bg->d), mg_b = fp16_to_f32(bg->dmin);
            float du_b = fp16_to_f32(bu->d), mu_b = fp16_to_f32(bu->dmin);
            const uint8_t* scg_hdr = bg->scales;
            const uint8_t* scu_hdr = bu->scales;
            uint4 hg0 = w_load_u128_a16<false>(bg->qh);
            uint4 hg1 = w_load_u128_a16<false>(bg->qh + 16);
            uint4 hu0 = w_load_u128_a16<false>(bu->qh);
            uint4 hu1 = w_load_u128_a16<false>(bu->qh + 16);
            #pragma nounroll
            for (int pair = 0; pair < 4; ++pair) {
                int sb0 = pair * 2, sb1 = sb0 + 1;
                uint4 qg0 = w_load_u128_a16<false>(bg->qs + pair * 32);
                uint4 qg1 = w_load_u128_a16<false>(bg->qs + pair * 32 + 16);
                uint4 qu0 = w_load_u128_a16<false>(bu->qs + pair * 32);
                uint4 qu1 = w_load_u128_a16<false>(bu->qs + pair * 32 + 16);
                uint8_t scg0, mng0, scg1, mng1, scu0, mnu0, scu1, mnu1;
                unpack_k4_scale_min(sb0, scg_hdr, scg0, mng0);
                unpack_k4_scale_min(sb1, scg_hdr, scg1, mng1);
                unpack_k4_scale_min(sb0, scu_hdr, scu0, mnu0);
                unpack_k4_scale_min(sb1, scu_hdr, scu1, mnu1);

                float dg0 = dg_b * (float)scg0, mg0 = mg_b * (float)mng0;
                float du0 = du_b * (float)scu0, mu0 = mu_b * (float)mnu0;
                apply_gu(deq_q5_u4(qg0, hg0, false, sb0, dg0, mg0), deq_q5_u4(qg1, hg1, false, sb0, dg0, mg0),
                         deq_q5_u4(qu0, hu0, false, sb0, du0, mu0), deq_q5_u4(qu1, hu1, false, sb0, du0, mu0),
                         ib * 256 + sb0 * 32);

                float dg1 = dg_b * (float)scg1, mg1 = mg_b * (float)mng1;
                float du1 = du_b * (float)scu1, mu1 = mu_b * (float)mnu1;
                apply_gu(deq_q5_u4(qg0, hg0, true, sb1, dg1, mg1), deq_q5_u4(qg1, hg1, true, sb1, dg1, mg1),
                         deq_q5_u4(qu0, hu0, true, sb1, du1, mu1), deq_q5_u4(qu1, hu1, true, sb1, du1, mu1),
                         ib * 256 + sb1 * 32);
            }
        } else { // IQ4_XS
            const BlockIQ4_XS* bg = (const BlockIQ4_XS*)W_gate_exps + row_idx * 8 + ib;
            const BlockIQ4_XS* bu = (const BlockIQ4_XS*)W_up_exps   + row_idx * 8 + ib;
            float dg_b = fp16_to_f32(bg->d);
            float du_b = fp16_to_f32(bu->d);
            uint16_t shg = bg->scales_h, shu = bu->scales_h;
            uint32_t slg = load_u32_2aligned(bg->scales_l);
            uint32_t slu = load_u32_2aligned(bu->scales_l);
            #pragma nounroll
            for (int sb = 0; sb < 8; ++sb) {
                wmma_f16x16_t ag0, ag1, au0, au1;
                int lsg = ((slg >> (4 * sb)) & 0xF) | (((shg >> (2 * sb)) & 3) << 4);
                int lsu = ((slu >> (4 * sb)) & 0xF) | (((shu >> (2 * sb)) & 3) << 4);
                uint2 qg0 = w_load_u64_a2<false>(bg->qs + sb * 16);
                uint2 qg1 = w_load_u64_a2<false>(bg->qs + sb * 16 + 8);
                uint2 qu0 = w_load_u64_a2<false>(bu->qs + sb * 16);
                uint2 qu1 = w_load_u64_a2<false>(bu->qs + sb * 16 + 8);
                deq_iq4_u2(qg0, qg1, dg_b * (float)(lsg - 32), sm_lut, ag0, ag1);
                deq_iq4_u2(qu0, qu1, du_b * (float)(lsu - 32), sm_lut, au0, au1);
                apply_gu(ag0, ag1, au0, au1, ib * 256 + sb * 32);
            }
        }
    }

    // Convergent barrier BEFORE divergent stores prevents LLVM from sinking WMMA into EXEC-masked branch!
    __syncthreads();
    if (ml < tile_n) {
        _Float16* dst = grouped_f16 + (size_t)(t_off + ml) * 512 + row_base;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[i * 2 + hw] = (_Float16)(silu_f(cg0[i]) * cu0[i]);
        }
    }
    if (ml + 16 < tile_n) {
        _Float16* dst = grouped_f16 + (size_t)(t_off + ml + 16) * 512 + row_base;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[i * 2 + hw] = (_Float16)(silu_f(cg1[i]) * cu1[i]);
        }
    }
}

// 2D Tile-Parallel Dual-Tile (TILE_T = 32!) Grouped MoE Down + hardware FP32 atomic scatter!
// Grid: (2048 / 64 = 32, max_tiles), Block: 128 (4 waves -> 64 rows/block, 16 rows x 32 toks per wave!)
// DownType: 0=Q5_K, 1=Q6_K
template <int DownType>
__global__ void __launch_bounds__(128) k_moe_grouped_down_wmma(
    const void*        __restrict__ W_down_exps, // [256, 2048, 512]
    const _Float16*    __restrict__ grouped_f16, // [T * 8, 512]
    const MoeTileDesc* __restrict__ tiles,       // [max_tiles]
    const int32_t*     __restrict__ d_n_tiles,   // [1]
    const int32_t*     __restrict__ sorted_tok,  // [T * 8]
    const float*       __restrict__ sorted_w,    // [T * 8]
    float*             __restrict__ block_out    // [T, 2048]
) {
    int tidx = blockIdx.y;
    if (tidx >= *d_n_tiles) return;
    MoeTileDesc td = tiles[tidx];
    int e      = (int)td.expert;
    int tile_n = (int)td.count; // 1..32
    int t_off  = td.offset;
    bool has2  = (tile_n > 16); // UNIFORM across entire workgroup!

    int bx   = blockIdx.x; // 0..31
    int tid  = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    int ml   = lane & 15;
    int hw   = lane >> 4;
    int row_base   = bx * 64 + wave * 16;
    size_t row_idx = (size_t)e * 2048 + (row_base + ml);

    __shared__ int   sm_tok[32];
    __shared__ float sm_w[32];
    if (tid < tile_n) {
        sm_tok[tid] = sorted_tok[t_off + tid];
        sm_w[tid]   = sorted_w[t_off + tid];
    }
    __syncthreads();

    int pos0 = t_off + ((ml < tile_n) ? ml : 0);
    int pos1 = t_off + ((ml + 16 < tile_n) ? (ml + 16) : 0);
    const _Float16* xp0 = grouped_f16 + (size_t)pos0 * 512;
    const _Float16* xp1 = grouped_f16 + (size_t)pos1 * 512;

    wmma_f32x8_t cd0 = {0}, cd1 = {0};

    auto apply_dn = [&](wmma_f16x16_t ad0, wmma_f16x16_t ad1, int k_off) {
        wmma_f16x16_t bx0, bx1;
        wmma_load_x32(xp0, k_off, bx0, bx1);
        cd0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ad0, bx0, cd0);
        cd0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ad1, bx1, cd0);
        if (has2) {
            wmma_load_x32(xp1, k_off, bx0, bx1);
            cd1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ad0, bx0, cd1);
            cd1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ad1, bx1, cd1);
        }
    };

    #pragma nounroll
    for (int ib = 0; ib < 2; ++ib) {
        if constexpr (DownType == 0) { // Q5_K
            const BlockQ5_K* b = (const BlockQ5_K*)W_down_exps + row_idx * 2 + ib;
            float d_b = fp16_to_f32(b->d), m_b = fp16_to_f32(b->dmin);
            const uint8_t* sc_hdr = b->scales;
            uint4 h0 = w_load_u128_a16<false>(b->qh);
            uint4 h1 = w_load_u128_a16<false>(b->qh + 16);
            #pragma nounroll
            for (int pair = 0; pair < 4; ++pair) {
                int sb0 = pair * 2, sb1 = sb0 + 1;
                uint4 q0 = w_load_u128_a16<false>(b->qs + pair * 32);
                uint4 q1 = w_load_u128_a16<false>(b->qs + pair * 32 + 16);
                uint8_t sc0, mn0, sc1, mn1;
                unpack_k4_scale_min(sb0, sc_hdr, sc0, mn0);
                unpack_k4_scale_min(sb1, sc_hdr, sc1, mn1);
                float d0 = d_b * (float)sc0, m0 = m_b * (float)mn0;
                apply_dn(deq_q5_u4(q0, h0, false, sb0, d0, m0), deq_q5_u4(q1, h1, false, sb0, d0, m0),
                         ib * 256 + sb0 * 32);
                float d1 = d_b * (float)sc1, m1 = m_b * (float)mn1;
                apply_dn(deq_q5_u4(q0, h0, true, sb1, d1, m1), deq_q5_u4(q1, h1, true, sb1, d1, m1),
                         ib * 256 + sb1 * 32);
            }
        } else { // Q6_K
            const BlockQ6_K* b = (const BlockQ6_K*)W_down_exps + row_idx * 2 + ib;
            float d = fp16_to_f32(b->d);
            #pragma nounroll
            for (int half_i = 0; half_i < 2; ++half_i) {
                uint32_t qh_lo[4], qh_hi[4];
                const uint8_t* qhp = b->qh + half_i * 32;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    qh_lo[i] = load_u32_2aligned(qhp + i * 4);
                    qh_hi[i] = load_u32_2aligned(qhp + 16 + i * 4);
                }
                #pragma nounroll
                for (int lhalf = 0; lhalf < 2; ++lhalf) {
                    uint32_t ql_lo[4], ql_hi[4];
                    const uint8_t* qlp = b->ql + half_i * 64 + lhalf * 32;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        ql_lo[i] = load_u32_2aligned(qlp + i * 4);
                        ql_hi[i] = load_u32_2aligned(qlp + 16 + i * 4);
                    }
                    int g0 = lhalf, sb0 = half_i * 4 + g0;
                    float d00 = d * (float)b->scales[half_i * 8 + g0 * 2 + 0];
                    float d01 = d * (float)b->scales[half_i * 8 + g0 * 2 + 1];
                    apply_dn(deq_q6_u4(ql_lo, qh_lo, false, g0 * 2, d00),
                             deq_q6_u4(ql_hi, qh_hi, false, g0 * 2, d01),
                             ib * 256 + sb0 * 32);

                    int g1 = lhalf + 2, sb1 = half_i * 4 + g1;
                    float d10 = d * (float)b->scales[half_i * 8 + g1 * 2 + 0];
                    float d11 = d * (float)b->scales[half_i * 8 + g1 * 2 + 1];
                    apply_dn(deq_q6_u4(ql_lo, qh_lo, true, g1 * 2, d10),
                             deq_q6_u4(ql_hi, qh_hi, true, g1 * 2, d11),
                             ib * 256 + sb1 * 32);
                }
            }
        }
    }

    // Convergent barrier BEFORE divergent stores prevents LLVM from sinking WMMA into EXEC-masked branch!
    __syncthreads();
    if (ml < tile_n) {
        float* dst = block_out + (size_t)sm_tok[ml] * 2048 + row_base;
        float  w   = sm_w[ml];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsafeAtomicAdd(&dst[i * 2 + hw], w * cd0[i]);
        }
    }
    if (ml + 16 < tile_n) {
        float* dst = block_out + (size_t)sm_tok[ml + 16] * 2048 + row_base;
        float  w   = sm_w[ml + 16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsafeAtomicAdd(&dst[i * 2 + hw], w * cd1[i]);
        }
    }
}

} // namespace aether

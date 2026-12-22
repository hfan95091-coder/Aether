#include "engine.hpp"
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <vector>
using namespace aether;

static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

__global__ void k_f32_to_f16_ref(const float* src, __half* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void k_f16_to_f32_ref(const __half* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

__global__ void k_bf16_to_f16_ref(const uint16_t* src, __half* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(bf16_to_f32(src[i]));
}

__global__ void k_f16_to_f32_strided_ref(const __half* src, float* dst, int Ns, int N_full, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < Ns * T) {
        int t = idx / Ns;
        int c = idx - t * Ns;
        dst[(size_t)t * N_full + c] = __half2float(src[idx]);
    }
}

namespace bench {

typedef uint32_t u32x2_a2 __attribute__((ext_vector_type(2), aligned(2)));
typedef uint32_t u32x4_a2 __attribute__((ext_vector_type(4), aligned(2)));
typedef uint32_t u32_a2   __attribute__((aligned(2)));
typedef uint32_t u32x2_a8 __attribute__((ext_vector_type(2), aligned(8)));
typedef uint32_t u32x4_a16 __attribute__((ext_vector_type(4), aligned(16)));

__device__ __forceinline__ uint2 nt_load_u64_a2(const void* p) {
    u32x2_a2 v = __builtin_nontemporal_load((const u32x2_a2*)p);
    return make_uint2(v.x, v.y);
}
__device__ __forceinline__ uint32_t nt_load_u32_a2(const void* p) {
    return __builtin_nontemporal_load((const u32_a2*)p);
}
__device__ __forceinline__ uint16_t nt_load_u16(const void* p) {
    return __builtin_nontemporal_load((const uint16_t*)p);
}
__device__ __forceinline__ uint2 load_u64_a2_cached(const void* p) {
    u32x2_a2 v = *(const u32x2_a2*)p;
    return make_uint2(v.x, v.y);
}

// Test variants of Q8_0 GEMV (T=1):
// M=0: current load_u32_2aligned cached
// M=1: unaligned u32x2_a2 cached (single global_load_b64)
// M=2: unaligned u32x2_a2 NT (single global_load_b64 slc dlc!)
// M=3: unaligned u32x2_a2 NT + 2 rows/wave (register reuse of X!)
template <int MODE>
__global__ void __launch_bounds__(128) k_mmvq_q8_test(
    const BlockQ8_0* __restrict__ W,
    const BlockQ8_1* __restrict__ X,
    float*           __restrict__ Y,
    int N, int K_blocks
) {
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int blk_in_group = lane >> 2;
    int sub = (lane & 3) * 8;

    if constexpr (MODE == 3) {
        int row0 = (blockIdx.x * 4 + wave) * 2;
        if (row0 >= N) return;
        int row1 = row0 + 1;
        bool has1 = (row1 < N);
        const BlockQ8_0* w_r0 = W + (size_t)row0 * K_blocks;
        const BlockQ8_0* w_r1 = has1 ? (W + (size_t)row1 * K_blocks) : w_r0;
        float a0 = 0.0f, a1 = 0.0f;
        for (int b = blk_in_group; b < K_blocks; b += 8) {
            const BlockQ8_1* xb = X + b;
            uint2 xv = load_u64_8aligned(xb->qs + sub);
            float xd = xb->d;

            const BlockQ8_0* wb0 = w_r0 + b;
            float dw0 = fp16_to_f32(nt_load_u16(&wb0->d));
            uint2 wv0 = nt_load_u64_a2(wb0->qs + sub);
            int dp0 = sdot4_i8((int)wv0.y, (int)xv.y, sdot4_i8((int)wv0.x, (int)xv.x, 0));
            a0 += (float)dp0 * (dw0 * xd);

            const BlockQ8_0* wb1 = w_r1 + b;
            float dw1 = fp16_to_f32(nt_load_u16(&wb1->d));
            uint2 wv1 = nt_load_u64_a2(wb1->qs + sub);
            int dp1 = sdot4_i8((int)wv1.y, (int)xv.y, sdot4_i8((int)wv1.x, (int)xv.x, 0));
            a1 += (float)dp1 * (dw1 * xd);
        }
        float s0 = wave32_sum(a0);
        float s1 = wave32_sum(a1);
        if (lane == 0) {
            Y[row0] = s0;
            if (has1) Y[row1] = s1;
        }
    } else {
        int row = blockIdx.x * 4 + wave;
        if (row >= N) return;
        const BlockQ8_0* w_row = W + (size_t)row * K_blocks;
        float acc = 0.0f;
        for (int b = blk_in_group; b < K_blocks; b += 8) {
            const BlockQ8_0* wb = w_row + b;
            float dw;
            int w0, w1;
            if constexpr (MODE == 0) {
                dw = fp16_to_f32(wb->d);
                w0 = (int)load_u32_2aligned(wb->qs + sub);
                w1 = (int)load_u32_2aligned(wb->qs + sub + 4);
            } else if constexpr (MODE == 1) {
                dw = fp16_to_f32(wb->d);
                uint2 wv = load_u64_a2_cached(wb->qs + sub);
                w0 = (int)wv.x; w1 = (int)wv.y;
            } else {
                dw = fp16_to_f32(nt_load_u16(&wb->d));
                uint2 wv = nt_load_u64_a2(wb->qs + sub);
                w0 = (int)wv.x; w1 = (int)wv.y;
            }
            const BlockQ8_1* xb = X + b;
            uint2 xv = load_u64_8aligned(xb->qs + sub);
            int dp = sdot4_i8(w1, (int)xv.y, sdot4_i8(w0, (int)xv.x, 0));
            acc += (float)dp * (dw * xb->d);
        }
        float s = wave32_sum(acc);
        if (lane == 0) Y[row] = s;
    }
}

// Fast vectorized Q8_0 -> F16 dequantizer with NT source loads (preserves MALL for FP16 output!)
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

__global__ void k_f16_to_f32_strided(
    const __half* __restrict__ src,
    float*        __restrict__ dst,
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

} // namespace bench

// Head-Major SoA Cache-Line Aligned KV Cache QSA Prefill Benchmark!
__global__ void __launch_bounds__(256) k_qsa_prefill_gqa8_soa_f16(
    const float*    __restrict__ Q,
    const float*    __restrict__ gate,
    const int8_t*   __restrict__ K_qs,
    const uint16_t* __restrict__ K_sc,
    const int8_t*   __restrict__ V_qs,
    const uint16_t* __restrict__ V_sc,
    const int32_t*  __restrict__ top_blocks,
    const int32_t*  __restrict__ top_counts,
    __half*         __restrict__ out_f16,
    const int32_t*  __restrict__ d_pos0,
    int kv_mask, int T
) {
    int t    = blockIdx.x; // X = T so ALL tokens of hkv=0 finish in L3 MALL before hkv=1 starts!
    int hkv  = blockIdx.y; // Y = 0..1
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

    const int8_t*   kqs_h = K_qs + (size_t)hkv * kv_cap * 256;
    const uint16_t* ksc_h = K_sc + (size_t)hkv * kv_cap * 4;
    const int8_t*   vqs_h = V_qs + (size_t)hkv * kv_cap * 256;
    const uint16_t* vsc_h = V_sc + (size_t)hkv * kv_cap * 4;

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
            sm_k[wave][lane] = *(const uint2*)(kqs_h + (size_t)slot * 256 + lane * 8);
            sm_v[wave][lane] = *(const uint2*)(vqs_h + (size_t)slot * 256 + lane * 8);
            if (lane < 4) {
                sm_ks[wave][lane] = fp16_to_f32(ksc_h[(size_t)slot * 4 + lane]);
                sm_vs[wave][lane] = fp16_to_f32(vsc_h[(size_t)slot * 4 + lane]);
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

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::string s1 = R"(D:\AI\Models\Qwen4-35B-A3B-GGUF\UD-Q4_K_M\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf)";
    std::string s2 = R"(D:\AI\Models\Qwen4-35B-A3B-GGUF\UD-Q4_K_M\Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf)";
    AetherEngine eng;
    eng.init(s1, s2, 18, 131072, true, true);

    // 1. COLD Q8_0 GEMV microbench + exactness check across all 4 variants!
    printf("\n=== 1. COLD Q8_0 GEMV (native __builtin_nontemporal_load slc dlc + b64 + 2-row/wave) ===\n");
    for (int dev = 0; dev < 2; ++dev) {
        HIP_CHECK(hipSetDevice(dev));
        StageScratch& st = (dev == 0) ? eng.st0 : eng.st1;
        hipStream_t s = st.stream;

        const auto& Lg = eng.layers[dev == 0 ? 4 : 20];
        std::vector<float> h_ref(12288), h_tst(12288), h_x(2048);
        for (int i = 0; i < 2048; ++i) h_x[i] = sinf(i * 0.13f);
        HIP_CHECK(hipMemcpy(st.mixed, h_x.data(), 2048 * 4, hipMemcpyHostToDevice));
        launch_quantize_q8_1(st.mixed, st.mixed_q8, 2048, s);

        hipLaunchKernelGGL(bench::k_mmvq_q8_test<0>, dim3(12288/4), dim3(128), 0, s, (const BlockQ8_0*)Lg.attn_qkv_gate, st.mixed_q8, st.qkv_z, 12288, 64);
        st.sync_fast();
        HIP_CHECK(hipMemcpy(h_ref.data(), st.qkv_z, 12288 * 4, hipMemcpyDeviceToHost));

        const char* mnames[] = {"M0_u16_cached ", "M1_b64_cached ", "M2_b64_NT     ", "M3_b64_NT_2row"};
        int n_gdn = 0;
        for (int il = (dev == 0 ? 0 : 18); il < (dev == 0 ? 18 : 40); ++il)
            if (eng.layers[il].is_recr) n_gdn++;

        for (int m = 0; m < 4; ++m) {
            if (m == 0) hipLaunchKernelGGL(bench::k_mmvq_q8_test<0>, dim3(12288/4), dim3(128), 0, s, (const BlockQ8_0*)Lg.attn_qkv_gate, st.mixed_q8, st.qkv_z, 12288, 64);
            if (m == 1) hipLaunchKernelGGL(bench::k_mmvq_q8_test<1>, dim3(12288/4), dim3(128), 0, s, (const BlockQ8_0*)Lg.attn_qkv_gate, st.mixed_q8, st.qkv_z, 12288, 64);
            if (m == 2) hipLaunchKernelGGL(bench::k_mmvq_q8_test<2>, dim3(12288/4), dim3(128), 0, s, (const BlockQ8_0*)Lg.attn_qkv_gate, st.mixed_q8, st.qkv_z, 12288, 64);
            if (m == 3) hipLaunchKernelGGL(bench::k_mmvq_q8_test<3>, dim3(12288/8), dim3(128), 0, s, (const BlockQ8_0*)Lg.attn_qkv_gate, st.mixed_q8, st.qkv_z, 12288, 64);
            st.sync_fast();
            HIP_CHECK(hipMemcpy(h_tst.data(), st.qkv_z, 12288 * 4, hipMemcpyDeviceToHost));
            float maxd = 0.0f;
            for (int i = 0; i < 12288; ++i) maxd = std::max(maxd, fabsf(h_ref[i] - h_tst[i]));

            // Warm all GDN states into L3 first!
            for (int il = (dev == 0 ? 0 : 18); il < (dev == 0 ? 18 : 40); ++il)
                if (eng.layers[il].is_recr)
                    hipLaunchKernelGGL(k_gdn_recurrence, dim3(32, 32), dim3(128), 0, s, st.qkv_conv, st.beta_alpha, eng.layers[il].ssm_dt, eng.layers[il].ssm_a, eng.layers[il].ssm_buf[0], eng.layers[il].ssm_buf[0], st.gdn_out, 1);
            st.sync_fast();

            auto t0 = std::chrono::steady_clock::now();
            int reps = 6;
            for (int r = 0; r < reps; ++r) {
                for (int il = (dev == 0 ? 0 : 18); il < (dev == 0 ? 18 : 40); ++il) {
                    if (!eng.layers[il].is_recr) continue;
                    const BlockQ8_0* w = (const BlockQ8_0*)eng.layers[il].attn_qkv_gate;
                    if (m == 0) hipLaunchKernelGGL(bench::k_mmvq_q8_test<0>, dim3(12288/4), dim3(128), 0, s, w, st.mixed_q8, st.qkv_z, 12288, 64);
                    if (m == 1) hipLaunchKernelGGL(bench::k_mmvq_q8_test<1>, dim3(12288/4), dim3(128), 0, s, w, st.mixed_q8, st.qkv_z, 12288, 64);
                    if (m == 2) hipLaunchKernelGGL(bench::k_mmvq_q8_test<2>, dim3(12288/4), dim3(128), 0, s, w, st.mixed_q8, st.qkv_z, 12288, 64);
                    if (m == 3) hipLaunchKernelGGL(bench::k_mmvq_q8_test<3>, dim3(12288/8), dim3(128), 0, s, w, st.mixed_q8, st.qkv_z, 12288, 64);
                    hipLaunchKernelGGL(k_gdn_recurrence, dim3(32, 32), dim3(128), 0, s, st.qkv_conv, st.beta_alpha, eng.layers[il].ssm_dt, eng.layers[il].ssm_a, eng.layers[il].ssm_buf[0], eng.layers[il].ssm_buf[0], st.gdn_out, 1);
                }
            }
            st.sync_fast();
            double ms = ms_since(t0) / reps;
            printf("  [GPU%d] %s | max_diff=%.1e | %d x (qkv_gate + GDN_recur) = %.3f ms\n",
                   dev, mnames[m], maxd, n_gdn, ms);
        }

        if (dev == 1) {
            for (int m = 0; m < 4; ++m) {
                auto run = [&]() {
                    if (m == 0) hipLaunchKernelGGL(bench::k_mmvq_q8_test<0>, dim3(248320/4), dim3(128), 0, s, (const BlockQ8_0*)eng.output_weight, st.mixed_q8, st.logits, 248320, 64);
                    if (m == 1) hipLaunchKernelGGL(bench::k_mmvq_q8_test<1>, dim3(248320/4), dim3(128), 0, s, (const BlockQ8_0*)eng.output_weight, st.mixed_q8, st.logits, 248320, 64);
                    if (m == 2) hipLaunchKernelGGL(bench::k_mmvq_q8_test<2>, dim3(248320/4), dim3(128), 0, s, (const BlockQ8_0*)eng.output_weight, st.mixed_q8, st.logits, 248320, 64);
                    if (m == 3) hipLaunchKernelGGL(bench::k_mmvq_q8_test<3>, dim3(248320/8), dim3(128), 0, s, (const BlockQ8_0*)eng.output_weight, st.mixed_q8, st.logits, 248320, 64);
                };
                run(); st.sync_fast();
                auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < 10; ++r) run();
                st.sync_fast();
                double ms = ms_since(t0) / 10.0;
                printf("  [GPU1 LM_HEAD 540MB] %s -> %.3f ms (%.1f GB/s)\n", mnames[m], ms, 540.3 / ms);
            }
        }
    }

    // 2. Prefill Q8_0->F16 dequantizer + L3-tiled GEMM sweep on GPU 0 and GPU 1!
    printf("\n=== 2. PREFILL DEQUANT_NT + L3-TILED GEMM SWEEP (T=1024) ===\n");
    for (int dev = 0; dev < 2; ++dev) {
        HIP_CHECK(hipSetDevice(dev));
        StageScratch& st = (dev == 0) ? eng.st0 : eng.st1;
        hipStream_t s = st.stream;
        const auto& Lg = eng.layers[dev == 0 ? 4 : 20];
        int T = 1024, K = 2048, N = 12288, nb = (N * K) / 32;

        // Warm baseline GEMM first
        eng.gemm_q8_0_prefill(st, Lg.attn_qkv_gate, st.gemm_b_f16, st.qkv_z, N, T, K);
        st.sync_fast();

        // Dequant kernel speed
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 20; ++r)
            hipLaunchKernelGGL(k_dequant_q8_0_to_f16, dim3((nb + 7) / 8), dim3(256), 0, s, (const BlockQ8_0*)Lg.attn_qkv_gate, st.gemm_a_f16, nb);
        st.sync_fast();
        double deq_old = ms_since(t0) / 20.0;

        hipLaunchKernelGGL(bench::k_dequant_q8_0_to_f16_vec_nt, dim3((nb + 31) / 32), dim3(256), 0, s, (const BlockQ8_0*)Lg.attn_qkv_gate, st.gemm_a_f16, nb);
        st.sync_fast();
        t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 20; ++r)
            hipLaunchKernelGGL(bench::k_dequant_q8_0_to_f16_vec_nt, dim3((nb + 31) / 32), dim3(256), 0, s, (const BlockQ8_0*)Lg.attn_qkv_gate, st.gemm_a_f16, nb);
        st.sync_fast();
        double deq_new = ms_since(t0) / 20.0;
        printf("  [GPU%d] dequant_q8_0_to_f16(12288x2048): old=%.3f ms | vec_nt=%.3f ms\n", dev, deq_old, deq_new);

        if (dev == 1) {
            float alpha = 1.0f, beta = 0.0f;
            for (int tiles : {1, 2, 3, 4}) {
                int Ns = N / tiles;
                int nb_s = (Ns * K) / 32;
                auto run = [&]() {
                    for (int ti = 0; ti < tiles; ++ti) {
                        const BlockQ8_0* ws = (const BlockQ8_0*)Lg.attn_qkv_gate + (size_t)ti * nb_s;
                        hipLaunchKernelGGL(bench::k_dequant_q8_0_to_f16_vec_nt, dim3((nb_s + 31) / 32), dim3(256), 0, s, ws, st.gemm_a_f16, nb_s);
                        ROCBLAS_CHECK(rocblas_gemm_ex(st.rb, rocblas_operation_transpose, rocblas_operation_none,
                            Ns, T, K, &alpha, st.gemm_a_f16, rocblas_datatype_f16_r, K, st.gemm_b_f16, rocblas_datatype_f16_r, K,
                            &beta, st.gemm_c_f16, rocblas_datatype_f16_r, Ns, st.gemm_c_f16, rocblas_datatype_f16_r, Ns,
                            rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
                        hipLaunchKernelGGL(bench::k_f16_to_f32_strided, dim3((Ns / 4 + 255) / 256, T), dim3(256), 0, s, st.gemm_c_f16, st.qkv_z + ti * Ns, Ns, N, T);
                    }
                };
                run(); st.sync_fast();
                t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < 10; ++r) run();
                st.sync_fast();
                printf("  [GPU1 rocBLAS F16] tiles=%d (Ns=%d, A=%.0fMiB): %.3f ms\n", tiles, Ns, Ns*K*2.0/1048576.0, ms_since(t0)/10.0);
            }
        } else {
            float alpha = 1.0f, beta = 0.0f;
            for (int tiles : {2, 3, 4, 6}) {
                int Ns = N / tiles;
                int nb_s = (Ns * K) / 32;
                for (int is_f32 : {1, 0}) {
                    hipblasLtMatmulDesc_t opDesc; hipblasLtMatrixLayout_t layA, layB, layC;
                    hipblasLtMatmulDescCreate(&opDesc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
                    hipblasOperation_t opA = HIPBLAS_OP_T, opB = HIPBLAS_OP_N;
                    hipblasLtMatmulDescSetAttribute(opDesc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
                    hipblasLtMatmulDescSetAttribute(opDesc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
                    hipblasLtMatrixLayoutCreate(&layA, HIP_R_16F, K, Ns, K);
                    hipblasLtMatrixLayoutCreate(&layB, HIP_R_16F, K, T, K);
                    hipblasLtMatrixLayoutCreate(&layC, is_f32 ? HIP_R_32F : HIP_R_16F, Ns, T, is_f32 ? N : Ns);
                    hipblasLtMatmulPreference_t pref; hipblasLtMatmulPreferenceCreate(&pref);
                    hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &st.lt_ws_bytes, sizeof(st.lt_ws_bytes));
                    hipblasLtMatmulHeuristicResult_t res[8]; int n_res = 0;
                    hipblasLtMatmulAlgoGetHeuristic(st.lt, opDesc, layA, layB, layC, layC, pref, 8, res, &n_res);
                    hipblasLtMatmulPreferenceDestroy(pref);
                    if (n_res == 0) {
                        hipblasLtMatmulDescDestroy(opDesc); hipblasLtMatrixLayoutDestroy(layA); hipblasLtMatrixLayoutDestroy(layB); hipblasLtMatrixLayoutDestroy(layC);
                        continue;
                    }
                    int best = 0; double bms = 1e9;
                    void* cptr = is_f32 ? (void*)st.qkv_z : (void*)st.gemm_c_f16;
                    for (int a = 0; a < std::min(n_res, 6); ++a) {
                        if (hipblasLtMatmul(st.lt, opDesc, &alpha, st.gemm_a_f16, layA, st.gemm_b_f16, layB, &beta, cptr, layC, cptr, layC, &res[a].algo, st.lt_ws, st.lt_ws_bytes, s) != HIPBLAS_STATUS_SUCCESS) continue;
                        st.sync_fast();
                        auto ta = std::chrono::steady_clock::now();
                        for (int r = 0; r < 2; ++r)
                            hipblasLtMatmul(st.lt, opDesc, &alpha, st.gemm_a_f16, layA, st.gemm_b_f16, layB, &beta, cptr, layC, cptr, layC, &res[a].algo, st.lt_ws, st.lt_ws_bytes, s);
                        st.sync_fast();
                        double dt = ms_since(ta);
                        if (dt < bms) { bms = dt; best = a; }
                    }
                    auto run = [&]() {
                        for (int ti = 0; ti < tiles; ++ti) {
                            const BlockQ8_0* ws = (const BlockQ8_0*)Lg.attn_qkv_gate + (size_t)ti * nb_s;
                            hipLaunchKernelGGL(bench::k_dequant_q8_0_to_f16_vec_nt, dim3((nb_s + 31) / 32), dim3(256), 0, s, ws, st.gemm_a_f16, nb_s);
                            if (is_f32) {
                                float* op = st.qkv_z + ti * Ns;
                                hipblasLtMatmul(st.lt, opDesc, &alpha, st.gemm_a_f16, layA, st.gemm_b_f16, layB, &beta, op, layC, op, layC, &res[best].algo, st.lt_ws, st.lt_ws_bytes, s);
                            } else {
                                hipblasLtMatmul(st.lt, opDesc, &alpha, st.gemm_a_f16, layA, st.gemm_b_f16, layB, &beta, st.gemm_c_f16, layC, st.gemm_c_f16, layC, &res[best].algo, st.lt_ws, st.lt_ws_bytes, s);
                                hipLaunchKernelGGL(bench::k_f16_to_f32_strided, dim3((Ns / 4 + 255) / 256, T), dim3(256), 0, s, st.gemm_c_f16, st.qkv_z + ti * Ns, Ns, N, T);
                            }
                        }
                    };
                    run(); st.sync_fast();
                    t0 = std::chrono::steady_clock::now();
                    for (int r = 0; r < 10; ++r) run();
                    st.sync_fast();
                    printf("  [GPU0 hipBLASLt %s] tiles=%d (Ns=%d, A=%.0fMiB): %.3f ms\n", is_f32 ? "F32_DIR" : "F16+cst", tiles, Ns, Ns*K*2.0/1048576.0, ms_since(t0)/10.0);
                    hipblasLtMatmulDescDestroy(opDesc); hipblasLtMatrixLayoutDestroy(layA); hipblasLtMatrixLayoutDestroy(layB); hipblasLtMatrixLayoutDestroy(layC);
                }
            }
        }
    }

    // 3. AoS QSA layout-order A/B: identical inputs and KV cache, only grid axes differ.
    printf("\n=== 3. PREFILL QSA AoS GRID ORDER: dim3(2,T) vs dim3(T,2) ===\n");
    for (int dev = 0; dev < 2; ++dev) {
        HIP_CHECK(hipSetDevice(dev));
        StageScratch& st = (dev == 0) ? eng.st0 : eng.st1;
        hipStream_t s = st.stream;
        const auto& Lq = eng.layers[dev == 0 ? 7 : 23];
        int T = 1024, pos0 = 22000;
        HIP_CHECK(hipMemcpy(st.d_pos0, &pos0, 4, hipMemcpyHostToDevice));
        std::vector<int32_t> h_blks(T * 512), h_cnts(T, 512);
        for (int t = 0; t < T; ++t) {
            for (int b = 0; b < 512; ++b) {
                if (b < 64) h_blks[t * 512 + b] = b;
                else if (b < 192) h_blks[t * 512 + b] = 5370 + (b - 64);
                else h_blks[t * 512 + b] = ((b * 17 + (t / 4) * 3) % 5200) + 64;
            }
        }
        HIP_CHECK(hipMemcpy(st.idx_top_blks, h_blks.data(), h_blks.size() * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(st.idx_top_cnts, h_cnts.data(), h_cnts.size() * 4, hipMemcpyHostToDevice));

        __half* out_y_first = (__half*)st.qkv_z;
        hipLaunchKernelGGL((k_qsa_prefill_gqa8_gate_f16<false>), dim3(2, T), dim3(256), 0, s,
                           st.qsa_q, st.qsa_gate, Lq.k_cache, Lq.v_cache, st.idx_top_blks, st.idx_top_cnts, st.gemm_b_f16, st.d_pos0, Lq.kv_mask, T);
        hipLaunchKernelGGL((k_qsa_prefill_gqa8_gate_f16<true>), dim3(T, 2), dim3(256), 0, s,
                           st.qsa_q, st.qsa_gate, Lq.k_cache, Lq.v_cache, st.idx_top_blks, st.idx_top_cnts, out_y_first, st.d_pos0, Lq.kv_mask, T);
        st.sync_fast();
        std::vector<uint16_t> h_out_x(T * 4096), h_out_y(T * 4096);
        HIP_CHECK(hipMemcpy(h_out_x.data(), st.gemm_b_f16, h_out_x.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_out_y.data(), out_y_first, h_out_y.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
        size_t mismatches = 0;
        for (size_t i = 0; i < h_out_x.size(); ++i) mismatches += (h_out_x[i] != h_out_y[i]);

        auto time_grid = [&](bool t_first) {
            auto run = [&]() {
                if (t_first)
                    hipLaunchKernelGGL((k_qsa_prefill_gqa8_gate_f16<true>), dim3(T, 2), dim3(256), 0, s,
                                       st.qsa_q, st.qsa_gate, Lq.k_cache, Lq.v_cache, st.idx_top_blks, st.idx_top_cnts, out_y_first, st.d_pos0, Lq.kv_mask, T);
                else
                    hipLaunchKernelGGL((k_qsa_prefill_gqa8_gate_f16<false>), dim3(2, T), dim3(256), 0, s,
                                       st.qsa_q, st.qsa_gate, Lq.k_cache, Lq.v_cache, st.idx_top_blks, st.idx_top_cnts, st.gemm_b_f16, st.d_pos0, Lq.kv_mask, T);
            };
            run(); st.sync_fast();
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < 6; ++r) run();
            st.sync_fast();
            return ms_since(t0) / 6.0;
        };
        double ms_2_t = time_grid(false);
        double ms_t_2 = time_grid(true);
        printf("  [GPU%d QSA AoS pos=22K T=1024] dim3(2,T)=%.3f ms | dim3(T,2)=%.3f ms | ratio=%.3fx | mismatches=%zu\n",
               dev, ms_2_t, ms_t_2, ms_2_t / ms_t_2, mismatches);
    }
    // 4. Scalar-reference versus four-wide FP16/BF16 conversions on both GPUs.
    printf("\n=== 4. CONVERSION SCALAR vs VEC4 CORRECTNESS/TIMING ===\n");
    const int n_conv = (1 << 20) + 3;
    const int grid_vec = (((n_conv + 3) / 4) + 255) / 256;
    const int grid_ref = (n_conv + 255) / 256;
    std::vector<uint16_t> h_f16_bits(n_conv), h_bf16(n_conv);
    std::vector<float> h_f32(n_conv);
    for (int i = 0; i < n_conv; ++i) {
        h_f16_bits[i] = (uint16_t)(0x3C00u + (i & 255));
        h_bf16[i] = (uint16_t)(0x3F00u + (i & 255));
        h_f32[i] = ((float)((i & 4095) - 2048)) * (1.0f / 1024.0f);
    }
    std::vector<float> h_f32_vec(n_conv), h_f32_ref(n_conv);
    std::vector<uint16_t> h_f16_vec(n_conv), h_f16_ref(n_conv);
    for (int dev = 0; dev < 2; ++dev) {
        HIP_CHECK(hipSetDevice(dev));
        StageScratch& st = (dev == 0) ? eng.st0 : eng.st1;
        hipStream_t s = st.stream;
        __half* d_f16_src = nullptr;
        __half* d_f16_vec = nullptr;
        __half* d_f16_ref = nullptr;
        uint16_t* d_bf16_src = nullptr;
        float* d_f32_src = nullptr;
        float* d_f32_vec = nullptr;
        float* d_f32_ref = nullptr;
        HIP_CHECK(hipMalloc(&d_f16_src, (size_t)n_conv * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_f16_vec, (size_t)n_conv * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_f16_ref, (size_t)n_conv * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_bf16_src, (size_t)n_conv * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_f32_src, (size_t)n_conv * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_f32_vec, (size_t)n_conv * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_f32_ref, (size_t)n_conv * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_f16_src, h_f16_bits.data(), (size_t)n_conv * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_bf16_src, h_bf16.data(), (size_t)n_conv * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_f32_src, h_f32.data(), (size_t)n_conv * sizeof(float), hipMemcpyHostToDevice));

        auto time_kernel = [&](auto&& run, int reps) {
            run(); st.sync_fast();
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) run();
            st.sync_fast();
            return ms_since(t0) / reps;
        };

        auto f16_to_f32_vec = [&]() { hipLaunchKernelGGL(k_f16_to_f32, dim3(grid_vec), dim3(256), 0, s, d_f16_src, d_f32_vec, n_conv); };
        auto f16_to_f32_ref = [&]() { hipLaunchKernelGGL(k_f16_to_f32_ref, dim3(grid_ref), dim3(256), 0, s, d_f16_src, d_f32_ref, n_conv); };
        f16_to_f32_vec(); f16_to_f32_ref(); st.sync_fast();
        HIP_CHECK(hipMemcpy(h_f32_vec.data(), d_f32_vec, (size_t)n_conv * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_f32_ref.data(), d_f32_ref, (size_t)n_conv * sizeof(float), hipMemcpyDeviceToHost));
        bool f16_to_f32_ok = std::memcmp(h_f32_vec.data(), h_f32_ref.data(), (size_t)n_conv * sizeof(float)) == 0;
        double f16_to_f32_vec_ms = time_kernel(f16_to_f32_vec, 50);
        double f16_to_f32_ref_ms = time_kernel(f16_to_f32_ref, 50);

        auto f32_to_f16_vec = [&]() { hipLaunchKernelGGL(k_f32_to_f16, dim3(grid_vec), dim3(256), 0, s, d_f32_src, d_f16_vec, n_conv); };
        auto f32_to_f16_ref = [&]() { hipLaunchKernelGGL(k_f32_to_f16_ref, dim3(grid_ref), dim3(256), 0, s, d_f32_src, d_f16_ref, n_conv); };
        f32_to_f16_vec(); f32_to_f16_ref(); st.sync_fast();
        HIP_CHECK(hipMemcpy(h_f16_vec.data(), d_f16_vec, (size_t)n_conv * sizeof(uint16_t), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_f16_ref.data(), d_f16_ref, (size_t)n_conv * sizeof(uint16_t), hipMemcpyDeviceToHost));
        bool f32_to_f16_ok = std::memcmp(h_f16_vec.data(), h_f16_ref.data(), (size_t)n_conv * sizeof(uint16_t)) == 0;
        double f32_to_f16_vec_ms = time_kernel(f32_to_f16_vec, 50);
        double f32_to_f16_ref_ms = time_kernel(f32_to_f16_ref, 50);

        auto bf16_to_f16_vec = [&]() { hipLaunchKernelGGL(k_bf16_to_f16, dim3(grid_vec), dim3(256), 0, s, d_bf16_src, d_f16_vec, n_conv); };
        auto bf16_to_f16_ref = [&]() { hipLaunchKernelGGL(k_bf16_to_f16_ref, dim3(grid_ref), dim3(256), 0, s, d_bf16_src, d_f16_ref, n_conv); };
        bf16_to_f16_vec(); bf16_to_f16_ref(); st.sync_fast();
        HIP_CHECK(hipMemcpy(h_f16_vec.data(), d_f16_vec, (size_t)n_conv * sizeof(uint16_t), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_f16_ref.data(), d_f16_ref, (size_t)n_conv * sizeof(uint16_t), hipMemcpyDeviceToHost));
        bool bf16_to_f16_ok = std::memcmp(h_f16_vec.data(), h_f16_ref.data(), (size_t)n_conv * sizeof(uint16_t)) == 0;
        double bf16_to_f16_vec_ms = time_kernel(bf16_to_f16_vec, 50);
        double bf16_to_f16_ref_ms = time_kernel(bf16_to_f16_ref, 50);
        printf("  [GPU%d n=%d tail=3] f16->f32 exact=%s ref=%.4f ms vec4=%.4f ms | f32->f16 exact=%s ref=%.4f ms vec4=%.4f ms | bf16->f16 exact=%s ref=%.4f ms vec4_NT=%.4f ms\n",
               dev, n_conv, f16_to_f32_ok ? "PASS" : "FAIL", f16_to_f32_ref_ms, f16_to_f32_vec_ms,
               f32_to_f16_ok ? "PASS" : "FAIL", f32_to_f16_ref_ms, f32_to_f16_vec_ms,
               bf16_to_f16_ok ? "PASS" : "FAIL", bf16_to_f16_ref_ms, bf16_to_f16_vec_ms);

        const int strided_cases[2][2] = {{2052, 4108}, {2051, 4103}};
        const int T_strided = 17;
        for (const auto& dims : strided_cases) {
            int Ns = dims[0], N_full = dims[1];
            size_t src_count = (size_t)Ns * T_strided;
            size_t dst_count = (size_t)N_full * T_strided;
            std::vector<uint16_t> h_src(src_count);
            std::vector<float> h_init(dst_count, -1234.5f), h_out_vec(dst_count), h_out_ref(dst_count);
            for (size_t i = 0; i < src_count; ++i) h_src[i] = (uint16_t)(0x3C00u + (i & 255));
            __half* d_src = nullptr;
            float* d_out_vec = nullptr;
            float* d_out_ref = nullptr;
            HIP_CHECK(hipMalloc(&d_src, src_count * sizeof(uint16_t)));
            HIP_CHECK(hipMalloc(&d_out_vec, dst_count * sizeof(float)));
            HIP_CHECK(hipMalloc(&d_out_ref, dst_count * sizeof(float)));
            HIP_CHECK(hipMemcpy(d_src, h_src.data(), src_count * sizeof(uint16_t), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_out_vec, h_init.data(), dst_count * sizeof(float), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_out_ref, h_init.data(), dst_count * sizeof(float), hipMemcpyHostToDevice));
            int grid_x = ((Ns & 3) == 0 && (N_full & 3) == 0) ? (Ns / 4 + 255) / 256 : (Ns * T_strided + 255) / 256;
            dim3 vec_grid = ((Ns & 3) == 0 && (N_full & 3) == 0) ? dim3(grid_x, T_strided) : dim3(grid_x);
            auto strided_vec = [&]() { hipLaunchKernelGGL(bench::k_f16_to_f32_strided, vec_grid, dim3(256), 0, s, d_src, d_out_vec, Ns, N_full, T_strided); };
            auto strided_ref = [&]() { hipLaunchKernelGGL(k_f16_to_f32_strided_ref, dim3((Ns * T_strided + 255) / 256), dim3(256), 0, s, d_src, d_out_ref, Ns, N_full, T_strided); };
            strided_vec(); strided_ref(); st.sync_fast();
            HIP_CHECK(hipMemcpy(h_out_vec.data(), d_out_vec, dst_count * sizeof(float), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_out_ref.data(), d_out_ref, dst_count * sizeof(float), hipMemcpyDeviceToHost));
            size_t mismatches = 0;
            for (size_t i = 0; i < dst_count; ++i) mismatches += (std::memcmp(&h_out_vec[i], &h_out_ref[i], sizeof(float)) != 0);
            double strided_vec_ms = time_kernel(strided_vec, 50);
            double strided_ref_ms = time_kernel(strided_ref, 50);
            printf("  [GPU%d strided Ns=%d N_full=%d T=%d mode=%s] mismatches=%zu ref=%.4f ms vec=%.4f ms\n",
                   dev, Ns, N_full, T_strided, ((Ns & 3) == 0 && (N_full & 3) == 0) ? "vec4-2D" : "scalar-fallback", mismatches, strided_ref_ms, strided_vec_ms);
            HIP_CHECK(hipFree(d_src)); HIP_CHECK(hipFree(d_out_vec)); HIP_CHECK(hipFree(d_out_ref));
        }

        HIP_CHECK(hipFree(d_f16_src)); HIP_CHECK(hipFree(d_f16_vec)); HIP_CHECK(hipFree(d_f16_ref));
        HIP_CHECK(hipFree(d_bf16_src)); HIP_CHECK(hipFree(d_f32_src)); HIP_CHECK(hipFree(d_f32_vec)); HIP_CHECK(hipFree(d_f32_ref));
    }
    return 0;
}

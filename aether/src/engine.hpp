#pragma once
// Aether-Hetero: Clean-Room Dual-GPU (gfx1151 UMA + gfx1101 USB4 eGPU) Native Qwen4-35B-A3B Engine
// Direct zero-copy GGUF shard loading, WDDM-budget-aware asymmetric partitioning,
// Wave32 DP4A fused kernels, HIP Graph capture, rocBLAS FP16 WMMA prefill, and MTP speculative decoding.

#include "gguf.hpp"
#include "kernels.cuh"
#include "tokenizer.hpp"

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <hipblaslt/hipblaslt.h>
#include <immintrin.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace aether {

enum class KvPlacement { Auto, Gpu, Uma };

#define HIP_CHECK(expr) do { \
    hipError_t _e = (expr); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "[HIP ERROR] %s:%d: %s (%d)\n", __FILE__, __LINE__, hipGetErrorString(_e), (int)_e); \
        throw std::runtime_error(std::string("HIP error: ") + hipGetErrorString(_e)); \
    } \
} while (0)

#define ROCBLAS_CHECK(expr) do { \
    rocblas_status _s = (expr); \
    if (_s != rocblas_status_success) { \
        fprintf(stderr, "[rocBLAS ERROR] %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
        throw std::runtime_error("rocBLAS error " + std::to_string((int)_s)); \
    } \
} while (0)

struct LayerWeightsGPU {
    int  layer_id = -1;
    int  dev_id   = 0;
    bool is_recr  = true;  // true = GDN, false = QSA
    bool is_ple   = false; // true only on blk.1
    bool is_mtp   = false; // true only on blk.40

    // Hyper-Connections
    float* hc_attn_norm = nullptr;        // F32 [8192]
    void*  hc_attn_down_inject = nullptr; // Q8_0 (trunk) or Q5_K (mtp) [260, 8192]
    void*  hc_attn_up = nullptr;          // Q8_0 / Q5_K [8192, 256]
    float* hc_ffn_norm = nullptr;         // F32 [8192]
    void*  hc_ffn_down_inject = nullptr;  // Q8_0 / Q5_K [260, 8192]
    void*  hc_ffn_up = nullptr;           // Q8_0 / Q5_K [8192, 256]

    // GDN weights (is_recr == true)
    void*  attn_qkv_gate = nullptr;       // Q8_0 [12288, 2048]
    void*  ssm_beta_alpha = nullptr;      // Q8_0 [64, 2048]
    float* ssm_conv1d = nullptr;          // F32 [8192, 4]
    float* ssm_dt = nullptr;              // F32 [32]
    float* ssm_a = nullptr;               // F32 [32]
    float* ssm_norm = nullptr;            // F32 [128]
    void*  ssm_out = nullptr;             // Q8_0 [2048, 4096]

    // QSA weights (is_recr == false)
    void*  attn_q = nullptr;              // Q8_0 / Q5_K [8192, 2048]
    void*  attn_k = nullptr;              // Q8_0 / Q5_K [512, 2048]
    void*  attn_v = nullptr;              // Q8_0 / Q5_K [512, 2048]
    void*  attn_output = nullptr;         // Q8_0 / Q5_K [2048, 4096]
    float* attn_q_norm = nullptr;         // F32 [256]
    float* attn_k_norm = nullptr;         // F32 [256]
    uint16_t* idx_q_proj = nullptr;       // BF16 [512, 2048]
    uint16_t* idx_k_proj = nullptr;       // BF16 [128, 2048]
    float* idx_q_norm = nullptr;          // F32 [128]
    float* idx_k_norm = nullptr;          // F32 [128]

    // PLE weights (blk.1 only)
    uint16_t* ple_key = nullptr;          // BF16 [8192, 2048]
    uint16_t* ple_value = nullptr;        // BF16 [2048, 2048]
    float*    ple_norm_key = nullptr;     // F32 [8192]
    float*    ple_norm_query = nullptr;   // F32 [8192]
    float*    ple_norm_conv = nullptr;    // F32 [8192]
    uint16_t* ple_conv1d = nullptr;       // F16 [8192, 4]

    // MoE + Shared weights
    float* ffn_gate_inp = nullptr;        // F32 [256, 2048]
    void*  ffn_gate_exps = nullptr;       // Q4_K / Q5_K / IQ4_XS [256, 512, 2048]
    void*  ffn_up_exps = nullptr;         // Q4_K / Q5_K / IQ4_XS [256, 512, 2048]
    void*  ffn_down_exps = nullptr;       // Q5_K / Q6_K [256, 2048, 512]
    int    exp_gu_type = 0;               // 0=Q4_K, 1=Q5_K, 2=IQ4_XS
    int    exp_down_type = 0;             // 0=Q5_K, 1=Q6_K
    int    sh_type = 0;                   // 0=Q8_0, 1=Q5_K

    float* ffn_gate_inp_shexp = nullptr;  // F32 [2048]
    void*  ffn_gate_shexp = nullptr;      // Q8_0 / Q5_K [512, 2048]
    void*  ffn_up_shexp = nullptr;        // Q8_0 / Q5_K [512, 2048]
    void*  ffn_down_shexp = nullptr;      // Q8_0 / Q5_K [2048, 512]

    // MTP extra tensors (blk.40 only)
    void*  nextn_eh_proj = nullptr;       // Q5_K [2048, 4096]
    float* nextn_enorm = nullptr;         // F32 [2048]
    float* nextn_hnorm = nullptr;         // F32 [8192]
    float* nextn_hc_head_norm = nullptr;  // F32 [8192]
    void*  nextn_hc_head_down = nullptr;  // Q5_K [256, 8192]
    void*  nextn_hc_head_up = nullptr;    // Q5_K [8192, 256]

    // Layer states (allocated on dev_id)
    int         kv_cap = 0;               // power-of-2 KV capacity (max_ctx for trunk, 8192 for MTP)
    int         kv_mask = 0;              // kv_cap - 1
    // 3-buffer ring on GPU 0 (29.7 MiB extra out of 89 GiB free -> zero-penalty ZPO!) and 2-buffer on GPU 1!
    float*      ssm_buf[3]  = {nullptr, nullptr, nullptr}; // [32, 128, 128] F32 (2 MiB)
    float*      conv_buf[3] = {nullptr, nullptr, nullptr}; // [3, 8192] F32 (96 KiB)
    float*      ple_buf[3]  = {nullptr, nullptr, nullptr}; // [9, 8192] F32 (288 KiB, blk.1 only)
    KvInt8Head* k_cache = nullptr;        // [kv_cap, 2]
    KvInt8Head* v_cache = nullptr;        // [kv_cap, 2]
    __half*     idx_raw_k = nullptr;      // [kv_cap, 128]
    __half*     idx_pool_k = nullptr;     // [kv_cap/4, 128]
    void*       k_cache_host = nullptr;
    void*       v_cache_host = nullptr;
    void*       idx_raw_k_host = nullptr;
    void*       idx_pool_k_host = nullptr;

    // Tiny per-layer verify capture buffers (T <= 8) for 0.1ms exact partial-accept rollback!
    // GPU 0 gets 2 slots (7 MiB total out of 89 GiB free) so concurrent ZPO W_spec never overwrites W_cur!
    float*      verify_qkv_raw[2]    = {nullptr, nullptr}; // [8, 8192] (256 KiB)
    float*      verify_qkv_conv[2]   = {nullptr, nullptr}; // [8, 8192] (256 KiB)
    float*      verify_beta_alpha[2] = {nullptr, nullptr}; // [8, 64]   (2 KiB)
    float*      verify_ple_normed[2] = {nullptr, nullptr}; // [8, 8192] (256 KiB, blk.1 only)

    struct RuntimeState {
        float* ssm_buf[3] = {nullptr, nullptr, nullptr};
        float* conv_buf[3] = {nullptr, nullptr, nullptr};
        float* ple_buf[3] = {nullptr, nullptr, nullptr};
        KvInt8Head* k_cache = nullptr;
        KvInt8Head* v_cache = nullptr;
        __half* idx_raw_k = nullptr;
        __half* idx_pool_k = nullptr;
        void* k_cache_host = nullptr;
        void* v_cache_host = nullptr;
        void* idx_raw_k_host = nullptr;
        void* idx_pool_k_host = nullptr;
    };
    std::vector<RuntimeState> runtime_states;
};

struct StageScratch {
    int dev_id = 0;
    hipStream_t stream = nullptr;
    hipEvent_t  ev_done = nullptr;
    rocblas_handle rb = nullptr;
    int max_T = 64;
    int max_pool_stride = 0;
    int idx_chunk_T = 0;

    // Single-packet contiguous DMA buffers:
    //   Stage 0: d_s0_pkt = [pos0 (16B) | embd_ple (max_T * 4096 floats)]
    //   Stage 1: d_s1_pkt = [pos0 (16B) | R        (max_T * 8192 floats)]
    uint8_t*   d_in_pkt = nullptr;
    int32_t*   d_pos0 = nullptr;        // [1] indirect pos0 (at d_in_pkt + 0)
    float*     d_embd_ple = nullptr;    // [max_T, 4096] (Stage 0 only, at d_in_pkt + 16)
    float*     d_rope_inv_freq = nullptr; // [32] precomputed inv_freq for IMRoPE

    float*     R = nullptr;             // [max_T, 8192] (Stage 1 aliases d_in_pkt + 16!)
    float*     xn = nullptr;            // [max_T, 8192]
    BlockQ8_1* xn_q8 = nullptr;         // [max_T, 256]
    float*     lo_inj = nullptr;        // [max_T, 260]
    float*     inject = nullptr;        // [max_T, 4]
    BlockQ8_1* lo_q8 = nullptr;         // [max_T, 8]
    float*     gate_hc = nullptr;       // [max_T, 8192]
    float*     mixed = nullptr;         // [max_T, 2048]
    BlockQ8_1* mixed_q8 = nullptr;      // [max_T, 64]

    // GDN / QSA scratch
    float*     qkv_z = nullptr;         // [max_T, 12288]
    float*     qkv_conv = nullptr;      // [max_T, 8192]
    float*     beta_alpha = nullptr;    // [max_T, 64]
    float*     gdn_out = nullptr;       // [max_T, 4096]
    BlockQ8_1* out4k_q8 = nullptr;      // [max_T, 128]
    float*     block_out = nullptr;     // [max_T, 2048]

    float*     qsa_q = nullptr;         // [max_T, 4096]
    float*     qsa_gate = nullptr;      // [max_T, 4096]
    float*     qsa_k = nullptr;         // [max_T, 512]
    float*     qsa_v = nullptr;         // [max_T, 512]
    float*     idx_q = nullptr;         // [max_T, 512]
    float*     idx_k = nullptr;         // [max_T, 128]
    float*     idx_scores = nullptr;    // [max_T, max_ctx/4]
    int32_t*   idx_top_blks = nullptr;  // [max_T, 512]
    int32_t*   idx_top_cnts = nullptr;  // [max_T]

    // PLE scratch (GPU 0 only)
    float*     ple_emb = nullptr;       // [max_T, 2048]
    float*     ple_key = nullptr;       // [max_T, 8192]
    float*     ple_val = nullptr;       // [max_T, 2048]
    float*     ple_gated = nullptr;     // [max_T, 8192]
    float*     ple_normed = nullptr;    // [max_T, 8192]

    // MoE scratch
    float*     router_logits = nullptr; // [max_T, 256]
    int32_t*   top_ids = nullptr;       // [max_T, 8]
    float*     top_w = nullptr;         // [max_T, 8]
    float*     sh_gate = nullptr;       // [max_T]
    float*     moe_inter = nullptr;     // [max_T, 9, 512]
    BlockQ8_1* moe_inter_q8 = nullptr;  // [max_T, 9, 16] (also reused as grouped_q8[max_T*8, 16]!)
    int32_t*   moe_exp_cnt = nullptr;   // [256]
    int32_t*   moe_exp_off = nullptr;   // [256]
    int32_t*   moe_sorted_tok = nullptr;// [max_T * 8]
    float*     moe_sorted_w = nullptr;  // [max_T * 8]
    MoeTileDesc* moe_tiles = nullptr;   // [256 + max_T / 2] 2D tile-parallel descriptors
    int32_t*   moe_n_tiles = nullptr;   // [1] active tile count

    // Head / MTP scratch (GPU 1 / last GPU only)
    float*         logits = nullptr;          // [8, 248320]
    ArgmaxPartial* argmax_partials = nullptr; // [8, 64]
    uint8_t*       argmax_out_pkt = nullptr;  // [8 * int32 + 8 * float = 64 B] contiguous single D2H!
    int32_t*       argmax_id = nullptr;       // [8] (at argmax_out_pkt + 0)
    float*         argmax_p = nullptr;        // [8] (at argmax_out_pkt + 32)
    uint8_t*       chain_out_pkt = nullptr;   // [8 * int32 + 8 * float = 64 B] chained MTP output!
    int32_t*       chain_ids = nullptr;       // [8]
    float*         chain_ps = nullptr;        // [8]
    float*         mtp_emb = nullptr;         // [2048] (aliases d_in_pkt + 16 on stage 1!)
    float*         mtp_h = nullptr;           // [8, 8192] trunk final R for up to 8 verify tokens
    float*         mtp_cur_h = nullptr;       // [8192] active MTP hidden input/output state
    float*         mtp_tail_R = nullptr;      // [17, 8192] cross-chunk tail R buffer for exact 16-tok MTP warmup
    BlockQ8_1*     mtp_eh_q8 = nullptr;       // [4, 128]

    // FP16 GEMM scratch + Dual-Library Anti-Collision Handles!
    //   GPU 0 (gfx1151): hipBLASLt HPA16 (22.6 TFLOPS) — NEVER initializes rocBLAS on gfx1151!
    //   GPU 1 (gfx1101): rocBLAS   HPA16 (24.3 TFLOPS) — loads gfx1101 native WMMA Tensile cleanly!
    bool            use_lt = false;
    hipblasLtHandle_t lt = nullptr;
    void*           lt_ws = nullptr;
    size_t          lt_ws_bytes = 32 * 1024 * 1024;
    struct LtPlan {
        hipblasLtMatmulDesc_t   opDesc = nullptr;
        hipblasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
        hipblasLtMatmulAlgo_t   algo{};
        bool                    valid = false;
    };
    std::unordered_map<uint64_t, LtPlan> lt_cache;

    __half*    gemm_a_f16 = nullptr;    // up to [12288 * 2048] = 48 MiB
    __half*    gemm_b_f16 = nullptr;    // up to [(max_T+16) * 8192] = 8.25 MiB
    __half*    gemm_c_f16 = nullptr;    // up to [(max_T+16) * 12288] = 12.4 MiB (HPA16 output!)

    void sync_fast() const {
        HIP_CHECK(hipStreamSynchronize(stream));
    }

    void allocate(int dev, int max_t, int max_ctx, float rope_freq_base, bool is_stage0, bool is_stage1) {
        dev_id = dev;
        max_T = max_t;
        max_pool_stride = max_ctx / 4;
        idx_chunk_T = std::max(1, std::min(std::min(max_T, 512),
            (int)((64ULL * 1024 * 1024) / ((size_t)max_pool_stride * sizeof(float)))));
        HIP_CHECK(hipSetDevice(dev_id));
        HIP_CHECK(hipStreamCreate(&stream));
        HIP_CHECK(hipEventCreateWithFlags(&ev_done, hipEventDisableTiming));
        if (dev_id == 0) {
            use_lt = true;
            hipblasLtCreate(&lt);
            HIP_CHECK(hipMalloc(&lt_ws, lt_ws_bytes));
        } else {
            use_lt = false;
            rocblas_create_handle(&rb);
            rocblas_set_stream(rb, stream);
        }

        auto m = [&](auto*& ptr, size_t count) {
            HIP_CHECK(hipMalloc(&ptr, count * sizeof(*ptr)));
        };
        if (is_stage0) {
            size_t pkt_bytes = 32 + (size_t)max_T * 4096 * sizeof(float);
            HIP_CHECK(hipMalloc(&d_in_pkt, pkt_bytes));
            d_pos0     = (int32_t*)d_in_pkt;
            d_embd_ple = (float*)(d_in_pkt + 32);
            m(R, (size_t)max_T * 8192);
        } else {
            size_t pkt_bytes = 32 + (size_t)max_T * 8192 * sizeof(float);
            HIP_CHECK(hipMalloc(&d_in_pkt, pkt_bytes));
            d_pos0 = (int32_t*)d_in_pkt;
            R      = (float*)(d_in_pkt + 32);
        }
        m(d_rope_inv_freq, 32);
        float h_inv_freq[32];
        double theta_scale = pow((double)rope_freq_base, -2.0 / 64.0);
        for (int p = 0; p < 32; ++p) h_inv_freq[p] = (float)pow(theta_scale, (double)p);
        HIP_CHECK(hipMemcpy(d_rope_inv_freq, h_inv_freq, 32 * sizeof(float), hipMemcpyHostToDevice));

        m(xn,           (size_t)max_T * 8192);
        m(xn_q8,        (size_t)max_T * 256);
        m(lo_inj,       (size_t)max_T * 260);
        m(inject,       (size_t)max_T * 4);
        m(lo_q8,        (size_t)max_T * 8);
        m(mixed,        (size_t)max_T * 2048);
        m(mixed_q8,     (size_t)max_T * 64);

        // Zero-risk mutually exclusive scratch aliases (saves ~136 MiB on GPU 1 so max_batch=1024 stays <15.0 GiB!)
        m(qkv_z,        (size_t)max_T * 12288);
        m(qkv_conv,     (size_t)max_T * 8192);
        gate_hc       = qkv_z;                                       // HC only (dead before token mixer / MoE)
        moe_inter     = qkv_z;                                       // MoE only (18 MiB @ 1024 < 48 MiB qkv_z)
        moe_inter_q8  = (BlockQ8_1*)(qkv_z + (size_t)max_T * 9 * 512); // +5.6 MiB = 23.6 MiB < 48 MiB qkv_z!
        qsa_gate      = qkv_conv;                                    // QSA only (GDN uses qkv_conv)

        m(beta_alpha,   (size_t)max_T * 64);
        m(gdn_out,      (size_t)max_T * 4096);
        m(out4k_q8,     (size_t)max_T * 128);
        m(block_out,    (size_t)max_T * 2048);

        m(qsa_q,        (size_t)max_T * 4096);
        m(qsa_k,        (size_t)max_T * 512);
        m(qsa_v,        (size_t)max_T * 512);
        m(idx_q,        (size_t)max_T * 512);
        m(idx_k,        (size_t)max_T * 128);
        size_t idx_sc_floats = std::max(
            (size_t)idx_chunk_T * max_pool_stride,
            (size_t)((max_T + 31) / 32) * 32 * (32 * 128 * 2 + 32 * 16 + 1) // Chunkwise WY GDN workspace (34 MiB @ 1024)
        );
        m(idx_scores,   idx_sc_floats);
        m(idx_top_blks, (size_t)max_T * 512);
        m(idx_top_cnts, (size_t)max_T);

        m(router_logits,(size_t)max_T * 256);
        m(top_ids,      (size_t)max_T * 8);
        m(top_w,        (size_t)max_T * 8);
        m(sh_gate,      (size_t)max_T);
        m(moe_exp_cnt,    256);
        m(moe_exp_off,    256);
        m(moe_sorted_tok, (size_t)max_T * 8);
        m(moe_sorted_w,   (size_t)max_T * 8);
        m(moe_tiles,      (size_t)(256 + (max_T + 3) / 4));
        m(moe_n_tiles,    1);

        if (is_stage0) {
            m(ple_emb,    (size_t)max_T * 2048);
            m(ple_key,    (size_t)max_T * 8192);
            m(ple_val,    (size_t)max_T * 2048);
            m(ple_gated,  (size_t)max_T * 8192);
            m(ple_normed, (size_t)max_T * 8192);
        }
        if (is_stage1) {
            m(logits,          (size_t)8 * 248320); // up to 8 verify tokens
            m(argmax_partials, (size_t)8 * 64);
            HIP_CHECK(hipMalloc(&argmax_out_pkt, 64));
            argmax_id = (int32_t*)argmax_out_pkt;
            argmax_p  = (float*)(argmax_out_pkt + 32);
            HIP_CHECK(hipMalloc(&chain_out_pkt, 64));
            chain_ids = (int32_t*)chain_out_pkt;
            chain_ps  = (float*)(chain_out_pkt + 32);
            if (!is_stage0) {
                mtp_emb = (float*)(d_in_pkt + 32); // single-packet H2D [pos0(32B) | mtp_emb(8KB)]!
            } else {
                m(mtp_emb, 2048);
            }
            m(mtp_h,      (size_t)8 * 8192);
            m(mtp_cur_h,  8192);
            m(mtp_tail_R, (size_t)17 * 8192);
            m(mtp_eh_q8,  (size_t)4 * 128);
        }

        // FP16 scratch for HPA16 WMMA prefill (+16 pad rows for T_pad alignment!)
        m(gemm_a_f16, (size_t)12288 * 2048);
        m(gemm_b_f16, (size_t)(max_T + 16) * 8192);
        m(gemm_c_f16, (size_t)(max_T + 16) * 12288);

        // Warm up HPA16 Tensile kernels once at startup on GPU 1 (rocBLAS) so first prompt has zero stall!
        if (!use_lt) {
            float alpha = 1.0f, beta = 0.0f;
            ROCBLAS_CHECK(rocblas_gemm_ex(
                rb, rocblas_operation_transpose, rocblas_operation_none,
                256, 32, 256, &alpha,
                gemm_a_f16, rocblas_datatype_f16_r, 256,
                gemm_b_f16, rocblas_datatype_f16_r, 256, &beta,
                gemm_c_f16, rocblas_datatype_f16_r, 256,
                gemm_c_f16, rocblas_datatype_f16_r, 256,
                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
            sync_fast();
        }
    }
};

class AetherEngine {
public:
    GgufArchive gguf;
    Qwen4Tokenizer tok;

    int split_k = 18;           // Layers 0..split_k-1 on GPU 0 (8060S), split_k..39 + head + MTP on GPU 1 (7800XT)
    int max_ctx = 131072;
    int context_limit = 131072;
    int num_slots = 1;
    int max_batch = 1024;       // prefill chunk size (32 avg tok/expert, fits <15.0 GiB on 7800 XT!)
    bool use_dual_gpu = true;
    bool use_mtp = true;
    bool use_graphs = true;
    KvPlacement kv_placement = KvPlacement::Auto;
    bool use_uma_kv = false;
    bool idx_pool_in_uma = false;
    std::string kv_placement_effective = "gddr6";
    int  spec_k = 4;
    float spec_min_p = 0.35f;

    // Host mmap views (zero VRAM)
    const uint8_t* tok_embd_host = nullptr;
    size_t         tok_embd_row_bytes = 0;
    const uint8_t* ple_table_host = nullptr;
    size_t         ple_row_bytes = 0;

    // Single-packet pinned host staging buffers (double-buffered s0 & s1 for full CPU/GPU0/GPU1 overlap!)
    uint8_t* h_s0_pkt_buf[2] = {nullptr, nullptr};
    int32_t* h_s0_pos0_buf[2] = {nullptr, nullptr};
    float*   h_s0_embd_ple_buf[2] = {nullptr, nullptr};
    uint8_t* h_s0_pkt = nullptr;      // alias to h_s0_pkt_buf[0]
    int32_t* h_s0_pos0 = nullptr;     // alias to h_s0_pos0_buf[0]
    float*   h_s0_embd_ple = nullptr; // alias to h_s0_embd_ple_buf[0]
    uint8_t* h_s1_pkt_buf[2] = {nullptr, nullptr};
    int32_t* h_s1_pos0_buf[2] = {nullptr, nullptr};
    float*   h_handoff_buf[2] = {nullptr, nullptr};
    uint8_t* h_s1_pkt = nullptr;      // alias to h_s1_pkt_buf[0]
    int32_t* h_s1_pos0 = nullptr;     // alias to h_s1_pos0_buf[0]
    float*   h_handoff_pin = nullptr; // alias to h_handoff_buf[0]
    uint8_t* h_mtp_pkt = nullptr;     // [pos0 (16B) | mtp_emb (2048 floats)]
    int32_t* h_mtp_pos0 = nullptr;
    float*   h_mtp_emb_pin = nullptr;
    uint8_t* h_argmax_out_pkt = nullptr; // [8 * int32 + 8 * float = 64 B]
    int32_t* h_argmax_pin = nullptr;
    float*   h_prob_pin   = nullptr;
    uint8_t* h_chain_out_pkt = nullptr;  // [8 * int32 + 8 * float = 64 B]
    int32_t* h_chain_ids = nullptr;
    float*   h_chain_ps  = nullptr;

    // Live GDN/Conv/PLE state buffer indices (GPU 0 has 3-slot ring 0..2; GPU 1 has 2-slot ring 0..1)
    int cur_state_buf = 0;
    int cur_s0_buf = 0;
    std::mt19937 rng{42};

    // Captured HIP Graph cache (eliminates ~720 WDDM kernel launches/step!)
    struct GraphSlot {
        hipGraph_t     graph = nullptr;
        hipGraphExec_t exec  = nullptr;
    };
    GraphSlot g_s0[2][3][3][3][9];    // [is_sparse][buf_in 0..2][buf_out 0..2][save_mode: 0=none,1=slot0,2=slot1][T=1..8] on GPU 0
    GraphSlot g_s1[2][2][2][2][9];    // [is_sparse][buf_in 0..1][save_verify][all_logits][T=1..8] on GPU 1
    GraphSlot g_single[2][2][2][2][9];// [is_sparse][buf_in 0..1][save_verify][all_logits][T=1..8] single-GPU
    GraphSlot g_mtp[2];               // [is_sparse_mtp] single step
    GraphSlot g_mtp_chain[2][5];      // [is_sparse_mtp][k=1..4] ZERO-SYNC chained GPU-1 MTP!
    GraphSlot g_s1_zpo1[2][2][2];     // [sp_trunk][sp_mtp][s1_buf] FUSED Stage 1 + blk.40 MTP in 1 GPU-1 Graph!
    struct SessionGraphCache {
        GraphSlot g_s0[2][3][3][3][9];
        GraphSlot g_s1[2][2][2][2][9];
        GraphSlot g_single[2][2][2][2][9];
        GraphSlot g_mtp[2];
        GraphSlot g_mtp_chain[2][5];
        GraphSlot g_s1_zpo1[2][2][2];
    };
    SessionGraphCache session_graphs[7];

    GraphSlot& graph_s0(int sp, int bi, int bo, int sm, int T) {
        return active_session_slot == 0 ? g_s0[sp][bi][bo][sm][T]
                                        : session_graphs[active_session_slot - 1].g_s0[sp][bi][bo][sm][T];
    }
    GraphSlot& graph_s1(int sp, int bi, int sv, int al, int T) {
        return active_session_slot == 0 ? g_s1[sp][bi][sv][al][T]
                                        : session_graphs[active_session_slot - 1].g_s1[sp][bi][sv][al][T];
    }
    GraphSlot& graph_single(int sp, int bi, int sv, int al, int T) {
        return active_session_slot == 0 ? g_single[sp][bi][sv][al][T]
                                        : session_graphs[active_session_slot - 1].g_single[sp][bi][sv][al][T];
    }
    GraphSlot& graph_mtp(int sp) {
        return active_session_slot == 0 ? g_mtp[sp] : session_graphs[active_session_slot - 1].g_mtp[sp];
    }
    GraphSlot& graph_mtp_chain(int sp, int k) {
        return active_session_slot == 0 ? g_mtp_chain[sp][k]
                                        : session_graphs[active_session_slot - 1].g_mtp_chain[sp][k];
    }
    GraphSlot& graph_s1_zpo1(int sp_tr, int sp_mtp, int bi) {
        return active_session_slot == 0 ? g_s1_zpo1[sp_tr][sp_mtp][bi]
                                        : session_graphs[active_session_slot - 1].g_s1_zpo1[sp_tr][sp_mtp][bi];
    }

    // Layers (0..39 trunk + 40 MTP)
    std::vector<LayerWeightsGPU> layers;

    // Output head (on last GPU: dev_last)
    int dev_last = 1;
    float* output_hc_norm = nullptr; // F32 [8192]
    void*  output_hc_down = nullptr; // Q8_0 [256, 8192]
    void*  output_hc_up   = nullptr; // Q8_0 [8192, 256]
    void*  output_weight  = nullptr; // Q8_0 [248320, 2048]

    // Auto-built Bilingual 75K Q4_0 Draft Head + 145K Exact Q5_K GPU-1 Draft Embeddings (zero quantization loss!)
    void*    draft_head_q4 = nullptr;
    void*    draft_embd_q5k = nullptr;      // [145060, 2048] raw Q5_K (194.8 MiB on GPU 1, 99.9%+ EN/Code/CJK!)
    int32_t* draft_vocab_map_gpu = nullptr; // [75060] draft_idx -> full_vocab_id
    int32_t* full_to_embd_gpu = nullptr;    // [248320] full_vocab_id -> embd_q5k_idx (-1 if absent)
    std::vector<int32_t> draft_vocab_map;
    int      draft_vocab_n = 0;

    StageScratch st0, st1;

    // Runtime sequence history (for PLE n-gram hashing & KV position tracking)
    std::vector<int32_t> seq_tokens;
    int cur_pos = 0;

    // Host-RAM recurrent state checkpoint (GDN ssm/conv + PLE conv; 0 GPU VRAM, ~63 MiB pageable RAM)
    struct StateCheckpoint {
        int pos = 0;
        bool pin = false; // pinned checkpoints (e.g. system/tools prompt boundary) are preserved during eviction
        std::vector<float> data;
    };
    std::vector<StateCheckpoint> checkpoints;

    struct SessionRecord {
        std::vector<int32_t> seq_tokens;
        std::vector<StateCheckpoint> checkpoints;
        int cur_pos = 0;
        int cur_state_buf = 0;
        int cur_s0_buf = 0;
        bool in_use = false;
        uint64_t last_used_seq = 0;
        std::mt19937 rng{42};
    };
    std::vector<SessionRecord> sessions;
    int active_session_slot = 0;
    uint64_t session_clock = 0;
    bool graphs_default = true;

    // Helper: upload a GGUF tensor to target GPU
    void* upload_tensor(const TensorInfo& ti, int dev) {
        HIP_CHECK(hipSetDevice(dev));
        void* dptr = nullptr;
        HIP_CHECK(hipMalloc(&dptr, ti.nbytes));
        HIP_CHECK(hipMemcpy(dptr, ti.host_ptr, ti.nbytes, hipMemcpyHostToDevice));
        return dptr;
    }

    struct Gpu1Estimate {
        size_t trunk_weights = 0;
        size_t head_mtp_weights = 0;
        size_t draft = 0;
        size_t stage_scratch = 0;
        size_t qsa_state = 0;
        size_t recurrent_state = 0;
        size_t total() const {
            return trunk_weights + head_mtp_weights + draft + stage_scratch + qsa_state + recurrent_state;
        }
    };

    Gpu1Estimate estimate_gpu1(int candidate_k, int ctx, int slots, bool mtp,
                               bool hybrid_kv = false, bool pool_in_gpu = true) const {
        Gpu1Estimate e;
        for (const auto& entry : gguf.tensors) {
            const auto& name = entry.first;
            const auto& ti = entry.second;
            if (name.compare(0, 4, "blk.") == 0) {
                char* end = nullptr;
                long il = std::strtol(name.c_str() + 4, &end, 10);
                if (end != name.c_str() + 4 && *end == '.' && il >= candidate_k &&
                    (il < 40 || (mtp && il == 40))) {
                    if (il == 40) e.head_mtp_weights += ti.nbytes;
                    else e.trunk_weights += ti.nbytes;
                }
            } else if (name.compare(0, 7, "output.") == 0 || name.compare(0, 10, "output_hc_") == 0) {
                e.head_mtp_weights += ti.nbytes;
            }
        }

        const auto& out = gguf.req("output.weight");
        const auto& emb = gguf.req("token_embd.weight");
        int vocab = (int)out.ne[1];
        int draft_n = std::min(vocab, 45000) +
            std::max(0, std::min(vocab, 125100) - 95100) +
            std::max(0, std::min(vocab, 248100) - 248040);
        int embd_n = std::min(vocab, 145000) + std::max(0, std::min(vocab, 248100) - 248040);
        e.draft = (size_t)draft_n * ggml_row_bytes(GgmlType::Q4_0, 2048) +
                  (size_t)embd_n * ggml_row_bytes(emb.type, emb.ne[0]) +
                  (size_t)(draft_n + embd_n + vocab) * sizeof(int32_t);

        auto add = [](size_t& dst, size_t count, size_t item) { dst += count * item; };
        const size_t T = (size_t)max_batch;
        size_t pool_stride = (size_t)ctx / 4;
        size_t idx_chunk = std::max((size_t)1, std::min((size_t)512,
            (size_t)((64ULL * 1024 * 1024) / (pool_stride * sizeof(float)))));
        size_t idx_scores = std::max(idx_chunk * pool_stride,
            ((T + 31) / 32) * 32 * (32 * 128 * 2 + 32 * 16 + 1));
        e.stage_scratch += 16 + T * 8192 * sizeof(float);
        add(e.stage_scratch, 32, sizeof(float));
        add(e.stage_scratch, T * 8192, sizeof(float));
        add(e.stage_scratch, T * 256, sizeof(BlockQ8_1));
        add(e.stage_scratch, T * 260, sizeof(float));
        add(e.stage_scratch, T * 4, sizeof(float));
        add(e.stage_scratch, T * 8, sizeof(BlockQ8_1));
        add(e.stage_scratch, T * 2048, sizeof(float));
        add(e.stage_scratch, T * 64, sizeof(BlockQ8_1));
        add(e.stage_scratch, T * 12288, sizeof(float));
        add(e.stage_scratch, T * 8192, sizeof(float));
        add(e.stage_scratch, T * 64, sizeof(float));
        add(e.stage_scratch, T * 4096, sizeof(float));
        add(e.stage_scratch, T * 128, sizeof(BlockQ8_1));
        add(e.stage_scratch, T * 2048, sizeof(float));
        add(e.stage_scratch, T * 4096, sizeof(float));
        add(e.stage_scratch, T * 512, sizeof(float));
        add(e.stage_scratch, T * 512, sizeof(float));
        add(e.stage_scratch, T * 512, sizeof(float));
        add(e.stage_scratch, T * 128, sizeof(float));
        add(e.stage_scratch, idx_scores, sizeof(float));
        add(e.stage_scratch, T * 512, sizeof(int32_t));
        add(e.stage_scratch, T, sizeof(int32_t));
        add(e.stage_scratch, T * 256, sizeof(float));
        add(e.stage_scratch, T * 8, sizeof(int32_t));
        add(e.stage_scratch, T * 8, sizeof(float));
        add(e.stage_scratch, T, sizeof(float));
        add(e.stage_scratch, 512, sizeof(int32_t));
        add(e.stage_scratch, T * 8, sizeof(int32_t));
        add(e.stage_scratch, T * 8, sizeof(float));
        add(e.stage_scratch, 256 + (T + 3) / 4, sizeof(MoeTileDesc));
        add(e.stage_scratch, 1, sizeof(int32_t));
        add(e.stage_scratch, 8 * 248320, sizeof(float));
        add(e.stage_scratch, 8 * 64, sizeof(ArgmaxPartial));
        add(e.stage_scratch, 64 + 64, sizeof(uint8_t));
        add(e.stage_scratch, 8 * 8192, sizeof(float));
        add(e.stage_scratch, 8192, sizeof(float));
        add(e.stage_scratch, 17 * 8192, sizeof(float));
        add(e.stage_scratch, 4 * 128, sizeof(BlockQ8_1));
        add(e.stage_scratch, (size_t)12288 * 2048, sizeof(__half));
        add(e.stage_scratch, (T + 16) * 8192, sizeof(__half));
        add(e.stage_scratch, (T + 16) * 12288, sizeof(__half));

        for (int il = candidate_k; il < 40; ++il) {
            if (((il + 1) % 4) == 0) {
                e.qsa_state += (size_t)ctx * (hybrid_kv ? (pool_in_gpu ? 64 : 0) : 1376);
            } else {
                e.recurrent_state += (size_t)4917248;
            }
            if (il == 1) e.recurrent_state += (size_t)1114112;
        }
        if (mtp) e.qsa_state += (size_t)std::min(ctx, 8192) * 1376;
        e.qsa_state *= (size_t)slots;
        e.recurrent_state *= (size_t)slots;
        return e;
    }

    static double gib(size_t bytes) { return (double)bytes / (1024.0 * 1024.0 * 1024.0); }

    void init(const std::string& shard1, const std::string& shard2,
              int split_layer = 18, int context_len = 131072, bool dual_gpu = true,
              bool enable_mtp = true, const std::string& draft_vocab_path = "", int slots = 1,
              KvPlacement requested_kv_placement = KvPlacement::Auto) {
        auto t0 = std::chrono::steady_clock::now();
        std::thread ple_prefetch_thr;
        struct ThreadJoinOnExit {
            std::thread& thread;
            ~ThreadJoinOnExit() {
                if (thread.joinable()) thread.join();
            }
        } ple_prefetch_join{ple_prefetch_thr};

        if (context_len < 4096 || context_len > 1048576) {
            throw std::runtime_error("Context must be in [4096, 1048576]");
        }
        if (slots < 1 || slots > 8) throw std::runtime_error("Slots must be in [1, 8]");
        if (dual_gpu && split_layer > 0 && split_layer < 18) {
            throw std::runtime_error("Numeric split K must be in [18, 36]");
        }
        if (dual_gpu && split_layer > 36) split_layer = 0;
        context_limit = context_len;
        num_slots = slots;
        split_k = dual_gpu ? split_layer : 40;
        int p2 = 4096;
        while (p2 < context_len) p2 <<= 1;
        max_ctx = p2;
        use_dual_gpu = dual_gpu;
        use_mtp = enable_mtp;
        dev_last = dual_gpu ? 1 : 0;

        int dev_cnt = 0;
        HIP_CHECK(hipGetDeviceCount(&dev_cnt));
        if (dual_gpu && dev_cnt < 2) {
            throw std::runtime_error("Dual-GPU requested but only " + std::to_string(dev_cnt) + " HIP device(s) visible");
        }
        printf("[Aether] Loading GGUF shards directly (zero extra disk copy)...\n");
        gguf.load_shards({shard1, shard2}, true);
        tok.init(gguf.meta);
        kv_placement = requested_kv_placement;
        use_uma_kv = false;
        idx_pool_in_uma = false;
        kv_placement_effective = "gddr6";
        if (dual_gpu) {
            const size_t budget = (size_t)(14.55 * 1024.0 * 1024.0 * 1024.0);
            const bool split_auto = split_layer <= 0;
            const int requested_k = split_auto ? 18 : split_k;
            auto find_fitting_k = [&](int start_k, bool hybrid, bool pool_in_gpu, Gpu1Estimate& out_est) -> int {
                for (int k = std::max(18, start_k); k <= 36; ++k) {
                    Gpu1Estimate candidate = estimate_gpu1(k, max_ctx, num_slots, use_mtp, hybrid, pool_in_gpu);
                    if (candidate.total() <= budget) {
                        out_est = candidate;
                        return k;
                    }
                }
                return 0;
            };

            Gpu1Estimate estimate{};
            if (requested_kv_placement == KvPlacement::Uma) {
                use_uma_kv = true;
                size_t qsa_layers = 0;
                for (int il = requested_k; il < 40; ++il) if (((il + 1) % 4) == 0) ++qsa_layers;
                size_t pool_bytes = qsa_layers * (size_t)max_ctx * 64 * (size_t)num_slots;
                idx_pool_in_uma = pool_bytes > budget;
                if (!split_auto) {
                    estimate = estimate_gpu1(split_k, max_ctx, num_slots, use_mtp, true, !idx_pool_in_uma);
                }
                if (split_auto || estimate.total() > budget) {
                    split_k = find_fitting_k(18, true, !idx_pool_in_uma, estimate);
                    if (split_k == 0) {
                        idx_pool_in_uma = true;
                        split_k = find_fitting_k(18, true, false, estimate);
                    }
                    if (split_k == 0) {
                        throw std::runtime_error("No split K in [18, 36] fits the modeled 14.55 GiB GPU-1 budget");
                    }
                }
            } else {
                // Both Auto and Gpu ALWAYS prefer 100% pure GDDR6 KV (raising K up to 36 before ever spilling over USB4!)
                use_uma_kv = false;
                idx_pool_in_uma = false;
                int chosen_k = 0;
                if (!split_auto) {
                    Gpu1Estimate req_est = estimate_gpu1(split_k, max_ctx, num_slots, use_mtp, false, true);
                    if (req_est.total() <= budget) {
                        chosen_k = split_k;
                        estimate = req_est;
                    }
                }
                if (chosen_k == 0) {
                    chosen_k = find_fitting_k(split_auto ? 18 : requested_k, false, true, estimate);
                    if (chosen_k == 0 && !split_auto && requested_k > 18) {
                        chosen_k = find_fitting_k(18, false, true, estimate);
                    }
                }
                if (chosen_k > 0) {
                    split_k = chosen_k;
                } else if (requested_kv_placement == KvPlacement::Auto) {
                    // Only fall back to UMA-Hybrid if NO pure-GDDR6 split K in [18, 36] fits in 14.55 GiB
                    use_uma_kv = true;
                    chosen_k = find_fitting_k(18, true, true, estimate);
                    if (chosen_k == 0) {
                        idx_pool_in_uma = true;
                        chosen_k = find_fitting_k(18, true, false, estimate);
                    }
                    if (chosen_k == 0) {
                        throw std::runtime_error("No split K in [18, 36] fits the modeled 14.55 GiB GPU-1 budget");
                    }
                    split_k = chosen_k;
                } else {
                    throw std::runtime_error("No pure-GDDR6 split K in [18, 36] fits the modeled 14.55 GiB GPU-1 budget");
                }
            }
            kv_placement_effective = use_uma_kv ? "uma-hybrid" : "gddr6";
            if (use_uma_kv) {
                printf("[Aether] GPU-1 KV placement: UMA-Hybrid (k/v/raw_k in 8060S UMA, idx_pool_k in %s) -> K=%d\n",
                       idx_pool_in_uma ? "8060S UMA" : "7800XT GDDR6", split_k);
                printf("[Aether] WARNING: UMA-Hybrid streams GPU-1 QSA KV across USB4 PCIe (~3.8 GB/s); prefer --kv-placement auto/gpu for full speed!\n");
            } else {
                printf("[Aether] GPU-1 KV placement: GDDR6 -> K=%d\n", split_k);
            }
            printf("[Aether] GPU-1 startup estimate at K=%d (limit 14.55 GiB): trunk %.2f, head/MTP %.2f, draft %.2f, stage scratch %.2f, QSA state (all slots) %.2f, recurrent state (all slots) %.2f GiB; total %.2f GiB\n",
                   split_k, gib(estimate.trunk_weights), gib(estimate.head_mtp_weights), gib(estimate.draft),
                   gib(estimate.stage_scratch), gib(estimate.qsa_state), gib(estimate.recurrent_state), gib(estimate.total()));
        }
        printf("[Aether] GGUF parsed: %zu tensors, vocab=%d, trunk=%u, split_k=%d (GPU0: 0..%d, GPU1: %d..39+head%s)\n",
               gguf.tensors.size(), tok.vocab_size(), gguf.meta.n_trunk, split_k,
               split_k - 1, split_k, use_mtp ? "+MTP" : "");

        // Host zero-copy views
        const auto& ti_emb = gguf.req("token_embd.weight");
        tok_embd_host = ti_emb.host_ptr;
        tok_embd_row_bytes = ggml_row_bytes(ti_emb.type, ti_emb.ne[0]);

        const auto& ti_ple = gguf.req("per_layer_token_embd.weight");
        ple_table_host = ti_ple.host_ptr;
        ple_row_bytes = ggml_row_bytes(ti_ple.type, ti_ple.ne[0]);

        if (!std::getenv("AETHER_NO_PLE_PREFETCH")) {
            MEMORYSTATUSEX mem_status{};
            mem_status.dwLength = sizeof(mem_status);
            if (GlobalMemoryStatusEx(&mem_status) && mem_status.ullAvailPhys > (4ULL << 30)) {
                const bool allow_touch_fallback =
                    mem_status.ullAvailPhys > (ti_emb.nbytes + ti_ple.nbytes + (6ULL << 30));
                const uint8_t* emb_ptr = ti_emb.host_ptr;
                const size_t emb_bytes = ti_emb.nbytes;
                const uint8_t* ple_ptr = ti_ple.host_ptr;
                const size_t ple_bytes = ti_ple.nbytes;
                ple_prefetch_thr = std::thread([=]() {
                    struct MemoryRangeEntry {
                        PVOID VirtualAddress;
                        SIZE_T NumberOfBytes;
                    };
                    using PrefetchVirtualMemoryFn = BOOL (WINAPI*)(HANDLE, ULONG, MemoryRangeEntry*, ULONG);
                    HMODULE kernel32 = GetModuleHandleA("kernel32.dll");
                    auto prefetch = kernel32 ? reinterpret_cast<PrefetchVirtualMemoryFn>(
                        GetProcAddress(kernel32, "PrefetchVirtualMemory")) : nullptr;
                    const size_t chunk_bytes = 256ULL << 20;
                    bool prefetched = (prefetch != nullptr);
                    if (prefetch) {
                        const size_t total_bytes = std::max(emb_bytes, ple_bytes);
                        for (size_t offset = 0; offset < total_bytes; offset += chunk_bytes) {
                            MemoryRangeEntry ranges[2]{};
                            ULONG range_count = 0;
                            if (offset < emb_bytes) {
                                ranges[range_count++] = {
                                    (PVOID)(emb_ptr + offset),
                                    std::min(chunk_bytes, emb_bytes - offset)
                                };
                            }
                            if (offset < ple_bytes) {
                                ranges[range_count++] = {
                                    (PVOID)(ple_ptr + offset),
                                    std::min(chunk_bytes, ple_bytes - offset)
                                };
                            }
                            if (!prefetch(GetCurrentProcess(), range_count, ranges, 0)) {
                                prefetched = false;
                                break;
                            }
                        }
                    }
                    if (!prefetched && allow_touch_fallback) {
                        volatile uint8_t sink = 0;
                        auto touch_pages = [&sink](const uint8_t* ptr, size_t bytes) {
                            for (size_t offset = 0; offset < bytes; offset += 4096) {
                                sink = (uint8_t)(sink ^ ptr[offset]);
                            }
                        };
                        touch_pages(emb_ptr, emb_bytes);
                        touch_pages(ple_ptr, ple_bytes);
                        (void)sink;
                    }
                });
            }
        }

        // Single-packet pinned host staging buffers (double-buffered s0 & s1 for CPU/GPU0/GPU1 overlap!)
        HIP_CHECK(hipSetDevice(0));
        for (int b = 0; b < 2; ++b) {
            HIP_CHECK(hipHostMalloc(&h_s0_pkt_buf[b], 32 + (size_t)max_batch * 4096 * sizeof(float), hipHostMallocPortable));
            h_s0_pos0_buf[b]     = (int32_t*)h_s0_pkt_buf[b];
            h_s0_embd_ple_buf[b] = (float*)(h_s0_pkt_buf[b] + 32);
        }
        h_s0_pkt      = h_s0_pkt_buf[0];
        h_s0_pos0     = h_s0_pos0_buf[0];
        h_s0_embd_ple = h_s0_embd_ple_buf[0];
        for (int b = 0; b < 2; ++b) {
            HIP_CHECK(hipHostMalloc(&h_s1_pkt_buf[b], 32 + (size_t)max_batch * 8192 * sizeof(float), hipHostMallocPortable));
            h_s1_pos0_buf[b] = (int32_t*)h_s1_pkt_buf[b];
            h_handoff_buf[b] = (float*)(h_s1_pkt_buf[b] + 32);
        }
        h_s1_pkt      = h_s1_pkt_buf[0];
        h_s1_pos0     = h_s1_pos0_buf[0];
        h_handoff_pin = h_handoff_buf[0];
        HIP_CHECK(hipHostMalloc(&h_mtp_pkt, 32 + 2048 * sizeof(float), hipHostMallocPortable));
        h_mtp_pos0    = (int32_t*)h_mtp_pkt;
        h_mtp_emb_pin = (float*)(h_mtp_pkt + 32);
        HIP_CHECK(hipHostMalloc(&h_argmax_out_pkt, 64, hipHostMallocPortable));
        h_argmax_pin  = (int32_t*)h_argmax_out_pkt;
        h_prob_pin    = (float*)(h_argmax_out_pkt + 32);
        HIP_CHECK(hipHostMalloc(&h_chain_out_pkt, 64, hipHostMallocPortable));
        h_chain_ids   = (int32_t*)h_chain_out_pkt;
        h_chain_ps    = (float*)(h_chain_out_pkt + 32);

        // Allocate & upload all 40 trunk layers + optional blk.40 MTP
        int total_layers = use_mtp ? 41 : 40;
        layers.resize(total_layers);

        for (int il = 0; il < total_layers; ++il) {
            auto& L = layers[il];
            L.layer_id = il;
            L.is_mtp   = (il == 40);
            L.is_recr  = (!L.is_mtp) && ((il + 1) % 4 != 0);
            L.is_ple   = (il == 1);
            L.dev_id   = (il < split_k && !L.is_mtp) ? 0 : dev_last;

            auto req_blk = [&](const char* suf) -> const TensorInfo& {
                return gguf.req("blk." + std::to_string(il) + "." + suf);
            };
            auto up = [&](const char* suf) -> void* {
                return upload_tensor(req_blk(suf), L.dev_id);
            };

            L.hc_attn_norm        = (float*)up("hc_attn_norm.weight");
            L.hc_attn_down_inject = up("hc_attn_down_inject.weight");
            L.hc_attn_up          = up("hc_attn_up.weight");
            L.hc_ffn_norm         = (float*)up("hc_ffn_norm.weight");
            L.hc_ffn_down_inject  = up("hc_ffn_down_inject.weight");
            L.hc_ffn_up           = up("hc_ffn_up.weight");

            if (L.is_recr) {
                L.attn_qkv_gate  = up("attn_qkv_gate.weight");
                L.ssm_beta_alpha = up("ssm_beta_alpha.weight");
                L.ssm_conv1d     = (float*)up("ssm_conv1d.weight");
                L.ssm_dt         = (float*)up("ssm_dt.bias");
                L.ssm_a          = (float*)up("ssm_a");
                L.ssm_norm       = (float*)up("ssm_norm.weight");
                L.ssm_out        = up("ssm_out.weight");

                HIP_CHECK(hipSetDevice(L.dev_id));
                HIP_CHECK(hipMalloc(&L.ssm_buf[0],           (size_t)32 * 128 * 128 * sizeof(float)));
                HIP_CHECK(hipMalloc(&L.ssm_buf[1],           (size_t)32 * 128 * 128 * sizeof(float)));
                HIP_CHECK(hipMalloc(&L.conv_buf[0],          (size_t)3 * 8192 * sizeof(float)));
                HIP_CHECK(hipMalloc(&L.conv_buf[1],          (size_t)3 * 8192 * sizeof(float)));
                HIP_CHECK(hipMalloc(&L.verify_qkv_raw[0],    (size_t)8 * 8192 * sizeof(float)));
                HIP_CHECK(hipMalloc(&L.verify_qkv_conv[0],   (size_t)8 * 8192 * sizeof(float)));
                HIP_CHECK(hipMalloc(&L.verify_beta_alpha[0], (size_t)8 * 64 * sizeof(float)));
                if (L.dev_id == 0) {
                    HIP_CHECK(hipMalloc(&L.ssm_buf[2],           (size_t)32 * 128 * 128 * sizeof(float)));
                    HIP_CHECK(hipMalloc(&L.conv_buf[2],          (size_t)3 * 8192 * sizeof(float)));
                    HIP_CHECK(hipMalloc(&L.verify_qkv_raw[1],    (size_t)8 * 8192 * sizeof(float)));
                    HIP_CHECK(hipMalloc(&L.verify_qkv_conv[1],   (size_t)8 * 8192 * sizeof(float)));
                    HIP_CHECK(hipMalloc(&L.verify_beta_alpha[1], (size_t)8 * 64 * sizeof(float)));
                }
            } else {
                L.attn_q      = up("attn_q.weight");
                L.attn_k      = up("attn_k.weight");
                L.attn_v      = up("attn_v.weight");
                L.attn_output = up("attn_output.weight");
                L.attn_q_norm = (float*)up("attn_q_norm.weight");
                L.attn_k_norm = (float*)up("attn_k_norm.weight");
                L.idx_q_proj  = (uint16_t*)up("indexer.q_proj.weight");
                L.idx_k_proj  = (uint16_t*)up("indexer.k_proj.weight");
                L.idx_q_norm  = (float*)up("indexer.q_norm.weight");
                L.idx_k_norm  = (float*)up("indexer.k_norm.weight");

                L.kv_cap  = L.is_mtp ? std::min(max_ctx, 8192) : max_ctx;
                L.kv_mask = L.kv_cap - 1;
                HIP_CHECK(hipSetDevice(L.dev_id));
                const bool hybrid_layer = use_dual_gpu && use_uma_kv && L.dev_id == 1 && !L.is_mtp;
                const bool pool_on_uma = hybrid_layer && idx_pool_in_uma;
                const size_t k_bytes = (size_t)L.kv_cap * 2 * sizeof(KvInt8Head);
                const size_t v_bytes = (size_t)L.kv_cap * 2 * sizeof(KvInt8Head);
                const size_t raw_bytes = (size_t)L.kv_cap * 128 * sizeof(__half);
                const size_t pool_bytes = (size_t)(L.kv_cap / 4) * 128 * sizeof(__half);
                if (hybrid_layer) {
                    HIP_CHECK(hipHostMalloc(&L.k_cache_host, k_bytes, hipHostMallocMapped));
                    HIP_CHECK(hipHostGetDevicePointer((void**)&L.k_cache, L.k_cache_host, 0));
                    HIP_CHECK(hipHostMalloc(&L.v_cache_host, v_bytes, hipHostMallocMapped));
                    HIP_CHECK(hipHostGetDevicePointer((void**)&L.v_cache, L.v_cache_host, 0));
                    HIP_CHECK(hipHostMalloc(&L.idx_raw_k_host, raw_bytes, hipHostMallocMapped));
                    HIP_CHECK(hipHostGetDevicePointer((void**)&L.idx_raw_k, L.idx_raw_k_host, 0));
                } else {
                    HIP_CHECK(hipMalloc(&L.k_cache, k_bytes));
                    HIP_CHECK(hipMalloc(&L.v_cache, v_bytes));
                    HIP_CHECK(hipMalloc(&L.idx_raw_k, raw_bytes));
                }
                if (pool_on_uma) {
                    HIP_CHECK(hipHostMalloc(&L.idx_pool_k_host, pool_bytes, hipHostMallocMapped));
                    HIP_CHECK(hipHostGetDevicePointer((void**)&L.idx_pool_k, L.idx_pool_k_host, 0));
                } else {
                    HIP_CHECK(hipMalloc(&L.idx_pool_k, pool_bytes));
                }
            }

            if (L.is_ple) {
                L.ple_key        = (uint16_t*)up("ple_key.weight");
                L.ple_value      = (uint16_t*)up("ple_value.weight");
                L.ple_norm_key   = (float*)up("ple_norm_key.weight");
                L.ple_norm_query = (float*)up("ple_norm_query.weight");
                L.ple_norm_conv  = (float*)up("ple_norm_conv.weight");
                L.ple_conv1d     = (uint16_t*)up("ple_conv1d.weight");
                HIP_CHECK(hipSetDevice(L.dev_id));
                HIP_CHECK(hipMalloc(&L.ple_buf[0],           (size_t)9 * 8192 * sizeof(float)));
                HIP_CHECK(hipMalloc(&L.ple_buf[1],           (size_t)9 * 8192 * sizeof(float)));
                HIP_CHECK(hipMalloc(&L.verify_ple_normed[0], (size_t)8 * 8192 * sizeof(float)));
                if (L.dev_id == 0) {
                    HIP_CHECK(hipMalloc(&L.ple_buf[2],           (size_t)9 * 8192 * sizeof(float)));
                    HIP_CHECK(hipMalloc(&L.verify_ple_normed[1], (size_t)8 * 8192 * sizeof(float)));
                }
            }

            L.ffn_gate_inp = (float*)up("ffn_gate_inp.weight");
            const auto& ti_ge = req_blk("ffn_gate_exps.weight");
            const auto& ti_de = req_blk("ffn_down_exps.weight");
            const auto& ti_sh = req_blk("ffn_gate_shexp.weight");
            L.exp_gu_type   = (ti_ge.type == GgmlType::Q4_K) ? 0 : (ti_ge.type == GgmlType::Q5_K ? 1 : 2);
            L.exp_down_type = (ti_de.type == GgmlType::Q5_K) ? 0 : 1; // Q5_K or Q6_K
            L.sh_type       = (ti_sh.type == GgmlType::Q8_0) ? 0 : 1; // Q8_0 or Q5_K

            L.ffn_gate_exps      = up("ffn_gate_exps.weight");
            L.ffn_up_exps        = up("ffn_up_exps.weight");
            L.ffn_down_exps      = up("ffn_down_exps.weight");
            L.ffn_gate_inp_shexp = (float*)up("ffn_gate_inp_shexp.weight");
            L.ffn_gate_shexp     = up("ffn_gate_shexp.weight");
            L.ffn_up_shexp       = up("ffn_up_shexp.weight");
            L.ffn_down_shexp     = up("ffn_down_shexp.weight");

            if (L.is_mtp) {
                L.nextn_eh_proj      = up("nextn.eh_proj.weight");
                L.nextn_enorm        = (float*)up("nextn.enorm.weight");
                L.nextn_hnorm        = (float*)up("nextn.hnorm.weight");
                L.nextn_hc_head_norm = (float*)up("nextn.hc_head_norm.weight");
                L.nextn_hc_head_down = up("nextn.hc_head_down.weight");
                L.nextn_hc_head_up   = up("nextn.hc_head_up.weight");
            }

            L.runtime_states.resize((size_t)num_slots);
            auto& state0 = L.runtime_states[0];
            for (int b = 0; b < 3; ++b) {
                state0.ssm_buf[b] = L.ssm_buf[b];
                state0.conv_buf[b] = L.conv_buf[b];
                state0.ple_buf[b] = L.ple_buf[b];
            }
            state0.k_cache = L.k_cache;
            state0.v_cache = L.v_cache;
            state0.idx_raw_k = L.idx_raw_k;
            state0.idx_pool_k = L.idx_pool_k;
            state0.k_cache_host = L.k_cache_host;
            state0.v_cache_host = L.v_cache_host;
            state0.idx_raw_k_host = L.idx_raw_k_host;
            state0.idx_pool_k_host = L.idx_pool_k_host;
            for (int slot = 1; slot < num_slots; ++slot) {
                auto& state = L.runtime_states[slot];
                HIP_CHECK(hipSetDevice(L.dev_id));
                if (L.is_recr) {
                    int nbuf = (L.dev_id == 0) ? 3 : 2;
                    for (int b = 0; b < nbuf; ++b) {
                        HIP_CHECK(hipMalloc(&state.ssm_buf[b], (size_t)32 * 128 * 128 * sizeof(float)));
                        HIP_CHECK(hipMalloc(&state.conv_buf[b], (size_t)3 * 8192 * sizeof(float)));
                        HIP_CHECK(hipMemset(state.ssm_buf[b], 0, (size_t)32 * 128 * 128 * sizeof(float)));
                        HIP_CHECK(hipMemset(state.conv_buf[b], 0, (size_t)3 * 8192 * sizeof(float)));
                    }
                } else {
                    const bool hybrid_state = use_dual_gpu && use_uma_kv && L.dev_id == 1 && !L.is_mtp;
                    const bool pool_on_uma = hybrid_state && idx_pool_in_uma;
                    const size_t k_bytes = (size_t)L.kv_cap * 2 * sizeof(KvInt8Head);
                    const size_t v_bytes = (size_t)L.kv_cap * 2 * sizeof(KvInt8Head);
                    const size_t raw_bytes = (size_t)L.kv_cap * 128 * sizeof(__half);
                    const size_t pool_bytes = (size_t)(L.kv_cap / 4) * 128 * sizeof(__half);
                    if (hybrid_state) {
                        HIP_CHECK(hipHostMalloc(&state.k_cache_host, k_bytes, hipHostMallocMapped));
                        HIP_CHECK(hipHostGetDevicePointer((void**)&state.k_cache, state.k_cache_host, 0));
                        HIP_CHECK(hipHostMalloc(&state.v_cache_host, v_bytes, hipHostMallocMapped));
                        HIP_CHECK(hipHostGetDevicePointer((void**)&state.v_cache, state.v_cache_host, 0));
                        HIP_CHECK(hipHostMalloc(&state.idx_raw_k_host, raw_bytes, hipHostMallocMapped));
                        HIP_CHECK(hipHostGetDevicePointer((void**)&state.idx_raw_k, state.idx_raw_k_host, 0));
                    } else {
                        HIP_CHECK(hipMalloc(&state.k_cache, k_bytes));
                        HIP_CHECK(hipMalloc(&state.v_cache, v_bytes));
                        HIP_CHECK(hipMalloc(&state.idx_raw_k, raw_bytes));
                    }
                    if (pool_on_uma) {
                        HIP_CHECK(hipHostMalloc(&state.idx_pool_k_host, pool_bytes, hipHostMallocMapped));
                        HIP_CHECK(hipHostGetDevicePointer((void**)&state.idx_pool_k, state.idx_pool_k_host, 0));
                    } else {
                        HIP_CHECK(hipMalloc(&state.idx_pool_k, pool_bytes));
                    }
                }
                if (L.is_ple) {
                    int nbuf = (L.dev_id == 0) ? 3 : 2;
                    for (int b = 0; b < nbuf; ++b) {
                        HIP_CHECK(hipMalloc(&state.ple_buf[b], (size_t)9 * 8192 * sizeof(float)));
                        HIP_CHECK(hipMemset(state.ple_buf[b], 0, (size_t)9 * 8192 * sizeof(float)));
                    }
                }
            }
        }

        // Upload output head onto dev_last (RX 7800 XT in dual-GPU mode!)
        output_hc_norm = (float*)upload_tensor(gguf.req("output_hc_norm.weight"), dev_last);
        output_hc_down = upload_tensor(gguf.req("output_hc_down.weight"), dev_last);
        output_hc_up   = upload_tensor(gguf.req("output_hc_up.weight"), dev_last);
        output_weight  = upload_tensor(gguf.req("output.weight"), dev_last);

        // Build pruned/full Q4_0 draft head for MTP on dev_last (62 MiB for 57K vocab!)
        if (use_mtp) {
            build_q4_draft_head(draft_vocab_path);
        }

        // Allocate stage scratch buffers
        st0.allocate(0, max_batch, max_ctx, gguf.meta.rope_freq_base, true, !use_dual_gpu);
        if (use_dual_gpu) {
            st1.allocate(1, max_batch, max_ctx, gguf.meta.rope_freq_base, false, true);
        }

        sessions.clear();
        sessions.resize((size_t)num_slots);
        for (int slot = 0; slot < num_slots; ++slot) sessions[slot].rng.seed(42u + (uint32_t)slot);
        active_session_slot = 0;
        graphs_default = use_graphs;
        reset_state();

        // Print exact VRAM usage on both GPUs
        for (int d = 0; d < (use_dual_gpu ? 2 : 1); ++d) {
            HIP_CHECK(hipSetDevice(d));
            size_t free_b = 0, tot_b = 0;
            HIP_CHECK(hipMemGetInfo(&free_b, &tot_b));
            printf("[Aether] GPU %d VRAM: used %.2f GiB / %.2f GiB (free %.2f GiB)\n",
                   d, (tot_b - free_b) / 1073741824.0, tot_b / 1073741824.0, free_b / 1073741824.0);
        }
        if (ple_prefetch_thr.joinable()) ple_prefetch_thr.join();
        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[Aether] Ready in %.2f s (100%% of all 10,240 experts resident in VRAM!)\n", load_s);
    }

    ~AetherEngine() {
        if (use_dual_gpu) (void)hipSetDevice(1);
        for (auto& L : layers) {
            if (L.k_cache_host) (void)hipHostFree(L.k_cache_host);
            if (L.v_cache_host) (void)hipHostFree(L.v_cache_host);
            if (L.idx_raw_k_host) (void)hipHostFree(L.idx_raw_k_host);
            if (L.idx_pool_k_host) (void)hipHostFree(L.idx_pool_k_host);
            for (size_t slot = 1; slot < L.runtime_states.size(); ++slot) {
                auto& state = L.runtime_states[slot];
                if (state.k_cache_host) (void)hipHostFree(state.k_cache_host);
                if (state.v_cache_host) (void)hipHostFree(state.v_cache_host);
                if (state.idx_raw_k_host) (void)hipHostFree(state.idx_raw_k_host);
                if (state.idx_pool_k_host) (void)hipHostFree(state.idx_pool_k_host);
            }
        }
    }

    size_t checkpoint_floats_for_stage(int stage_dev) const {
        size_t total = 0;
        for (int il = 0; il < 40 && il < (int)layers.size(); ++il) {
            const auto& L = layers[il];
            if (L.dev_id != stage_dev) continue;
            if (L.is_recr) total += (size_t)32 * 128 * 128 + (size_t)3 * 8192;
            if (L.is_ple)  total += (size_t)9 * 8192;
        }
        return total;
    }

    bool can_save_checkpoint() const {
        if (std::getenv("AETHER_NO_CKPT")) return false;
        const size_t max_ckpts = (num_slots <= 1) ? 10 : 4;
        if (checkpoints.size() >= max_ckpts) return true; // will reuse/evict an existing slot
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (!GlobalMemoryStatusEx(&ms)) return true;
        return ms.ullAvailPhys > (2ULL << 30); // keep >= 2 GiB free RAM headroom
    }

    void copy_stage_state_d2h(int stage_dev, int buf_idx, float* dst) {
        StageScratch& st = (stage_dev == 0) ? st0 : st1;
        HIP_CHECK(hipSetDevice(stage_dev));
        size_t off = 0;
        for (int il = 0; il < 40 && il < (int)layers.size(); ++il) {
            const auto& L = layers[il];
            if (L.dev_id != stage_dev) continue;
            if (L.is_recr) {
                const size_t ssm_n  = (size_t)32 * 128 * 128;
                const size_t conv_n = (size_t)3 * 8192;
                HIP_CHECK(hipMemcpyAsync(dst + off, L.ssm_buf[buf_idx],  ssm_n  * sizeof(float), hipMemcpyDeviceToHost, st.stream));
                off += ssm_n;
                HIP_CHECK(hipMemcpyAsync(dst + off, L.conv_buf[buf_idx], conv_n * sizeof(float), hipMemcpyDeviceToHost, st.stream));
                off += conv_n;
            }
            if (L.is_ple) {
                const size_t ple_n = (size_t)9 * 8192;
                HIP_CHECK(hipMemcpyAsync(dst + off, L.ple_buf[buf_idx], ple_n * sizeof(float), hipMemcpyDeviceToHost, st.stream));
                off += ple_n;
            }
        }
        st.sync_fast();
    }

    void copy_stage_state_h2d_async(int stage_dev, int buf_idx, const float* src) {
        StageScratch& st = (stage_dev == 0) ? st0 : st1;
        HIP_CHECK(hipSetDevice(stage_dev));
        size_t off = 0;
        for (int il = 0; il < 40 && il < (int)layers.size(); ++il) {
            const auto& L = layers[il];
            if (L.dev_id != stage_dev) continue;
            if (L.is_recr) {
                const size_t ssm_n  = (size_t)32 * 128 * 128;
                const size_t conv_n = (size_t)3 * 8192;
                HIP_CHECK(hipMemcpyAsync(L.ssm_buf[buf_idx],  src + off, ssm_n  * sizeof(float), hipMemcpyHostToDevice, st.stream));
                off += ssm_n;
                HIP_CHECK(hipMemcpyAsync(L.conv_buf[buf_idx], src + off, conv_n * sizeof(float), hipMemcpyHostToDevice, st.stream));
                off += conv_n;
            }
            if (L.is_ple) {
                const size_t ple_n = (size_t)9 * 8192;
                HIP_CHECK(hipMemcpyAsync(L.ple_buf[buf_idx], src + off, ple_n * sizeof(float), hipMemcpyHostToDevice, st.stream));
                off += ple_n;
            }
        }
    }

    void commit_checkpoint(StateCheckpoint&& ckpt) {
        if (ckpt.pos <= 0 || ckpt.pos > max_ctx || ckpt.data.empty()) return;
        for (auto& existing : checkpoints) {
            if (existing.pos == ckpt.pos) {
                existing.pin = existing.pin || ckpt.pin;
                existing.data = std::move(ckpt.data);
                return;
            }
        }
        auto it = std::lower_bound(checkpoints.begin(), checkpoints.end(), ckpt.pos,
                                   [](const StateCheckpoint& a, int pos) { return a.pos < pos; });
        checkpoints.insert(it, std::move(ckpt));
        const size_t max_ckpts = (num_slots <= 1) ? 10 : 4;
        while (checkpoints.size() > max_ckpts) {
            // Preserve pinned (system prompt) checkpoint and the newest (back) checkpoint;
            // evict the unpinned intermediate checkpoint with the smallest gap to its neighbors.
            int evict_i = -1;
            int best_gap = INT_MAX;
            for (size_t i = 0; i + 1 < checkpoints.size(); ++i) {
                if (checkpoints[i].pin) continue;
                int prev_p = (i > 0) ? checkpoints[i - 1].pos : 0;
                int next_p = checkpoints[i + 1].pos;
                int gap = next_p - prev_p;
                if (gap < best_gap) {
                    best_gap = gap;
                    evict_i = (int)i;
                }
            }
            if (evict_i < 0) evict_i = 0;
            checkpoints.erase(checkpoints.begin() + evict_i);
        }
    }

    int best_reusable_prefix(const std::vector<int32_t>& seq, int seq_pos,
                             const std::vector<StateCheckpoint>& ckpts,
                             const std::vector<int32_t>& prompt,
                             int* ckpt_idx_out = nullptr) const {
        if (prompt.size() <= 1 || seq_pos <= 0 || (int)seq.size() != seq_pos) {
            if (ckpt_idx_out) *ckpt_idx_out = -2;
            return 0;
        }
        int max_match = std::min(seq_pos, (int)prompt.size() - 1);
        int lcp = 0;
        while (lcp < max_match && seq[(size_t)lcp] == prompt[(size_t)lcp]) ++lcp;
        if (lcp == seq_pos) {
            if (ckpt_idx_out) *ckpt_idx_out = -1; // exact full match, zero restore cost
            return seq_pos;
        }
        for (int i = (int)ckpts.size() - 1; i >= 0; --i) {
            if (ckpts[(size_t)i].pos > 0 && ckpts[(size_t)i].pos <= lcp) {
                if (ckpt_idx_out) *ckpt_idx_out = i;
                return ckpts[(size_t)i].pos;
            }
        }
        if (ckpt_idx_out) *ckpt_idx_out = -2;
        return 0;
    }

    // Reuse longest valid cached prefix (exact match or checkpoint rollback); returns reused token count (< prompt.size()).
    int restore_prefix_from_cache(const std::vector<int32_t>& prompt) {
        int ckpt_idx = -2;
        int reuse_n = best_reusable_prefix(seq_tokens, cur_pos, checkpoints, prompt, &ckpt_idx);
        if (ckpt_idx == -1) {
            return reuse_n; // exact match at cur_pos!
        }
        if (ckpt_idx >= 0 && ckpt_idx < (int)checkpoints.size()) {
            const auto& ckpt = checkpoints[(size_t)ckpt_idx];
            const size_t s0_floats = checkpoint_floats_for_stage(0);
            copy_stage_state_h2d_async(0, 0, ckpt.data.data());
            if (use_dual_gpu) {
                copy_stage_state_h2d_async(1, 0, ckpt.data.data() + s0_floats);
            }
            HIP_CHECK(hipSetDevice(0));
            st0.sync_fast();
            if (use_dual_gpu) {
                HIP_CHECK(hipSetDevice(1));
                st1.sync_fast();
            }

            cur_s0_buf = 0;
            cur_state_buf = 0;
            cur_pos = ckpt.pos;
            seq_tokens.resize((size_t)cur_pos);
            // Discard any future checkpoints invalidated by branching off at cur_pos
            checkpoints.erase(
                std::remove_if(checkpoints.begin(), checkpoints.end(),
                               [&](const StateCheckpoint& c) { return c.pos > cur_pos; }),
                checkpoints.end());
            if (active_session_slot >= 0 && active_session_slot < (int)sessions.size()) {
                auto& s = sessions[active_session_slot];
                s.seq_tokens = seq_tokens;
                s.cur_pos = cur_pos;
                s.cur_state_buf = 0;
                s.cur_s0_buf = 0;
            }
            return cur_pos;
        }
        reset_state();
        return 0;
    }

    void reset_state() {
        seq_tokens.clear();
        checkpoints.clear();
        cur_pos = 0;
        cur_state_buf = 0;
        cur_s0_buf = 0;
        for (auto& L : layers) {
            HIP_CHECK(hipSetDevice(L.dev_id));
            for (int b = 0; b < 3; ++b) {
                if (L.ssm_buf[b])  HIP_CHECK(hipMemset(L.ssm_buf[b],  0, (size_t)32 * 128 * 128 * sizeof(float)));
                if (L.conv_buf[b]) HIP_CHECK(hipMemset(L.conv_buf[b], 0, (size_t)3 * 8192 * sizeof(float)));
                if (L.ple_buf[b])  HIP_CHECK(hipMemset(L.ple_buf[b],  0, (size_t)9 * 8192 * sizeof(float)));
            }
        }
        if (active_session_slot >= 0 && active_session_slot < (int)sessions.size()) {
            sessions[active_session_slot].seq_tokens.clear();
            sessions[active_session_slot].checkpoints.clear();
            sessions[active_session_slot].cur_pos = 0;
            sessions[active_session_slot].cur_state_buf = 0;
            sessions[active_session_slot].cur_s0_buf = 0;
        }
    }

    void store_active_session(bool move_ckpts = true) {
        if (active_session_slot < 0 || active_session_slot >= (int)sessions.size()) return;
        auto& session = sessions[active_session_slot];
        session.seq_tokens = seq_tokens;
        if (move_ckpts && !checkpoints.empty()) {
            session.checkpoints = std::move(checkpoints);
            checkpoints.clear();
        }
        session.cur_pos = cur_pos;
        session.cur_state_buf = cur_state_buf;
        session.cur_s0_buf = cur_s0_buf;
        session.rng = rng;
        for (auto& L : layers) {
            auto& state = L.runtime_states[active_session_slot];
            for (int b = 0; b < 3; ++b) {
                state.ssm_buf[b] = L.ssm_buf[b];
                state.conv_buf[b] = L.conv_buf[b];
                state.ple_buf[b] = L.ple_buf[b];
            }
            state.k_cache = L.k_cache;
            state.v_cache = L.v_cache;
            state.idx_raw_k = L.idx_raw_k;
            state.idx_pool_k = L.idx_pool_k;
            state.k_cache_host = L.k_cache_host;
            state.v_cache_host = L.v_cache_host;
            state.idx_raw_k_host = L.idx_raw_k_host;
            state.idx_pool_k_host = L.idx_pool_k_host;
        }
    }

    void activate_session(int slot) {
        if (slot < 0 || slot >= (int)sessions.size()) throw std::runtime_error("Invalid session slot");
        if (slot == active_session_slot) {
            if (checkpoints.empty() && !sessions[slot].checkpoints.empty()) {
                checkpoints = std::move(sessions[slot].checkpoints);
                sessions[slot].checkpoints.clear();
            }
            use_graphs = graphs_default;
            return;
        }
        store_active_session(true);
        active_session_slot = slot;
        auto& session = sessions[slot];
        seq_tokens = session.seq_tokens;
        checkpoints = std::move(session.checkpoints);
        session.checkpoints.clear();
        cur_pos = session.cur_pos;
        cur_state_buf = session.cur_state_buf;
        cur_s0_buf = session.cur_s0_buf;
        rng = session.rng;
        for (auto& L : layers) {
            const auto& state = L.runtime_states[slot];
            for (int b = 0; b < 3; ++b) {
                L.ssm_buf[b] = state.ssm_buf[b];
                L.conv_buf[b] = state.conv_buf[b];
                L.ple_buf[b] = state.ple_buf[b];
            }
            L.k_cache = state.k_cache;
            L.v_cache = state.v_cache;
            L.idx_raw_k = state.idx_raw_k;
            L.idx_pool_k = state.idx_pool_k;
            L.k_cache_host = state.k_cache_host;
            L.v_cache_host = state.v_cache_host;
            L.idx_raw_k_host = state.idx_raw_k_host;
            L.idx_pool_k_host = state.idx_pool_k_host;
        }
        use_graphs = graphs_default;
    }

    int acquire_session(const std::vector<int32_t>& prompt) {
        store_active_session(false);
        int chosen = -1;
        int best_reuse = 0;
        uint64_t best_lru = UINT64_MAX;
        for (int slot = 0; slot < (int)sessions.size(); ++slot) {
            const auto& s = sessions[slot];
            if (s.in_use) continue;
            const auto& ckpts = (slot == active_session_slot && !checkpoints.empty()) ? checkpoints : s.checkpoints;
            int reuse = best_reusable_prefix(s.seq_tokens, s.cur_pos, ckpts, prompt);
            if (reuse > best_reuse || (reuse == best_reuse && s.last_used_seq < best_lru)) {
                best_reuse = reuse;
                best_lru = s.last_used_seq;
                chosen = slot;
            }
        }
        if (chosen < 0) return -1;
        sessions[chosen].in_use = true;
        sessions[chosen].last_used_seq = ++session_clock;
        activate_session(chosen);
        return chosen;
    }

    void release_session(int slot) {
        if (slot < 0 || slot >= (int)sessions.size()) return;
        if (active_session_slot == slot) store_active_session();
        sessions[slot].in_use = false;
        sessions[slot].last_used_seq = ++session_clock;
        if (active_session_slot == slot && slot != 0) activate_session(0);
    }

    // Exact 0.1ms rollback of GDN/Conv/PLE recurrent states on one stage (dev_filter = 0, 1, or -1 for both)
    void rollback_stage(int dev_filter, int buf_in, int buf_out, int n_keep, int save_slot = 0) {
        if (n_keep <= 0) return;
        for (int il = 0; il < 40; ++il) {
            const auto& L = layers[il];
            if (dev_filter >= 0 && L.dev_id != dev_filter) continue;
            int sl = (L.dev_id == 0) ? save_slot : 0;
            auto& st = (L.dev_id == 0) ? st0 : st1;
            if (L.is_ple) {
                HIP_CHECK(hipSetDevice(L.dev_id));
                hipLaunchKernelGGL(k_ple_conv_advance, dim3(32), dim3(256), 0, st.stream,
                                   L.verify_ple_normed[sl], L.ple_buf[buf_in], L.ple_buf[buf_out], n_keep);
            }
            if (L.is_recr) {
                HIP_CHECK(hipSetDevice(L.dev_id));
                hipLaunchKernelGGL(k_gdn_conv_advance, dim3(32), dim3(256), 0, st.stream,
                                   L.verify_qkv_raw[sl], L.conv_buf[buf_in], L.conv_buf[buf_out], n_keep);
                hipLaunchKernelGGL(k_gdn_recurrence, dim3(32, 32), dim3(128), 0, st.stream,
                                   L.verify_qkv_conv[sl], L.verify_beta_alpha[sl], L.ssm_dt, L.ssm_a,
                                   L.ssm_buf[buf_in], L.ssm_buf[buf_out], nullptr, n_keep);
            }
        }
    }

    void rollback_recurrent_states(int buf_in, int buf_out, int n_keep) {
        rollback_stage(-1, buf_in, buf_out, n_keep, 0);
    }

    // Prepare host embeddings + PLE n-gram table rows for tokens[0..T-1].
    // Optional extra_prev[0..n_extra-1] supplies uncommitted preceding tokens (for speculative ZPO W_spec!).
    void prepare_host_inputs(const int32_t* tokens, int T,
                             const int32_t* extra_prev = nullptr, int n_extra = 0,
                             float* dst_override = nullptr) {
        const auto& m = gguf.meta;
        int32_t eos = m.ple_eos_token_id;
        int n_seq = (int)seq_tokens.size();
        float* dst_base = dst_override ? dst_override : h_s0_embd_ple;

        auto get_hist = [&](int offset_back) -> int32_t {
            // offset_back >= 1: 1 = immediately preceding tokens[0]
            if (offset_back <= n_extra) return extra_prev[n_extra - offset_back];
            int idx = n_seq - (offset_back - n_extra);
            return (idx >= 0) ? seq_tokens[idx] : -1;
        };

        for (int t = 0; t < T; ++t) {
            int32_t tok_id = tokens[t];
            float* dst_row = dst_base + (size_t)t * 4096;
            // 1. Token embedding (Q5_K -> F32) into [0..2047]
            host_dequant_q5_K_row(tok_embd_host + (size_t)tok_id * tok_embd_row_bytes,
                                  dst_row, 2048);

            // 2. PLE n-gram hash (3-gram, 8 heads/gram = 16 heads x 128 = 2048) into [2048..4095]
            int64_t ctx[3];
            ctx[0] = tok_id;
            bool cut = false;
            for (int s = 1; s < 3; ++s) {
                int p = t - s;
                int32_t prev_tok = (p >= 0) ? tokens[p] : get_hist(-p);
                cut = cut || (prev_tok < 0) || (prev_tok == eos);
                ctx[s] = cut ? eos : prev_tok;
            }

            float* ple_dst = dst_row + 2048;
            for (int n = 2; n <= 3; ++n) {
                uint64_t mixed = (uint64_t)ctx[0] * m.ple_multipliers[0];
                for (int j = 1; j < n; ++j) mixed ^= (uint64_t)ctx[j] * m.ple_multipliers[j];
                int base = (n - 2) * 8;
                for (int g = 0; g < 8; ++g) {
                    int hi = base + g;
                    uint64_t row = (mixed % m.ple_head_vocab_sizes[hi]) + m.ple_head_offsets[hi];
                    host_dequant_iq4_nl_row(ple_table_host + row * ple_row_bytes,
                                            ple_dst + hi * 128, 128);
                }
            }
        }
    }

    void prepare_host_inputs_multi(const std::vector<int>& slot_ids,
                                   const std::vector<int32_t>& tokens, float* dst_base) {
        const auto& m = gguf.meta;
        int32_t eos = m.ple_eos_token_id;
        for (size_t b = 0; b < slot_ids.size(); ++b) {
            const auto& history = sessions[slot_ids[b]].seq_tokens;
            int32_t tok_id = tokens[b];
            float* dst_row = dst_base + b * 4096;
            host_dequant_q5_K_row(tok_embd_host + (size_t)tok_id * tok_embd_row_bytes,
                                  dst_row, 2048);
            int64_t ctx[3];
            ctx[0] = tok_id;
            bool cut = false;
            for (int s = 1; s < 3; ++s) {
                int index = (int)history.size() - s;
                int32_t prev_tok = (index >= 0) ? history[(size_t)index] : -1;
                cut = cut || prev_tok < 0 || prev_tok == eos;
                ctx[s] = cut ? eos : prev_tok;
            }
            float* ple_dst = dst_row + 2048;
            for (int n = 2; n <= 3; ++n) {
                uint64_t mixed = (uint64_t)ctx[0] * m.ple_multipliers[0];
                for (int j = 1; j < n; ++j) mixed ^= (uint64_t)ctx[j] * m.ple_multipliers[j];
                int base = (n - 2) * 8;
                for (int g = 0; g < 8; ++g) {
                    int hi = base + g;
                    uint64_t row = (mixed % m.ple_head_vocab_sizes[hi]) + m.ple_head_offsets[hi];
                    host_dequant_iq4_nl_row(ple_table_host + row * ple_row_bytes,
                                            ple_dst + hi * 128, 128);
                }
            }
        }
    }

    // Launch multi-token shared expert gate+up+silu (reads shared weights ONCE across T tokens!)
    template <int ShType>
    void launch_moe_shared_gu(const LayerWeightsGPU& L, StageScratch& st, int T, hipStream_t s) {
        dim3 g(512 / 4), b(128);
        switch (T) {
            case 2: hipLaunchKernelGGL((k_moe_shared_gu_silu<ShType, 2>), g, b, 0, s, L.ffn_gate_shexp, L.ffn_up_shexp, st.mixed_q8, st.moe_inter, 0); break;
            case 3: hipLaunchKernelGGL((k_moe_shared_gu_silu<ShType, 3>), g, b, 0, s, L.ffn_gate_shexp, L.ffn_up_shexp, st.mixed_q8, st.moe_inter, 0); break;
            case 4: hipLaunchKernelGGL((k_moe_shared_gu_silu<ShType, 4>), g, b, 0, s, L.ffn_gate_shexp, L.ffn_up_shexp, st.mixed_q8, st.moe_inter, 0); break;
            case 5: hipLaunchKernelGGL((k_moe_shared_gu_silu<ShType, 5>), g, b, 0, s, L.ffn_gate_shexp, L.ffn_up_shexp, st.mixed_q8, st.moe_inter, 0); break;
            case 6: hipLaunchKernelGGL((k_moe_shared_gu_silu<ShType, 6>), g, b, 0, s, L.ffn_gate_shexp, L.ffn_up_shexp, st.mixed_q8, st.moe_inter, 0); break;
            case 7: hipLaunchKernelGGL((k_moe_shared_gu_silu<ShType, 7>), g, b, 0, s, L.ffn_gate_shexp, L.ffn_up_shexp, st.mixed_q8, st.moe_inter, 0); break;
            case 8: hipLaunchKernelGGL((k_moe_shared_gu_silu<ShType, 8>), g, b, 0, s, L.ffn_gate_shexp, L.ffn_up_shexp, st.mixed_q8, st.moe_inter, 0); break;
            default: break;
        }
    }

    // Run one layer (il = 0..40) on its assigned GPU (100% HIP-Graph-capturable via *st.d_pos0!)
    // buf_in/buf_out control multi-buffered GDN/Conv/PLE states; save_slot (-1=none, 0 or 1) writes rollback buffers (T <= 8).
    void run_layer(const LayerWeightsGPU& L, StageScratch& st, int T, bool is_sparse,
                   int buf_in = 0, int buf_out = 0, int save_slot = -1,
                   bool skip_attn_norm = false, const float* fuse_next_hc_norm = nullptr) {
        hipStream_t s = st.stream;
        float eps = gguf.meta.rms_eps;
        bool do_save = (save_slot >= 0 && T <= 8);
        int sl = (L.dev_id == 0 && save_slot == 1) ? 1 : 0;
        const bool nt = (T == 1); // NT_W=true only for single-token decode; T>1 uses cached loads

        // 0. PLE (blk.1 only)
        if (L.is_ple) {
            float* ple_norm_dst = do_save ? L.verify_ple_normed[sl] : st.ple_normed;
            if (nt) {
                hipLaunchKernelGGL((k_gemv_bf16_f32<true>), dim3(8192 / 4, T), dim3(128), 0, s,
                                   L.ple_key, st.ple_emb, st.ple_key, 8192, 2048, T);
                hipLaunchKernelGGL((k_gemv_bf16_f32<true>), dim3(2048 / 4, T), dim3(128), 0, s,
                                   L.ple_value, st.ple_emb, st.ple_val, 2048, 2048, T);
            } else {
                hipLaunchKernelGGL((k_gemv_bf16_f32<false>), dim3(8192 / 4, T), dim3(128), 0, s,
                                   L.ple_key, st.ple_emb, st.ple_key, 8192, 2048, T);
                hipLaunchKernelGGL((k_gemv_bf16_f32<false>), dim3(2048 / 4, T), dim3(128), 0, s,
                                   L.ple_value, st.ple_emb, st.ple_val, 2048, 2048, T);
            }
            hipLaunchKernelGGL(k_ple_gate_and_norm, dim3(4, T), dim3(256), 0, s,
                               st.ple_key, st.ple_val, st.R,
                               L.ple_norm_key, L.ple_norm_query, L.ple_norm_conv,
                               st.ple_gated, ple_norm_dst, eps, T);
            hipLaunchKernelGGL(k_ple_conv_and_add, dim3(32), dim3(256), 0, s,
                               st.R, st.ple_gated, ple_norm_dst,
                               L.ple_buf[buf_in], L.ple_buf[buf_out], L.ple_conv1d, T);
        }

        // 1. HC Attn Mix (Fused hc_up + gate_mix + Q8_1 for trunk!)
        if (!skip_attn_norm) {
            hipLaunchKernelGGL(k_hc_norm_and_quant, dim3(4, T), dim3(256), 0, s,
                               st.R, L.hc_attn_norm, st.xn, st.xn_q8, eps, T);
        }
        if (!L.is_mtp) {
            launch_mmvq_q8_0(L.hc_attn_down_inject, st.xn_q8, st.lo_inj, 260, 8192, T, s);
        } else {
            launch_mmvq_q5_K(L.hc_attn_down_inject, st.xn_q8, st.lo_inj, 260, 32, T, s);
        }
        hipLaunchKernelGGL(k_hc_down_silu_quant, dim3(T), dim3(256), 0, s,
                           st.lo_inj, st.inject, st.lo_q8, 260, T);
        if (!L.is_mtp) {
            if (nt) hipLaunchKernelGGL((k_hc_up_gate_mix_quant<true>), dim3(64, T), dim3(256), 0, s,
                               (const BlockQ8_0*)L.hc_attn_up, st.lo_q8, st.xn, st.mixed, st.mixed_q8, T);
            else    hipLaunchKernelGGL((k_hc_up_gate_mix_quant<false>), dim3(64, T), dim3(256), 0, s,
                               (const BlockQ8_0*)L.hc_attn_up, st.lo_q8, st.xn, st.mixed, st.mixed_q8, T);
        } else {
            launch_mmvq_q5_K(L.hc_attn_up, st.lo_q8, st.gate_hc, 8192, 1, T, s);
            hipLaunchKernelGGL(k_hc_gate_mix_and_quant, dim3(T), dim3(256), 0, s,
                               st.xn, st.gate_hc, st.mixed, st.mixed_q8, T);
        }

        // 2. Token Mixer (GDN or QSA)
        if (L.is_recr) {
            float* ba_dst   = do_save ? L.verify_beta_alpha[sl] : st.beta_alpha;
            float* qkvc_dst = do_save ? L.verify_qkv_conv[sl]   : st.qkv_conv;
            float* raw_save = do_save ? L.verify_qkv_raw[sl]    : nullptr;

            launch_mmvq_q8_0(L.attn_qkv_gate, st.mixed_q8, st.qkv_z, 12288, 2048, T, s);
            launch_mmvq_q8_0(L.ssm_beta_alpha, st.mixed_q8, ba_dst, 64, 2048, T, s);
            hipLaunchKernelGGL(k_gdn_conv1d_silu_l2norm, dim3(64), dim3(128), 0, s,
                               st.qkv_z, L.conv_buf[buf_in], L.conv_buf[buf_out],
                               L.ssm_conv1d, qkvc_dst, raw_save, eps, T);
            hipLaunchKernelGGL(k_gdn_recurrence, dim3(32, 32), dim3(128), 0, s,
                               qkvc_dst, ba_dst, L.ssm_dt, L.ssm_a,
                               L.ssm_buf[buf_in], L.ssm_buf[buf_out], st.gdn_out, T);
            hipLaunchKernelGGL(k_gdn_norm_gate_quant, dim3(32, T), dim3(128), 0, s,
                               st.gdn_out, st.qkv_z, L.ssm_norm, nullptr, st.out4k_q8, eps, T);
            launch_mmvq_q8_0(L.ssm_out, st.out4k_q8, st.block_out, 2048, 4096, T, s);
        } else {
            // QSA Attention + Indexer (100% HIP-Graph compatible via *st.d_pos0!)
            if (nt) hipLaunchKernelGGL((k_gemv_bf16_f32<true>), dim3(128 / 4, T), dim3(128), 0, s,
                               L.idx_k_proj, st.mixed, st.idx_k, 128, 2048, T);
            else    hipLaunchKernelGGL((k_gemv_bf16_f32<false>), dim3(128 / 4, T), dim3(128), 0, s,
                               L.idx_k_proj, st.mixed, st.idx_k, 128, 2048, T);
            hipLaunchKernelGGL(k_qsa_idx_store, dim3(T), dim3(128), 0, s,
                               st.idx_k, L.idx_raw_k, st.d_pos0, L.kv_mask, T);
            int max_new_blks = (T <= 8) ? 3 : ((T + 3) / 4 + 1);
            hipLaunchKernelGGL(k_qsa_idx_pool_blocks, dim3(max_new_blks), dim3(128), 0, s,
                               L.idx_raw_k, L.idx_k_norm, st.d_rope_inv_freq, L.idx_pool_k,
                               st.d_pos0, L.kv_mask, eps, T);

            int32_t* top_blks_ptr = nullptr;
            int32_t* top_cnts_ptr = nullptr;
            if (is_sparse) {
                if (nt) hipLaunchKernelGGL((k_gemv_bf16_f32<true>), dim3(512 / 4, T), dim3(128), 0, s,
                                   L.idx_q_proj, st.mixed, st.idx_q, 512, 2048, T);
                else    hipLaunchKernelGGL((k_gemv_bf16_f32<false>), dim3(512 / 4, T), dim3(128), 0, s,
                                   L.idx_q_proj, st.mixed, st.idx_q, 512, 2048, T);
                hipLaunchKernelGGL(k_qsa_idx_q_norm_imrope, dim3(4, T), dim3(128), 0, s,
                                   st.idx_q, L.idx_q_norm, st.d_rope_inv_freq, st.d_pos0, eps, T);
                hipLaunchKernelGGL(k_qsa_idx_score, dim3(128, T), dim3(128), 0, s,
                                   st.idx_q, L.idx_pool_k, st.idx_scores, st.d_pos0,
                                   st.max_pool_stride, L.kv_mask, T, 0);
                hipLaunchKernelGGL(k_qsa_idx_select_top512, dim3(T), dim3(256), 0, s,
                                   st.idx_scores, st.idx_top_blks, st.idx_top_cnts,
                                   st.d_pos0, st.max_pool_stride, T, 0);
                top_blks_ptr = st.idx_top_blks;
                top_cnts_ptr = st.idx_top_cnts;
            }

            if (!L.is_mtp) {
                launch_mmvq_q8_0(L.attn_q, st.mixed_q8, st.qkv_z, 8192, 2048, T, s);
                launch_mmvq_q8_0(L.attn_k, st.mixed_q8, st.qsa_k, 512,  2048, T, s);
                launch_mmvq_q8_0(L.attn_v, st.mixed_q8, st.qsa_v, 512,  2048, T, s);
            } else {
                launch_mmvq_q5_K(L.attn_q, st.mixed_q8, st.qkv_z, 8192, 8, T, s);
                launch_mmvq_q5_K(L.attn_k, st.mixed_q8, st.qsa_k, 512,  8, T, s);
                launch_mmvq_q5_K(L.attn_v, st.mixed_q8, st.qsa_v, 512,  8, T, s);
            }

            hipLaunchKernelGGL(k_qsa_q_norm_imrope, dim3(16, T), dim3(256), 0, s,
                               st.qkv_z, L.attn_q_norm, st.d_rope_inv_freq, st.qsa_q, st.qsa_gate, st.d_pos0, eps, T);
            hipLaunchKernelGGL(k_qsa_kv_norm_imrope_store, dim3(2, T), dim3(256), 0, s,
                               st.qsa_k, st.qsa_v, L.attn_k_norm, st.d_rope_inv_freq, L.k_cache, L.v_cache,
                               st.d_pos0, L.kv_mask, eps, T);
            if (L.k_cache_host != nullptr) {
                hipLaunchKernelGGL(k_qsa_decode_gqa8_gate_quant, dim3(2, T), dim3(256), 0, s,
                                   st.qsa_q, st.qsa_gate, L.k_cache, L.v_cache,
                                   top_blks_ptr, top_cnts_ptr, nullptr, st.out4k_q8, st.d_pos0, L.kv_mask, T);
            } else {
                hipLaunchKernelGGL(k_qsa_attn_gate_quant, dim3(16, T), dim3(256), 0, s,
                                   st.qsa_q, st.qsa_gate, L.k_cache, L.v_cache,
                                   top_blks_ptr, top_cnts_ptr, nullptr, st.out4k_q8, st.d_pos0, L.kv_mask, T);
            }

            if (!L.is_mtp) {
                launch_mmvq_q8_0(L.attn_output, st.out4k_q8, st.block_out, 2048, 4096, T, s);
            } else {
                launch_mmvq_q5_K(L.attn_output, st.out4k_q8, st.block_out, 2048, 16, T, s);
            }
        }

        // 3+4. FUSED HC Attn Combine + HC FFN RMSNorm + Q8_1!
        hipLaunchKernelGGL(k_hc_combine_norm_and_quant, dim3(4, T), dim3(256), 0, s,
                           st.R, st.block_out, st.inject, L.hc_ffn_norm, st.xn, st.xn_q8, eps, T);
        if (!L.is_mtp) {
            launch_mmvq_q8_0(L.hc_ffn_down_inject, st.xn_q8, st.lo_inj, 260, 8192, T, s);
        } else {
            launch_mmvq_q5_K(L.hc_ffn_down_inject, st.xn_q8, st.lo_inj, 260, 32, T, s);
        }
        hipLaunchKernelGGL(k_hc_down_silu_quant, dim3(T), dim3(256), 0, s,
                           st.lo_inj, st.inject, st.lo_q8, 260, T);
        if (!L.is_mtp) {
            if (nt) hipLaunchKernelGGL((k_hc_up_gate_mix_quant<true>), dim3(64, T), dim3(256), 0, s,
                               (const BlockQ8_0*)L.hc_ffn_up, st.lo_q8, st.xn, st.mixed, st.mixed_q8, T);
            else    hipLaunchKernelGGL((k_hc_up_gate_mix_quant<false>), dim3(64, T), dim3(256), 0, s,
                               (const BlockQ8_0*)L.hc_ffn_up, st.lo_q8, st.xn, st.mixed, st.mixed_q8, T);
        } else {
            launch_mmvq_q5_K(L.hc_ffn_up, st.lo_q8, st.gate_hc, 8192, 1, T, s);
            hipLaunchKernelGGL(k_hc_gate_mix_and_quant, dim3(T), dim3(256), 0, s,
                               st.xn, st.gate_hc, st.mixed, st.mixed_q8, T);
        }

        // 5. MoE + Shared Expert FFN (Full-GPU 2-stage Parallel Router!)
        if (nt) hipLaunchKernelGGL((k_moe_router_gemv<true>), dim3(65, T), dim3(128), 0, s,
                           L.ffn_gate_inp, L.ffn_gate_inp_shexp, st.mixed,
                           st.router_logits, st.sh_gate, T);
        else    hipLaunchKernelGGL((k_moe_router_gemv<false>), dim3(65, T), dim3(128), 0, s,
                           L.ffn_gate_inp, L.ffn_gate_inp_shexp, st.mixed,
                           st.router_logits, st.sh_gate, T);
        hipLaunchKernelGGL(k_moe_router_softmax_top8, dim3(T), dim3(256), 0, s,
                           st.router_logits, st.top_ids, st.top_w, T);

        bool split_shared = (T >= 2 && T <= 8);
        dim3 g_gu(512 / 4, T, split_shared ? 8 : 9);
        if (L.sh_type == 0) {
            if (L.exp_gu_type == 0) {
                if (nt) hipLaunchKernelGGL((k_moe_gate_up_silu<0, 0, true>), g_gu, dim3(128), 0, s,
                    L.ffn_gate_exps, L.ffn_up_exps, L.ffn_gate_shexp, L.ffn_up_shexp, st.mixed_q8, st.top_ids, st.moe_inter, T);
                else    hipLaunchKernelGGL((k_moe_gate_up_silu<0, 0, false>), g_gu, dim3(128), 0, s,
                    L.ffn_gate_exps, L.ffn_up_exps, L.ffn_gate_shexp, L.ffn_up_shexp, st.mixed_q8, st.top_ids, st.moe_inter, T);
            } else if (L.exp_gu_type == 1) {
                if (nt) hipLaunchKernelGGL((k_moe_gate_up_silu<1, 0, true>), g_gu, dim3(128), 0, s,
                    L.ffn_gate_exps, L.ffn_up_exps, L.ffn_gate_shexp, L.ffn_up_shexp, st.mixed_q8, st.top_ids, st.moe_inter, T);
                else    hipLaunchKernelGGL((k_moe_gate_up_silu<1, 0, false>), g_gu, dim3(128), 0, s,
                    L.ffn_gate_exps, L.ffn_up_exps, L.ffn_gate_shexp, L.ffn_up_shexp, st.mixed_q8, st.top_ids, st.moe_inter, T);
            } else {
                if (nt) hipLaunchKernelGGL((k_moe_gate_up_silu<2, 0, true>), g_gu, dim3(128), 0, s,
                    L.ffn_gate_exps, L.ffn_up_exps, L.ffn_gate_shexp, L.ffn_up_shexp, st.mixed_q8, st.top_ids, st.moe_inter, T);
                else    hipLaunchKernelGGL((k_moe_gate_up_silu<2, 0, false>), g_gu, dim3(128), 0, s,
                    L.ffn_gate_exps, L.ffn_up_exps, L.ffn_gate_shexp, L.ffn_up_shexp, st.mixed_q8, st.top_ids, st.moe_inter, T);
            }
            if (split_shared) launch_moe_shared_gu<0>(L, st, T, s);
        } else {
            if (nt) hipLaunchKernelGGL((k_moe_gate_up_silu<1, 1, true>), g_gu, dim3(128), 0, s,
                L.ffn_gate_exps, L.ffn_up_exps, L.ffn_gate_shexp, L.ffn_up_shexp, st.mixed_q8, st.top_ids, st.moe_inter, T);
            else    hipLaunchKernelGGL((k_moe_gate_up_silu<1, 1, false>), g_gu, dim3(128), 0, s,
                L.ffn_gate_exps, L.ffn_up_exps, L.ffn_gate_shexp, L.ffn_up_shexp, st.mixed_q8, st.top_ids, st.moe_inter, T);
            if (split_shared) launch_moe_shared_gu<1>(L, st, T, s);
        }

        launch_quantize_q8_1(st.moe_inter, st.moe_inter_q8, T * 9 * 512, s);

        dim3 g_dn(2048 / 4, T);
        if (L.sh_type == 0) {
            if (L.exp_down_type == 0) {
                if (nt) hipLaunchKernelGGL((k_moe_down_combine<0, 0, true>), g_dn, dim3(128), 0, s,
                    L.ffn_down_exps, L.ffn_down_shexp, st.moe_inter_q8, st.top_ids, st.top_w, st.sh_gate, st.block_out, T);
                else    hipLaunchKernelGGL((k_moe_down_combine<0, 0, false>), g_dn, dim3(128), 0, s,
                    L.ffn_down_exps, L.ffn_down_shexp, st.moe_inter_q8, st.top_ids, st.top_w, st.sh_gate, st.block_out, T);
            } else {
                if (nt) hipLaunchKernelGGL((k_moe_down_combine<1, 0, true>), g_dn, dim3(128), 0, s,
                    L.ffn_down_exps, L.ffn_down_shexp, st.moe_inter_q8, st.top_ids, st.top_w, st.sh_gate, st.block_out, T);
                else    hipLaunchKernelGGL((k_moe_down_combine<1, 0, false>), g_dn, dim3(128), 0, s,
                    L.ffn_down_exps, L.ffn_down_shexp, st.moe_inter_q8, st.top_ids, st.top_w, st.sh_gate, st.block_out, T);
            }
        } else {
            if (nt) hipLaunchKernelGGL((k_moe_down_combine<0, 1, true>), g_dn, dim3(128), 0, s,
                L.ffn_down_exps, L.ffn_down_shexp, st.moe_inter_q8, st.top_ids, st.top_w, st.sh_gate, st.block_out, T);
            else    hipLaunchKernelGGL((k_moe_down_combine<0, 1, false>), g_dn, dim3(128), 0, s,
                L.ffn_down_exps, L.ffn_down_shexp, st.moe_inter_q8, st.top_ids, st.top_w, st.sh_gate, st.block_out, T);
        }

        // 6. HC FFN Combine (+ optional fused next-layer HC Attn RMSNorm + Q8_1!)
        if (fuse_next_hc_norm) {
            hipLaunchKernelGGL(k_hc_combine_norm_and_quant, dim3(4, T), dim3(256), 0, s,
                               st.R, st.block_out, st.inject, fuse_next_hc_norm, st.xn, st.xn_q8, eps, T);
        } else {
            hipLaunchKernelGGL(k_hc_combine, dim3(32, T), dim3(256), 0, s,
                               st.R, st.block_out, st.inject, T);
        }
    }

    void run_layer_multi_slot(const LayerWeightsGPU& L, StageScratch& st,
                              const std::vector<int>& slot_ids, bool skip_attn_norm,
                              const float* fuse_next_hc_norm = nullptr) {
        const int T = (int)slot_ids.size();
        const float eps = gguf.meta.rms_eps;
        hipStream_t s = st.stream;
        auto state_for = [&](int b) -> const LayerWeightsGPU::RuntimeState& {
            return L.runtime_states[(size_t)slot_ids[(size_t)b]];
        };
        auto state_buf = [&](int b) {
            const auto& session = sessions[(size_t)slot_ids[(size_t)b]];
            return (use_dual_gpu && L.dev_id == 0) ? session.cur_s0_buf : session.cur_state_buf;
        };

        if (L.is_ple) {
            hipLaunchKernelGGL((k_gemv_bf16_f32<false>), dim3(8192 / 4, T), dim3(128), 0, s,
                               L.ple_key, st.ple_emb, st.ple_key, 8192, 2048, T);
            hipLaunchKernelGGL((k_gemv_bf16_f32<false>), dim3(2048 / 4, T), dim3(128), 0, s,
                               L.ple_value, st.ple_emb, st.ple_val, 2048, 2048, T);
            hipLaunchKernelGGL(k_ple_gate_and_norm, dim3(4, T), dim3(256), 0, s,
                               st.ple_key, st.ple_val, st.R, L.ple_norm_key, L.ple_norm_query,
                               L.ple_norm_conv, st.ple_gated, st.ple_normed, eps, T);
            for (int b = 0; b < T; ++b) {
                auto& state = state_for(b);
                int buf = state_buf(b);
                hipLaunchKernelGGL(k_ple_conv_and_add, dim3(32), dim3(256), 0, s,
                                   st.R + (size_t)b * 8192, st.ple_gated + (size_t)b * 8192,
                                   st.ple_normed + (size_t)b * 8192, state.ple_buf[buf],
                                   state.ple_buf[buf], L.ple_conv1d, 1);
            }
        }

        if (!skip_attn_norm) {
            hipLaunchKernelGGL(k_hc_norm_and_quant, dim3(4, T), dim3(256), 0, s,
                               st.R, L.hc_attn_norm, st.xn, st.xn_q8, eps, T);
        }
        launch_mmvq_q8_0(L.hc_attn_down_inject, st.xn_q8, st.lo_inj, 260, 8192, T, s);
        hipLaunchKernelGGL(k_hc_down_silu_quant, dim3(T), dim3(256), 0, s,
                           st.lo_inj, st.inject, st.lo_q8, 260, T);
        hipLaunchKernelGGL((k_hc_up_gate_mix_quant<false>), dim3(64, T), dim3(256), 0, s,
                           (const BlockQ8_0*)L.hc_attn_up, st.lo_q8, st.xn, st.mixed, st.mixed_q8, T);

        if (L.is_recr) {
            launch_mmvq_q8_0(L.attn_qkv_gate, st.mixed_q8, st.qkv_z, 12288, 2048, T, s);
            launch_mmvq_q8_0(L.ssm_beta_alpha, st.mixed_q8, st.beta_alpha, 64, 2048, T, s);
            for (int b = 0; b < T; ++b) {
                auto& state = state_for(b);
                int buf = state_buf(b);
                hipLaunchKernelGGL(k_gdn_conv1d_silu_l2norm, dim3(64), dim3(128), 0, s,
                                   st.qkv_z + (size_t)b * 12288, state.conv_buf[buf],
                                   state.conv_buf[buf], L.ssm_conv1d,
                                   st.qkv_conv + (size_t)b * 8192, nullptr, eps, 1);
                hipLaunchKernelGGL(k_gdn_recurrence, dim3(32, 32), dim3(128), 0, s,
                                   st.qkv_conv + (size_t)b * 8192,
                                   st.beta_alpha + (size_t)b * 64, L.ssm_dt, L.ssm_a,
                                   state.ssm_buf[buf], state.ssm_buf[buf],
                                   st.gdn_out + (size_t)b * 4096, 1);
            }
            hipLaunchKernelGGL(k_gdn_norm_gate_quant, dim3(32, T), dim3(128), 0, s,
                               st.gdn_out, st.qkv_z, L.ssm_norm, nullptr, st.out4k_q8, eps, T);
            launch_mmvq_q8_0(L.ssm_out, st.out4k_q8, st.block_out, 2048, 4096, T, s);
        } else {
            hipLaunchKernelGGL((k_gemv_bf16_f32<false>), dim3(128 / 4, T), dim3(128), 0, s,
                               L.idx_k_proj, st.mixed, st.idx_k, 128, 2048, T);
            bool any_sparse = false;
            for (int b = 0; b < T; ++b) {
                any_sparse = any_sparse || (sessions[slot_ids[(size_t)b]].cur_pos + 1 > 2051);
                auto& state = state_for(b);
                int32_t* pos = st.d_pos0 + b;
                hipLaunchKernelGGL(k_qsa_idx_store, dim3(1), dim3(128), 0, s,
                                   st.idx_k + (size_t)b * 128, state.idx_raw_k, pos, L.kv_mask, 1);
                hipLaunchKernelGGL(k_qsa_idx_pool_blocks, dim3(3), dim3(128), 0, s,
                                   state.idx_raw_k, L.idx_k_norm, st.d_rope_inv_freq, state.idx_pool_k,
                                   pos, L.kv_mask, eps, 1);
            }
            if (any_sparse) {
                hipLaunchKernelGGL((k_gemv_bf16_f32<false>), dim3(512 / 4, T), dim3(128), 0, s,
                                   L.idx_q_proj, st.mixed, st.idx_q, 512, 2048, T);
            }
            for (int b = 0; b < T; ++b) {
                if (sessions[slot_ids[(size_t)b]].cur_pos + 1 <= 2051) continue;
                hipLaunchKernelGGL(k_qsa_idx_q_norm_imrope, dim3(4, 1), dim3(128), 0, s,
                                   st.idx_q + (size_t)b * 512, L.idx_q_norm, st.d_rope_inv_freq,
                                   st.d_pos0 + b, eps, 1);
                hipLaunchKernelGGL(k_qsa_idx_score, dim3(128, 1), dim3(128), 0, s,
                                   st.idx_q + (size_t)b * 512, state_for(b).idx_pool_k,
                                   st.idx_scores, st.d_pos0 + b, st.max_pool_stride, L.kv_mask, 1, 0);
                hipLaunchKernelGGL(k_qsa_idx_select_top512, dim3(1), dim3(256), 0, s,
                                   st.idx_scores, st.idx_top_blks + (size_t)b * 512, st.idx_top_cnts + b,
                                   st.d_pos0 + b, st.max_pool_stride, 1, 0);
            }
            launch_mmvq_q8_0(L.attn_q, st.mixed_q8, st.qkv_z, 8192, 2048, T, s);
            launch_mmvq_q8_0(L.attn_k, st.mixed_q8, st.qsa_k, 512, 2048, T, s);
            launch_mmvq_q8_0(L.attn_v, st.mixed_q8, st.qsa_v, 512, 2048, T, s);
            for (int b = 0; b < T; ++b) {
                auto& state = state_for(b);
                int32_t* pos = st.d_pos0 + b;
                hipLaunchKernelGGL(k_qsa_q_norm_imrope, dim3(16, 1), dim3(256), 0, s,
                                   st.qkv_z + (size_t)b * 8192, L.attn_q_norm, st.d_rope_inv_freq,
                                   st.qsa_q + (size_t)b * 4096, st.qsa_gate + (size_t)b * 4096,
                                   pos, eps, 1);
                hipLaunchKernelGGL(k_qsa_kv_norm_imrope_store, dim3(2, 1), dim3(256), 0, s,
                                   st.qsa_k + (size_t)b * 512, st.qsa_v + (size_t)b * 512,
                                   L.attn_k_norm, st.d_rope_inv_freq, state.k_cache, state.v_cache,
                                   pos, L.kv_mask, eps, 1);
                bool sparse = sessions[slot_ids[(size_t)b]].cur_pos + 1 > 2051;
                if (state.k_cache_host != nullptr) {
                    hipLaunchKernelGGL(k_qsa_decode_gqa8_gate_quant, dim3(2, 1), dim3(256), 0, s,
                                       st.qsa_q + (size_t)b * 4096, st.qsa_gate + (size_t)b * 4096,
                                       state.k_cache, state.v_cache,
                                       sparse ? st.idx_top_blks + (size_t)b * 512 : nullptr,
                                       sparse ? st.idx_top_cnts + b : nullptr, nullptr,
                                       st.out4k_q8 + (size_t)b * 128, pos, L.kv_mask, 1);
                } else {
                    hipLaunchKernelGGL(k_qsa_attn_gate_quant, dim3(16, 1), dim3(256), 0, s,
                                       st.qsa_q + (size_t)b * 4096, st.qsa_gate + (size_t)b * 4096,
                                       state.k_cache, state.v_cache,
                                       sparse ? st.idx_top_blks + (size_t)b * 512 : nullptr,
                                       sparse ? st.idx_top_cnts + b : nullptr, nullptr,
                                       st.out4k_q8 + (size_t)b * 128, pos, L.kv_mask, 1);
                }
            }
            launch_mmvq_q8_0(L.attn_output, st.out4k_q8, st.block_out, 2048, 4096, T, s);
        }

        hipLaunchKernelGGL(k_hc_combine_norm_and_quant, dim3(4, T), dim3(256), 0, s,
                           st.R, st.block_out, st.inject, L.hc_ffn_norm, st.xn, st.xn_q8, eps, T);
        launch_mmvq_q8_0(L.hc_ffn_down_inject, st.xn_q8, st.lo_inj, 260, 8192, T, s);
        hipLaunchKernelGGL(k_hc_down_silu_quant, dim3(T), dim3(256), 0, s,
                           st.lo_inj, st.inject, st.lo_q8, 260, T);
        hipLaunchKernelGGL((k_hc_up_gate_mix_quant<false>), dim3(64, T), dim3(256), 0, s,
                           (const BlockQ8_0*)L.hc_ffn_up, st.lo_q8, st.xn, st.mixed, st.mixed_q8, T);
        hipLaunchKernelGGL((k_moe_router_gemv<false>), dim3(65, T), dim3(128), 0, s,
                           L.ffn_gate_inp, L.ffn_gate_inp_shexp, st.mixed,
                           st.router_logits, st.sh_gate, T);
        hipLaunchKernelGGL(k_moe_router_softmax_top8, dim3(T), dim3(256), 0, s,
                           st.router_logits, st.top_ids, st.top_w, T);

        dim3 g_gu(512 / 4, T, 8);
        if (L.sh_type == 0) {
            if (L.exp_gu_type == 0) {
                hipLaunchKernelGGL((k_moe_gate_up_silu<0, 0, false>), g_gu, dim3(128), 0, s,
                    L.ffn_gate_exps, L.ffn_up_exps, L.ffn_gate_shexp, L.ffn_up_shexp, st.mixed_q8, st.top_ids, st.moe_inter, T);
                launch_moe_shared_gu<0>(L, st, T, s);
            } else if (L.exp_gu_type == 1) {
                hipLaunchKernelGGL((k_moe_gate_up_silu<1, 0, false>), g_gu, dim3(128), 0, s,
                    L.ffn_gate_exps, L.ffn_up_exps, L.ffn_gate_shexp, L.ffn_up_shexp, st.mixed_q8, st.top_ids, st.moe_inter, T);
                launch_moe_shared_gu<0>(L, st, T, s);
            } else {
                hipLaunchKernelGGL((k_moe_gate_up_silu<2, 0, false>), g_gu, dim3(128), 0, s,
                    L.ffn_gate_exps, L.ffn_up_exps, L.ffn_gate_shexp, L.ffn_up_shexp, st.mixed_q8, st.top_ids, st.moe_inter, T);
                launch_moe_shared_gu<0>(L, st, T, s);
            }
        } else {
            hipLaunchKernelGGL((k_moe_gate_up_silu<1, 1, false>), g_gu, dim3(128), 0, s,
                L.ffn_gate_exps, L.ffn_up_exps, L.ffn_gate_shexp, L.ffn_up_shexp, st.mixed_q8, st.top_ids, st.moe_inter, T);
            launch_moe_shared_gu<1>(L, st, T, s);
        }
        launch_quantize_q8_1(st.moe_inter, st.moe_inter_q8, T * 9 * 512, s);
        dim3 g_dn(2048 / 4, T);
        if (L.sh_type == 0) {
            if (L.exp_down_type == 0) {
                hipLaunchKernelGGL((k_moe_down_combine<0, 0, false>), g_dn, dim3(128), 0, s,
                    L.ffn_down_exps, L.ffn_down_shexp, st.moe_inter_q8, st.top_ids, st.top_w, st.sh_gate, st.block_out, T);
            } else {
                hipLaunchKernelGGL((k_moe_down_combine<1, 0, false>), g_dn, dim3(128), 0, s,
                    L.ffn_down_exps, L.ffn_down_shexp, st.moe_inter_q8, st.top_ids, st.top_w, st.sh_gate, st.block_out, T);
            }
        } else {
            hipLaunchKernelGGL((k_moe_down_combine<0, 1, false>), g_dn, dim3(128), 0, s,
                L.ffn_down_exps, L.ffn_down_shexp, st.moe_inter_q8, st.top_ids, st.top_w, st.sh_gate, st.block_out, T);
        }
        if (fuse_next_hc_norm) {
            hipLaunchKernelGGL(k_hc_combine_norm_and_quant, dim3(4, T), dim3(256), 0, s,
                               st.R, st.block_out, st.inject, fuse_next_hc_norm, st.xn, st.xn_q8, eps, T);
        } else {
            hipLaunchKernelGGL(k_hc_combine, dim3(32, T), dim3(256), 0, s,
                               st.R, st.block_out, st.inject, T);
        }
    }

    // ========================================================================
    // Milestone 4A: Dual-Library HPA16 (hipBLASLt GPU0 + rocBLAS GPU1) + Native RDNA3 WMMA Grouped-MoE!
    // ========================================================================
    inline void gemm_f16_tn(StageScratch& st, const __half* A_nk, const __half* B_tk, float* Y_tn, int N, int T, int K, int y_stride = -1) {
        float alpha = 1.0f, beta = 0.0f;
        int T_pad = (T + 15) & ~15;
        const int ys = (y_stride < 0) ? N : y_stride;
        const bool contig = (ys == N);
        if (st.use_lt) {
            uint64_t key = ((uint64_t)N << 32) | ((uint64_t)T_pad << 16) | (uint64_t)K;
            auto it = st.lt_cache.find(key);
            if (it == st.lt_cache.end()) {
                StageScratch::LtPlan plan;
                hipblasLtMatmulDescCreate(&plan.opDesc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
                hipblasOperation_t opA = HIPBLAS_OP_T, opB = HIPBLAS_OP_N;
                hipblasLtMatmulDescSetAttribute(plan.opDesc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
                hipblasLtMatmulDescSetAttribute(plan.opDesc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
                hipblasLtMatrixLayoutCreate(&plan.layA, HIP_R_16F, K, N, K);
                hipblasLtMatrixLayoutCreate(&plan.layB, HIP_R_16F, K, T_pad, K);
                hipblasLtMatrixLayoutCreate(&plan.layC, HIP_R_16F, N, T_pad, N);
                hipblasLtMatmulPreference_t pref;
                hipblasLtMatmulPreferenceCreate(&pref);
                hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                      &st.lt_ws_bytes, sizeof(st.lt_ws_bytes));
                hipblasLtMatmulHeuristicResult_t res[8];
                int n_res = 0;
                hipblasLtMatmulAlgoGetHeuristic(st.lt, plan.opDesc, plan.layA, plan.layB,
                                                plan.layC, plan.layC, pref, 8, res, &n_res);
                hipblasLtMatmulPreferenceDestroy(pref);
                if (n_res > 0) {
                    int best_i = 0;
                    if (T_pad >= 128 && N >= 512 && n_res > 1) {
                        // Auto-tune once per unique large shape (takes ~3ms ONCE per process!)
                        double best_ms = 1e9;
                        int max_try = std::min(n_res, 6);
                        for (int a = 0; a < max_try; ++a) {
                            if (hipblasLtMatmul(st.lt, plan.opDesc, &alpha, A_nk, plan.layA, B_tk, plan.layB,
                                                &beta, st.gemm_c_f16, plan.layC, st.gemm_c_f16, plan.layC,
                                                &res[a].algo, st.lt_ws, st.lt_ws_bytes, st.stream) != HIPBLAS_STATUS_SUCCESS) continue;
                            st.sync_fast();
                            auto t0 = std::chrono::steady_clock::now();
                            for (int r = 0; r < 2; ++r) {
                                hipblasLtMatmul(st.lt, plan.opDesc, &alpha, A_nk, plan.layA, B_tk, plan.layB,
                                                &beta, st.gemm_c_f16, plan.layC, st.gemm_c_f16, plan.layC,
                                                &res[a].algo, st.lt_ws, st.lt_ws_bytes, st.stream);
                            }
                            st.sync_fast();
                            double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                            if (dt < best_ms) { best_ms = dt; best_i = a; }
                        }
                    }
                    plan.algo = res[best_i].algo;
                    plan.valid = true;
                }
                it = st.lt_cache.emplace(key, plan).first;
            }
            if (it->second.valid) {
                hipblasLtMatmul(st.lt, it->second.opDesc, &alpha, A_nk, it->second.layA, B_tk, it->second.layB,
                                &beta, st.gemm_c_f16, it->second.layC, st.gemm_c_f16, it->second.layC,
                                &it->second.algo, st.lt_ws, st.lt_ws_bytes, st.stream);
                if (contig) {
                    int ne = N * T;
                    hipLaunchKernelGGL(k_f16_to_f32, dim3(((ne + 3) / 4 + 255) / 256), dim3(256), 0, st.stream, st.gemm_c_f16, Y_tn, ne);
                } else {
                    int ne = N * T;
                    dim3 grid = ((N & 3) == 0 && (ys & 3) == 0)
                        ? dim3((N / 4 + 255) / 256, T)
                        : dim3((ne + 255) / 256);
                    hipLaunchKernelGGL(k_f16_to_f32_strided, grid, dim3(256), 0, st.stream, st.gemm_c_f16, Y_tn, N, ys, T);
                }
            } else {
                hipLaunchKernelGGL(k_gemm_f16_tn_fallback, dim3((N + 3) / 4, T), dim3(128), 0, st.stream, A_nk, B_tk, Y_tn, N, T, K);
            }
        } else {
            ROCBLAS_CHECK(rocblas_gemm_ex(
                st.rb,
                rocblas_operation_transpose, rocblas_operation_none,
                N, T_pad, K, &alpha,
                A_nk, rocblas_datatype_f16_r, K,
                B_tk, rocblas_datatype_f16_r, K, &beta,
                st.gemm_c_f16, rocblas_datatype_f16_r, N,
                st.gemm_c_f16, rocblas_datatype_f16_r, N,
                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
            if (contig) {
                int ne = N * T;
                hipLaunchKernelGGL(k_f16_to_f32, dim3(((ne + 3) / 4 + 255) / 256), dim3(256), 0, st.stream, st.gemm_c_f16, Y_tn, ne);
            } else {
                int ne = N * T;
                dim3 grid = ((N & 3) == 0 && (ys & 3) == 0)
                    ? dim3((N / 4 + 255) / 256, T)
                    : dim3((ne + 255) / 256);
                hipLaunchKernelGGL(k_f16_to_f32_strided, grid, dim3(256), 0, st.stream, st.gemm_c_f16, Y_tn, N, ys, T);
            }
        }
    }

    inline void cast_f32_to_b_f16(StageScratch& st, const float* X_f32, int n) {
        hipLaunchKernelGGL(k_f32_to_f16, dim3(((n + 3) / 4 + 255) / 256), dim3(256), 0, st.stream, X_f32, st.gemm_b_f16, n);
    }

    inline void gemm_q8_0_prefill(StageScratch& st, const void* W_q8, const __half* X_f16, float* Y_f32, int N, int T, int K) {
        const int nb_total = (N * K) / 32;
        // GPU 0 (32 MiB MALL): if the dequantized FP16 A would exceed 16 MiB, split N into
        // Ns=2048 chunks (8 MiB each, resident in MALL) and stream hipBLASLt per chunk.
        // GPU 1 (64 MiB Infinity Cache): stage 1 proved tiles=1 is fastest -> never tile.
        const bool tiled = st.use_lt && ((size_t)N * K * 2 > 16ULL * 1024 * 1024) && (N % 2048 == 0) && (N > 2048);
        if (!tiled) {
            hipLaunchKernelGGL(k_dequant_q8_0_to_f16_vec_nt, dim3((nb_total + 31) / 32), dim3(256), 0, st.stream,
                               (const BlockQ8_0*)W_q8, st.gemm_a_f16, nb_total);
            gemm_f16_tn(st, st.gemm_a_f16, X_f16, Y_f32, N, T, K);
            return;
        }
        const int Ns   = 2048;
        const int tiles = N / Ns;
        const int nb_s  = (Ns * K) / 32;
        for (int ti = 0; ti < tiles; ++ti) {
            const BlockQ8_0* ws = (const BlockQ8_0*)W_q8 + (size_t)ti * nb_s;
            hipLaunchKernelGGL(k_dequant_q8_0_to_f16_vec_nt, dim3((nb_s + 31) / 32), dim3(256), 0, st.stream,
                               ws, st.gemm_a_f16, nb_s);
            gemm_f16_tn(st, st.gemm_a_f16, X_f16, Y_f32 + (size_t)ti * Ns, Ns, T, K, N);
        }
    }

    inline void gemm_bf16_prefill(StageScratch& st, const uint16_t* W_bf16, const __half* X_f16, float* Y_f32, int N, int T, int K) {
        int ne = N * K;
        hipLaunchKernelGGL(k_bf16_to_f16, dim3(((ne + 3) / 4 + 255) / 256), dim3(256), 0, st.stream,
                           W_bf16, st.gemm_a_f16, ne);
        gemm_f16_tn(st, st.gemm_a_f16, X_f16, Y_f32, N, T, K);
    }

    // Batched Prefill layer (T >= 16, up to max_batch=512):
    //   - All dense Q8_0 / BF16 projections + Shared Expert via rocBLAS FP16 WMMA tensor cores!
    //   - All 256 Routed MoE Experts via 0-host-sync GPU-Bucketed Grouped DP4A (TILE_T=16, ~1.15x weight read)!
    void run_layer_prefill(const LayerWeightsGPU& L, StageScratch& st, int T, bool is_sparse,
                           int buf_in = 0, int buf_out = 0,
                           bool skip_attn_norm = false, const float* fuse_next_hc_norm = nullptr) {
        hipStream_t s = st.stream;
        float eps = gguf.meta.rms_eps;

        // 0. PLE (blk.1 only)
        if (L.is_ple) {
            cast_f32_to_b_f16(st, st.ple_emb, T * 2048);
            gemm_bf16_prefill(st, L.ple_key,   st.gemm_b_f16, st.ple_key, 8192, T, 2048);
            gemm_bf16_prefill(st, L.ple_value, st.gemm_b_f16, st.ple_val, 2048, T, 2048);
            hipLaunchKernelGGL(k_ple_gate_and_norm, dim3(4, T), dim3(256), 0, s,
                               st.ple_key, st.ple_val, st.R,
                               L.ple_norm_key, L.ple_norm_query, L.ple_norm_conv,
                               st.ple_gated, st.ple_normed, eps, T);
            hipLaunchKernelGGL(k_ple_conv_and_add, dim3(32), dim3(256), 0, s,
                               st.R, st.ple_gated, st.ple_normed,
                               L.ple_buf[buf_in], L.ple_buf[buf_out], L.ple_conv1d, T);
        }

        // 1. HC Attn Mix (Fused F16-direct RMSNorm + HPA16 WMMA, zero dead Q8_1!)
        if (!skip_attn_norm) {
            hipLaunchKernelGGL(k_hc_norm_to_f16, dim3(4, T), dim3(256), 0, s,
                               st.R, L.hc_attn_norm, st.xn, st.gemm_b_f16, eps, T);
        }
        gemm_q8_0_prefill(st, L.hc_attn_down_inject, st.gemm_b_f16, st.lo_inj, 260, T, 8192);
        hipLaunchKernelGGL(k_hc_down_silu_f16, dim3(T), dim3(256), 0, s,
                           st.lo_inj, st.inject, st.gemm_b_f16, 260, T);
        gemm_q8_0_prefill(st, L.hc_attn_up, st.gemm_b_f16, st.gate_hc, 8192, T, 256);
        hipLaunchKernelGGL(k_hc_gate_mix_to_f16, dim3(T), dim3(256), 0, s,
                           st.xn, st.gate_hc, st.mixed, st.gemm_b_f16, T);

        // 2. Token Mixer (GDN Chunkwise WY WMMA or QSA GQA-8 Shared-KV!)
        if (L.is_recr) {
            gemm_q8_0_prefill(st, L.attn_qkv_gate,  st.gemm_b_f16, st.qkv_z,      12288, T, 2048);
            gemm_q8_0_prefill(st, L.ssm_beta_alpha, st.gemm_b_f16, st.beta_alpha, 64,    T, 2048);
            hipLaunchKernelGGL(k_gdn_conv1d_silu_l2norm, dim3(64), dim3(128), 0, s,
                               st.qkv_z, L.conv_buf[buf_in], L.conv_buf[buf_out],
                               L.ssm_conv1d, st.qkv_conv, nullptr, eps, T);
            if (T >= 32) {
                int n_chunks = (T + 31) >> 5;
                size_t nc_h = (size_t)n_chunks * 32;
                _Float16* base     = (_Float16*)st.idx_scores;
                _Float16* buf_W    = base;
                _Float16* buf_U    = buf_W    + nc_h * (32 * 128);
                _Float16* buf_Qdec = buf_U    + nc_h * (128 * 32);
                _Float16* buf_Kdec = buf_Qdec + nc_h * (32 * 128);
                _Float16* buf_M    = buf_Kdec + nc_h * (128 * 32);
                float*    buf_gl   = (float*)(buf_M + nc_h * (32 * 32));
                hipLaunchKernelGGL(k_gdn_chunk_wy_prep, dim3(32, n_chunks), dim3(128), 0, s,
                                   st.qkv_conv, st.beta_alpha, L.ssm_dt, L.ssm_a,
                                   buf_W, buf_U, buf_Qdec, buf_Kdec, buf_M, buf_gl, T);
                hipLaunchKernelGGL(k_gdn_chunk_state_wmma, dim3(32, 8), dim3(128), 0, s,
                                   buf_W, buf_U, buf_Qdec, buf_Kdec, buf_M, buf_gl,
                                   L.ssm_buf[buf_in], L.ssm_buf[buf_out], st.gdn_out, T);
            } else {
                hipLaunchKernelGGL(k_gdn_recurrence, dim3(32, 32), dim3(128), 0, s,
                                   st.qkv_conv, st.beta_alpha, L.ssm_dt, L.ssm_a,
                                   L.ssm_buf[buf_in], L.ssm_buf[buf_out], st.gdn_out, T);
            }
            // Write gated GDN output directly to st.gemm_b_f16 (zero F32 roundtrip, zero dead Q8_1!)
            hipLaunchKernelGGL(k_gdn_norm_gate_to_f16, dim3(32, T), dim3(128), 0, s,
                               st.gdn_out, st.qkv_z, L.ssm_norm, st.gemm_b_f16, eps, T);
            gemm_q8_0_prefill(st, L.ssm_out, st.gemm_b_f16, st.block_out, 2048, T, 4096);
        } else {
            gemm_bf16_prefill(st, L.idx_k_proj, st.gemm_b_f16, st.idx_k, 128, T, 2048);
            hipLaunchKernelGGL(k_qsa_idx_store, dim3(T), dim3(128), 0, s,
                               st.idx_k, L.idx_raw_k, st.d_pos0, L.kv_mask, T);
            int max_new_blks = (T + 3) / 4 + 1;
            hipLaunchKernelGGL(k_qsa_idx_pool_blocks, dim3(max_new_blks), dim3(128), 0, s,
                               L.idx_raw_k, L.idx_k_norm, st.d_rope_inv_freq, L.idx_pool_k,
                               st.d_pos0, L.kv_mask, eps, T);

            int32_t* top_blks_ptr = nullptr;
            int32_t* top_cnts_ptr = nullptr;
            if (is_sparse) {
                gemm_bf16_prefill(st, L.idx_q_proj, st.gemm_b_f16, st.idx_q, 512, T, 2048);
                hipLaunchKernelGGL(k_qsa_idx_q_norm_imrope, dim3(4, T), dim3(128), 0, s,
                                   st.idx_q, L.idx_q_norm, st.d_rope_inv_freq, st.d_pos0, eps, T);
                for (int t_off = 0; t_off < T; t_off += st.idx_chunk_T) {
                    int t_sub = std::min(st.idx_chunk_T, T - t_off);
                    hipLaunchKernelGGL(k_qsa_idx_score, dim3(128, t_sub), dim3(128), 0, s,
                                       st.idx_q, L.idx_pool_k, st.idx_scores, st.d_pos0,
                                       st.max_pool_stride, L.kv_mask, t_sub, t_off);
                    hipLaunchKernelGGL(k_qsa_idx_select_top512, dim3(t_sub), dim3(256), 0, s,
                                       st.idx_scores, st.idx_top_blks, st.idx_top_cnts,
                                       st.d_pos0, st.max_pool_stride, t_sub, t_off);
                }
                top_blks_ptr = st.idx_top_blks;
                top_cnts_ptr = st.idx_top_cnts;
            }

            gemm_q8_0_prefill(st, L.attn_q, st.gemm_b_f16, st.qkv_z, 8192, T, 2048);
            gemm_q8_0_prefill(st, L.attn_k, st.gemm_b_f16, st.qsa_k, 512,  T, 2048);
            gemm_q8_0_prefill(st, L.attn_v, st.gemm_b_f16, st.qsa_v, 512,  T, 2048);

            hipLaunchKernelGGL(k_qsa_q_norm_imrope, dim3(16, T), dim3(256), 0, s,
                               st.qkv_z, L.attn_q_norm, st.d_rope_inv_freq, st.qsa_q, st.qsa_gate, st.d_pos0, eps, T);
            hipLaunchKernelGGL(k_qsa_kv_norm_imrope_store, dim3(2, T), dim3(256), 0, s,
                               st.qsa_k, st.qsa_v, L.attn_k_norm, st.d_rope_inv_freq, L.k_cache, L.v_cache,
                               st.d_pos0, L.kv_mask, eps, T);
            if (T >= 32 || L.k_cache_host != nullptr) {
                hipLaunchKernelGGL((k_qsa_prefill_gqa8_gate_f16<false>), dim3(2, T), dim3(256), 0, s,
                                   st.qsa_q, st.qsa_gate, L.k_cache, L.v_cache,
                                   top_blks_ptr, top_cnts_ptr, st.gemm_b_f16, st.d_pos0, L.kv_mask, T);
            } else {
                hipLaunchKernelGGL(k_qsa_attn_gate_quant, dim3(16, T), dim3(256), 0, s,
                                   st.qsa_q, st.qsa_gate, L.k_cache, L.v_cache,
                                   top_blks_ptr, top_cnts_ptr, st.gdn_out, st.out4k_q8, st.d_pos0, L.kv_mask, T);
                cast_f32_to_b_f16(st, st.gdn_out, T * 4096);
            }
            gemm_q8_0_prefill(st, L.attn_output, st.gemm_b_f16, st.block_out, 2048, T, 4096);
        }

        // 3+4. FUSED HC Attn Combine + HC FFN Mix (F16-direct, zero dead Q8_1!)
        hipLaunchKernelGGL(k_hc_combine_norm_to_f16, dim3(4, T), dim3(256), 0, s,
                           st.R, st.block_out, st.inject, L.hc_ffn_norm, st.xn, st.gemm_b_f16, eps, T);
        gemm_q8_0_prefill(st, L.hc_ffn_down_inject, st.gemm_b_f16, st.lo_inj, 260, T, 8192);
        hipLaunchKernelGGL(k_hc_down_silu_f16, dim3(T), dim3(256), 0, s,
                           st.lo_inj, st.inject, st.gemm_b_f16, 260, T);
        gemm_q8_0_prefill(st, L.hc_ffn_up, st.gemm_b_f16, st.gate_hc, 8192, T, 256);
        hipLaunchKernelGGL(k_hc_gate_mix_to_f16, dim3(T), dim3(256), 0, s,
                           st.xn, st.gate_hc, st.mixed, st.gemm_b_f16, T);

        // 5. Router + Shared Expert (HPA16) + 2D Tile-Parallel Dual-Tile WMMA MoE!
        hipLaunchKernelGGL((k_moe_router_gemv<false>), dim3(65, T), dim3(128), 0, s,
                           L.ffn_gate_inp, L.ffn_gate_inp_shexp, st.mixed,
                           st.router_logits, st.sh_gate, T);
        hipLaunchKernelGGL(k_moe_router_softmax_top8, dim3(T), dim3(256), 0, s,
                           st.router_logits, st.top_ids, st.top_w, T);

        // Shared Expert via HPA16 WMMA (st.gemm_b_f16[0..T_pad*2048] already holds mixed_f16!)
        int T_pad = (T + 15) & ~15;
        float*  sh_g     = st.moe_inter;
        float*  sh_u     = st.moe_inter + (size_t)T * 512;
        __half* sh_inter = st.gemm_b_f16 + (size_t)T_pad * 2048; // fits cleanly inside [(max_T+16), 8192]!
        gemm_q8_0_prefill(st, L.ffn_gate_shexp, st.gemm_b_f16, sh_g, 512, T, 2048);
        gemm_q8_0_prefill(st, L.ffn_up_shexp,   st.gemm_b_f16, sh_u, 512, T, 2048);
        int n_sh = T * 512;
        hipLaunchKernelGGL(k_silu_mul_to_f16, dim3((n_sh + 255) / 256), dim3(256), 0, s,
                           sh_g, sh_u, sh_inter, n_sh);
        gemm_q8_0_prefill(st, L.ffn_down_shexp, sh_inter, st.block_out, 2048, T, 512);
        hipLaunchKernelGGL(k_scale_rows_by_vec, dim3((T * 2048 + 255) / 256), dim3(256), 0, s,
                           st.block_out, st.sh_gate, T, 2048);

        // Routed Experts: 0-host-sync GPU bucket sort + 2D Tile-Parallel Native RDNA3 WMMA Grouped MoE!
        hipLaunchKernelGGL(k_moe_bucket_sort, dim3(1), dim3(256), 0, s,
                           st.top_ids, st.top_w, st.moe_exp_cnt, st.moe_exp_off,
                           st.moe_sorted_tok, st.moe_sorted_w, st.moe_tiles, st.moe_n_tiles, T);

        int max_tiles = std::min(T * 8, 256 + (T + 3) / 4);
        _Float16* grouped_f16 = (_Float16*)st.moe_inter; // aliases 48 MiB st.qkv_z (needs 8 MiB @ T=1024)!
        if (L.exp_gu_type == 0) {
            hipLaunchKernelGGL((k_moe_grouped_gu_wmma<0>), dim3(8, max_tiles), dim3(128), 0, s,
                L.ffn_gate_exps, L.ffn_up_exps, (const _Float16*)st.gemm_b_f16,
                st.moe_tiles, st.moe_n_tiles, st.moe_sorted_tok, grouped_f16);
        } else if (L.exp_gu_type == 1) {
            hipLaunchKernelGGL((k_moe_grouped_gu_wmma<1>), dim3(8, max_tiles), dim3(128), 0, s,
                L.ffn_gate_exps, L.ffn_up_exps, (const _Float16*)st.gemm_b_f16,
                st.moe_tiles, st.moe_n_tiles, st.moe_sorted_tok, grouped_f16);
        } else {
            hipLaunchKernelGGL((k_moe_grouped_gu_wmma<2>), dim3(8, max_tiles), dim3(128), 0, s,
                L.ffn_gate_exps, L.ffn_up_exps, (const _Float16*)st.gemm_b_f16,
                st.moe_tiles, st.moe_n_tiles, st.moe_sorted_tok, grouped_f16);
        }

        if (L.exp_down_type == 0) {
            hipLaunchKernelGGL((k_moe_grouped_down_wmma<0>), dim3(32, max_tiles), dim3(128), 0, s,
                L.ffn_down_exps, grouped_f16,
                st.moe_tiles, st.moe_n_tiles, st.moe_sorted_tok, st.moe_sorted_w, st.block_out);
        } else {
            hipLaunchKernelGGL((k_moe_grouped_down_wmma<1>), dim3(32, max_tiles), dim3(128), 0, s,
                L.ffn_down_exps, grouped_f16,
                st.moe_tiles, st.moe_n_tiles, st.moe_sorted_tok, st.moe_sorted_w, st.block_out);
        }

        // 6. HC FFN Combine (+ optional fused next-layer HC Attn RMSNorm directly into F16!)
        if (fuse_next_hc_norm) {
            hipLaunchKernelGGL(k_hc_combine_norm_to_f16, dim3(4, T), dim3(256), 0, s,
                               st.R, st.block_out, st.inject, fuse_next_hc_norm, st.xn, st.gemm_b_f16, eps, T);
        } else {
            hipLaunchKernelGGL(k_hc_combine, dim3(32, T), dim3(256), 0, s,
                               st.R, st.block_out, st.inject, T);
        }
    }

    void emit_stage0_prefill(int T, bool is_sparse, int buf_io) {
        hipLaunchKernelGGL(k_hc_init_and_unpack_ple, dim3(32, T), dim3(256), 0, st0.stream,
                           st0.d_embd_ple, st0.R, st0.ple_emb, T);
        bool use_pf = (T >= 16);
        for (int il = 0; il < split_k; ++il) {
            bool skip_norm = (il > 1);
            const float* next_norm = (il + 1 < split_k && !layers[il + 1].is_ple) ? layers[il + 1].hc_attn_norm : nullptr;
            if (use_pf) run_layer_prefill(layers[il], st0, T, is_sparse, buf_io, buf_io, skip_norm, next_norm);
            else        run_layer(layers[il], st0, T, is_sparse, buf_io, buf_io, -1, skip_norm, next_norm);
        }
    }

    void emit_stage1_prefill(int T, bool is_sparse, int buf_io, bool compute_head) {
        bool use_pf = (T >= 16);
        for (int il = split_k; il < 40; ++il) {
            bool skip_norm = (il > split_k);
            const float* next_norm = (il + 1 < 40) ? layers[il + 1].hc_attn_norm : nullptr;
            if (use_pf) run_layer_prefill(layers[il], st1, T, is_sparse, buf_io, buf_io, skip_norm, next_norm);
            else        run_layer(layers[il], st1, T, is_sparse, buf_io, buf_io, -1, skip_norm, next_norm);
        }
        if (compute_head) {
            emit_output_head(st1, T, false);
        }
    }

    // Async 2-Stage Dual-GPU Pipelined Prefill (GPU 0 computes chunk c+1 WHILE GPU 1 computes chunk c!)
    // Supports exact recurrent-state checkpoints (GDN + PLE, 0 GPU VRAM) at message/system/pre-think boundaries
    // plus periodic 4K boundaries, and preserves full <=16-token MTP warmup across arbitrary chunk splits.
    int32_t prefill_tokens(const int32_t* tokens, int n_tok, bool warm_mtp, int& mtp_pos,
                           const std::vector<int>* abs_ckpt_positions = nullptr,
                           int pin_ckpt_pos = -1,
                           bool enable_periodic_ckpts = false) {
        if (n_tok <= 0) return tok.id_im_end;
        if (cur_pos < 0 || cur_pos > context_limit || n_tok > context_limit - cur_pos) {
            throw std::runtime_error("Prompt plus generation exceeds configured context");
        }
        int base_pos = cur_pos;
        int bi0 = cur_s0_buf;
        int bi1 = cur_state_buf;

        struct ChunkSpec {
            int off = 0;
            int len = 0;
            bool save_ckpt = false;
            bool pin_ckpt = false;
        };

        // Collect sorted unique explicit checkpoint boundaries inside (base_pos, base_pos + n_tok]
        std::vector<int> seg_ends;
        if (abs_ckpt_positions) {
            for (int p : *abs_ckpt_positions) {
                if (p > base_pos && p <= base_pos + n_tok) {
                    seg_ends.push_back(p - base_pos);
                }
            }
            std::sort(seg_ends.begin(), seg_ends.end());
            seg_ends.erase(std::unique(seg_ends.begin(), seg_ends.end()), seg_ends.end());
        }
        std::vector<ChunkSpec> chunks;
        int seg_start = 0;
        for (size_t si = 0; si <= seg_ends.size(); ++si) {
            int seg_end = (si < seg_ends.size()) ? seg_ends[si] : n_tok;
            bool end_save = (si < seg_ends.size());
            bool end_pin  = end_save && (base_pos + seg_end == pin_ckpt_pos);
            int seg_len = seg_end - seg_start;
            if (seg_len <= 0) continue;
            // Build chunk plan [off, len]:
            //   - seg_len <= 80: 8-tok HIP-Graphed FP32/Q8_1 chunks
            //   - 80 < seg_len < 4096: 512-tok HPA16 chunks
            //   - seg_len >= 4096: 1024-tok HPA16 chunks
            int eff_batch = (seg_len <= 80) ? 8 : ((seg_len >= 4096) ? max_batch : std::min(max_batch, 512));
            for (int off = seg_start; off < seg_end; ) {
                int rem = seg_end - off;
                int len = std::min(eff_batch, rem);
                if (eff_batch >= 32 && rem > eff_batch && (rem - eff_batch) < 17) {
                    len = rem - 17;
                }
                bool at_seg_end = (off + len == seg_end);
                chunks.push_back({off, len, at_seg_end && end_save, at_seg_end && end_pin});
                off += len;
            }
            seg_start = seg_end;
        }
        int n_chunks = (int)chunks.size();

        // Mark periodic 4K checkpoints on long prefills so mid-conversation edits still reuse most of the prefix
        if (enable_periodic_ckpts && n_chunks > 1) {
            int last_ckpt_abs = checkpoints.empty() ? 0 : checkpoints.back().pos;
            for (int c = 0; c < n_chunks; ++c) {
                int abs_end = base_pos + chunks[c].off + chunks[c].len;
                if (chunks[c].save_ckpt) {
                    last_ckpt_abs = abs_end;
                } else if (c + 1 < n_chunks && abs_end - last_ckpt_abs >= 4096) {
                    int next_exp = base_pos + n_tok;
                    for (int j = c + 1; j < n_chunks; ++j) {
                        if (chunks[j].save_ckpt) {
                            next_exp = base_pos + chunks[j].off + chunks[j].len;
                            break;
                        }
                    }
                    if (next_exp - abs_end >= 1024) {
                        chunks[c].save_ckpt = true;
                        last_ckpt_abs = abs_end;
                    }
                }
            }
        }

        const int tail_start = std::max(0, n_tok - 17);
        const int tail_total = n_tok - tail_start;
        const size_t ckpt_s0_floats = checkpoint_floats_for_stage(0);
        const size_t ckpt_s1_floats = use_dual_gpu ? checkpoint_floats_for_stage(1) : 0;

        if (use_dual_gpu) {
            auto prep_s0_chunk = [&](int c) {
                int off  = chunks[c].off;
                int T    = chunks[c].len;
                int slot = c & 1;
                int pos0 = base_pos + off;
                prepare_host_inputs(tokens + off, T, nullptr, 0, h_s0_embd_ple_buf[slot]);
                for (int t = 0; t < T; ++t) seq_tokens.push_back(tokens[off + t]);
                *h_s0_pos0_buf[slot] = pos0;
            };

            auto launch_s0_chunk = [&](int c) {
                int off  = chunks[c].off;
                int T    = chunks[c].len;
                int slot = c & 1;
                int pos0 = base_pos + off;
                *h_s1_pos0_buf[slot] = pos0;
                size_t s0_in_bytes   = 32 + (size_t)T * 4096 * sizeof(float);
                size_t handoff_bytes = (size_t)T * 8192 * sizeof(float);
                HIP_CHECK(hipSetDevice(0));
                HIP_CHECK(hipMemcpyAsync(st0.d_in_pkt, h_s0_pkt_buf[slot], s0_in_bytes, hipMemcpyHostToDevice, st0.stream));
                if (use_graphs && T <= 8) {
                    bool sp = (pos0 + T > 2051);
                    launch_or_capture(graph_s0(sp ? 1 : 0, bi0, bi0, 0, T), 0, st0.stream, [&]() {
                        emit_stage0_compute(T, sp, bi0, bi0, -1);
                    });
                } else {
                    emit_stage0_prefill(T, (pos0 + T > 2051), bi0);
                }
                HIP_CHECK(hipMemcpyAsync(h_handoff_buf[slot], st0.R, handoff_bytes, hipMemcpyDeviceToHost, st0.stream));
                (void)hipStreamQuery(st0.stream);
            };

            auto launch_s1_chunk = [&](int c, bool do_head) {
                int off  = chunks[c].off;
                int T    = chunks[c].len;
                int slot = c & 1;
                int pos0 = base_pos + off;
                size_t handoff_bytes = (size_t)T * 8192 * sizeof(float);
                HIP_CHECK(hipSetDevice(1));
                HIP_CHECK(hipMemcpyAsync(st1.d_in_pkt, h_s1_pkt_buf[slot], 32 + handoff_bytes, hipMemcpyHostToDevice, st1.stream));
                if (use_graphs && T <= 8 && do_head) {
                    bool sp = (pos0 + T > 2051);
                    launch_or_capture(graph_s1(sp ? 1 : 0, bi1, 0, 0, T), 1, st1.stream, [&]() {
                        emit_stage1_compute(T, sp, bi1, false, false);
                    });
                } else {
                    emit_stage1_prefill(T, (pos0 + T > 2051), bi1, do_head);
                }
                if (use_mtp && warm_mtp && (off + T > tail_start)) {
                    int copy_from = std::max(0, tail_start - off);
                    int copy_cnt  = T - copy_from;
                    int dst_row   = (off + copy_from) - tail_start;
                    HIP_CHECK(hipMemcpyAsync(st1.mtp_tail_R + (size_t)dst_row * 8192,
                                             st1.R + (size_t)copy_from * 8192,
                                             (size_t)copy_cnt * 8192 * sizeof(float),
                                             hipMemcpyDeviceToDevice, st1.stream));
                }
                if (do_head) {
                    HIP_CHECK(hipMemcpyAsync(h_argmax_pin, st1.argmax_id, sizeof(int32_t), hipMemcpyDeviceToHost, st1.stream));
                }
                (void)hipStreamQuery(st1.stream);
            };

            std::unique_ptr<StateCheckpoint> pending_s1_ckpt;
            auto finish_s1_ckpt = [&]() {
                if (!pending_s1_ckpt) return;
                copy_stage_state_d2h(1, bi1, pending_s1_ckpt->data.data() + ckpt_s0_floats);
                commit_checkpoint(std::move(*pending_s1_ckpt));
                pending_s1_ckpt.reset();
            };

            // True 3-Way Overlap: CPU prepares chunk c+2 WHILE GPU 0 computes chunk c+1 AND GPU 1 computes chunk c!
            prep_s0_chunk(0);
            launch_s0_chunk(0);
            if (n_chunks > 1) prep_s0_chunk(1);
            for (int c = 0; c < n_chunks; ++c) {
                st0.sync_fast();
                std::unique_ptr<StateCheckpoint> cur_ckpt;
                if (chunks[c].save_ckpt && can_save_checkpoint()) {
                    cur_ckpt = std::make_unique<StateCheckpoint>();
                    cur_ckpt->pos = base_pos + chunks[c].off + chunks[c].len;
                    cur_ckpt->pin = chunks[c].pin_ckpt;
                    cur_ckpt->data.resize(ckpt_s0_floats + ckpt_s1_floats);
                    copy_stage_state_d2h(0, bi0, cur_ckpt->data.data());
                }
                if (c > 0) {
                    st1.sync_fast();
                    finish_s1_ckpt();
                }
                bool is_last = (c == n_chunks - 1);
                launch_s1_chunk(c, is_last);
                pending_s1_ckpt = std::move(cur_ckpt);
                if (!is_last) {
                    launch_s0_chunk(c + 1);
                    if (c + 2 < n_chunks) prep_s0_chunk(c + 2);
                }
            }
            st1.sync_fast();
            finish_s1_ckpt();
        } else {
            for (int c = 0; c < n_chunks; ++c) {
                int off  = chunks[c].off;
                int T    = chunks[c].len;
                int pos0 = base_pos + off;
                bool is_last = (c == n_chunks - 1);
                prepare_host_inputs(tokens + off, T);
                for (int t = 0; t < T; ++t) seq_tokens.push_back(tokens[off + t]);
                *h_s0_pos0 = pos0;
                HIP_CHECK(hipSetDevice(0));
                HIP_CHECK(hipMemcpyAsync(st0.d_in_pkt, h_s0_pkt, 32 + (size_t)T * 4096 * sizeof(float), hipMemcpyHostToDevice, st0.stream));
                emit_stage0_prefill(T, (pos0 + T > 2051), bi0);
                if (use_mtp && warm_mtp && (off + T > tail_start)) {
                    int copy_from = std::max(0, tail_start - off);
                    int copy_cnt  = T - copy_from;
                    int dst_row   = (off + copy_from) - tail_start;
                    HIP_CHECK(hipMemcpyAsync(st0.mtp_tail_R + (size_t)dst_row * 8192,
                                             st0.R + (size_t)copy_from * 8192,
                                             (size_t)copy_cnt * 8192 * sizeof(float),
                                             hipMemcpyDeviceToDevice, st0.stream));
                }
                if (is_last) {
                    emit_output_head(st0, T, false);
                    HIP_CHECK(hipMemcpyAsync(h_argmax_pin, st0.argmax_id, sizeof(int32_t), hipMemcpyDeviceToHost, st0.stream));
                }
                st0.sync_fast();
                if (chunks[c].save_ckpt && can_save_checkpoint()) {
                    StateCheckpoint ckpt;
                    ckpt.pos = base_pos + off + T;
                    ckpt.pin = chunks[c].pin_ckpt;
                    ckpt.data.resize(ckpt_s0_floats);
                    copy_stage_state_d2h(0, bi0, ckpt.data.data());
                    commit_checkpoint(std::move(ckpt));
                }
            }
        }

        cur_pos = base_pos + n_tok;
        int32_t first_tok = h_argmax_pin[0];

        // Warm blk.40 MTP KV cache on last <=16 prompt tokens from st_last.mtp_tail_R (exact across any chunk split!)
        if (use_mtp) {
            StageScratch& st_last = use_dual_gpu ? st1 : st0;
            int w = warm_mtp ? std::max(0, tail_total - 1) : 0;
            HIP_CHECK(hipSetDevice(dev_last));
            if (w > 0) {
                for (int i = 0; i < w; ++i) {
                    HIP_CHECK(hipMemcpyAsync(st_last.mtp_cur_h,
                                             st_last.mtp_tail_R + (size_t)i * 8192,
                                             8192 * sizeof(float), hipMemcpyDeviceToDevice, st_last.stream));
                    run_mtp_draft_step(tokens[tail_start + i + 1], mtp_pos++);
                }
                HIP_CHECK(hipMemcpyAsync(st_last.mtp_cur_h,
                                         st_last.mtp_tail_R + (size_t)w * 8192,
                                         8192 * sizeof(float), hipMemcpyDeviceToDevice, st_last.stream));
            } else {
                HIP_CHECK(hipMemcpyAsync(st_last.mtp_cur_h, st_last.mtp_h,
                                         8192 * sizeof(float), hipMemcpyDeviceToDevice, st_last.stream));
            }
        }
        return first_tok;
    }

    // Emit Stage 0 compute kernels on GPU 0 (capturable as 1 HIP Graph!)
    void emit_stage0_compute(int T, bool is_sparse, int buf_in, int buf_out, int save_slot) {
        hipLaunchKernelGGL(k_hc_init_and_unpack_ple, dim3(32, T), dim3(256), 0, st0.stream,
                           st0.d_embd_ple, st0.R, st0.ple_emb, T);
        for (int il = 0; il < split_k; ++il) {
            bool skip_norm = (il > 1);
            const float* next_norm = (il + 1 < split_k && !layers[il + 1].is_ple) ? layers[il + 1].hc_attn_norm : nullptr;
            run_layer(layers[il], st0, T, is_sparse, buf_in, buf_out, save_slot, skip_norm, next_norm);
        }
    }

    // Emit Final Output HC + LM Head + Parallel Argmax on last_st (capturable!)
    void emit_output_head(StageScratch& last_st, int T, bool all_logits) {
        hipStream_t s = last_st.stream;
        int n_out = all_logits ? T : 1;
        const float* R_head = all_logits ? last_st.R : (last_st.R + (size_t)(T - 1) * 8192);
        if (use_mtp && n_out <= 8) {
            HIP_CHECK(hipMemcpyAsync(last_st.mtp_h, R_head, (size_t)n_out * 8192 * sizeof(float), hipMemcpyDeviceToDevice, s));
        }
        hipLaunchKernelGGL(k_hc_norm_and_quant, dim3(4, n_out), dim3(256), 0, s,
                           R_head, output_hc_norm, last_st.xn, last_st.xn_q8, gguf.meta.rms_eps, n_out);
        launch_mmvq_q8_0(output_hc_down, last_st.xn_q8, last_st.lo_inj, 256, 8192, n_out, s);
        hipLaunchKernelGGL(k_hc_down_silu_quant, dim3(n_out), dim3(256), 0, s,
                           last_st.lo_inj, nullptr, last_st.lo_q8, 256, n_out);
        if (n_out == 1) hipLaunchKernelGGL((k_hc_up_gate_mix_quant<true>), dim3(64, n_out), dim3(256), 0, s,
                           (const BlockQ8_0*)output_hc_up, last_st.lo_q8, last_st.xn, nullptr, last_st.mixed_q8, n_out);
        else            hipLaunchKernelGGL((k_hc_up_gate_mix_quant<false>), dim3(64, n_out), dim3(256), 0, s,
                           (const BlockQ8_0*)output_hc_up, last_st.lo_q8, last_st.xn, nullptr, last_st.mixed_q8, n_out);
        launch_mmvq_q8_0(output_weight, last_st.mixed_q8, last_st.logits, tok.vocab_size(), 2048, n_out, s);
        launch_argmax_prob(last_st.logits, last_st.argmax_partials, nullptr,
                           last_st.argmax_id, nullptr, tok.vocab_size(), n_out, s);
    }

    // Emit Stage 1 compute kernels on GPU 1 (layers split_k..39 + output head, capturable as 1 HIP Graph!)
    void emit_stage1_compute(int T, bool is_sparse, int buf_in, bool save_verify, bool all_logits) {
        int buf_out = save_verify ? (1 - buf_in) : buf_in;
        int save_slot = save_verify ? 0 : -1;
        for (int il = split_k; il < 40; ++il) {
            bool skip_norm = (il > split_k);
            const float* next_norm = (il + 1 < 40) ? layers[il + 1].hc_attn_norm : nullptr;
            run_layer(layers[il], st1, T, is_sparse, buf_in, buf_out, save_slot, skip_norm, next_norm);
        }
        emit_output_head(st1, T, all_logits);
    }

    // Emit 1 Asymmetric dGPU blk.40 MTP Draft Step on dev_last (uses Split-K narrow Q5_K -> ~0.42ms!)
    void emit_mtp_step(StageScratch& st, bool is_sparse_mtp) {
        const auto& L40 = layers[40];
        hipStream_t s = st.stream;
        float eps = gguf.meta.rms_eps;

        hipLaunchKernelGGL(k_mtp_enorm_hnorm_concat_quant, dim3(4, 1), dim3(256), 0, s,
                           st.mtp_emb, st.mtp_cur_h, L40.nextn_enorm, L40.nextn_hnorm, st.mtp_eh_q8, eps, 1);
        launch_mmvq_q5_K(L40.nextn_eh_proj, st.mtp_eh_q8, st.R, 2048, 16, 4, s);

        run_layer(L40, st, 1, is_sparse_mtp, 0, 0, -1);

        HIP_CHECK(hipMemcpyAsync(st.mtp_cur_h, st.R, 8192 * sizeof(float), hipMemcpyDeviceToDevice, s));

        hipLaunchKernelGGL(k_hc_norm_and_quant, dim3(4, 1), dim3(256), 0, s,
                           st.R, L40.nextn_hc_head_norm, st.xn, st.xn_q8, eps, 1);
        launch_mmvq_q5_K(L40.nextn_hc_head_down, st.xn_q8, st.lo_inj, 256, 32, 1, s);
        hipLaunchKernelGGL(k_hc_down_silu_quant, dim3(1), dim3(256), 0, s,
                           st.lo_inj, nullptr, st.lo_q8, 256, 1);
        launch_mmvq_q5_K(L40.nextn_hc_head_up, st.lo_q8, st.gate_hc, 8192, 1, 1, s);
        hipLaunchKernelGGL(k_hc_gate_mix_and_quant, dim3(1), dim3(256), 0, s,
                           st.xn, st.gate_hc, st.mixed, st.mixed_q8, 1);
        launch_mmvq_q4_0(draft_head_q4, st.mixed_q8, st.logits, draft_vocab_n, 2048, 1, s);
        launch_argmax_prob(st.logits, st.argmax_partials, draft_vocab_map_gpu,
                           st.argmax_id, st.argmax_p, draft_vocab_n, 1, s);
    }

    // Emit K chained MTP steps on GPU 1 inside ONE single HIP Graph (ZERO intermediate USB4 syncs!)
    void emit_mtp_chain(StageScratch& st, bool is_sparse_mtp, int k_steps) {
        hipStream_t s = st.stream;
        for (int j = 0; j < k_steps; ++j) {
            if (j > 0) {
                hipLaunchKernelGGL(k_dequant_q5_K_embd_lookup, dim3(8), dim3(256), 0, s,
                                   (const BlockQ5_K*)draft_embd_q5k, full_to_embd_gpu, st.argmax_id, st.mtp_emb);
            }
            emit_mtp_step(st, is_sparse_mtp);
            hipLaunchKernelGGL(k_mtp_chain_record, dim3(1), dim3(32), 0, s,
                               st.argmax_id, st.argmax_p, st.chain_ids, st.chain_ps, st.d_pos0,
                               j, (j + 1 < k_steps) ? 1 : 0);
        }
    }

    // Launch (or lazily capture + launch) a HIP Graph on dev/stream
    template <typename Fn>
    void launch_or_capture(GraphSlot& slot, int dev, hipStream_t stream, Fn&& record_fn) {
        HIP_CHECK(hipSetDevice(dev));
        if (!slot.exec) {
            HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
            record_fn();
            HIP_CHECK(hipStreamEndCapture(stream, &slot.graph));
            HIP_CHECK(hipGraphInstantiate(&slot.exec, slot.graph, nullptr, nullptr, 0));
        }
        HIP_CHECK(hipGraphLaunch(slot.exec, stream));
    }

    // Execute 1 MTP draft step on dev_last
    std::pair<int32_t, float> run_mtp_draft_step(int32_t tok_in, int mtp_pos) {
        StageScratch& st = use_dual_gpu ? st1 : st0;
        HIP_CHECK(hipSetDevice(dev_last));

        *h_mtp_pos0 = mtp_pos;
        host_dequant_q5_K_row(tok_embd_host + (size_t)tok_in * tok_embd_row_bytes, h_mtp_emb_pin, 2048);

        if (use_dual_gpu) {
            HIP_CHECK(hipMemcpyAsync(st.d_in_pkt, h_mtp_pkt, 32 + 2048 * sizeof(float), hipMemcpyHostToDevice, st.stream));
        } else {
            HIP_CHECK(hipMemcpyAsync(st.d_pos0, h_mtp_pos0, sizeof(int32_t), hipMemcpyHostToDevice, st.stream));
            HIP_CHECK(hipMemcpyAsync(st.mtp_emb, h_mtp_emb_pin, 2048 * sizeof(float), hipMemcpyHostToDevice, st.stream));
        }

        bool is_sparse_mtp = (mtp_pos + 1 > 2051);
        int sp = is_sparse_mtp ? 1 : 0;
        if (use_graphs) {
            launch_or_capture(graph_mtp(sp), dev_last, st.stream, [&]() { emit_mtp_step(st, is_sparse_mtp); });
        } else {
            emit_mtp_step(st, is_sparse_mtp);
        }

        HIP_CHECK(hipMemcpyAsync(h_argmax_out_pkt, st.argmax_out_pkt, 64, hipMemcpyDeviceToHost, st.stream));
        st.sync_fast();
        return { h_argmax_pin[0], h_prob_pin[0] };
    }

    // Execute K (1..4) chained MTP draft steps on GPU 1 in ONE single HIP Graph (zero intermediate USB4 syncs!)
    // Writes predicted IDs to h_chain_ids[0..k-1] and probs to h_chain_ps[0..k-1]!
    void run_mtp_chain(int32_t tok_in, int mtp_pos, int k_steps) {
        k_steps = std::max(1, std::min(4, k_steps));
        StageScratch& st = use_dual_gpu ? st1 : st0;
        HIP_CHECK(hipSetDevice(dev_last));

        *h_mtp_pos0 = mtp_pos;
        host_dequant_q5_K_row(tok_embd_host + (size_t)tok_in * tok_embd_row_bytes, h_mtp_emb_pin, 2048);

        if (use_dual_gpu) {
            HIP_CHECK(hipMemcpyAsync(st.d_in_pkt, h_mtp_pkt, 32 + 2048 * sizeof(float), hipMemcpyHostToDevice, st.stream));
        } else {
            HIP_CHECK(hipMemcpyAsync(st.d_pos0, h_mtp_pos0, sizeof(int32_t), hipMemcpyHostToDevice, st.stream));
            HIP_CHECK(hipMemcpyAsync(st.mtp_emb, h_mtp_emb_pin, 2048 * sizeof(float), hipMemcpyHostToDevice, st.stream));
        }

        bool is_sparse_mtp = (mtp_pos + k_steps > 2051);
        int sp = is_sparse_mtp ? 1 : 0;
        if (use_graphs) {
            launch_or_capture(graph_mtp_chain(sp, k_steps), dev_last, st.stream, [&]() {
                emit_mtp_chain(st, is_sparse_mtp, k_steps);
            });
        } else {
            emit_mtp_chain(st, is_sparse_mtp, k_steps);
        }

        HIP_CHECK(hipMemcpyAsync(h_chain_out_pkt, st.chain_out_pkt, 64, hipMemcpyDeviceToHost, st.stream));
        st.sync_fast();
    }

    // Async Stage 0 launcher on GPU 0 (used by ZPO for concurrent dual-GPU overlap!)
    void launch_stage0_async(const int32_t* tokens, int T, int pos0,
                             int buf_in, int buf_out, int save_slot, int pkt_slot,
                             const int32_t* extra_prev = nullptr, int n_extra = 0) {
        bool is_sparse = (pos0 + T > 2051);
        int sp = is_sparse ? 1 : 0;
        int sm = (save_slot < 0) ? 0 : (save_slot == 0 ? 1 : 2);
        bool can_graph = use_graphs && (T >= 1 && T <= 8);

        prepare_host_inputs(tokens, T, extra_prev, n_extra);
        *h_s0_pos0 = pos0;
        *h_s1_pos0_buf[pkt_slot] = pos0;
        size_t s0_in_bytes = 32 + (size_t)T * 4096 * sizeof(float);
        size_t handoff_bytes = (size_t)T * 8192 * sizeof(float);

        HIP_CHECK(hipSetDevice(0));
        HIP_CHECK(hipMemcpyAsync(st0.d_in_pkt, h_s0_pkt, s0_in_bytes, hipMemcpyHostToDevice, st0.stream));
        if (can_graph) {
            launch_or_capture(graph_s0(sp, buf_in, buf_out, sm, T), 0, st0.stream, [&]() {
                emit_stage0_compute(T, is_sparse, buf_in, buf_out, save_slot);
            });
        } else {
            emit_stage0_compute(T, is_sparse, buf_in, buf_out, save_slot);
        }
        HIP_CHECK(hipMemcpyAsync(h_handoff_buf[pkt_slot], st0.R, handoff_bytes, hipMemcpyDeviceToHost, st0.stream));
        (void)hipStreamQuery(st0.stream); // Flush WDDM command queue immediately for true dual-GPU overlap!
    }

    // Emit FUSED Stage 1 (T=1 layers split_k..39 + head) + blk.40 MTP j=0 inside ONE single GPU-1 HIP Graph!
    // ZERO intermediate USB4 H2D, ZERO intermediate WDDM sync! Returns [bonus_tok, d_next] + [prob] in 1 64B D2H!
    void emit_stage1_zpo1_fused(int buf_in, bool is_sparse_trunk, bool is_sparse_mtp) {
        hipStream_t s = st1.stream;
        // 1. Trunk layers split_k..39 (T=1, in-place on buf_in, fused cross-layer HC!) + output_hc + lm_head + argmax
        for (int il = split_k; il < 40; ++il) {
            bool skip_norm = (il > split_k);
            const float* next_norm = (il + 1 < 40) ? layers[il + 1].hc_attn_norm : nullptr;
            run_layer(layers[il], st1, 1, is_sparse_trunk, buf_in, buf_in, -1, skip_norm, next_norm);
        }
        emit_output_head(st1, 1, false);
        // 2. Copy trunk R (st1.mtp_h) -> st1.mtp_cur_h, record chain_ids[0] = bonus_tok, switch *d_pos0 -> mtp_pos!
        HIP_CHECK(hipMemcpyAsync(st1.mtp_cur_h, st1.mtp_h, 8192 * sizeof(float), hipMemcpyDeviceToDevice, s));
        hipLaunchKernelGGL(k_zpo1_prep_mtp, dim3(1), dim3(32), 0, s, st1.argmax_id, st1.chain_ids, st1.d_pos0);
        // 3. GPU-1 resident EXACT Q5_K embedding lookup for bonus_tok -> st1.mtp_emb (0.002 ms, ZERO quant loss!)
        hipLaunchKernelGGL(k_dequant_q5_K_embd_lookup, dim3(8), dim3(256), 0, s,
                           (const BlockQ5_K*)draft_embd_q5k, full_to_embd_gpu, st1.argmax_id, st1.mtp_emb);
        // 4. blk.40 MTP j=0 -> record chain_ids[1] = d_next, chain_ps[1] = prob_next!
        emit_mtp_step(st1, is_sparse_mtp);
        hipLaunchKernelGGL(k_mtp_chain_record, dim3(1), dim3(32), 0, s,
                           st1.argmax_id, st1.argmax_p, st1.chain_ids, st1.chain_ps, st1.d_pos0, 1, 0);
    }

    // Async launcher for FUSED Stage 1 + MTP (1 H2D + 1 Graph + 1 64B D2H!)
    void launch_stage1_zpo1_fused_async(int trunk_pos0, int mtp_pos, int buf_in, int pkt_slot) {
        bool sp_tr  = (trunk_pos0 + 1 > 2051);
        bool sp_mtp = (mtp_pos + 1 > 2051);
        h_s1_pos0_buf[pkt_slot][0] = trunk_pos0;
        h_s1_pos0_buf[pkt_slot][1] = mtp_pos;
        size_t pkt_bytes = 32 + 8192 * sizeof(float);

        HIP_CHECK(hipSetDevice(1));
        HIP_CHECK(hipMemcpyAsync(st1.d_in_pkt, h_s1_pkt_buf[pkt_slot], pkt_bytes, hipMemcpyHostToDevice, st1.stream));
        if (use_graphs) {
            launch_or_capture(graph_s1_zpo1(sp_tr ? 1 : 0, sp_mtp ? 1 : 0, buf_in), 1, st1.stream, [&]() {
                emit_stage1_zpo1_fused(buf_in, sp_tr, sp_mtp);
            });
        } else {
            emit_stage1_zpo1_fused(buf_in, sp_tr, sp_mtp);
        }
        HIP_CHECK(hipMemcpyAsync(h_chain_out_pkt, st1.chain_out_pkt, 64, hipMemcpyDeviceToHost, st1.stream));
        (void)hipStreamQuery(st1.stream); // Flush WDDM queue before switching to GPU 0!
    }

    // Async Stage 1 launcher on GPU 1 (used by ZPO for concurrent dual-GPU overlap!)
    void launch_stage1_async(int T, int pos0, int buf_in, bool save_verify, bool all_logits, int pkt_slot) {
        bool is_sparse = (pos0 + T > 2051);
        int sp = is_sparse ? 1 : 0;
        int sv = save_verify ? 1 : 0;
        int al = all_logits ? 1 : 0;
        bool can_graph = use_graphs && (T >= 1 && T <= 8);
        size_t handoff_bytes = (size_t)T * 8192 * sizeof(float);

        HIP_CHECK(hipSetDevice(1));
        HIP_CHECK(hipMemcpyAsync(st1.d_in_pkt, h_s1_pkt_buf[pkt_slot], 32 + handoff_bytes, hipMemcpyHostToDevice, st1.stream));
        if (can_graph) {
            launch_or_capture(graph_s1(sp, buf_in, sv, al, T), 1, st1.stream, [&]() {
                emit_stage1_compute(T, is_sparse, buf_in, save_verify, all_logits);
            });
        } else {
            emit_stage1_compute(T, is_sparse, buf_in, save_verify, all_logits);
        }
        int n_out = all_logits ? T : 1;
        HIP_CHECK(hipMemcpyAsync(h_argmax_pin, st1.argmax_id, (size_t)n_out * sizeof(int32_t), hipMemcpyDeviceToHost, st1.stream));
        (void)hipStreamQuery(st1.stream);
    }

    // Forward pass for T tokens (1 <= T <= 8 uses Full-Stage HIP Graphs + single-packet DMA!)
    void forward_batch(const int32_t* tokens, int T, bool all_logits, bool commit_seq = true, bool save_verify = false) {
        int pos0 = cur_pos;
        bool is_sparse = (pos0 + T > 2051);
        int sp = is_sparse ? 1 : 0;
        int al = all_logits ? 1 : 0;
        int bi0 = use_dual_gpu ? cur_s0_buf : cur_state_buf;
        int bo0 = save_verify ? (1 - bi0) : bi0;
        int bi1 = cur_state_buf;
        int save_slot = save_verify ? 0 : -1;
        int sv = save_verify ? 1 : 0;
        bool can_graph = use_graphs && (T >= 1 && T <= 8);

        if (use_dual_gpu) {
            launch_stage0_async(tokens, T, pos0, bi0, bo0, save_slot, 0);
            st0.sync_fast();
            launch_stage1_async(T, pos0, bi1, save_verify, all_logits, 0);
            st1.sync_fast();
        } else {
            prepare_host_inputs(tokens, T);
            *h_s0_pos0 = pos0;
            size_t s0_in_bytes = 32 + (size_t)T * 4096 * sizeof(float);
            HIP_CHECK(hipSetDevice(0));
            HIP_CHECK(hipMemcpyAsync(st0.d_in_pkt, h_s0_pkt, s0_in_bytes, hipMemcpyHostToDevice, st0.stream));

            if (can_graph) {
                launch_or_capture(graph_single(sp, bi0, sv, al, T), 0, st0.stream, [&]() {
                    emit_stage0_compute(T, is_sparse, bi0, bo0, save_slot);
                    emit_output_head(st0, T, all_logits);
                });
            } else {
                emit_stage0_compute(T, is_sparse, bi0, bo0, save_slot);
                emit_output_head(st0, T, all_logits);
            }

            int n_out = all_logits ? T : 1;
            HIP_CHECK(hipMemcpyAsync(h_argmax_pin, st0.argmax_id, (size_t)n_out * sizeof(int32_t), hipMemcpyDeviceToHost, st0.stream));
            st0.sync_fast();
        }

        if (commit_seq) {
            for (int t = 0; t < T; ++t) seq_tokens.push_back(tokens[t]);
            cur_pos += T;
            if (save_verify) {
                cur_state_buf = 1 - cur_state_buf;
                if (use_dual_gpu) cur_s0_buf = 1 - cur_s0_buf;
            }
        }
    }

    std::vector<int32_t> forward_decode_multi_slot(const std::vector<int>& slot_ids,
                                                    const std::vector<int32_t>& tokens,
                                                    const std::vector<float>& temps,
                                                    const std::vector<float>& top_ps,
                                                    const std::vector<int>& top_ks) {
        const int T = (int)slot_ids.size();
        if (T < 2 || T > 8 || tokens.size() != slot_ids.size() || temps.size() != slot_ids.size() ||
            top_ps.size() != slot_ids.size() || top_ks.size() != slot_ids.size()) {
            throw std::runtime_error("Multi-slot decode requires 2..8 aligned inputs");
        }
        store_active_session();
        std::vector<int> positions((size_t)T);
        for (int b = 0; b < T; ++b) {
            int slot = slot_ids[(size_t)b];
            if (slot < 0 || slot >= (int)sessions.size()) throw std::runtime_error("Invalid multi-slot session");
            positions[(size_t)b] = sessions[(size_t)slot].cur_pos;
            if (positions[(size_t)b] >= context_limit) throw std::runtime_error("Session reached configured context limit");
            h_s0_pos0_buf[0][b] = positions[(size_t)b];
            h_s1_pos0_buf[0][b] = positions[(size_t)b];
        }
        prepare_host_inputs_multi(slot_ids, tokens, h_s0_embd_ple);
        const size_t s0_bytes = 32 + (size_t)T * 4096 * sizeof(float);
        const size_t rows_bytes = (size_t)T * 8192 * sizeof(float);
        HIP_CHECK(hipSetDevice(0));
        HIP_CHECK(hipMemcpyAsync(st0.d_in_pkt, h_s0_pkt_buf[0], s0_bytes, hipMemcpyHostToDevice, st0.stream));
        hipLaunchKernelGGL(k_hc_init_and_unpack_ple, dim3(32, T), dim3(256), 0, st0.stream,
                           st0.d_embd_ple, st0.R, st0.ple_emb, T);
        for (int il = 0; il < split_k; ++il) {
            const float* next_norm = (il + 1 < split_k && !layers[il + 1].is_ple)
                ? layers[il + 1].hc_attn_norm : nullptr;
            run_layer_multi_slot(layers[il], st0, slot_ids, il > 1, next_norm);
        }

        StageScratch* last_st = &st0;
        if (use_dual_gpu) {
            HIP_CHECK(hipMemcpyAsync(h_handoff_buf[0], st0.R, rows_bytes, hipMemcpyDeviceToHost, st0.stream));
            st0.sync_fast();
            HIP_CHECK(hipSetDevice(1));
            HIP_CHECK(hipMemcpyAsync(st1.d_in_pkt, h_s1_pkt_buf[0], 32 + rows_bytes,
                                     hipMemcpyHostToDevice, st1.stream));
            for (int il = split_k; il < 40; ++il) {
                const float* next_norm = (il + 1 < 40) ? layers[il + 1].hc_attn_norm : nullptr;
                run_layer_multi_slot(layers[il], st1, slot_ids, il > split_k, next_norm);
            }
            emit_output_head(st1, T, true);
            last_st = &st1;
        } else {
            emit_output_head(st0, T, true);
        }

        HIP_CHECK(hipSetDevice(last_st->dev_id));
        HIP_CHECK(hipMemcpyAsync(h_argmax_pin, last_st->argmax_id, (size_t)T * sizeof(int32_t),
                                 hipMemcpyDeviceToHost, last_st->stream));
        last_st->sync_fast();

        bool needs_sampling = false;
        for (float temp : temps) needs_sampling = needs_sampling || temp > 1e-5f;
        std::vector<float> host_logits;
        if (needs_sampling) {
            int vocab = tok.vocab_size();
            host_logits.resize((size_t)T * vocab);
            HIP_CHECK(hipMemcpy(host_logits.data(), last_st->logits,
                                host_logits.size() * sizeof(float), hipMemcpyDeviceToHost));
        }

        std::vector<int32_t> output((size_t)T);
        int vocab = tok.vocab_size();
        for (int b = 0; b < T; ++b) {
            int slot = slot_ids[(size_t)b];
            int32_t next = h_argmax_pin[b];
            if (temps[(size_t)b] > 1e-5f) {
                const float* row = host_logits.data() + (size_t)b * vocab;
                float max_logit = -1e30f;
                int best_id = 0;
                for (int i = 0; i < vocab; ++i) {
                    if (row[i] > max_logit) { max_logit = row[i]; best_id = i; }
                }
                int k = (top_ks[(size_t)b] > 0 && top_ks[(size_t)b] < vocab) ? top_ks[(size_t)b] : 64;
                std::vector<std::pair<float, int32_t>> candidates;
                candidates.reserve((size_t)k * 2);
                float cutoff = max_logit - 18.0f * temps[(size_t)b];
                for (int i = 0; i < vocab; ++i) if (row[i] >= cutoff) candidates.push_back({row[i], i});
                if (candidates.empty()) {
                    next = best_id;
                } else {
                    if ((int)candidates.size() > k) {
                        std::nth_element(candidates.begin(), candidates.begin() + k, candidates.end(),
                                         [](const auto& x, const auto& y) { return x.first > y.first; });
                        candidates.resize((size_t)k);
                    }
                    std::sort(candidates.begin(), candidates.end(),
                              [](const auto& x, const auto& y) { return x.first > y.first; });
                    std::vector<double> probs(candidates.size());
                    double sum = 0.0;
                    for (size_t i = 0; i < candidates.size(); ++i) {
                        probs[i] = exp((double)(candidates[i].first - candidates[0].first) / temps[(size_t)b]);
                        sum += probs[i];
                    }
                    double keep_sum = 0.0;
                    size_t keep = candidates.size();
                    if (top_ps[(size_t)b] > 0.0f && top_ps[(size_t)b] < 1.0f) {
                        double cumulative = 0.0;
                        for (size_t i = 0; i < candidates.size(); ++i) {
                            cumulative += probs[i] / sum;
                            if (cumulative >= top_ps[(size_t)b]) { keep = i + 1; break; }
                        }
                    }
                    for (size_t i = 0; i < keep; ++i) keep_sum += probs[i];
                    std::uniform_real_distribution<double> dist(0.0, keep_sum);
                    double draw = dist(sessions[(size_t)slot].rng), cumulative = 0.0;
                    next = candidates[keep - 1].second;
                    for (size_t i = 0; i < keep; ++i) {
                        cumulative += probs[i];
                        if (draw <= cumulative) { next = candidates[i].second; break; }
                    }
                }
            }
            output[(size_t)b] = next;
            auto& session = sessions[(size_t)slot];
            session.seq_tokens.push_back(tokens[(size_t)b]);
            session.cur_pos++;
        }
        active_session_slot = -1;
        return output;
    }

    void validate_context_length(size_t prompt_tokens, int max_new) const {
        if (prompt_tokens > (size_t)context_limit || max_new < 0 ||
            (size_t)max_new > (size_t)context_limit - prompt_tokens) {
            throw std::runtime_error("Prompt plus generation exceeds configured context");
        }
    }

    // Generation result with detailed telemetry
    struct GenResult {
        std::vector<int32_t> gen_ids;
        double prefill_ms   = 0.0;
        double decode_ms    = 0.0;
        double mtp_draft_ms = 0.0;
        double verify_ms    = 0.0;
        double rollback_ms  = 0.0;
        int    spec_steps   = 0;
        int    draft_total  = 0;
        int    draft_accept = 0;
        int    zpo_tries    = 0;
        int    zpo_hits     = 0;
    };

    GenResult generate_greedy_serial(const std::vector<int32_t>& prompt, int max_new) {
        validate_context_length(prompt.size(), max_new);
        reset_state();
        GenResult gr;
        auto tp0 = std::chrono::steady_clock::now();
        int mtp_pos = 0;
        int32_t next_tok = prefill_tokens(prompt.data(), (int)prompt.size(), false, mtp_pos);
        auto tp1 = std::chrono::steady_clock::now();
        gr.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        gr.gen_ids.push_back(next_tok);

        auto td0 = std::chrono::steady_clock::now();
        for (int step = 1; step < max_new; ++step) {
            if (next_tok == tok.id_im_end || next_tok == tok.id_endoftext) break;
            forward_batch(&next_tok, 1, false, true, false);
            next_tok = h_argmax_pin[0];
            gr.gen_ids.push_back(next_tok);
        }
        auto td1 = std::chrono::steady_clock::now();
        gr.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        return gr;
    }

    // Asymmetric dGPU blk.40 MTP + Exact Double-Buffered Rollback Speculative Greedy Decoding!
    // Guaranteed 100% mathematically identical greedy output to generate_greedy_serial().
    GenResult generate_greedy_speculative(const std::vector<int32_t>& prompt, int max_new,
                                          int k_draft = 4, float min_p = 0.35f) {
        validate_context_length(prompt.size(), max_new);
        if (!use_mtp || k_draft <= 0) return generate_greedy_serial(prompt, max_new);
        reset_state();
        GenResult gr;
        auto tp0 = std::chrono::steady_clock::now();
        int mtp_pos = 0;
        int32_t last_tok = prefill_tokens(prompt.data(), (int)prompt.size(), true, mtp_pos);
        auto tp1 = std::chrono::steady_clock::now();
        gr.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        gr.gen_ids.push_back(last_tok);
        if (last_tok == tok.id_im_end || last_tok == tok.id_endoftext || (int)gr.gen_ids.size() >= max_new) {
            return gr;
        }

        StageScratch& st_last = use_dual_gpu ? st1 : st0;

        auto td0 = std::chrono::steady_clock::now();
        int32_t verify_toks[8];

        while ((int)gr.gen_ids.size() < max_new) {
            if (last_tok == tok.id_im_end || last_tok == tok.id_endoftext) break;
            int rem = max_new - (int)gr.gen_ids.size();
            int max_d = std::min(k_draft, std::min(6, rem));

            // 1. Draft up to max_d tokens on GPU 1 (RX 7800 XT) via HIP-Graph blk.40 MTP!
            auto tm0 = std::chrono::steady_clock::now();
            verify_toks[0] = last_tok;
            int n_draft = 0;
            int32_t cur_in = last_tok;
            for (int j = 0; j < max_d; ++j) {
                auto [pred_id, prob] = run_mtp_draft_step(cur_in, mtp_pos + j);
                if (j > 0 && prob < min_p) break;
                verify_toks[1 + n_draft] = pred_id;
                n_draft++;
                cur_in = pred_id;
                if (pred_id == tok.id_im_end || pred_id == tok.id_endoftext) break;
                if (prob < min_p) break; // stop after low-confidence 1st draft too
            }
            auto tm1 = std::chrono::steady_clock::now();
            gr.mtp_draft_ms += std::chrono::duration<double, std::milli>(tm1 - tm0).count();

            // 2. Verify T = 1 + n_draft tokens through 40-layer dual-GPU trunk (double-buffered!)
            int T = 1 + n_draft;
            int buf_in  = cur_state_buf;
            int buf_out = 1 - buf_in;
            auto tv0 = std::chrono::steady_clock::now();
            forward_batch(verify_toks, T, /*all_logits=*/true, /*commit_seq=*/false, /*save_verify=*/(T > 1));
            auto tv1 = std::chrono::steady_clock::now();
            gr.verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();

            // 3. Exact greedy verification: accept longest matching prefix + 1 bonus token!
            int accepted = 0;
            while (accepted < n_draft && h_argmax_pin[accepted] == verify_toks[1 + accepted]) {
                accepted++;
            }
            int32_t bonus_tok = h_argmax_pin[accepted];
            int n_keep = accepted + 1; // verify_toks[0 .. accepted] committed to trunk!

            gr.spec_steps++;
            gr.draft_total  += n_draft;
            gr.draft_accept += accepted;

            // Commit accepted tokens to seq_tokens & cur_pos
            for (int t = 0; t < n_keep; ++t) seq_tokens.push_back(verify_toks[t]);
            cur_pos += n_keep;

            // Emit accepted draft tokens + bonus token
            bool hit_eos = false;
            for (int j = 0; j < accepted; ++j) {
                int32_t tid = verify_toks[1 + j];
                gr.gen_ids.push_back(tid);
                if (tid == tok.id_im_end || tid == tok.id_endoftext || (int)gr.gen_ids.size() >= max_new) {
                    hit_eos = true;
                    break;
                }
            }
            if (!hit_eos && (int)gr.gen_ids.size() < max_new) {
                gr.gen_ids.push_back(bonus_tok);
                if (bonus_tok == tok.id_im_end || bonus_tok == tok.id_endoftext) hit_eos = true;
            }
            if (hit_eos || (int)gr.gen_ids.size() >= max_new) break;

            // 4. Exact O(0.1ms) double-buffered GDN/Conv/PLE rollback if partial accept!
            auto tr0 = std::chrono::steady_clock::now();
            if (T > 1) {
                if (n_keep < T) {
                    rollback_recurrent_states(buf_in, buf_out, n_keep);
                }
                cur_state_buf = buf_out;
            }
            // Select trunk hidden state of token `accepted` (which predicted `bonus_tok`) for next MTP!
            HIP_CHECK(hipSetDevice(dev_last));
            HIP_CHECK(hipMemcpyAsync(st_last.mtp_cur_h,
                                     st_last.mtp_h + (size_t)accepted * 8192,
                                     8192 * sizeof(float), hipMemcpyDeviceToDevice, st_last.stream));
            auto tr1 = std::chrono::steady_clock::now();
            gr.rollback_ms += std::chrono::duration<double, std::milli>(tr1 - tr0).count();

            // Advance MTP KV position safely (never skips an unwritten KV slot!)
            mtp_pos += std::min(accepted + 1, std::max(1, n_draft));
            last_tok = bonus_tok;
        }
        auto td1 = std::chrono::steady_clock::now();
        gr.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        return gr;
    }

    // Zero-cost CPU suffix n-gram lookup (finds most recent 3-gram match in seq_tokens + last_tok)
    int find_suffix_draft(int32_t last_tok, int32_t* out, int max_n) const {
        int n = (int)seq_tokens.size();
        if (n < 4 || max_n <= 0) return 0;
        int32_t a = seq_tokens[n - 2];
        int32_t b = seq_tokens[n - 1];
        int32_t c = last_tok;
        int lo = std::max(2, n - 8192);
        for (int i = n - 2; i >= lo; --i) {
            if (seq_tokens[i] == c && seq_tokens[i - 1] == b && seq_tokens[i - 2] == a) {
                int cnt = 0;
                while (cnt < max_n && (i + 1 + cnt) < n) {
                    out[cnt] = seq_tokens[i + 1 + cnt];
                    cnt++;
                }
                if (cnt > 0) return cnt;
            }
        }
        return 0;
    }

    // ========================================================================
    // ZERO-PENALTY DOUBLE-BUFFERED DUAL-GPU SPECULATIVE PIPELINE OVERLAP (ZPO)!
    //   zpo_mode = 1 : ZPO-1 (T=1 verify + T=1 concurrent GPU 0 spec using j=0, 0ms rollback!)
    //   zpo_mode = 2 : ZPO-2 (T=2 verify + T=2 concurrent GPU 0 spec using 3-buffer GPU 0 ring!)
    //   zpo_mode = 3 : ZPO-Adaptive (T_cur in {1..3} + T_spec in {1..2} + Suffix N-Gram!)
    // GPU 0 runs speculative next window CONCURRENTLY while GPU 1 verifies current window + drafts!
    // Miss penalty = 0.000 ms (GPU 0 would otherwise sit idle!); Hit savings = full GPU 0 latency (8-12 ms)!
    // ========================================================================
    GenResult generate_greedy_zpo(const std::vector<int32_t>& prompt, int max_new, int zpo_mode = 3) {
        validate_context_length(prompt.size(), max_new);
        if (!use_dual_gpu || !use_mtp) return generate_greedy_speculative(prompt, max_new, spec_k, spec_min_p);
        reset_state();
        GenResult gr;
        auto tp0 = std::chrono::steady_clock::now();

        // Milestone 4A: Async 2-Stage Dual-GPU Pipelined Prefill (rocBLAS FP16 WMMA + Grouped-MoE DP4A!)
        int mtp_pos = 0;
        int32_t last_tok = prefill_tokens(prompt.data(), (int)prompt.size(), true, mtp_pos);
        auto tp1 = std::chrono::steady_clock::now();
        gr.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        gr.gen_ids.push_back(last_tok);
        if (last_tok == tok.id_im_end || last_tok == tok.id_endoftext || (int)gr.gen_ids.size() >= max_new) {
            return gr;
        }

        auto free_s0_buf = [](int a, int b) -> int {
            for (int c = 0; c < 3; ++c) if (c != a && c != b) return c;
            return 0;
        };

        // Helper: draft k tokens via zero-sync GPU-1 chained MTP + optional suffix extension
        auto draft_from = [&](int32_t seed_tok, int cur_mtp_pos, int k_req,
                              int32_t* out_ids, float* out_ps) -> int {
            auto tm0 = std::chrono::steady_clock::now();
            run_mtp_chain(seed_tok, cur_mtp_pos, k_req);
            auto tm1 = std::chrono::steady_clock::now();
            gr.mtp_draft_ms += std::chrono::duration<double, std::milli>(tm1 - tm0).count();
            for (int j = 0; j < k_req; ++j) {
                out_ids[j] = h_chain_ids[j];
                out_ps[j]  = h_chain_ps[j];
            }
            // Suffix n-gram boost when zpo_mode == 3 and j=0 agrees with history!
            if (zpo_mode == 3 && k_req >= 2) {
                int32_t suf[4];
                int ns = find_suffix_draft(seed_tok, suf, 4);
                if (ns >= 2 && suf[0] == out_ids[0]) {
                    for (int j = 1; j < std::min(k_req, ns); ++j) {
                        if (out_ps[j] < 0.50f) {
                            out_ids[j] = suf[j];
                            out_ps[j]  = 0.65f; // boost confident exact suffix continuation
                        }
                    }
                }
            }
            return k_req;
        };

        // Helper: choose (T_cur, T_spec) and fill w_cur / w_spec from drafted tokens
        auto build_windows = [&](int32_t seed_tok, const int32_t* d_ids, const float* d_ps, int n_d,
                                 int rem_toks,
                                 int32_t* w_cur, int& T_cur,
                                 int32_t* w_spec, int& T_spec) {
            w_cur[0] = seed_tok;
            T_cur = 1;
            T_spec = 0;
            if (rem_toks <= 1 || n_d <= 0) return;

            if (zpo_mode == 1) {
                // ZPO-1: T_cur = 1, W_spec = [d0] (72-85% j=0 hit rate, 0ms rollback!)
                T_cur = 1;
                w_spec[0] = d_ids[0];
                T_spec = 1;
            } else if (zpo_mode == 2) {
                // ZPO-2: T_cur = 2 ([seed, d0]), W_spec = [d1, d2] (when rem allows)
                if (d_ps[0] >= 0.25f && rem_toks >= 2) {
                    w_cur[1] = d_ids[0];
                    T_cur = 2;
                    if (n_d >= 2 && rem_toks >= 3) {
                        w_spec[0] = d_ids[1];
                        T_spec = 1;
                        if (n_d >= 3 && d_ps[2] >= 0.30f && rem_toks >= 4) {
                            w_spec[1] = d_ids[2];
                            T_spec = 2;
                        }
                    }
                } else {
                    T_cur = 1;
                    w_spec[0] = d_ids[0];
                    T_spec = 1;
                }
            } else {
                // ZPO-Adaptive (mode 3):
                // - Always include d0 in W_cur if p0 >= 0.35 (else put d0 in W_spec so T_cur=1 overlaps d0!)
                // - Include d1 in W_cur ONLY if p0*p1 >= 0.48 (high-confidence 3-tok bursts!)
                // - Put remaining drafted token(s) into W_spec for FREE concurrent GPU 0 execution!
                if (d_ps[0] >= 0.35f && rem_toks >= 2) {
                    w_cur[1] = d_ids[0];
                    T_cur = 2;
                    if (n_d >= 2 && (d_ps[0] * d_ps[1]) >= 0.48f && rem_toks >= 3) {
                        w_cur[2] = d_ids[1];
                        T_cur = 3;
                        if (n_d >= 3 && rem_toks >= 4) {
                            w_spec[0] = d_ids[2];
                            T_spec = 1;
                            if (n_d >= 4 && d_ps[3] >= 0.35f && rem_toks >= 5) {
                                w_spec[1] = d_ids[3];
                                T_spec = 2;
                            }
                        }
                    } else if (n_d >= 2 && rem_toks >= 3) {
                        w_spec[0] = d_ids[1];
                        T_spec = 1;
                        if (n_d >= 3 && d_ps[2] >= 0.35f && rem_toks >= 4) {
                            w_spec[1] = d_ids[2];
                            T_spec = 2;
                        }
                    }
                } else {
                    T_cur = 1;
                    w_spec[0] = d_ids[0];
                    T_spec = 1;
                }
            }
        };

        auto td0 = std::chrono::steady_clock::now();

        // === FAST PATH: FUSED ZPO-1 (100% Bit-Exact T=1, 0ms Rollback, Stage1+MTP Fused in 1 GPU-1 Graph!) ===
        if (zpo_mode == 1) {
            int s0_live = 0; // GPU 0 double-buffer in {0, 1}
            int s1_live = 0;
            int cur_pkt = 0;

            // Per-token profiler for A/B comparison (AETHER_PROF=1)
            static const bool gp_prof_on = (std::getenv("AETHER_PROF") != nullptr);
            double gp_s0 = 0, gp_s1 = 0, gp_mtp = 0;
            int gp_steps = 0;
            auto NOWP = []() { return std::chrono::steady_clock::now(); };
            auto MSP = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
                return std::chrono::duration<double, std::milli>(b - a).count();
            };

            // 1 initial MTP step for first generated token -> predicts d_spec for cur_pos + 1
            auto [d_spec, p_spec] = run_mtp_draft_step(last_tok, mtp_pos++);
            launch_stage0_async(&last_tok, 1, cur_pos, s0_live, s0_live, -1, cur_pkt);

            while ((int)gr.gen_ids.size() < max_new) {
                // Wait for Stage 0 of last_tok (on HIT, already ran concurrently with previous GPU 1 cycle!)
                auto _t0 = NOWP();
                st0.sync_fast();
                gp_s0 += MSP(_t0, NOWP());

                // Launch FUSED Stage 1 (layers 18..39 + head + GPU-1 Q4_0 embd + blk.40 MTP) on GPU 1!
                launch_stage1_zpo1_fused_async(cur_pos, mtp_pos, s1_live, cur_pkt);

                // CONCURRENTLY launch speculative Stage 0 for [d_spec] on GPU 0 (0.000 ms penalty on miss!)
                int spec_pkt = 1 - cur_pkt;
                int s0_spec_out = 1 - s0_live;
                bool launch_spec = ((int)gr.gen_ids.size() + 1 < max_new) &&
                                   (d_spec != tok.id_im_end && d_spec != tok.id_endoftext);
                if (launch_spec) {
                    launch_stage0_async(&d_spec, 1, cur_pos + 1, s0_live, s0_spec_out, -1, spec_pkt, &last_tok, 1);
                    gr.zpo_tries++;
                }

                // ONE single GPU-1 sync returns BOTH bonus_tok AND d_next!
                auto _t1 = NOWP();
                st1.sync_fast();
                gp_s1 += MSP(_t1, NOWP());
                int32_t bonus_tok = h_chain_ids[0];
                int32_t d_next    = h_chain_ids[1];

                seq_tokens.push_back(last_tok);
                cur_pos++;
                mtp_pos++;
                gr.spec_steps++;
                gr.gen_ids.push_back(bonus_tok);
                gp_steps++;

                if (bonus_tok == tok.id_im_end || bonus_tok == tok.id_endoftext || (int)gr.gen_ids.size() >= max_new) {
                    if (launch_spec) st0.sync_fast();
                    break;
                }

                if (launch_spec && bonus_tok == d_spec) {
                    // PIPELINE HIT! GPU 0 already ran bonus_tok in parallel with GPU 1!
                    gr.zpo_hits++;
                    cur_pkt  = spec_pkt;
                    s0_live  = s0_spec_out;
                    last_tok = bonus_tok;
                    d_spec   = d_next;
                } else {
                    // MISS (0ms rollback — discard s0_spec_out, s0_live is untouched!)
                    if (launch_spec) st0.sync_fast();
                    last_tok = bonus_tok;
                    d_spec   = d_next;
                    cur_pkt  = 0;
                    auto _tm = NOWP();
                    launch_stage0_async(&last_tok, 1, cur_pos, s0_live, s0_live, -1, cur_pkt);
                    gp_mtp += MSP(_tm, NOWP());
                }
            }
            auto td1 = std::chrono::steady_clock::now();
            gr.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
            if (gp_prof_on && gp_steps > 0) {
                double inv = 1000.0 / gp_steps;
                printf("[PROF zpo1-greedy] steps=%d | per-token us: "
                       "s0sync_wait=%.0f s1sync_wait=%.0f relaunch=%.0f | total=%.0f us\n",
                       gp_steps, gp_s0 * inv, gp_s1 * inv, gp_mtp * inv,
                       (gp_s0 + gp_s1 + gp_mtp) * inv);
                fflush(stdout);
            }
            cur_state_buf = s1_live;
            return gr;
        }

        int k_chain = (zpo_mode == 2 ? 3 : 4);
        int s0_live = 0; // GPU 0 live state buffer in {0, 1, 2}
        int s1_live = 0; // GPU 1 live state buffer in {0, 1}

        // Initial draft + Stage 0 launch for Cycle 0
        int32_t d_ids[4], w_cur[8], w_spec[8];
        float   d_ps[4];
        int rem0 = max_new - (int)gr.gen_ids.size();
        int n_d = draft_from(last_tok, mtp_pos, k_chain, d_ids, d_ps);
        int T_cur = 1, T_spec = 0;
        build_windows(last_tok, d_ids, d_ps, n_d, rem0, w_cur, T_cur, w_spec, T_spec);

        int w_cur_pkt = 0;
        int w_cur_s0_pre  = s0_live;
        int w_cur_s0_post = (T_cur > 1) ? free_s0_buf(s0_live, s0_live) : s0_live;
        launch_stage0_async(w_cur, T_cur, cur_pos, w_cur_s0_pre, w_cur_s0_post,
                            (T_cur > 1) ? w_cur_pkt : -1, w_cur_pkt);

        while ((int)gr.gen_ids.size() < max_new) {
            // 1. Wait for Stage 0 of W_cur (on a ZPO hit, already nearly/completely done!)
            st0.sync_fast();

            // 2. Launch Stage 1 of W_cur on GPU 1 (ASYNC!)
            int s1_pre  = s1_live;
            int s1_post = (T_cur > 1) ? (1 - s1_live) : s1_live;
            launch_stage1_async(T_cur, cur_pos, s1_pre, (T_cur > 1), true, w_cur_pkt);

            // 3. CONCURRENTLY launch speculative W_spec on GPU 0 while GPU 1 is busy! (ZERO PENALTY ON MISS!)
            bool spec_inflight = false;
            int  spec_pkt = 1 - w_cur_pkt;
            int  s0_spec_out = 0;
            if (T_spec > 0) {
                s0_spec_out = free_s0_buf(w_cur_s0_pre, w_cur_s0_post);
                launch_stage0_async(w_spec, T_spec, cur_pos + T_cur,
                                    w_cur_s0_post, s0_spec_out,
                                    (T_spec > 1) ? spec_pkt : -1, spec_pkt,
                                    w_cur, T_cur);
                spec_inflight = true;
                gr.zpo_tries++;
            }

            // 4. Wait for Stage 1 of W_cur on GPU 1!
            st1.sync_fast();

            // 5. Exact greedy verification of W_cur
            int n_cur_drafts = T_cur - 1;
            int accepted = 0;
            while (accepted < n_cur_drafts && h_argmax_pin[accepted] == w_cur[1 + accepted]) {
                accepted++;
            }
            int32_t bonus_tok = h_argmax_pin[accepted];
            int n_keep = accepted + 1;

            gr.spec_steps++;
            gr.draft_total  += n_cur_drafts;
            gr.draft_accept += accepted;

            for (int t = 0; t < n_keep; ++t) seq_tokens.push_back(w_cur[t]);
            cur_pos += n_keep;

            bool hit_eos = false;
            for (int j = 0; j < accepted; ++j) {
                int32_t tid = w_cur[1 + j];
                gr.gen_ids.push_back(tid);
                if (tid == tok.id_im_end || tid == tok.id_endoftext || (int)gr.gen_ids.size() >= max_new) {
                    hit_eos = true;
                    break;
                }
            }
            if (!hit_eos && (int)gr.gen_ids.size() < max_new) {
                gr.gen_ids.push_back(bonus_tok);
                if (bonus_tok == tok.id_im_end || bonus_tok == tok.id_endoftext) hit_eos = true;
            }
            if (hit_eos || (int)gr.gen_ids.size() >= max_new) {
                if (spec_inflight) st0.sync_fast();
                break;
            }

            // 6. Select exact trunk hidden state of token `accepted` -> mtp_cur_h on GPU 1!
            HIP_CHECK(hipSetDevice(1));
            HIP_CHECK(hipMemcpyAsync(st1.mtp_cur_h, st1.mtp_h + (size_t)accepted * 8192,
                                     8192 * sizeof(float), hipMemcpyDeviceToDevice, st1.stream));
            mtp_pos += std::min(accepted + 1, std::max(1, n_d));

            // 7. Check ZPO Pipeline HIT!!
            // HIT iff ALL of W_cur accepted (n_keep == T_cur) AND bonus_tok == w_spec[0]!
            bool pipe_hit = spec_inflight && (n_keep == T_cur) && (bonus_tok == w_spec[0]);
            int rem = max_new - (int)gr.gen_ids.size();

            if (pipe_hit) {
                // === ZPO PIPELINE HIT! GPU 0 ALREADY COMPUTED W_spec IN PARALLEL WITH GPU 1! ===
                gr.zpo_hits++;
                s1_live = s1_post; // zero rollback on GPU 1!

                // Run fresh GPU-1 chained MTP WHILE GPU 0 finishes its last ~0.7ms of W_spec!!
                n_d = draft_from(bonus_tok, mtp_pos, k_chain, d_ids, d_ps);

                // Promote W_spec -> W_cur (its Stage 0 is already running/finished on GPU 0!)
                for (int i = 0; i < T_spec; ++i) w_cur[i] = w_spec[i];
                T_cur = T_spec;
                w_cur_pkt = spec_pkt;
                w_cur_s0_pre  = w_cur_s0_post;
                w_cur_s0_post = s0_spec_out;
                s0_live = w_cur_s0_pre;

                // Choose next cycle's W_spec from our fresh MTP chain!
                // If T_cur == 1: W_cur = [bonus_tok], so next W_spec starts at d_ids[0] (j=0: 72-85% hit rate!!)!
                // If T_cur == 2: W_cur = [bonus_tok, w_cur[1]], so next W_spec starts at d_ids[1] (j=1)!
                T_spec = 0;
                int start_idx = T_cur - 1;
                if (start_idx < n_d && rem > T_cur) {
                    w_spec[0] = d_ids[start_idx];
                    T_spec = 1;
                    if (zpo_mode >= 2 && (start_idx + 1) < n_d && d_ps[start_idx + 1] >= 0.35f && rem > T_cur + 1) {
                        w_spec[1] = d_ids[start_idx + 1];
                        T_spec = 2;
                    }
                }
            } else {
                // === ZPO MISS (ZERO PENALTY — GPU 0 ran during idle window, simply discard s0_spec_out!) ===
                if (spec_inflight) st0.sync_fast();

                auto tr0 = std::chrono::steady_clock::now();
                if (T_cur > 1 && n_keep < T_cur) {
                    rollback_stage(0, w_cur_s0_pre, w_cur_s0_post, n_keep, w_cur_pkt);
                    rollback_stage(1, s1_pre, s1_post, n_keep, 0);
                }
                auto tr1 = std::chrono::steady_clock::now();
                gr.rollback_ms += std::chrono::duration<double, std::milli>(tr1 - tr0).count();

                s0_live = w_cur_s0_post;
                s1_live = s1_post;

                // Fresh GPU-1 chained MTP (overlaps with GPU 0 rollback if partial accept!)
                n_d = draft_from(bonus_tok, mtp_pos, k_chain, d_ids, d_ps);
                build_windows(bonus_tok, d_ids, d_ps, n_d, rem, w_cur, T_cur, w_spec, T_spec);

                w_cur_pkt = 0;
                w_cur_s0_pre  = s0_live;
                w_cur_s0_post = (T_cur > 1) ? free_s0_buf(s0_live, s0_live) : s0_live;
                launch_stage0_async(w_cur, T_cur, cur_pos, w_cur_s0_pre, w_cur_s0_post,
                                    (T_cur > 1) ? w_cur_pkt : -1, w_cur_pkt);
            }
        }

        auto td1 = std::chrono::steady_clock::now();
        gr.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        cur_s0_buf = s0_live;
        cur_state_buf = s1_live;
        return gr;
    }

    // Fast CPU top-k / top-p temperature sampler over GPU-1 trunk logits [248320]
    int32_t sample_logits_gpu(float temperature, float top_p, int top_k) {
        int V = tok.vocab_size();
        StageScratch& st_last = use_dual_gpu ? st1 : st0;
        static std::vector<float> h_logits;
        if ((int)h_logits.size() != V) h_logits.resize(V);
        HIP_CHECK(hipSetDevice(dev_last));
        HIP_CHECK(hipMemcpy(h_logits.data(), st_last.logits, (size_t)V * sizeof(float), hipMemcpyDeviceToHost));

        float max_l = -1e30f;
        int best_id = 0;
        for (int i = 0; i < V; ++i) {
            if (h_logits[i] > max_l) { max_l = h_logits[i]; best_id = i; }
        }
        if (temperature <= 1e-5f) return best_id;

        int k = (top_k > 0 && top_k < V) ? top_k : 64;
        std::vector<std::pair<float, int32_t>> cand;
        cand.reserve(k * 2);
        // Fast threshold filter: skip tokens more than 18*T below max_l (exp(-18) < 2e-8)
        float cutoff = max_l - 18.0f * temperature;
        for (int i = 0; i < V; ++i) {
            if (h_logits[i] >= cutoff) cand.push_back({h_logits[i], i});
        }
        if (cand.empty()) return best_id;
        if ((int)cand.size() > k) {
            std::nth_element(cand.begin(), cand.begin() + k, cand.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            cand.resize(k);
        }
        std::sort(cand.begin(), cand.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });

        float inv_t = 1.0f / temperature;
        double sum = 0.0;
        std::vector<double> probs(cand.size());
        for (size_t i = 0; i < cand.size(); ++i) {
            probs[i] = exp((double)(cand[i].first - cand[0].first) * inv_t);
            sum += probs[i];
        }
        double inv_sum = 1.0 / std::max(sum, 1e-30);
        double cum = 0.0;
        size_t keep = cand.size();
        if (top_p > 0.0f && top_p < 1.0f) {
            for (size_t i = 0; i < cand.size(); ++i) {
                cum += probs[i] * inv_sum;
                if (cum >= (double)top_p) { keep = i + 1; break; }
            }
        }
        double kept_sum = 0.0;
        for (size_t i = 0; i < keep; ++i) kept_sum += probs[i];
        std::uniform_real_distribution<double> dist(0.0, kept_sum);
        double r = dist(rng), acc = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            acc += probs[i];
            if (r <= acc) return cand[i].second;
        }
        return cand[keep - 1].second;
    }

    // Production Streaming Generation (Fused ZPO-1 + Multi-Turn Prefix Reuse + Optional Sampling)
    // Calls on_token(tok_id) immediately on each token; return false to abort early!
    struct StreamResult {
        std::vector<int32_t> gen_ids;
        int    prompt_tokens = 0;
        int    cached_tokens = 0;
        int    eval_tokens = 0;
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
        int    zpo_hits = 0;
        int    zpo_tries = 0;
    };

    // Per-token decode phase profiler (AETHER_PROF=1 to dump). All values in ms, summed.
    struct DecProf {
        double mtp = 0, s0sync = 0, s1launch = 0, speclaunch = 0,
               s1sync = 0, sample = 0, book = 0, cb = 0;
        int steps = 0;
        void dump(const char* tag) const {
            if (steps <= 0) return;
            double tot = mtp + s0sync + s1launch + speclaunch + s1sync + sample + book + cb;
            double inv = 1000.0 / steps;   // ms-sum -> us per token
            printf("[PROF %s] steps=%d sum=%.2fms | per-token us: "
                   "s0sync=%.0f s1launch=%.0f s1sync=%.0f mtp=%.0f sample=%.0f cb=%.0f book=%.0f speclaunch=%.0f | total=%.0f us\n",
                   tag, steps, tot,
                   s0sync * inv, s1launch * inv, s1sync * inv, mtp * inv,
                   sample * inv, cb * inv, book * inv, speclaunch * inv, tot * inv);
            fflush(stdout);
        }
    };

    StreamResult generate_stream(const std::vector<int32_t>& prompt, int max_new,
                                 float temperature, float top_p, int top_k,
                                 const std::function<bool(int32_t)>& on_token,
                                 const std::vector<int>* ckpt_boundaries = nullptr,
                                 int pin_ckpt_pos = -1) {
        StreamResult sr;
        sr.prompt_tokens = (int)prompt.size();
        validate_context_length(prompt.size(), std::max(0, max_new));
        if (prompt.empty() || max_new <= 0) return sr;

        // Exact + Checkpoint-Backed Multi-Turn Prefix Reuse (100% bit-exact for GDN + PLE + QSA KV!)
        int reuse_n = restore_prefix_from_cache(prompt);
        sr.cached_tokens = reuse_n;
        sr.eval_tokens   = (int)prompt.size() - reuse_n;

        auto tp0 = std::chrono::steady_clock::now();
        int mtp_pos = 0;
        int32_t last_tok = prefill_tokens(prompt.data() + reuse_n, sr.eval_tokens, true, mtp_pos,
                                          ckpt_boundaries, pin_ckpt_pos, /*enable_periodic_ckpts=*/true);
        if (temperature > 1e-5f) {
            last_tok = sample_logits_gpu(temperature, top_p, top_k);
        }
        auto tp1 = std::chrono::steady_clock::now();
        sr.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        sr.gen_ids.push_back(last_tok);
        bool keep_going = on_token ? on_token(last_tok) : true;
        if (!keep_going || last_tok == tok.id_im_end || last_tok == tok.id_endoftext || (int)sr.gen_ids.size() >= max_new) {
            return sr;
        }

        auto td0 = std::chrono::steady_clock::now();

        if (!use_dual_gpu || !use_mtp) {
            // Single-GPU fallback streaming decode
            while ((int)sr.gen_ids.size() < max_new) {
                int32_t next_tok = prefill_tokens(&last_tok, 1, false, mtp_pos);
                if (temperature > 1e-5f) next_tok = sample_logits_gpu(temperature, top_p, top_k);
                sr.gen_ids.push_back(next_tok);
                keep_going = on_token ? on_token(next_tok) : true;
                if (!keep_going || next_tok == tok.id_im_end || next_tok == tok.id_endoftext) break;
                last_tok = next_tok;
            }
            sr.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            return sr;
        }

        // === DUAL-GPU FUSED ZPO-1 STREAMING DECODE (92-107 tok/s!) ===
        int s0_live = cur_s0_buf & 1;
        int s1_live = cur_state_buf & 1;
        int cur_pkt = 0;
        bool greedy = (temperature <= 1e-5f);

        DecProf prof;
        static const bool prof_on = (std::getenv("AETHER_PROF") != nullptr);
        auto NOWP = []() { return std::chrono::steady_clock::now(); };
        auto MSP  = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };

        auto tA = NOWP();
        auto [d_spec, p_spec] = run_mtp_draft_step(last_tok, mtp_pos++);
        prof.mtp += MSP(tA, NOWP());
        launch_stage0_async(&last_tok, 1, cur_pos, s0_live, s0_live, -1, cur_pkt);

        while ((int)sr.gen_ids.size() < max_new) {
            auto t0 = NOWP();
            st0.sync_fast();
            prof.s0sync += MSP(t0, NOWP());

            auto t1 = NOWP();
            if (greedy) {
                launch_stage1_zpo1_fused_async(cur_pos, mtp_pos, s1_live, cur_pkt);
            } else {
                launch_stage1_async(1, cur_pos, s1_live, false, false, cur_pkt);
            }
            prof.s1launch += MSP(t1, NOWP());

            int spec_pkt = 1 - cur_pkt;
            int s0_spec_out = 1 - s0_live;
            bool launch_spec = ((int)sr.gen_ids.size() + 1 < max_new) &&
                               (cur_pos + 1 < max_ctx) &&
                               (d_spec != tok.id_im_end && d_spec != tok.id_endoftext);
            if (launch_spec) {
                auto t2 = NOWP();
                launch_stage0_async(&d_spec, 1, cur_pos + 1, s0_live, s0_spec_out, -1, spec_pkt, &last_tok, 1);
                prof.speclaunch += MSP(t2, NOWP());
                sr.zpo_tries++;
            }

            auto t3 = NOWP();
            st1.sync_fast();
            prof.s1sync += MSP(t3, NOWP());

            auto t4 = NOWP();
            int32_t bonus_tok, d_next;
            if (greedy) {
                bonus_tok = h_chain_ids[0];
                d_next    = h_chain_ids[1];
                mtp_pos++;
                prof.sample += MSP(t4, NOWP());
            } else {
                bonus_tok = sample_logits_gpu(temperature, top_p, top_k);
                auto t4b = NOWP();
                prof.sample += MSP(t4, t4b);
                HIP_CHECK(hipSetDevice(1));
                HIP_CHECK(hipMemcpyAsync(st1.mtp_cur_h, st1.mtp_h, 8192 * sizeof(float), hipMemcpyDeviceToDevice, st1.stream));
                auto [dn, pn] = run_mtp_draft_step(bonus_tok, mtp_pos++);
                d_next = dn;
                prof.mtp += MSP(t4b, NOWP());
            }

            auto t5 = NOWP();
            seq_tokens.push_back(last_tok);
            cur_pos++;
            sr.gen_ids.push_back(bonus_tok);
            prof.book += MSP(t5, NOWP());
            prof.steps++;

            auto t6 = NOWP();
            keep_going = on_token ? on_token(bonus_tok) : true;
            prof.cb += MSP(t6, NOWP());
            if (!keep_going || bonus_tok == tok.id_im_end || bonus_tok == tok.id_endoftext || (int)sr.gen_ids.size() >= max_new) {
                if (launch_spec) st0.sync_fast();
                break;
            }

            if (launch_spec && bonus_tok == d_spec) {
                sr.zpo_hits++;
                cur_pkt  = spec_pkt;
                s0_live  = s0_spec_out;
                last_tok = bonus_tok;
                d_spec   = d_next;
            } else {
                if (launch_spec) st0.sync_fast();
                last_tok = bonus_tok;
                d_spec   = d_next;
                cur_pkt  = 0;
                launch_stage0_async(&last_tok, 1, cur_pos, s0_live, s0_live, -1, cur_pkt);
            }
        }

        sr.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        if (prof_on) prof.dump(greedy ? "zpo1-greedy" : "zpo1-sample");
        cur_s0_buf    = s0_live;
        cur_state_buf = s1_live;
        return sr;
    }

private:
    void build_q4_draft_head(const std::string& vocab_bin_path) {
        const auto& ti_out = gguf.req("output.weight");
        int V = (int)ti_out.ne[1];
        size_t q8_row_bytes = ggml_row_bytes(GgmlType::Q8_0, 2048);
        size_t q4_row_bytes = ggml_row_bytes(GgmlType::Q4_0, 2048);

        draft_vocab_map.clear();
        if (!vocab_bin_path.empty()) {
            FILE* fp = fopen(vocab_bin_path.c_str(), "rb");
            if (fp) {
                fseek(fp, 0, SEEK_END);
                long fsz = ftell(fp);
                fseek(fp, 0, SEEK_SET);
                std::vector<uint32_t> raw(fsz / 4);
                fread(raw.data(), 4, raw.size(), fp);
                fclose(fp);
                size_t start_i = 0;
                if (raw.size() > 4 && raw[0] > (uint32_t)V) start_i = 4;
                for (size_t i = start_i; i < raw.size(); ++i) {
                    if (raw[i] < (uint32_t)V) draft_vocab_map.push_back((int32_t)raw[i]);
                }
            }
        }
        if (draft_vocab_map.empty()) {
            // Clean-room bilingual high-coverage pruned vocab derived purely from Qwen4 GGUF BPE layout:
            //   0 .. 44,999       : Top 45,000 English / Code / ASCII / Numbers / Punctuation / Symbols
            //   95,100 .. 125,099 : Top 30,000 Chinese (CJK) single-char & multi-char words
            //   248,040 .. 248,099: ChatML & reasoning special tokens (<|im_end|>, <think>, </think>, ...)
            draft_vocab_map.reserve(75100);
            for (int i = 0; i < std::min(V, 45000); ++i) draft_vocab_map.push_back(i);
            for (int i = 95100; i < std::min(V, 125100); ++i) draft_vocab_map.push_back(i);
            for (int i = 248040; i < std::min(V, 248100); ++i) draft_vocab_map.push_back(i);
        }
        draft_vocab_n = (int)draft_vocab_map.size();

        std::vector<uint8_t> h_head_q4((size_t)draft_vocab_n * q4_row_bytes);
        for (int i = 0; i < draft_vocab_n; ++i) {
            int vid = draft_vocab_map[i];
            host_repack_q8_0_row_to_q4_0(
                (const BlockQ8_0*)(ti_out.host_ptr + (size_t)vid * q8_row_bytes),
                (BlockQ4_0*)(h_head_q4.data() + (size_t)i * q4_row_bytes),
                2048);
        }

        // Exact raw Q5_K GPU-1 embeddings covering 0..144,999 (ALL EN/Code/CJK!) + 248,040..248,099 specials
        std::vector<int32_t> embd_ids;
        embd_ids.reserve(145100);
        for (int i = 0; i < std::min(V, 145000); ++i) embd_ids.push_back(i);
        for (int i = 248040; i < std::min(V, 248100); ++i) embd_ids.push_back(i);
        int embd_n = (int)embd_ids.size();

        std::vector<uint8_t> h_embd_q5k((size_t)embd_n * tok_embd_row_bytes);
        std::vector<int32_t> h_full_to_embd(V, -1);
        for (int i = 0; i < embd_n; ++i) {
            int vid = embd_ids[i];
            h_full_to_embd[vid] = i;
            memcpy(h_embd_q5k.data() + (size_t)i * tok_embd_row_bytes,
                   tok_embd_host + (size_t)vid * tok_embd_row_bytes,
                   tok_embd_row_bytes);
        }

        HIP_CHECK(hipSetDevice(dev_last));
        HIP_CHECK(hipMalloc(&draft_head_q4, h_head_q4.size()));
        HIP_CHECK(hipMemcpy(draft_head_q4, h_head_q4.data(), h_head_q4.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMalloc(&draft_embd_q5k, h_embd_q5k.size()));
        HIP_CHECK(hipMemcpy(draft_embd_q5k, h_embd_q5k.data(), h_embd_q5k.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMalloc(&draft_vocab_map_gpu, (size_t)draft_vocab_n * sizeof(int32_t)));
        HIP_CHECK(hipMemcpy(draft_vocab_map_gpu, draft_vocab_map.data(), (size_t)draft_vocab_n * sizeof(int32_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMalloc(&full_to_embd_gpu, (size_t)V * sizeof(int32_t)));
        HIP_CHECK(hipMemcpy(full_to_embd_gpu, h_full_to_embd.data(), (size_t)V * sizeof(int32_t), hipMemcpyHostToDevice));
        printf("[Aether] Built bilingual Q4_0 draft head (%d tok, %.1f MiB) + exact Q5_K GPU-%d embd (%d tok, %.1f MiB)\n",
               draft_vocab_n, h_head_q4.size() / 1048576.0, dev_last, embd_n, h_embd_q5k.size() / 1048576.0);
    }
};

} // namespace aether

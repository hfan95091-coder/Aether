// test_nt_correctness.cpp
// Unit test: verify NT_W=true (slc dlc) vs NT_W=false (cached) produce bit-identical results
// for all kernels modified in Stage 2 rework.
// Compiles standalone (same flags as build.bat, -x hip).
#include "engine.hpp"
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
using namespace aether;

static float max_diff(const float* a, const float* b, int n) {
    float md = 0.0f;
    for (int i = 0; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (d > md) md = d;
    }
    return md;
}

int main() {
    int dev_count = 0;
    hipGetDeviceCount(&dev_count);
    printf("=== NT Correctness Test: NT_W=true vs NT_W=false (bit-identical check) ===\n");
    printf("Devices: %d\n", dev_count);

    std::mt19937 rng(42);
    auto rand_f32 = [&](int n) {
        std::vector<float> v(n);
        for (auto& x : v) x = (float)(rng() % 2000 - 1000) / 100.0f;
        return v;
    };

    int n_fail = 0;
    int n_test = 0;

    // --- Test 1: k_gemv_bf16_f32 (BF16 weights, F32 activation) ---
    // W: [N, K] BF16, X: [T, K] F32, Y: [T, N] F32
    for (int dev = 0; dev < dev_count; ++dev) {
        hipSetDevice(dev);
        int N = 128, K = 2048, T = 4;
        auto wf = rand_f32(N * K);
        std::vector<uint16_t> w_bf16(N * K);
        for (int i = 0; i < N * K; ++i) {
            union { float f; uint32_t u; } cvt;
            cvt.f = wf[i];
            w_bf16[i] = (uint16_t)(cvt.u >> 16); // crude bf16
        }
        auto xf = rand_f32(T * K);
        std::vector<float> y_true(T * N), y_false(T * N);

        uint16_t* d_w; float* d_x; float* d_y;
        hipMalloc(&d_w, N * K * 2);
        hipMalloc(&d_x, T * K * 4);
        hipMalloc(&d_y, T * N * 4);
        hipMemcpy(d_w, w_bf16.data(), N * K * 2, hipMemcpyHostToDevice);
        hipMemcpy(d_x, xf.data(), T * K * 4, hipMemcpyHostToDevice);

        hipLaunchKernelGGL((k_gemv_bf16_f32<true>), dim3(N/4, T), dim3(128), 0, 0, d_w, d_x, d_y, N, K, T);
        hipMemcpy(y_true.data(), d_y, T * N * 4, hipMemcpyDeviceToHost);
        hipLaunchKernelGGL((k_gemv_bf16_f32<false>), dim3(N/4, T), dim3(128), 0, 0, d_w, d_x, d_y, N, K, T);
        hipMemcpy(y_false.data(), d_y, T * N * 4, hipMemcpyDeviceToHost);

        float md = max_diff(y_true.data(), y_false.data(), T * N);
        printf("  [GPU%d] k_gemv_bf16_f32 (N=%d K=%d T=%d): max_diff=%.1e %s\n",
               dev, N, K, T, md, md == 0.0f ? "PASS" : "FAIL");
        n_test++; if (md != 0.0f) n_fail++;
        hipFree(d_w); hipFree(d_x); hipFree(d_y);
    }

    // --- Test 2: k_gemv_f32 (F32 weights, F32 activation) ---
    for (int dev = 0; dev < dev_count; ++dev) {
        hipSetDevice(dev);
        int N = 256, K = 2048, T = 4;
        auto wf = rand_f32(N * K);
        auto xf = rand_f32(T * K);
        std::vector<float> y_true(T * N), y_false(T * N);

        float *d_w, *d_x, *d_y;
        hipMalloc(&d_w, N * K * 4);
        hipMalloc(&d_x, T * K * 4);
        hipMalloc(&d_y, T * N * 4);
        hipMemcpy(d_w, wf.data(), N * K * 4, hipMemcpyHostToDevice);
        hipMemcpy(d_x, xf.data(), T * K * 4, hipMemcpyHostToDevice);

        hipLaunchKernelGGL((k_gemv_f32<true>), dim3(N/4, T), dim3(128), 0, 0, d_w, d_x, d_y, N, K, T);
        hipMemcpy(y_true.data(), d_y, T * N * 4, hipMemcpyDeviceToHost);
        hipLaunchKernelGGL((k_gemv_f32<false>), dim3(N/4, T), dim3(128), 0, 0, d_w, d_x, d_y, N, K, T);
        hipMemcpy(y_false.data(), d_y, T * N * 4, hipMemcpyDeviceToHost);

        float md = max_diff(y_true.data(), y_false.data(), T * N);
        printf("  [GPU%d] k_gemv_f32 (N=%d K=%d T=%d): max_diff=%.1e %s\n",
               dev, N, K, T, md, md == 0.0f ? "PASS" : "FAIL");
        n_test++; if (md != 0.0f) n_fail++;
        hipFree(d_w); hipFree(d_x); hipFree(d_y);
    }

    // --- Test 3: k_moe_router_gemv (F32 router weights) ---
    for (int dev = 0; dev < dev_count; ++dev) {
        hipSetDevice(dev);
        int T = 4;
        // W_router: [256, 2048] F32, W_shgate: [2048] F32, X: [T, 2048] F32
        auto wr = rand_f32(256 * 2048);
        auto ws = rand_f32(2048);
        auto xf = rand_f32(T * 2048);
        std::vector<float> logits_true(T * 256), logits_false(T * 256);
        std::vector<float> sh_true(T), sh_false(T);

        float *d_wr, *d_ws, *d_x, *d_lg, *d_sh;
        hipMalloc(&d_wr, 256 * 2048 * 4);
        hipMalloc(&d_ws, 2048 * 4);
        hipMalloc(&d_x, T * 2048 * 4);
        hipMalloc(&d_lg, T * 256 * 4);
        hipMalloc(&d_sh, T * 4);
        hipMemcpy(d_wr, wr.data(), 256 * 2048 * 4, hipMemcpyHostToDevice);
        hipMemcpy(d_ws, ws.data(), 2048 * 4, hipMemcpyHostToDevice);
        hipMemcpy(d_x, xf.data(), T * 2048 * 4, hipMemcpyHostToDevice);

        hipLaunchKernelGGL((k_moe_router_gemv<true>), dim3(65, T), dim3(128), 0, 0, d_wr, d_ws, d_x, d_lg, d_sh, T);
        hipMemcpy(logits_true.data(), d_lg, T * 256 * 4, hipMemcpyDeviceToHost);
        hipMemcpy(sh_true.data(), d_sh, T * 4, hipMemcpyDeviceToHost);
        hipLaunchKernelGGL((k_moe_router_gemv<false>), dim3(65, T), dim3(128), 0, 0, d_wr, d_ws, d_x, d_lg, d_sh, T);
        hipMemcpy(logits_false.data(), d_lg, T * 256 * 4, hipMemcpyDeviceToHost);
        hipMemcpy(sh_false.data(), d_sh, T * 4, hipMemcpyDeviceToHost);

        float md_lg = max_diff(logits_true.data(), logits_false.data(), T * 256);
        float md_sh = max_diff(sh_true.data(), sh_false.data(), T);
        printf("  [GPU%d] k_moe_router_gemv (T=%d): logits max_diff=%.1e sh_gate max_diff=%.1e %s\n",
               dev, T, md_lg, md_sh, (md_lg == 0.0f && md_sh == 0.0f) ? "PASS" : "FAIL");
        n_test++; if (md_lg != 0.0f || md_sh != 0.0f) n_fail++;
        hipFree(d_wr); hipFree(d_ws); hipFree(d_x); hipFree(d_lg); hipFree(d_sh);
    }

    // --- Test 4: k_hc_up_gate_mix_quant (Q8_0 weights) ---
    for (int dev = 0; dev < dev_count; ++dev) {
        hipSetDevice(dev);
        int T = 4;
        // W_up: [8192, 8] Q8_0, lo_q8: [T, 8] Q8_1, xn: [T, 4*2048] F32
        // mixed_q8: [T, 64] Q8_1
        int n_w_blocks = 8192 * 8;
        std::vector<BlockQ8_0> w(n_w_blocks);
        for (auto& b : w) {
            b.d = (uint16_t)(rng() % 65536);
            for (int j = 0; j < 32; ++j) b.qs[j] = (int8_t)(rng() % 256);
        }
        auto xn_f = rand_f32(T * 4 * 2048);
        std::vector<BlockQ8_1> lo_q8(T * 8);
        for (auto& b : lo_q8) {
            b.d = (float)(rng() % 100) / 100.0f;
            b.s = (float)(rng() % 100) / 100.0f;
            for (int j = 0; j < 32; ++j) b.qs[j] = (int8_t)(rng() % 256);
        }
        std::vector<BlockQ8_1> mq_true(T * 64), mq_false(T * 64);

        BlockQ8_0* d_w; BlockQ8_1* d_lo; float* d_xn; BlockQ8_1* d_mq; float* d_mf;
        hipMalloc(&d_w, n_w_blocks * sizeof(BlockQ8_0));
        hipMalloc(&d_lo, T * 8 * sizeof(BlockQ8_1));
        hipMalloc(&d_xn, T * 4 * 2048 * 4);
        hipMalloc(&d_mq, T * 64 * sizeof(BlockQ8_1));
        hipMalloc(&d_mf, T * 2048 * 4);
        hipMemcpy(d_w, w.data(), n_w_blocks * sizeof(BlockQ8_0), hipMemcpyHostToDevice);
        hipMemcpy(d_lo, lo_q8.data(), T * 8 * sizeof(BlockQ8_1), hipMemcpyHostToDevice);
        hipMemcpy(d_xn, xn_f.data(), T * 4 * 2048 * 4, hipMemcpyHostToDevice);

        hipLaunchKernelGGL((k_hc_up_gate_mix_quant<true>), dim3(64, T), dim3(256), 0, 0, d_w, d_lo, d_xn, d_mf, d_mq, T);
        hipMemcpy(mq_true.data(), d_mq, T * 64 * sizeof(BlockQ8_1), hipMemcpyDeviceToHost);
        hipLaunchKernelGGL((k_hc_up_gate_mix_quant<false>), dim3(64, T), dim3(256), 0, 0, d_w, d_lo, d_xn, d_mf, d_mq, T);
        hipMemcpy(mq_false.data(), d_mq, T * 64 * sizeof(BlockQ8_1), hipMemcpyDeviceToHost);

        float md = 0.0f;
        for (int i = 0; i < T * 64; ++i) {
            float dd = fabsf(mq_true[i].d - mq_false[i].d);
            if (dd > md) md = dd;
            float ds = fabsf(mq_true[i].s - mq_false[i].s);
            if (ds > md) md = ds;
            for (int j = 0; j < 32; ++j) {
                float dq = fabsf((float)mq_true[i].qs[j] - (float)mq_false[i].qs[j]);
                if (dq > md) md = dq;
            }
        }
        printf("  [GPU%d] k_hc_up_gate_mix_quant (T=%d): max_diff=%.1e %s\n",
               dev, T, md, md == 0.0f ? "PASS" : "FAIL");
        n_test++; if (md != 0.0f) n_fail++;
        hipFree(d_w); hipFree(d_lo); hipFree(d_xn); hipFree(d_mq); hipFree(d_mf);
    }

    // --- Test 5: dot_row_q8_0_wave32 (via k_moe_down_combine Q8_0 shared down path) ---
    // k_moe_down_combine<0, 0> = Q5_K down + Q8_0 shared down
    for (int dev = 0; dev < dev_count; ++dev) {
        hipSetDevice(dev);
        int T = 2;
        // W_down_exps: [256, 2048, 512] Q5_K (but only 2 experts used, 2 super-blocks each)
        // W_down_sh: [2048, 512] Q8_0 (16 blocks per row)
        // inter_q8: [T, 9, 16] Q8_1
        // top_ids: [T, 8], top_w: [T, 8], sh_gate: [T], out: [T, 2048]
        int n_exp_blocks = 2 * 2048 * 2; // 2 experts * 2048 rows * 2 super-blocks
        std::vector<BlockQ5_K> w_exp(n_exp_blocks);
        for (auto& b : w_exp) {
            b.d = (uint16_t)(rng() % 65536);
            b.dmin = (uint16_t)(rng() % 65536);
            for (int j = 0; j < 12; ++j) b.scales[j] = (uint8_t)(rng() % 256);
            for (int j = 0; j < 128; ++j) b.qs[j] = (uint8_t)(rng() % 256);
            for (int j = 0; j < 32; ++j) b.qh[j] = (uint8_t)(rng() % 256);
        }
        int n_sh_blocks = 2048 * 16;
        std::vector<BlockQ8_0> w_sh(n_sh_blocks);
        for (auto& b : w_sh) {
            b.d = (uint16_t)(rng() % 65536);
            for (int j = 0; j < 32; ++j) b.qs[j] = (int8_t)(rng() % 256);
        }
        std::vector<BlockQ8_1> inter_q8(T * 9 * 16);
        for (auto& b : inter_q8) {
            b.d = (float)(rng() % 100) / 100.0f;
            b.s = (float)(rng() % 100) / 100.0f;
            for (int j = 0; j < 32; ++j) b.qs[j] = (int8_t)(rng() % 256);
        }
        std::vector<int32_t> top_ids = {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1}; // T=2 * 8
        std::vector<float> top_w(T * 8, 0.1f);
        std::vector<float> sh_gate(T, 0.5f);
        std::vector<float> out_true(T * 2048), out_false(T * 2048);

        // For k_moe_down_combine, row_idx = e * 2048 + row. With e in {0,1}, we need
        // experts 0 and 1 to have valid data. w_exp has 2*2048*2 blocks for expert 0+1.
        // But the kernel indexes W_down_exps + row_idx * 2, where row_idx = e*2048 + row.
        // We need at least 2*2048*2 = 8192 super-blocks for 2 experts.
        // Let's just allocate enough: 256 experts * 2048 rows * 2 sb = 1,048,576 blocks
        // That's 184 MB Q5_K — too large. Instead use a small pool.
        // Actually the test only needs to verify NT vs cached on the SAME data,
        // so we can use a small expert pool and constrain top_ids to {0}.
        top_ids.assign(T * 8, 0);

        BlockQ5_K* d_we; BlockQ8_0* d_ws; BlockQ8_1* d_iq; int32_t* d_ti; float* d_tw, *d_sg, *d_out;
        int n_exp_pool = 2; // just 2 experts
        hipMalloc(&d_we, n_exp_pool * 2048 * 2 * sizeof(BlockQ5_K));
        hipMalloc(&d_ws, n_sh_blocks * sizeof(BlockQ8_0));
        hipMalloc(&d_iq, T * 9 * 16 * sizeof(BlockQ8_1));
        hipMalloc(&d_ti, T * 8 * 4);
        hipMalloc(&d_tw, T * 8 * 4);
        hipMalloc(&d_sg, T * 4);
        hipMalloc(&d_out, T * 2048 * 4);
        hipMemcpy(d_we, w_exp.data(), n_exp_pool * 2048 * 2 * sizeof(BlockQ5_K), hipMemcpyHostToDevice);
        hipMemcpy(d_ws, w_sh.data(), n_sh_blocks * sizeof(BlockQ8_0), hipMemcpyHostToDevice);
        hipMemcpy(d_iq, inter_q8.data(), T * 9 * 16 * sizeof(BlockQ8_1), hipMemcpyHostToDevice);
        hipMemcpy(d_ti, top_ids.data(), T * 8 * 4, hipMemcpyHostToDevice);
        hipMemcpy(d_tw, top_w.data(), T * 8 * 4, hipMemcpyHostToDevice);
        hipMemcpy(d_sg, sh_gate.data(), T * 4, hipMemcpyHostToDevice);

        dim3 g_dn(2048 / 4, T);
        hipLaunchKernelGGL((k_moe_down_combine<0, 0, true>), g_dn, dim3(128), 0, 0,
            d_we, d_ws, d_iq, d_ti, d_tw, d_sg, d_out, T);
        hipMemcpy(out_true.data(), d_out, T * 2048 * 4, hipMemcpyDeviceToHost);
        hipLaunchKernelGGL((k_moe_down_combine<0, 0, false>), g_dn, dim3(128), 0, 0,
            d_we, d_ws, d_iq, d_ti, d_tw, d_sg, d_out, T);
        hipMemcpy(out_false.data(), d_out, T * 2048 * 4, hipMemcpyDeviceToHost);

        float md = max_diff(out_true.data(), out_false.data(), T * 2048);
        printf("  [GPU%d] k_moe_down_combine<0,0> (Q5_K+Q8_0, T=%d): max_diff=%.1e %s\n",
               dev, T, md, md == 0.0f ? "PASS" : "FAIL");
        n_test++; if (md != 0.0f) n_fail++;
        hipFree(d_we); hipFree(d_ws); hipFree(d_iq); hipFree(d_ti); hipFree(d_tw); hipFree(d_sg); hipFree(d_out);
    }

    // --- Test 6: k_moe_gate_up_silu<0,0> (Q4_K experts + Q8_0 shared) ---
    for (int dev = 0; dev < dev_count; ++dev) {
        hipSetDevice(dev);
        int T = 2;
        // W_gate_exps: [256, 512, 2048] Q4_K (8 super-blocks per row for K=2048)
        // W_up_exps: same
        // W_gate_sh: [512, 2048] Q8_0 (64 blocks per row)
        // W_up_sh: same
        // X_q8: [T, 64] Q8_1
        // top_ids: [T, 8], inter: [T, 9, 512] F32
        int n_exp_blocks_per = 1 * 512 * 8; // 1 expert * 512 rows * 8 sb
        std::vector<BlockQ4_K> w_ge(n_exp_blocks_per), w_ue(n_exp_blocks_per);
        for (auto& b : w_ge) {
            b.d = (uint16_t)(rng() % 65536); b.dmin = (uint16_t)(rng() % 65536);
            for (int j = 0; j < 12; ++j) b.scales[j] = (uint8_t)(rng() % 256);
            for (int j = 0; j < 128; ++j) b.qs[j] = (uint8_t)(rng() % 256);
        }
        for (auto& b : w_ue) {
            b.d = (uint16_t)(rng() % 65536); b.dmin = (uint16_t)(rng() % 65536);
            for (int j = 0; j < 12; ++j) b.scales[j] = (uint8_t)(rng() % 256);
            for (int j = 0; j < 128; ++j) b.qs[j] = (uint8_t)(rng() % 256);
        }
        int n_sh_blocks = 512 * 64;
        std::vector<BlockQ8_0> w_gs(n_sh_blocks), w_us(n_sh_blocks);
        for (auto& b : w_gs) { b.d = (uint16_t)(rng() % 65536); for (int j = 0; j < 32; ++j) b.qs[j] = (int8_t)(rng() % 256); }
        for (auto& b : w_us) { b.d = (uint16_t)(rng() % 65536); for (int j = 0; j < 32; ++j) b.qs[j] = (int8_t)(rng() % 256); }
        std::vector<BlockQ8_1> x_q8(T * 64);
        for (auto& b : x_q8) { b.d = (float)(rng() % 100)/100.0f; b.s = (float)(rng() % 100)/100.0f; for (int j = 0; j < 32; ++j) b.qs[j] = (int8_t)(rng() % 256); }
        std::vector<int32_t> top_ids(T * 8, 0); // all expert 0
        std::vector<float> inter_true(T * 9 * 512), inter_false(T * 9 * 512);

        BlockQ4_K *d_ge, *d_ue; BlockQ8_0 *d_gs, *d_us; BlockQ8_1* d_xq; int32_t* d_ti; float* d_inter;
        hipMalloc(&d_ge, n_exp_blocks_per * sizeof(BlockQ4_K));
        hipMalloc(&d_ue, n_exp_blocks_per * sizeof(BlockQ4_K));
        hipMalloc(&d_gs, n_sh_blocks * sizeof(BlockQ8_0));
        hipMalloc(&d_us, n_sh_blocks * sizeof(BlockQ8_0));
        hipMalloc(&d_xq, T * 64 * sizeof(BlockQ8_1));
        hipMalloc(&d_ti, T * 8 * 4);
        hipMalloc(&d_inter, T * 9 * 512 * 4);
        hipMemcpy(d_ge, w_ge.data(), n_exp_blocks_per * sizeof(BlockQ4_K), hipMemcpyHostToDevice);
        hipMemcpy(d_ue, w_ue.data(), n_exp_blocks_per * sizeof(BlockQ4_K), hipMemcpyHostToDevice);
        hipMemcpy(d_gs, w_gs.data(), n_sh_blocks * sizeof(BlockQ8_0), hipMemcpyHostToDevice);
        hipMemcpy(d_us, w_us.data(), n_sh_blocks * sizeof(BlockQ8_0), hipMemcpyHostToDevice);
        hipMemcpy(d_xq, x_q8.data(), T * 64 * sizeof(BlockQ8_1), hipMemcpyHostToDevice);
        hipMemcpy(d_ti, top_ids.data(), T * 8 * 4, hipMemcpyHostToDevice);

        // slot 8 = shared expert (no split_shared since T=2 and we use full 9-slot grid)
        dim3 g_gu(512 / 4, T, 9);
        hipLaunchKernelGGL((k_moe_gate_up_silu<0, 0, true>), g_gu, dim3(128), 0, 0,
            d_ge, d_ue, d_gs, d_us, d_xq, d_ti, d_inter, T);
        hipMemcpy(inter_true.data(), d_inter, T * 9 * 512 * 4, hipMemcpyDeviceToHost);
        hipLaunchKernelGGL((k_moe_gate_up_silu<0, 0, false>), g_gu, dim3(128), 0, 0,
            d_ge, d_ue, d_gs, d_us, d_xq, d_ti, d_inter, T);
        hipMemcpy(inter_false.data(), d_inter, T * 9 * 512 * 4, hipMemcpyDeviceToHost);

        float md = max_diff(inter_true.data(), inter_false.data(), T * 9 * 512);
        printf("  [GPU%d] k_moe_gate_up_silu<0,0> (Q4_K+Q8_0, T=%d): max_diff=%.1e %s\n",
               dev, T, md, md == 0.0f ? "PASS" : "FAIL");
        n_test++; if (md != 0.0f) n_fail++;
        hipFree(d_ge); hipFree(d_ue); hipFree(d_gs); hipFree(d_us); hipFree(d_xq); hipFree(d_ti); hipFree(d_inter);
    }

    printf("\n=== NT Correctness: %d / %d PASS ===\n", n_test - n_fail, n_test);
    return n_fail ? 1 : 0;
}

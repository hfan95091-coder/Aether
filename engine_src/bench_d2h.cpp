// Measure 993KB D2H (full vocab logits) from the eGPU: sync vs async, and small-copy baseline.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
    int n = 0;
    hipGetDeviceCount(&n);
    if (n < 2) { printf("need 2 GPUs\n"); return 1; }
    const int V = 248320;              // Qwen4 vocab
    const size_t BYTES = (size_t)V * 4; // 993 KB
    const int N = 200;

    hipSetDevice(1);
    hipStream_t s; hipStreamCreate(&s);
    float* d = nullptr; hipMalloc(&d, BYTES);
    float* h = nullptr; hipHostMalloc(&h, BYTES, hipHostMallocPortable);
    int* d_id = nullptr; hipMalloc(&d_id, 4);
    int  h_id = 0;

    // warm
    hipMemcpy(h, d, BYTES, hipMemcpyDeviceToHost);

    double t0 = now_ms();
    for (int i = 0; i < N; ++i) hipMemcpy(h, d, BYTES, hipMemcpyDeviceToHost);
    double t1 = now_ms();
    printf("sync  993KB D2H x%d: %.1f us each (%.2f GB/s)\n",
           N, (t1 - t0) * 1000 / N, BYTES * N / ((t1 - t0) / 1000.0) / 1e9);

    t0 = now_ms();
    for (int i = 0; i < N; ++i) { hipMemcpyAsync(h, d, BYTES, hipMemcpyDeviceToHost, s); hipStreamSynchronize(s); }
    t1 = now_ms();
    printf("async 993KB D2H x%d: %.1f us each (%.2f GB/s)\n",
           N, (t1 - t0) * 1000 / N, BYTES * N / ((t1 - t0) / 1000.0) / 1e9);

    // pageable (non-pinned) host buffer for comparison
    float* hp = (float*)malloc(BYTES);
    hipMemcpy(hp, d, BYTES, hipMemcpyDeviceToHost);
    t0 = now_ms();
    for (int i = 0; i < N; ++i) hipMemcpy(hp, d, BYTES, hipMemcpyDeviceToHost);
    t1 = now_ms();
    printf("sync  pageable 993KB D2H x%d: %.1f us each\n", N, (t1 - t0) * 1000 / N);

    // tiny copy (what a GPU-side argmax would need)
    t0 = now_ms();
    for (int i = 0; i < N; ++i) hipMemcpy(&h_id, d_id, 4, hipMemcpyDeviceToHost);
    t1 = now_ms();
    printf("sync  4B D2H x%d: %.1f us each\n", N, (t1 - t0) * 1000 / N);

    hipStreamDestroy(s);
    return 0;
}

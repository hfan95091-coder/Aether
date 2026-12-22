// Microbenchmark: cost of cross-device hipSetDevice + hipStreamQuery on this WDDM setup.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>

__global__ void nop() {}

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
    int n = 0;
    if (hipGetDeviceCount(&n) != hipSuccess || n < 2) { printf("need 2 GPUs, got %d\n", n); return 1; }
    printf("devices: %d\n", n);

    hipStream_t s0, s1;
    hipSetDevice(0); hipStreamCreate(&s0);
    hipSetDevice(1); hipStreamCreate(&s1);

    const int N = 2000;

    // 1) switch 0 -> 1 -> 0 -> 1 ... (the real per-token pattern)
    hipSetDevice(0);
    double t0 = now_ms();
    for (int i = 0; i < N; ++i) {
        hipSetDevice(1);
        hipSetDevice(0);
    }
    double t1 = now_ms();
    printf("switch 0<->1 x%d (2 switches/iter): %.1f ms total, %.2f us per switch\n",
           N, t1 - t0, (t1 - t0) * 1000.0 / (2.0 * N));

    // 2) redundant set on same device (no-op cost)
    hipSetDevice(0);
    t0 = now_ms();
    for (int i = 0; i < N; ++i) hipSetDevice(0);
    t1 = now_ms();
    printf("set same device x%d: %.2f us each\n", N, (t1 - t0) * 1000.0 / N);

    // 3) hipStreamQuery cost (the "flush WDDM queue" call)
    hipSetDevice(1);
    t0 = now_ms();
    for (int i = 0; i < N; ++i) hipStreamQuery(s1);
    t1 = now_ms();
    printf("hipStreamQuery x%d: %.2f us each\n", N, (t1 - t0) * 1000.0 / N);

    // 4) empty kernel launch
    t0 = now_ms();
    for (int i = 0; i < N; ++i) nop<<<1, 32, 0, s1>>>();
    hipStreamSynchronize(s1);
    t1 = now_ms();
    printf("empty kernel launch x%d: %.2f us each\n", N, (t1 - t0) * 1000.0 / N);

    // 5) 32KB H2D over the USB4 eGPU
    void* d = nullptr; hipMalloc(&d, 32768);
    void* h = nullptr; hipHostMalloc(&h, 32768, 0);
    t0 = now_ms();
    for (int i = 0; i < N; ++i) hipMemcpyAsync(d, h, 32768, hipMemcpyHostToDevice, s1);
    hipStreamSynchronize(s1);
    t1 = now_ms();
    printf("32KB H2D async x%d: %.2f us each (%.2f GB/s)\n",
           N, (t1 - t0) * 1000.0 / N, 32768.0 * N / ((t1 - t0) / 1000.0) / 1e9);

    hipStreamDestroy(s0); hipStreamDestroy(s1);
    return 0;
}

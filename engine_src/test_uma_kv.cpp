#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdint>

__global__ void k_sum_u32(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (size_t i = idx; i < n; i += stride) acc ^= src[i];
    if (idx == 0) dst[0] = acc;
}

static void bench_dev(int dev, void* h_ptr, size_t max_bytes) {
    hipError_t e = hipSetDevice(dev);
    if (e != hipSuccess) { printf("dev %d hipSetDevice err=%d\n", dev, (int)e); return; }
    void* d_ptr = nullptr;
    e = hipHostGetDevicePointer(&d_ptr, h_ptr, 0);
    if (e != hipSuccess) { printf("dev %d hipHostGetDevicePointer err=%d (%s)\n", dev, (int)e, hipGetErrorString(e)); return; }
    uint32_t* d_out = nullptr;
    hipMalloc(&d_out, 16);

    size_t sizes[] = {64*1024, 512*1024, 2160*1024, 16*1024*1024};
    for (size_t sz : sizes) {
        if (sz > max_bytes) continue;
        size_t n = sz / 4;
        // warmup
        hipLaunchKernelGGL(k_sum_u32, dim3(64), dim3(256), 0, 0, (const uint32_t*)d_ptr, d_out, n);
        e = hipDeviceSynchronize();
        if (e != hipSuccess) { printf("dev %d sync err=%d (%s)\n", dev, (int)e, hipGetErrorString(e)); return; }
        int iters = (sz <= 2160*1024) ? 20 : 5;
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            hipLaunchKernelGGL(k_sum_u32, dim3(64), dim3(256), 0, 0, (const uint32_t*)d_ptr, d_out, n);
        }
        hipDeviceSynchronize();
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
        double gbps = (sz / (1024.0 * 1024.0 * 1024.0)) / (ms / 1000.0);
        printf("  dev %d read %6.1f KiB from hipHostMalloc: %6.3f ms (%6.2f GB/s)\n",
               dev, sz / 1024.0, ms, gbps);
    }
    hipFree(d_out);
}

int main() {
    int cnt = 0;
    hipGetDeviceCount(&cnt);
    printf("HIP devices: %d\n", cnt);
    void* h_ptr = nullptr;
    size_t max_bytes = 64 * 1024 * 1024;
    hipError_t e = hipHostMalloc(&h_ptr, max_bytes, hipHostMallocMapped);
    if (e != hipSuccess) {
        printf("hipHostMalloc failed: %d (%s)\n", (int)e, hipGetErrorString(e));
        return 1;
    }
    memset(h_ptr, 0x5A, max_bytes);
    for (int d = 0; d < cnt; ++d) bench_dev(d, h_ptr, max_bytes);
    hipHostFree(h_ptr);
    return 0;
}

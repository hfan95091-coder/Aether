#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cstdio>

__global__ void add_kernel(float* out, const float* a, float b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b;
}

int main() {
    int cnt = 0;
    hipError_t e = hipGetDeviceCount(&cnt);
    printf("hipGetDeviceCount=%d rc=%d\n", cnt, (int)e);
    for (int d = 0; d < cnt; ++d) {
        hipSetDevice(d);
        hipDeviceProp_t prop{};
        hipGetDeviceProperties(&prop, d);
        float *da, *do_;
        hipMalloc(&da, 1024 * sizeof(float));
        hipMalloc(&do_, 1024 * sizeof(float));
        float h = 3.0f;
        hipMemcpy(da, &h, sizeof(float), hipMemcpyHostToDevice);
        hipLaunchKernelGGL(add_kernel, dim3(4), dim3(256), 0, 0, do_, da, 4.5f, 1024);
        hipDeviceSynchronize();
        float res = 0.0f;
        hipMemcpy(&res, do_, sizeof(float), hipMemcpyDeviceToHost);
        rocblas_handle hrb;
        rocblas_status rs = rocblas_create_handle(&hrb);
        if (rs == rocblas_status_success) rocblas_destroy_handle(hrb);
        printf("Dev %d: %s (%s) kernel_res=%.1f rocblas_rc=%d\n", d, prop.name, prop.gcnArchName, res, (int)rs);
        hipFree(da); hipFree(do_);
    }
    return 0;
}

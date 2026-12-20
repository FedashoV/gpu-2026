#include "gemm_cublas.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstddef>

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                              const std::vector<float>& b,
                              int n) {
    if (n <= 0) {
        return {};
    }

    const std::size_t total_elems = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
    const std::size_t bytes = total_elems * sizeof(float);

    static cublasHandle_t handle = nullptr;
    if (handle == nullptr) {
        cublasCreate(&handle);
    }

    static float* d_a = nullptr;
    static float* d_b = nullptr;
    static float* d_c = nullptr;
    static std::size_t allocated_bytes = 0;

    if (bytes > allocated_bytes) {
        if (d_a != nullptr) {
            cudaFree(d_a);
            cudaFree(d_b);
            cudaFree(d_c);
        }
        cudaMalloc(&d_a, bytes);
        cudaMalloc(&d_b, bytes);
        cudaMalloc(&d_c, bytes);
        allocated_bytes = bytes;
    }

    cudaMemcpyAsync(d_a, a.data(), bytes, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(d_b, b.data(), bytes, cudaMemcpyHostToDevice, 0);

    const float alpha = 1.0f;
    const float beta = 0.0f;

    cublasSgemm(handle,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                n,
                n,
                n,
                &alpha,
                d_b,
                n,
                d_a,
                n,
                &beta,
                d_c,
                n);

    std::vector<float> c(total_elems);

    cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost);

    return c;
}

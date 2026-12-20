#include "naive_gemm_cuda.h"

#include <cuda_runtime.h>
#include <cstddef>

namespace {

constexpr int kBlockX = 32;
constexpr int kBlockY = 8;
constexpr int kRowsPerThread = 4;

__global__ void NaiveGemmKernel(const float* __restrict__ a,
                                const float* __restrict__ b,
                                float* __restrict__ c,
                                int n) {
    const int col = blockIdx.x * kBlockX + threadIdx.x;
    const int row_base = blockIdx.y * (kBlockY * kRowsPerThread) + threadIdx.y * kRowsPerThread;

    if (col >= n || row_base >= n) {
        return;
    }

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;

    const float* a0 = a + static_cast<std::size_t>(row_base) * n;
    const float* a1 = a0 + n;
    const float* a2 = a1 + n;
    const float* a3 = a2 + n;
    const float* b_col = b + col;

    #pragma unroll 8
    for (int k = 0; k < n; ++k) {
        const float b_val = b_col[static_cast<std::size_t>(k) * n];
        sum0 = __fmaf_rn(a0[k], b_val, sum0);
        if (row_base + 1 < n) sum1 = __fmaf_rn(a1[k], b_val, sum1);
        if (row_base + 2 < n) sum2 = __fmaf_rn(a2[k], b_val, sum2);
        if (row_base + 3 < n) sum3 = __fmaf_rn(a3[k], b_val, sum3);
    }

    c[static_cast<std::size_t>(row_base) * n + col] = sum0;
    if (row_base + 1 < n) c[static_cast<std::size_t>(row_base + 1) * n + col] = sum1;
    if (row_base + 2 < n) c[static_cast<std::size_t>(row_base + 2) * n + col] = sum2;
    if (row_base + 3 < n) c[static_cast<std::size_t>(row_base + 3) * n + col] = sum3;
}

}  // namespace

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    if (n <= 0) {
        return {};
    }

    const std::size_t total_elems = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
    const std::size_t bytes = total_elems * sizeof(float);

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

    const dim3 block(kBlockX, kBlockY);
    const dim3 grid((n + kBlockX - 1) / kBlockX,
                    (n + (kBlockY * kRowsPerThread) - 1) / (kBlockY * kRowsPerThread));

    NaiveGemmKernel<<<grid, block, 0, 0>>>(d_a, d_b, d_c, n);

    std::vector<float> c(total_elems);

    cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost);

    return c;
}

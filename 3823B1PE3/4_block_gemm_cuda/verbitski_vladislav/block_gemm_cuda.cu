#include "block_gemm_cuda.h"

#include <cuda_runtime.h>
#include <cstddef>

namespace {

constexpr int kTileM = 64;
constexpr int kTileN = 64;
constexpr int kTileK = 16;
constexpr int kThreadTileM = 4;
constexpr int kThreadTileN = 4;
constexpr int kBlockDimX = kTileN / kThreadTileN;
constexpr int kBlockDimY = kTileM / kThreadTileM;

__global__ void BlockGemmKernel(const float* __restrict__ a,
                                const float* __restrict__ b,
                                float* __restrict__ c,
                                int n) {
    __shared__ float shared_a[kTileK][kTileM + 4];
    __shared__ float shared_b[kTileK][kTileN + 4];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * kBlockDimX + tx;

    const int block_row = blockIdx.y * kTileM;
    const int block_col = blockIdx.x * kTileN;

    float reg_c[kThreadTileM][kThreadTileN] = {{0.0f}};
    float reg_a[kThreadTileM];
    float reg_b[kThreadTileN];

    const int a_load_row = tid / 16;
    const int a_load_col = tid % 16;
    const int b_load_row = tid / 64;
    const int b_load_col = tid % 64;

    for (int tile_k = 0; tile_k < n; tile_k += kTileK) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = a_load_row + i * 16;
            const int global_r = block_row + r;
            const int global_c = tile_k + a_load_col;
            shared_a[a_load_col][r] = (global_r < n && global_c < n)
                                          ? a[static_cast<std::size_t>(global_r) * n + global_c]
                                          : 0.0f;
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = b_load_row + i * 4;
            const int global_r = tile_k + r;
            const int global_c = block_col + b_load_col;
            shared_b[r][b_load_col] = (global_r < n && global_c < n)
                                          ? b[static_cast<std::size_t>(global_r) * n + global_c]
                                          : 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < kTileK; ++k) {
            #pragma unroll
            for (int i = 0; i < kThreadTileM; ++i) {
                reg_a[i] = shared_a[k][ty * kThreadTileM + i];
            }
            #pragma unroll
            for (int j = 0; j < kThreadTileN; ++j) {
                reg_b[j] = shared_b[k][tx * kThreadTileN + j];
            }
            #pragma unroll
            for (int i = 0; i < kThreadTileM; ++i) {
                #pragma unroll
                for (int j = 0; j < kThreadTileN; ++j) {
                    reg_c[i][j] = __fmaf_rn(reg_a[i], reg_b[j], reg_c[i][j]);
                }
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < kThreadTileM; ++i) {
        const int global_r = block_row + ty * kThreadTileM + i;
        if (global_r < n) {
            #pragma unroll
            for (int j = 0; j < kThreadTileN; ++j) {
                const int global_c = block_col + tx * kThreadTileN + j;
                if (global_c < n) {
                    c[static_cast<std::size_t>(global_r) * n + global_c] = reg_c[i][j];
                }
            }
        }
    }
}

}  // namespace

std::vector<float> BlockGemmCUDA(const std::vector<float>& a,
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

    const dim3 block(kBlockDimX, kBlockDimY);
    const dim3 grid((n + kTileN - 1) / kTileN, (n + kTileM - 1) / kTileM);

    BlockGemmKernel<<<grid, block, 0, 0>>>(d_a, d_b, d_c, n);

    std::vector<float> c(total_elems);

    cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost);

    return c;
}

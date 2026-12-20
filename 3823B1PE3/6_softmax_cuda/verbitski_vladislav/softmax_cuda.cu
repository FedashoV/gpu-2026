#include "softmax_cuda.h"

#include <cuda_runtime.h>
#include <cfloat>
#include <cstddef>

namespace {

constexpr int kBlockSize = 256;
constexpr int kWarpSize = 32;

__device__ __forceinline__ float WarpReduceMax(float val) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ float WarpReduceSum(float val) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ float BlockReduceMax(float val) {
    __shared__ float shared[kBlockSize / kWarpSize];
    const int lane = threadIdx.x % kWarpSize;
    const int wid = threadIdx.x / kWarpSize;

    val = WarpReduceMax(val);
    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < kBlockSize / kWarpSize) ? shared[lane] : -FLT_MAX;
    if (wid == 0) {
        val = WarpReduceMax(val);
    }
    __syncthreads();
    return val;
}

__device__ float BlockReduceSum(float val) {
    __shared__ float shared[kBlockSize / kWarpSize];
    const int lane = threadIdx.x % kWarpSize;
    const int wid = threadIdx.x / kWarpSize;

    val = WarpReduceSum(val);
    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < kBlockSize / kWarpSize) ? shared[lane] : 0.0f;
    if (wid == 0) {
        val = WarpReduceSum(val);
    }
    __syncthreads();
    return val;
}

__global__ void SoftmaxKernel(const float* __restrict__ in,
                              float* __restrict__ out,
                              int row_size) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const std::size_t row_offset = static_cast<std::size_t>(row) * static_cast<std::size_t>(row_size);

    const float* row_in = in + row_offset;
    float* row_out = out + row_offset;

    float local_max = -FLT_MAX;
    for (int i = tid; i < row_size; i += kBlockSize) {
        local_max = fmaxf(local_max, row_in[i]);
    }

    __shared__ float shared_max;
    const float reduced_max = BlockReduceMax(local_max);
    if (tid == 0) {
        shared_max = reduced_max;
    }
    __syncthreads();
    const float row_max = shared_max;

    float local_sum = 0.0f;
    for (int i = tid; i < row_size; i += kBlockSize) {
        const float exp_val = __expf(row_in[i] - row_max);
        row_out[i] = exp_val;
        local_sum += exp_val;
    }

    __shared__ float shared_inv_sum;
    const float reduced_sum = BlockReduceSum(local_sum);
    if (tid == 0) {
        shared_inv_sum = __fdividef(1.0f, reduced_sum);
    }
    __syncthreads();
    const float inv_sum = shared_inv_sum;

    for (int i = tid; i < row_size; i += kBlockSize) {
        row_out[i] *= inv_sum;
    }
}

}  // namespace

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    if (input.empty() || row_count <= 0) {
        return {};
    }

    const std::size_t total_elems = input.size();
    const int row_size = static_cast<int>(total_elems / static_cast<std::size_t>(row_count));
    const std::size_t bytes = total_elems * sizeof(float);

    static float* d_in = nullptr;
    static float* d_out = nullptr;
    static std::size_t allocated_bytes = 0;

    if (bytes > allocated_bytes) {
        if (d_in != nullptr) {
            cudaFree(d_in);
            cudaFree(d_out);
        }
        cudaMalloc(&d_in, bytes);
        cudaMalloc(&d_out, bytes);
        allocated_bytes = bytes;
    }

    cudaMemcpyAsync(d_in, input.data(), bytes, cudaMemcpyHostToDevice, 0);

    SoftmaxKernel<<<row_count, kBlockSize, 0, 0>>>(d_in, d_out, row_size);

    std::vector<float> result(total_elems);

    cudaMemcpy(result.data(), d_out, bytes, cudaMemcpyDeviceToHost);

    return result;
}

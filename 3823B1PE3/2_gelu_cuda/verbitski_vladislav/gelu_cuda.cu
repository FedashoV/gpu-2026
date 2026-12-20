#include "gelu_cuda.h"

#include <cuda_runtime.h>
#include <cstddef>

namespace {

    __device__ __forceinline__ float GeluElem(float x) {
       
        constexpr float kAlpha = -1.5957691216057308f;
        constexpr float kBeta = 0.044715f;
        const float x3 = x * x * x;
        const float inner = kAlpha * (x + kBeta * x3);
        return x / (1.0f + __expf(inner));
    }

    __global__ void GeluKernel(const float* __restrict__ in,
        float* __restrict__ out,
        std::size_t size) {
        const std::size_t vec_size = size / 4;
        const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

        if (idx < vec_size) {
            const float4 v = reinterpret_cast<const float4*>(in)[idx];
            float4 res;
            res.x = GeluElem(v.x);
            res.y = GeluElem(v.y);
            res.z = GeluElem(v.z);
            res.w = GeluElem(v.w);
            reinterpret_cast<float4*>(out)[idx] = res;
        }

        
        const std::size_t tail_start = vec_size * 4;
        if (idx == 0) {
            for (std::size_t i = tail_start; i < size; ++i) {
                out[i] = GeluElem(in[i]);
            }
        }
    }

}  

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    const std::size_t size = input.size();
    if (size == 0) {
        return {};
    }

    const std::size_t bytes = size * sizeof(float);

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

    constexpr int kBlockSize = 256;
    const std::size_t vec_size = size / 4;
    const std::size_t work_items = (vec_size > 0) ? vec_size : 1;
    const int num_blocks = static_cast<int>((work_items + kBlockSize - 1) / kBlockSize);

    GeluKernel << <num_blocks, kBlockSize, 0, 0 >> > (d_in, d_out, size);

    std::vector<float> result(size);

    cudaMemcpy(result.data(), d_out, bytes, cudaMemcpyDeviceToHost);

    return result;
}

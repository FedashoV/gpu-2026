#include "softmax_cuda.h"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstddef>
#include <future>
#include <map>
#include <stdexcept>

namespace {

void Check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

class DeviceBuffer {
public:
    explicit DeviceBuffer(int device) : device_(device) {}

    ~DeviceBuffer() {
        if (data_ == nullptr) {
            return;
        }
        int previous;
        if (cudaGetDevice(&previous) == cudaSuccess && cudaSetDevice(device_) == cudaSuccess) {
            cudaFree(data_);
            if (previous != device_) {
                cudaSetDevice(previous);
            }
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    float* Reserve(std::size_t count) {
        if (count > capacity_) {
            if (data_ != nullptr) {
                Check(cudaFree(data_));
                data_ = nullptr;
                capacity_ = 0;
            }
            Check(cudaMalloc(reinterpret_cast<void**>(&data_), count * sizeof(float)));
            capacity_ = count;
        }
        return data_;
    }

private:
    int device_;
    float* data_ = nullptr;
    std::size_t capacity_ = 0;
};

DeviceBuffer& CurrentBuffer() {
    int device;
    Check(cudaGetDevice(&device));
    thread_local std::map<int, DeviceBuffer> buffers;
    return buffers.try_emplace(device, device).first->second;
}

constexpr int threads = 256;
constexpr int warps = threads / 32;

template <bool Maximum>
__device__ float Combine(float a, float b) {
    return Maximum ? fmaxf(a, b) : a + b;
}

template <bool Maximum>
__device__ float Reduce(float value, float* partials) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
#pragma unroll
    for (int step = 16; step > 0; step /= 2) {
        value = Combine<Maximum>(value, __shfl_down_sync(0xffffffff, value, step));
    }
    if (lane == 0) {
        partials[warp] = value;
    }
    __syncthreads();

    if (warp == 0) {
        value = lane < warps ? partials[lane] : (Maximum ? -CUDART_INF_F : 0.0f);
#pragma unroll
        for (int step = warps / 2; step > 0; step /= 2) {
            value = Combine<Maximum>(value, __shfl_down_sync(0xffffffff, value, step));
        }
        if (lane == 0) {
            partials[0] = value;
        }
    }
    __syncthreads();
    return partials[0];
}

template <int FixedWidth = 0>
__global__ void SoftmaxKernel(float* data, std::size_t runtime_width) {
    constexpr bool cached = FixedWidth != 0;
    constexpr int cache_size = cached ? FixedWidth / threads : 1;
    const auto width = cached ? FixedWidth : runtime_width;
    const auto lane = threadIdx.x;
    const auto count = cached ? cache_size : (width + threads - 1 - lane) / threads;
    auto* row = data + blockIdx.x * width;
    float values[cache_size];
    __shared__ float maxima[warps];
    __shared__ float totals[warps];

    float largest = -CUDART_INF_F;
#pragma unroll
    for (std::size_t i = 0; i < count; ++i) {
        const float value = row[lane + i * threads];
        if constexpr (cached) values[i] = value;
        largest = fmaxf(largest, value);
    }
    largest = Reduce<true>(largest, maxima);

    float sum = 0.0f;
#pragma unroll
    for (std::size_t i = 0; i < count; ++i) {
        const auto column = lane + i * threads;
        const float value = __expf((cached ? values[i] : row[column]) - largest);
        if constexpr (cached) {
            values[i] = value;
        } else {
            row[column] = value;
        }
        sum += value;
    }
    const float reciprocal = __frcp_rn(Reduce<false>(sum, totals));

#pragma unroll
    for (std::size_t i = 0; i < count; ++i) {
        const auto column = lane + i * threads;
        row[column] = (cached ? values[i] : row[column]) * reciprocal;
    }
}

}

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    if (input.empty() && row_count >= 0) {
        return {};
    }
    if (row_count <= 0 || input.size() % row_count != 0) {
        throw std::invalid_argument("Invalid row count");
    }

    const auto width = input.size() / row_count;
    const auto bytes = input.size() * sizeof(float);
    auto* data = CurrentBuffer().Reserve(input.size());
    std::future<std::vector<float>> pending;
    if (input.size() >= (1 << 22)) {
        pending = std::async(std::launch::async, [size = input.size()] {
            return std::vector<float>(size);
        });
    }
    Check(cudaMemcpy(data, input.data(), bytes, cudaMemcpyHostToDevice));
    switch (width) {
        case 1024: SoftmaxKernel<1024><<<row_count, threads>>>(data, width); break;
        case 4096: SoftmaxKernel<4096><<<row_count, threads>>>(data, width); break;
        case 8192: SoftmaxKernel<8192><<<row_count, threads>>>(data, width); break;
        case 16384: SoftmaxKernel<16384><<<row_count, threads>>>(data, width); break;
        default: SoftmaxKernel<0><<<row_count, threads>>>(data, width); break;
    }
    Check(cudaGetLastError());
    auto output = pending.valid() ? pending.get() : std::vector<float>(input.size());
    Check(cudaMemcpy(output.data(), data, bytes, cudaMemcpyDeviceToHost));
    return output;
}

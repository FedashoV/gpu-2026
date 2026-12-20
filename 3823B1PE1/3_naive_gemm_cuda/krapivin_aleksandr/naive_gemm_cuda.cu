#include "naive_gemm_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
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

__global__ void Multiply(const float* __restrict__ a, const float* __restrict__ b,
                         float* __restrict__ c, int n) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n || column >= n) {
        return;
    }

    const auto offset = static_cast<std::size_t>(row) * n;
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
        sum = fmaf(a[offset + k], b[static_cast<std::size_t>(k) * n + column], sum);
    }
    c[offset + column] = sum;
}

constexpr int rows_per_thread = 8;

__global__ void MultiplyPacked(const float* __restrict__ a, const float4* __restrict__ b,
                               float4* __restrict__ c, int n) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = rows_per_thread * (blockIdx.y * blockDim.y + threadIdx.y);
    const int width = n / 4;
    if (row >= n || column >= width) {
        return;
    }

    const auto offset = static_cast<std::size_t>(row) * n;
    float4 sums[rows_per_thread]{};
#pragma unroll 4
    for (int k = 0; k < n; ++k) {
        const float4 v = b[static_cast<std::size_t>(k) * width + column];
#pragma unroll
        for (int i = 0; i < rows_per_thread; ++i) {
            const float value = a[offset + static_cast<std::size_t>(i) * n + k];
            sums[i].x = fmaf(value, v.x, sums[i].x);
            sums[i].y = fmaf(value, v.y, sums[i].y);
            sums[i].z = fmaf(value, v.z, sums[i].z);
            sums[i].w = fmaf(value, v.w, sums[i].w);
        }
    }
    const auto output = static_cast<std::size_t>(row) * width + column;
#pragma unroll
    for (int i = 0; i < rows_per_thread; ++i) {
        c[output + static_cast<std::size_t>(i) * width] = sums[i];
    }
}

}


std::vector<float> NaiveGemmCUDA(const std::vector<float>& a, const std::vector<float>& b, int n) {
    if (n < 0) {
        throw std::invalid_argument("Negative matrix size");
    }
    const auto count = static_cast<std::size_t>(n) * n;
    if (a.size() != count || b.size() != count) {
        throw std::invalid_argument("Invalid matrix dimensions");
    }
    if (count == 0) {
        return {};
    }

    auto* left = CurrentBuffer().Reserve(3 * count);
    auto* right = left + count;
    auto* result = right + count;
    const auto bytes = count * sizeof(float);
    
    Check(cudaMemcpy(left, a.data(), bytes, cudaMemcpyHostToDevice));
    Check(cudaMemcpy(right, b.data(), bytes, cudaMemcpyHostToDevice));
    const dim3 threads(32, 4);
    if (n % rows_per_thread == 0 && n >= 32) {
        const dim3 blocks((n / 4 - 1) / threads.x + 1, (n - 1) / (rows_per_thread * threads.y) + 1);
        MultiplyPacked<<<blocks, threads>>>(left, reinterpret_cast<const float4*>(right),
                                           reinterpret_cast<float4*>(result), n);
    } else {
        const dim3 blocks((n - 1) / threads.x + 1, (n - 1) / threads.y + 1);
        Multiply<<<blocks, threads>>>(left, right, result, n);
    }
    Check(cudaGetLastError());
    std::vector<float> output(count);
    Check(cudaMemcpy(output.data(), result, bytes, cudaMemcpyDeviceToHost));
    return output;
}

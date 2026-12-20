#include "gelu_cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <future>
#include <map>
#include <stdexcept>
#include <algorithm>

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

__device__ float Activate(float x) {
    if (x < -10.0f) {
        return -0.0f;
    }
    const float z = 1.5957691216f * x * fmaf(0.044715f, x * x, 1.0f);
    const float e = __expf(-fabsf(z));
    return x * __fdividef(x < 0.0f ? e : 1.0f, 1.0f + e);
}

__global__ void GeluKernel(float* data, std::size_t size) {
    const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    const std::size_t stride = gridDim.x * blockDim.x;
    for (auto i = index; i < size; i += stride) {
        data[i] = Activate(data[i]);
    }
}

}

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    const auto size = input.size();
    if (size == 0) {
        return {};
    }

    auto* data = CurrentBuffer().Reserve(size);
    const auto bytes = size * sizeof(float);
    const auto blocks = static_cast<unsigned>(std::min<std::size_t>((size - 1) / 256 + 1, 4096));
    std::future<std::vector<float>> pending;
    if (size >= (1 << 22)) {
        pending = std::async(std::launch::async, [size] {
            return std::vector<float>(size);
        });
    }
    Check(cudaMemcpy(data, input.data(), bytes, cudaMemcpyHostToDevice));
    GeluKernel<<<blocks, 256>>>(data, size);
    Check(cudaGetLastError());
    auto output = pending.valid() ? pending.get() : std::vector<float>(size);
    Check(cudaMemcpy(output.data(), data, bytes, cudaMemcpyDeviceToHost));
    return output;
}

#include "block_gemm_cuda.h"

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

constexpr int tile = 64;
constexpr int depth = 16;
constexpr int edge = 8;
constexpr int outputs = tile / edge;

template <bool Aligned>
__global__ void MultiplyTiles(const float* __restrict__ a, const float* __restrict__ b,
                              float* __restrict__ c, int n) {
    __shared__ float left[depth][tile + 1];
    __shared__ float right[depth][tile];
    const int x = threadIdx.x;
    const int y = threadIdx.y;
    const int lane = y * edge + x;
    const int first_row = blockIdx.y * tile;
    const int first_column = blockIdx.x * tile;
    float sums[outputs][outputs]{};

    for (int start = 0; start < n; start += depth) {
#pragma unroll
        for (int i = lane; i < tile * depth; i += edge * edge) {
            const int a_row = i / depth;
            const int a_k = i % depth;
            const int b_k = i / tile;
            const int b_column = i % tile;
            const int row = first_row + a_row;
            const int column = first_column + b_column;
            left[a_k][a_row] = (Aligned || (row < n && start + a_k < n))
                ? a[static_cast<std::size_t>(row) * n + start + a_k] : 0.0f;
            right[b_k][b_column] = (Aligned || (column < n && start + b_k < n))
                ? b[static_cast<std::size_t>(start + b_k) * n + column] : 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < depth; ++k) {
#pragma unroll
            for (int i = 0; i < outputs; ++i) {
                const float value = left[k][y + i * edge];
#pragma unroll
                for (int j = 0; j < outputs; ++j) {
                    sums[i][j] = fmaf(value, right[k][x + j * edge], sums[i][j]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < outputs; ++i) {
        const int row = first_row + y + i * edge;
#pragma unroll
        for (int j = 0; j < outputs; ++j) {
            const int column = first_column + x + j * edge;
            if (Aligned || (row < n && column < n)) {
                c[static_cast<std::size_t>(row) * n + column] = sums[i][j];
            }
        }
    }
}

}


std::vector<float> BlockGemmCUDA(const std::vector<float>& a, const std::vector<float>& b, int n) {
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
    const auto tiles = static_cast<unsigned>((n - 1) / tile + 1);
    const dim3 blocks(tiles, tiles);
    const dim3 threads(edge, edge);
    if (n % tile == 0) {
        MultiplyTiles<true><<<blocks, threads>>>(left, right, result, n);
    } else {
        MultiplyTiles<false><<<blocks, threads>>>(left, right, result, n);
    }
    Check(cudaGetLastError());
    std::vector<float> output(count);
    Check(cudaMemcpy(output.data(), result, bytes, cudaMemcpyDeviceToHost));
    return output;
}

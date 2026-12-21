#include "softmax_cuda.h"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void CheckCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t bytes) {
        CheckCuda(cudaMalloc(reinterpret_cast<void**>(&data_), bytes),
                  "cudaMalloc");
    }

    ~DeviceBuffer() {
        if (data_ != nullptr) {
            cudaFree(data_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    float* get() const noexcept {
        return data_;
    }

private:
    float* data_ = nullptr;
};

__global__ void RowSoftmaxKernel(
    const float* input,
    float* output,
    std::size_t row_size
) {
    extern __shared__ float reduction[];

    const unsigned int tid = threadIdx.x;
    const std::size_t row_offset =
        static_cast<std::size_t>(blockIdx.x) * row_size;

    const float* row_input = input + row_offset;
    float* row_output = output + row_offset;

    // Each thread finds the maximum among its assigned elements
    float local_max = -CUDART_INF_F;
    for (std::size_t col = tid; col < row_size; col += blockDim.x) {
        local_max = fmaxf(local_max, row_input[col]);
    }

    reduction[tid] = local_max;
    __syncthreads();

    // Reduce per-thread maxima to obtain the maximum of this row
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            reduction[tid] = fmaxf(reduction[tid], reduction[tid + stride]);
        }
        __syncthreads();
    }

    const float row_max = reduction[0];

    // calculate the sum of exp(x - row_max) for this row
    float local_sum = 0.0f;
    for (std::size_t col = tid; col < row_size; col += blockDim.x) {
        local_sum += expf(row_input[col] - row_max);
    }

    reduction[tid] = local_sum;
    __syncthreads();

    // Reduce per-thread sums to obtain the normalization denominator
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            reduction[tid] += reduction[tid + stride];
        }
        __syncthreads();
    }

    const float inverse_sum = 1.0f / reduction[0];

    // write normalized values. Reads are coalesced across each warp
    for (std::size_t col = tid; col < row_size; col += blockDim.x) {
        const float value = expf(row_input[col] - row_max);
        row_output[col] = value * inverse_sum;
    }
}

unsigned int ChooseBlockSize(std::size_t row_size) {
    constexpr unsigned int kMaxThreads = 256;

    const std::size_t limit = std::min<std::size_t>(row_size, kMaxThreads);
    unsigned int threads = 1;

    // Use a power-of-two block to make the shared-memory reduction simple.
    while (static_cast<std::size_t>(threads) * 2 <= limit) {
        threads *= 2;
    }

    return threads;
}

} // namespace

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    if (row_count <= 0) {
        throw std::invalid_argument("row_count must be positive");
    }

    if (input.empty()) {
        return {};
    }

    const std::size_t rows = static_cast<std::size_t>(row_count);
    if (input.size() % rows != 0) {
        throw std::invalid_argument(
            "input size must be divisible by row_count");
    }

    const std::size_t row_size = input.size() / rows;
    if (row_size == 0) {
        return {};
    }

    if (input.size() > std::numeric_limits<std::size_t>::max() /
                           (2 * sizeof(float))) {
        throw std::length_error("input is too large for CUDA allocation");
    }

    const std::size_t bytes = input.size() * sizeof(float);
    DeviceBuffer device_storage(bytes * 2);

    float* device_input = device_storage.get();
    float* device_output = device_input + input.size();

    CheckCuda(cudaMemcpy(device_input, input.data(), bytes,
                         cudaMemcpyHostToDevice),
              "cudaMemcpy host-to-device");

    const unsigned int threads = ChooseBlockSize(row_size);
    const dim3 grid(static_cast<unsigned int>(row_count));
    const dim3 block(threads);

    RowSoftmaxKernel<<<grid, block, threads * sizeof(float)>>>(
        device_input, device_output, row_size);

    CheckCuda(cudaGetLastError(), "RowSoftmaxKernel launch");

    std::vector<float> output(input.size());
    CheckCuda(cudaMemcpy(output.data(), device_output, bytes,
                         cudaMemcpyDeviceToHost),
              "cudaMemcpy device-to-host");

    return output;
}

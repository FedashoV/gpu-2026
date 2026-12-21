#include "gemm_cublas.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <future>
#include <map>
#include <stdexcept>
#include <string>

namespace {

void Check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

void Check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cuBLAS error " + std::to_string(static_cast<int>(status)));
    }
}

struct Workspace {
    int device;
    cublasHandle_t handle = nullptr;
    std::array<cudaStream_t, 4> streams{};
    float* buffer = nullptr;
    std::size_t capacity = 0;

    explicit Workspace(int id) : device(id) {}
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;

    ~Workspace() {
        int previous;
        if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device) != cudaSuccess) {
            return;
        }
        if (handle) cublasDestroy(handle);
        for (auto stream : streams) {
            if (stream) cudaStreamDestroy(stream);
        }
        if (buffer) cudaFree(buffer);
        if (previous != device) cudaSetDevice(previous);
    }

    void Prepare(std::size_t count, int parts) {
        if (!handle) Check(cublasCreate(&handle));
        for (int i = 0; i < parts; ++i) {
            if (!streams[i]) Check(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
        }
        if (count > capacity) {
            if (buffer) {
                Check(cudaFree(buffer));
                buffer = nullptr;
                capacity = 0;
            }
            Check(cudaMalloc(reinterpret_cast<void**>(&buffer), count * sizeof(float)));
            capacity = count;
        }
    }
};

}

std::vector<float> GemmCUBLAS(const std::vector<float>& a, const std::vector<float>& b, int n) {
    if (n < 0 || a.size() != static_cast<std::size_t>(n) * n || a.size() != b.size()) {
        throw std::invalid_argument("Invalid matrix dimensions");
    }
    const auto count = a.size();
    if (count == 0) {
        return {};
    }

    int device;
    Check(cudaGetDevice(&device));
    thread_local std::map<int, Workspace> workspaces;
    auto& work = workspaces.try_emplace(device, device).first->second;
    const int parts = n >= 1024 && n % 256 == 0 ? 4 : 1;
    const int rows = n / parts;
    const auto elements = static_cast<std::size_t>(rows) * n;
    const auto bytes = elements * sizeof(float);
    work.Prepare(3 * count, parts);

    auto* left = work.buffer;
    auto* right = left + count;
    auto* result = right + count;
    auto output = std::async(parts > 1 ? std::launch::async : std::launch::deferred,
                             [count] { return std::vector<float>(count); });
    std::vector<float> host;
    const float alpha = 1.0f;
    const float beta = 0.0f;

    try {
        Check(cudaMemcpyAsync(right, b.data(), count * sizeof(float),
                              cudaMemcpyHostToDevice, work.streams[0]));
        Check(cudaStreamSynchronize(work.streams[0]));
        for (int part = 0; part < parts; ++part) {
            const auto offset = part * elements;
            const auto stream = work.streams[part];
            Check(cudaMemcpyAsync(left + offset, a.data() + offset, bytes,
                                  cudaMemcpyHostToDevice, stream));
            Check(cublasSetStream(work.handle, stream));
            Check(cublasSgemm(work.handle, CUBLAS_OP_N, CUBLAS_OP_N, n, rows, n,
                              &alpha, right, n, left + offset, n, &beta, result + offset, n));
        }

        host = output.get();
        for (int part = 0; part < parts; ++part) {
            const auto offset = part * elements;
            Check(cudaMemcpyAsync(host.data() + offset, result + offset, bytes,
                                  cudaMemcpyDeviceToHost, work.streams[part]));
        }
        for (int part = 0; part < parts; ++part) {
            Check(cudaStreamSynchronize(work.streams[part]));
        }
    } catch (...) {
        for (int part = 0; part < parts; ++part) {
            cudaStreamSynchronize(work.streams[part]);
        }
        throw;
    }
    return host;
}

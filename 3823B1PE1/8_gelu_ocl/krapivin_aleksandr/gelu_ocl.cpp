#include "gelu_ocl.h"

#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#include <CL/cl.h>

#include <cstddef>
#include <future>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

constexpr char source[] = R"CLC(
inline float gelu(float x) {
    const float z = 1.5957691216f * x * fma(0.044715f, x * x, 1.0f);
    const float e = native_exp(-fabs(z));
    const float result = x * native_divide(x < 0.0f ? e : 1.0f, 1.0f + e);
    return x < -10.0f ? -0.0f : result;
}

__kernel void activate(__global float* values, ulong count) {
    const size_t index = get_global_id(0);
    if (index < count) {
        values[index] = gelu(values[index]);
    }
}
)CLC";

void Check(cl_int status, const char* operation) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed with OpenCL error "
                                 + std::to_string(status));
    }
}

class Workspace {
public:
    ~Workspace() {
        if (buffer_) clReleaseMemObject(buffer_);
        if (kernel_) clReleaseKernel(kernel_);
        if (program_) clReleaseProgram(program_);
        if (queue_) clReleaseCommandQueue(queue_);
        if (context_) clReleaseContext(context_);
    }

    void Initialize(int platform_index) {
        cl_uint count = 0;
        Check(clGetPlatformIDs(0, nullptr, &count), "clGetPlatformIDs");
        if (platform_index < 0 || static_cast<cl_uint>(platform_index) >= count) {
            throw std::out_of_range("OpenCL platform index");
        }
        std::vector<cl_platform_id> platforms(count);
        Check(clGetPlatformIDs(count, platforms.data(), nullptr), "clGetPlatformIDs");
        const auto platform = platforms[platform_index];

        cl_device_id device;
        Check(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr), "clGetDeviceIDs");
        const cl_context_properties properties[] = {
            CL_CONTEXT_PLATFORM, reinterpret_cast<cl_context_properties>(platform), 0
        };

        cl_int status;
        context_ = clCreateContext(properties, 1, &device, nullptr, nullptr, &status);
        Check(status, "clCreateContext");
        queue_ = clCreateCommandQueue(context_, device, 0, &status);
        Check(status, "clCreateCommandQueue");

        const char* code = source;
        program_ = clCreateProgramWithSource(context_, 1, &code, nullptr, &status);
        Check(status, "clCreateProgramWithSource");
        status = clBuildProgram(program_, 1, &device, nullptr, nullptr, nullptr);
        if (status != CL_SUCCESS) {
            std::size_t length = 0;
            clGetProgramBuildInfo(program_, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &length);
            std::string log(length, '\0');
            if (length != 0) {
                clGetProgramBuildInfo(program_, device, CL_PROGRAM_BUILD_LOG, length, log.data(), nullptr);
                if (log.back() == '\0') {
                    log.pop_back();
                }
            }
            throw std::runtime_error("clBuildProgram failed: " + log);
        }
        kernel_ = clCreateKernel(program_, "activate", &status);
        Check(status, "clCreateKernel");
    }

    std::vector<float> Run(const std::vector<float>& input) {
        const auto bytes = input.size() * sizeof(float);
        if (bytes > capacity_) {
            if (buffer_) {
                Check(clReleaseMemObject(buffer_), "clReleaseMemObject");
                buffer_ = nullptr;
                capacity_ = 0;
            }
            cl_int status;
            buffer_ = clCreateBuffer(context_, CL_MEM_READ_WRITE, bytes, nullptr, &status);
            Check(status, "clCreateBuffer");
            capacity_ = bytes;
        }

        const auto size = static_cast<cl_ulong>(input.size());
        Check(clSetKernelArg(kernel_, 0, sizeof(buffer_), &buffer_), "clSetKernelArg");
        Check(clSetKernelArg(kernel_, 1, sizeof(size), &size), "clSetKernelArg");
        const std::size_t global = input.size();
        std::future<std::vector<float>> pending;
        if (input.size() >= (1 << 22)) {
            pending = std::async(std::launch::async, [size = input.size()] {
                return std::vector<float>(size);
            });
        }
        Check(clEnqueueWriteBuffer(queue_, buffer_, CL_TRUE, 0, bytes, input.data(),
                                   0, nullptr, nullptr), "clEnqueueWriteBuffer");
        Check(clEnqueueNDRangeKernel(queue_, kernel_, 1, nullptr, &global, nullptr,
                                     0, nullptr, nullptr), "clEnqueueNDRangeKernel");
        auto output = pending.valid() ? pending.get() : std::vector<float>(input.size());
        Check(clEnqueueReadBuffer(queue_, buffer_, CL_TRUE, 0, bytes, output.data(),
                                  0, nullptr, nullptr), "clEnqueueReadBuffer");
        return output;
    }

private:
    cl_context context_ = nullptr;
    cl_command_queue queue_ = nullptr;
    cl_program program_ = nullptr;
    cl_kernel kernel_ = nullptr;
    cl_mem buffer_ = nullptr;
    std::size_t capacity_ = 0;
};

}

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    if (input.empty()) {
        return {};
    }

    thread_local std::map<int, std::unique_ptr<Workspace>> workspaces;
    auto& workspace = workspaces[platform];
    if (!workspace) {
        auto prepared = std::make_unique<Workspace>();
        prepared->Initialize(platform);
        workspace = std::move(prepared);
    }
    return workspace->Run(input);
}

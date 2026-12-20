#include "gelu_ocl.h"

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <cstddef>
#include <vector>

namespace {

    const char* kGeluKernelSource = R"CLC(
inline float4 gelu_vec4(float4 x) {
    const float4 alpha = (float4)(-1.5957691216057308f);
    const float4 beta = (float4)(0.044715f);
    const float4 one = (float4)(1.0f);
    float4 x3 = x * x * x;
    float4 inner = alpha * (x + beta * x3);
    return x / (one + native_exp(inner));
}

inline float gelu_scalar(float x) {
    const float alpha = -1.5957691216057308f;
    const float beta = 0.044715f;
    float x3 = x * x * x;
    float inner = alpha * (x + beta * x3);
    return x / (1.0f + native_exp(inner));
}

__kernel void gelu_kernel(__global const float* restrict in,
                          __global float* restrict out,
                          const ulong size) {
    const ulong vec_size = size / 4;
    const ulong idx = get_global_id(0);

    if (idx < vec_size) {
        float4 v = vload4(idx, in);
        vstore4(gelu_vec4(v), idx, out);
    }

    if (idx == 0) {
        const ulong tail_start = vec_size * 4;
        for (ulong i = tail_start; i < size; ++i) {
            out[i] = gelu_scalar(in[i]);
        }
    }
}
)CLC";

}  // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    const std::size_t size = input.size();
    if (size == 0) {
        return {};
    }

    static bool initialized = false;
    static int cached_platform = -1;
    static cl_context context = nullptr;
    static cl_command_queue queue = nullptr;
    static cl_program program = nullptr;
    static cl_kernel kernel = nullptr;
    static cl_mem d_in = nullptr;
    static cl_mem d_out = nullptr;
    static std::size_t allocated_bytes = 0;

    if (!initialized || cached_platform != platform) {
        if (d_in != nullptr) {
            clReleaseMemObject(d_in);
            d_in = nullptr;
        }
        if (d_out != nullptr) {
            clReleaseMemObject(d_out);
            d_out = nullptr;
        }
        allocated_bytes = 0;
        if (kernel != nullptr) clReleaseKernel(kernel);
        if (program != nullptr) clReleaseProgram(program);
        if (queue != nullptr) clReleaseCommandQueue(queue);
        if (context != nullptr) clReleaseContext(context);

        cl_uint num_platforms = 0;
        clGetPlatformIDs(0, nullptr, &num_platforms);
        std::vector<cl_platform_id> platforms(num_platforms);
        clGetPlatformIDs(num_platforms, platforms.data(), nullptr);

        cl_platform_id selected_platform = platforms[platform];

        cl_uint num_devices = 0;
        clGetDeviceIDs(selected_platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &num_devices);
        std::vector<cl_device_id> devices(num_devices);
        clGetDeviceIDs(selected_platform, CL_DEVICE_TYPE_GPU, num_devices, devices.data(), nullptr);

        cl_device_id device = devices[0];

        context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, nullptr);
        queue = clCreateCommandQueue(context, device, 0, nullptr);

        program = clCreateProgramWithSource(context, 1, &kGeluKernelSource, nullptr, nullptr);
        clBuildProgram(program, 1, &device, "-cl-fast-relaxed-math", nullptr, nullptr);

        kernel = clCreateKernel(program, "gelu_kernel", nullptr);

        cached_platform = platform;
        initialized = true;
    }

    const std::size_t bytes = size * sizeof(float);

    if (bytes > allocated_bytes) {
        if (d_in != nullptr) clReleaseMemObject(d_in);
        if (d_out != nullptr) clReleaseMemObject(d_out);

        d_in = clCreateBuffer(context, CL_MEM_READ_ONLY, bytes, nullptr, nullptr);
        d_out = clCreateBuffer(context, CL_MEM_WRITE_ONLY, bytes, nullptr, nullptr);
        allocated_bytes = bytes;
    }

    clEnqueueWriteBuffer(queue, d_in, CL_FALSE, 0, bytes, input.data(), 0, nullptr, nullptr);

    const cl_ulong cl_size = static_cast<cl_ulong>(size);
    clSetKernelArg(kernel, 0, sizeof(cl_mem), &d_in);
    clSetKernelArg(kernel, 1, sizeof(cl_mem), &d_out);
    clSetKernelArg(kernel, 2, sizeof(cl_ulong), &cl_size);

    constexpr std::size_t kLocalSize = 256;
    const std::size_t vec_size = size / 4;
    const std::size_t work_items = (vec_size > 0) ? vec_size : 1;
    const std::size_t global_size = ((work_items + kLocalSize - 1) / kLocalSize) * kLocalSize;

    clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &global_size, &kLocalSize, 0, nullptr, nullptr);

    std::vector<float> result(size);

    clEnqueueReadBuffer(queue, d_out, CL_TRUE, 0, bytes, result.data(), 0, nullptr, nullptr);

    return result;
}


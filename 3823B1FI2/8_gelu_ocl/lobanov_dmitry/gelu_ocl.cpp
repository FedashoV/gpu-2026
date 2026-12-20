#define CL_TARGET_OPENCL_VERSION 120

#include "gelu_ocl.h"

#include <CL/cl.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

static const char kGeluKernelSource[] = R"CLC(
__kernel void gelu_kernel(
    __global const float* input,
    __global float* output,
    const ulong element_count)
{
    const size_t index = get_global_id(0);

    if ((ulong)index >= element_count) {
        return;
    }

    const float x = input[index];
    const float x3 = x * x * x;
    const float z = 0.7978845608028654f * (x + 0.044715f * x3);

    // Equivalent to 0.5f * x * (1.0f + tanh(z)), using exp() instead.
    output[index] = x / (1.0f + exp(-2.0f * z));
}
)CLC";

void CheckOpenCL(cl_int error, const char* operation) {
    if (error == CL_SUCCESS) {
        return;
    }

    std::ostringstream message;
    message << operation << " failed with OpenCL error " << error;
    throw std::runtime_error(message.str());
}

struct OpenCLRuntime {
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_kernel kernel = nullptr;
    cl_device_id device = nullptr;
    std::size_t max_work_group_size = 1;
    std::mutex execution_mutex;

    ~OpenCLRuntime() {
        if (kernel != nullptr) clReleaseKernel(kernel);
        if (program != nullptr) clReleaseProgram(program);
        if (queue != nullptr) clReleaseCommandQueue(queue);
        if (context != nullptr) clReleaseContext(context);
    }
};

struct OpenCLBuffers {
    cl_mem input = nullptr;
    cl_mem output = nullptr;

    ~OpenCLBuffers() {
        if (output != nullptr) clReleaseMemObject(output);
        if (input != nullptr) clReleaseMemObject(input);
    }
};

void InitializeRuntime(OpenCLRuntime& runtime, int platform_index) {
    cl_uint platform_count = 0;
    CheckOpenCL(clGetPlatformIDs(0, nullptr, &platform_count),
                "clGetPlatformIDs(count)");

    if (platform_count == 0 || static_cast<cl_uint>(platform_index) >= platform_count) {
        throw std::out_of_range("Requested OpenCL platform does not exist");
    }

    std::vector<cl_platform_id> platforms(platform_count);
    CheckOpenCL(clGetPlatformIDs(platform_count, platforms.data(), nullptr),
                "clGetPlatformIDs(list)");
    const cl_platform_id selected_platform =
        platforms[static_cast<std::size_t>(platform_index)];

    cl_uint device_count = 0;
    const cl_int count_error = clGetDeviceIDs(
        selected_platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &device_count);

    if (count_error == CL_DEVICE_NOT_FOUND || device_count == 0) {
        throw std::runtime_error(
            "The selected OpenCL platform has no GPU device at index 0");
    }
    CheckOpenCL(count_error, "clGetDeviceIDs(count)");

    std::vector<cl_device_id> devices(device_count);
    CheckOpenCL(clGetDeviceIDs(selected_platform, CL_DEVICE_TYPE_GPU,
                               device_count, devices.data(), nullptr),
                "clGetDeviceIDs(list)");
    runtime.device = devices[0]; // The task specifies GPU device index 0.

    const cl_context_properties context_properties[] = {
        CL_CONTEXT_PLATFORM,
        reinterpret_cast<cl_context_properties>(selected_platform),
        0
    };

    cl_int error = CL_SUCCESS;
    runtime.context = clCreateContext(context_properties, 1, &runtime.device,
                                      nullptr, nullptr, &error);
    CheckOpenCL(error, "clCreateContext");

    runtime.queue = clCreateCommandQueue(runtime.context, runtime.device, 0, &error);
    CheckOpenCL(error, "clCreateCommandQueue");

    const char* source = kGeluKernelSource;
    const std::size_t source_length = sizeof(kGeluKernelSource) - 1;
    runtime.program = clCreateProgramWithSource(runtime.context, 1,
                                                &source, &source_length, &error);
    CheckOpenCL(error, "clCreateProgramWithSource");

    error = clBuildProgram(runtime.program, 1, &runtime.device,
                           "-cl-std=CL1.2", nullptr, nullptr);
    if (error != CL_SUCCESS) {
        std::size_t log_size = 0;
        clGetProgramBuildInfo(runtime.program, runtime.device, CL_PROGRAM_BUILD_LOG,
                              0, nullptr, &log_size);
        std::string build_log(log_size, '\0');
        if (log_size > 0) {
            clGetProgramBuildInfo(runtime.program, runtime.device, CL_PROGRAM_BUILD_LOG,
                                  log_size, build_log.data(), nullptr);
        }

        std::ostringstream message;
        message << "clBuildProgram failed with OpenCL error " << error
                << ". Build log:\n" << build_log;
        throw std::runtime_error(message.str());
    }

    runtime.kernel = clCreateKernel(runtime.program, "gelu_kernel", &error);
    CheckOpenCL(error, "clCreateKernel");

    std::size_t kernel_limit = 1;
    CheckOpenCL(clGetKernelWorkGroupInfo(runtime.kernel, runtime.device,
                                         CL_KERNEL_WORK_GROUP_SIZE,
                                         sizeof(kernel_limit), &kernel_limit, nullptr),
                "clGetKernelWorkGroupInfo");

    std::size_t device_group_limit = 1;
    CheckOpenCL(clGetDeviceInfo(runtime.device, CL_DEVICE_MAX_WORK_GROUP_SIZE,
                                sizeof(device_group_limit), &device_group_limit, nullptr),
                "clGetDeviceInfo(max work-group size)");

    cl_uint dimensions = 0;
    CheckOpenCL(clGetDeviceInfo(runtime.device, CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS,
                                sizeof(dimensions), &dimensions, nullptr),
                "clGetDeviceInfo(max work-item dimensions)");
    std::vector<std::size_t> dimension_limits(dimensions);
    CheckOpenCL(clGetDeviceInfo(runtime.device, CL_DEVICE_MAX_WORK_ITEM_SIZES,
                                dimension_limits.size() * sizeof(std::size_t),
                                dimension_limits.data(), nullptr),
                "clGetDeviceInfo(max work-item sizes)");

    const std::size_t first_dimension_limit =
        dimension_limits.empty() ? 1 : dimension_limits[0];
    runtime.max_work_group_size = std::max<std::size_t>(1,
        std::min<std::size_t>({256, kernel_limit, device_group_limit,
                              first_dimension_limit}));
}

OpenCLRuntime& GetRuntime(int platform_index) {
    static std::mutex cache_mutex;
    static std::map<int, std::unique_ptr<OpenCLRuntime>> runtime_cache;

    std::lock_guard<std::mutex> lock(cache_mutex);
    auto found = runtime_cache.find(platform_index);
    if (found != runtime_cache.end()) {
        return *found->second;
    }

    auto runtime = std::make_unique<OpenCLRuntime>();
    InitializeRuntime(*runtime, platform_index);
    OpenCLRuntime& result = *runtime;
    runtime_cache.emplace(platform_index, std::move(runtime));
    return result;
}

} // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    if (input.empty()) {
        return {};
    }

    if (platform < 0) {
        throw std::invalid_argument("OpenCL platform index must be non-negative");
    }

    if (input.size() > std::numeric_limits<cl_ulong>::max() ||
        input.size() > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        throw std::length_error("Input is too large for OpenCL buffer allocation");
    }

    OpenCLRuntime& runtime = GetRuntime(platform);
    // The cached kernel has mutable arguments, so serialize calls using this runtime.
    std::lock_guard<std::mutex> execution_lock(runtime.execution_mutex);

    const std::size_t element_count = input.size();
    const std::size_t buffer_size = element_count * sizeof(float);
    const cl_ulong kernel_element_count = static_cast<cl_ulong>(element_count);

    OpenCLBuffers buffers;
    cl_int error = CL_SUCCESS;
    buffers.input = clCreateBuffer(runtime.context,
                                   CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                   buffer_size,
                                   const_cast<float*>(input.data()), &error);
    CheckOpenCL(error, "clCreateBuffer(input)");

    buffers.output = clCreateBuffer(runtime.context, CL_MEM_WRITE_ONLY,
                                    buffer_size, nullptr, &error);
    CheckOpenCL(error, "clCreateBuffer(output)");

    CheckOpenCL(clSetKernelArg(runtime.kernel, 0, sizeof(cl_mem), &buffers.input),
                "clSetKernelArg(input)");
    CheckOpenCL(clSetKernelArg(runtime.kernel, 1, sizeof(cl_mem), &buffers.output),
                "clSetKernelArg(output)");
    CheckOpenCL(clSetKernelArg(runtime.kernel, 2, sizeof(cl_ulong),
                               &kernel_element_count),
                "clSetKernelArg(element_count)");

    const std::size_t local_size = std::min(element_count,
                                             runtime.max_work_group_size);
    const std::size_t remainder = element_count % local_size;
    const std::size_t padding = remainder == 0 ? 0 : local_size - remainder;
    if (element_count > std::numeric_limits<std::size_t>::max() - padding) {
        throw std::length_error("Global work size overflows size_t");
    }
    const std::size_t global_size = element_count + padding;

    CheckOpenCL(clEnqueueNDRangeKernel(runtime.queue, runtime.kernel, 1, nullptr,
                                       &global_size, &local_size,
                                       0, nullptr, nullptr),
                "clEnqueueNDRangeKernel");

    std::vector<float> output(element_count);
    CheckOpenCL(clEnqueueReadBuffer(runtime.queue, buffers.output, CL_TRUE,
                                    0, buffer_size, output.data(),
                                    0, nullptr, nullptr),
                "clEnqueueReadBuffer");

    return output;
}

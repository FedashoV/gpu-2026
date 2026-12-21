import numpy as np
from pycuda import driver as cuda
from pycuda.compiler import SourceModule
from pycuda.tools import DeviceMemoryPool, PageLockedMemoryPool, context_dependent_memoize

_KERNEL = r"""
constexpr int threads = 256;
constexpr int warps = threads / 32;

__device__ float block_sum(float value, float* partials) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    #pragma unroll
    for (int step = 16; step > 0; step /= 2) {
        value += __shfl_down_sync(0xffffffff, value, step);
    }
    if (lane == 0) {
        partials[warp] = value;
    }
    __syncthreads();

    if (warp == 0) {
        value = lane < warps ? partials[lane] : 0.0f;
        #pragma unroll
        for (int step = warps / 2; step > 0; step /= 2) {
            value += __shfl_down_sync(0xffffffff, value, step);
        }
        if (lane == 0) {
            partials[0] = value;
        }
    }
    __syncthreads();
    return partials[0];
}

template <int Cached>
__device__ void normalize(float* __restrict__ data, const float* __restrict__ gamma,
                          const float* __restrict__ beta, int width, float eps) {
    __shared__ float mean_parts[warps];
    __shared__ float variance_parts[warps];
    const int lane = threadIdx.x;
    float* row = data + static_cast<size_t>(blockIdx.x) * width;
    const float anchor = row[0];
    constexpr int cache_size = Cached > 0 ? Cached : 1;
    const int count = Cached > 0 ? Cached : (static_cast<size_t>(width) + threads - 1 - lane) / threads;
    float values[cache_size];
    float sum = 0.0f;

    #pragma unroll
    for (int i = 0; i < count; ++i) {
        const float value = row[lane + i * threads] - anchor;
        if (Cached > 0) values[i] = value;
        sum += value;
    }

    const float inverse_width = __frcp_rn(static_cast<float>(width));
    const float mean = block_sum(sum, mean_parts) * inverse_width;
    float squares = 0.0f;
    #pragma unroll
    for (int i = 0; i < count; ++i) {
        const int column = lane + i * threads;
        const float delta = (Cached > 0 ? values[i] : row[column] - anchor) - mean;
        if (Cached > 0) values[i] = delta;
        squares = fmaf(delta, delta, squares);
    }

    const float inverse_std = rsqrtf(fmaf(block_sum(squares, variance_parts), inverse_width, eps));
    #pragma unroll
    for (int i = 0; i < count; ++i) {
        const int column = lane + i * threads;
        const float delta = Cached > 0 ? values[i] : (row[column] - anchor) - mean;
        row[column] = fmaf(delta * inverse_std, gamma[column], beta[column]);
    }

}

extern "C" __global__ void layernorm_general(float* data, const float* gamma, const float* beta,
                                            int width, float eps) {
    normalize<0>(data, gamma, beta, width, eps);
}

extern "C" __global__ void layernorm_wide(float* data, const float* gamma, const float* beta,
                                         int width, float eps) {
    normalize<64>(data, gamma, beta, width, eps);
}
"""


@context_dependent_memoize
def _resources():
    module = SourceModule(_KERNEL, options=["-O3"], no_extern_c=True)
    general = module.get_function("layernorm_general")
    wide = module.get_function("layernorm_wide")
    general.prepare("PPPif")
    wide.prepare("PPPif")
    return module, general, wide, DeviceMemoryPool(), PageLockedMemoryPool()


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    array = np.ascontiguousarray(input, dtype=np.float32)
    scale = np.ascontiguousarray(gamma, dtype=np.float32).reshape(-1)
    shift = np.ascontiguousarray(beta, dtype=np.float32).reshape(-1)
    if row_size <= 0 or row_size > np.iinfo(np.int32).max or array.size % row_size:
        raise ValueError("Invalid row size")
    if scale.size != row_size or shift.size != row_size:
        raise ValueError("Invalid scale or shift size")

    if not array.size:
        return np.empty_like(array)

    if cuda.Context.get_current() is None:
        import pycuda.autoinit

    _, general, wide, pool, host_pool = _resources()
    if array.nbytes >= 16 * 1024 * 1024:
        try:
            output = host_pool.allocate(array.shape, np.float32)
        except cuda.MemoryError:
            output = np.empty_like(array)
    else:
        output = np.empty_like(array)
    data = pool.allocate(array.nbytes)
    device_scale = pool.allocate(scale.nbytes)
    device_shift = pool.allocate(shift.nbytes)
    cuda.memcpy_htod(data, array)
    cuda.memcpy_htod(device_scale, scale)
    cuda.memcpy_htod(device_shift, shift)

    kernel = wide if row_size == 16384 else general
    kernel.prepared_call(
        (array.size // row_size, 1, 1), (256, 1, 1),
        data, device_scale, device_shift, np.int32(row_size), np.float32(eps),
    )
    cuda.memcpy_dtoh(output, data)
    return output

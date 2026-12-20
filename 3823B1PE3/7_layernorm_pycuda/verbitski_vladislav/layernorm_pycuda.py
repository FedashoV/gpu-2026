import numpy as np
import pycuda.autoinit
import pycuda.driver as cuda
from pycuda.compiler import SourceModule

_KERNEL_CODE = """
__device__ __forceinline__ float WarpReduceSum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ float BlockReduceSum(float val) {
    __shared__ float shared[8];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;

    val = WarpReduceSum(val);
    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < 8) ? shared[lane] : 0.0f;
    if (wid == 0) {
        val = WarpReduceSum(val);
    }
    __syncthreads();
    return val;
}

__global__ void LayerNormKernel(const float* __restrict__ in,
                                const float* __restrict__ gamma,
                                const float* __restrict__ beta,
                                float* __restrict__ out,
                                int row_size,
                                float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t row_offset = static_cast<size_t>(row) * static_cast<size_t>(row_size);

    const float* row_in = in + row_offset;
    float* row_out = out + row_offset;

    float local_sum = 0.0f;
    for (int i = tid; i < row_size; i += 256) {
        local_sum += row_in[i];
    }

    __shared__ float shared_mean;
    const float sum = BlockReduceSum(local_sum);
    if (tid == 0) {
        shared_mean = sum / static_cast<float>(row_size);
    }
    __syncthreads();
    const float mean = shared_mean;

    float local_sq_sum = 0.0f;
    for (int i = tid; i < row_size; i += 256) {
        const float diff = row_in[i] - mean;
        local_sq_sum += diff * diff;
    }

    __shared__ float shared_inv_std;
    const float sq_sum = BlockReduceSum(local_sq_sum);
    if (tid == 0) {
        const float var = sq_sum / static_cast<float>(row_size);
        shared_inv_std = rsqrtf(var + eps);
    }
    __syncthreads();
    const float inv_std = shared_inv_std;

    for (int i = tid; i < row_size; i += 256) {
        const float norm = (row_in[i] - mean) * inv_std;
        row_out[i] = norm * gamma[i] + beta[i];
    }
}
"""

_MODULE = None
_KERNEL = None
_CACHE = {
    "d_in": None,
    "d_out": None,
    "in_bytes": 0,
    "d_gamma": None,
    "d_beta": None,
    "param_bytes": 0,
}


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    global _MODULE, _KERNEL

    in_arr = np.ascontiguousarray(input, dtype=np.float32)
    gamma_arr = np.ascontiguousarray(gamma, dtype=np.float32)
    beta_arr = np.ascontiguousarray(beta, dtype=np.float32)

    total_elems = in_arr.size
    if total_elems == 0 or row_size <= 0:
        return np.empty(0, dtype=np.float32)

    row_count = total_elems // row_size
    in_bytes = in_arr.nbytes
    param_bytes = gamma_arr.nbytes

    if _KERNEL is None:
        _MODULE = SourceModule(_KERNEL_CODE, options=["-O3", "--use_fast_math"])
        _KERNEL = _MODULE.get_function("LayerNormKernel")

    if in_bytes > _CACHE["in_bytes"]:
        if _CACHE["d_in"] is not None:
            _CACHE["d_in"].free()
            _CACHE["d_out"].free()
        _CACHE["d_in"] = cuda.mem_alloc(in_bytes)
        _CACHE["d_out"] = cuda.mem_alloc(in_bytes)
        _CACHE["in_bytes"] = in_bytes

    if param_bytes > _CACHE["param_bytes"]:
        if _CACHE["d_gamma"] is not None:
            _CACHE["d_gamma"].free()
            _CACHE["d_beta"].free()
        _CACHE["d_gamma"] = cuda.mem_alloc(param_bytes)
        _CACHE["d_beta"] = cuda.mem_alloc(param_bytes)
        _CACHE["param_bytes"] = param_bytes

    cuda.memcpy_htod_async(_CACHE["d_in"], in_arr)
    cuda.memcpy_htod_async(_CACHE["d_gamma"], gamma_arr)
    cuda.memcpy_htod_async(_CACHE["d_beta"], beta_arr)

    _KERNEL(
        _CACHE["d_in"],
        _CACHE["d_gamma"],
        _CACHE["d_beta"],
        _CACHE["d_out"],
        np.int32(row_size),
        np.float32(eps),
        block=(256, 1, 1),
        grid=(int(row_count), 1, 1),
    )

    result = np.empty_like(in_arr)
    cuda.memcpy_dtoh(result, _CACHE["d_out"])

    return result

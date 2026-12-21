from __future__ import annotations

import operator

import numpy as np


_CUDA_SOURCE = r"""
extern "C" __global__ void layernorm_rows(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ y,
    const int row_size,
    const float eps)
{
    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int thread_count = (int)blockDim.x;
    const int row_start = row * row_size;

    extern __shared__ float reduction[];

    // compute the row mean
    float local_sum = 0.0f;
    for (int col = tid; col < row_size; col += thread_count) {
        local_sum += x[row_start + col];
    }

    reduction[tid] = local_sum;
    __syncthreads();

    for (int offset = thread_count >> 1; offset > 0; offset >>= 1) {
        if (tid < offset) {
            reduction[tid] += reduction[tid + offset];
        }
        __syncthreads();
    }

    const float mean = reduction[0] / (float)row_size;

    // Ensure every thread has read the mean before reusing shared memory
    __syncthreads();

    // compute population variance (division by row_size)
    float local_squared_deviation = 0.0f;
    for (int col = tid; col < row_size; col += thread_count) {
        const float delta = x[row_start + col] - mean;
        local_squared_deviation += delta * delta;
    }

    reduction[tid] = local_squared_deviation;
    __syncthreads();

    for (int offset = thread_count >> 1; offset > 0; offset >>= 1) {
        if (tid < offset) {
            reduction[tid] += reduction[tid + offset];
        }
        __syncthreads();
    }

    const float variance = reduction[0] / (float)row_size;
    const float inv_std = rsqrtf(variance + eps);

    // normalize and apply the learned scale and shift
    for (int col = tid; col < row_size; col += thread_count) {
        const int index = row_start + col;
        const float normalized = (x[index] - mean) * inv_std;
        y[index] = normalized * gamma[col] + beta[col];
    }
}
"""


_CUDA_MODULE = None
_CUDA_KERNEL = None


def _get_layernorm_kernel():
    """Compile the CUDA kernel lazily and cache it for subsequent calls."""
    global _CUDA_MODULE, _CUDA_KERNEL

    if _CUDA_KERNEL is None:
        # Importing autoinit creates and activates a CUDA context
        import pycuda.autoinit  # noqa: F401
        from pycuda.compiler import SourceModule

        _CUDA_MODULE = SourceModule(
            _CUDA_SOURCE,
            options=["-O3"],
            no_extern_c=True,
        )
        _CUDA_KERNEL = _CUDA_MODULE.get_function("layernorm_rows")

    return _CUDA_KERNEL


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    """Apply Layer Normalization independently to each row of a matrix """

    try:
        row_size = operator.index(row_size)
    except TypeError as exc:
        raise TypeError("row_size must be an integer") from exc

    if row_size <= 0 or (row_size & (row_size - 1)) != 0:
        raise ValueError("row_size must be a positive power of two")

    eps = float(eps)
    if not np.isfinite(eps) or eps < 0.0:
        raise ValueError("eps must be a finite non-negative number")

    x = np.ascontiguousarray(np.asarray(input, dtype=np.float32).reshape(-1))
    scale = np.ascontiguousarray(np.asarray(gamma, dtype=np.float32).reshape(-1))
    shift = np.ascontiguousarray(np.asarray(beta, dtype=np.float32).reshape(-1))

    if scale.size != row_size:
        raise ValueError("gamma length must equal row_size")
    if shift.size != row_size:
        raise ValueError("beta length must equal row_size")
    if x.size % row_size != 0:
        raise ValueError("input length must be divisible by row_size")

    row_count = x.size // row_size
    output = np.empty_like(x)

    if row_count == 0:
        return output

    import pycuda.driver as cuda

    kernel = _get_layernorm_kernel()

    threads = min(row_size, 256)
    shared_bytes = threads * np.dtype(np.float32).itemsize

    device_allocations = []
    try:
        d_x = cuda.mem_alloc(x.nbytes)
        device_allocations.append(d_x)
        d_gamma = cuda.mem_alloc(scale.nbytes)
        device_allocations.append(d_gamma)
        d_beta = cuda.mem_alloc(shift.nbytes)
        device_allocations.append(d_beta)
        d_y = cuda.mem_alloc(output.nbytes)
        device_allocations.append(d_y)

        cuda.memcpy_htod(d_x, x)
        cuda.memcpy_htod(d_gamma, scale)
        cuda.memcpy_htod(d_beta, shift)

        kernel(
            d_x,
            d_gamma,
            d_beta,
            d_y,
            np.int32(row_size),
            np.float32(eps),
            grid=(int(row_count), 1, 1),
            block=(int(threads), 1, 1),
            shared=shared_bytes,
        )

        cuda.memcpy_dtoh(output, d_y)
        return output
    finally:
        # Explicitly release GPU buffers even if a copy or kernel launch fails.
        for allocation in reversed(device_allocations):
            allocation.free()

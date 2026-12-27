"""Batched unit-lower-triangular solve, the step of the chunked gated delta rule that dominates prefill on MPS.

Solves A X = B for X, where each A is [C, C] with an implicit unit diagonal (its diagonal and upper triangle are
ignored), the same as `torch.linalg.solve_triangular(A, B, upper=False, unitriangular=True)`. That op takes
~14 ms on an M1 for the 128 systems of one 512-token Qwen3.5 layer; this takes ~2 ms.

One thread per right-hand-side column substitutes down it, x_i = b_i - sum_{j<i} A_ij x_j, keeping x in
registers (the loops are unrolled, so indices are static). A is read straight from device memory: every
thread of a matrix reads the same element at the same time, so the cache serves it. Staging A in threadgroup
memory instead limits an M1 core to one threadgroup and runs no faster than torch.
"""

import torch

from ._ops import add_op_namespace_prefix

_THREADS = 256

_MSL = r"""
#include <metal_stdlib>
using namespace metal;

template <int C>
kernel void unit_lower_solve(
    device const float* A    [[buffer(0)]],
    device const float* B    [[buffer(1)]],
    device float*       X    [[buffer(2)]],
    constant long&      W    [[buffer(3)]],  // right-hand-side columns
    uint tg  [[threadgroup_position_in_grid]],
    uint t   [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    const long tiles = (W + tpg - 1) / tpg;
    const long m = tg / tiles;
    const long col = (tg % tiles) * tpg + t;
    if (col >= W)
        return;

    device const float* a = A + m * C * C;
    device const float* b = B + m * C * W + col;
    device float* x = X + m * C * W + col;
    float xs[C];
    #pragma unroll
    for (int i = 0; i < C; ++i) {
        float acc = b[i * W];
        #pragma unroll
        for (int j = 0; j < i; ++j)
            acc -= a[i * C + j] * xs[j];
        xs[i] = acc;
        x[i * W] = acc;
    }
}

template [[host_name("unit_lower_solve_64")]] kernel void unit_lower_solve<64>(
    device const float*, device const float*, device float*, constant long&, uint, uint, uint);
"""

_lib = None


def _library():
    global _lib
    if _lib is None:
        _lib = torch.mps.compile_shader(_MSL)
    return _lib


@torch.library.custom_op(add_op_namespace_prefix("unit_lower_solve"), mutates_args=())
def _solve_op(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """A: [M, C, C], B: [M, C, W]."""
    W = B.shape[-1]
    A, B = A.contiguous(), B.contiguous()
    X = torch.empty_like(B)
    tiles = (W + _THREADS - 1) // _THREADS
    _library().unit_lower_solve_64(A, B, X, W, threads=A.shape[0] * tiles * _THREADS, group_size=_THREADS)
    return X


@_solve_op.register_fake
def _(A, B):
    return B.new_empty(B.shape)


def unit_lower_solve(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """X with A X = B for [..., C, C] A (unit diagonal implied) and [..., C, W] B, both float32."""
    if A.device.type == "mps" and A.dtype == B.dtype == torch.float32 and A.shape[-1] == 64:
        C, W = B.shape[-2:]
        return _solve_op(A.reshape(-1, C, C), B.reshape(-1, C, W)).reshape(B.shape)
    return torch.linalg.solve_triangular(A, B, upper=False, unitriangular=True)

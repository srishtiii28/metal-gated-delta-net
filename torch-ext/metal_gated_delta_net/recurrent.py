"""Gated delta rule, token by token, as one Metal dispatch per call.

Per sequence n, value head h (key head h // (Hv / Hk)) and token t, with S the [Dk, Dv] fp32 state:

    q <- l2norm(q) / sqrt(Dk),  k <- l2norm(k)          (normalisation optional)
    S <- exp(g) * S;  delta = beta * (v - k^T S);  S <- S + k delta^T;  o = q^T S

which is `torch_recurrent_gated_delta_rule` in transformers. With S0 the incoming state, a = k^T S0 and
c = q^T S0 it is equivalent to

    delta = beta * (v - exp(g) a),  o = exp(g) c + (q . k) delta,  S = exp(g) S0 + k delta^T

so every step reads and writes S once, from registers. The l2 norms are scalars, so they are folded into
a, c and q . k after the reduction instead of normalising q and k first.

One SIMD group (32 lanes) owns a [Dk, 8] slice of one head's state: lane = (row group 0..7, column group 0..3),
and each lane keeps Dk / 8 rows x 2 columns in registers. For Dk = 256 it is 1 column per lane, a [Dk, 4] slice,
to stay within registers.
The sums over rows then cross only the 8 lanes of a column group, three xor shuffles, with no threadgroup memory
or barriers. Batch 4 costs 4x batch 1, so the kernel is bound by instruction throughput, and this layout does
more multiply-adds per shuffle: on an M1 it is 2.1-2.4x faster than one column per lane with sums through
threadgroup memory.
"""

import torch

from ._ops import add_op_namespace_prefix

_SUPPORTED_DK = (64, 128, 256)
_COL_GROUPS = 4  # a SIMD group covers _COL_GROUPS * _cols_per_lane(Dk) columns


def _cols_per_lane(dk: int) -> int:
    return 1 if dk == 256 else 2


_MSL = r"""
#include <metal_stdlib>
using namespace metal;

// Sum over the 8 lanes that share lane % 4.
inline float row_sum(float x) {
    x += simd_shuffle_xor(x, 4);
    x += simd_shuffle_xor(x, 8);
    x += simd_shuffle_xor(x, 16);
    return x;
}

template <typename T, int DK, int CPL>
kernel void gdn_recurrent(
    device const T*     q         [[buffer(0)]],
    device const T*     k         [[buffer(1)]],
    device const T*     v         [[buffer(2)]],
    device const float* g         [[buffer(3)]],
    device const T*     beta      [[buffer(4)]],
    device const float* state_in  [[buffer(5)]],
    device const long*  cu        [[buffer(6)]],
    device T*           out       [[buffer(7)]],
    device float*       state_out [[buffer(8)]],
    // T_total, HK, HV, DV, has_state, varlen, use_l2norm
    constant long*      dims      [[buffer(9)]],
    // batch, token and head strides of q, k, v, g, beta (elements)
    constant long*      strides   [[buffer(10)]],
    constant float&     scale     [[buffer(11)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int R = DK / 8;      // rows per lane
    constexpr int COLS = 4 * CPL;  // columns per SIMD group
    const int T_total = (int)dims[0], HK = (int)dims[1], HV = (int)dims[2], DV = (int)dims[3];
    const bool has_state = dims[4], varlen = dims[5], use_l2norm = dims[6];

    const int tiles = DV / COLS;
    const int tile = tg % tiles;
    const int hv = (tg / tiles) % HV;
    const int n = tg / (tiles * HV);
    const int hk = hv / (HV / HK);
    const int row0 = (lane / 4) * R;
    const int col0 = tile * COLS + (lane % 4) * CPL;  // this lane's columns: col0 .. col0 + CPL - 1

    const long batch = varlen ? 0 : n;
    const long start = varlen ? cu[n] : 0;
    const long end = varlen ? cu[n + 1] : T_total;

    const long qb = strides[0], qt = strides[1], qh = strides[2];
    const long kb = strides[3], kt = strides[4], kh = strides[5];
    const long vb = strides[6], vt = strides[7], vh = strides[8];
    const long gb = strides[9], gt = strides[10], gh = strides[11];
    const long bb = strides[12], bt = strides[13], bh = strides[14];

    const long state_base = ((long)(n * HV + hv) * DK + row0) * DV + col0;
    float S[R][CPL];
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < CPL; ++c)
            S[r][c] = has_state ? state_in[state_base + (long)r * DV + c] : 0.0f;

    for (long t = start; t < end; ++t) {
        device const T* qp = q + batch * qb + t * qt + hk * qh + row0;
        device const T* kp = k + batch * kb + t * kt + hk * kh + row0;
        float qr[R], kr[R];
        float qq = 0.0f, kk = 0.0f, qk = 0.0f;
        for (int r = 0; r < R; ++r) {
            qr[r] = float(qp[r]);
            kr[r] = float(kp[r]);
            qq += qr[r] * qr[r];
            kk += kr[r] * kr[r];
            qk += qr[r] * kr[r];
        }
        float a[CPL], c_[CPL];
        for (int c = 0; c < CPL; ++c) {
            a[c] = 0.0f;
            c_[c] = 0.0f;
            for (int r = 0; r < R; ++r) {
                a[c] += kr[r] * S[r][c];
                c_[c] += qr[r] * S[r][c];
            }
            a[c] = row_sum(a[c]);
            c_[c] = row_sum(c_[c]);
        }
        qq = row_sum(qq);
        kk = row_sum(kk);
        qk = row_sum(qk);

        const float rq = use_l2norm ? rsqrt(qq + 1e-6f) : 1.0f;
        const float rk = use_l2norm ? rsqrt(kk + 1e-6f) : 1.0f;
        const float decay = exp(g[batch * gb + t * gt + hv * gh]);
        const float b = float(beta[batch * bb + t * bt + hv * bh]);
        device const T* vp = v + batch * vb + t * vt + hv * vh + col0;
        device T* op = out + ((batch * T_total + t) * HV + hv) * DV + col0;

        for (int c = 0; c < CPL; ++c) {
            const float delta = b * (float(vp[c]) - decay * rk * a[c]);
            const float o = decay * rq * scale * c_[c] + (rq * rk * scale * qk) * delta;
            if (lane < 4)
                op[c] = T(o);
            const float kd = rk * delta;
            for (int r = 0; r < R; ++r)
                S[r][c] = decay * S[r][c] + kr[r] * kd;
        }
    }

    for (int r = 0; r < R; ++r)
        for (int c = 0; c < CPL; ++c)
            state_out[state_base + (long)r * DV + c] = S[r][c];
}

#define INSTANTIATE(T, DK, CPL)                                                                     \
    template [[host_name("gdn_recurrent_" #T "_" #DK)]] kernel void gdn_recurrent<T, DK, CPL>(      \
        device const T*, device const T*, device const T*, device const float*, device const T*,   \
        device const float*, device const long*, device T*, device float*, constant long*,          \
        constant long*, constant float&, uint, uint);

INSTANTIATE(half, 64, 2)   INSTANTIATE(half, 128, 2)   INSTANTIATE(half, 256, 1)
INSTANTIATE(bfloat, 64, 2) INSTANTIATE(bfloat, 128, 2) INSTANTIATE(bfloat, 256, 1)
INSTANTIATE(float, 64, 2)  INSTANTIATE(float, 128, 2)  INSTANTIATE(float, 256, 1)
"""

_MSL_TYPE = {torch.float16: "half", torch.bfloat16: "bfloat", torch.float32: "float"}
_lib = None
_placeholders = {}


def _library():
    global _lib
    if _lib is None:
        _lib = torch.mps.compile_shader(_MSL)
    return _lib


def _placeholder(dtype, device):
    """Bound in place of an absent optional buffer; the kernel never reads it."""
    key = (dtype, device)
    if key not in _placeholders:
        _placeholders[key] = torch.zeros(2, dtype=dtype, device=device)
    return _placeholders[key]


def unit_stride_last_dim(*xs):
    """The kernel reads the head dim with unit stride. Prefill gets q, k and v transposed out of the conv's
    [B, C, T] output, so copy those; views with a unit-stride head dim are read in place."""
    return tuple(x if x.stride(-1) == 1 else x.contiguous() for x in xs)


def supported(q, k, v, initial_state) -> bool:
    return (
        q.device.type == "mps"
        and q.dtype in _MSL_TYPE
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and q.shape[-1] in _SUPPORTED_DK
        and k.shape[-1] == q.shape[-1]
        and v.shape[-1] % (_COL_GROUPS * _cols_per_lane(q.shape[-1])) == 0
        and v.shape[-2] % k.shape[-2] == 0
        and q.stride(-1) == 1
        and k.stride(-1) == 1
        and v.stride(-1) == 1
        and (initial_state is None or initial_state.is_contiguous())
    )


def check_shapes(q, k, v, g, beta, initial_state, cu_seqlens):
    """Raise on inputs the kernel would otherwise read out of bounds."""
    B, T, HK, DK = k.shape
    HV, DV = v.shape[-2:]
    if q.shape != k.shape or v.shape[:2] != (B, T) or g.shape != (B, T, HV) or beta.shape != (B, T, HV):
        raise ValueError(f"inconsistent shapes: q {tuple(q.shape)}, k {tuple(k.shape)}, v {tuple(v.shape)}, "
                         f"g {tuple(g.shape)}, beta {tuple(beta.shape)}")
    if cu_seqlens is not None and B != 1:
        raise ValueError(f"packed sequences need batch size 1, got {B}")
    N = B if cu_seqlens is None else cu_seqlens.shape[0] - 1
    if initial_state is not None and initial_state.shape != (N, HV, DK, DV):
        raise ValueError(f"initial_state must be {(N, HV, DK, DV)}, got {tuple(initial_state.shape)}")


@torch.library.custom_op(add_op_namespace_prefix("gated_delta_rule_recurrent"), mutates_args=())
def _recurrent_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    scale: float,
    use_qk_l2norm: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, HK, DK = k.shape
    HV, DV = v.shape[-2:]
    N = B if cu_seqlens is None else cu_seqlens.numel() - 1
    out = torch.empty(B, T, HV, DV, dtype=q.dtype, device=q.device)
    state_out = torch.empty(N, HV, DK, DV, dtype=torch.float32, device=q.device)
    if N == 0 or T == 0:
        if initial_state is None:
            state_out.zero_()
        else:
            state_out.copy_(initial_state)
        return out, state_out

    g = g.float()
    beta = beta.to(q.dtype)
    state_in = initial_state.float() if initial_state is not None else _placeholder(torch.float32, q.device)
    cu = cu_seqlens.to(q.device, torch.long) if cu_seqlens is not None else _placeholder(torch.long, q.device)
    dims = [T, HK, HV, DV, int(initial_state is not None), int(cu_seqlens is not None), int(use_qk_l2norm)]
    strides = [s for x in (q, k, v) for s in x.stride()[:3]] + [s for x in (g, beta) for s in x.stride()]

    kernel = getattr(_library(), f"gdn_recurrent_{_MSL_TYPE[q.dtype]}_{DK}")
    groups = N * HV * (DV // (_COL_GROUPS * _cols_per_lane(DK)))
    kernel(q, k, v, g, beta, state_in, cu, out, state_out, dims, strides, scale, threads=groups * 32, group_size=32)
    return out, state_out


@_recurrent_op.register_fake
def _(q, k, v, g, beta, initial_state, cu_seqlens, scale, use_qk_l2norm):
    B, T, HK, DK = k.shape
    HV, DV = v.shape[-2:]
    N = B if cu_seqlens is None else cu_seqlens.shape[0] - 1
    return q.new_empty(B, T, HV, DV), q.new_empty(N, HV, DK, DV, dtype=torch.float32)


def reference(q, k, v, g, beta, scale, initial_state=None, use_qk_l2norm=False):
    """Plain torch version, used when the kernel does not support the inputs. Same maths and operation order
    as transformers' `torch_recurrent_gated_delta_rule` (Apache-2.0), for one batch of equal-length sequences."""
    B, T, HK, DK = k.shape
    HV, DV = v.shape[-2:]
    if HK != HV:
        q = q.repeat_interleave(HV // HK, dim=2)
        k = k.repeat_interleave(HV // HK, dim=2)
    q, k, v, beta, g = [x.transpose(1, 2).float() for x in (q, k, v, beta, g)]
    if use_qk_l2norm:
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    q = q * scale
    S = initial_state.float().clone() if initial_state is not None else v.new_zeros(B, HV, DK, DV)
    out = torch.empty_like(v)
    for t in range(T):
        S = S * g[:, :, t].exp()[..., None, None]
        delta = (v[:, :, t] - (S * k[:, :, t, :, None]).sum(-2)) * beta[:, :, t, None]
        S = S + k[:, :, t, :, None] * delta[..., None, :]
        out[:, :, t] = (S * q[:, :, t, :, None]).sum(-2)
    return out.transpose(1, 2).contiguous(), S


def fused_recurrent_gated_delta_rule(
    q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False,
    use_qk_l2norm_in_kernel=False, cu_seqlens=None,
):
    """Same arguments and return value as `fla.ops.gated_delta_rule.fused_recurrent_gated_delta_rule`.

    q, k: [B, T, Hk, Dk]; v: [B, T, Hv, Dv]; g (log decay), beta: [B, T, Hv]; initial_state: [N, Hv, Dk, Dv]
    with N = B, or the number of sequences when they are packed (B == 1) and delimited by `cu_seqlens`.
    Returns the output [B, T, Hv, Dv] in q's dtype and, if requested, the final fp32 state.
    """
    if scale is None:
        scale = k.shape[-1] ** -0.5
    check_shapes(q, k, v, g, beta, initial_state, cu_seqlens)

    if q.device.type == "mps":
        q, k, v = unit_stride_last_dim(q, k, v)
        if initial_state is not None:
            initial_state = initial_state.contiguous()
    if supported(q, k, v, initial_state):
        out, state = _recurrent_op(q, k, v, g, beta, initial_state, cu_seqlens, float(scale),
                                   bool(use_qk_l2norm_in_kernel))
    elif cu_seqlens is None:
        out, state = reference(q, k, v, g, beta, scale, initial_state, use_qk_l2norm_in_kernel)
        out = out.to(q.dtype)
    else:
        bounds = cu_seqlens.tolist()
        outs, states = [], []
        for n, (s, e) in enumerate(zip(bounds[:-1], bounds[1:])):
            init = None if initial_state is None else initial_state[n : n + 1]
            o, st = reference(q[:, s:e], k[:, s:e], v[:, s:e], g[:, s:e], beta[:, s:e], scale, init,
                              use_qk_l2norm_in_kernel)
            outs.append(o)
            states.append(st)
        out, state = torch.cat(outs, dim=1).to(q.dtype), torch.cat(states)
    return out, (state if output_final_state else None)

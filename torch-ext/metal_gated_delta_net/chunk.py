# Adapted from `torch_chunk_gated_delta_rule` in transformers' models/qwen3_5/modeling_qwen3_5.py
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.
"""Chunked gated delta rule for prefill.

The maths and operation order are transformers' torch implementation. The one change: its two
`torch.linalg.solve_triangular` calls, ~80% of the layer's time on MPS, become a single call to the Metal
forward-substitution kernel in `solve.py`, with both right-hand sides solved together.

When the recurrent Metal kernel supports the inputs, prefill uses it instead: one launch that walks the sequence
is 2.2-2.5x faster on an M1 than this path's ~30 torch ops, from 128 to 8192 tokens.
"""

import torch
import torch.nn.functional as F

from .recurrent import check_shapes, fused_recurrent_gated_delta_rule, supported, unit_stride_last_dim
from .solve import unit_lower_solve

CHUNK = 64


def _l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _chunk_one_batch(q, k, v, g, beta, scale, initial_state, use_qk_l2norm):
    B, T, HK, DK = k.shape
    HV, DV = v.shape[-2:]
    if HK != HV:
        q = q.repeat_interleave(HV // HK, dim=2)
        k = k.repeat_interleave(HV // HK, dim=2)
    q, k, v, beta, g = [x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
                        for x in (q, k, v, beta, g)]
    if use_qk_l2norm:
        q, k = _l2norm(q), _l2norm(k)
    q = q * scale

    pad = (CHUNK - T % CHUNK) % CHUNK
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    beta, g = (F.pad(x, (0, pad)) for x in (beta, g))
    n_chunks = (T + pad) // CHUNK

    v_beta = v * beta.unsqueeze(-1)
    k_beta = k * beta.unsqueeze(-1)
    q, k, k_beta, v_beta = [x.reshape(B, HV, n_chunks, CHUNK, x.shape[-1]) for x in (q, k, k_beta, v_beta)]
    g = g.reshape(B, HV, n_chunks, CHUNK)

    upper = torch.ones(CHUNK, CHUNK, dtype=torch.bool, device=q.device).triu(1)
    cum = g.cumsum(dim=3)
    pairwise = (cum.unsqueeze(4) - cum.unsqueeze(3)).masked_fill(upper, float("-inf")).exp()
    system = (k_beta @ k.transpose(-1, -2)) * pairwise
    intra = (q @ k.transpose(-1, -2)) * pairwise
    decayed_k_beta = k_beta * cum.exp().unsqueeze(-1)

    solved = unit_lower_solve(system, torch.cat([v_beta, decayed_k_beta], dim=-1))
    new_values, k_cumdecay = solved.split([DV, DK], dim=-1)

    S = (initial_state.to(torch.float32) if initial_state is not None
         else new_values.new_zeros(B, HV, DK, DV))
    out = torch.empty_like(new_values)
    q = q * cum.exp().unsqueeze(-1)
    k = k * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    chunk_decay = cum[..., -1].exp()[..., None, None]
    for i in range(n_chunks):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ S
        out[:, :, i] = q[:, :, i] @ S + intra[:, :, i] @ v_new
        S = S * chunk_decay[:, :, i] + k[:, :, i].transpose(-1, -2) @ v_new

    out = out.reshape(B, HV, -1, DV)[:, :, :T]
    return out.transpose(1, 2), S


def chunk_gated_delta_rule(
    q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False,
    use_qk_l2norm_in_kernel=False, cu_seqlens=None,
):
    """Same arguments and return value as `fla.ops.gated_delta_rule.chunk_gated_delta_rule`.

    q, k: [B, T, Hk, Dk]; v: [B, T, Hv, Dv]; g (log decay), beta: [B, T, Hv]; initial_state: [N, Hv, Dk, Dv]
    with N = B, or the number of sequences when they are packed (B == 1) and delimited by `cu_seqlens`.
    Returns the output [B, T, Hv, Dv] in q's dtype and, if requested, the final fp32 state.
    """
    check_shapes(q, k, v, g, beta, initial_state, cu_seqlens)
    if q.device.type == "mps":
        q, k, v = unit_stride_last_dim(q, k, v)
        if initial_state is not None:
            initial_state = initial_state.contiguous()
    if supported(q, k, v, initial_state):
        return fused_recurrent_gated_delta_rule(q, k, v, g, beta, scale, initial_state, output_final_state,
                                                use_qk_l2norm_in_kernel, cu_seqlens)
    if scale is None:
        scale = k.shape[-1] ** -0.5
    if cu_seqlens is None:
        out, state = _chunk_one_batch(q, k, v, g, beta, scale, initial_state, use_qk_l2norm_in_kernel)
    else:
        bounds = cu_seqlens.tolist()
        outs, states = [], []
        for n, (s, e) in enumerate(zip(bounds[:-1], bounds[1:])):
            init = None if initial_state is None else initial_state[n : n + 1]
            o, st = _chunk_one_batch(q[:, s:e], k[:, s:e], v[:, s:e], g[:, s:e], beta[:, s:e], scale, init,
                                     use_qk_l2norm_in_kernel)
            outs.append(o)
            states.append(st)
        out, state = torch.cat(outs, dim=1), torch.cat(states)
    return out.to(q.dtype, memory_format=torch.contiguous_format), (state if output_final_state else None)

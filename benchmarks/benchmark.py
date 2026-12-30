"""Workloads for `kernels benchmark srishtiii28/metal-gated-delta-net`, with Qwen3.5 shapes.

Each workload is timed against the torch code transformers runs on MPS when no kernel is mapped:
`torch_recurrent_gated_delta_rule` for decode and `torch_chunk_gated_delta_rule` for prefill. Both are ported
below (from transformers' models/qwen3_5/modeling_qwen3_5.py, Apache-2.0, the Qwen Team and the HuggingFace team)
so the benchmark doesn't need transformers installed.
"""

import torch
import torch.nn.functional as F

from kernels.benchmark import Benchmark


def _l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _prepare(q, k, v, g, beta):
    hk, hv = k.shape[2], v.shape[2]
    if hk != hv:
        q, k = q.repeat_interleave(hv // hk, dim=2), k.repeat_interleave(hv // hk, dim=2)
    q, k, v, beta, g = [x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
                        for x in (q, k, v, beta, g)]
    q, k = _l2norm(q), _l2norm(k)
    return q * q.shape[-1] ** -0.5, k, v, g, beta


def torch_recurrent(q, k, v, g, beta, state):
    dtype = q.dtype
    q, k, v, g, beta = _prepare(q, k, v, g, beta)
    state = state.clone()
    out = torch.zeros_like(v)
    for t in range(q.shape[2]):
        state = state * g[:, :, t].exp()[..., None, None]
        delta = (v[:, :, t] - (state * k[:, :, t, :, None]).sum(dim=-2)) * beta[:, :, t, None]
        state = state + k[:, :, t, :, None] * delta[..., None, :]
        out[:, :, t] = (state * q[:, :, t, :, None]).sum(dim=-2)
    return out.transpose(1, 2).to(dtype)


def torch_chunk(q, k, v, g, beta, chunk=64):
    """transformers' torch_chunk_gated_delta_rule, without the export-only branch and the state outputs."""
    dtype, T = q.dtype, q.shape[1]
    B, _, _, dk = k.shape
    hv, dv = v.shape[-2:]
    q, k, v, g, beta = _prepare(q, k, v, g, beta)
    pad = (chunk - T % chunk) % chunk
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    beta, g = (F.pad(x, (0, pad)) for x in (beta, g))
    v_beta, k_beta = v * beta.unsqueeze(-1), k * beta.unsqueeze(-1)
    q, k, k_beta, v_beta = [x.reshape(x.shape[0], x.shape[1], -1, chunk, x.shape[-1]) for x in (q, k, k_beta, v_beta)]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk)
    upper = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).triu(1)
    cum = g.cumsum(dim=3)
    pairwise = (cum.unsqueeze(4) - cum.unsqueeze(3)).masked_fill(upper, float("-inf")).exp()
    system = (k_beta @ k.transpose(-1, -2)) * pairwise
    intra = (q @ k.transpose(-1, -2)) * pairwise
    decayed_k_beta = k_beta * cum.exp().unsqueeze(-1)
    new_values = torch.linalg.solve_triangular(system, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(system, decayed_k_beta, upper=False, unitriangular=True)
    state = torch.zeros(B, hv, dk, dv, dtype=new_values.dtype, device=new_values.device)
    out = torch.zeros_like(new_values)
    q = q * cum.exp().unsqueeze(-1)
    k = k * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    chunk_decay = cum[..., -1].exp()[..., None, None]
    for i in range(q.shape[2]):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ state
        out[:, :, i] = q[:, :, i] @ state + intra[:, :, i] @ v_new
        state = state * chunk_decay[:, :, i] + k[:, :, i].transpose(-1, -2) @ v_new
    out = out.reshape(B, hv, -1, dv)[:, :, :T]
    return out.transpose(1, 2).to(dtype, memory_format=torch.contiguous_format)


class GatedDeltaRule(Benchmark):
    """Qwen3.5-0.8B (16 key and 16 value heads) and Qwen3.5-4B (16 key, 32 value heads), head dim 128, fp16."""

    seed = 0

    def _inputs(self, T, hk, hv, d=128):
        rnd = lambda *s: torch.randn(*s, device=self.device)
        self.q, self.k = rnd(1, T, hk, d).half(), rnd(1, T, hk, d).half()
        self.v = rnd(1, T, hv, d).half()
        self.g = -F.softplus(rnd(1, T, hv))
        self.beta = torch.sigmoid(rnd(1, T, hv)).half()
        self.state = 0.1 * rnd(1, hv, d, d) if T == 1 else torch.zeros(1, hv, d, d, device=self.device)
        self.params = {"tokens": T, "key_heads": hk, "value_heads": hv, "head_dim": d, "dtype": "float16"}

    def _decode(self):
        self.out, _ = self.kernel.fused_recurrent_gated_delta_rule(
            self.q, self.k, self.v, self.g, self.beta, initial_state=self.state, output_final_state=True,
            use_qk_l2norm_in_kernel=True)

    def _prefill(self):
        self.out, _ = self.kernel.chunk_gated_delta_rule(
            self.q, self.k, self.v, self.g, self.beta, output_final_state=True, use_qk_l2norm_in_kernel=True)

    def setup_qwen3_5_0_8b_decode(self):
        self._inputs(1, 16, 16)

    def benchmark_qwen3_5_0_8b_decode(self):
        self._decode()

    def verify_qwen3_5_0_8b_decode(self):
        return torch_recurrent(self.q, self.k, self.v, self.g, self.beta, self.state)

    def setup_qwen3_5_0_8b_prefill(self):
        self._inputs(512, 16, 16)

    def benchmark_qwen3_5_0_8b_prefill(self):
        self._prefill()

    def verify_qwen3_5_0_8b_prefill(self):
        return torch_chunk(self.q, self.k, self.v, self.g, self.beta)

    def setup_qwen3_5_4b_decode(self):
        self._inputs(1, 16, 32)

    def benchmark_qwen3_5_4b_decode(self):
        self._decode()

    def verify_qwen3_5_4b_decode(self):
        return torch_recurrent(self.q, self.k, self.v, self.g, self.beta, self.state)

    def setup_qwen3_5_4b_prefill(self):
        self._inputs(512, 16, 32)

    def benchmark_qwen3_5_4b_prefill(self):
        self._prefill()

    def verify_qwen3_5_4b_prefill(self):
        return torch_chunk(self.q, self.k, self.v, self.g, self.beta)

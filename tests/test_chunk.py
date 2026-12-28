"""The chunked kernel against transformers' `torch_chunk_gated_delta_rule`, the function it replaces."""

import importlib

import pytest
import torch
import torch.nn.functional as F

from conftest import STATE_TOL, TOL, make_inputs, requires_mps

pytestmark = requires_mps


@pytest.fixture(scope="module")
def chunk_reference():
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

    return torch_chunk_gated_delta_rule


def run_both(gdn, chunk_reference, q, k, v, g, beta, state):
    ours = gdn.chunk_gated_delta_rule(q, k, v, g, beta, initial_state=state, output_final_state=True,
                                      use_qk_l2norm_in_kernel=True)
    theirs = chunk_reference(q, k, v, g=g, beta=beta, initial_state=state, output_final_state=True,
                             use_qk_l2norm_in_kernel=True)
    return ours, theirs


@pytest.mark.kernels_ci
def test_solve_matches_torch(gdn):
    solve = importlib.import_module(gdn.__name__ + ".solve").unit_lower_solve
    gen = torch.Generator().manual_seed(0)
    k = F.normalize(torch.randn(3, 64, 128, generator=gen), dim=-1)
    A = (torch.rand(3, 64, 1, generator=gen) * k) @ k.transpose(-1, -2)  # beta * k k^T, like the real system
    A = A + torch.randn(3, 64, 64, generator=gen).triu()  # upper triangle and diagonal must be ignored
    B = torch.randn(3, 64, 300, generator=gen)  # a width that is not a multiple of the threadgroup size
    A, B = A.to("mps"), B.to("mps")
    expected = torch.linalg.solve_triangular(A, B, upper=False, unitriangular=True)
    torch.testing.assert_close(solve(A, B), expected, atol=1e-4, rtol=1e-4)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("HK,HV", [(16, 16), (16, 32)])
def test_prefill(gdn, chunk_reference, dtype, HK, HV):
    """A 200-token prompt with no prior state: the shape of Qwen3.5 prefill, padded to a multiple of 64."""
    (o, s), (o_ref, s_ref) = run_both(gdn, chunk_reference, *make_inputs(1, 200, HK, HV, 128, dtype, with_state=False))
    assert o.dtype == dtype and s.dtype == torch.float32
    torch.testing.assert_close(o, o_ref, **TOL[dtype])
    torch.testing.assert_close(s, s_ref, **STATE_TOL)


@pytest.mark.parametrize("T", [1, 63, 64, 65, 512])
@pytest.mark.parametrize("B", [1, 3])
@pytest.mark.parametrize("with_state", [True, False])
def test_lengths(gdn, chunk_reference, T, B, with_state):
    (o, s), (o_ref, s_ref) = run_both(gdn, chunk_reference, *make_inputs(B, T, 4, 4, 128, torch.float32, with_state))
    torch.testing.assert_close(o, o_ref, **TOL[torch.float32])
    torch.testing.assert_close(s, s_ref, **STATE_TOL)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("T", [65, 300])
def test_chunked_path(gdn, chunk_reference, T):
    """Head dim 96 has no recurrent kernel, so this runs the chunked path and its Metal solve."""
    (o, s), (o_ref, s_ref) = run_both(gdn, chunk_reference, *make_inputs(2, T, 4, 8, 96, torch.float32))
    torch.testing.assert_close(o, o_ref, **TOL[torch.float32])
    torch.testing.assert_close(s, s_ref, **STATE_TOL)


@pytest.mark.kernels_ci
def test_prefill_layout_uses_recurrent_kernel(gdn, chunk_reference, monkeypatch):
    """In prefill transformers hands over q, k and v transposed out of the conv's [B, C, T] output, so the head
    dim has stride T. That layout must still reach the recurrent kernel, not the slower chunked path."""
    B, T, H, D = 1, 96, 16, 128
    conv_out = torch.randn(B, 3 * H * D, T, device="mps", dtype=torch.float16)
    q, k, v = (x.reshape(B, T, H, D) for x in torch.split(conv_out.transpose(1, 2), H * D, dim=-1))
    assert q.stride(-1) == T
    _, _, _, g, beta, _ = make_inputs(B, T, H, H, D, torch.float16)

    def chunked_path_called(*args):
        raise AssertionError("fell back to the chunked path")

    monkeypatch.setattr(importlib.import_module(gdn.__name__ + ".chunk"), "_chunk_one_batch", chunked_path_called)
    (o, s), (o_ref, s_ref) = run_both(gdn, chunk_reference, q, k, v, g, beta, None)
    torch.testing.assert_close(o, o_ref, **TOL[torch.float16])
    torch.testing.assert_close(s, s_ref, **STATE_TOL)


def test_strided_views_like_transformers(gdn, chunk_reference):
    B, T, H, D = 1, 96, 16, 128
    mixed = torch.randn(B, T, 3 * H * D, device="mps", dtype=torch.float16)
    q, k, v = (x.reshape(B, T, H, D) for x in torch.split(mixed, H * D, dim=-1))
    _, _, _, g, beta, _ = make_inputs(B, T, H, H, D, torch.float16)
    (o, s), (o_ref, s_ref) = run_both(gdn, chunk_reference, q, k, v, g, beta, None)
    torch.testing.assert_close(o, o_ref, **TOL[torch.float16])
    torch.testing.assert_close(s, s_ref, **STATE_TOL)


def test_packed_sequences(gdn, chunk_reference):
    cu = torch.tensor([0, 70, 71, 200], device="mps")
    q, k, v, g, beta, _ = make_inputs(1, 200, 16, 16, 128, torch.float32)
    o, s = gdn.chunk_gated_delta_rule(q, k, v, g, beta, output_final_state=True, use_qk_l2norm_in_kernel=True,
                                      cu_seqlens=cu)
    for n, (a, b) in enumerate(zip(cu[:-1].tolist(), cu[1:].tolist())):
        o_ref, s_ref = chunk_reference(q[:, a:b], k[:, a:b], v[:, a:b], g=g[:, a:b], beta=beta[:, a:b],
                                       output_final_state=True, use_qk_l2norm_in_kernel=True)
        torch.testing.assert_close(o[:, a:b], o_ref, **TOL[torch.float32])
        torch.testing.assert_close(s[n : n + 1], s_ref, **STATE_TOL)


def test_prefill_then_decode_agree_with_recurrence(gdn):
    """Chunked prefill followed by recurrent decode equals running the recurrence over the whole sequence."""
    q, k, v, g, beta, _ = make_inputs(1, 130, 16, 16, 128, torch.float32, with_state=False)
    _, s_prefill = gdn.chunk_gated_delta_rule(q[:, :129], k[:, :129], v[:, :129], g[:, :129], beta[:, :129],
                                              output_final_state=True, use_qk_l2norm_in_kernel=True)
    o_last, _ = gdn.fused_recurrent_gated_delta_rule(q[:, 129:], k[:, 129:], v[:, 129:], g[:, 129:], beta[:, 129:],
                                                     initial_state=s_prefill, use_qk_l2norm_in_kernel=True)
    o_all, _ = gdn.fused_recurrent_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel=True)
    torch.testing.assert_close(o_last, o_all[:, 129:], atol=1e-4, rtol=1e-4)


@pytest.mark.kernels_ci
def test_torch_compile(gdn):
    inputs = make_inputs(1, 100, 16, 16, 128, torch.float16, with_state=False)

    def prefill(q, k, v, g, beta, state):
        return gdn.chunk_gated_delta_rule(q, k, v, g, beta, initial_state=state, output_final_state=True,
                                          use_qk_l2norm_in_kernel=True)

    eager = prefill(*inputs)
    compiled = torch.compile(prefill, fullgraph=True)(*inputs)
    torch.testing.assert_close(compiled[0], eager[0], **TOL[torch.float16])
    torch.testing.assert_close(compiled[1], eager[1], **STATE_TOL)


def test_layer_matches_fla_signature(gdn, chunk_reference):
    q, k, v, g, beta, _ = make_inputs(1, 80, 16, 16, 128, torch.float16, with_state=False)
    layer = gdn.layers.chunk_gated_delta_rule()
    o, s = layer(q, k, v, g=g, beta=beta, initial_state=None, output_final_state=True,
                 use_qk_l2norm_in_kernel=True, cu_seqlens=None)
    o_ref, s_ref = chunk_reference(q, k, v, g=g, beta=beta, output_final_state=True, use_qk_l2norm_in_kernel=True)
    torch.testing.assert_close(o, o_ref, **TOL[torch.float16])
    torch.testing.assert_close(s, s_ref, **STATE_TOL)


@pytest.mark.parametrize("with_state", [True, False])
def test_zero_tokens(gdn, with_state):
    """transformers main splits a prompt to keep intermediate states, which can leave the chunked call empty:
    the state must pass through unchanged."""
    q, k, v, g, beta, state = make_inputs(1, 5, 16, 16, 128, torch.float16, with_state)
    o, s = gdn.chunk_gated_delta_rule(q[:, :0], k[:, :0], v[:, :0], g[:, :0], beta[:, :0], initial_state=state,
                                      output_final_state=True, use_qk_l2norm_in_kernel=True)
    assert o.shape == (1, 0, 16, 128)
    torch.testing.assert_close(s, state if with_state else torch.zeros_like(s), atol=0, rtol=0)

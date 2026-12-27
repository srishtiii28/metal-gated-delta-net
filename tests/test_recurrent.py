"""The kernel against transformers' `torch_recurrent_gated_delta_rule`, the function it replaces."""

import pytest
import torch
import torch.nn.functional as F

from conftest import requires_mps

pytestmark = requires_mps

TOL = {torch.float32: dict(atol=1e-5, rtol=1e-5), torch.float16: dict(atol=2e-3, rtol=2e-3),
       torch.bfloat16: dict(atol=1.6e-2, rtol=1.6e-2)}
STATE_TOL = dict(atol=1e-4, rtol=1e-4)


def make_inputs(B, T, HK, HV, D, dtype, with_state=True, seed=0):
    """Inputs with the value ranges a Qwen3.5 layer produces: log decay g < 0, beta in (0, 1)."""
    gen = torch.Generator().manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, generator=gen)
    q, k = rnd(B, T, HK, D), rnd(B, T, HK, D)
    v = rnd(B, T, HV, D)
    g = -F.softplus(rnd(B, T, HV))
    beta = torch.sigmoid(rnd(B, T, HV))
    state = 0.1 * rnd(B, HV, D, D) if with_state else None
    to = lambda x, dt: None if x is None else x.to("mps", dt)
    return to(q, dtype), to(k, dtype), to(v, dtype), to(g, torch.float32), to(beta, dtype), to(state, torch.float32)


def run_both(gdn, reference, q, k, v, g, beta, state, l2norm=True):
    ours = gdn.fused_recurrent_gated_delta_rule(q, k, v, g, beta, initial_state=state, output_final_state=True,
                                                use_qk_l2norm_in_kernel=l2norm)
    theirs = reference(q, k, v, g=g, beta=beta, initial_state=state, output_final_state=True,
                       use_qk_l2norm_in_kernel=l2norm)
    return ours, theirs


@pytest.mark.kernels_ci
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("HK,HV", [(16, 16), (16, 32)])
def test_decode_step(gdn, reference, dtype, HK, HV):
    """One token with a carried state: the shape of every decode step in Qwen3.5 (16:16) and its larger sizes (16:32)."""
    (o, s), (o_ref, s_ref) = run_both(gdn, reference, *make_inputs(2, 1, HK, HV, 128, dtype))
    assert o.dtype == dtype and s.dtype == torch.float32
    torch.testing.assert_close(o, o_ref, **TOL[dtype])
    torch.testing.assert_close(s, s_ref, **STATE_TOL)


@pytest.mark.parametrize("B", [1, 4])
@pytest.mark.parametrize("T", [8, 64])
@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("with_state", [True, False])
@pytest.mark.parametrize("l2norm", [True, False])
def test_sequences(gdn, reference, B, T, D, with_state, l2norm):
    q, k, *rest = make_inputs(B, T, 4, 4, D, torch.float32, with_state)
    if not l2norm:
        # Callers that skip the in-kernel norm pass unit-norm keys themselves; with raw keys
        # (|k|^2 ~ D) the delta rule diverges and neither implementation is meaningful.
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    (o, s), (o_ref, s_ref) = run_both(gdn, reference, q, k, *rest, l2norm=l2norm)
    torch.testing.assert_close(o, o_ref, **TOL[torch.float32])
    torch.testing.assert_close(s, s_ref, **STATE_TOL)


def test_no_drift_over_long_sequence(gdn, reference):
    """Rounding differences in the carried state must not compound: the error at token 256 stays near token 1's."""
    (o, _), (o_ref, _) = run_both(gdn, reference, *make_inputs(1, 256, 16, 16, 128, torch.float32))
    err = (o - o_ref).abs().amax(dim=(0, 2, 3))
    assert err[-16:].max() <= 10 * max(err[:16].max().item(), 1e-7)


@pytest.mark.kernels_ci
def test_strided_views_like_transformers(gdn, reference):
    """transformers passes q, k and v as views into one projection buffer; the kernel must read them in place."""
    B, H, D = 2, 16, 128
    mixed = torch.randn(B, 1, 3 * H * D, device="mps", dtype=torch.float16)
    q, k, v = (x.reshape(B, 1, H, D) for x in torch.split(mixed, H * D, dim=-1))
    assert not q.is_contiguous()
    _, _, _, g, beta, state = make_inputs(B, 1, H, H, D, torch.float16)
    (o, s), (o_ref, s_ref) = run_both(gdn, reference, q, k, v, g, beta, state)
    torch.testing.assert_close(o, o_ref, **TOL[torch.float16])
    torch.testing.assert_close(s, s_ref, **STATE_TOL)


@pytest.mark.kernels_ci
def test_packed_sequences(gdn, reference):
    lengths = [5, 1, 9]
    cu = torch.tensor([0, 5, 6, 15], device="mps")
    q, k, v, g, beta, _ = make_inputs(1, sum(lengths), 16, 16, 128, torch.float32)
    state = 0.1 * torch.randn(len(lengths), 16, 128, 128, device="mps")
    o, s = gdn.fused_recurrent_gated_delta_rule(q, k, v, g, beta, initial_state=state, output_final_state=True,
                                                use_qk_l2norm_in_kernel=True, cu_seqlens=cu)
    for n, (a, b) in enumerate(zip(cu[:-1].tolist(), cu[1:].tolist())):
        o_ref, s_ref = reference(q[:, a:b], k[:, a:b], v[:, a:b], g=g[:, a:b], beta=beta[:, a:b],
                                 initial_state=state[n : n + 1], output_final_state=True, use_qk_l2norm_in_kernel=True)
        torch.testing.assert_close(o[:, a:b], o_ref, **TOL[torch.float32])
        torch.testing.assert_close(s[n : n + 1], s_ref, **STATE_TOL)


def test_edge_values(gdn, reference):
    """Full decay (g -> -inf), beta at 0 and 1, and an all-zero key."""
    q, k, v, g, beta, state = make_inputs(1, 4, 4, 4, 128, torch.float32)
    g[:, 0] = -80.0
    beta[:, 1] = 0.0
    beta[:, 2] = 1.0
    k[:, 3] = 0.0
    (o, s), (o_ref, s_ref) = run_both(gdn, reference, q, k, v, g, beta, state)
    torch.testing.assert_close(o, o_ref, **TOL[torch.float32])
    torch.testing.assert_close(s, s_ref, **STATE_TOL)


@pytest.mark.kernels_ci
def test_torch_compile(gdn):
    inputs = make_inputs(2, 1, 16, 16, 128, torch.float16)

    def step(q, k, v, g, beta, state):
        return gdn.fused_recurrent_gated_delta_rule(q, k, v, g, beta, initial_state=state, output_final_state=True,
                                                    use_qk_l2norm_in_kernel=True)

    eager = step(*inputs)
    compiled = torch.compile(step, fullgraph=True)(*inputs)
    torch.testing.assert_close(compiled[0], eager[0], atol=0, rtol=0)
    torch.testing.assert_close(compiled[1], eager[1], atol=0, rtol=0)


def test_unsupported_inputs_fall_back(gdn, reference):
    """A head size the kernel has no specialisation for still gives the right answer, through the torch path."""
    q, k, v, g, beta, state = make_inputs(1, 3, 2, 2, 96, torch.float32)
    (o, s), (o_ref, s_ref) = run_both(gdn, reference, q, k, v, g, beta, state)
    torch.testing.assert_close(o, o_ref, **TOL[torch.float32])
    torch.testing.assert_close(s, s_ref, **STATE_TOL)


def test_layer_matches_fla_signature(gdn, reference):
    """The layer transformers' mapping resolves to accepts the call transformers makes."""
    q, k, v, g, beta, state = make_inputs(2, 1, 16, 16, 128, torch.float16)
    layer = gdn.layers.recurrent_gated_delta_rule()
    o, s = layer(q, k, v, g=g, beta=beta, initial_state=state, output_final_state=True,
                 use_qk_l2norm_in_kernel=True, cu_seqlens=None, use_cache=True)
    o_ref, s_ref = reference(q, k, v, g=g, beta=beta, initial_state=state, output_final_state=True,
                             use_qk_l2norm_in_kernel=True)
    torch.testing.assert_close(o, o_ref, **TOL[torch.float16])
    torch.testing.assert_close(s, s_ref, **STATE_TOL)

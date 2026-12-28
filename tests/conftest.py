import importlib

import pytest
import torch
import torch.nn.functional as F

import kernels

REPO_ID = "srishtiii28/metal-gated-delta-net"


@pytest.fixture(scope="session")
def gdn():
    # Run through `make test`, which sets LOCAL_KERNELS so this resolves to the local build.
    return kernels.get_kernel(REPO_ID, version=1)


@pytest.fixture(scope="session")
def reference():
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule

    return torch_recurrent_gated_delta_rule


@pytest.fixture(autouse=True)
def metal_path_only(request, gdn, monkeypatch):
    """The fallbacks give the same answers as the reference, so a test would pass even if the Metal kernel never
    ran. Make them raise, except in tests marked `fallback`."""
    if request.node.get_closest_marker("fallback") or not torch.backends.mps.is_available():
        return

    def fallback_called(*args, **kwargs):
        raise AssertionError("fell back to torch instead of running the Metal kernel")

    monkeypatch.setattr(importlib.import_module(gdn.__name__ + ".recurrent"), "reference", fallback_called)
    monkeypatch.setattr(importlib.import_module(gdn.__name__ + ".chunk"), "_chunk_one_batch", fallback_called)


requires_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an MPS device")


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

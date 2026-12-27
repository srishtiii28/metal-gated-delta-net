import pytest
import torch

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


requires_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an MPS device")

"""Layers for `kernels`' mapping, with the names and signatures of `kernels-community/fla`'s.

transformers marks the functions a kernel may replace with `@use_kernel_func_from_hub_with_fallback("<name>")`
and maps them to a layer class of a kernel repository; the class is stateless and only its `forward` is used.
"""

import torch.nn as nn

from .recurrent import fused_recurrent_gated_delta_rule


class recurrent_gated_delta_rule(nn.Module):
    can_torch_compile = True

    def forward(
        self, query, key, value, g, beta, initial_state, output_final_state, use_qk_l2norm_in_kernel=False, **kwargs,
    ):
        # transformers passes packed sequences as `cu_seq_lens_q`, fla as `cu_seqlens`
        cu_seqlens = kwargs.pop("cu_seq_lens_q", kwargs.pop("cu_seqlens", None))
        return fused_recurrent_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            scale=kwargs.get("scale"),
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            cu_seqlens=cu_seqlens,
        )


__all__ = ["recurrent_gated_delta_rule"]

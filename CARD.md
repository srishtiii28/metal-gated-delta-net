---
library_name: kernels
{% if license %}license: {{ license }}
{% endif %}tags:
- kernels
- metal
---

# metal-gated-delta-net

This repo has Metal kernels that make Qwen3.5 run faster on Macs.

Qwen3.5 uses a layer type called Gated DeltaNet in 3 out of every 4 layers. On NVIDIA GPUs, transformers runs
those layers with [`kernels-community/fla`](https://huggingface.co/kernels/kernels-community/fla). On Apple
silicon there's no kernel for them, so they run as plain PyTorch, which is slow. This kernel fills that gap. It
uses the same function names and arguments as `fla`, so transformers can pick it up without any code changes.

## Results

Measured on an 8 GB MacBook Air (M1) with macOS 26 or later (these numbers are from macOS 27.3.1), with a
512-token prompt. Each row compares plain PyTorch with this kernel:

| Model | Memory | Time to first token | Generation speed |
|---|---|---|---|
| Qwen3.5-0.8B, fp16 | 1.40 GB | 1606 → 613 ms (2.6x faster) | 22.3 → 28.6 tok/s (1.28x) |
| Qwen3.5-0.8B, 8-bit | 0.97 GB | 1621 → 646 ms (2.5x faster) | 27.4 → 37.2 tok/s (1.36x) |
| Qwen3.5-4B, 4-bit | 3.06 GB | 5395 → 2942 ms (1.8x faster) | 10.4 → 14.0 tok/s (1.36x) |

The kernel also works on macOS 15, where Metal quantization isn't available because its kernel needs macOS 26. On
macOS 15.5 with transformers 5.27.1, the 0.8B in fp16 went from 1299 to 557 ms to the first token (2.3x faster) and
from 22.1 to 28.2 tok/s (1.27x), and the test suite at the time (96 tests) passed there.

The output is the same, up to rounding. On the benchmark prompt, greedy decoding gives exactly the same tokens
with and without the kernel. On other prompts it occasionally picks a different word where the model's top two
choices are tied to within fp16 rounding. You can find how this was measured, along with the raw output, in the
[GitHub repo](https://github.com/srishtiii28/metal-gated-delta-net#benchmarks).

## How to use

Install the dependencies with `pip install -U kernels accelerate transformers`, then:

```python
import torch
from transformers import AutoModelForCausalLM, KernelConfig

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B", dtype=torch.float16, device_map="mps")

opts = {"version": {{ version }}, "trust_remote_code": True}
model.set_use_kernels(True, kernel_config=KernelConfig({
    # generation
    "fused_recurrent_gated_delta_rule": ("{{ repo_id }}:recurrent_gated_delta_rule", opts),
    # reading the prompt
    "chunk_gated_delta_rule": ("{{ repo_id }}:chunk_gated_delta_rule", opts),
}))
```

After that, call `model.generate(...)` as usual. You need `trust_remote_code=True` because this kernel is
published from a personal account rather than one of Hugging Face's trusted publishers.

For a quantized model, add `quantization_config=MetalConfig(bits=4, group_size=64)` (or `bits=8`) to
`from_pretrained`. This needs transformers installed from its main branch, and macOS 26 or later.

Or call the functions directly:

```python
from kernels import get_kernel

gdn = get_kernel("{{ repo_id }}", version={{ version }}, trust_remote_code=True)
out, state = gdn.chunk_gated_delta_rule(q, k, v, g, beta, output_final_state=True, use_qk_l2norm_in_kernel=True)
```

## Requirements

- A Mac with Apple silicon, and PyTorch with MPS support (tested with torch 2.11)
- `kernels` 0.19 or later, and transformers 5.27.1 or main
- macOS 15 or later. The Metal code is compiled the first time it runs, so unlike prebuilt Metal kernels it
  doesn't need macOS 26.

## What's supported

- fp32, fp16 and bf16 inputs
- key head sizes of 64, 128 or 256, and value head sizes that are a multiple of 8
- models with more value heads than key heads, like Qwen3.5-4B
- several sequences packed into one batch (`cu_seqlens`)
- `torch.compile(fullgraph=True)`

Anything else falls back to a slower path that gives the same results.

## Available functions
{% if functions %}
{% for func in functions %}
- `{{ func }}`
{% endfor %}
{% endif %}
{% if layers %}

## Available layers
{% for layer in layers %}
- `{{ layer }}`
{% endfor %}
{% endif %}

## Benchmarks
{% if has_benchmark %}

Install with `pip install -U "kernels[benchmark]"`, then run `kernels benchmark {{ repo_id }} --version {{ version }}`.

This times a single call of each kernel against the PyTorch code that transformers runs on a Mac without it, using
Qwen3.5-0.8B and 4B shapes. On the M1, per layer, the kernel is about 6.4x faster for one generation step and
about 15x faster for a 512-token prompt.
{% endif %}
{% if source %}

## Source

The source code, tests and full benchmark results are on GitHub: {{ source }}
{% endif %}

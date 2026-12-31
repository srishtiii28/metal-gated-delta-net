# metal-gated-delta-net

Metal kernels for the gated delta rule, the linear attention used by Qwen3.5's Gated DeltaNet layers, for
PyTorch on Apple silicon (MPS). They plug into transformers through `kernels`, under the same function names and
signatures as `kernels-community/fla`, which serves these functions on CUDA, ROCm and XPU.

Without a kernel, transformers runs these layers in plain torch on MPS. With it, on an M1 (8 GB), macOS 27.3.1,
512-token prompt, greedy decoding:

| Qwen3.5 on an 8 GB M1 | memory | time to first token | decode | greedy output |
|---|---|---|---|---|
| 0.8B fp16, torch | 1.40 GB | 1606 ms | 22.3 tok/s | |
| 0.8B fp16, this kernel | 1.40 GB | 613 ms (2.62x) | 28.6 tok/s (1.28x) | same 128 tokens as fp16 torch |
| 0.8B 8-bit, torch | 0.97 GB | 1621 ms | 27.4 tok/s | |
| 0.8B 8-bit, this kernel | 0.97 GB | 646 ms (2.51x) | 37.2 tok/s (1.36x) | same 128 tokens as fp16 torch |
| 4B 4-bit, torch | 3.06 GB | 5395 ms | 10.4 tok/s | |
| 4B 4-bit, this kernel | 3.06 GB | 2942 ms (1.83x) | 14.0 tok/s (1.36x) | same 64 tokens as 4-bit torch |

The 4B needs ~9 GB in fp16, more than this Mac has. Quantized with transformers' `MetalConfig` (HF's
`mlx-quantization-metal-kernels`) it takes 3 GB, and this kernel speeds it up on top. 8-bit + this kernel decodes
the 0.8B 1.67x faster than fp16 torch, with the same greedy output.

How these were measured: transformers main (5.28.0.dev0, 34e382a53d), torch 2.11, attention
`kernels-community/metal-flash-sdpa` in every row; torch and kernel interleaved (median of 3), 0 swapouts during
the timed runs, plugged in, with system and display sleep blocked. Greedy output and KL are measured with the
kernel on, against fp16 torch for the 0.8B (the 4B's fp16 weights don't fit, so it's compared with 4-bit torch).
Teacher-forced KL: 1.3e-05 for 0.8B fp16 and 2.2e-05 for 4B 4-bit, which is the kernel alone. For 0.8B 8-bit it
is 4.9e-04, which includes quantization, and its greedy text still matches fp16. 4-bit on the 0.8B is a lossy
quantization (KL 0.13, greedy text differs from fp16); the 4B at 4-bit gave correct answers on the prompts checked
by hand, but isn't compared with fp16 here. Full output:
[`results/quant_0.8B.txt`](results/quant_0.8B.txt), [`results/quant_4B_4bit.txt`](results/quant_4B_4bit.txt).

On the latest release, transformers 5.27.1, with its default `sdpa` attention: 0.8B fp16 TTFT 1614 -> 618 ms
(2.61x), decode 11.8 -> 15.2 tok/s (1.29x), 128/128 tokens identical
([`results/e2e_0.8B.txt`](results/e2e_0.8B.txt)). Decode is about half as fast as in the table above because, on
macOS 27, torch's MPS attention is slower: fp16 decode, same session and transformers build, is 85.5 ms/token with
`sdpa` and 45.4 ms with `kernels-community/metal-flash-sdpa`. transformers 5.27.1 with `sdpa` gave 45.4 ms on
macOS 15.5. That is outside this kernel, and its speedups are about the same either way.

To get the quantized setup: install transformers from main (5.27.1 loads v1 of the quantization kernel, which is
slower than fp16 for decode), then

```python
import torch
from transformers import AutoModelForCausalLM, MetalConfig

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-4B", dtype=torch.float16, device_map="mps",
                                             quantization_config=MetalConfig(bits=4, group_size=64))
```

and map this kernel as below. Quantized models need macOS 26 or later (the quantization kernel is a compiled
Metal build); this kernel itself also loads on older macOS.

## Usage

With transformers:

```python
import torch
from transformers import AutoModelForCausalLM, KernelConfig

repo = "srishtiii28/metal-gated-delta-net"
opts = {"version": 1, "trust_remote_code": True}

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B", dtype=torch.float16, device_map="mps")
model.set_use_kernels(True, kernel_config=KernelConfig({
    "fused_recurrent_gated_delta_rule": (f"{repo}:recurrent_gated_delta_rule", opts),
    "chunk_gated_delta_rule": (f"{repo}:chunk_gated_delta_rule", opts),
}))
```

Or call the functions directly:

```python
from kernels import get_kernel

gdn = get_kernel("srishtiii28/metal-gated-delta-net", version=1, trust_remote_code=True)
out, state = gdn.chunk_gated_delta_rule(q, k, v, g, beta, initial_state=None, output_final_state=True,
                                        use_qk_l2norm_in_kernel=True)
```

`trust_remote_code=True` is needed because this is a personal namespace, not a trusted publisher.

## What runs where

- **`fused_recurrent_gated_delta_rule`** (decode) is one Metal kernel per call. Each SIMD group owns a
  [Dk, 8] slice of one head's state, and each lane keeps Dk/8 rows x 2 columns of it in registers (16 x 2 for
  Qwen3.5's head dim of 128; 1 column for Dk = 256, to stay within registers). Each token is then
  one read of the state, a closed-form update and one write: with `a = kᵀS`, `c = qᵀS`, `γ = exp(g)`,
  `δ = β(v − γa)`, `o = γc + (q·k)δ`, `S' = γS + kδᵀ`. The sums over rows cross only 8 lanes (three shuffles),
  with no threadgroup memory or barriers. With T > 1 tokens it loops over them inside the kernel, with the state
  still in registers.
- **`chunk_gated_delta_rule`** (prefill) runs the same kernel over the whole prompt. On an M1 that is
  2.2-2.5x faster than the chunked algorithm at every length tried (128 to 8192 tokens, batch 1 and 4): the
  chunked form trades extra arithmetic for parallelism. On a GPU this small, its ~30 separate torch ops cost more
  than that parallelism saves. This may not hold on Max or Ultra chips; I have only measured an M1.
- Inputs the recurrent kernel doesn't support (key head dims other than 64, 128 and 256, or a value head dim
  that isn't a multiple of 8) fall back to
  the chunked algorithm. That path is transformers' `torch_chunk_gated_delta_rule` with its two
  `torch.linalg.solve_triangular` calls replaced by one Metal forward-substitution kernel (~2 ms against ~14 ms
  for one 512-token layer). Anything not on MPS runs a torch reference.

The Metal source is compiled at first use with `torch.mps.compile_shader`, so the kernel is a Python-only
(`torch-noarch`) build: it loads on macOS releases before 26, which compiled Metal kernels in `kernels` require,
and isn't tied to the torch versions a compiled build targets (it needs `torch.mps.compile_shader`).

Tested with torch 2.11, kernels 0.19.3, transformers 5.27.1 and transformers main (5.28.0.dev0), on macOS 15.5
and 27.3.1, with Qwen3.5-0.8B and Qwen3.5-4B.

Supported:
- fp32, fp16 and bf16 inputs, with the state kept in fp32
- grouped heads (Hv a multiple of Hk, as in Qwen3.5-4B and larger)
- packed sequences through `cu_seqlens` (batch 1)
- `torch.compile(fullgraph=True)`: each kernel is a `torch.library.custom_op` with a fake implementation

## With torch.compile

Each kernel is a custom op, so the whole model compiles with no graph breaks. Compiling also speeds up plain
torch a lot: inductor turns the triangular solves into matmuls and fuses the rest. Prefill of a 512-token prompt,
measured back to back on the M1 with other apps open, so rough:

| | eager | `torch.compile` |
|---|---|---|
| torch | 1306 ms | 474 ms |
| this kernel | 571 ms | 395 ms (1.20x over compiled torch) |

Compiling has a cost, though. The first call took 10 s, and each new prompt length recompiled: 64 s for the
second length and 701 s for the third. In eager mode, which is what `generate()` uses unless you ask for
compilation, the kernel needs no warmup at any prompt length.

## Limits

- Measured only on an M1 (8 GB).
- In fp16, decode can't get much faster from this kernel alone. With the gated delta rule taking no time at all,
  decode tops out at about 30.6 tok/s ([`results/phase1_upper_bound_0.8B.txt`](results/phase1_upper_bound_0.8B.txt)).
  Most of the rest is reading the weights: the matmuls alone take ~32 of the ~35 ms per token. Quantized weights
  shrink that part, which leaves this kernel a larger share of each token.
- The causal conv and gated RMSNorm in these layers still run in torch. Removing them entirely is worth 1-4%.
- `cu_seqlens` offsets aren't checked against the sequence length (that would need a GPU sync). Offsets past the
  end read out of bounds, as with fla. Mismatched shapes, including the initial state's, raise a `ValueError`.

## Tests and benchmarks

```sh
make test       # Nix build (kernel-builder), then the kernels against transformers' torch implementation, on MPS
make test-ci    # the kernels_ci subset
make test-dev   # same tests on a quick setup.py build, for iterating (don't publish that build)
LOCAL_KERNELS=srishtiii28/metal-gated-delta-net=$PWD .venv/bin/python e2e/bench_e2e.py    # Qwen3.5-0.8B end to end
LOCAL_KERNELS=srishtiii28/metal-gated-delta-net=$PWD .venv/bin/python e2e/bench_quant.py  # with MetalConfig quantization
```

`benchmarks/benchmark.py` is for `kernels benchmark srishtiii28/metal-gated-delta-net --version 1`. It times the
kernels against the torch code transformers runs on MPS without a kernel (ported, and checked to give bit-identical
outputs). Per call on the M1, macOS 27.3.1:

| workload | kernel | transformers' torch | speedup |
|---|---|---|---|
| Qwen3.5-0.8B decode step (16 key / 16 value heads) | 0.29 ms | 1.81 ms | 6.3x |
| Qwen3.5-0.8B prefill, 512 tokens | 3.06 ms | 46.0 ms | 15.0x |
| Qwen3.5-4B decode step (16 key / 32 value heads) | 0.40 ms | 2.63 ms | 6.5x |
| Qwen3.5-4B prefill, 512 tokens | 5.43 ms | 83.8 ms | 15.4x |

Per layer, per call. End to end the gain is smaller, because the rest of the model is unchanged (see the table at
the top).

The tests load the kernel through `kernels.get_kernel`, as a user would. They cover decode steps, prefill at
lengths 0-512, dtypes, head dims 64-256, grouped heads, value and key head dims that differ, state drift over 256
tokens, strided and transposed views (the layouts transformers passes), non-contiguous states, wrong-shaped
states, packed sequences, prefill followed by decode, edge values and `torch.compile`. The tests for the layouts transformers
passes, and for non-contiguous states, fail if the code falls back to torch instead of running the Metal kernel.

`profiling/` has the scripts behind the numbers above: an op profile of decode, and an ablation that replaces each
torch fallback with a no-op to find how much there is to gain.

## Related work

- [`kernels-community/fla`](https://huggingface.co/kernels/kernels-community/fla): Triton kernels for the same functions on
  CUDA, ROCm and XPU. This repo copies its function names and signatures.
- [`kernels-community/ggml-gated-delta-net`](https://huggingface.co/kernels/kernels-community/ggml-gated-delta-net):
  llama.cpp's Metal kernel. transformers uses it for GGUF models. It replaces the whole layer, needs macOS 26,
  ships builds for torch 2.13 and 2.14 only, and isn't torch.compile compatible.
- [`tarekziade/gated-delta-net-decode-metal`](https://huggingface.co/kernels/tarekziade/gated-delta-net-decode-metal)
  and [`tarekziade/gdn-scan-metal`](https://huggingface.co/kernels/tarekziade/gdn-scan-metal): also compiled with
  `torch.mps.compile_shader`, with fused conv and norm. They take the transformers layer module and are written for
  the moe-expert-streaming project, rather than for transformers' function mapping.

## License

Apache-2.0. `chunk.py` is adapted from transformers' `torch_chunk_gated_delta_rule` (Apache-2.0, the Qwen Team
and the HuggingFace team).

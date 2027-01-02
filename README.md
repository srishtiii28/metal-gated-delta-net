# metal-gated-delta-net

Faster Qwen3.5 on Macs. Qwen3.5 models use a layer type called Gated DeltaNet in 3 of every 4 layers. On NVIDIA
GPUs, transformers runs those layers with an optimised kernel ([`kernels-community/fla`](https://huggingface.co/kernels/kernels-community/fla)).
On Apple silicon there is no such kernel, so they run as plain PyTorch. This repo is that kernel for Macs, written
in Metal and loaded through Hugging Face's [`kernels`](https://github.com/huggingface/kernels) library.

It uses the same function names and arguments as `fla`, so transformers can use it without code changes.

## Results

On an 8 GB MacBook Air (M1) with macOS 26 or later (these numbers are from macOS 27.3.1), with a 512-token
prompt:

| Model | Memory | Time to first token | Generation speed |
|---|---|---|---|
| Qwen3.5-0.8B, fp16 | 1.40 GB | 1606 → **613 ms** (2.6x faster) | 22.3 → **28.6 tok/s** (1.28x) |
| Qwen3.5-0.8B, 8-bit | 0.97 GB | 1621 → **646 ms** (2.5x faster) | 27.4 → **37.2 tok/s** (1.36x) |
| Qwen3.5-4B, 4-bit | 3.06 GB | 5395 → **2942 ms** (1.8x faster) | 10.4 → **14.0 tok/s** (1.36x) |

Each row is plain PyTorch → this kernel, with everything else the same.

The kernel also works on macOS 15, where Metal quantization isn't available because its kernel needs macOS 26. On
macOS 15.5 with transformers 5.27.1, the 0.8B in fp16 went from 1299 to 557 ms to the first token (2.3x faster) and
from 22.1 to 28.2 tok/s (1.27x), and the test suite at the time (96 tests) passed there.

- **The output is the same, up to rounding.** On the benchmark prompt, greedy decoding gives exactly the same
  tokens with and without the kernel. On five other prompts, three gave identical text. In the other two, one word
  changed at a point where the model's top two choices were tied to within fp16 rounding, which any
  reimplementation of these layers can flip.
- **It stacks with quantization.** The 0.8B at 8-bit with this kernel generates 1.67x faster than the
  unquantized model without it, and gave the same text on the benchmark prompt.
- **It makes a model that doesn't fit usable.** Qwen3.5-4B needs about 9 GB at full precision, more than this Mac
  has. Quantized to 4-bit with transformers it fits in 3 GB, and this kernel makes it faster on top.

How these were measured is under [Benchmarks](#benchmarks).

## Quick start

```sh
pip install -U kernels accelerate transformers   # accelerate is needed for device_map="mps"
```

```python
import torch
from transformers import AutoModelForCausalLM, KernelConfig, MetalConfig

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3.5-4B",
    dtype=torch.float16,
    device_map="mps",
    quantization_config=MetalConfig(bits=4, group_size=64),  # optional: leave out for full precision
)

repo = "srishtiii28/metal-gated-delta-net"
opts = {"version": 1, "trust_remote_code": True}
model.set_use_kernels(True, kernel_config=KernelConfig({
    "fused_recurrent_gated_delta_rule": (f"{repo}:recurrent_gated_delta_rule", opts),  # generation
    "chunk_gated_delta_rule": (f"{repo}:chunk_gated_delta_rule", opts),                # reading the prompt
}))
```

Then use `model.generate(...)` as usual.

- `trust_remote_code=True` is needed because this kernel is published from a personal account, not one of
  Hugging Face's trusted publishers.
- **Without quantization**, this works on transformers 5.27.1 (the latest release) and macOS 15 or later.
- **With quantization**, install transformers from its main branch. 5.27.1 uses an older version of the
  quantization kernel that is slower than fp16 when generating. Quantization also needs macOS 26 or later.

You can also call the functions directly:

```python
from kernels import get_kernel

gdn = get_kernel("srishtiii28/metal-gated-delta-net", version=1, trust_remote_code=True)
out, state = gdn.chunk_gated_delta_rule(q, k, v, g, beta, output_final_state=True, use_qk_l2norm_in_kernel=True)
```

## How it works

Gated DeltaNet keeps a small fixed-size memory (a 128 x 128 matrix per head) and updates it once per token.
transformers does this in PyTorch as a series of small operations per token, each reading and writing the memory
through GPU memory. This kernel does the whole update for a token in one Metal kernel, with the memory held in GPU
registers.

**Generation (`fused_recurrent_gated_delta_rule`).** Each group of 32 GPU threads owns an 8-column slice of one
head's memory, and each thread keeps 16 rows x 2 columns of it in registers. Per token, the kernel reads the
memory once, applies the update in closed form, and writes it once:

```
a = kᵀS,  c = qᵀS,  γ = exp(g)
δ = β(v − γa),  o = γc + (q·k)δ,  S' = γS + kδᵀ
```

The sums this needs only cross 8 threads, using register shuffles, with no shared memory or synchronisation.

**Reading the prompt (`chunk_gated_delta_rule`).** The same kernel walks through the prompt one token at a time,
keeping the memory in registers throughout. On GPUs, this step is usually done with a "chunked" algorithm that
processes 64 tokens at once using matrix multiplications. On the M1 the simple loop is 2.2-2.5x faster than the
chunked version, at every length tried (128 to 8192 tokens): the chunked version needs about 30 separate PyTorch
operations, and on a GPU this small they cost more than the parallelism saves. That may be different on Max or
Ultra chips, which I haven't tested.

**Fallbacks.** Inputs the fast kernel doesn't support (unusual head sizes) use the chunked algorithm, with its
slowest step (`torch.linalg.solve_triangular`, about 80% of the time) replaced by a small Metal kernel: about
2 ms instead of 14 ms per layer. On anything other than a Mac, it runs plain PyTorch.

**No compiled code.** The Metal source is compiled when first used, with `torch.mps.compile_shader`. So unlike
compiled Metal kernels, it loads on macOS older than 26 and doesn't need a build for each PyTorch version.

## What's supported

- fp32, fp16 and bf16 inputs (the memory is always kept in fp32)
- Qwen3.5-0.8B and -4B, and other models whose key head size is 64, 128 or 256 and whose value head size is a
  multiple of 8, including models with more value heads than key heads (like the 4B)
- several sequences packed into one batch (`cu_seqlens`)
- `torch.compile(fullgraph=True)`

Tested with torch 2.11, kernels 0.19.3, transformers 5.27.1 and transformers main (5.28.0.dev0), on macOS 15.5
and 27.3.1.

## Limits

- **Only tested on an M1** with 8 GB.
- **Generation in fp16 can't get much faster from this kernel alone.** Most of the time per token goes to reading
  the model's weights (about 32 of 35 ms). Quantization shrinks that part, which is why the kernel's speedup is
  bigger on quantized models.
- **Two small parts of these layers still run in PyTorch:** a convolution and a normalisation. Removing them
  entirely would save 1-4% ([measured](results/upper_bound_0.8B_macos15.txt) by replacing each with a no-op, on
  macOS 15.5).
- **`cu_seqlens` offsets aren't checked.** Offsets past the end of the input read out of bounds, as with `fla`.
  Checking them would need a GPU sync. Other shape mismatches raise a `ValueError`.
- **Quantization quality depends on model size.** 8-bit matched fp16 on the 0.8B. 4-bit didn't: it changed the
  0.8B's output noticeably. The 4B at 4-bit gave correct answers on the prompts I checked, but I haven't compared
  it with fp16, which doesn't fit on this Mac.

## With torch.compile

The whole model compiles with no graph breaks. Compiling also makes plain PyTorch much faster, so the gap
shrinks. For a 512-token prompt on the 0.8B (other apps open, so approximate):

| | without compile | with `torch.compile` |
|---|---|---|
| PyTorch | 1306 ms | 474 ms |
| this kernel | 571 ms | 395 ms |

But compiling has a cost on a Mac: the first call took 10 s, and every new prompt length recompiled, taking 64 s
for the second length and 701 s for the third. Without compiling, which is what `generate()` does by default, the
kernel needs no warm-up.

## Benchmarks

**End to end.** The results table comes from [`e2e/bench_quant.py`](e2e/bench_quant.py)
([0.8B output](results/quant_0.8B.txt), [4B output](results/quant_4B_4bit.txt)):

- transformers main (5.28.0.dev0), torch 2.11, `kernels-community/metal-flash-sdpa` attention in every row
- PyTorch and kernel runs interleaved, median of 3, 10 s rest between runs
- no swapping during the timed runs; plugged in; sleep and display sleep blocked
- output compared over 128 generated tokens (64 for the 4B), against fp16 PyTorch for the 0.8B and against 4-bit
  PyTorch for the 4B. Where the kernel is the only difference (0.8B fp16, 4B 4-bit), the predicted probabilities
  differ by a KL divergence of about 1e-5: too little to change the output, except where two tokens are tied (see
  above). For 0.8B 8-bit against fp16 it is
  4.9e-4, which includes the effect of quantization, and the text is still the same.

**On the latest release.** With transformers 5.27.1 and its default attention, the 0.8B in fp16 goes from
1614 to 618 ms to the first token (2.6x) and from 11.8 to 15.2 tok/s (1.29x), with identical output
([output](results/e2e_0.8B.txt), [script](e2e/bench_e2e.py)). Generation is about half as fast as in the table
because PyTorch's default attention on Macs got slower on macOS 27: in the same session, 85.5 ms per token with
the default `sdpa` against 45.4 ms with `metal-flash-sdpa`, which matches what `sdpa` did on macOS 15.5. That's
outside this kernel, and the kernel's speedup is about the same either way.

**Per layer.** [`benchmarks/benchmark.py`](benchmarks/benchmark.py) times one call of the kernel against the
PyTorch code transformers runs on a Mac without it (copied from transformers, and checked to give identical
results). Run it with `kernels benchmark srishtiii28/metal-gated-delta-net --version 1`. On the M1:

| Workload | This kernel | PyTorch | Speedup |
|---|---|---|---|
| Qwen3.5-0.8B, one generation step | 0.29 ms | 1.81 ms | 6.3x |
| Qwen3.5-0.8B, 512-token prompt | 3.06 ms | 46.0 ms | 15.0x |
| Qwen3.5-4B, one generation step | 0.40 ms | 2.63 ms | 6.5x |
| Qwen3.5-4B, 512-token prompt | 5.43 ms | 83.8 ms | 15.4x |

These are per layer. The end-to-end gain is smaller because the rest of the model doesn't change.

## Development

```sh
make test       # build with kernel-builder (Nix), then run the tests on the Mac's GPU
make test-ci    # the fast subset run by kernels-community CI
make test-dev   # same tests on a quick local build, for iterating (don't publish this build)

LOCAL_KERNELS=srishtiii28/metal-gated-delta-net=$PWD .venv/bin/python e2e/bench_e2e.py    # 0.8B end to end
LOCAL_KERNELS=srishtiii28/metal-gated-delta-net=$PWD .venv/bin/python e2e/bench_quant.py  # with quantization
```

The tests compare the kernel with transformers' own PyTorch code across precisions, head sizes, prompt lengths
from 0 to 512, long sequences, packed sequences, the memory layouts transformers actually passes in, edge values
and `torch.compile`. A test fails if the code quietly falls back to PyTorch instead of running the Metal kernel,
except for the tests of the fallback itself.

[`profiling/`](profiling/) has the scripts used to find what was worth speeding up.

## Related work

- [`kernels-community/fla`](https://huggingface.co/kernels/kernels-community/fla): the same functions for NVIDIA,
  AMD and Intel GPUs, in Triton. This repo uses its function names and arguments.
- [`kernels-community/ggml-gated-delta-net`](https://huggingface.co/kernels/kernels-community/ggml-gated-delta-net):
  llama.cpp's Metal kernel, which transformers uses for GGUF models. It replaces the whole layer, needs macOS 26,
  has builds for PyTorch 2.13 and 2.14 only, and doesn't work with `torch.compile`.
- [`tarekziade/gated-delta-net-decode-metal`](https://huggingface.co/kernels/tarekziade/gated-delta-net-decode-metal)
  and [`tarekziade/gdn-scan-metal`](https://huggingface.co/kernels/tarekziade/gdn-scan-metal): also Metal compiled
  at first use. They also cover the convolution and normalisation, which this repo leaves to PyTorch. They're
  written for the
  moe-expert-streaming project and take the whole transformers layer, rather than plugging into transformers'
  function mapping.

## License

Apache-2.0. [`chunk.py`](torch-ext/metal_gated_delta_net/chunk.py) and the PyTorch reference in
`benchmarks/benchmark.py` are adapted from transformers' Qwen3.5 code (Apache-2.0, the Qwen Team and the
Hugging Face team).

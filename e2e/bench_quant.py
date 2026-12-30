"""Quantized Qwen3.5 on MPS, with and without this kernel: transformers' `MetalConfig` (affine quantization with
`kernels-community/mlx-quantization-metal-kernels`) plus the gated delta rule from this repository.

For each configuration it reports decode ms/token and TTFT, the kernel off and on interleaved, and, against the
reference configuration (fp16 by default; `--reference 8-bit` for models whose fp16 weights don't fit in memory)
without the kernel:
  * KL(reference || config) of the next-token distribution, teacher-forced along the reference's greedy continuation
  * the fraction of free-running greedy tokens that match the reference

transformers main picks `kernels-community/metal-flash-sdpa` for attention in quantized models but keeps sdpa for
fp16, so comparisons across configs mix in a different attention kernel. Pass `--attn` to use one for all of them.
The attention used is printed per row either way.

Needs macOS 26 or later (compiled Metal kernels in `kernels`).
Usage: make build && LOCAL_KERNELS=srishtiii28/metal-gated-delta-net=$PWD python e2e/bench_quant.py
"""

import argparse
import gc
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "profiling"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bench_e2e import greedy, summary, swapouts, teacher_forced_logprobs, use_kernel  # noqa: E402
from env_report import env_report  # noqa: E402
from profile_decode import prompt_ids, run  # noqa: E402

# name -> (bits, quantize lm_head too)
CONFIGS = {
    "fp16": (None, False),
    "8-bit": (8, False),
    "4-bit": (4, False),
    "4-bit + lm_head": (4, True),
}


def load(model_id, bits, lm_head, attn=None):
    from transformers import AutoModelForCausalLM, MetalConfig

    kwargs = {"attn_implementation": attn} if attn else {}
    if bits is not None:
        # An explicit list replaces transformers' default skips, which keep lm_head in fp16.
        kwargs["quantization_config"] = MetalConfig(bits=bits, group_size=64,
                                                    modules_to_not_convert=[] if lm_head else None)
    return AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map="mps", **kwargs).eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    p.add_argument("--reference", default="fp16", choices=list(CONFIGS))
    p.add_argument("--prompt-len", type=int, default=512)
    p.add_argument("--new-tokens", type=int, default=128)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--cooldown", type=float, default=10.0)
    p.add_argument("--attn", help="attention implementation for every config, e.g. kernels-community/metal-flash-sdpa")
    args = p.parse_args()
    print(" | ".join(f"{k}: {v}" for k, v in env_report().items()))

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    chat = tok.apply_chat_template([{"role": "user", "content": "Explain how a refrigerator works, step by step."}],
                                   add_generation_prompt=True, return_tensors="pt", enable_thinking=False,
                                   return_dict=True)["input_ids"].to("mps")

    ref_tokens = ref_logps = None
    rows = []
    for name in [args.reference] + [c for c in args.configs if c != args.reference]:
        bits, lm_head = CONFIGS[name]
        model = load(args.model, bits, lm_head, args.attn)
        footprint = model.get_memory_footprint() / 2**30
        attn = model.config.get_text_config()._attn_implementation
        ids = prompt_ids(model.config.get_text_config().vocab_size, args.prompt_len)
        run(model, prompt_ids(model.config.get_text_config().vocab_size, 32), 4)  # warmup

        if ref_tokens is None:
            ref_tokens = greedy(model, chat, args.new_tokens)
            ref_logps = teacher_forced_logprobs(model, chat, ref_tokens).cpu()
            print(f"{name} greedy:", repr(tok.decode(ref_tokens[:40])))
        use_kernel(model, True)
        logps = teacher_forced_logprobs(model, chat, ref_tokens).cpu()
        tokens = greedy(model, chat, args.new_tokens)
        kl = F.kl_div(logps, ref_logps, log_target=True, reduction="none").sum(-1)
        match = (tokens == ref_tokens).float().mean().item()
        if name != args.reference:
            print(f"{name} greedy:", repr(tok.decode(tokens[:40])))
        del logps
        torch.mps.empty_cache()

        swap0 = swapouts()
        times = {"torch": [], "kernel": []}
        for _ in range(args.runs):
            for which in times:
                use_kernel(model, which == "kernel")
                time.sleep(args.cooldown)
                run(model, ids, 2)
                times[which].append(run(model, ids, args.new_tokens))
        swapped = swapouts() - swap0
        for which in times:
            ttft, step, _, _ = summary(times[which])
            rows.append((name, which, attn, footprint, ttft, step, kl.mean().item(), kl.max().item(), match, swapped))
        print(f"done: {name}", flush=True)

        del model
        gc.collect()
        torch.mps.empty_cache()

    print(f"\n{args.model}, prompt {args.prompt_len}, {args.new_tokens} new tokens, median of {args.runs} "
          f"interleaved runs, {args.cooldown:.0f}s cooldown. KL and greedy match are vs {args.reference} torch, with the kernel on.")
    print(f"{'config':16s} {'GDN':7s} {'attention':36s} {'GiB':>5s} {'TTFT ms':>8s} {'ms/tok':>7s} {'tok/s':>6s} "
          f"{'KL mean':>8s} {'KL max':>8s} {'greedy':>7s} {'swapouts':>8s}")
    for name, which, attn, gib, ttft, step, klm, klx, match, swapped in rows:
        print(f"{name:16s} {which:7s} {attn:36s} {gib:5.2f} {ttft * 1e3:8.0f} {step * 1e3:7.1f} {1 / step:6.1f} "
              f"{klm:8.2e} {klx:8.2e} {match * 100:6.1f}% {swapped:8d}")


if __name__ == "__main__":
    main()

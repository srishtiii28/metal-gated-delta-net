"""End-to-end check of the kernel inside a real Qwen3.5 checkpoint on MPS.

The kernels are enabled the way a transformers user would: a `KernelConfig` mapping transformers'
`fused_recurrent_gated_delta_rule` (decode) and `chunk_gated_delta_rule` (prefill) to this repository's layers.

Reports, against the unmodified model:
  * speed: decode ms/token and TTFT, runs interleaved baseline / kernel so drift hits both equally
  * L2: mean / max KL(baseline || kernel) of the next-token distribution, teacher-forced over the decode steps
  * L3: free-running greedy decoding, the fraction of matching tokens and the first divergence

Usage: make build && LOCAL_KERNELS=srishtiii28/metal-gated-delta-net=$PWD python benchmarks/bench_e2e.py
"""

import argparse
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "profiling"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from env_report import env_report  # noqa: E402
from profile_decode import decode_steps, load, prompt_ids, run  # noqa: E402

REPO = "srishtiii28/metal-gated-delta-net"


def use_kernel(model, on: bool):
    from transformers import KernelConfig

    if on:
        repo = {"version": 1, "trust_remote_code": True}
        config = KernelConfig({
            "fused_recurrent_gated_delta_rule": (f"{REPO}:recurrent_gated_delta_rule", repo),
            "chunk_gated_delta_rule": (f"{REPO}:chunk_gated_delta_rule", repo),
        })
        model.set_use_kernels(True, kernel_config=config)
    else:
        model.reset_kernels()


def swapouts() -> int:
    out = subprocess.check_output(["vm_stat"], text=True)
    return int(next(l for l in out.splitlines() if l.startswith("Swapouts")).split()[-1].rstrip("."))


def summary(times):
    ttfts, steps = zip(*times)
    return statistics.median(ttfts), statistics.median(steps), min(steps), max(steps)


@torch.inference_mode()
def teacher_forced_logprobs(model, prompt, tokens):
    """Next-token log-probs at each decode step, feeding a fixed token sequence one token at a time."""
    out = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
    cache, logps = out.cache, [out.logits[:, -1].float().log_softmax(-1)]
    for t in tokens[:-1]:
        out = model(input_ids=t.view(1, 1), cache=cache, use_cache=True)
        cache = out.cache
        logps.append(out.logits[:, -1].float().log_softmax(-1))
    return torch.cat(logps)


@torch.inference_mode()
def greedy(model, prompt, n):
    out = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
    token = out.logits[:, -1:].argmax(-1)
    tokens = [token]
    cache = out.cache
    for _ in range(n - 1):
        cache, token = decode_steps(model, cache, token, 1)
        tokens.append(token)
    return torch.cat(tokens, dim=1)[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--prompt-len", type=int, default=512)
    p.add_argument("--new-tokens", type=int, default=128)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--cooldown", type=float, default=10.0, help="seconds of idle before each timed run")
    args = p.parse_args()
    print(" | ".join(f"{k}: {v}" for k, v in env_report().items()))

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    chat = tok.apply_chat_template([{"role": "user", "content": "Explain how a refrigerator works, step by step."}],
                                   add_generation_prompt=True, return_tensors="pt", enable_thinking=False,
                                   return_dict=True)["input_ids"].to("mps")

    model = load(args.model)
    vocab = model.config.vocab_size
    ids = prompt_ids(vocab, args.prompt_len)
    run(model, prompt_ids(vocab, 32), 4)  # warmup

    ref_tokens = greedy(model, chat, args.new_tokens)
    ref_logps = teacher_forced_logprobs(model, chat, ref_tokens)
    use_kernel(model, True)
    run(model, prompt_ids(vocab, 32), 4)  # warmup: compiles the Metal library
    kern_logps = teacher_forced_logprobs(model, chat, ref_tokens)
    kern_tokens = greedy(model, chat, args.new_tokens)

    # Reduce the correctness check to scalars and free its [steps, vocab] tensors before timing: on an
    # 8 GB machine keeping them alive is enough to make the timed runs swap.
    kl = F.kl_div(kern_logps, ref_logps, log_target=True, reduction="none").sum(-1)
    kl_mean, kl_max, kl_steps = kl.mean().item(), kl.max().item(), len(kl)
    same = (kern_tokens == ref_tokens).cpu()
    del kl, kern_logps, ref_logps
    torch.mps.empty_cache()

    swap0 = swapouts()
    times = {"baseline": [], "kernel": []}
    for _ in range(args.runs):
        for name in times:
            use_kernel(model, name == "kernel")
            time.sleep(args.cooldown)  # against thermal throttling
            # Warm after the cooldown: switching kernels drops MPS's cached graphs, and an idle M1 GPU clocks down.
            run(model, ids, 2)
            times[name].append(run(model, ids, args.new_tokens))
    swap1 = swapouts()
    base, kern = summary(times["baseline"]), summary(times["kernel"])

    first = int((~same).nonzero()[0]) if not same.all() else None

    print(f"\n{args.model}, fp16, prompt {args.prompt_len}, {args.new_tokens} new tokens, "
          f"median of {args.runs} interleaved runs, {args.cooldown:.0f}s cooldown")
    print(f"{'':10s} {'TTFT ms':>9s} {'decode ms/tok':>14s} {'tok/s':>7s} {'range ms/tok':>14s}")
    for name, (ttft, step, lo, hi) in (("baseline", base), ("kernel", kern)):
        print(f"{name:10s} {ttft * 1000:9.0f} {step * 1000:14.1f} {1 / step:7.1f} {lo * 1000:6.1f}-{hi * 1000:.1f}")
    print(f"decode speedup: {base[1] / kern[1]:.2f}x, TTFT speedup: {base[0] / kern[0]:.2f}x")
    print(f"swapouts during timed runs: {swap1 - swap0}{'  (INVALID: the machine swapped)' if swap1 > swap0 else ''}")
    print(f"MPS driver memory at end: {torch.mps.driver_allocated_memory() / 2**30:.2f} GiB")
    print(f"\nL2 teacher-forced KL over {kl_steps} steps: mean {kl_mean:.2e}, max {kl_max:.2e}")
    print(f"L3 greedy tokens matching: {same.float().mean().item() * 100:.1f}%, "
          f"first divergence: {'none' if first is None else f'step {first}'}")


if __name__ == "__main__":
    main()

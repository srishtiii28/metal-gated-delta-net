"""Baseline decode/prefill timings for a Qwen3.5 checkpoint on MPS, plus a torch.profiler op table.

For how much of that time the GDN fallbacks account for, use ablate_upper_bound.py: per-module
sync-bracketed timing inflates small ops too much to give meaningful shares.

Usage: python profiling/profile_decode.py [--model Qwen/Qwen3.5-0.8B] [--prompt-len 512] [--trace out.json]
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from env_report import env_report  # noqa: E402


def load(model_id: str, dtype=torch.float16):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map="mps").eval()


def prompt_ids(vocab: int, n: int) -> torch.Tensor:
    # Fixed random tokens: timing does not depend on content, and this keeps runs comparable.
    g = torch.Generator().manual_seed(0)
    return torch.randint(1000, min(vocab, 150000), (1, n), generator=g).to("mps")


@torch.inference_mode()
def decode_steps(model, cache, token, n: int):
    for _ in range(n):
        out = model(input_ids=token, cache=cache, use_cache=True)
        cache, token = out.cache, out.logits[:, -1:].argmax(-1)
    return cache, token


@torch.inference_mode()
def run(model, ids, new_tokens: int):
    """Prefill, then greedy 1-token decode with the cache. Returns (ttft_s, decode_s_per_token)."""
    torch.mps.synchronize()
    t0 = time.perf_counter()
    out = model(input_ids=ids, use_cache=True, logits_to_keep=1)  # as generate() does: only the last position
    token = out.logits[:, -1:].argmax(-1)
    torch.mps.synchronize()
    t1 = time.perf_counter()
    decode_steps(model, out.cache, token, new_tokens)
    torch.mps.synchronize()
    return t1 - t0, (time.perf_counter() - t1) / new_tokens


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--prompt-len", type=int, default=512)
    p.add_argument("--new-tokens", type=int, default=64)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--trace", help="write a chrome trace of the profiled decode steps here")
    args = p.parse_args()

    print(" | ".join(f"{k}: {v}" for k, v in env_report().items()))
    model = load(args.model)
    vocab = model.config.get_text_config().vocab_size
    run(model, prompt_ids(vocab, 32), 4)  # warmup: MPS builds its graph caches on first use

    ttfts, steps = zip(*(run(model, prompt_ids(vocab, args.prompt_len), args.new_tokens) for _ in range(args.runs)))
    print(f"\n{args.model}, fp16, prompt {args.prompt_len}, {args.new_tokens} new tokens, {args.runs} runs")
    print(f"  TTFT   median {statistics.median(ttfts) * 1000:.0f} ms  (range {min(ttfts) * 1000:.0f}-{max(ttfts) * 1000:.0f})")
    step = statistics.median(steps)
    print(f"  decode median {step * 1000:.1f} ms/token = {1 / step:.1f} tok/s  "
          f"(range {min(steps) * 1000:.1f}-{max(steps) * 1000:.1f})")

    n_prof = 8
    with torch.inference_mode():
        out = model(input_ids=prompt_ids(vocab, args.prompt_len), use_cache=True, logits_to_keep=1)
    cache, token = out.cache, out.logits[:, -1:].argmax(-1)
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        decode_steps(model, cache, token, n_prof)
        torch.mps.synchronize()
    table = prof.key_averages()
    calls = sum(e.count for e in table if e.key.startswith("aten::"))
    print(f"\n  aten calls per decode token (nested calls included): {calls / n_prof:.0f}")
    print(table.table(sort_by="self_cpu_time_total", row_limit=12))
    if args.trace:
        prof.export_chrome_trace(args.trace)
        print(f"  trace: {args.trace} (open in https://ui.perfetto.dev)")


if __name__ == "__main__":
    main()

"""Upper bound on what kernels for the Gated DeltaNet fallbacks can save.

Replaces each torch fallback with a near-free stub that returns tensors of the right shape (outputs are
WRONG; only timing matters), then measures un-instrumented decode and prefill. The time that disappears is
the most a perfect, zero-cost kernel could save. A real kernel saves less.

Usage: python profiling/ablate_upper_bound.py [--model Qwen/Qwen3.5-0.8B] [--prompt-len 512]
"""

import argparse
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from env_report import env_report  # noqa: E402
from profile_decode import load, prompt_ids, run  # noqa: E402


def stub_recurrent(query, key, value, g, beta, initial_state=None, output_final_state=False, **kw):
    b, t, hv, dv = value.shape
    state = initial_state if initial_state is not None else value.new_zeros(b, hv, key.shape[-1], dv, dtype=torch.float32)
    return value.clone(), (state if output_final_state else None)


def stub_conv_update(hidden_states, conv_state, weight, bias=None, activation=None, **kw):
    return hidden_states.clone()


def stub_conv_fn(x, weight, bias=None, activation=None, **kw):
    return x.clone()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--prompt-len", type=int, default=512)
    p.add_argument("--new-tokens", type=int, default=64)
    p.add_argument("--runs", type=int, default=5)
    args = p.parse_args()
    print(" | ".join(f"{k}: {v}" for k, v in env_report().items()))

    import transformers.models.qwen3_5.modeling_qwen3_5 as M

    model = load(args.model, torch.float16)
    vocab = model.config.get_text_config().vocab_size
    ids = prompt_ids(vocab, args.prompt_len)
    norms = [m.norm for m in model.modules() if type(m).__name__ == "Qwen3_5GatedDeltaNet"]
    orig = {n: getattr(M, n) for n in ("torch_recurrent_gated_delta_rule", "torch_chunk_gated_delta_rule",
                                       "causal_conv1d_update", "causal_conv1d_fn")}
    orig_norm_fwd = type(norms[0]).forward

    def set_config(rec=False, chunk=False, conv=False, norm=False):
        M.torch_recurrent_gated_delta_rule = stub_recurrent if rec else orig["torch_recurrent_gated_delta_rule"]
        M.torch_chunk_gated_delta_rule = stub_recurrent if chunk else orig["torch_chunk_gated_delta_rule"]
        M.causal_conv1d_update = stub_conv_update if conv else orig["causal_conv1d_update"]
        M.causal_conv1d_fn = stub_conv_fn if conv else orig["causal_conv1d_fn"]
        type(norms[0]).forward = (lambda self, h, gate=None: h) if norm else orig_norm_fwd

    configs = [
        ("baseline (torch fallbacks)", {}),
        ("stub recurrent rule", {"rec": True}),
        ("stub conv", {"conv": True}),
        ("stub gated norm", {"norm": True}),
        ("stub rec+conv+norm (decode ceiling)", {"rec": True, "conv": True, "norm": True}),
        ("stub chunk rule", {"chunk": True}),
        ("stub chunk+conv+norm (prefill ceiling)", {"chunk": True, "conv": True, "norm": True}),
    ]
    set_config()
    run(model, prompt_ids(vocab, 32), 4)  # warmup
    results = {}
    for _ in range(args.runs):  # interleave configs so drift/thermal hits all equally
        for name, cfg in configs:
            set_config(**cfg)
            run(model, prompt_ids(vocab, 32), 2)
            a, b = run(model, ids, args.new_tokens)
            results.setdefault(name, ([], []))
            results[name][0].append(a)
            results[name][1].append(b)
    set_config()

    base_ttft = statistics.median(results[configs[0][0]][0])
    base_dec = statistics.median(results[configs[0][0]][1])
    print(f"\n[{args.model}] prompt {args.prompt_len}, {args.new_tokens} new tokens, median of {args.runs} interleaved runs")
    print(f"{'config':42s} {'TTFT ms':>9s} {'saves':>7s} {'decode ms/tok':>14s} {'tok/s':>7s} {'saves':>7s}")
    for name, _ in configs:
        ttft = statistics.median(results[name][0])
        dec = statistics.median(results[name][1])
        print(f"{name:42s} {ttft * 1000:9.0f} {100 * (1 - ttft / base_ttft):6.0f}% {dec * 1000:14.1f} "
              f"{1 / dec:7.1f} {100 * (1 - dec / base_dec):6.0f}%")


if __name__ == "__main__":
    main()

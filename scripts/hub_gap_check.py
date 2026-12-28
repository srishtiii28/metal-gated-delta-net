"""Gate U1/U2: is the MPS Gated DeltaNet slot in transformers still empty?

Checks, without credentials:
  1. Hub kernel repos matching GDN / delta / metal search terms.
  2. transformers `main` kernel mappings: any "mps" entry for the GDN functions.
  3. GitHub issues/PRs in transformers and kernels-community mentioning an MPS GDN.

Exit code 0 = gap still open, 1 = something needs a human look.
"""

import json
import re
import sys
import urllib.parse
import urllib.request

KNOWN = {
    "marcsun13/ggml-gated-delta-net",  # ggml Metal GDN, GGUF path only, macOS 26+
    "ggml-org/ggml-gated-delta-net",
    "flashrt/gated-delta-attention",  # CUDA SM110/SM120
    "dstair/gated-deltanet-nki-trainium",  # Trainium
    "baladhurgesh97/triton-gdn-decode",  # Triton (CUDA), torch-universal
    "pat883/gdn-hip",  # ROCm RDNA4
    "rick00767/qwen35-gdn-triton",  # Triton (CUDA), from the LinkedIn thread
    "srishtiii28/metal-gated-delta-net",  # ours
    # Reviewed 2026-12-28, from the kernel-repo search:
    "kernels-community/ggml-gated-delta-net",  # the ggml Metal kernel; builds for torch 2.13 and 2.14 only
    "kernels-staging/ggml-gated-delta-net",  # staging copy of the above
    "tarekziade/gated-delta-net-decode-metal",  # Metal, compile_shader; takes the layer module, not a custom op
    "tarekziade/gdn-scan-metal",  # Metal, compile_shader; prefill scan, not a custom op
    "Atlas-Inference/gdn",  # CUDA aarch64 and ROCm; mapped in transformers for those
    "phanerozoic/gated-deltanet",  # CUDA
    "humanfia-lab/gdn-prefill",  # CUDA
    "humanfia-lab/leapquant-gdn-flush",  # CUDA
    "humanfia-lab/dev-gated-delta-rule-decode-h48-dk128-dv128",  # CUDA
    "humanfia-lab/dev-gated-delta-rule-prefill-h48-dk128-dv128",  # CUDA
    "humanfia-lab/dev-gdn-decode-qk4-v8-d128-k-last",  # CUDA
    "humanfia-lab/dev-gdn-prefill-qk4-v8-d128-k-last",  # CUDA
    "jburtoft/qwen35-gdn-deltanet-neuron-kernels",  # AWS Neuron
    "Xylolabs/gated-delta-Tenstorrent-Tensix",  # Tenstorrent
    "Xylolabs/gdn-gates-sfpu-Tenstorrent-Tensix",  # Tenstorrent
    "webgpu-kernels/com.microsoft.GatedDeltaNet",  # WebGPU
}
GDN_FUNCS = ("fused_recurrent_gated_delta_rule", "chunk_gated_delta_rule", "RMSNormGated", "Qwen3_5GatedDeltaNet")
HUB_KERNELS_URL = (
    "https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/integrations/hub_kernels.py"
)


def _get(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "hub-gap-check"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode()


def hub_candidates() -> set[str]:
    found = set()
    # Kernel repos are their own repo type (/api/kernels); older ones are model repos tagged "kernels".
    for term in ("gated-delta", "gated_delta", "deltanet", "gdn", "delta-net"):
        for url in (
            "https://huggingface.co/api/kernels?" + urllib.parse.urlencode({"search": term, "limit": 200}),
            "https://huggingface.co/api/models?" + urllib.parse.urlencode(
                {"search": term, "filter": "kernels", "limit": 200}
            ),
        ):
            found |= {m["id"] for m in json.loads(_get(url))}
    return found


def mps_entries_in_mapping() -> list[str]:
    # Text heuristic: an "mps" within the mapping entry that follows a GDN name. It can flag a neighbouring
    # entry (a false alarm, which only asks for a human look) but cannot miss a real "mps" entry for these names.
    src = _get(HUB_KERNELS_URL)
    hits = []
    for func in GDN_FUNCS:
        for m in re.finditer(re.escape(f'"{func}"'), src):
            window = src[m.start() : m.start() + 1500]
            if re.search(r'"mps"|"metal"|type="mps"', window):
                hits.append(func)
                break
    return hits


def github_mentions() -> list[str]:
    out = []
    for q in (
        "repo:huggingface/transformers mps gated delta",
        "repo:huggingface/transformers GatedDeltaNet metal",
        "repo:huggingface/kernels-community metal gated delta",
    ):
        url = "https://api.github.com/search/issues?" + urllib.parse.urlencode({"q": q, "per_page": 20})
        try:
            items = json.loads(_get(url)).get("items", [])
        except Exception as e:  # rate limits are not a gap signal
            out.append(f"(search failed: {q}: {e})")
            continue
        out += [f"{i['state']:6} {i['created_at'][:10]} {i['title'][:90]}  {i['html_url']}" for i in items]
    return out


def main() -> int:
    open_gap = True
    new = sorted(hub_candidates() - KNOWN)
    print("Hub kernel repos not already known:", new or "none")
    if new:
        open_gap = False
    mps = mps_entries_in_mapping()
    print('transformers main "mps" GDN mapping entries:', mps or "none")
    if mps:
        open_gap = False
    print("GitHub issues/PRs to review by hand:")
    for line in dict.fromkeys(github_mentions()):
        print("  ", line)
    print("GAP STILL OPEN" if open_gap else "NEEDS A HUMAN LOOK")
    return 0 if open_gap else 1


if __name__ == "__main__":
    sys.exit(main())

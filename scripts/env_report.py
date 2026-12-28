"""Print the environment every benchmark table must carry."""

import json
import platform
import subprocess
from importlib import metadata


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _chip() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        return platform.processor()


def _version(pkg: str) -> str:
    """The installed version, plus the git commit for a source install (e.g. transformers from main)."""
    try:
        dist = metadata.distribution(pkg)
    except metadata.PackageNotFoundError:
        return "not installed"
    url = dist.read_text("direct_url.json")
    commit = json.loads(url).get("vcs_info", {}).get("commit_id") if url else None
    return f"{dist.version} ({commit[:10]})" if commit else dist.version


def env_report() -> dict:
    import torch

    info = {
        "chip": _chip(),
        "os": f"macOS {platform.mac_ver()[0]}" if platform.system() == "Darwin" else platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "mps": torch.backends.mps.is_available(),
        "commit": _git_sha(),
    }
    for pkg in ("transformers", "kernels"):
        info[pkg] = _version(pkg)
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name()
    return info


if __name__ == "__main__":
    print(" | ".join(f"{k}: {v}" for k, v in env_report().items()))

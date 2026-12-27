"""Print the environment every benchmark table must carry."""

import platform
import subprocess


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
        try:
            info[pkg] = __import__(pkg).__version__
        except ImportError:
            info[pkg] = "not installed"
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name()
    return info


if __name__ == "__main__":
    print(" | ".join(f"{k}: {v}" for k, v in env_report().items()))

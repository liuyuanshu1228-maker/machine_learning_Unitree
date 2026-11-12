"""Record the hardware and software environment used for experiments.

Usage:
    python scripts/env_report.py --out results/environment.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _mem_total_gb() -> float | None:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return round(int(line.split()[1]) / 1024 / 1024, 2)
    except OSError:
        return None
    return None


def _pkg_version(name: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return None


def collect() -> dict:
    info: dict = {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_model": _cpu_model(),
        "logical_cpus": os.cpu_count(),
        "mem_total_gb": _mem_total_gb(),
        "gpu": None,
    }
    if shutil.which("nvidia-smi"):
        try:
            info["gpu"] = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10,
            ).stdout.strip() or None
        except Exception:
            info["gpu"] = None
    try:
        import torch

        info["torch_num_threads_default"] = torch.get_num_threads()
        info["cuda_available"] = torch.cuda.is_available()
    except ImportError:
        info["cuda_available"] = None
    info["packages"] = {
        p: _pkg_version(p)
        for p in ["torch", "torchvision", "numpy", "pandas", "scikit-learn",
                  "scipy", "matplotlib", "opencv-python-headless", "PyYAML", "pytest"]
    }
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/environment.json")
    args = ap.parse_args()
    info = collect()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()

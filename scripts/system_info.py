#!/usr/bin/env python3
"""Print reproducibility-safe system and ML runtime information as JSON."""

from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from importlib import import_module
import json
import platform
import sys


def installed_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def pytorch_mps_available(torch_installed: bool) -> bool:
    if not torch_installed:
        return False

    torch = import_module("torch")
    backends = getattr(torch, "backends", None)
    mps_backend = getattr(backends, "mps", None)
    return bool(mps_backend and mps_backend.is_available())


def collect_system_info() -> dict[str, str | bool | None]:
    machine = platform.machine()
    is_macos = sys.platform == "darwin"
    torch_version = installed_version("torch")
    architecture = machine.lower()
    macos_version = platform.mac_ver()[0] or None if is_macos else None

    return {
        "macos_version": macos_version,
        "apple_silicon_architecture": (
            "arm64"
            if is_macos and architecture in {"arm64", "aarch64"}
            else None
        ),
        "python_version": platform.python_version(),
        "processor_identifier": platform.processor() or machine,
        "machine": machine,
        "timestamp_utc": datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
        "pytorch_version": torch_version,
        "mlx_version": installed_version("mlx"),
        "pytorch_mps_available": pytorch_mps_available(torch_version is not None),
    }


if __name__ == "__main__":
    print(json.dumps(collect_system_info(), indent=2))
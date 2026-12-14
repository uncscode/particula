"""Send standard-library setup before installing Particula."""

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path


def probe(device: str, folder: Path) -> dict:
    """Inspect the actual VM before sending any study data."""
    gpu = None
    if device == "L4":
        gpu = subprocess.check_output(  # noqa: S603
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],  # noqa: S607
            text=True,
            timeout=10,
        ).strip()
    available = next(
        line
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    # The SSH working directory may be on a different filesystem.
    parent = folder.parent
    while True:
        try:
            parent.stat()
            break
        except FileNotFoundError:
            if parent == parent.parent:
                raise
            parent = parent.parent
    if not parent.is_dir():
        raise NotADirectoryError
    return {
        "gpu": gpu,
        "cpus": len(os.sched_getaffinity(0)),
        "memory_mib": int(available.split()[1]) // 1024,
        "free_mib": shutil.disk_usage(parent).free // 1024**2,
        "architecture": platform.machine(),
        "system": platform.system(),
        "python": platform.python_version(),
        "abi": sys.implementation.cache_tag,
    }


def _wheels(request: dict) -> list[str]:
    if not isinstance(request["wheels"], dict) or not request["wheels"]:
        raise ValueError("Missing wheel lock")
    wheels = []
    for filename, spec in request["wheels"].items():
        with Path(filename).open("rb") as stream:
            if (
                os.fstat(stream.fileno()).st_size != spec["bytes"]
                or hashlib.file_digest(stream, "sha256").hexdigest()
                != spec["sha256"]
            ):
                raise ValueError("Changed wheel")
        wheels.append("./" + filename)
    return wheels


def _run(command: list[str], deadline: float) -> None:
    subprocess.run(  # noqa: S603
        command,
        check=True,
        timeout=deadline - time.time(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def install(base: Path, expected: str, deadline: float) -> None:
    """Report only a request-bound setup stage, never subprocess diagnostics."""
    if not re.fullmatch(r"[a-f0-9]{64}", expected):
        raise SystemExit(1)
    stage = "request"
    try:
        os.chdir(base)
        raw = Path("request.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Changed request")
        request = json.loads(raw)
        device = request["device"]
        if device not in ("CPU", "L4"):
            raise ValueError("Unexpected device")
        stage = "wheels"
        wheels = _wheels(request)
        stage = "venv"
        _run([sys.executable, "-I", "-m", "venv", "env"], deadline)
        python = "env/bin/python"
        pip = [python, "-I", "-m", "pip", "--isolated"]
        stage = "install"
        _run(
            [
                *pip,
                "install",
                "--no-index",
                "--no-deps",
                "--only-binary=:all:",
                "--no-cache-dir",
                *wheels,
            ],
            deadline,
        )
        stage = "pip_check"
        _run([*pip, "check"], deadline)
        if device == "L4":
            stage = "extras"
            _run([python, "-I", "-c", _VALIDATE_EXTRAS], deadline)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        subprocess.SubprocessError,
    ):
        print(f"particula-setup-v1 {expected} {stage}")
        raise SystemExit(1) from None
    print(f"particula-setup-v1 {expected} ready")


# pip check does not validate optional dependencies.
_VALIDATE_EXTRAS = r"""
import matplotlib, re, warp
from importlib.metadata import version
for package, minimum in (("matplotlib", (3, 8)), ("warp-lang", (1, 11))):
    pin = version(package)
    if not re.fullmatch(r"[0-9]+\.[0-9]+(?:\.[0-9]+)*(?:\.post[0-9]+)?", pin):
        raise ValueError("Expected stable optional dependency")
    if tuple(map(int, pin.split(".")[:2])) < minimum:
        raise ValueError("Unsupported optional dependency")
"""


if __name__ == "__main__":
    action, folder, *args = sys.argv[1:]
    if action == "probe":
        print(json.dumps(probe(args[0], Path(folder))))
    elif action == "create":
        (Path(folder) / "work").mkdir(parents=True, exist_ok=False)
    elif action == "install":
        install(Path(folder), args[0], float(args[1]))

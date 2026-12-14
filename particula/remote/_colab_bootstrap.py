"""Send standard-library setup before installing Particula."""

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path


def probe(device: str) -> dict:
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
    return {
        "gpu": gpu,
        "cpus": len(os.sched_getaffinity(0)),
        "memory_mib": int(available.split()[1]) // 1024,
        "free_mib": shutil.disk_usage(".").free // 1024**2,
        "architecture": platform.machine(),
        "system": platform.system(),
        "python": platform.python_version(),
        "abi": sys.implementation.cache_tag,
    }


def install(base: Path, expected: str, deadline: float) -> None:
    """Verify the exact wheel set and create an offline isolated environment."""
    os.chdir(base)
    raw = Path("request.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Changed request")
    request = json.loads(raw)
    wheels = []
    for filename, spec in request["wheels"].items():
        with Path(filename).open("rb") as stream:
            if (
                os.fstat(stream.fileno()).st_size != spec["bytes"]
                or hashlib.file_digest(stream, "sha256").hexdigest()
                != spec["sha256"]
            ):
                raise ValueError("Changed wheel")
        extras = (
            "[gpu,plot]"
            if filename.startswith("particula-") and request["device"] == "L4"
            else ""
        )
        wheels.append("./" + filename + extras)
    for command in (
        [sys.executable, "-I", "-m", "venv", "env"],
        [
            "env/bin/python",
            "-I",
            "-m",
            "pip",
            "--isolated",
            "install",
            "--no-index",
            "--only-binary=:all:",
            "--no-cache-dir",
            *wheels,
        ],
        ["env/bin/python", "-I", "-m", "pip", "--isolated", "check"],
    ):
        subprocess.run(  # noqa: S603
            command,
            check=True,
            timeout=deadline - time.time(),  # noqa: S603
            stdout=subprocess.DEVNULL,
        )


if __name__ == "__main__":
    action, folder, *args = sys.argv[1:]
    if action == "probe":
        print(json.dumps(probe(args[0])))
    elif action == "create":
        (Path(folder) / "work").mkdir(parents=True, exist_ok=False)
    elif action == "install":
        install(Path(folder), args[0], float(args[1]))

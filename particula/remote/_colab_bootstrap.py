"""Send standard-library setup before installing Particula."""

import hashlib
import importlib.util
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


# Keep base64 uploads bounded in google-colab-cli 0.8.1. The bootstrap
# digest binds this transfer policy to the reviewed plan.
WHEEL_CHUNK_BYTES = 8 * 1024**2


def _assemble(filename: str, size: int) -> None:
    """Reassemble an approved wheel in the fresh attempt directory."""
    if Path(filename).name != filename or not filename.endswith(".whl"):
        raise ValueError("Invalid wheel name")
    with Path(filename).open("xb") as target:
        for offset in range(0, size, WHEEL_CHUNK_BYTES):
            chunk = Path(f"{filename}.part{offset}")
            length = min(size - offset, WHEEL_CHUNK_BYTES)
            with chunk.open("rb") as stream:
                block = stream.read(length + 1)
            if len(block) != length:
                raise ValueError("Incorrect chunk size")
            target.write(block)
            chunk.unlink()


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
        # pip --python starts a second interpreter. Keep host Python paths
        # and pip configuration out of the target interpreter as well.
        env={
            **{
                k: v
                for k, v in os.environ.items()
                if not k.startswith(("PYTHON", "PIP_", "_PIP_"))
            },
            "PIP_CONFIG_FILE": os.devnull,
        },
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


_PYTHON = "env/bin/python"


def _pip() -> list[str]:
    if importlib.util.find_spec("pip") is not None:
        command = [sys.executable, "-I", "-m", "pip", "--python", _PYTHON]
    else:
        command = [_PYTHON, "-I", "-m", "pip"]
    return [*command, "--isolated", "--require-virtualenv"]


def create(base: Path, expected: str, deadline: float) -> None:
    """Check the isolated interpreter and installer before uploading files."""
    if not re.fullmatch(r"[a-f0-9]{64}", expected):
        raise SystemExit(1)
    stage = "create"
    try:
        base.mkdir(parents=True, exist_ok=False)
        os.chdir(base)
        Path("work").mkdir()
        stage = "venv"
        command = [sys.executable, "-I", "-m", "venv"]
        # Hosted Python can supply pip without a working ensurepip module.
        # Bare interpreters instead need their bundled installer.
        if importlib.util.find_spec("pip") is not None:
            command.append("--without-pip")
        _run([*command, "env"], deadline)
        stage = "pip"
        _run([*_pip(), "check"], deadline)
    except (OSError, ValueError, subprocess.SubprocessError):
        print(f"particula-create-v1 {expected} {stage}")
        raise SystemExit(1) from None
    print(f"particula-create-v1 {expected} ready")


def _environment_digest(env: Path) -> str:
    """Pin the installed files and links before any simulation code runs."""
    if env.is_symlink() or not (env / "bin/python").is_file():
        raise ValueError("Missing private environment")
    digest = hashlib.sha256()

    def visit(directory: Path) -> None:
        for path in sorted(directory.iterdir()):
            if path.is_symlink():
                item = ("link", os.readlink(path))
            elif path.is_dir():
                visit(path)
                continue
            elif path.is_file():
                with path.open("rb") as stream:
                    item = (
                        "file",
                        hashlib.file_digest(stream, "sha256").hexdigest(),
                    )
            else:
                raise ValueError("Unexpected environment entry")
            digest.update(
                json.dumps([str(path.relative_to(env)), *item]).encode()
            )

    visit(env)
    with (env / "bin/python").open("rb") as stream:
        digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def reuse(base: Path, expected: str, parent: Path, pin: str) -> None:
    """Create only a new workspace after verifying the original environment."""
    if not re.fullmatch(r"[a-f0-9]{64}", expected):
        raise SystemExit(1)
    stage = "environment"
    try:
        if _environment_digest(parent / "env") != pin:
            raise ValueError("Retained environment changed")
        stage = "create"
        base.mkdir(parents=True, exist_ok=False)
        (base / "work").mkdir()
    except (OSError, ValueError, RecursionError):
        print(f"particula-reuse-v1 {expected} {stage}")
        raise SystemExit(1) from None
    print(f"particula-reuse-v1 {expected} ready")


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
        # Use the existing setup connection for all joins. Rehash every
        # wheel, including joined files, before allowing pip to run.
        stage = "chunks"
        for filename, spec in request["wheels"].items():
            if spec["bytes"] > WHEEL_CHUNK_BYTES:
                _assemble(filename, spec["bytes"])
        stage = "wheels"
        wheels = _wheels(request)
        pip = _pip()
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
            _run([_PYTHON, "-I", "-c", _VALIDATE_EXTRAS], deadline)
        suffix = ""
        if request.get("retain_environment"):
            stage = "environment"
            suffix = " " + _environment_digest(Path("env"))
    except (
        RecursionError,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        subprocess.SubprocessError,
    ):
        print(f"particula-setup-v1 {expected} {stage}")
        raise SystemExit(1) from None
    print(f"particula-setup-v1 {expected} ready{suffix}")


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
        create(Path(folder), args[0], float(args[1]))
    elif action == "reuse":
        reuse(Path(folder), args[0], Path(args[1]), args[2])
    elif action == "install":
        install(Path(folder), args[0], float(args[1]))

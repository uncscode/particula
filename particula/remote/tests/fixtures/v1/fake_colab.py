"""Offline executable fixture. All paths live below the test directory."""

import os
import sys

# Status polls dominate the subprocess count. Load the heavier standard
# library modules only on the transfer and worker paths that need them.
root = os.path.dirname(__file__)
mode = os.environ.get("SCENARIO")
l4 = mode in ("wrong_gpu", "l4")
op, *args = sys.argv[1:]
if op == "ssh" and args[:1] == ["--identity"]:
    if args[1] != os.environ.get("PARTICULA_COLAB_SSH_IDENTITY"):
        sys.exit(2)
    args = args[2:]
if op == "--config":
    op, *args = args[1:]
session = os.path.join(root, "active")
stopped = os.path.join(root, "stopped")
label = ""
if os.path.exists(session):
    with open(session) as stream:
        label = stream.read()
endpoint = "replacement" if mode == "reuse" else "original"
with open(os.path.join(root, "events"), "a") as log:
    print(op, *args[:2], file=log)


def fail():
    """Deliberately produce sensitive-looking, unusable diagnostics."""
    print("https://example.invalid/?signed=no")
    print("token=unprintable", file=sys.stderr)
    sys.exit(1)


def remote(path):
    """Translate VM paths to a temporary test namespace."""
    from pathlib import Path

    return Path(root) / Path(path).relative_to("/content")


def install(command, base):
    """Use the real installer for corrupted chunks, never run fake wheels."""
    if mode == "install":
        fail()
    if mode == "setup_failure":
        print("token=unprintable", file=sys.stderr)
        print(f"particula-setup-v1 {command[6]} install")
        sys.exit(1)
    if mode == "lost_setup":
        print("token=unprintable", file=sys.stderr)
        sys.exit(255)
    if mode == "corrupt_chunk":
        next(base.glob("*.part0")).write_bytes(b"changed")
        command[5] = str(base)
        os.execv(sys.executable, [sys.executable, *command[1:]])  # noqa: S606
    import json

    if json.loads((base / "request.json").read_bytes()).get(
        "retain_environment"
    ):
        # Pin a small real environment with the same bootstrap as the VM.
        (base / "env/bin").mkdir(parents=True)
        (base / "env/bin/python").symlink_to(
            os.path.join(root, "env/bin/python")
        )
        command[4] = "fixture"
        command[5] = str(base)
        command[3] += """
pin = _environment_digest(Path(folder) / "env")
print("particula-setup-v1", args[0], "ready", pin)
"""
        os.execv(sys.executable, [sys.executable, *command[1:]])  # noqa: S606
    print(f"particula-setup-v1 {command[6]} ready")


def ssh():
    """Exercise the real installed supervisor with synthetic dependencies."""
    import json

    command = args[3:]
    if command[0] == "python3":
        action = command[4]
        base = remote(command[5])
        if action == "probe":
            import platform

            if mode == "lost_probe":
                print("token=unprintable", file=sys.stderr)
                sys.exit(255)
            print(
                json.dumps(
                    dict(
                        python=platform.python_version(),
                        abi=sys.implementation.cache_tag,
                        gpu={"wrong_gpu": "NVIDIA T4", "l4": "NVIDIA L4"}.get(
                            mode
                        ),
                        system="Linux",
                        architecture="x86_64",
                        cpus=4,
                        memory_mib=4096,
                        free_mib=4096,
                    )
                )
            )
        elif action == "create":
            (base / "work").mkdir(parents=True)
            if mode == "no_venv":
                print(f"particula-create-v1 {command[6]} venv")
                print("token=unprintable", file=sys.stderr)
                sys.exit(1)
            print(f"particula-create-v1 {command[6]} ready")
        elif action == "reuse":
            command[5] = str(base)
            command[7] = str(remote(command[7]))
            os.execv(sys.executable, [sys.executable, *command[1:]])  # noqa: S606
        elif action == "install":
            install(command, base)
        else:
            fail()
        return
    if mode == "lost_launch":
        sys.exit(255)
    import subprocess

    interpreter = remote(command[0])
    request = json.loads((remote(command[-3]) / "request.json").read_bytes())
    if "parent" in request and not interpreter.is_file():
        fail()
    command[0] = os.path.join(root, "env/bin/python")
    command[-3] = str(remote(command[-3]))
    with open(os.path.join(root, "worker.log"), "wb") as stream:
        code = subprocess.call(command, stdout=stream, stderr=stream)  # noqa: S603
    sys.exit(255 if mode in ("lost_reply", "late") else code)


if op in ("sessions", "usage") and (label or os.path.exists(stopped)):
    if mode == "banner":
        if op == "sessions":
            print(
                "\n[colab] A new version of Colab CLI is available: "
                "0.9.0 (current: 0.8.1)"
            )
            print("[colab] Run 'colab update' to update.\n")
        print("\n[colab] Notice: Test notice")
        print(
            '[colab] To silence this check, set "enable_update_check": false '
            "in ~/.config/colab-cli/settings.json\n"
        )
    elif mode == "unknown_line":
        print("[colab] Notice: Missing hint")

if (
    (op == "usage" and mode == "malformed_active_usage" and label)
    or (op == "usage" and mode == "malformed_usage")
    or (op == "whoami" and mode == "malformed_owner")
):
    sys.stdout.buffer.write(b"unprintable\xff\n")
    sys.exit(0)

if op == "version":
    print("Version: 0.8.1")
elif op == "whoami":
    if mode == "refused":
        fail()
    print("Auth provider: oauth2")
    print(
        "Email:         "
        + ("other" if mode == "owner" else "me")
        + "@example.org"
    )
elif op == "sessions":
    if label:
        device = "L4" if l4 else "CPU"
        shape = "High-RAM" if l4 else "Standard"
        variant = "GPU" if device == "L4" else "DEFAULT"
        print(
            f"[{label}] {endpoint} | Hardware: {device} | Shape: {shape}"
            f" | Variant: {variant}"
        )
    else:
        print("[colab] No active sessions found on server.")
elif op == "usage":
    balance: float = (
        0 if mode == "zero" else 98 if os.path.exists(stopped) else 100
    )
    if mode == "delayed":
        balance = 99.78 if os.path.exists(os.path.join(root, "posted")) else 100
    print(f"Current balance: {balance:.2f} compute units")
    rate = (
        (42 if mode in ("expensive", "expensive_stop") else 2) if label else 0
    )
    print(f"Usage rate: {rate}.00/hr")
    print(f"Active assignments: {1 if mode == 'count' else int(bool(label))}")
elif op == "new":
    if os.environ.get("COLAB_CLI_ASSIGN_RETRIES") != "0":
        fail()
    if label or (args[2:] != (["--gpu", "L4"] if l4 else [])):
        fail()
    with open(session, "w") as stream:
        stream.write(args[1])
    if mode == "lost_new":
        fail()
    print("[colab] Session READY.")
elif op == "stop":
    if (
        mode in ("stop", "expensive_stop")
        or args != ["-s", "original"]
        or endpoint != "original"
    ):
        fail()
    os.unlink(session)
    with open(stopped, "a"):
        pass
elif not label or args[:2] != ["-s", label] or mode == op:
    fail()
elif op == "upload":
    import shutil

    if mode == "chunk_failure" and args[3].endswith(".part8388608"):
        fail()
    if os.stat(args[2]).st_size > 8 * 1024**2:
        fail()  # Simulate a service rejecting a large single PUT.
    shutil.copyfile(args[2], remote(args[3]))
elif op == "download":
    import shutil
    from pathlib import Path

    if mode == "late" and args[2].endswith("/completion.json"):
        fail()
    if mode == "missing_logs" and args[2].endswith("/diagnostics.json"):
        fail()
    shutil.copyfile(remote(args[2]), args[3])
    if mode == "corrupt" and args[2].endswith("result.txt"):
        Path(args[3]).write_text("wrong")
elif op == "ssh" and args[2] == "--":
    ssh()
else:
    fail()

"""Only dispatch the installed test runner and copy synthetic fixture bytes."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

root = Path(__file__).parent
tool, *args = sys.argv[1:]
mode = os.environ.get("SSH_SCENARIO")
options = ["-oBatchMode=yes", "-oStrictHostKeyChecking=yes"]
with (root / "ssh-events").open("a") as events:
    if tool == "ssh":
        if args != [
            *options,
            "--",
            "private",
            "python3 -I -B -m particula.remote._ssh_worker",
        ]:
            sys.exit(2)
        data = sys.stdin.buffer.read()
        action = json.loads(data)["action"]
        print(action, file=events, flush=True)
        reply = subprocess.run(  # noqa: S603
            [
                str(root / "env/bin/python"),
                "-I",
                "-B",
                "-m",
                "particula.remote._ssh_worker",
            ],
            input=data,
            capture_output=True,
            check=False,
        )
        if action == "launch" and mode == "lost":
            sys.exit(255)
        sys.stdout.buffer.write(reply.stdout)
        sys.exit(reply.returncode)
    if tool != "rsync" or args[:3] != ["-e", " ".join(["ssh", *options]), "--"]:
        sys.exit(2)
    src, dest = args[3:]
    download = src.startswith("private:")
    remote = Path((src if download else dest).removeprefix("private:"))
    if not remote.is_relative_to(root / "host"):
        sys.exit(2)
    print("download" if download else "upload", remote.name, file=events)
    if download and mode == "interrupt":
        Path(dest).write_bytes(b"partial")
        sys.exit(1)
    shutil.copyfile(src.removeprefix("private:"), dest.removeprefix("private:"))

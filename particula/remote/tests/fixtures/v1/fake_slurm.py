"""File-backed synthetic scheduler. Never execute submitted bytes."""

import json
import sys
from pathlib import Path

root = Path.home()
tool, *args = sys.argv[1:]
options = ["-oBatchMode=yes", "-oStrictHostKeyChecking=yes"]
if tool == "ssh":
    # Scheduler polls don't need the Python worker or its mock machinery.
    import pwd
    from types import SimpleNamespace
    from unittest.mock import patch

    if args != [
        *options,
        "--",
        "fixture",
        "python3 -I -B -m particula.remote._slurm_site",
    ]:
        sys.exit(2)
    from particula.remote import _slurm_site

    with patch.object(
        pwd, "getpwuid", return_value=SimpleNamespace(pw_name="fixture")
    ):
        _slurm_site.main()
    sys.exit()
if tool == "rsync":
    import shutil

    if args[:3] != ["-e", " ".join(["ssh", *options]), "--"]:
        sys.exit(2)
    paths = [Path(p.removeprefix("fixture:")) for p in args[3:]]
    if not all(path.resolve().is_relative_to(root) for path in paths):
        sys.exit(2)
    shutil.copyfile(*paths)
    sys.exit()
with (root / "calls").open("a") as stream:
    print(json.dumps([tool, *args]), file=stream)
if "--clusters=example" not in args:
    sys.exit(2)
if tool == "sbatch":
    folder = Path(next(a[8:] for a in args if a.startswith("--chdir=")))
    (folder / "script").write_bytes(sys.stdin.buffer.read())
    if not (folder / "window.json").exists():
        sys.exit(3)
    if (root / "lost").exists():
        sys.exit(1)
    print("410;example")
elif tool in ("sacct", "squeue"):
    path = root / (tool + ".txt")
    if path.exists():
        print(path.read_text())
elif tool != "scancel":
    sys.exit(4)

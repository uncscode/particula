"""File-backed synthetic scheduler. Never execute submitted bytes."""

import json
import sys
from pathlib import Path

root = Path.home()
tool = Path(sys.argv[0]).name
args = sys.argv[1:]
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

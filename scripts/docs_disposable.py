"""Run a foreground docs check in a clean checkout and remove its outputs."""

import argparse
import fcntl
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Relative to the checkout root. Keep .cache (reports and logs) and the
# authoritative website/results separate from the copies served by Astro.
OUTPUTS = tuple(
    Path("website") / name
    for name in (
        "node_modules",
        "dist",
        ".astro",
        "src/content/docs",
        "public/downloads",
        "public/images",
        "public/results",
    )
)


def _check_directory(path: Path) -> None:
    """Reject redirected paths and nested checkouts, including Git files."""
    if path.is_symlink() or path.is_mount() or os.path.lexists(path / ".git"):
        raise ValueError(f"unsafe directory: {path}")
    if path.exists() and not path.is_dir():
        raise ValueError(f"expected a directory: {path}")


def _check_outputs(*, before: bool) -> None:
    """Check every output before starting work or deleting anything."""
    root = Path(__file__).resolve().parents[1]
    if Path.cwd() != root or not Path(".git").exists():
        raise ValueError("run from the root of this Git checkout")
    if {"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"} & os.environ.keys():
        raise ValueError("use the checkout's own Git directory and index")
    tracked = subprocess.check_output(  # noqa: S603
        ["git", "ls-files", "--with-tree=HEAD", "--", *OUTPUTS]  # noqa: S607
    )
    if tracked:
        first = os.fsdecode(tracked).splitlines()[0]
        raise ValueError(f"tracked output: {first}")
    for output in OUTPUTS:
        for parent in reversed(output.parents[:-1]):
            _check_directory(parent)
        _check_directory(output)
        if output.exists():
            if before:
                raise ValueError(f"refusing to overwrite existing {output}")
            for directory, _, _ in output.walk(on_error=_raise_error):
                _check_directory(directory)


def _raise_error(error: OSError) -> None:
    """Do not skip unreadable directories during inspection."""
    raise error


def main() -> int:
    """Keep outputs through inspection and propagate the command's failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="+", help="command and arguments")
    command = parser.parse_args().command
    checkout = os.open(".", os.O_RDONLY)
    status = 0
    try:
        # Serialize opt-in runs so two empty preflights cannot claim one build.
        fcntl.flock(checkout, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _check_outputs(before=True)
        try:
            status = subprocess.run(command, check=False).returncode  # noqa: S603
        finally:
            _check_outputs(before=False)
            for output in OUTPUTS:
                if output.exists():
                    shutil.rmtree(output)
                    print(f"Removed {output}")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Disposable docs check: {error}", file=sys.stderr)
        status = status or 1
    finally:
        os.close(checkout)
    return status if status >= 0 else 128 - status


if __name__ == "__main__":
    sys.exit(main())

"""Exercise disposable docs checks in isolated Git checkouts."""

import os
import runpy
import select
import shutil
import signal
import subprocess
import sys
import textwrap
from pathlib import Path
from unittest.mock import patch

import pytest

fcntl = pytest.importorskip("fcntl")
SCRIPT = Path("scripts/docs_disposable.py")


def git(root, *args):
    """Use the fixture's own index and local commit identity."""
    subprocess.run(  # noqa: S603
        [
            shutil.which("git"),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "-c",
            "commit.gpgSign=false",
            *args,
        ],
        cwd=root,
        check=True,
    )


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    """Copy the command into a small repository with retained evidence."""
    for name in list(os.environ):
        if name.startswith("GIT_"):
            monkeypatch.delenv(name)
    root = tmp_path / "checkout"
    (root / "scripts").mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[2] / SCRIPT, root / SCRIPT)
    for name in (
        "website/results/study/data.json",
        "website/.cache/griffe.log",
        "website/public/study-data/data.zip",
        ".artifacts/inspection.log",
        "docs/index.md",
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("keep")
    git(root, "init", "-q")
    git(root, "add", "docs", "scripts", "website/results")
    git(root, "commit", "-qm", "fixture")
    return root


def run_check(root, code):
    """Run the public CLI without installing packages or building the site."""
    return subprocess.run(  # noqa: S603
        [
            sys.executable,
            SCRIPT,
            "--",
            sys.executable,
            "-c",
            "from pathlib import Path\n" + textwrap.dedent(code),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("status", [0, 27])
def test_disposable_run(checkout, status):
    """Inspection precedes cleanup even when the check fails, on repeat runs."""
    for _ in range(2):
        result = run_check(
            checkout,
            f"""
            for name in ("dist", "node_modules", ".astro", "src/content/docs",
                         "public/results", "public/downloads", "public/images"):
                target = Path("website") / name
                target.mkdir(parents=True)
                (target / "index.html").write_text("rendered")
            Path("website/node_modules/link").symlink_to("../results")
            page = Path("website/dist/index.html").read_text()
            Path(".artifacts/inspection.log").write_text(page)
            raise SystemExit({status})
        """,
        )
        assert result.returncode == status, result.stderr
        assert (
            checkout / ".artifacts/inspection.log"
        ).read_text() == "rendered"
        assert (checkout / "website/.cache/griffe.log").read_text() == "keep"
        assert (
            checkout / "website/results/study/data.json"
        ).read_text() == "keep"
        assert (
            checkout / "website/public/study-data/data.zip"
        ).read_text() == "keep"
        assert (checkout / "docs/index.md").read_text() == "keep"
        assert not list((checkout / "website").rglob("index.html"))


@pytest.mark.parametrize("name", ["dist", "node_modules", "public/results"])
def test_existing_output(checkout, name):
    """Do not let npm or the wrapper replace an existing directory."""
    existing = checkout / "website" / name
    existing.mkdir()
    (existing / "mine").write_text("keep")
    result = run_check(checkout, 'Path("started").touch()')
    assert result.returncode != 0
    assert not (checkout / "started").exists()
    assert (existing / "mine").read_text() == "keep"


def test_overlapping_run(checkout):
    """A second wrapper cannot claim outputs while the first is starting."""
    descriptor = os.open(checkout, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        result = run_check(checkout, 'Path("started").touch()')
    finally:
        os.close(descriptor)
    assert result.returncode != 0
    assert not (checkout / "started").exists()


def test_missing_tracked_output(checkout):
    """A staged deletion should not make a tracked path disposable."""
    target = checkout / "website/dist/source"
    target.parent.mkdir()
    target.touch()
    git(checkout, "add", "-f", "website/dist")
    git(checkout, "commit", "-qm", "tracked output")
    git(checkout, "rm", "-qr", "website/dist")
    assert not target.parent.exists()
    result = run_check(checkout, 'Path("started").touch()')
    assert result.returncode != 0
    assert "tracked output" in result.stderr
    assert not (checkout / "started").exists()


@pytest.mark.parametrize(
    "path", ["website/dist", "website/src", "website/src/content"]
)
def test_symlink_before_run(checkout, path):
    """Refuse both dangling links and redirected parents before work."""
    link = checkout / path
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(checkout.parent / "missing")
    result = run_check(checkout, 'Path("started").touch()')
    assert result.returncode != 0
    assert not (checkout / "started").exists()
    assert link.is_symlink()


@pytest.mark.parametrize(
    "unsafe",
    [
        'Path("website/dist").symlink_to("../..")',
        'Path("website/src").symlink_to("../../outside")',
        'Path("website/dist/project/.git").mkdir(parents=True)',
        'Path("website/dist").touch()',
        'import subprocess; subprocess.run(["git", "add", "-f", "website/node_modules"], check=True)',
    ],
)
def test_cleanup_refusal(checkout, unsafe):
    """Reject the entire deletion set on unsafe changes during inspection."""
    outside = checkout.parent / "outside/content/docs"
    outside.mkdir(parents=True)
    (outside / "mine").touch()
    result = run_check(
        checkout,
        f"""
        Path("website/node_modules").mkdir()
        Path("website/node_modules/file").touch()
        {unsafe}
    """,
    )
    assert result.returncode != 0
    assert "Disposable docs check:" in result.stderr
    assert (checkout / "website/node_modules/file").exists()
    assert (outside / "mine").exists()


def test_combined_failure(checkout):
    """Report unsafe cleanup without masking the original failure status."""
    result = run_check(
        checkout,
        """
        Path("website/dist").symlink_to("results")
        raise SystemExit(42)
    """,
    )
    assert result.returncode == 42
    assert "unsafe directory" in result.stderr
    assert (checkout / "website/dist").is_symlink()


def test_interrupt_waits_for_foreground_child(checkout):
    """A shell's slow child must retain the site until it finishes exiting."""
    worker = checkout / "inspect.py"
    worker.write_text(
        textwrap.dedent("""
        import signal
        import time
        from pathlib import Path

        site = Path("website/dist")
        site.mkdir()

        def stop(signum, frame):
            time.sleep(0.75)
            Path("inspection").write_text("present" if site.exists() else "gone")
            site.mkdir(exist_ok=True)
            raise SystemExit(130)

        signal.signal(signal.SIGINT, stop)
        print("ready", flush=True)
        time.sleep(10)
    """)
    )
    with subprocess.Popen(  # noqa: S603
        [
            sys.executable,
            SCRIPT,
            "--",
            shutil.which("bash"),
            "-c",
            '"$@"\nexit $?',
            "check",
            sys.executable,
            worker,
        ],
        cwd=checkout,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as wrapper:
        assert select.select([wrapper.stdout], [], [], 5)[0]
        assert wrapper.stdout.readline().strip() == "ready"
        os.killpg(wrapper.pid, signal.SIGINT)
        _, errors = wrapper.communicate(timeout=15)
    assert (checkout / "inspection").read_text() == "present"
    assert wrapper.returncode == 130, errors
    assert not (checkout / "website/dist").exists()


def test_live_group_prevents_cleanup(checkout, monkeypatch, capsys):
    """Simulate a worker outliving the shell without orphaning a process."""
    monkeypatch.chdir(checkout)
    main = runpy.run_path(str(SCRIPT))["main"]
    command = "from pathlib import Path; Path('website/dist').mkdir()"
    monkeypatch.setattr(
        sys, "argv", [str(SCRIPT), "--", sys.executable, "-c", command]
    )
    with (
        patch("os.killpg", return_value=None) as probe,
        patch("time.monotonic", side_effect=[0, 6]),
    ):
        assert main() == 1
    assert probe.call_args.args[1] == 0
    assert "still active" in capsys.readouterr().err
    assert (checkout / "website/dist").is_dir()

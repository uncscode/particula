"""Check the skills reported by one installed CLI in a disposable project."""

import argparse
import json
import os
import secrets
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "plugins/particula-helper"
PLUGIN_ID = "particula-helper@particula"


def run(*args, **options):
    """Run a CLI command, inheriting stderr so failures appear in CI."""
    return subprocess.run(  # noqa: S603 - explicit CLI arguments
        args,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        timeout=120,
        **options,
    ).stdout


@contextmanager
def server(*args, **options):
    """Close the private host after reading its inventory."""
    with subprocess.Popen(  # noqa: S603 - explicit host CLI
        args,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        **options,
    ) as process:
        try:
            yield process
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()


def request(process, message, matches):
    """Read a matching response while ignoring unrelated host notifications."""
    process.stdin.write(json.dumps(message) + "\n")
    process.stdin.flush()
    for line in process.stdout:
        response = json.loads(line)
        if matches(response):
            return response
    raise RuntimeError("Host closed the protocol stream before responding")


def codex_skills(cwd, env):
    """Ask a fresh app server for enabled skills belonging to this plugin."""
    run("codex", "plugin", "marketplace", "add", ROOT, cwd=cwd, env=env)
    run("codex", "plugin", "add", PLUGIN_ID, cwd=cwd, env=env)
    with server("codex", "app-server", cwd=cwd, env=env) as host:
        request(
            host,
            {
                "id": 1,
                "method": "initialize",
                "params": {
                    "clientInfo": {"name": "particula-ci", "version": "1"}
                },
            },
            lambda response: response.get("id") == 1,
        )
        host.stdin.write('{"method":"initialized"}\n')
        response = request(
            host,
            {
                "id": 2,
                "method": "skills/list",
                "params": {"cwds": [str(cwd)], "forceReload": True},
            },
            lambda response: response.get("id") == 2,
        )
    (inventory,) = response["result"]["data"]
    if inventory["errors"]:
        raise RuntimeError(inventory["errors"])
    return {
        skill["name"].removeprefix("particula-helper:")
        for skill in inventory["skills"]
        if skill.get("pluginId") == PLUGIN_ID and skill["enabled"]
    }


def claude_skills(cwd, env):
    """Read the plugin's namespaced commands from session initialization."""
    run("claude", "plugin", "marketplace", "add", ROOT, cwd=cwd, env=env)
    run("claude", "plugin", "install", PLUGIN_ID, cwd=cwd, env=env)
    with server(
        "claude",
        "-p",
        "--verbose",
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        cwd=cwd,
        env=env,
    ) as host:
        response = request(
            host,
            {
                "type": "control_request",
                "request_id": "discover",
                "request": {"subtype": "initialize"},
            },
            lambda msg: msg.get("type") == "control_response"
            and msg["response"].get("request_id") == "discover",
        )
    commands = response["response"]["response"]["commands"]
    return {
        cmd["name"].removeprefix("particula-helper:")
        for cmd in commands
        if cmd["name"].startswith("particula-helper:")
    }


def muse_skills(cwd, env):
    """Check the marketplace install using Muse Code's plugin-only inventory."""
    run(
        "muse",
        "plugins",
        "marketplace",
        "add",
        "particula",
        ROOT,
        cwd=cwd,
        env=env,
    )
    run("muse", "plugins", "install", PLUGIN_ID, cwd=cwd, env=env)
    inventory = run(
        "muse",
        "skills",
        "list",
        "--source",
        "plugin",
        "--enabled-only",
        "--json",
        cwd=cwd,
        env=env,
    )
    prefix = "plugin:particula-helper:"
    return {
        item["id"].removeprefix(prefix)
        for item in json.loads(inventory)["skills"]
        if item["id"].startswith(prefix)
    }


def opencode_skills(cwd, env, expected):
    """Install the npm package and wait for its async skill registration."""
    dest = cwd.parent / "adapter"
    dest.mkdir()
    (packed,) = json.loads(
        run(
            "npm",
            "pack",
            PLUGIN / "opencode",
            "--json",
            "--ignore-scripts",
            cwd=dest,
            env=env,
        )
    )
    run(
        "npm",
        "install",
        "--ignore-scripts",
        "--no-audit",
        "--no-fund",
        dest / packed["filename"],
        cwd=dest,
        env=env,
    )
    package = dest / "node_modules" / packed["name"]
    (cwd / "opencode.json").write_text(json.dumps({"plugins": [str(package)]}))
    env = {**env, "OPENCODE_SERVER_PASSWORD": secrets.token_urlsafe(32)}
    with server(
        "opencode",
        "serve",
        "--hostname",
        "127.0.0.1",
        "--port",
        "0",
        cwd=cwd,
        env=env,
    ) as host:
        prefix = "server listening on http://127.0.0.1:"
        address = next(
            (
                line.strip().split()[-1]
                for line in host.stdout
                if line.startswith(prefix)
            ),
            None,
        )
        if not address:
            raise RuntimeError("OpenCode exited before opening its local port")
        deadline = time.monotonic() + 45
        while True:
            inventory = json.loads(
                run(
                    "opencode",
                    "api",
                    "--server",
                    address,
                    "skill.list",
                    cwd=cwd,
                    env=env,
                )
            )
            names = {
                item["name"]
                for item in inventory["data"]
                if item.get("path")
                and Path(item["path"]).is_relative_to(
                    package / "payload/skills"
                )
            }
            if expected <= names or time.monotonic() >= deadline:
                return names
            time.sleep(1)


def main():
    """Compare the live inventory with the canonical skill names."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", choices=("codex", "claude", "muse", "opencode"))
    host = parser.parse_args().host
    expected = {
        path.parent.name for path in (PLUGIN / "skills").glob("*/SKILL.md")
    }
    if "particula-setup" not in expected:
        raise RuntimeError("Canonical skill catalog is missing particula-setup")
    with tempfile.TemporaryDirectory(prefix="particula-discovery-") as folder:
        home = Path(folder)
        project = home / "project"
        project.mkdir()
        env = {"PATH": os.environ["PATH"], "HOME": folder, "CI": "true"}
        version = run(host, "--version", cwd=project, env=env).strip()
        print(f"Testing {version}", flush=True)
        summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary:
            with Path(summary).open("a") as stream:
                stream.write(f"Testing **{host}** with `{version}`\n\n")
        if host == "opencode":
            names = opencode_skills(project, env, expected)
        elif host == "codex":
            names = codex_skills(project, env)
        elif host == "muse":
            names = muse_skills(project, env)
        else:
            names = claude_skills(project, env)
        if missing := expected - names:
            raise SystemExit(
                f"{host} did not discover: {', '.join(sorted(missing))}"
            )
        result = f"Discovered all {len(expected)} Particula skills."
        print(result)
        if summary:
            with Path(summary).open("a") as stream:
                stream.write(result + "\n")


if __name__ == "__main__":
    main()

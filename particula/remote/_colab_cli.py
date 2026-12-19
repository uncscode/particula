"""Narrow subprocess boundary for google-colab-cli 0.8.1 command mode."""

import hashlib
import os
import re
import subprocess
import time
from dataclasses import dataclass
from tempfile import TemporaryDirectory

from particula.remote._colab_plan import CLI_VERSION
from particula.remote._records import ComputeError, require

_SESSION = re.compile(
    r"\[([a-zA-Z0-9_.?-]{1,120})\] ([a-zA-Z0-9][a-zA-Z0-9_.-]{0,119})"
    r" \| Hardware: ([A-Z0-9]+) \| Shape: (Standard|High-RAM)"
    r" \| Variant: (DEFAULT|GPU|TPU)"
)
_USAGE = re.compile(
    r"Current balance: (\d{1,12}\.\d\d) compute units\n"
    r"Usage rate: (\d{1,12}\.\d\d)/hr\nActive assignments: (\d{1,6})"
)

# 0.8.1 auto_update.py emits at most one leading unsolicited banner.
# Combined announcements separate the two blocks by two empty lines.
_UPGRADE = (
    r"\[colab\] A new version of Colab CLI is available: "
    r"(?:\d+!)?\d+(?:\.\d+)*(?:\.post\d+)? \(current: 0\.8\.1\)\n"
    r"(?:\[colab\] Run 'colab update' to update\.\n|"
    r"(?:\[colab\] You can run 'colab update --install' "
    r"to upgrade in place\.\n)?"
    r"\[colab\] Run '(?:uv tool install -U|pip install --upgrade) "
    r"google-colab-cli' to update\.\n)"
)
_NOTICES = r"(?:\[colab\] Notice: [^\x00-\x1f\x7f-\x9f]{1,500}\n){1,3}"
_BANNER = re.compile(
    rf"(?:{_UPGRADE}(?:\n\n{_NOTICES})?|{_NOTICES})"
    r'\[colab\] To silence this check, set "enable_update_check": false in '
    r"~/\.config/colab-cli/settings\.json\n\n"
)


def _payload(reply: str) -> str:
    """Remove only the exact leading daily or cached update grammar."""
    match = _BANNER.match(reply)
    return reply[match.end() :] if match else reply


@dataclass
class Colab:
    """Check the active OAuth identity and original endpoint before use."""

    profile: dict
    until: float | None = None

    def call(
        self, *args: str, timeout: float = 30
    ) -> subprocess.CompletedProcess:
        """Keep raw streams transient. Never include them in responses."""
        identity = os.environ.get("PARTICULA_COLAB_SSH_IDENTITY")
        if identity and args[0] == "ssh":
            args = ("ssh", "--identity", identity, *args[1:])
        if self.until is not None:
            timeout = min(timeout, self.until - time.time())
        require(timeout > 0, "Colab time reserve reached", "deadline")
        try:
            return subprocess.run(  # noqa: S603
                ["colab", *args],  # noqa: S607 - operator-selected CLI
                capture_output=True,
                stdin=subprocess.DEVNULL,
                timeout=timeout,
                check=False,
                env={
                    **os.environ,
                    "NO_COLOR": "1",
                    "COLAB_CLI_ASSIGN_RETRIES": "0",
                },
            )
        except FileNotFoundError as error:
            raise ComputeError(
                "missing_cli", "Install google-colab-cli 0.8.1"
            ) from error
        except (OSError, subprocess.TimeoutExpired) as error:
            raise ComputeError(
                "transport", "Colab reply unavailable"
            ) from error

    def checked(self, *args: str, timeout: float = 30) -> str:
        """Reject unsuccessful commands without echoing provider output."""
        result = self.call(*args, timeout=timeout)
        require(
            result.returncode == 0,
            "Colab command failed. Check account and session.",
            "provider",
        )
        try:
            return result.stdout.decode("utf-8").strip()
        except UnicodeDecodeError:
            raise ComputeError(
                "provider", "Invalid Colab response encoding"
            ) from None

    def owner(self) -> None:
        """Fail closed if the CLI cannot establish the approved owner."""
        require(
            self.checked("version") == f"Version: {CLI_VERSION}",
            "Unexpected Colab CLI version",
            "environment",
        )
        identity = self.checked("whoami")
        emails = re.findall(r"^Email: +([^\s@]+@[^\s@]+)$", identity, re.M)
        require(
            identity.startswith("Auth provider: oauth2\n")
            and len(emails) == 1
            and hashlib.sha256(emails[0].lower().encode()).hexdigest()
            == self.profile["owner_sha256"],
            "Verify the original Colab OAuth account",
            "identity",
        )

    def assignments(self) -> list[dict]:
        """List without allocating. Do not delay binding on usage telemetry."""
        self.owner()
        listing = _payload(self.checked("sessions"))
        rows = []
        empty = False
        for line in listing.splitlines():
            if re.fullmatch(
                r"\[colab\] Pruned \d+ stale local session\(s\)\.", line
            ):
                continue
            if line == "[colab] No active sessions found on server.":
                empty = True
                continue
            match = _SESSION.fullmatch(line)
            if match is None:
                raise ComputeError("identity", "Unrecognized Colab session")
            label, endpoint, hardware, shape, variant = match.groups()
            rows.append(
                dict(
                    name=label,
                    endpoint=endpoint,
                    device=hardware,
                    shape=shape,
                    variant=variant,
                )
            )
        require(empty == (not rows), "Incomplete session listing", "identity")
        return rows

    def discover(self) -> tuple[list[dict], dict]:
        """Cross-check listing against the separate assignment count."""
        rows = self.assignments()
        usage = _USAGE.fullmatch(_payload(self.checked("usage")))
        if not usage or int(usage[3]) != len(rows):
            raise ComputeError("identity", "Cannot reconcile Colab assignments")
        return rows, dict(
            active_assignments=len(rows),
            balance=float(usage[1]),
            rate_per_hour=float(usage[2]),
            measured_at=time.time(),
        )

    def stop(self, endpoint: str) -> None:
        """Bypass the CLI's name-first lookup with an empty session cache."""
        with TemporaryDirectory() as scratch:
            self.checked(
                "--config", scratch + "/sessions.json", "stop", "-s", endpoint
            )

    def inspect(self, binding: dict | None, *, spending: bool = True) -> dict:
        """Require exclusive use for account-level rate and balance checks."""
        rows, usage = self.discover()
        if binding is None:
            require(not rows, "Reconcile existing Colab assignments", "busy")
        else:
            require(
                len(rows) == 1
                and all(
                    rows[0][key] == binding[key] for key in ("endpoint", "name")
                ),
                "Original Colab session unavailable",
                "identity",
            )
            require(
                rows[0]["device"] == self.profile["device"]
                and rows[0]["variant"]
                == ("GPU" if self.profile["device"] == "L4" else "DEFAULT")
                and (
                    self.profile["device"] == "L4"
                    or rows[0]["shape"] == "Standard"
                ),
                "Unexpected Colab accelerator",
                "device",
            )
        if spending:
            rate = usage["rate_per_hour"]
            require(
                usage["balance"] >= self.profile["budget_units"]
                and (
                    (binding is None and rate == 0)
                    or (
                        binding is not None
                        and 0 < rate <= self.profile["rate_per_hour"]
                    )
                ),
                "Check paid balance and observed account rate",
                "budget",
            )
        return usage

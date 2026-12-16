"""Command-line adapter for the private Compute client."""

import argparse
import json
import sys
from typing import Never

from particula.remote._plan import AmbiguousStoreError
from particula.remote.client import (
    DEFAULT_ROOT,
    RESERVED,
    SUPPORTED,
    ComputeClient,
    _error,
)


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        raise ValueError(message)


def main() -> int:
    """Print one v1 JSON response and return nonzero on failure."""
    parser = _Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "operation",
        help=", ".join(
            [
                *SUPPORTED,
                *RESERVED,
                "artifacts",
                "serve",
                "drain",
                "resolve",
                "plan-sweep",
                "pilot",
                "extend",
                "sweep",
            ]
        ),
    )
    parser.add_argument(
        "job",
        nargs="?",
        help="Job JSON for planning, submission, pilot or analysis",
    )
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument(
        "--target",
        default="local",
        help="local, worker, ssh, slurm, colab, shared-test (offline double) "
        "or shared-local (isolated CPU)",
    )
    parser.add_argument(
        "--profile", help="Worker, personal SSH, Slurm or Colab profile JSON"
    )
    parser.add_argument(
        "--keep-session",
        action="store_true",
        default=None,
        help="Keep successful owned Colab session until release",
    )
    parser.add_argument(
        "--confirm-gone",
        action="store_true",
        default=None,
        help="Confirm manual inspection of lost allocation",
    )
    parser.add_argument("--json", action="store_true", help="Default output")
    for flag in ("plan-sha256", "submission-id", "run-id", "attempt"):
        parser.add_argument("--" + flag)
    parser.add_argument(
        "--only", action="append", help="One output name, repeat to select more"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=None,
        help="Replace conflicting local downloads",
    )
    parser.add_argument(
        "--selective",
        action="store_true",
        default=None,
        help="Leave products on a retained Colab VM",
    )
    parser.add_argument(
        "--to", help="Absolute mounted storage directory for persist"
    )
    parser.add_argument(
        "--expires-unix", type=int, help="Storage expiry in UTC seconds"
    )
    parser.add_argument(
        "--from-store",
        help="Fetch from this previously verified storage directory",
    )
    parser.add_argument("--job-id", help="Exact Slurm ID or JOB_TASK to cancel")
    parser.add_argument("--reason", help="Audit label for worker resolution")
    parser.add_argument("--sweep-id", help="Saved worker or Slurm ensemble")
    parser.add_argument("--limit", type=int, help="Tail bytes for logs")
    parser.add_argument(
        "--trust-script",
        action="store_true",
        default=None,
        help="Run reviewed code with your account privileges",
    )
    try:
        args = vars(parser.parse_args())
        client = ComputeClient(args.pop("root"))
    except ValueError:
        response = _error("cli", "invalid", "Invalid arguments. See --help.")
    except AmbiguousStoreError as error:
        response = _error("cli", "local_io", str(error))
    except OSError:
        response = _error("cli", "local_io", "Cannot resolve local run store")
    else:
        args.pop("json")
        response = client.request(
            **{k: v for k, v in args.items() if v is not None}
        )
    print(json.dumps(response, allow_nan=False, sort_keys=True))
    return 0 if response["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

"""Shared Python and CLI operations for the private local target."""

from pathlib import Path

from particula.recipes import operation_catalog, simulation_schema
from particula.remote import _local
from particula.remote._plan import (
    BACKENDS,
    check_store,
    pins,
    plan,
    resolve_store,
)
from particula.remote._records import VERSION, ComputeError, read, require

DEFAULT_ROOT = ".artifacts/remote-compute"
SUPPORTED = {
    "capabilities": (),
    "operations": (),
    "plan": ("job",),
    "estimate": ("job",),
    "submit": ("job", "plan_sha256"),
    "lookup": ("submission_id",),
    "runs": (),
    "status": ("run_id", "attempt"),
    "logs": ("run_id", "attempt"),
    "outputs": ("run_id", "attempt"),
    "fetch": ("run_id", "attempt"),
}
RESERVED = (
    "validate",
    "upload",
    "queue",
    "sessions",
    "analyze",
    "cancel",
    "retry",
    "reconcile",
    "persist",
    "release",
)


def _capabilities() -> dict:
    return {
        "target": "local",
        "supported": list(SUPPORTED),
        "unsupported": list(RESERVED),
        "recipe_backends": BACKENDS.copy(),
        "script_backend": "python",
        "script_environment": pins(),
        "explicit_trust_required": True,
        "enforced_limits": ["foreground_walltime_s"],
        "advisory": ["cpus", "memory_mib"],
        "detached": False,
        "isolation": False,
        "recovery": "until removed",
        "storage": "local",
        "network_transfer": False,
    }


def _dispatch(root: Path, operation: str, args: dict) -> dict:
    if operation == "capabilities":
        return _capabilities()
    if operation == "operations":
        return {
            "catalog": operation_catalog(),
            "simulation": simulation_schema(),
        }
    if operation in ("plan", "estimate"):
        path = Path(args["job"])
        return plan(read(path), path.parent / "files", root)
    if operation == "submit":
        return _local.submit(
            root,
            Path(args["job"]),
            args["plan_sha256"],
            args.get("trust_script", False),
        )
    if operation == "lookup":
        return _local.reference(
            _local.lookup(root, _local.run_id(args["submission_id"]))
        )
    if operation == "runs":
        check_store(root)
        return {
            "runs": [
                _local.reference(_local.lookup(root, path.name))
                for path in sorted(root.glob("[0-9a-f]" * 64))
                # A missing reservation must not hide retained attempts.
                if path.is_symlink()
                or path.is_junction()
                or (path / "compute-run.json").exists()
                or (path / "attempts").exists()
            ]
        }
    return _local.inspect_attempt(
        root,
        _local.lookup(root, args["run_id"]),
        args["attempt"],
        operation,
        args.get("limit", 4096),
    )


def _error(operation: str, code: str, message: str) -> dict:
    return {
        "schema_version": VERSION,
        "operation": operation,
        "ok": False,
        "error": {"code": code, "message": message},
    }


class ComputeClient:
    """Plan, submit and inspect local jobs using versioned JSON responses.

    A store belongs to one local OS account and machine. Keep the store
    private and retain it for as long as submission recovery is needed.
    """

    def __init__(self, root: str | Path = DEFAULT_ROOT):
        """Select a run store without creating it.

        Args:
            root: Local store path, resolved relative to the caller.

        Raises:
            OSError: The store path cannot be resolved, for example
                because of a symlink loop.
        """
        self.root = resolve_store(root)

    def request(
        self, operation: str, *, target: str = "local", **options: object
    ) -> dict:
        """Perform one operation synchronously.

        Args:
            operation: See the supported list returned by 'capabilities'.
            target: Only 'local' is supported.
            **options: Pass job (JSON path) for plan, estimate or submit.
                Submit also requires plan_sha256 and, for a reviewed private
                script, trust_script=True. Lookup takes submission_id.
                Status, logs, outputs and fetch take run_id and attempt.
                Logs accepts limit in bytes (1 to 65536, default 4096).

        Returns:
            Version 1 envelope with ok, operation and result or structured
            error. A failed attempt or final status write error includes
            the reserved attempt reference.
            A rejection before reservation creates no attempt.
            Submit reports an error for an unknown attempt. Lookup and
            status remain available to inspect the reservation.
        """
        try:
            require(
                target == "local" and operation in SUPPORTED,
                "Operation or target unavailable",
                "unsupported",
            )
            required = set(SUPPORTED[operation])
            optional = {"submit": {"trust_script"}, "logs": {"limit"}}.get(
                operation, set()
            )
            require(
                required <= options.keys() <= required | optional,
                "Invalid operation arguments",
            )
            result = _dispatch(self.root, operation, options)
            if operation == "submit" and result["error"] is not None:
                message = "Attempt failed. Inspect logs."
                if result["state"] == "unknown":
                    message = "Attempt state unknown. Check status."
                    if result["error"] == "local_io":
                        message = (
                            "Final status could not be saved. State unknown."
                        )
                    elif result["error"] == "identity":
                        message = "Store changed. Restore it to check status."
                return {
                    **_error(operation, result["error"], message),
                    "result": result,
                }
            return {
                "schema_version": VERSION,
                "operation": operation,
                "ok": True,
                "result": result,
            }
        except ComputeError as error:
            return _error(operation, error.code, str(error))
        except OSError:
            return _error(operation, "local_io", "Local file operation failed")
        except (
            ValueError,
            TypeError,
            KeyError,
            RecursionError,
            ArithmeticError,
        ):
            return _error(operation, "invalid", "Invalid local job or record")

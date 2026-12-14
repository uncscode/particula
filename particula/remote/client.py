"""Shared Python and CLI operations for the private local and Colab targets."""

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
from particula.remote._records import (
    VERSION,
    ComputeError,
    read,
    require,
    run_entries,
)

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


def _dispatch(
    root: Path, operation: str, args: dict, alias: str | None
) -> dict:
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
            alias,
        )
    if operation == "lookup":
        return _local.reference(
            _local.lookup(root, _local.run_id(args["submission_id"]), alias)
        )
    if operation == "runs":
        check_store(root)
        try:
            entries = sorted(run_entries(root))
        except FileNotFoundError:
            entries = []
        return {
            "runs": [
                _local.reference(_local.lookup(root, path.name, alias))
                for path in entries
            ]
        }
    return _local.inspect_attempt(
        root,
        _local.lookup(root, args["run_id"], alias),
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


def _colab_response(operation: str, result: dict) -> dict:
    if result.get("status_error") in ("local_io", "identity"):
        return {
            **_error(
                operation,
                result["status_error"],
                "Release intent is unconfirmed. Check the original assignment "
                "and repeat the returned release command before reconciling."
                if result.get("release_intent_unconfirmed")
                else "Local update failed. Reconcile the reserved attempt.",
            ),
            "result": result,
        }
    if operation in ("submit", "reconcile", "release") and result.get(
        "cleanup_error"
    ):
        return {
            **_error(
                operation,
                result["cleanup_error"],
                "Cleanup unconfirmed. Check the account and assignment.",
            ),
            "result": result,
        }
    if result.get("evidence_error") and operation != "release":
        return {
            **_error(
                operation,
                result["evidence_error"],
                "Local evidence unavailable. Inspect cleanup.",
            ),
            "result": result,
        }
    if operation == "submit" and result["error"]:
        return {
            **_error(
                operation,
                result["error"],
                "Inspect status and reconcile cleanup.",
            ),
            "result": result,
        }
    return {
        "schema_version": VERSION,
        "operation": operation,
        "ok": True,
        "result": result,
    }


class ComputeClient:
    """Plan, submit and inspect private jobs using versioned JSON responses.

    A store belongs to one local OS account and machine. Keep the store
    private and retain it for as long as submission recovery is needed.
    """

    def __init__(self, root: str | Path = DEFAULT_ROOT):
        """Select a run store without creating it.

        Args:
            root: Local store path, resolved relative to the caller.

        Raises:
            OSError: The store path cannot be resolved, for example
                because of a symlink loop or an ambiguous Windows store.
        """
        self.root = resolve_store(root)
        self._alias = _local.configured_alias(root, self.root)

    def request(
        self, operation: str, *, target: str = "local", **options: object
    ) -> dict:
        """Perform one operation synchronously.

        Args:
            operation: See the supported list returned by 'capabilities'.
            target: Use 'local' (default) or the opt-in 'colab' target.
            **options: Pass job (JSON path) for plan, estimate or submit.
                Submit also requires plan_sha256 and, for a reviewed private
                script, trust_script=True. Lookup takes submission_id.
                Status, logs, outputs and fetch take run_id and attempt.
                Local logs accept limit in bytes (1 to 65536, default 4096).
                Colab job operations also take a profile path and optional
                keep_session. Validate and sessions contact the provider.
                Reconcile and release take run_id and attempt. Reconcile
                accepts confirm_gone after manual assignment inspection.

        Returns:
            Version 1 envelope with ok, operation and result or structured
            error. A failed attempt or final status write error includes
            the reserved attempt reference.
            A rejection before reservation creates no attempt.
            Submit reports an error for an unknown attempt. Lookup and
            status remain available to inspect the reservation.
        """
        try:
            if target == "colab" and operation != "operations":
                from particula.remote import _colab

                result = _colab.dispatch(
                    self.root, operation, options, [*SUPPORTED, *RESERVED]
                )
                return _colab_response(operation, result)
            require(
                target in ("local", "colab") and operation in SUPPORTED,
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
            result = _dispatch(self.root, operation, options, self._alias)
            if operation == "submit" and result["error"] is not None:
                message = "Attempt failed. Inspect logs."
                if result["state"] == "unknown":
                    message = "Attempt state unknown. Check status."
                    if result["error"] == "local_io":
                        message = "Attempt status unavailable. State unknown."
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

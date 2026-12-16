"""Shared Python and CLI operations for the private Compute targets."""

import sys
from pathlib import Path

from particula.recipes import operation_catalog, simulation_schema
from particula.remote import _analysis, _local, _results
from particula.remote._plan import (
    BACKENDS,
    RECIPE_OPERATION,
    check_store,
    pins,
    plan,
    resolve_store,
)
from particula.remote._records import (
    VERSION,
    AdmissionError,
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
    "analyze": ("job", "run_id", "attempt", "plan_sha256"),
    "persist": ("run_id", "attempt", "to"),
}
RESERVED = (
    "validate",
    "upload",
    "queue",
    "sessions",
    "cancel",
    "retry",
    "reconcile",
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
            "catalog": [
                entry
                for entry in operation_catalog()
                if entry["operation"] == RECIPE_OPERATION
            ],
            "simulation": simulation_schema(RECIPE_OPERATION),
        }
    parent = None
    if "job" in args and ("run_id" in args or "attempt" in args):
        original = _local.lookup(root, args["run_id"], alias)
        parent = _analysis.binding(
            original,
            _local.inspect_attempt(root, original, args["attempt"], "outputs"),
        )
    if operation in ("plan", "estimate"):
        path = Path(args["job"])
        return _analysis.bind(
            plan(read(path), path.parent / "files", root), parent
        )
    if operation in ("submit", "analyze"):
        return _local.submit(
            root,
            Path(args["job"]),
            args["plan_sha256"],
            args.get("trust_script", False),
            alias,
            parent,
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
    return _inspect(root, operation, args, alias)


def _inspect(root: Path, operation: str, args: dict, alias: str | None) -> dict:
    run = _local.lookup(root, args["run_id"], alias)
    if operation in ("outputs", "persist") or (
        operation == "fetch" and args.keys() & _results.OPTIONS["fetch"]
    ):
        stored = "from_store" in args
        manifest = _local.inspect_attempt(
            root,
            run,
            args["attempt"],
            "stored_outputs" if stored else "outputs",
        )
        attempt = root / run["run_id"] / "attempts" / run["attempt"]
        if operation == "outputs":
            return {
                **manifest,
                "locations": _results.locations(
                    attempt, manifest, "local_verified"
                ),
            }
        return _results.transfer(
            attempt,
            manifest,
            "local_unverified" if stored else "local_verified",
            _results.local_source(attempt / "work"),
            args,
        )
    return _local.inspect_attempt(
        root,
        run,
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
    if operation in ("submit", "analyze") and result["error"]:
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


def _slurm_response(operation: str, result: dict) -> dict:
    """Report the requested submission outcome alongside the whole sweep."""
    if operation in ("submit", "analyze") and result.get("status_error"):
        return {
            **_error(
                operation,
                result["status_error"],
                "Status write failed. Save the IDs and reconcile.",
            ),
            "result": result,
        }
    if operation in ("pilot", "extend"):
        cases = result["cases"]
        submitted = cases[:1] if operation == "pilot" else cases[1:]
        code = result.pop("submission_error", None) or next(
            (row["error"] for row in submitted if row.get("error")), None
        )
        if code:
            message = "Inspect sweep and reconcile the reserved attempts."
            if any(row.get("status_error") for row in submitted):
                message = (
                    "Status write failed. Save the original IDs, restore "
                    "access and reconcile the affected attempts."
                )
            elif submitted and all(
                row["state"] == "failed"
                and row.get("started") is False
                and row.get("job_id") is None
                for row in submitted
            ):
                step = "pilot" if operation == "pilot" else "extension"
                message = (
                    f"Inspect sweep. This failed {step} cannot resume. "
                    "Verify the approved inputs and profile. A replacement "
                    "requires a new sweep ID and fresh approval."
                )
                if operation == "extend":
                    message += (
                        " Run and verify a new pilot, then obtain separate "
                        "approval to extend."
                    )
            elif code in ("stale_plan", "invalid", "identity", "conflict"):
                message = (
                    "Inspect sweep. Restore and verify the approved inputs, "
                    "profile and attempt bindings before continuing."
                )
            return {
                **_error(operation, code, message),
                "result": result,
            }
    return _response(operation, result)


def _response(operation: str, result: dict) -> dict:
    if "transfer_error" in result:
        return {
            **_error(
                operation,
                result["transfer_error"],
                "Transfer incomplete. Check locations and retry.",
            ),
            "result": result,
        }
    if operation in ("submit", "analyze") and result.get("error") is not None:
        message = "Attempt failed. Inspect logs."
        if result.get("started") is False:
            message = "SSH attempt refused before execution."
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


def _linux_target(
    root: Path, target: str, operation: str, options: dict
) -> dict:
    if target in ("shared-test", "shared-local"):
        require(sys.platform == "linux", "Requires Linux", "unsupported")
        from particula.remote._admission import client as fixture

        return fixture.dispatch(
            root, operation, options, isolated=target == "shared-local"
        )

    require(sys.platform == "linux", "Worker requires Linux", "unsupported")
    from particula.remote import _worker

    return _worker.dispatch(root, operation, options)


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
            target: Use 'local' (default), 'ssh', 'slurm', 'worker' (Linux) or
                experimental 'colab'. On Linux 'shared-test' exercises
                only the offline restricted-command double. No profile,
                account, script or execution is supported there. The
                separate 'shared-local' target runs installed CPU recipes
                under a qualified Linux enclosure with synthetic identities.
            **options: Pass job (JSON path) for plan, estimate or submit.
                Submit also requires plan_sha256 and, for a reviewed private
                script, trust_script=True. Lookup takes submission_id.
                Status, logs, outputs and fetch take run_id and attempt.
                Local logs accept limit in bytes (1 to 65536, default 4096).
                Plan a child script with the parent run_id and attempt,
                then use analyze with the same options, plan_sha256 and
                trust_script=True. Remote jobs also take a profile path.
                Fetch accepts only (list of names) and overwrite (bool).
                Foreground targets also accept from_store (previously
                verified absolute directory). Worker persist saves a
                verified copy, but worker fetch reads the original
                workspace and does not accept from_store.
                A stored fetch verifies the archived product and writes
                a download without repairing the original work files.
                Persist requires to (a separate, operator-managed directory)
                and accepts only and optional expires_unix (UTC seconds).
                Colab job operations accept selective (bool) and optional
                keep_session. Validate and sessions contact the provider.
                Reconcile and release take run_id and attempt. Reconcile
                accepts confirm_gone after manual assignment inspection.
                Worker operations use a pinned profile. Submit enqueues
                approved work. Run serve in a persistent foreground
                process or drain until idle. Use queue or runs to inspect
                reservations. Cancel, reconcile and resolve (with reason)
                require exact IDs. Retry requires the failed IDs, original
                approval, fresh submission_id and renewed script trust.
                For a worker matrix pass job to plan-sweep, then job and
                plan_sha256 to pilot. Inspect sweep by sweep_id. Extend
                with sweep_id, approved plan_sha256 and the reviewed
                successful pilot attempt.
                Slurm uses an approved profile for all operations except
                discovery. Submit once, then reconcile with run_id and
                attempt. Cancel also requires the exact job_id string
                (including the array index for a task). Slurm accepts
                the same plan-sweep, pilot, sweep and extend arguments
                as the worker. Set max_retries to zero. Extend submits
                one uniform recipe array. Runs lists only reservations
                matching the selected Slurm profile.
                For shared-test pass job to plan and validate. Use job
                and plan_sha256 for upload, then submit or analyze. Pin
                the parent inside an analysis job. Fetch requires only
                (a list of names) and returns synthetic JSON markers.
                Use the same arguments for shared-local. Local drain runs
                queued work. Fetch returns verified base64 products.

        Returns:
            Version 1 envelope with ok, operation and result or structured
            error. A failed attempt or final status write error includes
            the reserved attempt reference.
            A rejection before reservation creates no attempt.
            Foreground submit reports an error for unknown attempts.
            Slurm status write errors preserve the attempt and any known
            scheduler ID. Check status_error and reconcile before proceeding.
            Failed or uncertain Slurm pilot and extend submissions return
            the full case report with their error. Read sweep offline.
            Worker acceptance confirms queue admission only. On a worker
            publication error, result identifies the last confirmed
            reservation. Inspect lookup and sweep before resuming.
            Status remains available to inspect the reservation.
        """
        try:
            if target == "slurm":
                from particula.remote import _slurm

                return _slurm_response(
                    operation, _slurm.dispatch(self.root, operation, options)
                )
            elif target in ("worker", "shared-test", "shared-local"):
                result = _linux_target(self.root, target, operation, options)
            elif target == "colab" and operation != "operations":
                from particula.remote import _colab

                result = _colab.dispatch(
                    self.root, operation, options, [*SUPPORTED, *RESERVED]
                )
                if "transfer_error" not in result:
                    return _colab_response(operation, result)
            elif target == "ssh" and operation != "operations":
                from particula.remote import _ssh

                result = _ssh.dispatch(
                    self.root, operation, options, [*SUPPORTED, *RESERVED]
                )
            else:
                require(
                    target in ("local", "colab", "ssh")
                    and operation in SUPPORTED,
                    "Operation or target unavailable",
                    "unsupported",
                )
                required = set(SUPPORTED[operation])
                optional = {
                    "submit": {"trust_script"},
                    "analyze": {"trust_script"},
                    "logs": {"limit"},
                    "plan": {"run_id", "attempt"},
                    "estimate": {"run_id", "attempt"},
                    **_results.OPTIONS,
                }.get(operation, set())
                require(
                    required <= options.keys() <= required | optional,
                    "Invalid operation arguments",
                )
                result = _dispatch(self.root, operation, options, self._alias)
            return _response(operation, result)
        except AdmissionError as error:
            return {
                **_error(operation, error.code, str(error)),
                "result": error.reference,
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

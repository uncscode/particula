# Run a personal ensemble on one Linux host

Use the optional worker when one workstation or persistent VM should keep
running accepted cases after the submitting terminal closes. It owns one
private queue under `ROOT/worker`. A new client can look up an attempt without
starting another simulation. The example below uses two CPU water cases,
then computes a size histogram beside the first history.

## Choose the host and budget

Install the same Particula build for the client and dispatcher. Use a private
Linux account and a local PID namespace with full visibility of your own
processes in `/proc`. For visible processes with restricted status files,
the kernel must allow session identification with `getsid`. An unidentified
process can block settlement. Use local persistent ext4, ext3, XFS, Btrfs,
F2FS or ZFS storage. Keep the database, WAL, locks, staged inputs and attempts
together. Use one store per resource pool. Network shares, temporary mounts
and container overlays are unsupported. Avoid aliases and nested mounts.
Keep the profile and store private. Do not edit a live store, replace files
or move its root. Keep the original environment through completion.

On an existing personal SSH host, log in with your usual trusted configuration
and run **these same commands on the host**. Transfer only approved inputs
before planning there. Run one `serve` in a persistent terminal or an existing
user service that survives logout. Reconnect to the same account and directory
for lookup. A client disconnect leaves accepted jobs with the dispatcher.
After a dispatcher interruption restart it with the same profile. The separate
[direct SSH command](compute-results.md) remains foreground only.
[Colab](colab-compute.md) has no queue. Never combine schedulers for one job.

VM billing continues independently. Check permission, available disk, external
rates, teardown, total time and transfer limits before starting. Worker plans
have no rate quote and count no external transfers. CPU slots and MiB bound
concurrent reservations. They cannot constrain arbitrary Python memory or
thread use. Set headroom for interpreters, supervisors, archives and copies.
Wall time covers the child process, including interpreter startup, with a
polling delay. Queue wait, staging and verification are extra.

## Bind the profile

Start in a private directory with the base package installed. In Python,
discover the actual host, effective UID and resolved endpoint, check them
against the intended host, then save this profile once. Retain the original
profile across restarts. Changing its pool or identity requires a separate
review and a quiescent transition.

```python
import hashlib
import json
from pathlib import Path
from particula.remote import ComputeClient

root = Path("store").resolve()
client = ComputeClient(root)
identity = client.request("capabilities", target="worker")["result"]["identity"]
print(identity)
profile = Path("worker.json").resolve()
profile.write_text(json.dumps({
    "schema_version": "1", "identity": identity, "cpus": 2,
    "memory_mib": 2048, "walltime_s": 90, "gpus": [],
}))
```

Set ROOT and PROFILE to those absolute paths. Check the installed operations
and capacity. Start the last command only when ready to execute accepted
work. For a finite test, omit `serve` and run `drain` after each admission.

```sh
particula-compute capabilities --target worker --root "$ROOT" --profile "$PROFILE"
particula-compute operations --target worker --root "$ROOT"
particula-compute serve --target worker --root "$ROOT" --profile "$PROFILE"
```

Single jobs use the [local bundle format](local-compute.md). Supply
`--target worker --root "$ROOT" --profile "$PROFILE"` to both `plan` and
`submit`. Use the approved digest with `--plan-sha256`. Both CPU recipes
are supported. Water requires raw counts, particle masses, gas concentration
and air volume. Scripts require explicit review and `--trust-script` at
submission and retry. They run with your account privileges. Use only
cooperative foreground programs that keep descendants in their process group.
Do not daemonize, start another session, change GPU visibility or write outside
the workspace. This worker provides no isolation for untrusted users.

For a reviewed script requesting backend `cuda`, configure full physical
GPU UUIDs such as those reported by the host administrator. Each managed GPU
has one slot. Only that UUID is visible to the fresh child, which verifies
the driver maps it to `cuda:0` before the script runs. Mismatch fails the
attempt. A reservation cannot exclude unmanaged activity. Visibility does
not establish that a script used CUDA correctly. Require separate hardware
and scientific evidence. CPU recipes always use CPU.

## Plan the matrix

Prepare `water.aerosol` using the [closed water example](simulation-recipes.md#check-closed-water-transfer).
The installed two-row matrix varies diffusivity. Allow two cases and one
explicit retry, each using one CPU for up to 30 s. Each history has 560 bytes
of numeric data. The conservative budget includes the largest possible retry
history. Archive metadata, snapshots, logs and analysis jobs need separate
allowances.

```python
from importlib.resources import files

def declare(path, kind):
    data = path.read_bytes()
    return dict(file=path.name, type=kind, bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest())

def worker(action, **options):
    reply = client.request(action, target="worker", profile=profile, **options)
    if not reply["ok"]:
        raise RuntimeError(reply["error"])
    return reply["result"]

bundle = Path("study/files")
bundle.mkdir(parents=True)
matrix = bundle / "sweep.json"
matrix.write_bytes(files("particula.recipes").joinpath("fixtures/sweep.json").read_bytes())
aerosol = bundle / "water.aerosol"
aerosol.write_bytes(Path("water.aerosol").read_bytes())
job = bundle.parent / "ensemble.json"
job.write_text(json.dumps({
    "schema_version": "1", "sweep_id": "water",
    "matrix": declare(matrix, "simulation"), "aerosol": declare(aerosol, "aerosol"),
    "resources": dict(backend="numpy", cpus=1, memory_mib=1024, walltime_s=30),
    "limits": dict(max_cases=2, max_retries=1,
                   max_output_bytes=1680, max_cpu_seconds=90),
}))
preview = worker("plan-sweep", job=job)
print(preview["totals"], preview["cases"], preview["plan_sha256"])
```

Review all fields, especially input hashes, source environment, physical
settings, retry allowance and limits. Save the approved digest, endpoint,
owner, sweep ID, child submission IDs and request digests **before** submission.
The worker preserves the original files by digest, the case assignment in
`worker/sweeps/water/cases.json` and resolved IDs separately in SQLite.

## Qualify one case first

Use the approved digest as PLAN. A successful submit confirms admission.
Look up a lost response using `sweep` or the case submission ID. The return
value includes the exact attempt. If the dispatcher runs continuously, wait
for terminal status instead of invoking a second dispatcher.

```sh
particula-compute pilot study/ensemble.json --target worker --root "$ROOT" --profile "$PROFILE" --plan-sha256 "$PLAN"
particula-compute drain --target worker --root "$ROOT" --profile "$PROFILE"
particula-compute sweep --target worker --root "$ROOT" --profile "$PROFILE" --sweep-id water
```

Check the pilot locally on the worker. The worker verifies the total water
inventory and rejects any populated bin that runs dry before the last
recorded row. Empty bins and terminal depletion are allowed. The recorded
history cannot establish what happened between observations.
Compare independent changes in gas and
liquid mass before interpreting the net transfer. Halve the timestep over the
same 2 ms interval in a separately authorized local reference. The following
bounds apply only to this installed example.

```python
import numpy as np
from particula.execution.analysis_io import load_analysis
from particula.recipes import run_simulation

pilot = worker("sweep", sweep_id="water")["cases"][0]
parent = dict(run_id=pilot["run_id"], attempt=pilot["attempt"])
outputs = worker("outputs", **parent)
assert outputs["receipt"]["checks"]["water_inventory"]
attempt = root / "worker" / parent["run_id"] / "attempts" / parent["attempt"]
a = load_analysis(attempt / "work/history.analysis").arrays
liquid = (a["particle_population"] * a["particle_masses"][..., 0]).sum(axis=2)
vapor = a["gas_concentration"][..., 1] * a["volume"]
np.testing.assert_allclose(liquid - liquid[0], vapor[0] - vapor, rtol=1e-11, atol=0)
fine = json.loads(matrix.read_bytes())["base"]
fine["integration"].update(time_step_s=5e-5, steps=40)
b = run_simulation(json.dumps(fine), aerosol=aerosol, output="fine.analysis").arrays
np.testing.assert_array_equal(a["time"], b["time"][::2])
for field, bound in (("particle_masses", 5e-4), ("gas_concentration", 9e-8)):
    assert np.max(abs(a[field] / b[field][::2] - 1)) < bound
```

If both checks pass and authorization still covers the remaining time and
outputs, use the reviewed pilot attempt as PILOT. Extension reads staged
inputs and admits only outstanding cases. It skips failed, unknown, active
and completed cases. A changed matrix needs a new plan and separate sweep ID.

```sh
particula-compute extend --target worker --root "$ROOT" --profile "$PROFILE" --sweep-id water --attempt "$PILOT" --plan-sha256 "$PLAN"
```

## Rebin and fetch a single product

A follow-up calculation gets its own plan and budget. Use the verified archive hash from
the original pilot. A histogram requires raw particle counts, per-particle
masses, air volume and a zero-based row within the recorded history.
Every bin in the selected row must have positive mass and a representable
positive radius. If the final row is dry, choose an earlier wet row.
Planning and admission check the verified parent without rerunning physics.
The supervisor checks it again before launch and after a successful child
exit. A missing or damaged parent plan, receipt or history at launch fails
with `integrity`. Restore the exact pinned bytes before requesting a retry.
Review the parent IDs, row, edges and follow-up plan before running the calculation.

```python
archive = next(item for item in outputs["files"] if item["path"] == "history.analysis")
histogram = Path("histogram-job.json")
histogram.write_text(json.dumps({
    "schema_version": "1", "kind": "analysis", "submission_id": "water-bins",
    "resources": dict(backend="cpu_native", cpus=1, memory_mib=1024, walltime_s=30),
    "outputs": ["histogram.json"],
    "analysis": dict(schema_version="1", kind="analysis", operation="size.histogram",
                     version="1", parent_sha256=archive["sha256"], time_row=4,
                     radius_edges=[0, 1.5e-6, 5e-6], radius_units="m"),
}))
followup = worker("plan", job=histogram, **parent)
print(followup["parent"], followup["plan_sha256"])
```

After approval, submit the calculation using its digest. This finite example uses
`drain` to finish all eligible queued jobs. If `serve` is already running,
omit the drain call and wait for the calculation to succeed. Retrieve just the histogram and verify the
integral over the covered range. On an SSH host the copy remains there until
you separately transfer and verify that specific file on the workstation.

```python
worker("analyze", job=histogram, **parent, plan_sha256=followup["plan_sha256"])
worker("drain")
ref = worker("lookup", submission_id="water-bins")
key = dict(run_id=ref["run_id"], attempt=ref["attempt"])
receipt = worker("outputs", **key)
worker("fetch", **key, only=["histogram.json"])
product = root / "worker" / ref["run_id"] / "copies" / ref["attempt"] / "histogram.json"
assert hashlib.sha256(product.read_bytes()).hexdigest() == receipt["files"][0]["sha256"]
bins = json.loads(product.read_bytes())
assert sum(bins["number_density_m3"]) == 1e10
```

The four original bins still account for 10¹⁰ particles per m³. With the
optional plot extra, reproduce the integrated concentrations from those
verified bytes. Each step height is the count per air volume in one interval.

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.stairs(bins["number_density_m3"], np.array(bins["radius_edges_m"]) * 1e6)
ax.set(xlabel="Particle radius (µm)", ylabel="Number per interval (m⁻³)")
fig.savefig("water-bins.png")
plt.close(fig)
```

## Recover without repeating cases

Worker `persist --to` saves verified products in a separate absolute
directory on the host. Worker `fetch` reads the original workspace and
does not support `--from-store`. Keep the workspace for later retrieval.

The private run directory is `ROOT/worker/RUN`. Its `compute-run.json`
preserves the approved plan, source fingerprint and original submission.
Each `attempts/ATTEMPT` directory contains its own working copy, logs and
available launch, device, receipt and exit evidence. SQLite is authoritative
for reservations and transitions. Keep the full store through recovery.

If publication fails after admission, the error response includes the last
confirmed reservation in `result`. Work may already be running. Use
`lookup --submission-id ID` with the returned key. For a partial matrix,
use `sweep --sweep-id ID` to recover all cases, restore storage access and
extend only the outstanding cases under the same approval.

Use the same root and profile on every command. `queue` reports waiting
positions and active reservations. The dispatcher selects the earliest job
that fits the free slots, memory and GPU pool. `runs` includes terminal
attempts. Use `lookup --submission-id ID` for the original key or a specific
retry key. Match owner, endpoint and digests against the saved handoff.
Use `--run-id RUN --attempt ATTEMPT` with each operation below.

| Operation | Action |
| --- | --- |
| `status` | Inspect queue, resources, supervisor, observed device, heartbeat and outcome. |
| `logs --limit 4096` | Read a bounded, untrusted tail. Keep it private. |
| `outputs` | Recheck the exact success receipt, scientific checks, manifest and hashes. |
| `cancel` | Remove queued work or persist intent for the running supervisor. A late request keeps its timestamp and preserves a verified success or failure. Confirm terminal status. Files and machine remain. |
| `reconcile` | Match boot, process generation, session and launch identity. Verify exit and receipt. |
| `resolve --reason observed-exit` | Operator only, after investigating unknown work. Finish an interrupted publication or record an audited failure when no exit or publication evidence exists. Both require proof of vacancy. |
| `retry --submission-id NEW --plan-sha256 CASE_PLAN` | Retry only a failed predecessor with unchanged approved inputs and remaining budget. Use the case digest, separate from the matrix digest. |

A busy response can be retried after lookup. A stale heartbeat, lost
supervisor or receipt alone cannot certify success. Unknown work holds its
reservations. Check the returned state before taking further action.

After a successful child exit and scientific checks, the supervisor saves
`success.json` before waiting for a SQLite writer. This immutable record
binds the exit, device and expected receipt hash to the exact attempt and
supervisor generation. The supervisor then records the result in SQLite,
publishes the manifest and receipt, and flushes the receipt directory
before writing `exit.json`. The exit status and hash may appear while the
attempt is still active. Only `succeeded` authorizes retrieval.

If publication stops, restore storage access and use `reconcile` first.
When `exit.json` is missing and the state remains `unknown`, an operator can
use `resolve` with an audit reason. If writer contention prevented the
SQLite update, the worker checks the supervisor record against the
registration, observed device and verified products before restoring the
binding. An existing SQLite binding can also recover an interrupted
publication. Both records must agree when present. The worker flushes the
verified files and directories, records recovery in SQLite and leaves the
missing exit file absent. It never reruns the workload. The attempt stays
quarantined if an older receipt lacks an independent binding or if evidence
is unreadable or contradictory. Restore the original evidence before trying again.
For example, a device observation without a recorded process group contradicts
the launch order and blocks operator resolution. An unregistered claim with
unexpected work or outcome files stays quarantined even after cancellation
or a reboot. Preserve those files for investigation.

A new retry checks the staged files against the approved sizes and hashes
before reserving budget. If an input is missing or damaged, restore the exact
approved bytes first. Repeating an accepted retry key returns the existing
attempt. The worker checks inputs again at launch.

The child waits for its process group ID (`pgid`) to commit before starting
the workload. The supervisor waits briefly for a busy writer at registration
and group recording. It retries only lock acquisition. If the wait expires
before permission to run, the worker can record `never_started` after
confirming vacancy. A cancel request on unknown work remains in the audit
history even when the operator recovers a verified success.

Recovery requires the launch lock and either a new boot or
an empty session with no surviving registered group. A reused group ID or
an unreaped process can delay release. This guarantee requires descendants
to stay in their original group. If a supervisor dies, inspect any surviving
workload with the host operator before resolution. Never signal a PID from
an old handoff. Cancellation requires a live matching supervisor for running
work. Restart the dispatcher after a storage failure and preserve partial
logs and all evidence. Deleting the store also removes duplicate protection.

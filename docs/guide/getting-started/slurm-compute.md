# Submit a private Slurm job and recover its results

Use Compute from a POSIX workstation when an existing cluster already runs
[Slurm](https://slurm.schedmd.com/overview.html). The scheduler allocates
resources and orders jobs. Compute saves the approval and each attempt so
you can close the terminal, reconnect and verify selected products. Leave
the personal worker off this target.

This adapter is experimental. Offline tests use synthetic scheduler replies
and local CPU jobs. A real site, allocation, export and CUDA workload each
need separate qualification. Start with one inexpensive CPU case.

## Agree on a site profile

Ask the operator for a private Linux directory with reliable locking and
atomic renames. Use the same canonical absolute path on the login host and
compute nodes. Resolve symlinks on both before recording the path.
Confirm retention, available space, purge policy, charging and export
permission. Prefer a dedicated workstation store per site and account.
Keep the directory and both profile copies private. This personal account
runs trusted code without a sandbox. Shared access would require an approved
mapping of each user to an execution identity and allocation account.

Use the [SSH transport prerequisites](compute-results.md#use-an-existing-ssh-host)
including verified host keys, a stable login host, approved noninteractive
SSH alias and rsync on both ends. Respect local authentication rules. If
these conditions cannot be met, stop. Install matching Particula source and
the pinned Python environment for isolated `python3 -I` on both node types.
The login environment must provide `sbatch`, `squeue`, `sacct` and `scancel`,
including cluster selection and job accounting. Confirm the installed
version supports `sbatch --export=NIL`, job-name filtering with `-J` on
`squeue`, `sacct` and `scancel`, and one row per task with `--array` on
both query tools. Collapsed task ranges cannot establish identity.

Have the operator prepare a trusted `batch.sh` prologue in the shared
directory. Start with a shebang and end with a newline. It must set up
the approved modules, environment and PATH from a clean
[`--export=NIL` environment](https://slurm.schedmd.com/sbatch.html).
Omit `#SBATCH` lines, workload commands and credentials. Compute appends
the fixed Python launcher and supplies resource options separately.
Review the exact bytes and record their SHA-256.

Save the approved profile as `site.json` beside that prologue and use
an identical workstation copy as `PROFILE`. Replace every illustrative
value below with the operator's settings. The hash of zeros is a placeholder.
Use a separate directory and profile for another partition or device.
Copy the exact site spellings. Slurm lowercases
[ClusterName](https://slurm.schedmd.com/slurm.conf.html) and
[database accounts](https://slurm.schedmd.com/sacctmgr.html).
Compute rejects uppercase characters in either field before transfer.
It preserves the case of the user and partition. Resolve differences
between the profile and scheduler output with the operator.

```json
{
  "schema_version": "1", "site": "example-lab", "alias": "example-login",
  "host": "login-01", "user": "example-user", "uid": 12345,
  "directory": "/project/example/private/compute", "cluster": "example",
  "account": "example-project", "partition": "example-cpu",
  "device": "CPU", "gres": null,
  "cpus": 4, "memory_mib": 8192, "walltime_s": 3600,
  "max_tasks": 16, "accounting_grace_s": 300,
  "versions": {"python": "3.12.12", "particula": "0.5.0",
               "numpy": "2.3.4", "scipy": "1.16.2"},
  "template_sha256": "0000000000000000000000000000000000000000000000000000000000000000"
}
```

The resource fields cap each single-node, single-process job or task.
Use positive integers and at most 1,000 tasks, subject to lower site limits.
Compute adds a single 60 s allowance for startup and finalization combined
to the child's `walltime_s`, then rounds up to whole minutes for
[`sbatch --time`](https://slurm.schedmd.com/sbatch.html). A 60 s child
uses a two-minute allocation. A 61 s child needs three minutes. Review
`startup_finalization_s` and `allocation_minutes` before approval. Both the
workstation and site check the full rounded time against the profile cap.
The child keeps its own timeout. A slow prologue or finalization can still
exhaust the allocation before the receipt is written.

Confirm billing units and memory enforcement with the site. Compute has no
rate information. Verify your account, association, partition, modules and
budget independently before any transfer.

## Submit once

Prepare the [local Brownian bundle](local-compute.md) and retain its local
reference. Set ROOT to a persistent absolute private workstation directory.
Discovery and planning are offline.

```sh
particula-compute capabilities --target slurm
particula-compute operations --target slurm
particula-compute plan case/job.json --target slurm --root "$ROOT" --profile "$PROFILE"
```

Check the input hashes, resolved physics, environment, CPU seconds,
`allocation_minutes`, staged bytes, output allowance and retention. Save the
submission ID, profile, proposed `plan_sha256` as PLAN and scope of approval.
Only with permission for authenticated checks, verify the login host, user,
installed profile, prologue, tools, software and staging space. This cannot
confirm future device availability or authorize a charge.

```sh
particula-compute validate case/job.json --target slurm --root "$ROOT" --profile "$PROFILE"
```

After approval for this transfer, cost, execution and retention, submit
the exact plan once. For a [private Python job](local-compute.md) separately
review code, paths, dependencies and side effects and add `--trust-script`.
Use `analyze` with a verified parent and the same site profile for a
[follow-up calculation](compute-results.md). Plan with both parent IDs first.

```sh
particula-compute submit case/job.json --target slurm --root "$ROOT" --profile "$PROFILE" --plan-sha256 "$PLAN"
```

Save the returned `run_id`, `attempt`, opaque job name and `scheduler_id`
when available. A queue acknowledgement means the scheduler accepted the job.
Keep the entire `ROOT/slurm` tree and the remote directory.

Compute rechecks approval under the store lock before reserving new work,
before staging and again before `sbatch`. On `local_io`, save the full reply
and all returned IDs even on a nonzero exit. Check `status_error` first,
even if the reply says `failed`. Restore access, check `status` for a single
job or `sweep` for an array and reconcile each affected attempt. Keep any
scheduler acknowledgement and reconcile that job even if its local
reservation still says `unknown`.

Compute retries a failed local status write once. If both writes fail
before `sbatch`, a submission window may never have been recorded. Even
after reconciliation, the reservation can remain `unknown`. Stop and ask
the site operator to confirm that the original batch was never submitted
and no job is active before considering a separately approved replacement
with new IDs. Missing scheduler rows alone cannot establish this.

A definite failure before `sbatch` records `started: false` without a job ID.
An allocation that refused the workload can also report `started: false`
with a job ID and possible charges. An absent ID alone cannot rule out
submission. Recover uncertain attempts first. Replaying an existing
submission ID returns the saved attempt without launching again. Only
after confirming failure, correct the cause and obtain fresh approval
for a replacement with new submission or sweep IDs.

## Reconnect after a lost reply

In a fresh terminal, restore the same workstation, OS account, ROOT and
PROFILE. Inspect `lookup` or `runs` offline even if the submitting shell never
printed a response. Match the original submission, profile and digests.
Use the exact RUN and ATTEMPT from the reservation. If several approved
profiles share ROOT, `runs` lists only the selected profile. Use distinct
submission and sweep IDs across that store and keep the original ROOT and
PROFILE together for every subsequent operation.

Profiles for different Particula builds can share that store. After an
upgrade, supply the original profile to inspect an older run with `runs`,
`lookup`, `status`, `outputs`, `logs` or `sweep`. These reads use local
records and still check the saved bindings before filtering by profile.
A damaged reservation can block listing. Restore the original records
before retrying. Planning, submission, reconciliation, cancellation and
transfers require the profile's exact Particula version.

```sh
particula-compute lookup --target slurm --root "$ROOT" --profile "$PROFILE" --submission-id brownian-001
particula-compute status --target slurm --root "$ROOT" --profile "$PROFILE" --run-id "$RUN" --attempt "$ATTEMPT"
```

With permission to contact the site, refresh one attempt. Space checks
according to the site's polling policy. A disconnected client never needs
to repeat submission.

```sh
particula-compute reconcile --target slurm --root "$ROOT" --profile "$PROFILE" --run-id "$RUN" --attempt "$ATTEMPT"
```

Compute records the submission window on the login host before calling
`sbatch`. It checks [squeue](https://slurm.schedmd.com/squeue.html) then
[sacct](https://slurm.schedmd.com/sacct.html) against that window, cluster,
user, account, partition, unique name, original ID when known and task index.
Keep the login and controller clocks synchronized. A saved acknowledgement
can recover the original job or task ID even if a query fails. The outcome
remains unknown. If a different ID appears, retain the original and ask
the operator to investigate before taking further action. Missing rows can
reflect accounting lag. Even after `sacct` reports completion, `squeue`
may still show active work or be temporarily unavailable. During
`accounting_pending`, wait and reconcile again. The grace period starts
with the first observation of an unknown outcome and resets when Compute
observes a known state. Queue lag or an outage after final accounting
uses the same window. After it expires, ask the operator to investigate
any unresolved discrepancy.
Escalate ambiguous matches immediately. Keep the outcome unknown.
Never resubmit or cancel by name. A scheduler failure or cancellation can
leave partial files and charges.

Require `succeeded` and inspect the verified inventory before using results.
Even a `COMPLETED` row alone cannot establish success. Check execution
node, CPU and memory capacity, environment, observed device, completion,
manifest, receipt, hashes and numerical agreement with the local reference.
For this example, retrieve just the summary. Treat logs as untrusted data.

Check the [Slurm batch environment](https://slurm.schedmd.com/sbatch.html)
in `execution.slurm`. The site prologue must preserve these integer fields.

| Evidence | What Compute checks |
| --- | --- |
| Allocated resources | `SLURM_JOB_NUM_NODES` is one and `SLURM_CPUS_ON_NODE` covers the requested CPUs. A whole-node allocation can report more CPUs. |
| Requested resources | `SLURM_NTASKS` is one. `SLURM_CPUS_PER_TASK` and `SLURM_MEM_PER_NODE` match the approved CPUs and memory in MiB. |
| Host observations | `execution.observed.cpus` counts CPUs in the process affinity mask. `execution.observed.memory_mib` comes from Linux `MemAvailable` on the host. Both must cover the plan. |

Compute checks these values before starting the workload and when verifying
completion. Missing or contradictory scheduler fields can cause a pre-start
refusal even on a large host. The memory request and host observations do
not establish a memory grant, cgroup enforcement or actual usage. Confirm
limits and charging with the operator.

If the last status write was interrupted, offline `status` can verify a
complete local set of pinned accounting, allocation and worker records.
`reconcile` saves that result without polling again. If local records are
temporarily unreadable, keep the outcome unknown. A `local_io` error or
detail indicates a local access problem. Restore access and check `status`
again. Missing history and inaccessible site records alone leave the
original accounting evidence intact.

If a task directory was purged, `reconcile` still checks the scheduler
when the batch and submission window can be verified. A fresh failure
can rule out a cached success. Compute checks the task request and
compares each readable record with its saved hash even when another file
is missing. Compute saves the allocation and start hashes only after
verifying the worker outcome. On the first reply and when reopening a run,
Compute checks that `start.json` and `completion.json` give the same start
time and numeric type. It also checks any saved start hash. Pre-release v1
attempts may lack a separate start hash. Compute can add it after verifying
a full reply with a versioned start record. Even when a receipt is missing,
Compute checks the start against the task, the readable request and any readable
completion. A malformed or conflicting start blocks reuse. A missing or
temporarily unreadable file alone does not.

If a successful attempt loses its inventory hash, restore the attempt's
original `status.json` containing `manifest_sha256` from a trusted backup.
A fresh inventory cannot replace that hash, even with a matching receipt.

A changed pinned record, ambiguous match or conflicting job ID blocks reuse.
Only a complete verified reply with matching accounting can repair a
disputed result.
Cancellation still requires the original task directory and verified request.

A scheduler failure can precede any worker outcome. An inventory or
receipt without a completion record indicates incomplete publication.
Even with final accounting such as `TIMEOUT`, the worker outcome stays
`unknown` and products remain unavailable. Keep the original IDs.
If the original records exist, restore access and reconcile again.
If the worker never wrote a completion, stop and ask the site operator
to confirm final failure and that no work is active. Only then consider
a replacement with separate approval and new IDs. Never reconstruct
evidence or resubmit while the outcome is uncertain.

A child can write an inventory and receipt before final verification
fails. If the verified worker completion records a nonzero exit and
accounting confirms failure, report that failure. Exit 74 can indicate
a verification failure. Check the logs if available before attributing
the cause.
The preliminary receipt cannot authorize access to the products.
A successful worker exit and failed accounting still disagree even
with a full receipt.

```sh
particula-compute outputs --target slurm --root "$ROOT" --profile "$PROFILE" --run-id "$RUN" --attempt "$ATTEMPT"
particula-compute fetch --target slurm --root "$ROOT" --profile "$PROFILE" --run-id "$RUN" --attempt "$ATTEMPT" --only summary.json
```

Recheck `outputs.locations` under `ROOT/slurm/RUN`. A failed transfer
can be retried with the same IDs. See [verified storage](compute-results.md#optional-storage)
for `persist` and recovery from a copy. The site operator owns cleanup.

Only after separate approval to cancel that active attempt, pass its
`scheduler_id` as JOB. Compute rechecks identity immediately before
[scancel](https://slurm.schedmd.com/scancel.html). Reconcile afterward to
establish what actually finished. A matching job can finish before the
cancellation check. Compute reports `unavailable` for a confirmed terminal
state or `unknown` while accounting is inconclusive. Neither response
confirms a cancellation. A recorded completion also blocks cancellation
with `unavailable` while a local record needs repair. A wrong ID still
fails the identity check. No `scancel` is sent in these cases.

```sh
particula-compute cancel --target slurm --root "$ROOT" --profile "$PROFILE" --run-id "$RUN" --attempt "$ATTEMPT" --job-id "$JOB"
```

## Extend a checked pilot

Run `import hashlib, json` and `from pathlib import Path` before preparing
the [two-case water matrix](worker-compute.md#plan-the-matrix). Skip the
worker profile setup, the `worker` function and worker commands. Use the
matrix example through writing `study/ensemble.json`, keeping `matrix` and
`aerosol` for the comparison below.
Use `max_retries=0` and `max_cpu_seconds=240` for the two 30 s, single-CPU
cases. Each needs two scheduler minutes including the 60 s allowance and
rounding. Check `allocation_minutes_per_case` and `allocation_cpu_seconds`
for the pilot and remaining cases together. Compute rejects an insufficient
budget and positive retry counts. Budget separately for archive overhead.
Review the cases, seeds and totals and retain the sweep digest.

```sh
particula-compute plan-sweep study/ensemble.json --target slurm --root "$ROOT" --profile "$PROFILE"
```

With approval, submit only the first case. Recover its IDs through `sweep`
and reconcile it like a single job.

```sh
particula-compute pilot study/ensemble.json --target slurm --root "$ROOT" --profile "$PROFILE" --plan-sha256 "$SWEEP_PLAN"
particula-compute sweep --target slurm --root "$ROOT" --profile "$PROFILE" --sweep-id water
```

Set RUN and ATTEMPT from the pilot row. Require verified success and inspect
the inventory. With approval to export the pilot history, fetch just that
file and check the updated locations.

```sh
particula-compute fetch --target slurm --root "$ROOT" --profile "$PROFILE" --run-id "$RUN" --attempt "$ATTEMPT" --only history.analysis
particula-compute outputs --target slurm --root "$ROOT" --profile "$PROFILE" --run-id "$RUN" --attempt "$ATTEMPT"
```

Find `history.analysis` in `result.locations`. Its verified `downloaded`
path is relative to `ROOT/slurm/RUN`. Stop if it is missing or unverified.
Run the imports for `numpy as np`, `load_analysis` and `run_simulation` in
the [water inventory and timestep comparison](worker-compute.md#qualify-one-case-first).
Skip its worker lookup and worker path. Set `history` to the verified
downloaded file and use `a = load_analysis(history).arrays`. Continue at
the line that computes `liquid`.
Compare liquid gain to vapor loss. With approval for a local CPU reference,
run the same initial aerosol and base case for 40 steps of 50 µs. Match
every second reference time to the 20 pilot steps over 2 ms. Check particle
masses and gas concentrations against the example bounds. Investigate
disagreement before proceeding.

With separate approval for the remaining cases, pass the successful pilot
attempt as PILOT. Compute rechecks the saved case mapping and inputs for
both submissions. Extension also verifies the exact successful pilot under
the store lock before reserving tasks, before staging and immediately before
submitting the [job array](https://slurm.schedmd.com/job_array.html).
If the pilot receipt becomes unreadable after reservations are made, the
report retains the pilot IDs and marks the pilot unknown. Restore and
verify the evidence before proceeding.

```sh
particula-compute extend --target slurm --root "$ROOT" --profile "$PROFILE" --sweep-id water --attempt "$PILOT" --plan-sha256 "$SWEEP_PLAN"
```

The pilot has a null task ID. Remaining cases use explicit indices starting
at zero. Use `sweep` to map each case to its own run, attempt and task.
Reconcile and verify each independently. For cancellation JOB must include
the index, for example `410_0`. Report partial results and unknown cases.
There are no automatic retries.

A failed or uncertain `pilot` or `extend` submission returns `ok=false`
and a nonzero CLI exit code. Save the full case report in `result`, including
reserved IDs. A stale approval rejected before reservation has no report.
If approval checks fail after reservation, retain the original IDs and
inspect `sweep` offline. For `stale_plan`, `invalid`, `identity` or `conflict`,
restore and verify the approved inputs, profile and attempt bindings.
A local write failure on one task can leave other tasks recorded as queued.
Save the returned IDs even if the affected status file cannot be read.
Check each task's `status_error` and reconcile each affected ID separately.
Cases awaiting extension are `outstanding`. Reading `sweep` reports all
cases without submitting work.

Check for `status_error` before considering a replacement. Save the full
original reply and IDs, restore access and reconcile the affected attempts.
If both status writes fail before submission, no submission window may
exist. The saved `sweep` can still show `unknown` after reconciliation.
If unresolved, stop and ask the operator to verify that the original
batch was never submitted and no job is active. Missing rows alone cannot
establish this. Only after confirmation may you consider a separately
approved replacement with new IDs.

A pilot saved as `failed` with `started: false` and no job ID is terminal.
An extension is also terminal if it has at least one array task and
**every** task after the pilot meets all three conditions. This can happen
if staging fails or the profile changes after staging begins and before
`sbatch`. Replaying the command returns the same failed attempts even
after you fix the cause.
To replace the sweep, obtain fresh approval for a new sweep ID, run and
verify a new pilot, then request approval to extend it.

Keep the original IDs for interrupted, mixed or uncertain work. A missing
job ID alone cannot rule out submission. If any task has a scheduler ID,
preserve it and reconcile that attempt before considering further work.

If local array reservation was interrupted **before staging**, inspect
`sweep` first. These reservations may still be resumable, including when
a profile change interrupted them. After restoring the approved bytes and
confirming permission, repeat the identical `extend` only to finish local
reservations. Compute requires the saved batch,
pilot and attempt bindings and proof that staging has never begun. Once
remote contact is possible, `extend` cannot stage or submit that array again.
Keep the store intact and refer unresolved cases to the site operator.

## Qualify ARM Cumulus separately

Follow [ARM account instructions](https://docs.arm-hpc.ornl.gov/introduction/index.html#applying-for-an-account)
to join an approved project or request a new allocation. Complete the OLCF
account step after approval. Document datastreams, dates, expected bytes,
CPU preprocessing, GPU work and proposed exports. Confirm staging, access
and project limits with the operator. The [Cumulus guide](https://docs.arm-hpc.ornl.gov/systems/cumulus_2.html)
lists one A100 node and two H200 nodes. Its `gpu` queue lists a maximum of
one node per job. Neither table establishes availability or project access.
Discover authorized partitions, GPU types and compatible modules on site.
Use login nodes for staging and submission, `salloc` for interactive compute
and batch allocations for processing. Keep raw data on site by default.

Start with the [SGP APS file for 2024-07-01](../data-model/arm-aerosol.md#read-a-size-distribution).
Stage the approved original NetCDF once. Use matching data dependencies
in both environments. On a compute node and on an independently authorized
local copy, run the following as `aps_check.py` with the absolute file path
and previously verified SHA-256 as its two arguments. A trusted script job
can bind those arguments in its plan. Declare only `aps-summary.json` as
output. Compute does not stage or authorize that external NetCDF path.

```python
import hashlib
import json
import sys
from pathlib import Path
from particula.instruments import read_arm_aerosol

def checksum(values):
    data = json.dumps(values, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()

aps = read_arm_aerosol(sys.argv[1], stream="aosaps.b1")
if aps.manifest["source_sha256"] != sys.argv[2]:
    raise ValueError("Unexpected source bytes")
frame = aps.frame
grid, = aps.grids.values()
times = frame["time_utc"].dt.epoch("us").to_list()
bins = aps.bin_number_concentration().collect()["bin_number_concentration"]
integral = aps.integrated_number().collect()["integrated_number"]
total = frame["total_N_conc"]
summary = {
    "source_sha256": sys.argv[2], "basis": grid["axes"][0]["basis"],
    "bounds_m": grid["bounds_m"], "scans": len(times),
    "utc_us": [min(times), max(times)], "times_sha256": checksum(times),
    "qc_sha256": checksum([frame[k].to_list() for k in
                          ("qc_dN_dlogDp", "qc_total_N_conc")]),
    "bins_m3_sha256": checksum(bins.to_list()),
    "integrals_m3_sha256": checksum(integral.to_list()),
    "totals_m3_sha256": checksum(total.to_list()),
    "complete_scans": len(times) - integral.null_count(),
    "valid_total_scans": len(times) - total.null_count(),
    "mean_bin_integral_m3": integral.mean(), "mean_total_m3": total.mean(),
}
Path("aps-summary.json").write_text(json.dumps(summary, allow_nan=False))
```

Compare file and timestamp hashes, UTC coverage, QC flags, null-preserving
bin values, aerodynamic diameter bounds in metres and concentrations in
m⁻³. The hashes are strict reproducibility checks. Investigate differences
on site, including software versions and floating-point rounding. Compute
each mean on its own valid scans. Compare `valid_total_scans` for the
measured total and `complete_scans` for the integral. The two counts can
differ after QC. The reported total and the complete-bin integral differ
in the original example. Keep them separate.

With export permission, fetch the small summary by rsync through Compute
and verify its hash. Use an independently approved Globus transfer and
verify checksums for large selections. Record the reconnect test, CPU
comparison and export as separate results. Before a CUDA study, justify the
conversion from aerodynamic diameter to model size and the represented air
volume. Recipes here require CPU. For a separately trusted GPU script set
`device` to the exact NVIDIA name reported by Warp and `gres` to the site's
typed single-GPU request such as `gpu:example:1`. The allocation must expose
exactly one matching CUDA device. Require explicit CUDA selection,
synchronization and a numerical reference in the script. Device visibility
alone cannot establish a CUDA result.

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

Ask the operator for a private Linux directory shared at the same absolute
path by login and compute nodes, with reliable file locking and atomic
renames. Confirm retention, available space, purge policy, charging and
export permission. Prefer a dedicated workstation store per site and account.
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
Slurm rounds wall time up to minutes. Allow for startup and finalization in
the allocation. The child has a separate timeout in seconds. Confirm actual
billing units and memory enforcement with the site. Rates are unknown to
Compute. Verify your account, association, partition, modules and budget
independently before any transfer.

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
[child script](compute-results.md). Plan with both parent IDs first.

```sh
particula-compute submit case/job.json --target slurm --root "$ROOT" --profile "$PROFILE" --plan-sha256 "$PLAN"
```

Save the returned `run_id`, `attempt`, opaque job name and `scheduler_id`
when available. A queue acknowledgement means the scheduler accepted the job.
Keep the entire `ROOT/slurm` tree and the remote directory.

## Reconnect after a lost reply

In a fresh terminal, restore the same workstation, OS account, ROOT and
PROFILE. Inspect `lookup` or `runs` offline even if the submitting shell never
printed a response. Match the original submission, profile and digests.
Use the exact RUN and ATTEMPT from the reservation. If several approved
profiles share ROOT, `runs` lists only the selected profile. Use distinct
submission and sweep IDs across that store and keep the original ROOT and
PROFILE together for every subsequent operation.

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
reflect accounting lag. During `accounting_pending`, wait and reconcile again.
After the configured grace period or on ambiguity, keep the outcome unknown
and involve the operator. Never resubmit or cancel by name. A scheduler
failure or cancellation can leave partial files and charges.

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
temporarily unreadable, keep the outcome unknown. Empty scheduler history
leaves the original accounting evidence intact. Restore read access and
check `status` again. Partial or conflicting evidence cannot establish
success. With site access, `reconcile` can recover missing records from a
matching terminal reply.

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
establish what actually finished.

```sh
particula-compute cancel --target slurm --root "$ROOT" --profile "$PROFILE" --run-id "$RUN" --attempt "$ATTEMPT" --job-id "$JOB"
```

## Extend a checked pilot

Prepare the [two-case water matrix](worker-compute.md#plan-the-matrix)
through writing `study/ensemble.json`. Skip worker setup and worker commands.
Use `max_retries=0` and `max_cpu_seconds=120` for the two 30 s, single-CPU
cases, allowing one scheduler minute each. Positive retry budgets are
unsupported on Slurm. Budget separately for archive overhead. Review all
cases, seeds and totals and retain the sweep digest.

```sh
particula-compute plan-sweep study/ensemble.json --target slurm --root "$ROOT" --profile "$PROFILE"
```

With approval, submit only the first case. Recover its IDs through `sweep`
and reconcile it like a single job.

```sh
particula-compute pilot study/ensemble.json --target slurm --root "$ROOT" --profile "$PROFILE" --plan-sha256 "$SWEEP_PLAN"
particula-compute sweep --target slurm --root "$ROOT" --profile "$PROFILE" --sweep-id water
```

Verify the pilot's water inventory and timestep sensitivity against the
[standalone calculation](simulation-recipes.md#check-closed-water-transfer).
With separate approval for the remaining cases, pass the successful pilot
attempt as PILOT. Compute rechecks the saved inputs and submits a uniform
[job array](https://slurm.schedmd.com/job_array.html) for the remainder.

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
investigate any changed inputs or profile. Cases awaiting extension are
`outstanding`. Reading `sweep` reports all cases without submitting work.

If local reservation was interrupted, inspect `sweep` first. After restoring
the approved bytes and confirming permission, repeat the identical `extend`
only to finish local reservations. Compute requires the saved batch,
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

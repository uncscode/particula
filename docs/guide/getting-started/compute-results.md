# Analyze a saved run and fetch selected files

A **follow-up calculation** reads a verified simulation result without
running the solver again. Run the [local Brownian example](local-compute.md)
once. Then combine its 150 final size bins into 15 and 30 groups. Both
groupings should give the same total particle number density in m⁻³. Each calculation has its own workspace, plan,
submission ID and receipt.

Use a private account and review every script. The same workflow is
available experimentally on an [existing SSH host](#use-an-existing-ssh-host)
or a [retained Colab session](#use-a-retained-colab-session). Only synthetic
provider tests cover these operations. Neither target offers a queue,
detached execution, cancellation or isolation from other account files.
For supervised jobs on an existing persistent machine, sign in to the host
and use its [personal worker](worker-compute.md) directly.

## Prepare two analysis jobs

Keep the imports, `declare` helper and client from Local Compute. Start with
the successful parent from that guide. For remote execution use the target
profile's `versions` instead of the local pins. Keep the script separate
from the simulation bundle. It reads the final row of the first box and
divides the grouped particle counts by that box's represented air volume.

```python
pins = client.request("capabilities")["result"]["script_environment"]
source = """import json
import sys
from pathlib import Path
from particula.execution.analysis_io import load_analysis

data = load_analysis(Path("../parent/history.analysis")).arrays
groups = int(sys.argv[1])
counts = data["particle_population"][-1, 0]
density = counts.reshape(groups, -1).sum(axis=1) / data["volume"][-1, 0]
Path("groups.json").write_text(json.dumps({"number_m3": density.tolist()}))
Path("total.txt").write_text(str(density.sum()))
"""
for groups in (15, 30):
    folder = Path(f"groups-{groups}")
    (folder / "files").mkdir(parents=True)
    entry = folder / "files" / "group.py"
    entry.write_text(source, encoding="utf-8")
    analysis = {
        "schema_version": "1", "kind": "script",
        "submission_id": folder.name, "entry_point": declare(entry, "python"),
        "inputs": {}, "arguments": [str(groups)], "environment": pins,
        "outputs": ["groups.json", "total.txt"],
        "resources": {
            "backend": "python", "cpus": 1, "memory_mib": 1024, "walltime_s": 60,
        },
    }
    (folder / "job.json").write_text(json.dumps(analysis), encoding="utf-8")
```

Use the exact parent `run_id` and `attempt` from lookup in both plans.
Review each plan independently, including the script and argument, wall
time in seconds, parent hashes and snapshot size. Only the reviewed
plan digest authorizes that follow-up calculation.

```sh
particula-compute lookup --submission-id brownian-001
particula-compute plan groups-15/job.json --run-id "$RUN" --attempt "$ID"
particula-compute analyze groups-15/job.json --run-id "$RUN" --attempt "$ID" \
  --trust-script --plan-sha256 "$PLAN_15"
particula-compute plan groups-30/job.json --run-id "$RUN" --attempt "$ID"
particula-compute analyze groups-30/job.json --run-id "$RUN" --attempt "$ID" \
  --trust-script --plan-sha256 "$PLAN_30"
```

Wait for each job to succeed. Each calculation reads copies of all
declared parent outputs in `../parent` and writes only its own declared
outputs in the working directory. Leave enough room for each snapshot.
The supervisor checks the parent reservation, original files, manifest,
receipt and snapshot before and after execution. A detected change fails
the analysis. Compute does not repair the parent. A trusted script has
account privileges and can still cause damage. Keep independent backups.
Changing physics or initial conditions requires a new simulation.
A follow-up calculation never submits the original simulation or restores a checkpoint.

SSH and Colab workers record a SHA-256 digest of the resolved reservation
in the completion record. Each remote follow-up plan pins this digest alongside
the workstation approval. You can still inspect and retrieve earlier results
whose completion records lack the digest. They cannot authorize a new remote
analysis because the worker cannot verify the original reservation.

## Fetch and compare

Use the follow-up calculation IDs to retrieve the two distributions.
Check that each coarse group contains the sum of its two fine groups.

```python
import numpy as np

densities = []
for groups in (15, 30):
    ref = client.request("lookup", submission_id=f"groups-{groups}")["result"]
    ids = {key: ref[key] for key in ("run_id", "attempt")}
    reply = client.request("fetch", **ids, only=["groups.json"])
    assert reply["ok"], reply
    folder = client.root / ids["run_id"] / "copies" / ids["attempt"]
    densities.append(np.array(json.loads((folder / "groups.json").read_bytes())["number_m3"]))
np.testing.assert_allclose(densities[0], densities[1].reshape(15, 2).sum(1))
print([float(values.sum()) for values in densities])
```

In the base-wheel example, both sums were approximately
9.9992831 × 10⁹ m⁻³ after 10 s. The comparison checks conservation during
regrouping. The [recipe checks](simulation-recipes.md#how-accurate-is-this-case)
cover the solver itself.

The local store defaults to `.artifacts/remote-compute`. For remote runs
add the target name (`ssh` or `colab`) below that root before the run ID.
Pass `target=` on every Python request and `profile=` for remote plans,
validation, submission and analysis. In the CLI, repeat `--only` to select
several declared filenames. Omitting it requests all products. The original
local full fetch still returns the v1 copy record. Set FOLLOWUP and FOLLOWUP_ID
to the calculation’s own `run_id` and `attempt`.

```sh
particula-compute outputs --run-id "$FOLLOWUP" --attempt "$FOLLOWUP_ID"
particula-compute fetch --run-id "$FOLLOWUP" --attempt "$FOLLOWUP_ID" --only groups.json
```

In the `outputs` response, read `result.locations` for each filename and SHA-256.

- `source` records a verified local source, a verified local Colab export,
  or the remote host at completion. Remote completion is historical evidence.
  Offline inspection cannot guarantee current availability. A released VM
  can lose every unexported file.
- `downloaded` gives the current verified path under the run, or null.
  Compute skips matching files and checks size and SHA-256 before atomic
  publication. If publication stops, retry the same fetch or persist
  operation. Compute checks the recorded staging file and reuses verified
  bytes. A later full local fetch fills in missing files. Unexpected entries
  in the copy directory fail verification. Unrelated links block replacement.
  A damaged or conflicting download needs inspection. Use
  `--overwrite` only to replace the selected conflicting regular file.
- `durable` records the last verified copy in an explicitly selected store
  and any expiry. The operator supplies retention. Only a new read confirms
  continued access. A transfer error reports completed files and locations.
  Correct access, capacity or source problems and repeat the transfer.
  Fetch never deletes results or starts another computation.

### Optional storage

Choose a separate, existing, private directory on storage the workstation
can still read after shutdown. Use an absolute canonical path on a filesystem
with hard links and atomic rename. Approve each transfer separately. The
following commands copy one product through the workstation to
`$STORE/$FOLLOWUP/$FOLLOWUP_ID/` and retrieve it later with the same run store.
Add the original `--target` for remote results. An optional
`--expires-unix` on persist declares the last usable UTC epoch time in
seconds. It does not delete the file.

```sh
particula-compute persist --run-id "$FOLLOWUP" --attempt "$FOLLOWUP_ID" \
  --only total.txt --to "$STORE"
particula-compute fetch --run-id "$FOLLOWUP" --attempt "$FOLLOWUP_ID" \
  --only total.txt --from-store "$STORE"
```

Use `--from-store` to recover selected downloads even if the original work
files were lost or damaged. Keep the run records, inventory, receipt and
storage records. Compute checks those records and verifies the selected
bytes against the recorded sizes and hashes. For local runs and full Colab
exports, this fetch reports `source` as `local_unverified` or
`local_export_unverified` because it skips the work files. It writes to
`copies/<attempt>` and leaves the original workspace unchanged. Ordinary
fetch, status, outputs and follow-up calculations still require valid originals.

This path uses the workstation filesystem. It has no Drive API integration,
credential management or remote-to-Drive export. A mounted folder alone
cannot qualify post-release Drive retrieval.

## Use an existing SSH host

Use a dedicated private Linux working directory and an operator-configured
SSH alias with a verified host key, noninteractive access and a stable
account. Install rsync at both ends and the same Particula code in the
remote `python3` environment accessible to noninteractive SSH with `-I`.
Use a POSIX workstation. No provisioning, shutdown or provider API calls
are included. **The operator remains responsible for continuing VM and
storage charges, even after errors or a lost connection.**

Prepare `host.json` offline. Replace all example values with the approved
alias, remote hostname from Python's `platform.node()`, effective numeric
UID, existing absolute directory and installed version pins. Use simple
path components without spaces. Do not include passwords, keys or shell
commands. Use a separate store and remote directory for each host/account.

```json
{
  "schema_version": "1", "alias": "study-host", "host": "worker-01",
  "uid": 1000, "directory": "/home/research/particula", "device": "CPU",
  "versions": {
    "python": "3.12.12", "particula": "0.5.0",
    "numpy": "2.3.5", "scipy": "1.16.2"
  }
}
```

Review `plan` offline. With permission, `validate` checks the host, account,
installed code, pins, capacity and requested device. Budget separately for
outputs. CPU count and memory are admission checks. Wall time applies to the
foreground workload. Before submitting, verify the allowed cost, time,
files and retention. The CLI invokes a fixed installed worker with JSON on
stdin. Rsync transfers only declared inputs and requested products.

```sh
particula-compute plan case/job.json --target ssh --profile host.json
particula-compute validate case/job.json --target ssh --profile host.json
particula-compute submit case/job.json --target ssh --profile host.json \
  --plan-sha256 "$APPROVED_PLAN"
particula-compute lookup --target ssh --submission-id brownian-001
particula-compute status --target ssh --run-id "$RUN" --attempt "$ID"
particula-compute logs --target ssh --run-id "$RUN" --attempt "$ID"
```

Use the follow-up commands above with `--target ssh --profile host.json`.
Validation and preparation check space for the input bundle and any
parent snapshot. After upload, launch checks space for the snapshot alone.
A verified refusal before execution returns `failed`, `started: false` and
a reason such as `capacity` or `input_changed`. Repeating the submission
returns the recorded attempt without launching it again.

After an interruption, `status` and `outputs` check cached worker records
without contacting the host or changing the store. A verified success
shows which files existed on the host at completion. Their current
availability and any local downloads are separate.

After a Particula upgrade, you can still use `runs`, `lookup`, `status`,
`outputs` and `logs` to inspect locally saved SSH evidence. These reads
check the original profile without contacting the host. For both successful
and failed executions, the recorded versions and code digest must match
the original reservation. Return to the exact recorded build before you
reconcile, fetch or persist results, even when only the development build
date has changed.

Run `particula-compute reconcile --target ssh --run-id "$RUN" --attempt "$ID"`
to save a verified outcome. If the local record shows a launch and the
outcome remains `unknown`, reconciliation asks the original host for
existing receipts or a recorded refusal. If only a reservation remains,
the outcome stays `unknown` without contacting the host. Reconciliation
never relaunches the job. Check the host if the outcome stays unknown.

SSH logs are optional. Missing or damaged logs leave a verified success,
failure or timeout intact. Neither `fetch` nor `persist` needs the remote
log. Both still check the completion, output inventory, receipt and selected
file hashes.

If a log download was interrupted after verification, `reconcile` can
finish it offline using the local publication journal and staged log.
If the worker recorded a log digest and the log still needs downloading,
`reconcile` asks the original host. Retry when the original log is available
again, then use `logs` to read the verified stdout and stderr tails.
Reconciliation preserves existing local files, including damaged logs.
Treat log contents as private, untrusted text.

Live qualification remains open. With separate permission, use a matching
single L4 host, set `device` to `L4`, and run the unchanged
[prepared pilot bundle](colab-compute.md#manual-cuda-pilot-and-two-analyses)
with the SSH profile and `--trust-script`. Verify the pinned dependencies,
device name, synchronized CUDA computation, scientific checks, selected
output hashes, disconnect recovery and continuing host ownership. A device
probe alone cannot establish execution. CPU recipes require a CPU profile.

## Use a retained Colab session

Follow the [Colab authorization and cleanup guide](colab-compute.md).
Immediate full export remains the default. Add `--keep-session --selective`
to the parent plan, validation and submission to retain an owned VM and
download only evidence at completion. An explicitly attached session may
use `--selective` alone. With `--target colab --profile pilot/profile.json`,
plan each follow-up calculation on that same session. Omit `--keep-session`
for follow-ups. Each gets a fresh working directory and process, uses
selective transfer by default and inherits the original deadline.

A plan with `reuse_environment_sha256` reuses the simulation’s installed
Python environment. Compute checks the retained files, links and interpreter
against the fingerprint recorded before the simulation ran. It skips the
wheel upload and installation. If verification fails, stop and inspect
the environment. Keep scripts from modifying installed packages. For an
older session with a different bootstrap, the plan includes a fresh install.
Check `staged_bytes` and leave time for setup, work, export and shutdown.

Resolve uncertain calculations before releasing the session. Fetch or
persist the files you need, release the owned runtime using the original
simulation’s run and attempt IDs, and verify that it stopped. Only the
operator can terminate an attached runtime.

If the endpoint disappears while a follow-up calculation remains unresolved,
reconcile that calculation and then reconcile or release the parent. Compute
checks the original endpoint independently before marking cleanup complete.
This check cannot stop a replacement session, settle the calculation’s outcome
or authorize another analysis.

If the workstation stops after saving all four selective records, a fresh
client can verify the start, completion, inventory and receipt even after
the VM disappears. Reconcile to record the outcome and check cleanup.
A successful run can show `retention` as `released` with no downloaded files.
Check `result.locations` in the `outputs` response before relying on a copy.

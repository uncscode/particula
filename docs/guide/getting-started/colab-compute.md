# Plan and recover a personal Colab run

This target is experimental (`qualified: false`). A
[prepared CUDA pilot](#compute-pilot-with-immediate-export-and-release)
completed on a hosted NVIDIA L4 with CPython 3.13.18. Compute installed
16 locked wheels, ran the tutorial on `cuda:0`, verified the exported
snapshot and confirmed release of the owned runtime. All final arrays
matched a local RTX 5060 replay with the same wheels and CPython 3.13.12.
This comparison covers one workload. Other devices and workloads can
produce different results.

The Brownian CPU example passed locally and with a simulated provider.
An earlier hosted CPU attempt stopped during setup before the worker
launched. Hosted CPU execution, retained sessions and disconnect recovery
remain unverified by this pilot.

Start with the [downloadable Colab example](../../studies/tutorials/coagulation-populations/colab_brownian.py)
on a trusted POSIX workstation. It runs a ten-second Brownian simulation
locally and checks the returned densities after an optional hosted run.
Run these discovery commands without installing Colab or signing in.

```sh
particula-compute capabilities --target colab
particula-compute operations --target colab
```

The Python equivalent is `ComputeClient().request("capabilities", target="colab")`.
Both interfaces return the same version 1 envelope. See
`particula/remote/tests/fixtures/v1/colab.json` for saved discovery and error
responses. Submission includes staging and immediate transfer by default.
For retained sessions see [follow-up calculations and selective retrieval](compute-results.md#use-a-retained-colab-session).
Standalone upload, logs, queues, cancellation, retry and detached execution
remain unavailable.

## Choose one session for a series

Start with one session. For a known series or matrix, put the cases in
one reviewed Python script, initialize each case separately and declare
the outputs needed for verification. This shares one installation,
submission, time limit and receipt. Obtain explicit script approval.
Distinct `submit` calls do not automatically share a session.

For calculations on saved results, [retain the original session](compute-results.md#use-a-retained-colab-session)
and check the follow-up plan for environment reuse. Download and verify
the files you need before ending the session. No package uninstall is needed.
Parallel sessions require explicit permission and provider support. The
current Colab adapter requires one exclusive assignment.

## Decide what may leave the workstation

Get explicit approval for the plan before **any** remote access. Include
authentication, usage checks, allocation, transfers, execution, recovery,
export and cleanup. One approval covers all calls and attempts within its
scope. Honor any narrower limits, including a single attempt.

Record the account, permitted OAuth scopes, paid entitlement, positive
Colab compute units, maximum units per hour, total units, start window,
duration, absolute deadline, time for export and teardown, and who will
monitor cleanup. Google Cloud credits do not establish a Colab balance.
Consult [Colab availability and restrictions](https://research.google.com/colaboratory/faq.html)
and [your account](https://colab.research.google.com/signup). Stop if the
entitlement, price or identity is uncertain. Never purchase units or switch
devices to get a run through.

Agree on the exact input files, code revision, wheel lock, interpreter and
ABI, target device, outputs, workstation directory and retention. Use one
private run store and exclusive use of the provider account and CLI session
cache throughout. The CLI has no atomic account-and-endpoint condition on
file operations. Do not change sessions or accounts concurrently. Use only
reviewed scripts and packages. They can access everything the VM user can
access. Keep secrets, URLs, private inputs and Drive mounts out of the pilot.

## Prepare an offline plan

Choose a CPU [Brownian recipe](simulation-recipes.md) first. Keep the case
from the downloadable example if you already prepared it. Otherwise prepare
`case/job.json` and `case/files/` with the first two code blocks of
[Local Compute](local-compute.md#prepare-two-declared-files). Its discrete
representation requires CPU. A request for L4 is rejected before allocation.

Build a Particula wheel from the selected revision. Resolve and review the
**complete** binary dependency set on a matching Linux x86-64 CPython 3.12+
environment. For example, from a clean checkout with a single candidate wheel,
use the following commands for CPU. Run them from the private case's
parent directory. Set CHECKOUT to the absolute path of the matching clean
Particula checkout. Install the Python `build` frontend locally first.
Use an empty wheel directory for each profile. Prepare the CUDA wheelhouse
separately in the manual pilot below. Building or downloading dependencies
can require network access. The plan itself uses only local files.

```sh
python -m build --wheel --outdir "$PWD/dist" "${CHECKOUT:?}"
wheel=$(realpath dist/particula-*.whl)
python -m pip download --only-binary=:all: --dest pilot/wheels "$wheel"
```

The profile is a lock of approved filenames, byte lengths and SHA-256
digests. Check the downloaded distributions against the approved sources
before pinning. Use one wheel per distribution, at most 128 wheels and 1 GiB
total. No source builds or dependency downloads run on the VM. This example
uses deliberately unusable account and time fields. Replace them only after
approval. The rates are illustrative.

```python
import hashlib
import json
import platform
from pathlib import Path

wheels = {}
versions = {"python": platform.python_version()}
for path in Path("pilot/wheels").glob("*.whl"):
    package, version, *_ = path.name.split("-")
    if package.lower() in {"particula", "numpy", "scipy"}:
        versions[package.lower()] = version
    with path.open("rb") as stream:
        wheels[path.name] = {
            "bytes": path.stat().st_size,
            "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
        }
profile = {
    "schema_version": "1", "owner_sha256": "0" * 64,
    "paid_entitlement": True, "device": "CPU", "versions": versions,
    "wheels": wheels, "rate_per_hour": 3, "budget_units": 2,
    "duration_s": 1800, "deadline_unix": 1, "export_s": 240,
    "cleanup_s": 180, "free_mib": 4096, "attach": None,
}
Path("pilot/profile.json").write_text(json.dumps(profile, indent=2))
```

Use SHA-256 of the lowercase UTF-8 OAuth email with no newline for
`owner_sha256`. Treat that fingerprint as private. Set `deadline_unix` to the
approved UTC epoch second. Allow the entire duration before that instant,
including setup, the job wall time, export and cleanup. The maximum rate
times duration in hours must fit the budget. Each spending check requires
the full approved budget to remain available in the account. Allow headroom
for consumption during setup and execution. Keep `attach` null for a new
session. To use a separately authorized, existing private session, set it to
`{"name": "chosen-name", "endpoint": "verified-endpoint"}` using both values
from the authenticated listing. Its operator handles cleanup.

Review the plan from the directory where you will run the job. Use the same
absolute `--root` everywhere if overriding the default. Keep the root on
private persistent storage. Use a filesystem that supports hard links within
the store for atomic copy-record publication without overwriting files.

```sh
particula-compute plan case/job.json --target colab --profile pilot/profile.json
```

Check the job and wheel bytes, limits, profile, export location and cleanup
terms. The science digest identifies the resolved simulation. The request
digest includes resource and output choices. The plan additionally binds the
account, workstation, device, environment, transfer and spending terms.
Check each attempt against the original approval. Track cumulative time
and units, including failed setup and possible pending charges. Reserve
enough for the entire next attempt through cleanup. Stop if the remaining
budget or scope is uncertain. Seek fresh approval only for work outside
the agreed terms. The example profile cannot pass live validation.

## Run only after authorization

Use the official [google-colab-cli 0.8.1](https://pypi.org/project/google-colab-cli/0.8.1/)
in a separate environment on PATH. For example, if you use uv and
approve the installation, run `uv tool install google-colab-cli==0.8.1`.
Check that OpenSSH is available. Inspect `colab version` and
`colab help ssh` first. The pinned [session commands](https://github.com/googlecolab/google-colab-cli/blob/v0.8.1/src/colab_cli/commands/session.py),
[command-mode SSH](https://github.com/googlecolab/google-colab-cli/blob/v0.8.1/src/colab_cli/commands/ssh.py),
[file commands](https://github.com/googlecolab/google-colab-cli/blob/v0.8.1/src/colab_cli/commands/files.py)
and [identity diagnostic](https://github.com/googlecolab/google-colab-cli/blob/v0.8.1/src/colab_cli/commands/utility.py)
define the interface. The adapter recognizes the pinned CLI’s leading
[update and notice banners](https://github.com/googlecolab/google-colab-cli/blob/v0.8.1/src/colab_cli/auto_update.py)
without changing your settings. Unknown listing or usage text blocks
automatic selection. Check the provider's OAuth consent screen, including
Drive-related scopes, and SSH key requirements with the operator first.
Keep authentication in the provider CLI. Never copy credentials to Compute.
If the default SSH keys are unavailable, set
`PARTICULA_COLAB_SSH_IDENTITY` on the workstation to the path of an approved
local identity. Compute passes this path to the CLI's `ssh --identity`.
Keep key files outside every bundle and remove temporary keys after use.

After approval, run `colab whoami` privately with the CLI's default OAuth
flow. Complete any consent step yourself. Stop on unexpected scopes.
Then use `colab usage` and `colab sessions` privately. Check the identity,
available units, price and absence of other assignments. The hidden `whoami` diagnostic may omit email. Stop if this
happens. No automated entitlement or pre-allocation price quote is available.
The adapter requires an explicit entitlement attestation, sufficient balance,
zero idle rate and a positive active account rate within the approved ceiling.
A rounded or delayed reading can prevent a run, including a zero-rate CPU
session. Charges may begin before that first reading. Recheck the current
rate during the session. A deadline cannot guarantee a spending cap.

Recreate and review the plan with the final profile. Authenticated validation
checks the account without allocating. Submit only the exact reviewed digest.

```sh
particula-compute validate case/job.json --target colab --profile pilot/profile.json
particula-compute submit case/job.json --target colab --profile pilot/profile.json \
  --plan-sha256 "$APPROVED_PLAN"
```

Compute saves intent before `colab new`, then binds the unique name to the
endpoint from a fresh listing after a successful creation reply. It checks
the reported hardware, Python patch version, ABI, available processors,
memory and free space on the filesystem that will hold the attempt. CPU
and memory are admission checks.

Before sending the case or wheels, Compute creates a private Python
environment inside the attempt directory and runs an empty-environment
dependency check. A disposable VM can still have preinstalled packages
that hide an incomplete wheel lock. The worker and its child use isolated
Python so they see the same approved packages. When the VM supplies pip,
Compute creates the environment with `venv --without-pip` and uses
[pip’s --python option](https://pip.pypa.io/en/stable/topics/python-option/)
to target it. This avoids the bundled `ensurepip` step. On a bare Python
with no pip module, `venv` must supply its own pip. Compute never installs
the job into the VM's global Python.

After transfer the bootstrap verifies wheel hashes, installs only named wheels with
`--no-index --no-deps`, and runs `pip check`. L4 additionally requires both
stable wheels for Warp (`warp-lang>=1.11`) and Matplotlib
(`matplotlib>=3.8`). Planning checks these pins offline. Setup checks the
installed versions against the same stable release rules and verifies
imports on the VM. A fresh worker checks the input bytes and versions,
starts a timed process, and publishes completion evidence. The workstation
rechecks declared products
against the manifest, receipt and recipe metadata. For the simulated
0.25 m³ case, the downloaded summary contained these fields.

```json
{"schema_version":"1","observations":11,"final_time_s":10.0,
 "scientific_sha256":"a5805b7bae2abac0273b98c4bfa9643bb1f290cd5ad81056acf4adbf6997eefd"}
```

### Diagnose a setup failure

Check cleanup first. A successful probe confirms hardware and interpreter
details. Only a successful setup reply permits a worker launch. While
`phase` is `staging`, inspect `staging.step` in the private status or lookup
result. This records the operation being attempted, including its account
check. An interrupted operation may already have reached the VM.

| Step | What to check |
| --- | --- |
| `probe`, `create` | Check the authorized SSH identity, requested device, Python patch and free space. |
| `reuse` | A follow-up calculation needs the original installation. For `setup_failure: environment`, check for missing or changed files. |
| `snapshot`, `snapshot_wheel` | Compare the approved local bytes and check scratch space. |
| `upload_request`, `upload_wheel`, `upload_chunk`, `upload_input` | Verify the original assignment and transfer window. The one-based index, full file size in bytes and zero-based chunk offset, when present, locate the transfer without exposing names or CLI logs. |
| `setup` | Check for a request-bound `setup_failure` as described below. |

The [pinned CLI uploader](https://github.com/googlecolab/google-colab-cli/blob/v0.8.1/src/colab_cli/contents.py)
encodes a file as a single base64 JSON request. Compute sends wheels over
8 MiB in pieces up to 8 MiB each, checks the session and budget before
each transfer, then rejoins the pieces in the setup command. It checks
each piece’s length and the complete wheel’s size and SHA-256 on the VM.
The threshold limits individual requests. It does not establish a Google
upload limit. Budget time for multiple checks and transfers. The planned
`staged_bytes` excludes encoding, bootstrap and control traffic.

When the VM returns a recognized failure for this exact request, the
attempt records `setup_failure`. For `request` or `wheels`, check the
approved bytes and digests. For `chunks`, check available disk space,
file presence and piece lengths. For `create`, check the attempt path.
For `venv`, check whether the pinned Python can create an environment.
For `pip`, verify installer availability and support for targeting that
environment. These checks run before wheel upload. For `install`,
`pip_check` or `extras`, reproduce the offline installation on the target
ABI and check wheel compatibility, dependency completeness and optional
imports.

An SSH exit of 255 during the probe, environment creation or setup yields
`transport`. Compute cannot confirm that command’s outcome. A missing
`setup_failure` leaves the underlying cause unknown. Raw subprocess
output stays private. If connections repeatedly end after the same short
interval, inspect the effective OpenSSH options for the pinned CLI’s
`colab-runtime` host locally.

```sh
ssh -G root@colab-runtime | grep '^connecttimeout '
```

A short connection timeout can expire before Compute’s command deadline.
If appropriate, allow more connection time for that host only. Keep the
overall budget, attempt deadline and export and cleanup reserves unchanged.
Never repeat a worker launch after a lost reply.

Resolve the outcome, usage and cleanup before planning another attempt.

## Recover or release

Use the same store on the original workstation. The following instructions
describe default full export. With selective export, inspect the per-file
locations before release. The following reads are
offline. Substitute the returned IDs. `outputs` verifies the local files
again. Look under `.artifacts/remote-compute/colab/RUN/attempts/ATTEMPT/work/`.

```sh
particula-compute runs --target colab
particula-compute lookup --target colab --submission-id brownian-001
particula-compute status --target colab --run-id "$RUN" --attempt "$ATTEMPT"
particula-compute outputs --target colab --run-id "$RUN" --attempt "$ATTEMPT"
```

Read execution state, retention and cleanup separately. Only
`verified_local` confirms transfer. Status, outputs and repeated submit check
the start, completion, receipt, manifest, files and copy record. Missing or
damaged evidence reports `integrity`. Permission or I/O failures report
`local_io`. Either leaves retention unverified while preserving execution
history and cleanup commands.

After a lost SSH reply, a matching start and completion record establish
that the worker finished. You can release the owned runtime immediately.
Before the cleanup reserve, `reconcile` can instead download missing
products if the workstation has yet to save the receipt. It rechecks
existing files and preserves conflicting bytes. A failed download leaves
retention unverified and triggers owned cleanup.

If SSH returned successfully but local access to the worker records is
temporarily blocked before the receipt, owned cleanup proceeds by default.
With an approved keep, `reconcile` rechecks the session and spending terms
before leaving cleanup `pending`. Charges may continue. Restore access and
reconcile again before the original cleanup reserve, or use `release`
immediately. The deadline stays unchanged.

The workstation saves the completion, manifest and output hashes together
in a publication journal. If the client dies after saving the receipt but
before writing the journal, the export remains unverified. Once the journal
is committed, `reconcile` can finish publishing that exact record after
rechecking the proof, even after release. Read-only operations never
publish it.

If saving status fails after reservation, the response includes the IDs,
cleanup state and recovery command with `status_error` set to `local_io`.
Restore workstation access and reconcile that attempt before trusting the
outcome. Check `cleanup_error` separately even when status could not be saved.

Explicit `release` records the request for the original owned endpoint
before attempting shutdown. This request takes precedence over a previous
keep on restart. If the store cannot save the request, Compute still attempts
shutdown. **If `release_intent_unconfirmed` is true**, check the original
account and endpoint, then repeat the returned `release` command before
reconciling. If the release marker is unreadable or conflicts with the
binding, cleanup stays pending until explicit release or the approved
cleanup cutoff. Explicit release still requires a valid original binding
and a matching account. If no request could be saved, a restarted client
may still see the earlier keep. If the store remains unavailable, use the
manual stop procedure below and verify absence and usage. Charges may
continue until shutdown.

A stop failure can leave a successful result with possible charges.
If an owned teardown attempt fails, `cleanup_error` records the reason
separately from the study outcome. The CLI exits with status 1. Verify
the original account and assignment before using the recovery command.
Confirmed absence clears the cleanup error. Keep the store intact. On interruption check the recorded recovery command immediately.
These actions can contact the provider.

```sh
particula-compute reconcile --target colab --run-id "$RUN" --attempt "$ATTEMPT"
particula-compute release --target colab --run-id "$RUN" --attempt "$ATTEMPT"
```

- If staging was interrupted before launch, reconciliation uses the saved
  binding to release an owned runtime and records a failed attempt.
- A lost SSH reply can leave execution unknown while the study continues.
  Without a completion record, do not stop uncertain work early. Check the
  original attempt with `reconcile` until export completes or the cleanup
  reserve begins. Run reconciliation at that cutoff even if no receipt
  arrived. The CLI cannot act while the workstation is offline. Reconciliation
  discovers the original assignment first and can recover a completed
  export before the cleanup reserve. It never launches a replacement.
  A repeated submission reads the reservation. For an in-scope repeat,
  resolve outstanding costs and cleanup, then use a new ID and plan.
- If allocation lost its reply, inspect the original account's sessions and
  provider activity. Never infer ownership from a name or stop all sessions.
  Independently verify the endpoint with the operator or provider before
  manual termination. Only after confirming no assignment remains, add
  `--confirm-gone` to reconcile. An empty authenticated listing and usage
  count are required. If the account changed, restore the original account.
- Owned sessions normally stop even after failed export. Release selects
  the original endpoint and verifies its absence. Inspect usage again after
  a failed stop. Never substitute another endpoint. Before granting or
  continuing a keep, Compute checks the current owner, assignment, device,
  balance, rate and time remaining before the cleanup reserve. This applies
  after the initial export, a resumed export and each reconciliation.
  If the terms no longer hold, Compute attempts to release the original
  owned runtime after verifying its identity. Check `cleanup_error` and
  `possible_charges` even when local results are verified.
  Release kept sessions before the cleanup reserve. There is no background timer.
  After client death, reconcile in the reserve or later to attempt owned
  cleanup. A process timeout alone cannot release compute.
- Only the operator stops an attached session. From the start of the cleanup
  reserve onward, even after expiry, `reconcile` allows up to 30 seconds for
  read-only discovery. It cannot extend study time, export files or stop the
  VM. Cleanup remains `external` while the original endpoint is present.
  After the operator stops it, reconcile again to confirm absence under the
  approved account with a matching usage count.

### Manual release if automation cannot verify cleanup

Work privately. Compare `colab whoami` with the approved OAuth identity,
then inspect `colab sessions` and `colab usage`. Require an owned assignment,
the exact original endpoint from the durable binding, its original name and
no other label equal to that endpoint. If any check fails, stop here and
resolve the discrepancy with the provider. Never terminate by label.
Set `ORIGINAL_ENDPOINT` from the verified binding. Use an empty temporary
session cache to bypass name-first lookup.

```sh
scratch=$(mktemp -d) || exit 1
colab --config "$scratch/sessions.json" stop -s "${ORIGINAL_ENDPOINT:?}"
colab whoami
colab sessions
colab usage
```

Even when stop reports an error, confirm the account still matches, the
original endpoint is absent and the active count and rate agree with the
listing. Until then, assume charges may continue. Remove the temporary
cache. For a Compute attempt, run its recorded reconciliation command too.

### Check the account after release

Keep the original profile and store. After confirmed release, use the
approved usage check. Set PROFILE to that profile's path and ROOT
to the same absolute store. Compare the reading with the saved attempt.

```sh
particula-compute sessions --target colab --profile "$PROFILE" --root "$ROOT" \
  --run-id "$RUN" --attempt "$ATTEMPT"
```

Confirm the original endpoint is absent. For an exclusive account expect
an empty listing, `usage.active_assignments` of zero and a zero hourly rate.
Escalate discrepancies. A false `possible_charges` means Compute confirmed
release. Earlier consumption may still post.

The [CLI display](https://github.com/googlecolab/google-colab-cli/blob/v0.8.1/src/colab_cli/consumption.py)
rounds account balance (Colab compute units) and usage rate (units per hour)
to two decimals. Times are workstation UTC epoch seconds when readings
arrived. The saved `account_usage_delta` subtracts the release reading
from the pre-reservation balance. A later `sessions` comparison uses the
same starting point and returns a new `usage_window.balance_decrease`
without changing the release record. Keep both windows privately.
A zero difference can precede a later debit. A negative value means the
displayed balance rose. Neither observation establishes a final job cost.
Other consumption or balance adjustments can affect either window.
Do not add overlapping windows or infer settlement from an idle account.
Offline lookup and status never refresh account data.

### Inspect private diagnostics

After a completed study, including a failed one, `diagnostics: saved` means
the workstation retrieved a digest-checked `diagnostics.json` next to the
attempt's status. It contains separate UTF-8 tails of stdout and stderr,
each drawn from at most 8 KiB. Some credential-like lines are redacted.
Treat the file as untrusted private text. Never execute, render or share
its contents automatically. No raw log is returned by the CLI. A missing
receipt, failed diagnostic transfer or short cleanup window can leave
diagnostics unavailable. Verify the study products separately.

## Manual CUDA pilot and two analyses

Qualify this separately from the CPU run. Use an approved L4 profile with
the GPU and plot wheels, a new duration and budget, and sufficient time for
compilation and any planned analyses. From the same checkout as the wheel, prepare
a separate reviewed lock.

```sh
python -m pip download --only-binary=:all: --dest l4/wheels "$wheel[gpu,plot]"
```

Repeat the profile construction above using `l4/wheels` and
`l4/profile.json`, with `device` set to `L4`, the approved interpreter,
new spending terms and a fresh deadline. Verify the plan lists L4, Warp and
Matplotlib before submission. Recheck the actual device after allocation.
Copy the
[prepared tutorial](../../studies/tutorials/working-with-gpu/gpu_prepared_quick_start.py)
as a declared text input. The reviewed wrapper runs that source unchanged.
Use the same `declare` helper as Local Compute and the reviewed L4 profile.

```python
import shutil

files = Path("cuda/files")
files.mkdir(parents=True)
entry = files / "colab_pilot.py"
source = files / "tutorial.txt"
shutil.copyfile("scripts/colab_pilot.py", entry)
shutil.copyfile(
    "docs/studies/tutorials/working-with-gpu/gpu_prepared_quick_start.py", source
)
profile = json.loads(Path("l4/profile.json").read_text())
if profile["device"] != "L4" or profile["attach"] is not None:
    raise ValueError("Expected a new L4 runtime")
job = {
    "schema_version": "1", "kind": "script", "submission_id": "cooling-001",
    "entry_point": declare(entry, "python"), "arguments": ["simulate"],
    "inputs": {"tutorial": declare(source, "text")},
    "environment": profile["versions"], "outputs": ["final.json"],
    "resources": {
        "backend": "python", "cpus": 1, "memory_mib": 4096, "walltime_s": 600,
    },
}
Path("cuda/job.json").write_text(json.dumps(job))
```

### Compute pilot with immediate export and release

For a single calculation, use a fresh submission ID and the approved L4
profile. Review the wrapper and tutorial before granting script trust.
Allow time for repeated uploads and checks. The sample job reserves 600
seconds for the worker alone. Add time for setup, export and shutdown
when choosing the duration. Rebuild the plan after any change.

For context, one successful pilot used a 240-second worker limit in a
20-minute reservation. The worker took about 63 seconds. The interval
from the initial usage check through confirmed release was about 9½
minutes. Allow for variation in transfer speed and compilation time.
The workstation used a 45-second SSH connection timeout for Colab.

```sh
particula-compute plan cuda/job.json --target colab --root "$ROOT" --profile l4/profile.json
particula-compute validate cuda/job.json --target colab --root "$ROOT" --profile l4/profile.json
particula-compute submit cuda/job.json --target colab --root "$ROOT" --profile l4/profile.json \
  --trust-script --plan-sha256 "${APPROVED_PLAN:?}"
```

Follow [recovery and release](#recover-or-release) using that same root.
Confirm `succeeded`, `verified_local`, `released` and a verified
`final.json` in `outputs`. Check the wrapper and tutorial hashes against
the reviewed files. Look for `cuda:0`, an L4, eight boxes of 1,024
particle slots, and a final time of 0.003 s. The tutorial checks water
after dilution, timestep refinement, unchanged input, condensation and
exact continuation on the same device. Check the account after release.
Stop here for the single calculation. The alternatives below require
separate coverage in the approved plan.

### Direct CLI pilot (C0, unqualified)

This is a separate, manually supervised attempt. Specify which attempts
the plan covers. Never run one as an automatic
retry of the other. Use the [authorization checks](#run-only-after-authorization)
and the same approved L4 lock, unchanged tutorial and wrapper above. Keep
the profile and private records local. Stage only the declared files in a fresh
`l4/work` directory. Check every filename, byte count and hash against
the lock and job before allocation.

```sh
umask 077
mkdir l4/work
cp cuda/files/colab_pilot.py cuda/files/tutorial.txt l4/work/
(cd l4 && sha256sum work/colab_pilot.py work/tutorial.txt wheels/*.whl > SHA256SUMS)
sha256sum l4/SHA256SUMS
```

Record the manifest digest, a unique unused name `S`, UTC start and deadline,
approved positive setup and simulation seconds (`SETUP_S`, `RUN_S`), fresh
private download directory (`EXPORT`) and cleanup reserve. Start an independent timer. Run commands
individually and check each result. Require the approved identity, positive
units, idle rate and empty listing before the single creation command.

```sh
export COLAB_CLI_ASSIGN_RETRIES=0
colab whoami
colab usage
colab sessions
colab new -s "${S:?}" --gpu L4
colab sessions
colab usage
```

Require a successful READY reply and exactly one new matching L4 assignment.
Record its original endpoint privately and verify the active rate. On an
uncertain allocation stop and reconcile manually. Never adopt by name.
Before **each** action recheck identity, name, endpoint, usage and time left
for export and teardown. Use command-mode SSH with the approved local identity
as described below. On failure skip further work and follow the
[manual release procedure](#manual-release-if-automation-cannot-verify-cleanup)
for the verified original endpoint.

```sh
D="/content/$S"
colab ssh -s "$S" -- timeout 15 python3 -I -c 'import platform,sys,os; print(platform.python_version(),sys.implementation.cache_tag,platform.system(),platform.machine(),len(os.sched_getaffinity(0)))'
colab ssh -s "$S" -- timeout 15 nvidia-smi --query-gpu=name --format=csv,noheader
colab ssh -s "$S" -- timeout 15 sh -c 'df -Pm /content && grep MemAvailable /proc/meminfo'
```

Require the pinned Linux x86-64 Python and ABI, one NVIDIA L4, and sufficient
CPU, memory and free space. Create a new remote directory. Set `REL` to each
approved relative path in turn, including `SHA256SUMS` itself, and run the
upload once per file. Match the remote manifest digest to the local one
before using it. Confirm the remote wheel directory contains only the lock.

```sh
colab ssh -s "$S" -- mkdir -m 700 "$D" "$D/work" "$D/wheels"
colab upload -s "$S" "l4/${REL:?}" "$D/$REL"
colab ssh -s "$S" -- sha256sum "$D/SHA256SUMS"
colab ssh -s "$S" -- ls -A "$D/wheels"
colab ssh -s "$S" -- timeout -k 5 "${SETUP_S:?}" sh -ec '
  cd "$1"
  sha256sum --strict -c SHA256SUMS
  python3 -I -m venv --without-pip env
  python3 -I -m pip --python env/bin/python --isolated --require-virtualenv install --no-index --no-deps --only-binary=:all: wheels/*.whl
  python3 -I -m pip --python env/bin/python --isolated --require-virtualenv check
  env/bin/python -I -c "import matplotlib,warp,particula,numpy,scipy; print(matplotlib.__version__,warp.__version__,particula.__version__,numpy.__version__,scipy.__version__)"
' sh "$D"
```

Match the versions to the lock. Run the wrapper once with time reserved
for the two analyses, transfer and stop. Keep the streams private. A lost
reply leaves execution uncertain. Never repeat the launch.

```sh
colab ssh -s "$S" -- sh -ec '
  cd "$1/work"
  mkdir started
  exec timeout -k 5 "$2" ../env/bin/python -I -B colab_pilot.py simulate >simulate.out 2>simulate.err
' sh "$D" "${RUN_S:?}"
colab ssh -s "$S" -- sha256sum "$D/work/final.json"
colab download -s "$S" "$D/work/final.json" "${EXPORT:?}/final.json"
sha256sum "$EXPORT/final.json"
```

Require zero exit, matching hashes, the expected source digests and CUDA
provenance. Preserve and hash-check private logs separately when time allows,
including after failure. On success continue with
[both analyses](#two-fresh-analyses)
using this same `S` and `D`. Finish with manual endpoint-only release,
verified absence and a final usage reading even if export fails.

### Independent Compute replay (C2, unqualified)

After verified cleanup, an approved replay uses a new submission ID and
session within the remaining time and budget. Compare the same
reviewed inputs, tutorial checks and eight-box results with the direct
attempt. The CPU Brownian recipe remains a separate workload.

Include explicit script trust and the `--keep-session` choice in the
approval. Plan and validate before submitting.

```sh
particula-compute plan cuda/job.json --target colab --profile l4/profile.json --keep-session
particula-compute validate cuda/job.json --target colab --profile l4/profile.json --keep-session
particula-compute submit cuda/job.json --target colab --profile l4/profile.json \
  --trust-script --keep-session --plan-sha256 "$APPROVED_PLAN"
```

Require a verified local `final.json`, an owned kept session and observed
L4. Inspect `particula doctor --json` in the remote environment for package
metadata. Confirm actual `cuda:0` execution and synchronization separately
from device availability. The tutorial advances eight boxes of 1,024 slots
for 3 ms and checks dilution-adjusted water, refinement, unchanged input,
condensation and exact same-device continuation. The wrapper saves detached
final arrays with units, material and gas order, represented air volumes,
versions and hashes. This file cannot resume a checkpoint.

Set `S` and `D` from the returned `name` and `remote`.

### Two fresh analyses

Before **each** manual command compare the OAuth account, endpoint, rate,
device and remaining time with the reservation. For C0 use the direct CLI
checks above. For C2 use `particula-compute sessions --target colab
--profile l4/profile.json` and the stored status.
Stop on any discrepancy. Run the following commands individually only
while there is time for the command, export and cleanup. Use command mode
with multiple arguments. If using an explicit identity, add
`--identity "$PARTICULA_COLAB_SSH_IDENTITY"` after `colab ssh` in every
manual SSH command. Bare interactive SSH may allocate a replacement.

```sh
colab ssh -s "$S" -- "$D/env/bin/particula" doctor --json
colab ssh -s "$S" -- timeout 60 sh -c 'cd "$1/work" && exec ../env/bin/python -I -B colab_pilot.py 32' sh "$D"
colab ssh -s "$S" -- timeout 60 sh -c 'cd "$1/work" && exec ../env/bin/python -I -B colab_pilot.py 64' sh "$D"
```

Each fresh process reads the same simulation. The histogram weights are
counts per slot divided by box volume in m³. Plot heights also divide by
logarithmic bin width. Save hashes independently of the downloads. Use a
fresh local directory for these four small products and the rebuilt figure.

```sh
colab ssh -s "$S" -- sh -c 'cd "$1/work" && sha256sum final.json bins-32.json bins-64.json bins-32.png bins-64.png' sh "$D" > hashes.txt
colab download -s "$S" "$D/work/bins-32.json" bins-32.json
colab download -s "$S" "$D/work/bins-64.json" bins-64.json
colab download -s "$S" "$D/work/bins-32.png" bins-32.png
colab download -s "$S" "$D/work/bins-64.png" bins-64.png
sha256sum bins-32.json bins-64.json bins-32.png bins-64.png
python "$CHECKOUT/scripts/colab_pilot.py" compare
```

Compare each digest with the matching line and both source hashes with the
verified simulation hash. Reject missing or different bytes. The comparison
checks all eight integrated densities and sums adjacent fine bins onto the
coarse grid. It rebuilds `rebuilt.png` from the 32-bin numerical subset alone.
For C0 use manual release. For C2 use the recorded release command.
Release even if an analysis or transfer fails.
Confirm the original endpoint disappeared and check usage after release.

Keep private evidence of the revision, flags, environment, input and output
bytes, hashes, GPU, checks, timings including setup, compilation and export,
and cleanup. Report `account_usage_delta` with its measurement window. Only
attribute it to this study if other usage was excluded. Compare validated
cases per unit and time to first usable result. Redact identities and logs.
Repeat a controlled disconnect and teardown before claiming recovery support.

### Drive retrieval remains unqualified

The VM and its logs are disposable. Use immediate export or an explicitly
approved [workstation store](compute-results.md#optional-storage) before
shutdown. A Drive mount can expose unrelated files. A separate trial must
verify folder and file IDs, approved scopes, closed file checksums and a
manifest published last. After shutdown, retrieve a previously unfetched
file through an independently authenticated workstation client and
reproduce the spectrum. A mount write or metadata
match alone cannot verify that copy.

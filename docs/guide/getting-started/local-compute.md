# Run and recover a local Compute job

Use Local Compute to run one [Brownian recipe](simulation-recipes.md) in a
fresh Python process, then recover the same result if you lose the response.

Install `python -m pip install "particula>=0.6.0"` in a project environment
or use an [editable installation](installation/pip.md#develop-particula-from-source).
Check `particula-compute --help` in that environment. The 0.5.0 wheel lacks
both the launcher and the recipe API.

Keep that environment active and switch to an empty directory outside the
checkout on a private local filesystem. Stay there throughout this example.
Use the environment's Python and matching CLI.

Before reserving a new attempt, Compute starts the same interpreter with `-I` and
checks the OS account, host, resolved store, base imports and runtime
fingerprint. On Windows the account comes from the OS domain and username.
On systems with an effective user ID, Compute uses that ID.
Both this check and the runner load the selected Particula package explicitly.
Python ignores `PYTHONPATH`, the user site and the working directory for
dependency imports. A checkout can plan with dependencies visible only to
the client, but submission will fail the isolated check. An `environment`
error can also mean the runtime fingerprint or installation metadata differs
between the client and the isolated interpreter. Check that both use the
same installation, with NumPy, SciPy, PyYAML and typing-extensions available
in that environment. Plan again after correcting the mismatch.

## Prepare two declared files

Use `documentation_path()` to find the tutorial in your installed documentation
and prepare the 0.25 m³ box. Each bin holds a count in that sample.
The recipe requests both raw counts and number density
in m⁻³. Keep the original recipe bytes so Particula can check its JSON before
rounding any numbers.

```python
import hashlib
import json
from pathlib import Path
from runpy import run_path

from particula.recipes import save_aerosol
from particula.remote import ComputeClient
from particula_docs import documentation_path

tutorial = run_path(str(
    documentation_path() / "studies/tutorials/coagulation-populations"
    / "brownian_recipe.py"
))
bundle = Path("case/files")
bundle.mkdir(parents=True)
source = bundle / "simulation.json"
source.write_text(tutorial["RECIPE"], encoding="utf-8")
initial = bundle / "initial.aerosol"
save_aerosol(tutorial["initial_state"](0.25), initial)
```

Place `job.json` beside the `files/` directory. Declare every file in it by
name, type, size in bytes and SHA-256. Use simple filenames without directories
or links. Each input is limited to 1 MiB, with the recipe's own smaller
JSON limit. The job may request just the history or add a summary with the
observation count and final time in seconds.

```python
def declare(path, kind):
    data = path.read_bytes()
    return {
        "file": path.name, "type": kind, "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }

job = {
    "schema_version": "1",
    "submission_id": "brownian-001",
    "kind": "recipe",
    "recipe": declare(source, "simulation"),
    "inputs": {"aerosol": declare(initial, "aerosol")},
    "resources": {
        "backend": "numpy", "cpus": 1, "memory_mib": 1024, "walltime_s": 60,
    },
    "outputs": ["history.analysis", "summary.json"],
}
path = Path("case/job.json")
path.write_text(json.dumps(job), encoding="utf-8")
client = ComputeClient()
plan = client.request("plan", job=path)
assert plan["ok"], plan
print(json.dumps(plan["result"], indent=2))
```

## Check the plan and run

Planning reads the bundle offline without creating a run. Check the file
sizes, installed versions, store, outputs and resource request. The recipe
selects `cpu_native`. Both `numpy` and `cpu_native` accept this NumPy CPU
method. Other backends fail before launch. For an `unsupported` mode or
operation, check the installed catalog. For an `invalid` field, check its
value against the recipe schema and scientific input constraints.

When using a development build, check the full Particula version in the
plan, including the date in a pin such as `0.6.0.dev20261221`. SSH, Slurm
and Colab profiles must match that version exactly. For Colab, the wheel
lock must also contain that build. Changing builds requires a new plan
even when the recipe and aerosol stay the same.

This case takes 100 substeps and records 26,752 bytes of numbers.
Solver workspace and archive overhead are additional. CPU count and memory
are advisory. The supervisor applies the wall time in seconds to the
foreground process. There is no provider charge or transfer.

Submit the reviewed plan digest. The client checks the files again before
copying and the runner checks the staged plan before execution.

```python
submission = client.request(
    "submit", job=path, plan_sha256=plan["result"]["plan_sha256"]
)
assert submission["ok"], submission
assert submission["result"]["state"] == "succeeded"
print(submission["result"])
```

For the equivalent shell workflow, use the digest printed by `plan` in place
of `PLAN_SHA256`. Completed operations return version 1 JSON. Errors have
`ok: false`, a code and message, and a nonzero CLI exit status. The
`--help` option prints usage text. Interrupting a command can leave you
without a JSON response.

```bash
particula-compute capabilities
particula-compute operations
particula-compute plan case/job.json
particula-compute submit case/job.json --plan-sha256 PLAN_SHA256
```

The scientific digest identifies the resolved simulation. The request digest
also covers the submitted file bytes, resources and expected products.
The plan binds these to the interpreter, package code, target, local owner,
retention and copy destination. A wheel hash is recorded when available in
the installer's direct archive metadata. Otherwise it is null.

## Recover and verify the history

Keep the store at `.artifacts/remote-compute/` or set the same absolute
`--root` or `ComputeClient(root)` every time. Recovery requires the same
host, OS account and resolved store. Each submission has one retained
attempt. Retry is unsupported. A separate store has a separate submission
namespace. Keep the store outside the source `files/` directory.
For example, use `case/runs` alongside `case/files`. Planning and submission
reject `case/files` itself and any directory inside it, even through a symlink.
If the store path cannot be resolved, the Python constructor raises
`OSError` and the CLI returns a `local_io` error.

On Windows, Compute follows a junction before applying `..`. For example,
if `C:\case\alias` points to `C:\archive\child`, then
`C:\case\alias\..\runs` selects `C:\archive\runs`. Older installations
could select `C:\case\runs` instead. If that other directory contains
run records, Compute stops with an ambiguous store error. Use each
explicit canonical path with `--root` or `ComputeClient(root)` and
`lookup` to locate the original submission before doing anything else.

On Windows, older reservations may record a local drive path with different
capitalization, an extended junction target such as `\\?\C:\Runs`, or an
8.3 short name. Compute checks short names against the aliases Windows
reports for the current store. Each differently spelled directory must
have the same filesystem identity.

If an older reservation recorded a Windows `SUBST` drive, supply the
original absolute path with the same spelling, such as `R:\runs`.
Keep that drive mapped directly to the original local disk directory.
Compute checks the mapping and directory IDs when recovering the record.
It never recreates a mapping or searches other drives. Network drives,
chained mappings and reparse points are unsupported for this recovery.
Older records lack the underlying drive target, so confirm the original
mapping before reconnecting.

On POSIX, an older reservation
that recorded two leading slashes instead of one can still identify the
attempt, but it cannot establish success or authorize a fetch.

Use ordinary directories for the input bundle, run, attempts, workspace
and fetched copies. Compute rejects symlinks and Windows junctions at
those locations.

If a directory moves or a symlink redirects the workspace, keep any
returned run and attempt IDs. A redirection detected before reservation
returns no IDs. Compute may leave a temporary directory for manual
inspection to avoid deleting files through a changed path.
Restore the original directory at its
original resolved path before checking the reservation. If the supervisor
has stopped because the redirection prevented publication, restoring the
path lets you inspect the reservation. It cannot complete that abandoned
attempt or enable `outputs` or `fetch`. Inspect the files manually and
follow the rerun guidance below. A still-running attempt can finish normally.

After Ctrl+C or a lost response, look up your submission ID in a new process.
If a reservation exists, replace `RUN` and `ID` with the returned `run_id`
and `attempt` to check its status.

```bash
particula-compute lookup --target local --submission-id brownian-001
particula-compute status --run-id RUN --attempt ID
```

Use both identifiers for all attempt reads. Fetch only after the attempt
has succeeded.

```python
from particula.remote import ComputeClient
from particula.execution.analysis_io import load_analysis

client = ComputeClient()
ref = client.request("lookup", submission_id="brownian-001")["result"]
ids = {"run_id": ref["run_id"], "attempt": ref["attempt"]}
status = client.request("status", **ids)
assert status["ok"] and status["result"]["state"] == "succeeded", status
print(client.request("outputs", **ids))
copies = client.request("fetch", **ids)
assert copies["ok"], copies
folder = client.root / ref["run_id"] / "copies" / ref["attempt"]
history = load_analysis(folder / "history.analysis")
assert history.arrays["time"].tolist() == list(range(11))
assert history.metadata["source_identity"]["simulation_sha256"] == ref["scientific_sha256"]
```

Repeating the same request with matching files returns the retained attempt
without launching it again. You can use the original approval or a freshly
reviewed plan. A fresh script plan requires the current runtime to match the
unchanged version pins. If versions have drifted, use `lookup` or repeat the
original request with its original approval, matching files and explicit
script trust. A changed request needs a fresh submission ID and approval.

A rejection before reservation, such as a stale plan or missing script
trust, returns a structured error without creating an attempt. Correct the
job or environment, regenerate any changed file declarations, then plan and
review again. Grant trust only after reviewing the script. If you are unsure
whether the submission reached reservation, use `lookup` with the original
submission ID before trying again. An `unknown` state means Compute cannot
verify a final outcome. Never automatically resubmit an unknown
attempt. Check whether the original process is still running and inspect
its logs, outputs and any other side effects. If you decide to run the
work again, use a new submission ID, generate a new plan and approve it.

If the supervisor cannot read the initial status or save the final status,
submission returns `local_io` with the reserved IDs and state `unknown`.
The receipt alone cannot establish success. If the runner exits successfully
but the supervisor encounters an I/O error while verifying outputs, it can
record a `failed` attempt with `local_io` and exit status zero.

If the reservation is valid, `lookup` and `runs` can recover its IDs even
when the attempt status is missing or damaged. An approved repeat with
an unresolved outcome can return the following errors.

- `unknown` means the status record is intact and still pending. The
  original process may still be running.
- `integrity` means the status or required evidence is missing, damaged
  or inconsistent.
- `local_io` means a permission or storage error prevented Compute from
  reading the status or evidence. Restore access and check `status` again.
  A read failure leaves the recorded outcome unchanged.

In each case the CLI exits nonzero and returns the validated run and
attempt IDs with state `unknown`. It does not launch another attempt.
If the reservation itself fails validation, Compute returns no IDs.
Use `status` to inspect the attempt before relying on its outputs.

Use `elapsed_s` for duration. It comes from a monotonic clock. The start and
finish timestamps are UTC readings. If the system clock moves back past
the start, the recorded finish equals the start.

Only failures after reservation carry an attempt reference for `status` and
`logs`. For example, an import missing inside a submitted script fails the
attempt. Use `particula-compute logs --run-id RUN --attempt ID --limit 4096`
to inspect the last 4,096 bytes. The maximum is 65,536 bytes.

Each run has a `compute-run.json` reservation and a `copies.json` record
after verification. The attempt directory holds status, logs, staged files,
outputs, a manifest and a runner receipt. Success requires a zero exit,
matching identities and hashes, the complete output set, and for recipes,
a native version 2 analysis matching the recorded package, numerical
settings and scientific inputs. Keep the staged aerosol in the attempt
directory. Compute verifies its digest and reconstructs the first observation
to check species, dimensions, values and constant air volume. It also checks
the requested times, fields, finite values and numeric storage size.
These checks establish replay integrity without rerunning the solver.
Consult the [recipe accuracy checks](simulation-recipes.md#how-accurate-is-this-case)
for the physical error bound. An analysis archive cannot resume a checkpoint.

Fetch checks the sources and the local copy. If either is damaged, inspect
the files before proceeding. Retention and cleanup are manual. Removing
a run also removes its recovery record and duplicate protection.

## Run a reviewed private script

Only run code you have reviewed and trust with your OS account. Scripts have
full account privileges. Keep credentials and private keys out of files,
arguments, logs and outputs. The client screens submission names, arguments,
source and input text for credential markers. It does not scan logs or output
contents for secrets. Even a harmless URL in a comment or the substring
`token` in a variable name can cause rejection. The runner starts with a
minimal environment. Compute cannot identify every secret, isolate code
or constrain descendant processes.

This separate example multiplies 4 by 2.5. Reuse the imports and `declare`
function from the first example. Script jobs pin the current Python,
Particula, NumPy and SciPy versions. Use only the installed environment.
Pass strings as separate arguments. The working directory contains the
declared Python entry point and up to 16 text inputs. Declare one to 16
outputs. Binary `.npz` and `.png` products are verified by size and hash only.
Use UTF-8 for script source, text inputs and text outputs.
Text filenames end in `.txt`, `.csv` or `.json`. Invalid UTF-8 in the script
source or text inputs is rejected before reservation. Invalid UTF-8 in a
declared text output fails the attempt even when the script exits with code zero.

Preserve the declared file names. Before the script exits, remove any
undeclared scratch files or directories. The foreground time limit includes
Python shutdown, including non-daemon threads and `atexit` handlers. After
the script process exits with code zero, a separate runner process checks
that the working directory contains exactly the entry point, inputs and
declared outputs. It hashes the final files and writes the receipt without
running the script again. The supervisor then verifies the receipt and files.
If a permission or storage error prevents the receipt writer from reading
or publishing the outputs, the attempt fails with `local_io`. Missing or
invalid outputs fail with `integrity`. Both preserve the script's zero
exit status.

```python
private = Path("private/files")
private.mkdir(parents=True)
entry = private / "scale.py"
entry.write_text(
    'import sys\nfrom pathlib import Path\n'
    'value = float(Path("value.txt").read_text())\n'
    'Path("result.txt").write_text(str(value * float(sys.argv[1])))\n',
    encoding="utf-8",
)
value = private / "value.txt"
value.write_text("4", encoding="utf-8")
pins = client.request("capabilities")["result"]["script_environment"]
script = {
    "schema_version": "1", "kind": "script", "submission_id": "scale-001",
    "entry_point": declare(entry, "python"), "arguments": ["2.5"],
    "environment": pins, "inputs": {"value": declare(value, "text")},
    "resources": {
        "backend": "python", "cpus": 1, "memory_mib": 512, "walltime_s": 60,
    },
    "outputs": ["result.txt"],
}
request = Path("private/job.json")
request.write_text(json.dumps(script), encoding="utf-8")
preview = client.request("plan", job=request)
assert preview["ok"], preview
print(preview["result"])
```

Grant trust at submission with `trust_script=True` or `--trust-script`.
A job cannot grant itself trust. Check the calculation separately because
Compute can verify the declared script output but cannot infer its science.

```python
reply = client.request(
    "submit", job=request, plan_sha256=preview["result"]["plan_sha256"],
    trust_script=True,
)
assert reply["ok"] and reply["result"]["state"] == "succeeded", reply
run = reply["result"]
output = client.root / run["run_id"] / "attempts" / run["attempt"] / "work"
assert (output / "result.txt").read_text() == "10.0"
```

## Inspect the interface offline

For follow-up calculations, selective fetch, storage and SSH see
[Reusable Compute results](compute-results.md). For the separate experimental
target see [Colab Compute](colab-compute.md). For queued CPU recipes,
registered analysis and cancellation on Linux, select a
[personal worker](worker-compute.md) explicitly.
Use local `capabilities` for supported operations and `operations` for the
installed recipe catalog and schema. `estimate` returns the offline plan.
`runs` lists retained local references. Authenticated validation, upload,
queues, sessions, cancellation, retry, reconciliation and release return
`unsupported` on the foreground local target. For versioned example
responses and errors, read `tests/fixtures/v1/responses.json` and
`tests/fixtures/v1/errors.json` under the installed `particula.remote`
package. Angle brackets mark variable fields.

## Plan a Brownian experiment from Python or local stdio

The development checkout includes a single-case shortcut for the
[tutorial distribution](../../studies/tutorials/coagulation-populations/brownian_recipe.py).
Install this checkout in editable mode. From a private working directory,
run the Python example with `python -m particula.experiments.examples.brownian`.
It pauses after planning. To reproduce the preview interactively, supply the
number median **diameter** and the dimensionless geometric standard deviation.

```python
import particula as par

experiment = par.Experiment(
    name="brownian_tutorial",
    profile="tutorial-v1",
    aerosol=par.Lognormal(
        median_diameter="160 nm",
        geometric_std=1.5,
        number_density="10000 /cm^3",
    ),
    duration="10 s",
)
experiment.add_case("coagulation_only", [par.BrownianCoagulation()])
document = experiment.to_json()
plan = par.Experiment.from_json(document).plan()
print(plan.summary)
```

The profile assumes dry, neutral spheres of density 1,000 kg/m³ in inert
air at 298.15 K and 101,325 Pa. A sample of 0.25 m³ contains 2.5 billion
represented particles. The grid spans 10 nm to 10 µm in 150 log-spaced
radii. The median radius is 80 nm. Supplying 160 nm as a radius would
multiply the mass per particle by eight.

Supply exactly one of `median_diameter` or `median_radius` in nm or m,
a GSD above one and a number density in /cm^3 or /m^3. Use s, min or hours
with a whole number of 0.1 s steps. Call `experiment.validate()` to check
the inputs without writing files. The grid requires at least four intervals
per log standard deviation and five standard deviations of coverage on
either side of both number and mass peaks. The initial mass must match
the untruncated lognormal third moment within one part per million.
These checks do not establish time or grid convergence.

Review the assumptions, handle and `plan_sha256`. The optimized native CPU
calculation takes one Brownian substep per step without forcing. Recording
every second and at both endpoints gives 11 observations. Interactive runs
are capped at this example's 2,250,000 bin-pair steps and 26,752 numeric
history bytes. A six-hour plan exceeds both. Compute applies a 60 s
foreground deadline. CPU and memory requests are advisory.

The `runnable` flag checks resource limits only. For dense populations, the
fixed 0.1 s step can lose accuracy even when integration succeeds. Faster
coagulation can also cause the calculation to fail. Use a
[simulation recipe](simulation-recipes.md) to choose a smaller step
and check convergence. Even planning must fit the recipe's 64 MiB numeric
history limit, including the final observation at a partial second.

After review, submit once and compare the initial and final number and
mass densities. Number should fall as particles combine. For this example,
the relative number loss is about 7 × 10⁻⁵ and the maximum relative mass
drift is below 5.1 × 10⁻⁸. Inspect all times in seconds before exporting to
a new directory.

```python
results = plan.run()
print(results.summary())
print(results.history.arrays["time"])
results.save("brownian-bundle")
```

Keep `.artifacts/experiments/<handle>/` private and in place. If you know
that `stale_plan` rejected the job **before reservation**, correct the
inputs, create a new plan and review it before submitting.

After a lost response, use `plan.inspect()` or reconstruct the plan in the
same directory with `particula.experiments.ExperimentPlan(handle, plan_sha256)`.
Once the submission is claimed, repeated calls only look up that attempt.
If lookup returns `not_found` after the claim, the outcome is unknown.
Inspect the same plan later. Never automatically resubmit an unknown outcome.

### Replay the exported result

Keep the reviewed `plan_sha256` and `scientific_sha256` separately. The
first verifies the exact bytes of `review.json`, including the handle,
file hashes and resource estimates. The second identifies the resolved
simulation, including the normalized aerosol. Package builds, runtime,
execution receipts and archive file hashes are separate evidence.

Use a successful export. An I/O failure can leave a partial directory.
The exporter adds `replay.py` last and refuses to reuse a directory.
For a fresh [recipe replay](simulation-recipes.md), inspect the script
and copy it with just `simulation.json` and `initial.aerosol` to a new
directory. Use the original JSON. The resolved configuration adds input
provenance and observation times that version 1 rejects as input.

In that directory, use the same Particula and numerical library versions.
Replace the placeholder with the scientific digest from the reviewed plan.

```bash
python replay.py SCIENTIFIC_SHA256
```

The script passes the digest as `expected_sha256` to
`particula.recipes.run_simulation`. A mismatch stops execution before
stepping. The script reserves a new `replay/` directory and prints the
reopened identities and times on success. Compare `replay/history.analysis`
with the exported `history.analysis` at all 11 times, including array axes
and units. Stop if any identity or array differs. For this ten-second
tutorial only, check that relative number loss lies between 7.0 × 10⁻⁵
and 7.3 × 10⁻⁵ and maximum relative mass drift stays below 5.1 × 10⁻⁸.
To check the densities in each row, divide the total bin count and the
sum of count times mass per particle by that row's sampled air volume.

### Optional stdio client

From the checkout, install `python -m pip install -e ".[mcp]"`. Return to
the private directory and run the client. It starts
`python -m particula.experiments.mcp` as a local child, loads the packaged
`brownian.json` and prompts for review before submission.

```bash
python -m particula.experiments.examples.stdio_client
```

Use `list_processes` and `describe_process` for tutorial-v1 discovery.
`validate_experiment` and `plan_experiment` take the experiment JSON object
or raw JSON text as `document`. Prefer text to preserve duplicate-key and
exact-number checks. Pass only the returned `handle` and `plan_sha256` to
`run_experiment`, `inspect_results` or `export_experiment`. Export writes
to `.artifacts/experiments/<handle>/<bundle>/` under the server's working
directory. The response supplies `handle`, `bundle` and `artifacts`, a
sorted list of file paths relative to that bundle. Paths use `/` on every
platform. No service registration, remote target, script or caller-supplied
file path is needed.

## Compare dry chamber cases

How much of the decline in airborne particle number is due to deposition?
The development checkout can run two cases from the same dry ammonium
sulfate aerosol. One case has only Brownian coagulation. The other applies
the same coagulation step followed by neutral
[spherical wall loss](../processes/wall-loss.md). Only the foreground
local target accepts the [ordered v2 recipe](simulation-recipes.md#measure-wall-deposition).
The tutorial and the v1 operation catalog are unchanged.

Use an editable checkout and a private working directory. The runnable
[Python example](https://github.com/uncscode/particula/blob/main/particula/experiments/examples/chamber.py)
and [JSON input](https://github.com/uncscode/particula/blob/main/particula/experiments/examples/chamber.json)
describe the same six-hour calculation. To compare the previews without
starting either, read the packaged JSON explicitly.

```python
from importlib.resources import files

import particula as par
from particula.experiments.examples.chamber import chamber

experiment = chamber()
source = files("particula.experiments").joinpath("examples", "chamber.json")
restored = par.Experiment.from_json(source.read_bytes())
assert restored.to_json() == experiment.to_json()
plan = restored.plan()
print(plan.summary)
```

Check these assumptions before running.

- The user supplies a dry **number median diameter** of 100 nm (50 nm
  radius), GSD 1.5 and 10,000 particles/cm³ (10¹⁰ m⁻³), with temperature
  298.15 K, pressure 1 atm (101,325 Pa) and RH `"0 %"`. Use K and Pa or
  atm. Bare humidity and nonzero RH are rejected. Use a separate experiment
  to change the number density.
- `dry_chamber_v1` assumes neutral solid spheres with illustrative density
  1,770 kg/m³, inert nonpartitioning air, no sources, dilution, forcing or
  water uptake. It distributes counts across 150 log-spaced radii from
  5 nm to 5 µm in **0.25 m³ of sampled air**.
- The well-mixed chamber has internal radius 0.5 m and wall eddy
  diffusivity 0.001 s⁻¹. Supply both explicitly in m and 1/s. To compare
  two radii, give each case its own `par.SphericalWallLoss` after
  `par.BrownianCoagulation()`.
- Each native CPU case takes 2,160 steps of 10 s. Every step has one
  optimized Brownian update and, where requested, one forward Euler wall
  update. Record every minute, giving 361 observations including both
  endpoints. All three time inputs take s, min or hours. Duration and
  record interval must span whole steps. A final partial interval is saved.

In chamber JSON, each key in `processes` is a case-sensitive alias. Start
with an ASCII letter or digit and use up to 64 characters total from
`A–Z`, `a–z`, `0–9`, `_` and `-`. For example, rename the `wall_loss` key
to `loss` and use `["coagulation", "loss"]` in the wall case. Keep the
type `wall_loss.spherical` unchanged. Every alias must be referenced.

Export uses `coagulation` for Brownian coagulation and `wall_loss` for a single
normalized wall configuration. Equivalent values such as `1 m` and
`1.0 m` share one entry. Two distinct wall configurations get
`wall_loss_1` and `wall_loss_2` in canonical JSON order of the normalized
records. This can put `10 m` before `2 m` without changing either case's
radius, process order or scientific digest.

The plan counts all work even with sparse output. The individual work cap
allows 2,400 steps on this grid. Both cases share the same schedule, so
the combined Brownian cap allows **at most 2,160 steps per case**
(97,200,000 divided by 2 × 150²). Two wall cases fit at this resolution.
More frequent records can hit the storage cap sooner. Each foreground
deadline allows for startup and verification in addition to stepping.
Neither CPU nor memory requests guarantee available resources.

| Quantity | Example pair | Per-case limit | Combined limit |
| --- | ---: | ---: | ---: |
| Brownian bin-pair steps | 97,200,000 | 54,000,000 | 97,200,000 |
| Wall bin updates | 324,000 | 360,000 | 648,000 |
| Total substeps | 6,480 | 4,800 | 8,640 |
| Numeric history bytes | 1,764,568 | 1,000,000 | 1,800,000 |
| Requested foreground seconds | 240 | 120 | 240 |

The paired scientific digest uses normalized assumptions and the two
recipe identities, independent of case labels and insertion order.
`experiment_sha256` covers the exported author document including labels
and unit choices. The private `plan_sha256` binds the bytes of
`experiment_plan.json`, including both named cases, file hashes, submission
IDs and Compute plans. Keep the handle and this digest for recovery.

Check `experiment.validate()` or `validate_experiment` for independent
input issues before planning. A runnable plan fits the resource limits.
The strict **0.013%** mass residual limit was calibrated on the six-hour
example. Other inputs can fail even when the plan is runnable. Check
time-step and grid refinement before drawing conclusions.

After review, run the pinned plan. Admission rechecks both jobs before
reserving either. `experiment.run()` makes a **new** plan each time.

```python
results = plan.run()
print(results.summary())
wall = results.histories["with_wall_loss"]
print(wall.arrays["deposited_mass_density"][-1, 0, 0] * 1e9)  # µg/m³
results.save("chamber-bundle")
```

For this example, number falls by 15.4% with coagulation alone and 22.8%
with walls. The 7.4 percentage-point difference includes the change in
coagulation as the chamber empties. The wall steps themselves remove
8.7% of initial number and 12.3% of initial mass (about 2.39 µg/m³).
Multiply deposited densities by the **chamber** volume, 4πr³/3 ≈ 0.524 m³,
only for whole-chamber totals. Each case checks the signed residual
(airborne plus deposited minus initial mass) at every saved time. Its
absolute value must stay below 0.013% of initial mass. The final residuals
are −0.0121% and −0.0108%, respectively. Check grid, tails, step and
process order again before interpreting other inputs or finer differences.

### Recover or replay the pair

Run `python -m particula.experiments.examples.chamber` for the interactive
Python example. With the optional MCP extra, use
`python -m particula.experiments.examples.stdio_client chamber` to send
the raw JSON to the same planner. Review the preview before answering
`y`. Use the same handle and digest for the stdio tools above.

If a reply is lost, call `plan.inspect()` or `inspect_results` in the
original workspace. Cases run sequentially in name order. After the
initial claim, calling `plan.run()` again only inspects. Inspection starts
no work. Keep any available run and attempt IDs for diagnosis. Check the
case state as well as the error code.

- **Unstarted** means there is neither a submission claim nor a reservation.
- **Unknown** means Compute cannot establish the outcome. The reservation
  or status may be missing or unreadable. Compute also checks the original
  `work/history.analysis` before confirming success. Damage there gives
  `unknown` with code `integrity`.
- **Failed** means Compute confirmed failure or the experiment rejected
  the attempt identity, fetched history or budget. For example, if Compute
  confirms success but the fetched `copies/<attempt>/history.analysis` is
  damaged, inspection reports `failed` with code `integrity`.

For a mass residual failure, `plan.run()` raises `ExperimentError` with
code `budget`. Its `details` give the case, first offending saved time
(`time_s`), signed `relative_mass_residual`, exclusive magnitude limit,
and signed peak residual and time. The MCP error and recovered case report
carry the same details and available IDs. For example, changing only the
initial density to 11,000 particles/cm³ gives a control residual of
−0.013007% at 21,300 s. This stops the pair before the wall case starts.

If one case is verified and the other unstarted, inspect the original plan
before deciding whether to repeat the calculation. There is no automatic
resume. Running a new plan starts again with the first case and reruns
both cases if the first succeeds.

Comparison and export require two verified histories with matching
starting state and times. Gaps are first minus second, relative to the
initial value. The control comes first when present, otherwise use case
name order.

Keep local handles private. The resolved assumptions stay in
`plan.summary` and the pair comparison in `results.summary()`. Neither
summary is bundled. The 11-file export contains `experiment.json`, one
`initial.aerosol` and `cases/<name>/` with the original `simulation.json`,
`scientific_sha256.txt`, `receipt.json` and `history.analysis`. Follow
[the replay steps](#replay-the-exported-result) twice. In each empty
directory use the bundle's `replay.py`, shared aerosol and one case's
recipe. Pass the digest from that case's `scientific_sha256.txt` as
`SCIENTIFIC_SHA256`. The top-level digest identifies the pair and cannot
verify a single recipe. Check every array, axis
and unit against its exported history, including the three wall
diagnostics in the ordered case.

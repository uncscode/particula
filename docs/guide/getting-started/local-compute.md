# Run and recover a local Compute job

Use Local Compute to run one [Brownian recipe](simulation-recipes.md) in a
fresh Python process, then recover the same result if you lose the response.
The base Particula installation supplies both the Python client and
`particula-compute`. Start in an empty directory on a private local filesystem.
Keep the same working directory throughout this example.

## Prepare two declared files

Use the installed tutorial to prepare the 0.25 m³ box. Each bin holds a
count in that sample. The recipe requests both raw counts and number density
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
method. Other backends fail before launch. This case takes 100 substeps
and records 26,752 bytes of numbers. Solver workspace and archive overhead
are additional. CPU count and memory are advisory. The supervisor applies
the wall time in seconds to the foreground process. There is no provider
charge or transfer.

Submit the reviewed plan digest. The client checks the files again before
copying and the runner checks the staged plan before execution.

```python
submission = client.request(
    "submit", job=path, plan_sha256=plan["result"]["plan_sha256"]
)
assert submission["ok"], submission
print(submission["result"])
```

For the equivalent shell workflow, use the digest printed by `plan` in place
of `PLAN_SHA256`. All commands return version 1 JSON. Errors have
`ok: false`, a code and message, and a nonzero CLI exit status.

```bash
particula-compute capabilities
particula-compute operations
particula-compute plan case/job.json
particula-compute submit case/job.json --plan-sha256 PLAN_SHA256
particula-compute lookup --target local --submission-id brownian-001
```

The scientific digest identifies the resolved simulation. The request digest
also covers the submitted file bytes, resources and expected products.
The plan binds these to the interpreter, package code, target, local owner,
retention and copy destination. A wheel hash is recorded when available in
the installer's direct archive metadata. Otherwise it is null.

## Recover and verify the history

Keep the store at `.artifacts/remote-compute/` or set the same absolute
`--root` or `ComputeClient(root)` every time. Recovery requires the same
host, OS account and resolved store. A separate store has a separate
submission namespace. After a lost response, look up your chosen submission
ID in a new process. Use both returned identifiers for all attempt reads.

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

A repeated submission of the same plan returns the existing attempt. Changing
the payload requires a fresh submission ID and approval. An `unknown` state
means the reservation has no final supervisor result. Check for a running
process before considering another submission. A failed submission includes
its reference. Use `particula-compute logs --run-id RUN --attempt ID --limit 4096`
to inspect the last 4,096 bytes. The maximum is 65,536 bytes.

Each run has a `compute-run.json` reservation and a `copies.json` record
after verification. The attempt directory holds status, logs, staged files,
outputs, a manifest and a runner receipt. Success requires a zero exit,
matching identities and hashes, the complete output set, and for recipes,
matching archive provenance, observation times and finite values. These
checks establish replay integrity. Consult the [recipe accuracy
checks](simulation-recipes.md#how-accurate-is-this-case) for the physical
error bound. An analysis archive cannot resume a checkpoint.

Fetch checks the sources and the local copy. If either is damaged, inspect
the files before proceeding. Retention and cleanup are manual. Removing
a run also removes its recovery record and duplicate protection.

## Run a reviewed private script

Only run code you have reviewed and trust with your OS account. Scripts have
full account privileges. Keep credentials and private keys out of files,
arguments, logs and outputs. The client rejects common credential markers
and starts with a minimal environment. It cannot identify every secret,
isolate code or constrain descendant processes.

This separate example multiplies 4 by 2.5. Reuse the imports and `declare`
function from the first example. Script jobs pin the current Python,
Particula, NumPy and SciPy versions. Use only the installed environment.
Pass strings as separate arguments. The working directory contains the
declared Python entry point and up to 16 text inputs. Declare one to 16
text outputs. Text files use `.txt`, `.csv` or `.json`.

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
assert reply["ok"], reply
run = reply["result"]
output = client.root / run["run_id"] / "attempts" / run["attempt"] / "work"
assert (output / "result.txt").read_text() == "10.0"
```

## Inspect the interface offline

Use `capabilities` for supported operations and `operations` for the
installed recipe catalog and schema. `estimate` returns the offline plan.
`runs` lists retained local references. Authenticated validation, upload,
queues, sessions, analysis jobs, cancellation, retry, reconciliation,
persistence and release return `unsupported`. For versioned example
responses, read `tests/fixtures/v1/responses.json` under the installed
`particula.remote` package. Angle brackets mark variable fields.

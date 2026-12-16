# Test shared recipe admission offline

Use `shared-test` on Linux to check whether a registered CPU recipe fits
the submission rules and to rehearse interrupted transfers and recovery.
It uses a synthetic caller and a local database. No SSH connection, account,
worker, scheduler, provider or GPU is required. Execution is disabled on this target. See the separate
[isolated local CPU queue](shared-local.md) for real recipe outputs.

**An admitted case has never run.** Every product, including one labelled
`history.analysis`, is a synthetic JSON marker. Never pass it to an archive
reader, use it for science or report completion from this protocol.
For a real local calculation, use [Local Compute](local-compute.md).

## Check a recipe without running it

Prepare the [two declared files and job](local-compute.md#prepare-two-declared-files)
for the 0.25 m³ Brownian box in a private directory. Keep both output names
in the illustrated order. Choose a fresh, private store outside `case/files`
and retain its absolute path for recovery. Use synthetic data only.

```bash
ROOT="$PWD/protocol-test"
particula-compute capabilities --target shared-test --root "$ROOT"
particula-compute operations --target shared-test --root "$ROOT"
particula-compute plan case/job.json --target shared-test --root "$ROOT"
particula-compute validate case/job.json --target shared-test --root "$ROOT"
```

The plan resolves the science offline. Expect 11 rows, 100 substeps,
2,250,000 bin-pair steps, 26,752 numeric history bytes and an estimated
3,043,016 bytes of working memory. The simulation digest covers the
resolved recipe and input content. The plan digest also
covers raw input hashes, roles, resources, products, installed versions,
recipe and admission code, catalog, limits, endpoint, owner, submission ID
and the local retention and cost terms. Validation separately checks the
metadata, parent access and available quota with the command. It cannot
certify unseen bytes or reserve capacity.

Check that the plan and validation agree on `plan_sha256`. Substitute
that approved value for `PLAN` in both commands. For every job kind,
`upload` rechecks the approval, reads the declared files and repeats the
scientific estimate. A digest from metadata validation alone cannot skip
these checks. If they fail, the client reserves no ID and sends no files.
Once they pass, the client records the plan locally against the endpoint,
owner and submission ID **before the first transfer**. A different valid
plan under that ID gets `conflict` even while the first upload is in progress.

```bash
particula-compute upload case/job.json --target shared-test --root "$ROOT" --plan-sha256 PLAN
particula-compute submit case/job.json --target shared-test --root "$ROOT" --plan-sha256 PLAN
particula-compute lookup --submission-id brownian-001 --target shared-test --root "$ROOT"
```

Keep the client and service databases together in `$ROOT/shared-test`.
Both retain their mappings until the fixture store is removed manually.

- **Interrupted upload** — Repeat `upload` with the original job, files,
  root and plan digest. The client reuses published artifact IDs and resumes
  partial transfers. Expiry of a partial transfer leaves the local plan
  reservation in place. Only after every file is verified does the client
  save all bindings and the request digest together. An unfinished upload
  cannot be submitted and does not create a run for `lookup`.
- **Lost submission reply** — Use `lookup` with the original submission ID.
  Repeating the exact request also returns the original reservations.
  The request digest covers the plan digest and exact artifact IDs. The
  command checks those bindings during admission and again on later
  `begin` calls.
- **Changed work** — Use a fresh submission ID and review a new plan.

On submission, the client rechecks the bytes and the command independently
resolves every case before recording any new attempts.

## Inspect one attempt

Take `RUN` and `ATTEMPT` from the same entry in `result.runs`. Inspect the
manifest before selecting a marker. Fetch verifies the manifest digest,
length, type, content hash and identity and returns the marker inline.

```bash
particula-compute status --run-id RUN --attempt ATTEMPT --target shared-test --root "$ROOT"
particula-compute logs --run-id RUN --attempt ATTEMPT --limit 32 --target shared-test --root "$ROOT"
particula-compute outputs --run-id RUN --attempt ATTEMPT --target shared-test --root "$ROOT"
particula-compute fetch --run-id RUN --attempt ATTEMPT --only summary.json --target shared-test --root "$ROOT"
```

Synthetic logs contain a fixed message. A short `--limit` returns its text
tail, so the first visible word may be incomplete.

The equivalent Python client uses `ComputeClient(root).request(operation,
target="shared-test", **options)`. Use underscores for option names and
a list for `only`. Neither surface accepts a profile, identity override,
script, shell options, package installation, persistence or execution.

## Recover from a refusal

Read `error.code` in the v1 response. Keep the original root and submission
ID when recovering the same work.

| Code | Recovery |
| --- | --- |
| `invalid`, `unsupported` | Check the job schema, registered operations and target capabilities. Shared execution is unavailable. |
| `stale_plan`, `conflict` | Restore the original approved inputs and digest. For changed work, plan under a new submission ID. |
| `input_changed` | Verify the bytes, parent attempt, digest and status. A cancelled parent cannot supply a new analysis. |
| `identity`, `denied` | Check the store, owner, attempt and required grants. Stop if they do not match. |
| `not_found` | Check the ID and finish the original upload before submitting. Only admitted requests have run records. |
| `expired` | Repeat the same upload to obtain a fresh handle for unfinished bytes. |
| `quota` | Check the per-owner limits and workload estimates below. Let partial transfers expire or reduce the job and plan again. |
| `local_io`, `unavailable` | Check local files, store access and attempt status. After restoring access, use `lookup` for an uncertain submission. |

## Test another registered workload

Use the [installed recipes and operation schemas](simulation-recipes.md).
All jobs use v1, one CPU, backend `numpy` and the registered native CPU
method. Simulation jobs accept one discrete Brownian or isothermal water
process with a v1 aerosol. Keep SI units, bin counts, represented volume
and ordered gas species intact. Use public gas names both in the aerosol
and in the isothermal process parameters. Planning and upload reject labels
that look like credentials. The command also checks each file independently
at `finish`. There is no method or device substitution.

For isothermal water on either shared target, record `gas_concentration`,
`particle_population` and `particle_masses`. The resolved recording also
includes `volume` automatically. These fields are needed to check vapor and
particle water at each sample. Planning, upload and admission reject an
incomplete simulation or sweep. Metadata-only validation cannot check
file contents. Correct the recording and approve the new plan before
transferring any bytes.

- For a sweep, change job `kind` and the JSON recipe declaration's `type`
  to `sweep`. Supply the v1 matrix as the recipe file and retain the aerosol.
  Every row is resolved against the same bytes. The base must be a valid
  simulation. Each row replaces its step count and time step, so shared
  work limits apply to the expanded rows and their totals. The response
  lists one run and attempt per case in matrix order. A rejected row
  rejects the matrix.
- For a child, use a separate bundle, fresh submission ID, `kind: analysis`,
  `inputs: {}` and `outputs: ["histogram.json"]`. Declare one recipe file
  of type `analysis` containing the registered v1 `size.histogram` request.
  Set the job's `parent` to an object with `run_id`, `attempt` and the
  history marker's `sha256`. Repeat that digest as `parent_sha256` inside
  the recipe. Offline `plan`, `estimate` and the client's `upload` compare
  the two digests. Metadata-only `validate` cannot check the recipe contents.
  Request at least 337 MiB. Choose an existing zero-based row and increasing
  radius edges in metres. Plan, validate and upload again, then use `analyze` in
  place of `submit`. This tests parent selection and recorded field
  requirements only. No physical histogram is computed.

## Protocol and limits

The restricted SSH command handler accepts only the exact original command
`particula-admission-v1` on an already authenticated channel. The offline
client passes binary streams in memory and uses a fixed synthetic principal.
The transport supplies the principal separately from request data. A
trusted mapping assigns an owner, allowed operations and optional
operation-specific grants on exact IDs. Bind and parent permissions are
separate from read and cancel permissions. Discovery lists only owned runs
and finalized uploads. The latest 4,096 audit entries record time, mapped
owner, operation and outcome without request bodies. A failed success audit
rolls back the transaction. If the command cannot log a refusal, it still
returns the original error code without database details. There is no listener,
deployment setup, live authentication test or isolation qualification.

Send one UTF-8 JSON line plus EOF per command. The response is one v1
Compute envelope. For example, the metadata discovery frame is

```json
{"schema_version":"1","operation":"capabilities","args":{}}
```

Wire jobs omit local filenames. `validate` takes `job`. For each role
(`recipe` or `aerosol`), `begin` takes `job`, `role` and `plan_sha256` and
returns an upload ID and next byte offset. Send `chunk` with `upload_id`,
`offset` and base64 `data`. Use `finish` with `upload_id` for a random,
immutable artifact ID after validation. Repeating `begin` resumes the same
owner, plan and role. Repeating `finish` returns the same finalized ID.
Partial uploads expire 600 seconds after creation. The next successful
request reclaims their space. Admission immediately expires unfinished
uploads for that owner and submission ID, including those awaiting
`finish`. Published artifacts keep their original IDs.

Supply `job`, `plan_sha256`, role-to-ID `bindings` and `request_sha256` to
`submit` or `analyze`. Hash the JSON array `[plan_sha256, bindings]` with
SHA-256 using sorted keys, compact separators and ASCII escapes. Use
`run_id` and `attempt` for every attempt operation. Wire `logs` also takes
`limit`. Wire `fetch` takes one manifest `artifact_id`, `sha256` and byte `offset`
per chunk. The CLI handles these frames and rejects unsupported operations.

| Boundary | Maximum or required value |
| --- | --- |
| Request and reply | 65,536 bytes each including newline, one frame per command |
| Transfer | 16,384 decoded bytes per chunk, 4,096 log bytes |
| JSON | 65,536 bytes per local job or recipe, strict keys and finite values |
| Aerosol | 1 MiB stored and 1 MiB expanded, exactly 12 members from the simple ZIP writer, stored or DEFLATE, no extras or comments |
| Arrays | One box and material, 4–1,024 bins, 1–128 gases, little-endian float64 and boolean partitioning mask |
| Parser process | 1,536 MiB address space, 8 CPU seconds, 15 seconds elapsed, 65,536 bytes per written file, core dumps disabled |
| Per owner | 32 partial or complete artifacts, 4 MiB declared storage, 16 retained runs including cancellations |
| Per request | 8 cases, 10,000 substeps, 100 million bin-pair steps, 4,096 rows, 16 MiB numeric output in total |
| Resources | 1 CPU, 1–300 seconds per case, 64–1,024 MiB requested memory |
| Histogram | 2–4,097 nonnegative edges, one accessible parent with population, masses and volume |

The simulation estimate charges eight state copies and five numeric
histories per case to allow for overlapping row buffers, stacked arrays,
copies and serialization. For Brownian coagulation add 128 bytes per squared
bin count per case, equivalent to 16 dense float64 matrices. The sum across
all cases must fit the requested memory.

Histogram planning and admission both charge 337 MiB without reading a
parent archive. This allows two 128 MiB buffers for the parent snapshot
and decoding, five copies of the maximum 16 MiB numeric history and 1 MiB
for histogram work. The allowance also covers the reader's temporary
128 MiB plus one byte allocation even for a small parent. These synthetic
admission estimates do not guarantee runtime capacity.

To close the test, use `cancel` with the same target, root, run ID and
attempt. Verify that `status` now reports `cancelled`, that retrieval is
unavailable and that `lookup` still identifies the original attempt.
Cancelling a parent prevents new analyses. For an already admitted child,
repeating the exact `upload` reuses its published artifact ID and repeating
`analyze` returns the retained child. Both require continued access to the
same parent attempt and bound inputs.

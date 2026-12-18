# Private finite Brownian integration

The [physical comparison](../sd-g2/report.md) measured one fixed box against
an individual-particle continuous-time reference. The comparison passed for
the specified means. The separate [replay](replay.py) tests whether the
library prototype reproduces the measured algorithm on selected paths.

## Domain and limitations

Use exactly 4,096 neutral 10 nm A particles and 4,096 neutral 20 nm B
particles. Both materials have density 1,400 kg/m³. Alternate the pure
records, all of weight 1, 2 or 4, at 10¹³ members/m³. Supply positive
zero for unused mass lanes and neutral charge. Hold air at 293 K and
101325 Pa. Advance by 1.25 or 0.625 s up to 40 s from initialization.
Only 20 and 40 s have physical mean comparisons. At 40 s the estimated
mean number error was −0.33% to −0.42% for 32 passes and −0.195% to −0.224%
for 64 passes. The test detected systematic time-step bias even within
the specified tolerances.

This prototype is for regression work. It does not register a strategy,
change an existing process, or expose a supported API. There is no
evidence here for physical variance, tail frequencies, composition inside
the largest size bin, longer times, other initial populations, other
devices or coupled processes. The comparison concerns a stochastic model.
No laboratory data were used.

## Private contracts

The [host implementation](../../particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py)
requires an explicit sampler, backend and stable integer box ID. It uses
the same host transport, grouping and admission as the study. For
`sampler="pcg64"` an ID selects a
PCG64 stream within a given initial weight and schedule. Reusing the ID
replays the stream. IDs 0 through 255 reuse the scored streams in each
weight and schedule. Predeclare a disjoint ID range for new studies.
Replaying these paths adds no independent observations.

The [Warp kernel](../../particula/gpu/kernels/_super_droplet_window.py)
evaluates selected pair rates and probabilities and performs disjoint
updates on CUDA. Matching, ticket generation, validation and returned
state are on the host. The NumPy path uses the existing collection rule.

Each input checkpoint retains its own clock, ID, schedule, RNG state,
counts and ordered two-species masses. Snapshots own their arrays.
A batch returns only after every box succeeds. Callers continue with
the returned checkpoints and can retry from their original inputs on
failure if the device context remains healthy. These trusted
in-memory objects detect accidental changes.
They do not implement persistent restart for a new public process.
The compatibility check resumes a pre-existing native CPU checkpoint.

Continue with the returned window. Inspection snapshots and their
copies cannot initialize a fresh window, even when every ticket rejected
and the arrays are unchanged. Independently reconstructed inputs carry
no history. The caller must ensure that new inputs represent a fresh box.
On CUDA, leave floating-point fusion enabled and fast math disabled.
Changing either module option invalidates continuation. As with device
selection, keep the configuration fixed during execution. The driver,
debug mode and CUDA output format are outside the identity check.
Recheck the pinned fingerprints before relying on a changed toolchain.

The separate `sampler="supplied"` fixture path accepts a NumPy
permutation of all active indices and one fp64 ticket per adjacent pair.
It has its own law identifier and no RNG. Both paths bind the runtime,
backend, clock and box to the saved state. Neither accepts checkpoints
from the other. The [CPU tests](../../particula/dynamics/coagulation/particle_resolved_step/tests/brownian_window_test.py)
exercise a tie followed by unequal collection without pinning a Python
or NumPy version for that fixture. Continuation is local to one runtime.
An empty batch does no work.

## Exact replay

Before integration, the study used the package and G1 from
`7f42fb97be` with the [G2 sources](../sd-g2/SHA256SUMS) to recapture
trajectory zero of each fine setting. Both recorded observations and
CUDA work summaries matched the scoring journal. The journal contained
only path summaries. The per-pass outputs were captured during replay.

[Compact fingerprints](fingerprints.json) derive solely from that
pre-integration archive (scored.json SHA-256
`c156ce9e5984474a86fd835f7465e9cbd0691689bbd2f309d8b489e386162688`).
Each digest covers the time-ordered array of pass records, retaining
the rate fingerprint of the chosen backend and all common fields.
The replay hashes sorted-key compact JSON encoded as UTF-8.
Never regenerate expected values from the implementation being checked.

Use Python 3.12.12, NumPy 2.3.4, Warp 1.11.1, pytest and the project
dependencies on a host with an RTX 5060 at cuda:0. From the repository
root, with the active environment and assertions enabled, run this
opt-in check in a foreground GPU job with an available time reservation.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH="$PWD" python -B -Werror studies/sd-g3/replay.py
```

The original host also ran with the sealed local archive root as the
optional argument. This verifies the full manifest, compares individual
steps and resumes a pre-integration native CPU checkpoint. The compact
check omits that legacy checkpoint and the private journals. A missing
device or runtime mismatch leaves pinned replay unverified.

## Observations

Both backends matched their own rate and probability fingerprints and
the common ordered states, schedules, acceptances, transfers, bounds,
clocks and RNG state across 288 passes each. All six paths per backend
also matched after resuming at 20 s. A heterogeneous pair rejected a
ticket exactly at its probability and accepted its predecessor. The
two-box test injected failure after the second box consumed its draws,
then checked reordering and retry. Checking exact payloads caught changes
that aggregate statistics can miss. A separate reconstruction of box
ID 1 checked its first permutation, tickets and resulting stream against
the seed formula. The replay also rejected changes to both CUDA options.

An injected host exception between the count and mass readbacks of
box two discarded both staged results. After synchronization, a retry
matched the clean run. This does not test recovery from a lost device.
In the archive run the native CPU process identity,
ordered arrays and random stream matched the original checkpoint replay.

The replay is opt-in. Routine tests include only small input and
checkpoint checks, supplied CPU steps, a fixed rate and bound, and
tickets immediately below, at and above the local acceptance threshold.
The exact PCG64 payload test skips outside the pinned runtime. Other
checkpoint tests isolate the runtime check to exercise continuation in
ordinary CI without promising bitwise equality across versions.
No throughput or portability claim follows from these checks.

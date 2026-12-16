# Fixed steps for super-droplet coagulation

**Both analytical cases met the development tolerances at all four
fixed steps.** At 32 passes, the private CPU sampler still lost too many
particles under a constant kernel. The mean number error was −0.437%,
with a simultaneous 95% interval from −0.625% to −0.249%. The bias is
detectable and within the ±1% requirement. At 256 passes the estimate
was −0.028%, with an interval spanning zero.

This result on 16 December 2026 applies to the tested steps with a
0.25 probability guard. The largest bound reached only 0.1382. The
experiment leaves the original negative result intact and establishes
neither a general ceiling nor Brownian accuracy.

## A fixed step separates admission from accuracy

The [first experiment](super-droplet.md) tied the starting step to the
probability ceiling. All four constant-kernel schedules lost too many
particles at that step. Recomputing a bound protects a probability draw.
It cannot replace opportunities for a second collision within a long
step. The [new protocol](super-droplet-refinement-protocol.md) separates
the two choices. Hold the guard at 0.25 and give each law 32, 64, 128
and 256 equal passes to its own endpoint.

Use the same 1 m³ box, initially containing 2²³ water droplets. At the
main resolution each of 512 groups occupies four records, each with
4096 identical members. With mean volume X₀ and material volume fraction
L = N₀X₀, the constant kernel K = bX₀ reaches KN₀t = 1 at 666.6642 s.
The additive Golovin kernel b(xᵢ+xⱼ) reaches bLt = 0.1 at 66.6664 s.
Thus the two 32-pass steps are 20.83326 and 2.083326 seconds. Both
halve three times. The continuum number fractions are 2/3 and
exp(−0.1), and the second moments in units of N₀X₀² are 3 and
2 exp(0.2). See the [analytical derivation](super-droplet-protocol.md#independent-solutions-and-decision)
for the two independent spectrum calculations.

Each of 512 new seeds starts afresh on every grid. The intervals
measure uncertainty in the means for this finite initial inventory.
They include neither variation in the initial population nor the
fluctuations of an individual-particle collision process. The
[finite-box comparison](super-droplet.md#what-a-single-pass-can-represent)
explains why those differ.

## The closest comparison was between two constant-kernel steps

At 2048 records the 32-pass constant-kernel estimate was 0.409 percentage
points below the 256-pass estimate on the continuum scale. Its paired
interval ran from −0.646 to −0.172 points. This was the closest any
interval came to its allowed limit. For Golovin the largest fraction
of a limit came from the same two steps for the second volume moment.

The table shows the signed mean number error as a percentage of the
continuum value. The last two columns give the largest absolute interval
endpoint among **all 20 observables**, divided by its tolerance. A value
above 1 would fail. Each time comparison subtracts the matching 256-pass
trajectory before averaging.

| Law | Passes | Max bound | Number error | Against continuum | Against 256 passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Constant | 32 | 0.03123 | −0.437% | 0.625 | 0.646 |
| Constant | 64 | 0.01562 | −0.188% | 0.377 | 0.379 |
| Constant | 128 | 0.00781 | −0.057% | 0.240 | 0.219 |
| Constant | 256 | 0.00390 | −0.028% | 0.207 | — |
| Golovin | 32 | 0.13819 | +0.009% | 0.212 | 0.214 |
| Golovin | 64 | 0.07381 | +0.035% | 0.196 | 0.201 |
| Golovin | 128 | 0.03746 | +0.008% | 0.188 | 0.176 |
| Golovin | 256 | 0.01528 | −0.019% | 0.175 | — |

All 6144 trajectories completed their 1015808 passes. There were no
guard, conservation, deficit, arithmetic, ticket or resource failures.
Peak cumulative relative material drift was 2.22 × 10⁻¹⁶. The native
control collected three members on a successful ticket at probability
0.07 and rejected a proposed 0.28. Both independent spectrum calculations
and the other [controls](super-droplet-refinement-protocol.md#fixed-inputs-and-controls)
passed.

The simultaneous multiplier was 3.708276 from 4096 whole-seed resamples.
All 360 standard errors were positive, with a minimum of 0.000238 in
tolerance units. The [full intervals](https://github.com/uncscode/particula/blob/main/docs/data/coagulation/super-droplet-intervals.csv)
give signed means, original sample standard errors and limits in these
units. Multiply by 1%, 1% and 3% for relative number, area and second
moment errors, by 0.01 for the absolute water-tail difference and by
0.02 for the CDF differences. CDF indices 1 through 8 follow the
[finite edges in increasing order](super-droplet-protocol.md#independent-solutions-and-decision).
The absolute comparisons use the continuum target. The four resolution
diagnostics contribute to the simultaneous multiplier.

## Splitting records reduces hidden encounters

At 256 passes each additional split preserves the physical inventory
and step length. The omitted fraction measures the share of the final
instantaneous collision rate hidden within records. More records reduce
that share for both kernels. The intervals on number at these resolutions
overlap, so the change in omitted rate alone gives little guidance on
the size of the number error.

| Records | Constant omitted | Golovin omitted | Constant empty overflow | Golovin empty overflow |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 0.22588% | 0.18708% | 15/512 | 95/512 |
| 2048 | 0.05645% | 0.04678% | 0/512 | 0/512 |
| 4096 | 0.02822% | 0.02339% | 0/512 | 0/512 |

Overflow means volume above 8X₀. All trajectories had water above the
lower 40 µm radius threshold, and every other main grid also populated
overflow in every run. The empty upper bins at 512 records illustrate
why mean agreement cannot establish rare-event accuracy. The
[cohort table](https://github.com/uncscode/particula/blob/main/docs/data/coagulation/super-droplet-refinement.csv)
records the guard, steps, work, peak drift, minimum final effective size,
mean omitted fractions and empty-bin counts.

The result supports only development of independent references and
pilots for a possible Brownian comparison. Use 0.25 solely for admission,
with a half-guard starting criterion of 0.125 in pilot planning. Each
cell needs its own feasibility and refinement checks. Any transfer
requires the [corrected pairing rules](super-droplet.md#brownian-correction)
and separately signed `brownian-v2` custody binding this protocol digest,
the schedules and independent candidate and reference manifests. Use
distinct collision labels for the fixed-population pilots. No Brownian
pilot, reserved stream or physical score was generated.

## Reproduction and evidence

From the repository root in a full Git history containing this report,
locate the first revision with the tested exporter. Later documentation
edits can leave that revision unchanged. After a rebase or squash, the
located revision is suitable only if its package still matches the
pre-study runtime. The following check prints the revision only on a
match. If it fails, stop. Otherwise use a clean checkout of the printed
revision for the commands below.

```bash
(
  set -euo pipefail
  revision=$(git log --reverse --format=%H -S 'def publish_refinement_tables(' -- scripts/super_droplet_study/refinement_table.py | sed -n '1p')
  if [[ -z "$revision" ]]; then
    echo "Study revision missing. Check the Git history." >&2
    exit 1
  fi
  if ! git diff --exit-code --quiet 7af2bab8e29e195ca34908c927687a78e7657bfe "$revision" -- particula; then
    echo "Cannot verify an identical Particula package at $revision. Stop reproduction." >&2
    exit 1
  fi
  printf '%s\n' "$revision"
)
```

For independent reproduction, use the
[study scripts](https://github.com/uncscode/particula/tree/main/scripts/super_droplet_study)
with Bash on Linux x86-64, Python 3.12.12, NumPy 2.3.4, SciPy 1.16.2
and the project test dependencies. The launcher requires the verified
manifest and a new directory. The timeout covers controls, trajectories,
one simultaneous bootstrap and the archive check.

```bash
(
  set -euo pipefail
  mkdir -p .artifacts
  out=.artifacts/fixed-steps
  digest=cfd876d58f59cf3dbb58675aa23106683fb0249b18c99a9c030c0d29558475d2
  timeout --signal=KILL 1750s bash scripts/super_droplet_study/run-refinement.sh "$out" "$digest"
)
```

To check the saved archive alone, use the same environment and
single-threaded reductions. The exporter rebuilds the paired statistics
and the decision from the raw rows and stored bootstrap maxima.

**Use a private output directory with exclusive write access throughout
publication.** No other process may modify, move or replace the directory
or its contents. Cleanup checks the file's inode and unlinks the file in
separate operations.

The exporter verifies and renders both tables in memory before creating
either file. With exclusive access, it refuses existing destinations and
cleans up files created by the attempt on ordinary reported write errors
or conflicts. Resolve any conflict before retrying. The two files are
published separately. An interruption can leave partial files, so inspect
the directory before retrying.

```bash
(
  set -euo pipefail
  export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  export OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
  out=.artifacts/fixed-steps
  python -Werror -m scripts.super_droplet_study.refinement_table "$out"
  diff docs/data/coagulation/super-droplet-refinement.csv "$out/grid.csv"
  diff docs/data/coagulation/super-droplet-intervals.csv "$out/intervals.csv"
)
```

The one-worker run took 903.134 s including controls and audit.
The study process peaked at 363568 KiB of address space and 167064 KiB
resident. Including the earlier 32.646 s gives 935.780 s of the 1800 s
allowance. Raw rows, results and two logs used 6447620 bytes. With the
earlier 1288760 bytes and the two new tables, this totals 7790371 bytes
of the 1 GiB allowance.

The SHA-256 hashes identify this run. Binary64 reductions can differ
across installations. The archive check verifies the saved multiplier
against the recorded maxima without regenerating the random weights.
A separate calculation using the transform series and the saved maxima
reproduced all interval endpoints within 2.6 × 10⁻¹⁴ tolerance units.

| File | SHA-256 |
| --- | --- |
| Protocol | `a2d6eb8d3dbe0c50f83d782130c7905c103a5e2feef4072bcad5bdc07bc6ce3a` |
| refinement.sha256 | `cfd876d58f59cf3dbb58675aa23106683fb0249b18c99a9c030c0d29558475d2` |
| trajectories.jsonl | `c76a3bb168b398bbfda41bdf6689e1e04a89065099910ce46359d182c62e8b27` |
| results.json | `7a9f4a6a24b01953d2cbe1d15e3b9c208ad1a28cb7a0fc5354ad56f954d3af13` |
| grid.csv | `bacd02a8cb10808010edd22826613928a8df5863a44cc291b569690b490b7aff` |
| intervals.csv | `847ece9fa3ff277780a754a20b3b3ee880673473b86f497c715b980a52d378bc` |

# Super-droplet timestep refinement

**None of the four probability ceilings passed both analytical cases.**
With a constant kernel, the private CPU sampler lost too many particles
at every proposed starting step. Only the ceiling of 1 passed for
Golovin. Three trajectories exceeded the bounds at 0.1 and 0.25, and
the water-tail comparison at 0.5 was inconclusive. Refinement reduced the
large number errors, but even the finest constant-kernel estimate had
a simultaneous interval extending beyond the 1% limit. The Brownian
comparison remains on hold pending an amended study with the same
accuracy requirements. There is no recommended ceiling or physical
validity claim.

This development experiment used the
[protocol frozen before the runs](super-droplet-protocol.md) on
16 December 2026. Each of 32 collision streams started from the same
finite inventory. The study tests a numerical method against two
solvable equations. It does not measure physical fluctuations, prove
a convergence order or use qualification populations.

## Admission did not control number error

Read each row from left to right as three successive halvings of h.
Entries are signed percentage errors in mean number relative to the
continuum at 666.6642 s for the constant law and 66.6664 s for Golovin.
The initial h is the endpoint divided by the starting pass count.
Repeated step sizes share random inputs and are not extra replicates.

| Law | Ceiling | Starting passes | h | h/2 | h/4 | h/8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant | 0.1 | 10 | −1.346 | −0.809 | −0.368 | −0.426 |
| Constant | 0.25 | 4 | −3.341 | −1.750 | −0.890 | −0.349 |
| Constant | 0.5 | 2 | −8.355 | −3.341 | −1.750 | −0.890 |
| Constant | 1 | 1 | −24.961 | −8.355 | −3.341 | −1.750 |
| Golovin | 0.1 | 32 | 2 rejected | +0.003 | −0.100 | −0.005 |
| Golovin | 0.25 | 13 | 1 rejected | −0.166 | −0.075 | −0.093 |
| Golovin | 0.5 | 7 | −0.082 | −0.104 | −0.155 | −0.118 |
| Golovin | 1 | 4 | −0.070 | −0.050 | −0.258 | −0.101 |

The 95% simultaneous multiplier from complete seed blocks was 3.8515.
At 10 passes the constant number error was −1.346 ± 0.819 percentage
points. At 80 passes it was −0.426 ± 0.837 points. The last interval
includes both zero and errors below −1%. Resolving this uncertainty
would require more information. It cannot rescue the starting grid.

**Post hoc explanation.** With a constant rate, a frozen pass uses the
larger population at entry throughout the interval. To quantify the
resulting bias in ideal arithmetic, let z = W/W₀ and take m equal
passes to KN₀t = 1. Since the largest weight cannot grow above W₀/2048,
Σwᵢ² ≤ W₀W/2048. The conditional mean next z is at most
f(z) = z − z(z−1/2048)/(2m). This function is increasing and concave on
[0,1], so Jensen's inequality lets us iterate f from 1 to bound the
unconditional mean. For 1, 2, 4 and 10 passes the upper bounds are
0.500244, 0.609543, 0.641690 and 0.65741418. Even the last is at least
1.3878% below the continuum 2/3. This is a bound on the expected value,
not on an individual pilot mean. It does not rule on finer grids.

Golovin's maximum pair volume can increase during a trajectory. At
h = 2.083326 s and ceiling 0.1, seeds 121612 and 121628 failed after
30 and 25 completed passes, with new limits 1.970473 and 1.948483 s.
At h = 5.128186 s and ceiling 0.25, seed 121620 failed after seven
passes with limit 5.126864 s. Each failure invalidated its entire cohort.
All finer cohorts ran from the initial state. At 0.5 the 14 versus 56
pass water-tail difference was −0.201 ± 0.891 percentage points,
unresolved against ±1 point. The ceiling-1 Golovin grid met the
development bands, reaching a maximum admission bound of only 0.6834.
That result does not transfer to the constant grid.

In 1152 attempted trajectories there were 37585 completed passes, three
ceiling rejections, zero ticket-floor or work-cap failures and zero
conservation or deficit failures. The largest cumulative relative
material drift was 2.22 × 10⁻¹⁶ to three significant figures. No rejection
was redrawn.

## What a single pass can represent

For slot counts wᵢ, total W and air volume V, the constant-kernel
expected loss per frozen pass is Kh(W²−Σwᵢ²)/(2V). The full finite
system has instantaneous rate KW(W−1)/(2V). At counts 7 and 3,
Kh/V = 0.01 gives probability 0.07 and three mergers on success,
hence 0.21 expected loss. The full rate times h is 0.45. The other
24 of 45 pairs are within slots. This comparison concerns instantaneous
rates, before any rate change following an event.

A second control expands every individual pair for weights (6,6,3)
and volumes (1,2,4) in mean-volume units. Integrating the native pass
over all six permutations gives losses 0.072 and 0.306 for constant
and additive kernels at bX₀h/V = 0.001. Hidden rate shares are 33/105
and 114/420. Collecting the first two slots splits the products into
two groups of three. Both hidden shares become 1/4. A single occupied
slot hides the entire rate when it contains multiple members.

For comparison, in an ideal finite Golovin box every individual volume
occurs in W−1 unordered pair sums. The total rate is therefore bL(W−1)
by volume conservation. W−1 follows a linear death process and has a
binomial distribution with W₀−1 trials and survival probability exp(−u).
At u = 0.1 the physical number fraction has mean 0.90483743 and standard
deviation 0.00010131. This finite-box calculation is a separate diagnostic.
The pilot intervals measure sampling error of the weighted means.

At fixed inventory, splitting the 512 initial groups across more records
reduced the final mean omitted rate, but did not reliably reduce number
error. These controls use exactly the same h within each row group.

| Law and passes | Records | Omitted rate | Number error |
| --- | ---: | ---: | ---: |
| Constant, 8 | 512 | 0.2256% | −1.299% |
| Constant, 8 | 2048 | 0.0564% | −1.750% |
| Constant, 8 | 4096 | 0.0282% | −1.828% |
| Golovin, 32 | 512 | 0.1875% | +0.138% |
| Golovin, 32 | 2048 | 0.0467% | −0.101% |
| Golovin, 32 | 4096 | 0.0234% | −0.060% |

At 512 records, 2 of 32 constant-kernel trajectories and 7 of 32
Golovin trajectories ended with no water above 8X₀. Every completed
trajectory at 2048 and 4096 records populated that overflow bin.
All completed trajectories contained water above the lower 40 µm
radius threshold.

## Spectrum and normalization

[Shima et al. (2009), §§5.1.3–4 and Fig. 2a](https://doi.org/10.1002/qj.441)
give the matching scheme and exponential-volume Golovin benchmark.
Their plot smooths mass per log radius, 3ρx²n(x). We integrate on fixed
volume bins, use a smaller box and restrict each pair to one collection.
[Wang, Yu and Peng (2020), equations 20, 21 and 23](https://doi.org/10.1080/02786826.2019.1711358)
give the two analytical densities. With N₀ = 2²³ m⁻³ and R₀ = 30.531 µm,
L = 1.0000036778918512 × 10⁻⁶, corresponding to about 1 g/m³.
We use this unrounded volume fraction and b = 1500 s⁻¹ for volumes,
equivalent to 1.5 m³ kg⁻¹ s⁻¹ for water masses.

The normalized reference moments (number, area, material volume, second
volume moment) are (1, 0.902745, 1, 2) at entry, (2/3, 0.788621, 1, 3)
for constant and (0.904837, 0.863324, 1, 2.442806) for Golovin at their
endpoints. Independent transform inversion and density integration agreed
within 1.2 × 10⁻¹⁵ per bin. Quadrature refinement changed a bin by at
most 6.5 × 10⁻¹⁴. Conditional-mean initialization preserved number and
mass, with +0.00198% area and −0.1055% second moment errors. Its largest
mass CDF error was 0.00302 because no initial group mean exceeded 8X₀.

Compare fractions of initial water mass in each bin below, including
overflow. The simulations use 2048 records at the smallest tested h for
each law (80 and 256 passes). Each row ends at the stated x/X₀ inclusive.
The 40 µm row ends at (40/30.531)³. The sum of the next three rows
gives water above the threshold.

| Upper edge | Constant exact | Constant mean | Golovin exact | Golovin mean |
| --- | ---: | ---: | ---: | ---: |
| 0.125 | 0.003285 | 0.003220 | 0.006458 | 0.006427 |
| 0.25 | 0.009153 | 0.009086 | 0.017184 | 0.017091 |
| 0.5 | 0.032187 | 0.031999 | 0.055980 | 0.055843 |
| 1 | 0.099680 | 0.099434 | 0.150704 | 0.152240 |
| 2 | 0.240635 | 0.239332 | 0.288101 | 0.286124 |
| 40 µm radius | 0.056974 | 0.055490 | 0.057476 | 0.056919 |
| 4 | 0.303314 | 0.304324 | 0.256346 | 0.257986 |
| 8 | 0.224196 | 0.228271 | 0.147544 | 0.147132 |
| Overflow | 0.030577 | 0.028844 | 0.020207 | 0.020241 |

At these steps the second moment errors were +0.246 ± 1.501% and
+0.191 ± 1.348%, respectively. Discarding overflow would fail the
3% second moment check on both reference spectra. Other fast controls
detect doubling the clock, using the even-slot factor on odd populations,
and exchanging two material labels while keeping bulk inventories fixed.

<a id="brownian-correction"></a>

## Correction to the reserved Brownian design, 16 December 2026

The [original protocol](super-droplet-protocol.md) and its
`protocol.py` stream function are historical. **Do not use the original
Brownian instructions for qualification.** They included record count
and allocation in the population and bootstrap keys. That would change
the physical inventory across variants and break the intended pairing.
This correction supersedes those instructions. It specifies requirements
for a future freeze, without authorizing a score.

The [pairing coordinates](https://github.com/uncscode/particula/blob/main/scripts/super_droplet_study/pairing.py)
describe identities only. For both pilot and scoring phases, group
variants by distribution shape and initial physical count W. Within each
group the same replicate ID identifies one physical inventory, shared
across every resolution, allocation, step and reference. Generate it
once, verify its hash before splitting and preserve integer group totals.
For the separate fixed-population pilot use inventory 0 throughout and
vary only the collision replicate. Use disjoint phase labels. A change
of shape or W starts an independent block.

- Use distinct race, thinning and proposal labels. Share each labeled
  reference trajectory across variants with the same inventory. Include
  slots and allocation only in the proposal key and restart that proposal
  stream for each step size. Pair comparisons by inventory and replicate,
  never by positions within independently generated lists.
- Use the same 32 pilot IDs for all variants in a block. Compute one
  scoring size from the largest pilot requirement across the block,
  including paired contrasts. Use the same fresh IDs from zero through
  that size minus one throughout. Keep the 128 minimum, 1024 maximum
  and all resource stops. If a requirement exceeds budget or any variant
  is incomplete, leave that block unqualified. Never cap a sample size
  to fit, replace a seed or average survivors.
- Use one balanced bootstrap per scoring block. For B = 16384 draws,
  shuffle B copies of each replicate ID together once and reshape into
  B rows of the common cohort size. Each row selects whole paired
  trajectories, including references, identically across all variants
  and endpoints. Shuffle independently across blocks and align draw
  indices for the simultaneous maximum. Test exact equality before
  centering. Give a known deterministic constant zero width and exclude
  it from standardization. Zero spread on a stochastic endpoint leaves
  that comparison unqualified.

Before any scoring, require independent sign-off on a fresh, versioned
`brownian-v2` protocol and separate candidate and reference manifests.
Use the original sorted path and SHA-256 manifest convention. Bind the
correction, pairing source, full enumerated blocks, distributions, pilot
procedure and balanced resampling rule in the new protocol digest.
Bind the realized pilot sizes, schedules, executable sources, environment
and scoring implementation in the signed manifests. Use a separate
public pilot root fixed before pilots. Only after the final freeze may
a non-author draw and log a fresh scoring nonce. For each phase bind its
root, protocol digest, candidate and reference digests and the ordered
coordinate tuple as the five elements of a compact UTF-8 JSON array.
Use lowercase hex strings for the 32-byte root and digests, and a
nested array with integer indices for the tuple. Interpret SHA-256 of
those bytes as a big-endian unsigned PCG64 seed. All variants share
one set of digests per phase. Use the pilot manifests for pilots and
the final manifests for scoring. Exclude roots, outputs and self-digests
from manifest inputs. No reserved streams were generated here.

## Reproduction

The [36-row table](https://github.com/uncscode/particula/blob/main/docs/data/coagulation/super-droplet.csv)
reports relative errors in percent, water-tail differences in percentage
points, absolute CDF distances and omitted rate fractions. The final
columns give the largest absolute interval endpoint in tolerance units
against the continuum and against the matching finest step. Values above
one fail the decision rule. A blank indicates a rejected cohort or no
applicable time contrast.

The frozen selector alone can overlook missing time contrasts. Also,
centering an exactly repeated value such as 0.1 can produce a spurious
positive standard error. Use the post-freeze table audit for this
historical run. It requires every design and seed, checks the two
analytical targets and reconciles the recorded diagnostics. It computes
means and standard errors from normalized seed outcomes and their
within-seed differences. Both must match the archive to relative
tolerance 2 × 10⁻¹³ and absolute tolerance 2 × 10⁻¹⁴. It checks each
required band with the stored multiplier and verifies the reported
selection. It rejects exactly constant endpoint or paired-difference
columns before trusting the archived intervals. None were found.
The smallest recorded standard error was 0.00094313 in tolerance units.
The audit reproduced the published table without refitting intervals
or repeating trajectories.

The protocol pins the Particula runtime at
`83c5b5898062ad429fc71856d9c76a292b0f751b`. That revision predates
the study scripts. For the study checkout, use the first commit printed
by `git log --reverse --format=%H -S 'def verify_inventories()' -- scripts/super_droplet_study/audit.py`
in a full history containing this report. The replay checks the package
against the runtime revision, excluding tests.

For an independent replay use Bash from that checkout root on Linux
x86-64 with Python 3.12.12, NumPy 2.3.4 and SciPy 1.16.2. The subshell
stops on failure and creates a fresh output directory. Before any
trajectory runs, the audit generates the 512-, 2048- and 4096-record
inputs and checks all three hashes against the protocol.
The worker has 1800 seconds and 2 GiB
of address space. The per-file limit of 349525 KiB keeps the three
output files together below 1 GiB.

```bash
(
  set -euo pipefail
  set -C
  export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
  manifest=scripts/super_droplet_study/freeze.sha256
  digest=78edb3f00aa07b296af2996f0f230f5856487fb45dfca9e1119cbe9480a18a2e
  printf '%s  %s\n' "$digest" "$manifest" | sha256sum --check -
  sha256sum --check "$manifest"
  git diff --exit-code 83c5b5898062ad429fc71856d9c76a292b0f751b -- particula ':(exclude,glob)particula/**/tests/**'
  python -m pytest -Werror -q --no-cov scripts/tests/super_droplet_study_test.py
  mkdir -p .artifacts
  out=$(mktemp -d .artifacts/replay.XXXXXXXX)
  printf 'Replay directory %s\n' "$out"
  ulimit -v 2097152
  ulimit -f 349525
  python -Werror -m scripts.super_droplet_study.audit
  timeout --signal=KILL 1800s python -Werror -m scripts.super_droplet_study.development "$out"
  python -m scripts.super_droplet_study.table "$out/results.json" > "$out/table.csv"
  diff docs/data/coagulation/super-droplet.csv "$out/table.csv"
)
```

The original CPU run took about 33 seconds. SHA-256 identifies the exact
outputs on that installation. Last-bit differences on other platforms
can change hashes.

| File | SHA-256 |
| --- | --- |
| Protocol | `d75667d3fd19186c7a0d8c8ffadeef9e9ec456c2b0c9e7d8a07ab5ea891a83b0` |
| freeze.sha256 | `78edb3f00aa07b296af2996f0f230f5856487fb45dfca9e1119cbe9480a18a2e` |
| trajectories.jsonl | `a5e0f21d1196460af6e55e887464e2c8645d8375588e77f8e6a0115d717f1270` |
| results.json | `3f9c20d05c171f70dfc95448fdcb6a04673cbc847be0b6a0b3e999cfbb975b2a` |

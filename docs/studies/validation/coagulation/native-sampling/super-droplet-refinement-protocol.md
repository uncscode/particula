# Fixed-step super-droplet protocol

Frozen 16 December 2026 for one additional analytical development
experiment. The [first experiment](super-droplet.md) found no acceptable
ceiling and schedule. Does a shorter, fixed starting step reduce excess
number loss while leaving enough room for Golovin growth? Test **one
joint candidate** with a 0.25 admission guard. Keep the first experiment
separate. No pilot, reuse of earlier seeds, replacement, extension,
third attempt or selection among subsets.

## Fixed inputs and controls

Use the [first protocol](super-droplet-protocol.md) for the physical
inputs, binary64 inventory hashes, initialization, equations, quadrature,
transforms, bins, observables, tolerances and conservation checks.
Use the unchanged private CPU sampler from
`7af2bab8e29e195ca34908c927687a78e7657bfe` and the original
`development.trajectory` and `reference.verify` functions. The
[study directory](https://github.com/uncscode/particula/tree/main/scripts/super_droplet_study)
contains the Linux x86-64 version lock `refinement-environment.json`,
launcher, controls and source manifest `refinement.sha256`. Hash the exact
bytes of this protocol and each dependency with SHA-256, using the first
protocol's path convention. Check the full package against the pinned Git
revision, verify both manifests and regenerate all three inventory hashes
before trajectories. Stop on any mismatch.

Require the deterministic tests before running. Check the native 7 and 3
pair with Kh/V = 0.01 and a successful ticket. Probability 0.07 and loss
3 imply mean loss 0.21 against the full physical rate times h of 0.45.
Require rejection at Kh/V = 0.04 (probability 0.28). Repeat both checks
before deciding. Retain the enumerated odd-population and split controls,
omitted pairs, ticket floor, overflow, doubled clock, material swap,
initialization and independent reference checks. Challenge the decision
on synthetic passing, incomplete, rejected and mispaired grids.

## Schedules and failure accounting

In 1 m³ use 512 equiprobable groups of 16384 members as before. With
L = N₀X₀, u = bLt and m passes, set h = u/(bLm) seconds throughout.
Recompute the probability bound on every pass, including the growing
Golovin kernel bound 2b max(x). Never adapt h or clip a probability.

| Law | u | Records | Guard | Pass counts m | Role |
| --- | ---: | ---: | ---: | --- | --- |
| Constant | 1 | 2048 | 0.25 | 32, 64, 128, 256 | Main |
| Constant | 1 | 512, 4096 | 0.25 | 256 | Resolution |
| Golovin | 0.1 | 2048 | 0.25 | 32, 64, 128, 256 | Main |
| Golovin | 0.1 | 512, 4096 | 0.25 | 256 | Resolution |

Use PCG64 seeds 122100 through 122611 inclusive in ascending order,
restarting each seed at every design. Record rows in table order, one
complete seed block per design. Require these 6144 trajectories exactly
once, with 1015808 planned passes. Log each rejection with its reason,
seed and completed work, invalidate the whole cohort and continue with
the other seeds and designs from their initial states. Require all 12
cohorts admitted with exact counts, zero charge and deficit, positive
material in occupied slots, per-pass conservation, peak cumulative
relative drift ≤ 2×10⁻¹², and no guard, arithmetic, ticket or work
failures. Record maximum admitted bounds, endpoint omitted rate fractions
and counts with empty overflow or empty water tail. Never compute
survivor means for a failed cohort.

Allow one sequential CPU worker, single-threaded numerical libraries,
256 passes per trajectory and 2 GiB address space. Of 1800 s and 1 GiB
total, the first experiment used 32.646 s and 1288760 bytes. Kill the
entire launcher after 1750 s including controls and audit. Limit each of
the raw rows, results and run log to 64 MiB, leaving room for compact
tables and logs. Preserve partial output on exhaustion. Any resource or
coverage failure stops selection.

## Simultaneous decision

Use the original signed deviations per trajectory in tolerance units.
In order, score relative number and area (1% each), relative second
volume moment (3%), absolute water fraction above 40 µm radius (0.01),
then the eight number and eight mass CDF differences (0.02 each).
Keep overflow. Check initialization separately at the same tolerances.
Only a known invariant can have zero width. Check conserved material
directly. **All 360 statistical endpoints are stochastic.** Check exact
equality before centering. Zero spread or undefined uncertainty anywhere
leaves the study unresolved.

Only on complete admission form 12 absolute blocks in table order, then
six main contrasts in law and increasing pass order. Subtract the same
seed's 256-pass errors from its 32-, 64- and 128-pass errors. Use all
18 × 20 columns together. With independent PCG64 seed 122700 draw 4096
multinomial count vectors of size 512 with equal probabilities, using
each vector across all columns. Take the higher empirical 95th percentile
of the maximum absolute centered bootstrap mean divided by the **original**
sample standard error (sample SD with divisor 511 divided by √512).
Save maxima for audit. Do not redraw or refit.

Require |mean| plus the multiplier times SE ≤ 1 for every absolute and
paired endpoint on all eight main grids, starting step through finest.
The four resolution diagnostics contribute to the multiplier and must
be complete and resolved. Their magnitudes do not select the schedules.
Distinguish out-of-band points from intervals too wide to decide.
Failure stops selection. Even success supports only these two grids
conditional on one inventory. It cannot validate a general probability
ceiling, the original 0.25 schedules, finite-box fluctuations, rare
events or Brownian accuracy.

Any future transfer requires the [Brownian correction](super-droplet.md#brownian-correction)
and separately signed `brownian-v2` custody binding this new digest and
schedules. Use distinct collision labels for fixed-population pilots.
At most, success permits independent reference construction and pilot
planning with half the guard at entry, per-cell feasibility and separate
accuracy refinement before scoring. No physical runs or reserved streams
belong to this study.

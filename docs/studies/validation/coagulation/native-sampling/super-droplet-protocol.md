# Super-droplet comparison protocol

Frozen 2026-12-16 before development trajectories. The question is whether
a probability limit alone can make one collection per matched pair accurate
on two specific clocks. Larger steps should suppress recollisions and
overpredict early number loss. If missing partners dominate instead,
shortening the step should leave a persistent error that changes when
records are split. These are engineering tests of a private CPU proposal.

## Development inputs

Use source revision `83c5b5898062ad429fc71856d9c76a292b0f751b`,
Python 3.12.12, NumPy 2.3.4 and SciPy 1.16.2. The
[study code](https://github.com/uncscode/particula/tree/main/scripts/super_droplet_study)
defines the numerical experiment. The protocol digest is SHA-256 of the
exact bytes of this Markdown file. The accompanying
[manifest](https://github.com/uncscode/particula/blob/main/scripts/super_droplet_study/freeze.sha256)
pins it and the executable inputs separately. Neither digest includes
outputs, the manifest itself or a commit containing the manifest.

Use a 1 m³ box, initial number density N₀ = 2²³ m⁻³, water density
1000 kg/m³ and exponential volume x of mean X₀ = 4π(30.531 µm)³/3.
Set L = N₀X₀, b = 1500 s⁻¹ and dimensionless time u = bLt.
The constant kernel is bX₀ m³/s. The additive (Golovin) kernel is
b(xᵢ+xⱼ). These share the initial distribution and scale of
[Shima et al. (2009), §§5.1.3–4, Fig. 2a](https://doi.org/10.1002/qj.441).
Our box, clocks, deterministic quadrature, fixed bins, constant control
and single-collection restriction are study choices.

For y = x/X₀ use 512 equal-probability groups covering zero to infinity.
Use conditional means by integrating −ln z over consecutive uniform
survival-probability intervals of width 1/512. Split each group of 16384
members evenly across 1, 4 or 8 identical records. Supply per-member kg,
zero charge, density, counts and volume explicitly. The SHA-256 inputs
(little-endian binary64 C order, masses, density, counts, charge, volume)
are fixed below.

| Records | Input |
| ---: | --- |
| 512 | `89c53e24c8ce1e2a92a290bed214c9addf73da78b391eaefc9eed49ab616bced` |
| 2048 | `d4a201ab35dde0100756b90e42c4518cd4e67211446992a4346195353ebef964` |
| 4096 | `f6ca491e0019285280b292166c96a4f9a5328178305c8989e17bae6498a98c26` |

At 2048 records use the following numbers of passes from zero to the
common endpoint for each kernel. Multiply each entry by 1, 2, 4 and 8
and set h = u/(bL passes). For the constant rate the coarse grid reaches
nearly the ceiling. For Golovin allow growth by budgeting 32X₀ for the
sum of two volumes when planning the grid. Recompute the actual bound
using twice the current maximum volume on **every** pass. No guarantee
of admission follows from this planning estimate.

| Kernel | u | 0.1 | 0.25 | 0.5 | 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Constant | 1 | 10 | 4 | 2 | 1 |
| Golovin | 0.1 | 32 | 13 | 7 | 4 |

Repeat the finest ceiling-1 steps at 512 and 4096 records to isolate
resolution at fixed h. These are diagnostics. Use 32 independent PCG64
seeds 121600 through 121631 inclusive, restarting each seed for each
design. Pair the common random inputs by seed, even when outcomes diverge.
There is no random initialization here. Limit development to 36 designs,
256 passes per trajectory, one worker, 2 GiB address space, 1 GiB output
and 30 minutes elapsed. On exhaustion stop with incomplete evidence.
On any rejection log the reason, pass and seed, fail that configuration,
finish the other seeds and start every finer cohort from scratch. Include
ticket resolution, bound, arithmetic, work and conservation failures.
Never clip, drop trajectories, recycle survivors or change the grid.
Require exact count accounting and zero charge and deficit. Check positive
mass and volume conservation per pass in the proposal and cumulative
relative drift ≤ 2×10⁻¹² (256 successive additions on a lineage plus
binary64 products and a 4096-term sum).

## Independent solutions and decision

Integrate the Smoluchowski number density per y divided by N₀. For the
constant law q = 1/(1+u/2) and the density is q² exp(−qy).
For Golovin q = exp(−u), a = 1−q and the density is
q exp(−(1+a)y) I₁(2√a y)/(√a y), taking the ratio as one at zero.
Check number q, mass 1 and second moment 2/q or 2/q² respectively.
An independent route uses the Laplace transform F(s). Constant collision
rates give F = q²/(q+s). For the additive law the characteristic equation
for H = F/q is H = 1/(1+s+a−aH), from the exponential initial transform.
Use the smaller root. Expanding it in powers of a gives Erlang components
of shape 2j+1 and rate 1+a with weights q Cⱼ aʲ/(1+a)^(2j+1), where
Cⱼ are Catalan numbers. Compare 64 terms against adaptive Bessel quadrature
at the declared times. Require absolute bin differences ≤ 10⁻¹⁰ and
relative moment and transform differences ≤ 10⁻¹⁰. Refine integration
tolerances from 10⁻⁸ to 10⁻¹², requiring changes ≤ 10⁻⁸ per bin.

Accumulate y to powers 0, 2/3, 1 and 2 per initial member on bins
ending at 1/8, 1/4, 1/2, 1, 2, (40/30.531)³, 4, 8 and infinity.
Include upper ties. The scales for SI densities are N₀, 4πR₀²N₀,
L and X₀²N₀. Multiply volume by water density for mass.
Score per-trajectory number and area (1% relative), second moment
(3% relative), fraction of water strictly above 40 µm radius (0.01
absolute), and current number and mass CDFs at every finite edge
(0.02 absolute). Apply the same tolerances at initialization.
Challenge missing overflow, wrong rates, omitted encounters after a split,
misplaced composition and false admission with deterministic controls.

Use signed errors in units of these tolerances. Include each complete
design versus the continuum and each main level minus its own finest
level on the same scale. Resample whole seed rows jointly 4096 times
(PCG64 121700, multinomial counts). Use the higher empirical 95th
percentile of the maximum absolute centered bootstrap mean divided by
the original sample standard error across all endpoints and contrasts.
Use zero width for exact constants. Report sparse or unobserved tails
separately. This small pilot estimates uncertainty conditional on one
finite inventory. It cannot establish rare-event accuracy.

Select the **largest** ceiling with all eight main cohorts admitted,
all controls correct and simultaneous bands wholly within ±1 tolerance
at every level, including the proposed starting step and both finest
levels. Reject a configuration on any failed trajectory. Distinguish
point errors beyond the limit from unresolved intervals. If none passes,
stop selection. No post hoc restriction to successful steps. Even a
survivor applies only to these two development grids.

## Reserved Brownian comparisons

No Brownian score is part of this development experiment. With a frozen
candidate, use the following independent reference assignments for every
cell enumerated by `protocol.cells()`. Use 298.15 K, 101325 Pa,
10¹⁰ members/m³, V = W/10¹⁰ m³, two equal-density materials (1000 kg/m³)
and passive integer charges. Use the unit-efficiency Fuchs law alone.
Keep later coupled, gravity and optimization comparisons separate.

| Initial W | Inputs | Record counts | Reference for finite observables |
| --- | --- | --- | --- |
| 32, 64, 128 | Binary | W/2 and W | Full individual Gillespie race |
| 10⁴, 10⁵ | Binary and broad | 128, 512, 2048, 8192 | Exact individual thinning validated against the race |

Binary uses the [7:1 population](convergence.md) at 100 nm and 4 µm
radius, pure A (+1) and pure B (−1). Broad uses 99.9% A (+1) in a
lognormal number distribution (median radius 80 nm, geometric standard
deviation 1.8) truncated to 8–800 nm and 0.1% B (−1) at 4 µm.
Integrate 32 equal log intervals over that range, normalize the truncated
mode once, allocate its integer total by largest remainders with smaller
radius winning ties. Draw one conditional lognormal quantile uniformly
per occupied interval using the population stream, then replicate that
group exactly in both methods. Keep no invented occupants. Report initial
moments, species, tail and truncation errors against the parent distribution.

For unit resolution expand all members. Otherwise give every nonempty
group one record, then allocate remaining slots proportionally to
group counts, to group counts times 16 for collectors (tail rule), or to
squared group counts (skew rule). Use largest remainders as above,
saturating at group size and redistributing excess over remaining groups.
Split each group by quotient and remainder, lower indices first.
Keep each physical inventory fixed over time refinement. Repeat the
32 development pilots with the first population held fixed to separate
collision variation from population variation.

Observe at 0, 450.202, 900.404 and 1800.808 s. For each cell use the
grouped candidate bound and select the smallest power of two passes
per 450.202 s interval satisfying half the chosen ceiling on **all**
32 pilot initial states. Run that schedule and three successive halvings.
Freeze before scoring. Apply the development rejection rules to each
whole cohort. Track active slots, effective size, maximum weight, omitted
rate and bound slack at each observation and extrema over passes.
A long-duration claim also requires a separate frozen extension to two
reference number e-folds. No extrapolation beyond observed depletion.

In the full race recompute every unordered K/V after each merger, draw
an exponential wait at their sum, then select by rate. For thinning,
independently bound K by K* over all live pairs, draw exponential waits
at W(W−1)K*/(2V), select distinct members uniformly and accept with
K/K*. Advance time even on rejection. Rebuild after every merger,
stop on zero rate, abort on a violation. Use independently implemented
scalar transport and verify the thinning law on every small race size
within one quarter of each tolerance including joint uncertainty.
For large cells also require a conservative population balance for
continuum number, area, M₂ and size profiles. Use volume pivots from
8 nm to 64 µm equivalent radius, separately double 256 to 512 to 1024
log cells, double upper radius twice and halve 1 s twice. Record outflow
and require both successive shifts per axis below one quarter tolerance.
Use labeled individual references for composition, charge, finite spread
and timing throughout. A size-only balance cannot certify these.

Use the same bulk gates and radius edges 8, 16, 32, 64, 100, 128, 256,
512, 800, 1000, 4000, 8000, 40000 nm plus overflow. Add 0.02 absolute
gates for each species mass CDF, mixed count fraction (both mass fractions
≥0.1), and count fraction in each radius by charge class (negative,
zero, positive). Report a zero denominator separately, require absent
species to remain absent. Treat B as water for this synthetic comparison.
Require a pure-label swap at fixed total inventories to fail the species
gate. Record variances and first crossings of 1% water above 40 µm
including right censoring. Any rare-event claim needs ≥100 reference
crossings, a simultaneous incidence ratio interval within [0.8,1.2] and
median timing ratio within [0.9,1.1] with estimable censored medians.
Otherwise leave it unqualified. No variance claim from mean agreement.

Use independent development pilots i = 0…31 with PCG64 SeedSequence
entropy [121800, zero-based cell ordinal, i, stream ordinal] in stream
order population, proposal, race, thinning, bootstrap. For each cell set
a fixed fresh cohort using `sample_size` on the largest pilot SD of
paired differences in tolerance units, including both finest levels.
Use reference pilot means as denominators for relative differences.
For scoring resample whole independent population/trajectory pairs
jointly over endpoints and levels within a cell, recomputing ratios
including reference draws. Pair only shared inputs. Use independent
bootstrap weights across cells and the same centered maximum procedure
over the full declared family (16384 draws, bootstrap index 0 per cell).
Require reference sampling half-widths below one quarter tolerance,
shifts below that limit for numerical references, and simultaneous
95% error intervals within the gates on both finest levels. Include
numerical shifts as additional absolute error. Insufficient precision
or zero observed spread for a stochastic tail is inconclusive.

Limit each independent cell to 1024 scoring pairs, 16384 candidate
passes or 10⁷ reference proposals per trajectory, 2 CPU hours, 8 GiB RAM
and 1 GiB saved data. Stop the campaign after 24 CPU hours or 10 GiB
saved data, in enumeration order. Mark unfinished cells unqualified.
Report the measured domain, all failed cells and exclusions.

## Independent custody

Use a pre-merge nonce only. Before any draw, the independent scorer
records the protocol digest and separate candidate and reference
manifest digests. For each manifest hash sorted relative paths and
file bytes as UTF-8 lines of lowercase SHA-256, two spaces, POSIX path,
LF, sorted by path bytes. Include source, environment lock, pilot
settings, cohort sizes, frozen schedules, distribution and scoring
code and numerical reference inputs in the appropriate manifest.
Exclude manifests, scores and nonce from their own inputs.

Only after both manifests are signed off, the non-author draws and logs
one fresh 32-byte OS nonce as lowercase hex. Use `scoring_stream` for
the exact SHA-256 framing and PCG64 construction. Use one stream per
label and zero-based replicate, restarting proposal streams across
halvings. Never expose populations or streams to development. Publish
nonce, manifests, versions, seeds, failures and hashes with the score.
A changed claim or candidate needs a new freeze, new reserved cases and
a new nonce. A failed holdout becomes diagnostic evidence only.

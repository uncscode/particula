# Finite Brownian coagulation on CUDA

All 360 simultaneous comparison intervals fit the [predeclared limits](protocol.md)
in one 8,192-particle box. The independent finite reference also met its
precision requirement. There was a detectable time-step bias. With 32
passes the weighted method consistently left fewer particles than the
reference at 40 s. The error estimates shrank at 64 passes. The [integration replay](../sd-g3/README.md)
checks selected paths against the study after measurement.

## Physical scope

Start with 4,096 pure 10 nm A spheres and 4,096 pure 20 nm B spheres,
each at 1,400 kg/m³ and neutral. Use volume 8.192 × 10⁻¹⁰ m³, air at
293 K and 101325 Pa, collision efficiency one. No external processes.
The reference mean population fell from 8,192 to 6,550.72 at 20 s
and 5,457.55 at 40 s, a final loss of 33.38%. The mean mixed fraction
grew from zero to 11.50% and 19.23% at the two observations.

The table gives signed errors of mean population at 40 s as percentages
of the reference. Parentheses give simultaneous interval endpoints.
The 16-pass estimates are diagnostic only.

| Initial weight | Initial slots | 16 passes | 32 passes | 64 passes |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 8,192 | −0.785 | −0.403 (−0.587, −0.218) | −0.224 (−0.394, −0.053) |
| 2 | 4,096 | −0.905 | −0.330 (−0.538, −0.123) | −0.220 (−0.431, −0.008) |
| 4 | 2,048 | −0.785 | −0.420 (−0.703, −0.136) | −0.195 (−0.480, +0.091) |

The tightest endpoint used 70.31% of its ±1% tolerance. The largest
reference half-width used 30.29% of the permitted quarter tolerance.
Both occurred for number at 40 s. No step-size recommendation beyond
the measured 1.25 s and 0.625 s follows. These checks cannot distinguish
arbitrarily small kernel errors.

- [Metrics](metrics.csv) gives means, sample standard errors, errors and
  intervals. Weight and passes zero identify the continuous reference.
  Its bounds are in physical units. Candidate bounds apply to relative
  errors as fractions or absolute differences as indicated. The four
  lower B mass CDFs were zero by support and verified on every path.
- [Refinement](refinement.csv) gives signed differences of the first
  setting from the comparison setting. Time and weight changes are
  separate descriptive comparisons.
- [Work and limits](regime.csv) gives total accepted pairs, the subset at
  unequal weights, minimum effective record count, final slot counts,
  maximum admitted bounds and probabilities, and integrated omitted
  intensity averaged over trajectories. No species or volume drift was
  recorded. Among the six scored settings the smallest effective count
  was 1,754.74 or greater, the largest weight was 4, the largest selected
  probability was 0.07289 rounded up and the largest admission bound was
  0.07445 rounded up. The 0.25 guard was not challenged by these runs.

## Execution and verification

The [source hashes](SHA256SUMS) match the local pilot and score
receipts. The protocol and reference were fixed before the pilot.
This record preserves their contents. The publication date alone
cannot establish the order of local work.
The package and G1 trees were unchanged from 7f42fb97be.
Run on an RTX 5060 with Warp 1.11.1, NumPy 2.3.4, Python 3.12,
one numerical host thread. See the [development record](development.md)
and [launcher notes](README.md). The coordinator invoked the dry, pilot
and score stages separately through dev-run heavy and the same active
Python with -B -I. The pilot and score used independent PCG64 seeds.

The pilot completed 32 paths in each of ten arms in 43.19 s. Its
spread-only sizing rule chose 1,024 reference paths and 256 paths for
each of nine CUDA settings. The budget check reserved 808 s, below
the 1,325.6 s limit then available for one score. The full comparison
took 409.01 s including warm-up, the CPU reference and analysis.
Peak process RSS was 537,060 KiB. Neither elapsed time nor process
RSS measures device-only work or exact device memory. There was no
second score or sampling extension.

All 3,328 fresh paths completed. Analysis resampled entire paths 16,384
times with a common reference resample and obtained a simultaneous
multiplier of 3.747714. Six settings × two clocks × 30 nonconstant
metrics give 360 intervals. The bootstrap also included 60 reference
precision terms. A separate reduction from the saved observations checked
IDs, member losses, means, CDF reconstruction, standard errors and
interval boundaries using the recorded multiplier. A subsequent independent reduction
using direct row gathers instead of multiplicity matrices reproduced
the quantile 3.7477141474717484 from the same saved observations. This is approximate simultaneous
inference. The pilot retained standard deviations and timing only,
so signed pilot estimates are unavailable for reanalysis.

Raw local score journal SHA-256
`2150f99e3ca45851cf9be0deff9fd637b6b514dbc5573a3323006d44aa1bd45f`.
Pilot journal SHA-256
`945af76064814a275a549076353eac90d627d93cf48d5c4d4f1e28faf8f5a455`.
The raw journals remain in the local archive. The published summaries
support interval checks given the reported multiplier. Recovering the
joint bootstrap distribution requires the underlying paths.

## What this comparison can establish

The reference is a continuous-time simulation of individual Brownian
mergers in a finite box. It counts every unordered physical pair. Particles
with identical integer composition share a count. One event consumes one
pair, including two members of the same composition when appropriate.
The waiting time is exponential with the current total rate. A new clock
and channel distribution follow each event. This avoids time and mesh
discretization of the target. It assumes standard fp64 arithmetic and
pseudorandom primitives. The uncertainty intervals describe finite
sampling, not model error relative to nature.

The candidate draws one matching per pass. The host prepares the
transport values, admission bound, permutation and tickets. Warp on
cuda:0 computes the selected pair rates and probabilities, decides
acceptance, and updates the weighted records. It forbids multiple
collections by a slot in one pass and omits collisions inside a slot.
Matched CPU controls cover implementation agreement. They do not
establish the physical accuracy of a future library implementation.

Earlier analytical studies showed that the probability ceiling alone
could not ensure accuracy. Fixed schedules met limited mean tolerances
for the constant and Golovin kernels. The G1 comparison established
engineering agreement. None of those results supplies a Brownian score.
This study uses two time halvings and one fixed initial concentration.
It does not cover the full earlier convergence matrix or long use.

The reported observables resolve only the specified size bins.
For instance, particles with (A,B) counts (1,1) and (10,0) could be
replaced by (9,0) and (2,1). Both pairs have volumes 9 and 10 in A units,
the same two material totals and one mixed particle. Both particles
are above 20.4 nm. The measured profiles cannot distinguish those
states. The study cannot justify the distribution of composition within
overflow, a tail frequency, a variance, other temperatures, materials,
densities or initial weight laws, or continued use beyond 40 s.

The private integration retains the existing package defaults.
The controls do not qualify a general coagulation or growth process.

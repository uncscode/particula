# Collisions change both signals, but the reference exceeds the time budget

**Stop before candidate work.** In this four-member chamber at 0.24 s,
collisions reduced mean wet area by **30.58%** and increased net vapor
uptake by **4.153 × 10⁻²⁴ kg per box** relative to growth alone. Both
effects cleared the [development screen](design.md). Particle number alone
projects to 5.9 hours of baseline CPU reference work even without a
multiple-comparison correction. The complete evaluation must fit in one
hour. No held-out protocol was frozen or sampled.

## One closed box

All 32 development paths, their three paired perturbations and the four
deterministic zero-kernel controls completed without refusal or replacement.
The initial C inventory was 4.16 × 10⁻²¹ kg including vapor. All four cores
initially took up C. Each path started with two A and two B monomers.
These small-system results do not transfer to the larger dry study.

| At 0.24 s | Growth alone | Coupled mean | Coupled path SD |
| --- | ---: | ---: | ---: |
| Individuals per box | 4 | 1.4375 | 0.5040 |
| Wet area per air volume (m⁻¹) | 14.2258 | 9.8749 | 1.0544 |
| Sum of squared wet volumes per air volume (m³) | 2.550e-31 | 8.371e-31 | 2.135e-31 |
| Mixed count fraction | 0 | 0.8125 | 0.2768 |
| Vapor loss (kg) | 1.16987e-22 | 1.21140e-22 | 9.750e-25 |
| Film gain (kg) | 1.16987e-22 | 1.21140e-22 | 9.750e-25 |
| Gross uptake (kg) | 5.55407e-22 | 4.47370e-22 | 9.776e-23 |
| Gross release (kg) | 4.38421e-22 | 3.26230e-22 | 9.816e-23 |

The approximate simultaneous 95% pilot intervals, widened for measured
numerical shifts, were **27.50–33.67%** area reduction and **3.747–4.559
× 10⁻²⁴ kg** extra sink. The latter is a 1.038 × 10⁻⁸ kg/m³ mean
additional vapor drawdown. Both gross transfers fell, release by more
than uptake. Reduced curvature after merging can lower the equilibrium
surface concentration. The endpoint contrast includes composition and
size changes together and cannot isolate a mechanism.

The 18 paths ending with one product lost 36.99% of area with about
4.989 × 10⁻²⁴ kg extra sink each. The other 14 ended with two products,
20.61–23.24% area loss and 2.819–3.408 × 10⁻²⁴ kg extra sink. These
ranges describe only these paths. All 82 baseline jumps
debited exactly one individual. Across 493 event and observation frames
the core counts and inert lane stayed fixed and all reservoirs remained
finite and nonnegative. Maximum disagreement between vapor loss, film
gain and accepted uptake minus release was 1.89 × 10⁻³⁵ kg or less.

## Sensitivity to numerical choices

Each row changes one setting with the same tickets. Shifts are maximum
absolute paired differences from baseline. The last column uses the
largest absolute **mean** shift across 32 metrics divided by its quarter
allowance.

| Change | Event time (s) | Area reduction (fraction) | Extra sink (kg) | Mean shift / quarter |
| --- | ---: | ---: | ---: | ---: |
| Growth rtol 1e-9 | 8.99e-12 | 2.96e-11 | 1.16e-30 | 2.66e-6 |
| Hazard rtol 1e-9 | 1.58e-9 | 5.62e-12 | 2.53e-33 | 6.16e-8 |
| Observe also at 0.12 s | 1.22e-9 | 2.67e-11 | 1.16e-30 | 5.67e-7 |

No event pair, endpoint count or size-bin assignment changed. All
matched events retained their classification before, at or after
each clock (0.12 and 0.24 s). C mass fractions within bins moved by
at most 1.10e-9. Neither gross integral
shifted by more than 1.16e-29 kg, including controls. These paired
checks meet the development limits. They cannot exclude rare boundary
crossings, unresolved tiny exchanges or common bias.

The [fixtures](feasibility_test.py)
straddle an exact selection boundary at an observation, check dry direct
counts on the same grid and distinguish composition swaps, stale wet
area, wrong gas mapping, lost phase changes and charging both parents
for one product. Zero flux and the dry control gave exact zero exchange.

## What would a score cost?

One serial run took 45.91 s including admission, setup and shutdown
(45.40 s inside the pilot, including 0.37 s of controls). Mean seconds
per coupled path were 0.2805 baseline, 0.5858 tighter growth, 0.2821
tighter hazard and 0.2584 with the extra observation. Linear projections
assume the same machine and workload mix.

At 128 paths each the four reference solves project to 180 s. But the
marginal normal 95% half-width for mean count is about 0.0873 individuals,
against 0.003594 allowed for reference uncertainty. With sample SD 0.5040,
even this single metric gives 75,560 paths. At the fastest observed
baseline time (0.2033 s) that still projects to 4.27 hours. These
plug-in estimates depend on the spread and timing of 32 paths. They
cannot guarantee sample sizes or runtimes.

The proposed family has 896 entries at this case and clock. Each of 32
metrics has 3 orders × 2 levels × 4 contrasts plus one shared reference
mean and three paired reference shifts. Many entries depend on the same
paths or even coincide in this sample. Bonferroni counts every entry
without assuming independence and can be conservative. This gives 319,433
reference paths for count, 165,020 for the 16 nm count CDF and 29,624
for area. Use the largest once across metrics. Baseline alone then costs
about 24.9 hours, or 124.8 hours with all three perturbations at equal
sample size. No independent copies of the reference are charged per
candidate.

A complete price must add setup, controls, candidate runs (six order
and level cells plus collision, growth and cycle refinements, at least
128 paths per cell), and joint whole-path resampling and analysis.
Candidate spread, runtime and full analysis cost are unknown. Giving
**all** those terms zero seconds already fails the screen. Pilot
analysis takes a separate fraction of a second and cannot price the
future simultaneous intervals. The no-go concerns this proposed
reference and precision budget. No candidate discrepancy was measured.

## Reproduce from the repository root

Use the study sources in this revision with Python 3.12.12, NumPy 2.3.4
and SciPy 1.16.2 (measured on Linux, AMD Ryzen AI 9 HX 370). The design
was committed at `b5371a40b76` and the single pilot ran at `2e72e8ccd64`.
The original JSON Lines journal is retained locally outside Git. Its
SHA-256 is `77375c1f385da91922c4c3b61fe1b806625732eee6afe117e41ceff5dc1e836c`.
A new run records different timings and therefore a different hash.
Use a fresh output name, keep the log on failure and do not pool reruns.
Follow local resource admission rules and include setup in the outer
deadline.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
mkdir -p .artifacts/g5d
timeout -k 5s 1800 python -Werror studies/sd-g5/pilot.py .artifacts/g5d/run.jsonl
python -Werror studies/sd-g5/feasibility.py .artifacts/g5d/run.jsonl
python -m pytest -q -Werror --no-cov studies/sd-g5/*_test.py
ruff check --no-fix studies/sd-g5/*.py
ruff format --check studies/sd-g5/*.py
(cd studies/sd-g2 && sha256sum -c SHA256SUMS)
```

The [journal reader](journal.py) checks the sequence of attempts, elapsed
times, observation grid, jump indices and tag transitions before analysis.
It verifies reservoirs, cumulative gross totals and terminal metrics.
For each phase it checks the reference direction rule and a residual
allowance of 1e-9 × (U + E) kg, plus half an ulp of the product film per
merger on the particle side. With zero gross transfer it also requires
unchanged gases and exactly reproduced floating-point film additions.
Any resulting gain roundoff stays in the statistics and contributes no
sampling requirement to the zero-exchange check.

The journal omits internal solver steps, their rounding counters and
random tickets. The reader cannot reconstruct these or prove that every
event followed the intended rates. Omitting unknown solver rounding
allowances can reject a borderline path. All 493 recorded frames passed.
The summary prints individual effects, mean and spread, numerical shifts,
path counts and timings. No GPU or package implementation is involved.

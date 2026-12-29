# Prepared simulations: RTX 5060 qualification

This record belongs to the prepared GPU simulation feature branch. It separates
API correctness, scientific validation, performance measurements and publication
checks. Implementation is development work until its PR is merged; this record
does not authorize a release.

## Machine and executable provenance

[Machine and executable provenance in the study](campaign.md#machine-and-executable-provenance)

## Reproduce the campaign

Fetch the recorded executable revision into a new directory. The meaning of
`legacy` changed after this run, so running the commands on today's `main`
would measure a different Brownian comparison.

```bash
git init particula-rtx5060
cd particula-rtx5060
git fetch --depth=1 https://github.com/uncscode/particula.git 464738b147526193709ba206e51c9b946d375494
git switch --detach FETCH_HEAD
```

Stay in that directory and use a Linux CUDA host with no competing GPU work.
Use Python 3.12.12 with the revision's dependencies and Warp 1.11.1.
Run the campaign on `cuda:0`, check CPU/CUDA parity, then export the
qualified results to a local file.

```bash
python -u -m scripts.gpu_studies.campaign \
  --output .artifacts/gpu-campaign --hours 8 --legacy-seconds 2400
python -u -m scripts.validate_gpu_campaign_parity \
  .artifacts/gpu-campaign/cpu-parity.json
python -m scripts.publish_gpu_campaign \
  .artifacts/gpu-campaign .artifacts/gpu-campaign/rtx5060.json
```

The fixed matrix has 104 jobs: 100 case/mode timing runs and four scientific
histories. Each case runs in a separate process. Ordinary cases have a ten-minute
limit; the specifically approved previous Brownian baseline has forty minutes,
within the same eight-hour campaign budget. Resume preserves the original
deadline and rejects stale executable or mismatched case results. Incomplete
required cases remain incomplete instead of being replaced with smaller jobs.

Timing runs use three warmups and seven repetitions restored to identical
scientific and random state. Restoration and analysis are outside resident
timing; work and completion/status synchronization are inside it. GPU modes
also have seven fresh preparation/work/download runs, except the previous
Brownian baseline, which measures resident work only. JIT/context startup is
warmed. Graph recording and its first replay have distinct costs.

"Direct" refers to retained low-level kernel calls without repeated public
wrapper preflight. The [original Brownian worker](https://github.com/uncscode/particula/blob/464738b147526193709ba206e51c9b946d375494/scripts/gpu_studies/worker.py#L68-L78)
set `brownian_parallel=None` on the prepared CUDA call. One thread per box
computed particle properties, found the maximum pair collision rate and
selected pairs for the full timestep. The [prepared implementation](https://github.com/uncscode/particula/blob/464738b147526193709ba206e51c9b946d375494/particula/gpu/kernels/_brownian_parallel.py#L1-L7)
parallelized the first two tasks and kept pair selection sequential. Neither
mode recorded or replayed a substep schedule.

Native NumPy comparisons are limited to matching condensation
and dilution semantics. Condensation workloads include exponential dilution and
four equal coupled condensation substeps. Full-array CPU/CUDA parity is checked
separately after timing. Direct/prepared/captured/legacy GPU results must match
exactly within each common case before publication.

Campaign result hashes cover native aerosol arrays, ordered gas names and the
distribution type. They do not hash raw RNG words. Random-state equivalence and
canonical checkpoint continuation are checked separately by the Brownian and
prepared restart/capture regression suites.

Memory admission is the smaller of 6 GiB and 75% of available device memory,
with a conservative primary/scratch/restore estimate. Observed memory is the
Warp memory-pool high-water mark and excludes CUDA context and driver storage.
Both admission and observed-allocation gates must pass.

### Brownian substep replay

Starting with [`20c50dad5`](https://github.com/uncscode/particula/commit/20c50dad56aa7bd95d503cb76cf58bc84ad6e997),
the worker first runs a separate prepared simulation to record the substep
durations the sampler admits within its collision trial budget. This happens
outside the timer. The timed legacy run starts from the same particles and
random generator state. For each recorded duration in order, it runs the
serial selector and then applies the selected collisions.

The [original GPU comparison](campaign.md#measured-cost-of-residency) gives
no speedup estimate for replay. To report one, time both CUDA modes again
with synchronization, verify identical starting states and substep durations,
and compare final aerosol state hashes.

## Measured cost of residency

[Measured cost of residency in the study](campaign.md#measured-cost-of-residency)

## Scientific acceptance

[Scientific acceptance in the study](campaign.md#scientific-acceptance)

## Profiling findings and limits

[Profiling findings and limits in the study](campaign.md#profiling-findings-and-limits)

## Final validation ledger

- Full library suite before the final review corrections:
  `pytest -q -Werror -m "not slow and not performance"
  --cov=particula --cov-report=term-missing --cov-fail-under=80`: 9,936 passed,
  13 skipped, 57 deselected, one expected failure; **91.91% coverage**.
- Examples and infrastructure before the final review corrections:
  `pytest examples_tests scripts/tests -q -Werror
  -m "not slow and not performance"`: **450 passed, one skipped**.
- Strict RTX gate: `python scripts/qualify_gpu.py --output
  .artifacts/qualification/review/gpu`: **455 passed, zero skips**.
- Final surface-shape and prepared-state regressions: **114 passed** with
  warnings treated as errors. Final review preserves row-shaped surface-tension
  broadcasting and serializes status reads with simulation closure. Publication
  validation also rejects missing timing stages before accepting their samples.
- Hosted library/example/infrastructure tests passed on Python 3.12, 3.13 and
  3.14 after those corrections. Python 3.14 compatibility filters cover only the
  known Warp ctypes layout deprecations in their owning module; regression tests
  confirm unrelated deprecations still fail.
- Full-array CPU/CUDA campaign parity: **17 matching cases passed**,
  `rtol=2e-12`, `atol=1e-30`, against executable digest
  `c853675d08921a1f7eb2c860ca5650fce0458ec4a31743bc8e64666c29a86ef2`.
- Final campaign: **104 of 104 jobs passed**, including 100 timing runs and
  four scientific histories, within the original eight-hour window.
- The quickstart refinement changed final particle mass by at most 0.0545%,
  below its 1% acceptance threshold.
- Ruff and formatting passed; mypy passed on 558 source files; documentation
  structure reported zero errors; all 11 Particula Helper packages validated.

- All 54 CPU-policy documentation examples executed successfully; all saved
  examples passed fingerprint and file-integrity checks. Fourteen CUDA tutorials
  were explicitly refreshed on the RTX GPU. Their execution remains manual.
- Website unit checks and build passed: 432 authored/API pages plus 130
  redirects, with zero link/anchor errors. Existing relocated support anchors
  remain valid. Quickstart and report pages were visually reviewed at desktop
  (1440 pixels) and mobile (390 pixels) widths with loaded figures and no
  page-level horizontal overflow. Scientific plots were also inspected directly.
- Wheel/sdist checks passed for version 0.3.0: 194 documentation files, isolated
  installation checks and an offline sdist rebuild. Build artifacts are local
  validation evidence, not a package release.
- The downloaded scaling ZIP ran outside the checkout using its bundled JSON.
  The multibox ZIP also passed its complete 196,608-active-particle coarse/fine
  CUDA study outside the checkout, with imports verified to resolve to the
  extracted helper files. An initial externally terminated run was not accepted
  as evidence; the independently completed retry exited successfully.

Publication follow-up: the data exporter now selects only the 78 plotted timing
series, their displayed cost/memory summaries and the one small distribution
line. All 104 jobs still pass the same pre-publication gates; raw repetitions
and detailed scientific records are validated locally and omitted from downloads.

## Fixed-step resolved condensation modes

For [issue #1867](https://github.com/uncscode/particula/issues/1867), a
separate study measured fixed-step GPU, GPU fusion ablation, fixed-step CPU,
and adaptive CPU/GPU condensation using Warp 1.11.1, driver 620.85.02, and an
RTX 5060 (8 GiB). The tables record the original measurements before the
mixed-precision ideal-activity correction. The current kernels use FP64
mole fractions even in mixed precision. To repeat the main workloads, run

```bash
python -m scripts.gpu_studies.condensation_modes --large --cpu --staggered --adaptive --ablation --matrix
```

The closed boxes start with logarithmically spaced radii of 80–220 nm at
298.15 K and 101325 Pa with `ActivityIdealMolar`, constant vapor pressure,
and static surface tension. Initial vapor concentration is twice (growth) or
half (evaporation) the flat-surface equilibrium value. Fixed-step GPU runs
advance 88 steps of 0.1 ms (8 warmup + 10 synchronized 8-step CUDA graph runs
in rotating mode order); times are median microseconds per full step
`[25th, 75th percentiles]`.

### GPU fixed-step (`MassCondensation.prepare`)

| Boxes × slots | Mat / Vol | Exchange (reduction) | Reference (µs) | Optimized (µs) | Mixed prec. (µs) | Speedup (opt / mp) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 1 × 128 | 1 / 1 | Growth (auto/serial) | 554 [553, 554] | 307 [306, 307] | 303 [303, 304] | 1.80× / 1.83× |
| 1 × 1,024 | 4 / 4 | Growth (chunked) | 2177 [2176, 2178] | 283 [267, 311] | 257 [256, 284] | 7.70× / 8.47× |
| 1 × 10,000 | 1 / 1 | Evaporation (auto) | 2021 [2020, 2022] | 238 [236, 270] | 234 [231, 248] | 8.51× / 8.64× |
| 1 × 10,000 | 4 / 1 | Growth (auto) | 2311 [2311, 2312] | 252 [251, 273] | 238 [236, 242] | 9.16× / 9.69× |
| 1 × 10,000 | 4 / 4 | Growth (auto) | 2974 [2973, 2974] | 309 [308, 310] | 254 [253, 256] | 9.63× / 11.70× |
| 8 × 10,000 | 4 / 4 | Evaporation (auto) | 5690 [5690, 5693] | 936 [934, 939] | 600 [600, 601] | 6.08× / 9.48× |
| 8 × 10,000 | 16 / 1 | Growth, half vacant | 9285 [9275, 9290] | 923 [904, 925] | 711 [709, 717] | 10.06× / 13.06× |
| 8 × 10,000 | 16 / 16 | Growth (auto) | 16501 [16495, 16505] | 3707 [3701, 3713] | 2561 [2554, 2570] | 4.45× / 6.44× |
| 1 × 100,000 | 1 / 1 | Growth (auto, multi-block) | 4768 [4741, 4777] | 523 [517, 537] | 354 [353, 365] | 9.12× / 13.45× |
| 1 × 100,000 | 4 / 4 | Growth (auto, multi-block) | 6499 [6496, 6504] | 1125 [1121, 1134] | 712 [708, 714] | 5.78× / 9.12× |
| 1 × 500,000 | 4 / 1 | Growth (auto, multi-block) | 12527 [12521, 12531] | 3097 [3081, 3105] | 2287 [2283, 2296] | 4.04× / 5.48× |
| 512 × 10,000 | 4 / 1 | Growth (auto) | 123406 [123398, 123621] | 31666 [31655, 31683] | 23509 [23505, 23517] | 3.90× / 5.25× |
| 512 × 10,000 | 4 / 4 | Growth (auto) | 188687 [188631, 188770] | 48565 [48559, 48566] | 28341 [28335, 28345] | 3.89× / 6.66× |

Maximum relative terminal mass differences vs `reference` were at most
`1.03 × 10⁻¹⁵` for `optimized` and `9.9 × 10⁻⁹` for `mixed_precision` across
these cases. The FP64 gas–particle budget closed within `2 × 10⁻¹⁰`
relative and `10⁻²⁵ kg/m³` absolute tolerance. Near rapid Kelvin evaporation of small
droplets, `mixed_precision` can exhibit larger per-slot relative errors
(`~10⁻⁴`) even when the inventory check passes. Use FP64 for those cases.

### Isolating fusion vs proposal optimization (CUDA events, 4 substeps)

| Boxes × slots | Mat / Vol | Reference (ms) | Proposal fusion only | Reduction fusion only | Full `optimized` | `mixed_precision` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 10,000 | 4 / 4 | 3.006 | 2.769 (1.09×) | 0.542 (5.54×) | 0.333 (9.02×) | 0.297 (10.12×) |
| 8 × 10,000 | 16 / 16 | 16.409 | 7.994 (2.05×) | 12.011 (1.37×) | 3.746 (4.38×) | 2.576 (6.37×) |
| 512 × 10,000 | 4 / 1 | 122.980 | 85.312 (1.44×) | 67.897 (1.81×) | 31.662 (3.88×) | 23.441 (5.25×) |
| 512 × 10,000 | 4 / 4 | 188.131 | 113.436 (1.66×) | 122.292 (1.54×) | 48.658 (3.87×) | 28.360 (6.63×) |

At low box counts (`1 × 10,000`), reduction/apply fusion provides most of the
gain (`5.54×`) by removing intermediate launches and scratch sweeps. At high
particle and species counts (`8 × 10,000 × 16` and `512 × 10,000 × 4`), both
proposal fusion with hoisted reciprocals, Fuchs–Sutugin coefficients, static
$\sigma M$ factors, and box-gas factors (`1.44×–2.05×`) and reduction fusion
(`1.37×–1.81×`) contribute nearly equally, compounding to `3.87×–4.38×` in
exact FP64. Moving geometry, transition correction, and Kelvin evaluation to
FP32 in `mixed_precision` reaches `5.25×–6.63×` on the 1:64 FP64:FP32 RTX 5060
with zero extra particle-size scratch. Both exact paths already compute radius
once per active slot per proposal; a separate cached radius array offers no
second evaluation to eliminate within a substep, and freezing radius across
substeps fails on rapidly evaporating small droplets. Extending the single-launch
four-substep cooperative kernel to multi-vapor (`4 / 4`) workloads was also
evaluated and rejected because combining multi-species branches into one block
per box increased register pressure and serialized `1 × 1,024` captured steps
(`283 → 365 µs`).

### Native CPU fixed-step (`MassCondensation.execute`, 4 substeps)

| Boxes × slots | Mat / Vol | Reference (ms) | Optimized (ms) | Mixed prec. (ms) | Speedup (opt / mp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 × 1,000 | 4 / 4 | 3.99 | 0.62 | 0.61 | 6.47× / 6.56× |
| 1 × 10,000 | 1 / 1 | 4.65 | 0.77 | 0.73 | 6.01× / 6.41× |
| 1 × 10,000 | 4 / 4 | 15.97 | 2.95 | 2.85 | 5.41× / 5.61× |
| 8 × 10,000 | 4 / 1 | 55.64 | 6.28 | 5.97 | 8.86× / 9.32× |
| 64 × 500 | 4 / 4 | 186.73 | 12.04 | 11.13 | 15.51× / 16.77× |
| 256 × 100 | 4 / 4 | 596.93 | 10.53 | 10.46 | 56.67× / 57.08× |
| 1 × 10,000 | 16 / 16 | 58.14 | 5.72 | 5.14 | 10.17× / 11.31× |

### Adaptive condensation (`CondensationODE`, `GPUCondensationODE`, `GPUResidentCondensation`, `rtol=1e-5`)

After timing, the benchmark checks the exchange direction and the mass
balance of each vapor in each box. It compares the final particle masses
and gas concentrations separately against the reference solver at the
same observation time. The relative comparison tolerance is `1e-8`, with
absolute tolerances of `1e-30 kg` per particle and `1e-26 kg/m³` in the gas.

| Method | Boxes × slots | Mat / Vol | Horizon | CPU ODE ref → opt (speedup) | GPU ODE ref → opt (speedup) | GPU Resident ref → opt (speedup) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RK23 | 1 × 1,000 | 1 / 1 | 0.05 s | 11.85 → 3.06 ms (3.87×) | 2.43 → 1.14 ms (2.13×) | 0.91 → 0.40 ms (2.29×) |
| RK23 | 1 × 1,000 | 4 / 4 | 0.05 s | 67.28 → 10.78 ms (6.24×) | 5.47 → 2.38 ms (2.30×) | 2.02 → 0.94 ms (2.16×) |
| RK23 | 8 × 1,000 | 4 / 4 | 0.05 s | — | 8.49 → 2.73 ms (3.11×) | 5.10 → 1.37 ms (3.72×) |
| RK23 | 1 × 10,000 | 4 / 4 | 0.05 s | — | 11.73 → 2.98 ms (3.94×) | 8.49 → 1.52 ms (5.60×) |
| RK23 | 1 × 50,000 | 1 / 1 | 0.02 s | — | 6.74 → 1.17 ms (5.75×) | 5.75 → 0.81 ms (7.10×) |
| RK23 | 1 × 50,000 | 4 / 4 | 0.02 s | — | 21.25 → 3.01 ms (7.06×) | 19.65 → 2.49 ms (7.88×) |
| RK23 | 1 × 100,000 | 1 / 1 | 0.02 s | — | 11.82 → 1.59 ms (7.46×) | 10.96 → 1.34 ms (8.16×) |
| RK23 | 1 × 100,000 | 4 / 4 | 0.02 s | — | 39.95 → 4.70 ms (8.50×) | 38.58 → 4.86 ms (7.93×) |
| ROS3 | 1 × 1,000 | 1 / 1 | 0.05 s | 27.37 → 4.54 ms (6.03×) | 15.12 → 1.66 ms (9.08×) | 1.65 → 0.44 ms (3.74×) |
| ROS3 | 1 × 1,000 | 4 / 4 | 0.05 s | 432.17 → 25.40 ms (17.01×) | 27.65 → 4.69 ms (5.90×) | 10.17 → 2.47 ms (4.12×) |
| ROS3 | 8 × 1,000 | 4 / 4 | 0.05 s | — | 40.57 → 6.29 ms (6.45×) | 24.69 → 4.46 ms (5.54×) |
| ROS3 | 1 × 10,000 | 4 / 4 | 0.05 s | — | 60.59 → 6.72 ms (9.01×) | 44.04 → 4.88 ms (9.03×) |
| ROS3 | 1 × 50,000 | 1 / 1 | 0.02 s | — | 418.33 → 1.77 ms (236.68×) | 13.60 → 0.79 ms (17.15×) |
| ROS3 | 1 × 50,000 | 4 / 4 | 0.02 s | — | 114.09 → 9.53 ms (11.97×) | 106.55 → 9.33 ms (11.42×) |
| ROS3 | 1 × 100,000 | 1 / 1 | 0.02 s | — | 833.36 → 2.22 ms (374.57×) | 26.15 → 1.24 ms (21.02×) |
| ROS3 | 1 × 100,000 | 4 / 4 | 0.02 s | — | 219.23 → 16.81 ms (13.05×) | 210.35 → 17.62 ms (11.94×) |

In addition to the CLI rows above, earlier CPU adaptive sweeps measured
`4 × 500` 4/4 ROS2 (`30631 → 631 ms`, `48.53×`), `4 × 500` 4/4 ROS3
(`1840.2 → 51.6 ms`, `35.67×`), and forced multi-box `32 × 50` 4/4 RK23
(`518.2 → 34.2 ms`, `15.17×`). On adaptive GPU kernels, hoisting
`inv_slot_scale = 1 / scale[base]` once per particle slot matched or beat a
separate O(state-size) `inv_scale` buffer while saving `1.6–3.2 MB` of device
memory at `50,000–100,000 × 4` slots; fusing host-driven `BlockROS3Stages`
rate + analytic Jacobian evaluation, skipping redundant stage-2/3 local
response solves, and tiling `ros_finish_and_check_tiled` on CUDA improved
host ROS3 step times by `12–13%` (`1 × 100,000, 4 / 4`: `19.77 → 16.81 ms`).
An empirical sweep of mixed-precision rates in adaptive RK23 and ROS3 across
`rtol = 1e-3` to `1e-7` confirmed zero rejected steps down to `1e-7`, but
FP32 transport bias plateaus at `2–4 × 10⁻⁸` relative mass error (exceeding
tight tolerances or near-equilibrium budgets), so adaptive solvers retain
exact FP64 (`"optimized"` and `"reference"`). Separately, a memory-layout
microbenchmark on RTX 5060 showed no coalescing penalty for the native
`(B, N, S)` layout at `S = 4` (`0.98×` vs `(B, S, N)`), whereas `S = 16`
showed a `2.67×–5.08×` bandwidth advantage for `(B, S, N)` SoA storage.

### Native CPU staggered condensation (`CondensationIsothermalStaggered`, 1 × 10,000, 4 / 4, 4 substeps)

Because the staggered two-pass Gauss–Seidel model holds particle geometry,
transport, and surface equilibrium vapor pressure constant across batches while
updating gas concentration after each batch, precomputing `(K_coeff, p_eq)`
once per step is algebraically exact and preserves identical RNG draws:

| Batches / Mode | Reference (ms) | Optimized (ms) | Mixed prec. (ms) | Speedup (opt / mp) |
| --- | ---: | ---: | ---: | ---: |
| 10 batches (`half`) | 66.50 | 10.89 | 10.47 | 6.11× / 6.35× |
| 20 batches (`random`, shuffled) | 103.24 | 14.53 | 13.85 | 7.10× / 7.45× |
| 50 batches (`half`) | 191.77 | 38.74 | 38.57 | 4.95× / 4.97× |

### Strategy support and multi-step distribution validation (`--matrix`, 4,096 slots)

| Strategy configuration | CPU ref → opt (speedup) | GPU ref → opt / mp (speedup) | GPU max rel. mass diff (opt / mp) |
| --- | ---: | ---: | ---: |
| `CondensationLatentHeat` + `WaterBuckStrategy` | 3.58 → 0.61 ms (5.90×) | 1938 → 246 / 259 µs (7.88× / 7.47×) | `5.4e-14` / `1.4e-5` |
| `ActivityKappaParameter` + weighted `SurfaceStrategyVolume` + `WaterBuckStrategy` | 4.90 → 0.99 ms (4.93×) | 1898 → 251 / 246 µs (7.55× / 7.71×) | `1.4e-14` / `1.8e-6` |
| `ActivityBAT` (2-vapor) + `[WaterBuckStrategy, ConstantVaporPressureStrategy]` | 6.03 → 1.61 ms (3.74×) | 1982 → 426 / 500 µs (4.65× / 3.96×) | `9.1e-15` / `7.5e-7` |

For small single-vapor isothermal or latent-heat ideal/$\kappa$ CUDA workloads
($N \le 1{,}024$, static surface tension, chunked reduction), both `optimized`
and `mixed_precision` execute all four substeps (including latent-heat energy
and resolved slot retirement) inside one cooperative block kernel (`1 × 512`
uncaptured isothermal: `1855 → 199 / 185 µs/step`, `9.3× / 10.0×`; latent
heat: `1975 → 177 / 180 µs/step`, `11.2× / 11.0×`). On autonomous RK23 runs,
FSAL reuse in `CondensationODE` and host-driven `GPUCondensationODE` cuts rate
calls from $4N$ to $3N + 1$.

In the 64-step four-vapor time-evolution check (`256` slots, `0.0064 s`)
compared against an independent CPU `CondensationODE(method="ros3", rtol=1e-9)`
oracle, `reference` and `optimized` agreed identically on size-distribution
quantile errors (`D10 / D50 / D90`: `7.71e-5 / 3.09e-5 / 1.22e-5 nm`), signed
per-species gas errors (`+1.26e-8, +6.72e-9, -9.36e-9, -4.45e-8`), and max
relative particle mass error (`6.853e-6`); `mixed_precision` stayed within
`6 × 10⁻⁸ nm` on size quantiles and `6.855e-6` max relative mass error.

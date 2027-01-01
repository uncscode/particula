# Comparing grouped statistical full-pair implementations

Use this opt-in benchmark to compare implementation costs at fixed physics.
Run from a clean checkout with NumPy and Warp installed. The default run
requires physical CUDA and stops on missing devices or failed gates. Save the
console log alongside the JSON to distinguish Warp cache hits from compilation.
On a shared workstation, record competing workloads and rerun in isolation
before drawing performance conclusions.

```sh
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -Werror --no-cov scripts/tests/grouped_benchmark_test.py
python -m scripts.coagulation_validation.grouped_benchmark \
    --repeats 11 --output grouped.json
```

Use a fresh output path. A failed run leaves any previous file untouched.
For a host-only check, append `--numpy-only`. The tests have no timing
thresholds and can skip unavailable devices. The full command cannot.

## What stays fixed

Each paired observation starts from identical synthetic wet carbon and
sulfate cohorts, cycling charges −1, 0, +1 and 128.25 members per cohort.
One box has 7 or 257 live cohorts and the other is empty. Roots 1729 and
1730 start at counter zero. The two routes come from the shared kernel matrix.
The Brownian and hard-sphere charged laws each run at 290 K and 100 kPa
for one second, with one flank interval, 32 jumps allowed per box and
65,536 unordered pairs allowed per race. Each jump groups at most eight
binary encounters. NumPy optimized caches eligible pair kernels and updates
affected entries. Warp optimized uses tiled grouped races. Both reference
modes rebuild rates.

Air volume in m³ is N² × 10⁻¹⁵ / (16 × activity), where N is initial
represented number and activity is 0.1 or 5. This keeps expected work
comparable across widths while changing concentration between dilute and
dense cases. Read the actual initial event rate in inverse seconds in the
report. This design measures a terminal wait or a few updates at two table
widths. It does not measure sustained exhaustion or a fixed-concentration
scaling law.

## Acceptance before comparison

Every restored output must validate, conserve each dry species and water
per box within relative error 2 × 10⁻¹² and conserve net charge with the
same relative tolerance plus 10⁻¹⁰ elementary charges absolute. Require
nonnegative populations, exact clocks and seeds, and zero tickets in the
empty box. These fixtures have full packets, zero dilute or three dense
jumps and a final unsuccessful wait. Each accepted jump spends two tickets
and removes eight members. NumPy jump counts follow from the counter.
Warp also supplies independent accepted counts.

Require exact same-mode replay of the recorded observables with and without
an initial rate probe. Against NumPy reference, require identical counters,
jump counts and number loss. Compare initial rates, cumulative dry number,
dry mass, species by diameter and mass fraction, and number and dry kg
above 200 nm dry diameter with relative tolerance 2 × 10⁻¹² and zero absolute tolerance.
Dry diameter cutoffs span 50–500 nm on 65 logarithmic points. Fraction cutoffs
run from zero to one in tenths. All cohorts share a 1:2 dry carbon to
sulfate mass ratio, so the fraction check cannot detect composition mixing. The JSON includes reference spectra and
absolute errors from the first comparison. One deterministic stream checks
implementation agreement only. Cap bias, variance, onset times and timestep
accuracy require independent ensembles. Near-one cutoffs and fractional
exhaustion have separate regressions in the statistical coagulation GPU tests.

## Reading costs and uncertainty

- Module loads include JIT or cached loading. Warp CPU preloads the
  single-thread variant and CUDA preloads the 256-thread variant. Check
  the log for later loads of the same modules under different hashes.
  A late load puts that cost inside the first call. First calls, the initial
  race probe and memory instrumentation stay outside warm samples.
  Each warm sample uses a fresh carrier with warmed code. Setup includes
  host construction and any upload. Restore includes download and host
  reconstruction on Warp and just result access on NumPy.
- Step time includes updates, allocation, status reads and synchronization.
  Final sync is the last fence inside step time, including timer overhead.
  NumPy includes layout construction and shape restoration in the step.
  Warp assigns those costs to setup and restore. Compare step ratios within
  each backend and use total time for comparisons across backends.
  Total adds setup, step and restore. The initial race probe includes pair
  and kernel work without advancing the state. Its costs overlap the step.
  Fused Warp kernels prevent deriving isolated collision time by subtraction.
- A separate NumPy replay instruments matrix or cache construction, pair
  extraction, hazard calculation, collisions and cache updates. Logical pair
  evaluations sum the upper triangle including diagonal across races,
  including the terminal wait. Cache reuse, symmetric matrix work and
  device reductions make physical kernel call counts different.
- Traced peak bytes cover host allocations visible to tracemalloc for a
  separate checked trial. Warp reports a mechanism-specific planned device
  workspace bound and the cohort arrays plus counter bytes in each transfer
  direction. These exclude runtime overhead and additional forcing and
  diagnostic traffic. Hardware memory high-water marks and bandwidth
  require a device profiler.
- Alternate mode order across paired repetitions. Read median and empirical
  10th–90th percentiles of reference step time divided by optimized step
  time. Above one favors optimized. Treat intervals spanning one as
  inconclusive. Opposite clear results at the two widths only bracket a
  possible crossover. Repeat on an idle device with intermediate widths
  before choosing a threshold. Percentiles describe timing scatter on this
  machine, without estimating physical sampling uncertainty.

Coverage is limited to these two routes and direct statistical steps.
Prepared capture, other matrix laws, resolved and super-droplet solvers,
and changes to sampler or cap need separate qualification.

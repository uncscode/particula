# Particle mass precision across four size scales

How closely can you recover a particle’s size after rounding its component
masses? The tests compare three storage formats with double precision for
particles ranging from nanometre clusters to cloud droplets. Start with the
[150 nm particle](#construction-rule) to check the mass calculation before
attributing a difference in radius to rounding. The
[qualification record](mass-precision/decisions.md) explains why production
storage retains double precision.

## Deterministic cases

In `particula/gpu/tests/mass_precision_study_support.py`,
`_build_mass_precision_cases` sets the radius of the first particle in
the first box for each case. The other five particles have scaled masses.

1. `npf_cluster` — new-particle-formation cluster, target radius `1.5e-9 m`
2. `five_to_ten_nm` — 5-10 nm particle, target radius `7.0e-9 m`
3. `accumulation_mode` — accumulation mode, target radius `1.5e-7 m`
4. `cloud_droplet` — cloud droplet, target radius `1.0e-5 m`

The tests in `particula/gpu/tests/mass_precision_cases_test.py` pass the
fixture’s `concentration` array to `ParticleData` as `population`. Its
entries are represented counts. The arrays use `np.float64` and the
following shapes:

- `masses -> (n_boxes, n_particles, n_species)`
- `concentration -> (n_boxes, n_particles)`
- `charge -> (n_boxes, n_particles)`
- `density_kg_m3 -> (n_species,)`, passed as `density`
- `volume -> (n_boxes,)`

## Density assumptions

- `npf_cluster`: `1000.0 kg/m^3`
- `five_to_ten_nm`: `1100.0 kg/m^3`
- `accumulation_mode`: species densities `[1200.0, 1800.0] kg/m^3`
- `cloud_droplet`: species densities `[1000.0, 1770.0] kg/m^3`

## Volume-fraction assumptions

- `npf_cluster`: `[1.0]`
- `five_to_ten_nm`: `[1.0]`
- `accumulation_mode`: `[0.65, 0.35]`
- `cloud_droplet`: `[0.92, 0.08]`

## Construction rule

For the first `accumulation_mode` particle, a radius of 150 nm gives a
sphere volume of $V = 4\pi r^3/3$ or about 1.41372 × 10⁻²⁰ m³. Split
that volume between the materials and multiply each share by its density.

| Material | Volume fraction | Density (kg/m³) | Mass per particle (kg) |
| --- | ---: | ---: | ---: |
| First | 0.65 | 1,200 | 1.10270 × 10⁻¹⁷ |
| Second | 0.35 | 1,800 | 8.90642 × 10⁻¹⁸ |

The first material occupies 65% of the volume but contributes only 55.3%
of the mass. To recover the radius as `ParticleData.radii` does, divide
each mass by its own density, add the two volumes and take
$r = (3V/(4\pi))^{1/3}$. Use the unrounded masses in the test. Rounding
to the digits shown here can exceed the precision thresholds below.

The three particles in each box have mass multipliers of 1, 1.5 and 2.
The second box applies a further factor of 1.25 to both species. Radius
scales with the cube root of the combined multiplier. For example,
`masses[1, 2]` has 2.5 times the reference mass and gives a radius of
203.58 nm. To obtain a [box inventory](../../../guide/data-model/construction.md#check-the-mass-of-a-mixture),
weight each particle’s mass by its represented count and sum across
particles. Divide by the air volume only for mass per cubic metre.

## Shipped evidence summary

The evidence comes from the baseline tests in
`particula/gpu/tests/mass_precision_cases_test.py`, the comparison suite in
`particula/gpu/tests/mass_precision_metrics_test.py`, and the fast benchmark
helper coverage in `particula/gpu/tests/benchmark_helpers_test.py`.

### Baseline coverage

- Deterministic cases span NPF-scale through droplet-scale particles:
  `npf_cluster`, `five_to_ten_nm`, `accumulation_mode`, and `cloud_droplet`.
- All baseline inputs use explicit `np.float64` arrays and canonical container
  shapes.
- Mixed-species baselines reconstruct expected radii from authored total volume,
  fixed species volume fractions, and documented densities.

### Precision comparison executed candidates

The focused comparison module `particula/gpu/tests/mass_precision_metrics_test.py`
evaluates exactly three study-only candidates against the `fp64` baseline:

1. `fp32_absolute_mass`
   - Store per-species masses as `np.float32`.
   - Reconstruct comparable analysis inputs by casting those masses back to
     `np.float64`.
2. `mixed_precision_mass_plus_density`
   - Keep `density` at `np.float64`.
   - Store `masses`, `concentration`, `charge`, and `volume` as `np.float32`.
   - Reconstruct comparable analysis inputs by casting the candidate-side
     arrays back to `np.float64` before checking mass and radius fidelity.
3. `fp32_total_mass_fp32_mass_fraction`
   - Store per-particle total mass and per-species mass fractions as
     `np.float32`.
   - Reconstruct per-species masses in `np.float64` as
     `total_mass[..., None] * mass_fractions`.
   - Zero-total-mass particles reconstruct deterministically to zeros rather
     than relying on divide-by-zero warnings.

For all three candidates, the study compares reconstructed per-species masses
and derived radii against the baseline `np.float64` fixture values with bounded
`numpy.testing.assert_allclose` tolerances.

### Candidate evaluation thresholds and conservation-sensitive checks

The tests check each candidate against the same four baseline cases.

- pure reconstruction error:
  - relative mass error threshold: `5e-7`
  - relative radius error threshold: `2e-7`
- mixed-scale smallest-particle stress case:
  - relative mass error threshold: `6e-7`
  - relative radius error threshold: `2.5e-7`
- CPU-reference mass-transfer comparison:
  - use `particula.dynamics.condensation.mass_transfer.get_mass_transfer`
  - compare transfer over a 0.75 s step using the baseline and reconstructed
    masses with the same gas supply
  - report both per-particle deltas and aggregate species-total deltas
  - compare each species-total difference with an absolute limit of
    `5e-7` times the largest absolute baseline species transfer total
    plus `1e-30` kg

The fast candidate evaluation suite keeps representative coverage bounded to the shipped four
deterministic cases plus one mixed-scale stress case where nanometer particles
and droplet-scale particles coexist in the same
`(n_boxes, n_particles, n_species)` array.

### Candidate evaluation mixed-scale fidelity finding

The first box contains a 1.5 nm particle and droplets of 10 and 12 µm
radius. The second contains a 2 nm particle and droplets of 8 and 15 µm
radius. All have a density of 1,000 kg/m³. Check the first particle in
each box separately because the droplets dominate the mass sum. The
aggregate test adds the six per-particle masses without population
weights and limits the relative error in that sum to `5e-7`.

### Candidate evaluation zero-mass and zero-volume edge handling

- Zero-total-mass reconstruction remains deterministic for
  `fp32_total_mass_fp32_mass_fraction`:
  - projected total mass is exactly zero
  - projected mass fractions are exactly zero
  - reconstructed masses and derived radii are exactly zero
- Zero-volume / zero-effective-radius paths are exercised with explicit zero
  particle masses and zero mass-transfer rates.
- The fast metric suite is rerun under `pytest -Werror` to keep these paths
  divide-by-zero-warning free.

### Candidate evaluation clamp accounting

When evaporation-oriented comparisons would drive raw updated mass below zero,
the study records three separate quantities:

1. `raw_updated_mass = initial_mass + raw_mass_transfer`
2. `post_clamp_mass = maximum(raw_updated_mass, 0.0)`
3. `clamp_delta = post_clamp_mass - raw_updated_mass`

The executable metrics also report clamp frequency as the number of entries
where `raw_updated_mass < 0.0`, and aggregate clamp delta per species. This
keeps raw reconstruction error distinct from clamp-induced mass changes.

### Candidate evaluation memory-footprint examples

These examples use analytic `shape × dtype-size` accounting only.

| Candidate | Example shape | Formula | Approx. bytes |
| --- | --- | --- | ---: |
| `fp32_absolute_mass` | `10 × 100,000 × 3` masses | `10 * 100000 * 3 * 4` | `12,000,000` |
| `mixed_precision_mass_plus_density` | masses + concentration + charge + volume + density with `10` boxes, `100,000` particles, `3` species | `(10 * 100000 * 3 * 4) + (10 * 100000 * 4) + (10 * 100000 * 4) + (10 * 4) + (3 * 8)` | `20,000,064` |
| `fp32_total_mass_fp32_mass_fraction` | total mass + mass fractions with `10 × 100,000 × 3` | `(10 * 100000 * 4) + (10 * 100000 * 3 * 4)` | `16,000,000` |
| Baseline `fp64` masses | `10 × 100,000 × 3` masses | `10 * 100000 * 3 * 8` | `24,000,000` |

These examples document storage tradeoffs only. They do not change production
runtime schemas or default dtypes.

### Candidate evaluation throughput evidence availability

- Fast default validation remains in
  `particula/gpu/tests/mass_precision_metrics_test.py`.
- Optional throughput evidence lives on the existing benchmark surface in
  `particula/gpu/tests/benchmark_test.py`.
- The candidate evaluation benchmark path records bounded study-only candidate-payload timings for
  three representative case/candidate pairs, including the full documented
  projection payload for each candidate rather than reconstruction-only mass
  casts, and still requires the explicit `--benchmark` opt-in plus CUDA
  availability.
- On machines without Warp or CUDA support, the benchmark module skips cleanly
  for GPU execution, while CPU-only helper coverage remains importable and the
  fast metric suite remains runnable.

## Reproducibility

- No random draws are used.
- Arrays are rebuilt from fixed constants.
- Each baseline comparison uses the same projected values for reconstruction
  and CPU mass transfer. The mixed-scale tests cache one result per
  candidate for the size, aggregate and clamp checks.
- Tests assert exact rerun stability and exact Warp CPU-device round trips for
  representative single-species and mixed-species cases.
- Tests also assert finiteness, nonnegative masses, and malformed-input
  rejection.

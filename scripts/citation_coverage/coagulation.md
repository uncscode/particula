# Coagulation citation inventory

Paths below are relative to `particula/dynamics/coagulation/`. The checked
[records](records/) trace individual definitions and calls. A catalog entry
identifies the source of a method. A run can claim that method only where
capture tracks its contribution to a returned result or an accepted update.

## Discrete CPU calculations

- **Shear.** `turbulent_shear_kernel.py` uses the pair coefficient in
  [Saffman and Turner (1956), Eq. (1)](https://doi.org/10.1017/S0022112056000020).
  Their coefficient uses radii. Cubing the diameter sum multiplies the volume
  factor by eight, so the factor under the square root drops by 64.
  `coagulation.shear.kernel` covers the shear term alone. Supplying viscosity
  bypasses the air law. Zero dissipation gives a zero
  matrix and earns no shear or viscosity credit. Without material rows,
  the strategy bypasses the law altogether.
- **Thermal motion.** `brownian_kernel.py` and the Brownian and charged
  strategies distinguish optimized tiles, the reference calculation and
  fallback. See the Brownian and charged records for the transport and
  Gopalakrishnan–Hogan branches. The aggregate mobility law needs its own
  review. No general implementation credit follows from the theory.
- **Sums.** `coagulation_strategy/combine_coagulation_strategy.py` adds
  material matrices. Direct native kernel queries and accepted discrete
  CPU steps can credit each verified child, including nested sums.
  An opaque child keeps its gap. A failed sibling prevents publication
  of the sum. Excluding self-pairs with one material bin removes the
  entire contribution of each child. Standalone composite rate queries remain unqualified.
  Builders, factories, exports and configuration previews supply no
  execution evidence.
- **Rates.** In `coagulation_rate.py`, Norris supports birth and removal,
  and Shima supports the complementary-parent definition. Neither verifies
  Particula's bin widths, spline, clipping and trapezoid rule or the
  contraction and outer-product loss reductions. Keep the three
  implementation scopes pending in `discrete-coagulation-rates.json`.
  The continuous PDF functions and the fixed-bin population write need
  separate sources.

## Catalog entries awaiting runtime observation

The two uses below reuse [Shima et al.](https://arxiv.org/abs/physics/0701103)
independently of the discrete gain definition. Neither appears automatically
in an observed report.

- **Sedimentation.** `sedimentation_kernel.py` uses the cross section and
  speed difference in Eqs. (3)–(4) for a common air velocity in Eq. (1).
  See `sedimentation-strategy.json`.
  The Stokes and drag speeds, shape factor, mean density and constant or
  callable efficiency need separate evidence. The missing built-in
  efficiency raises an error.
- **Super-droplets.** In `particle_resolved_step/super_droplet_method.py`,
  the integer update follows Eqs. (12)–(14) and (16)–(18). The fractional
  split, bin-pair schedule, single-event cap and opt-in multiple collection
  with pre-draw capacity rejection remain separate gaps.
  The native `_super_droplet.py` pass also splits equal integer counts.
  Review its disjoint matching, probability bounds, charge transfers and
  conservation checks separately from the Brownian proposal in
  `_super_droplet_brownian.py` and window replay in `_brownian_window.py`.

## Other gaps

| Path | Branches requiring independent review |
| --- | --- |
| `turbulent_dns_kernel/` | The Ayala system-state route computes velocity variance and clustering. The geometric kernel uses the DZ2002 relative velocity. The separate AO2008 radial velocity raises `NotImplementedError`. No shear credit applies. |
| `van_der_waals_kernel.py`, `_pair_potential.py` | Hamaker energy, dielectric response, continuum and ballistic enhancement, grid interpolation and excluded pairs. A hard-sphere factor alone cannot establish the dispersion model. |
| `charged_kernel_strategy.py`, `charged_dimensional_kernel.py`, `charged_dimensionless_kernel.py`, `_optimized_cpu.py` | Standalone hard sphere and Dyachkov, Gatti and Chahl laws, including attractive, neutral, repulsive and fallback paths. A shared hard-sphere fit does not identify the enclosing law. |
| `coagulation_strategy/_native_step.py`, `particle_resolved_step/particle_resolved_method.py` | Resolved radius interpolation, direct charged callbacks and fallback, exact slot-pair bounds, random trials and the final merge. Audit both the reference scan and optimized indexing. |
| `statistical_kernel.py`, `statistical_coagulation.py`, `_statistical_size_first.py` | Wet-member matrices, subgroup exclusions, weighted pair races, incremental cache reuse, Brownian proposal thinning and accepted daughter updates. A cached rate need not evaluate a kernel again. |

Device implementations, including `_brownian_resident_window.py`, and ion
attachment have separate owners. The inactive backup of the dimensional
kernel provides no execution path.

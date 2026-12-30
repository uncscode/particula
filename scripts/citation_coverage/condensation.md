# Condensation and evaporation coverage

[Issue #2105](https://github.com/uncscode/particula/issues/2105) covers the
16 production modules under `particula/dynamics/condensation/`, including
the capture helper. Six [records](records/) with the `condensation-` prefix
check the five calculation modules below and
`particula/particles/surface_strategies.py`. Run
`python -m scripts.citation_inventory --check` after editing their symbols,
imports or calls. The remaining files are inventoried here.

## From pressure to a step

| Module | Selected work | Boundary |
| --- | --- | --- |
| `mass_transfer.py` | The coefficient, signed flux, thermal resistance and corrected flux have direct queries. | A supplied coefficient gives no evidence for a transition law. Radius conversions, energy products and standalone proposal limits have no observation hook. |
| `condensation_strategies.py` | Isothermal, staggered and latent strategies use the same pressure gap and transport. The viscosity override replaces the diffusion path and mean speed. | A rate query selects no time stepping. The latent class can fall back to an isothermal rate. An independent heat transition factor differs from heat ventilation. |
| `_native_step.py` | Simultaneous updates limit Euler proposals. Staggered updates limit each batch with the currently available vapor and particle inventories. | Fixed gas still bounds uptake. The exact rounding repair and staggered schedule remain pending. Background references to APC, operator splitting and symplectic integration do not establish these algorithms. |
| `_optimized_cpu.py` | FP64 and mixed-precision geometry, blocked rates, batched rates and frozen staggered inputs use the mapped box plan. | Plan construction and cached values alone give no evidence. Prescribed airflow uses reference arithmetic. The CPU optimizations have no independent contributor reference. |
| `statistical_condensation.py` | Pack positive-count nodes, evaluate physical rates and sum by row or restore evolved flanks. | Rebinding can follow retirement or coincidence. The node approximation remains pending. The fit and a stochastic redraw are separate calculations. |

The [catalog](../../particula/citations/catalog/condensation/methods.json)
distinguishes the water-based balances from their per-vapor extensions.
The flux uses Eq. (1) of Srivastava and Coen. The heat correction follows
the traditional linearization they evaluate in Eqs. (4)–(7). The code
substitutes the local equilibrium pressure in the slope and holds the
other species fixed. It does not implement their quadratic approximation.
Equal vapor and heat enhancements cancel in the resistance ratio while
the numerator still changes.

The docstrings also cite Topping and Bane (including Eq. 2.36),
Seinfeld and Pandis, Jacobson's APC and the PartMC-MOSAIC paper. Their
exact correspondence to these implementations remains unverified.

For Kelvin curvature, `surface_strategies.py` can use a fixed tension,
interpolate material tensions or average within each phase by mass,
moles or volume. Only the curvature relation has a verified source here.
Native ideal activities, the wet, dry and solute branches of κ and the
homogeneous BAT calculation reuse activity scopes. Massless rows do not
establish an activity model even with positive population. Individual BAT fit
regions remain unqualified. The organic-only `ActivityNonIdealBinary`
and prepared, hybrid or custom providers leave the whole call unqualified.
Gas records cover mapped pressure laws, the selected Buck phase, latent
heat laws and conductivity. The direct gas records describe their own
query boundaries. The growth observer does not replay those queries.

## Selection and exclusions

- `species_mapping.py` restricts pairs by declared gas names, partitioning
  and skip indices. Physical weights use counts per box volume or
  trapezoidal integration of a radius PDF. `mass_transfer_utils.py` bounds
  standalone proposals using aggregate evaporation, per-bin mass and vapor.
  Those helpers do not establish use of the native update.
- `__init__.py`, `condensation_factories.py`, and the six files in
  `condensation_builder/` configure or export models. The builder files are
  `__init__.py`, `condensation_builder_mixin.py`, `native_configuration.py`
  and the isothermal, staggered isothermal and latent heat builders.
  They establish no transfer.
- `_citations.py` stages selected uses for a complete direct call.
  `particle_process.MassCondensation` includes the statistical restore.
  `execution._cpu_citations` transfers the observations to the existing
  CPU cycle or recipe transaction. Statistical CPU owners use
  `StatisticalCoupling` and report a cache reuse gap. Only direct
  statistical calls qualify here. Custom dispatch can leave the whole
  call unqualified. Capture checks the statistical entry points and
  assumes their internal node grouping and reconstruction helpers are
  unchanged. Replacing those helpers can invalidate the attribution.
  A failed direct call can retain earlier numerical substeps without
  publishing citation evidence.
- Configuration previews, adaptive callbacks and device kernels are
  separate boundaries. [Issue #2117](https://github.com/uncscode/particula/issues/2117)
  owns adaptive integration. This inventory assigns no growth evidence
  to a solver trial. No direct citation for the exact diffusion defaults,
  airflow inputs, multispecies thermal closure, or energy diagnostic has
  been verified.

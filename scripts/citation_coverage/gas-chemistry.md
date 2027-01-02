# Gas chemistry citation coverage

The [#2106](https://github.com/uncscode/particula/issues/2106) review
screened the non-test Python modules in
[chemistry](../../particula/dynamics/chemistry/) and its
[catalog](../../particula/dynamics/chemistry/catalog/).
The checked [binding](records/gas-chemistry-binding.json),
[EAM](records/gas-chemistry-e3sm.json) and
[selection](records/gas-chemistry-citations.json) records cover the
rate calculations and their attribution. The remaining files have the
branch review below. Run `python -m scripts.citation_inventory --check`
to compare the three records to the code and the [bibliography](../../particula/citations/catalog/gas-chemistry/).

## What a result can establish

Use `citations.collect()` around a direct native `GasChemistry.execute`
call, or enable `capture_citations=True` on `CPUSimulation` and read
`cite(mode="observed")`. The latter retains accepted cycles. A direct
call that raises publishes no evidence, even if an earlier substep remains
in the state. Use separate calls to observe those substeps individually.

- `mechanism.py` validates gas records and separates reaction orders from
  net stoichiometry. Version 1 uses mol/m³ of air. Version 2 adds particle
  material and reactive uptake. These schema numbers identify storage,
  independent of a source model's edition. The package initializer exports
  the mechanism. `ncar.py` converts input syntax.
- `binding.py` compiles each thermal channel. The `constant` and
  `arrhenius` declarations can yield identical coefficients at a given
  temperature. The declared law and compiled parameters determine which
  definition applies. Both multiply concentration powers. A zero flux
  still evaluates the law. No observed scope identifies the origin of
  a user's reaction orders, rate constants or fitted parameters.
- `process.py` advances the closed network with RK23 or ROS3 and stages
  whole boxes, including gas-only updates with statistical particles.
  `gas_budget.py` integrates extents with RK23, including fixed gases,
  scheduled targets, thermal networks, supplied light and host channels.
  `_citations.py` stages the distinct laws after an accepted interval.
  A later box failure discards them. The CPU owner also waits for the
  rest of its cycle. Setup, direct coefficient queries, internal solves,
  budget inspection, custom process dispatch and zero steps supply no
  independent gas citation. Calls inside box callbacks and prepared CPU
  transfers are internal, including when a later operation rejects the result.
  Adaptive control, Jacobians, local decay and
  midpoint checks, compensated sums and splitting need separate evidence.

## Source and parameter boundaries

- In `catalog/`, `sources.py` and `sources.json` pin recipes. `bundle.py`,
  `store.py`, `cli.py` and `__init__.py` supply installation, lookup, locks
  and exports. `readers.py`, `camx.py` and `cmc.py` parse reactions and
  host conventions. `evidence.py`, `inputs.py`, `operators.py` and
  `requirements.py` identify dependencies and blockers. Loading, searching,
  screening or binding a selection gives no execution credit.
- `native.py` converts molecular coefficients to the molar basis and
  encodes even temperature-independent source tuples in the Arrhenius
  form. A citation for that form alone cannot identify the source deck.
  `closed_box.py` checks locks and can evaluate rates during preflight.
  `gas_box.py` builds the material ledger. `gas_forcing.py` handles target
  histories separately from coefficients.
- The isolated `HO2NO2f` lock selects E3SM v3.0.0 chemUCI-Linoz-v3
  reaction 54. `e3sm.py` evaluates the forward falloff law. The EAM
  mechanism, implementation and host parameters have separate uses.
  The original experiments behind the fit remain unverified. The water
  enhancement and individual uci4 and uci5 self-reaction terms are pending.
- `photolysis.py` supplies branch-inclusive J in s⁻¹ at stage times.
  The isolated CAMx 7.20 CB6r5 NO2 lock and a custom mixed network
  both need a history. Neither identifies a dataset from its channel ID.
  `spectral_photolysis.py` can generate synthetic NO2 frequencies from
  flux, cross sections and yields. This separate calculation and all input
  datasets remain outside observed credit.
- Other mechanism editions and fits remain unverified for citation,
  including CAM WACCM TSMLT1 at `405a3f2`, both MCM 3.3.1 inventories,
  WRF-Chem v4.6.1 MOZART, CMAQ 5.5 CRACMM2 and PMCAMx SR-1.0 CB05
  and SR-1.0/SR-1.0a SOAP. `reservoir.py`, `corrections.py` and their
  TSV and JSON tables retain their exact oxygen and species restrictions
  (including [#2215](https://github.com/uncscode/particula/issues/2215)).
  Neither a thermal law citation nor a successful run establishes those
  corrections. `ro2.py` and `soap.py` diagnostics need their own review.

## Other execution paths

`discovery.py`, `observations.py` and `inference.py` enumerate mechanisms,
evaluate observation losses and fit parameters. A forward calculation
cannot identify the fitted dataset or establish a fitting method.
Version 2 mechanisms in `resolved.py`, `resolved_binding.py` and
`statistical.py` can include homogeneous gas reactions even without uptake.
Their per-gas rate sums, including Warp midpoint rounding, and accepted
RK23 rounding corrections add no observed `GasChemistry` credit. The
[resolved chemistry guide](../../docs/guide/processes/resolved-chemistry.md#run-record-and-resume)
describes the numerical methods and their limits.
Gas, resolved and statistical adapters (`adapter.py`,
`resolved_adapter.py`, `statistical_adapter.py`) and device kernels
(`device.py`, `resolved_device.py`, `_resolved_device_opt.py`) have
separate execution and acceptance boundaries. No device, statistical
coupling or cached result is qualified by the native CPU checks here.

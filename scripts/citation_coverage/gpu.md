# Which Warp calculations have citation evidence?

A kernel can evaluate several models in one launch, skip inactive slots or
retry a rate outside a fast approximation's range. An import, prepared plan
or launch alone cannot identify which calculation supplied the result.
The table below groups the non-test Python modules in `particula/gpu/` and
`particula/optics/gpu/` by that decision. File stems omit `.py`. Only the
[statistical loss owner](records/gpu-statistical-loss.json) is enrolled here.
Use the [catalog checks](../../docs/contribute/CONTRIBUTING.md#edit-the-citation-catalog)
for its checked definitions and call sites. The rest is a manual inventory.

## Observed statistical loss

[WarpStatisticalLoss.step](../../particula/gpu/statistical_loss.py) reads
status and totals before committing a step. The prepared single-process
owner delegates to it. The [reference kernels](../../particula/gpu/kernels/_statistical_loss.py)
and [optimized kernels](../../particula/gpu/kernels/_statistical_loss_opt.py)
share the following scientific decisions.

| Evidence in the accepted step | Attribution |
| --- | --- |
| Positive dilution frequency, nonempty gas matrix | `gas_survival` applies exponential decay to kg/m³ even when particle counts are random. Reuse `dilution.decay`. The frequency is supplied. |
| Positive dilution frequency, live expected counts | The same factor scales counts at fixed volume. At zero integrated depth the fused update copies counts without using the factor, so only a separate gas calculation can select decay there. Above depth 700, attenuation can use the logarithm of the amount. Binomial thinning alone does not return the deterministic concentration. |
| Live neutral wall calculation | Reuse `wall.spherical`, `wall.rectangular` or `wall.cylindrical` from the translated input geometry. For the optimized sphere, require a positive removal because `_spherical_wall_rate_fast` can return zero before evaluating the law. Valid zero-removal steps are indistinguishable here. For a cylinder of radius R the two box widths are 2R, so the side term contains 1/R. Charged and coupled configurations lack a per-member witness for the electric branch. |
| Positive removed count or finite positive survivor minimum | The accepted particle inventory selects `loss.statistical.expected` or `loss.statistical.binomial`. An extinct population still counts on the step that removed it. Padding, zero and the fused kernel's positive infinity sentinel supply no evidence. |
| Reference inventory | `reduce_sink` loops over slots per box and field. Select `loss.statistical.sink.serial.cpu` or `.cuda` according to the bound Warp device. Different fields can run in parallel. |
| Optimized inventory | Expected dilution and the field-free, uncharged spherical kernel fuse the update with the sink. Other branches use `reduce_sink_tiled`. CUDA uses Warp tile sums and minima in both paths (`loss.statistical.sink.tiled.cuda`). Warp CPU selects `loss.statistical.sink.optimized.cpu`, pending implementation evidence. |

Warp [1.11.1](https://github.com/NVIDIA/warp/blob/v1.11.1/warp/_src/context.py#L7029-L7032)
forces one lane per CPU block. In
[1.20.1](https://github.com/NVIDIA/warp/blob/v1.20.1/warp/_src/context.py#L12060-L12086)
`_resolve_launch_block_dim` makes larger CPU blocks optional. A call to
`launch_tiled` alone cannot establish cooperative reduction on CPU.

The [catalog](../../particula/citations/catalog/chamber-loss/methods.json)
links the primitives to their definitions in Warp. It leaves the general
wet inventory, serial slot loop, wet reconstruction and bounded geometric
gap sampler pending. The minimum and total in the existing ledger suffice
for selection. There is no new transfer or synchronization. The
[selection tests](../../particula/gpu/tests/statistical_loss_citations_test.py)
compare with the native CPU statistical step and the standalone decay
helper, synchronize the selected device and dispatch the native process
after an unavailable Warp request. Only the standalone CPU helper records
decay. Native statistical execution, including explicit CPU fallback, has
no observations yet.

## Source coverage independent of device execution

The following are candidate physical references, never automatic additions
to a device report. “Pending” means the method is registered without a
verified source. “Unverified” means this inventory did not establish a
specific source for the branch. This distinction also applies when another
backend has already documented the physical model.

| Branch | Existing catalog evidence | Outstanding source review |
| --- | --- | --- |
| Air and particle transport | `gas.viscosity.sutherland`, `gas.mean_free_path`, `particle.transport.knudsen`, `particle.transport.slip`, `particle.transport.mobility`, `particle.transport.friction` and `particle.transport.mean_thermal_speed` carry reviewed uses. | Device-specific Debye quadrature, series and Chebyshev approximations, hyperbolic limits and the κ barrier search remain unverified. A transport law does not establish the algorithm for its limiting cases. |
| Wall loss and dilution | The three neutral shapes and `dilution.decay` above have sources. `dilution.exchange` requires an actual flow-to-volume calculation. | `wall.charged`, `wall.coupled` and whole-slot `wall.resolved` remain pending. |
| Collision rates | `coagulation.brownian.collection` and `coagulation.brownian.kernel` cover physical terms. `particle.coulomb.potential`, `particle.coulomb.kinetic`, `particle.coulomb.continuum` and `coagulation.charged.hard_sphere` have sources. | `coagulation.charged.cutoff` is pending. Device table interpolation, optimized pair reuse, subcycling and statistical event sampling remain unverified. |
| Thermodynamics and growth | `gas.vapor_pressure.buck.ice`, `gas.vapor_pressure.buck.liquid`, `gas.thermal_conductivity` and `activity.kappa` have sources for their own assumptions. | `gas.vapor_pressure.constant` is pending. The four-step coupled limiter, weighted node update and device heat reductions have no verified implementation source here. |
| Birth and exchange | `nucleation.activation`, `nucleation.kinetic` and the linear balance `particle.statistical.exchange` have sources. | `nucleation.demand`, `nucleation.resolved`, `nucleation.statistical`, `particle.statistical.exchange.network` and `particle.statistical.exchange.parcel` remain pending. Device resampling and regrouping are unverified. |
| Other device algorithms | For ion fits versus mobility, accepted RK23 versus ROS3 stages, and Mie versus shortwave calculations, compare the corresponding CPU attribution before reuse. | No implementation source verified here for conditioned ion tables, omitted bounds, parcel solves or replay, optical recurrences, adjoints, retrieval and layer adding. |

## Remaining backend gaps

These paths lack a reviewed observation of the accepted device result. A
matching physical equation can already have a source. The final column
identifies what needs separate review before adding implementation credit.

| Module group | Branches to distinguish | Evidence still needed |
| --- | --- | --- |
| `properties/gas_properties`, `particle_properties`, `kappa_kohler` | Sutherland viscosity, molecular path, partial pressure, Knudsen number, slip, mobility, diffusion, settling, thermal speed, friction, Debye and hyperbolic limits, Kelvin and transition factors, critical dry diameter | Trace evaluated inputs versus supplied or reused transport. Check limiting forms, the Debye quadrature and the equilibrium peak search separately. |
| `dynamics/wall_loss_funcs`, `kernels/wall_loss`, `_wall_loss_native`, `dilution` | Direct or selected boxes, neutral settling and diffusion, image and drift corrections, coupled films, whole-slot draws and scalar or per-box exponential dilution | Separate selected live slots and accepted writes from preflight. Direct dilution enqueues work. The caller owns synchronization. Statistical geometry evidence above does not identify an internal slip or Debye branch. |
| `dynamics/coagulation_funcs`, `van_der_waals`, `kernels/coagulation`, `_coagulation_*`, `_brownian_parallel`, `_super_droplet_*` | Brownian collection, charged transition and zero-product limits, hard spheres, sedimentation, turbulent shear and capture tables. Pair selection, fixed or adaptive subcycles and super-droplet windows | Distinguish evaluated rates from accepted collisions. Check the transport cache, failed trials, pair sampler, interpolation and reduction independently of CPU kernel papers. |
| `dynamics/condensation_funcs`, `kernels/condensation`, `_condensation_*`, `activity_guard`, `thermodynamics`, `_vapor_pressure` | Constant or Buck pressure, ideal or κ activity, surface and heat terms, enabled species, inventory limits, four fixed substeps, optimized and parallel sums | Identify actual laws per material and phase, cache refreshes, capped transfers and reconciliation. CPU adaptive solver references do not establish the fixed update. |
| `dynamics/ion_attachment`, `ion_pair_data`, `mobility_attachment`, `kernels/ion_*` | Fitted LF2013 rates, omitted repulsive bounds or rejection, mobility estimates, pair injection, exclusions and neutral cleanup | Track evaluated table rows separately from cached rates, bounds, source configuration and rejected inputs. |
| `kernels/nucleation`, `slot_management`, `exhaustion` | Source demand, gas limitation, free slots, resampling, volume scaling and commit | Verify the source law and actual admission path. Selecting capacity does not establish a birth. |
| `kernels/communication`, `environment`, `cohort`, `crossings`, `parcel_motion`, `parcel_replay` | Volume evolution, gas or particle transfer, motion, local replay, cohort merges and threshold crossings | Separate conservative transfers from observations and map construction. Identify the accepted exchange and threshold rule. |
| `kernels/parcel`, `forced_parcel`, `_forced_air`, `_forced_ledger`, `parcel_rk23`, `parcel_ros3` | Implicit relaxation, prescribed forcing, embedded explicit trials and linearly implicit solves | Match accepted stages, error norms and linear solves. A proposed step, failed trial or CPU integrator choice is insufficient. |
| `statistical_coagulation`, `kernels/_statistical_coagulation*`, `_statistical_size_first` | Race, tiled or prefix hazards, charge buckets, rare-row recomputation and size-first thinning | Record the final hazard calculation and accepted sampling law. Recomputing a row on device is distinct from explicit CPU fallback. |
| `statistical_condensation`, `statistical_ions`, `statistical_source`, `statistical_pipeline`, `kernels/_statistical_ions_opt`, `_statistical_pipeline` | Weighted shape nodes, ion updates, source admission, gather, scatter, loss and cleanup | The coupled pipeline can invoke loss kernels without the enrolled owner. Track the accepted cycle and its order before assigning uses. |
| `statistical_exchange`, `statistical_transport`, `kernels/statistical_transport` | Frozen network weights versus two-parcel subgroup transfers and regrouping | Distinguish actual transfers from empty donors, failed packing, snapshots and layout-only changes. Check row allocation separately from the linear balance. |
| `optics/gpu/mie`, `_complex`, `cross_sections`, `angular`, `population`, `bulk`, `_bulk`, `column` | Small-argument series, continued fraction, coefficient recurrence, efficiencies, angular or Mueller quantities, weighted sums and column opacity | Require valid status and consumed cases. A CPU Mie reference cannot establish a particular recurrence, truncation or accumulation. |
| `optics/gpu/derivatives`, `inverse`, `retrieval`, `shortwave`, `_shortwave`, `shortwave_resident` | Analytic slopes, adjoints and retrieval, discrete ordinates, layer adding, flux and view radiance | Identify accepted retrieval updates and solved columns separately from trial work, uploaded inputs, quadrature preparation and workspace reuse. |

Package initializers, `conversion`, `warp_types`, `population_metadata`,
`species_mapping`, `nucleation_species_mapping`, `statistical_particles`,
`kernels/_population_validation`, `_tiled_status` and optics `state` and
`workspace` provide binding, validation, status or storage. Those operations
alone establish no aerosol model. A helper called during preparation can
have its own CPU evidence without establishing device execution.

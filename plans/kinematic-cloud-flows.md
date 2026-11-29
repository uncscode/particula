# Kinematic cloud flows and aerosol transport

Give a researcher one atmospheric velocity field they can sample at a point,
follow with an air parcel, or use to transport aerosol across a grid. Start
with a marine stratocumulus eddy. Use that case to establish the boundary
between `particula.flow`, which describes the atmosphere, and
`particula.coupling`, which applies forcing to a particular representation of
particles or gas. Then extend the design to the six cloud regimes below.

## Implementation and evidence

The series starts at upstream `8dbf0946e9`. Read the comparison table for
the measured results, reference inputs and limits of each case.
[Prescribed-flow validation](../docs/studies/validation/prescribed-flow/index.md)

| Stage | Implemented capability | Reproducible evidence |
| --- | --- | --- |
| 1 | VOCALS stratocumulus, separate wind and profile, dry-mass face transfers, schema-2 recording and restart | [Marker crossing and tracer refinement](../docs/studies/examples/gas-transport/stratocumulus_eddy.py) |
| 2 | Uniform, sounding, time-interpolation and dune physics in `particula.flow`, with existing coupling strategies retained | [Coupling tests](../particula/coupling/tests) |
| 3 | Tabulated and sinusoidal parcel ascent, plus propagating and evanescent linear mountain waves | [Activation and water budget](../docs/studies/examples/thermodynamics/parcel-experiments/transient_parcel.py) · [Mountain-wave saturation exposure](../docs/studies/examples/thermodynamics/parcel-experiments/mountain_wave.py) |
| 4 | Explicit dry-air inlet concentrations, symmetric scalar diffusion, and particle settling and stochastic displacement | [Air markers and settling spheres](../docs/studies/examples/gas-transport/cloud_particle_settling.py) |
| 5 | KiD-A Hawaiian cumulus, column, marine roll and GATE squall, with Fortran reference sections and open-boundary budgets. Lund shares the face stencil and keeps its original open-top circulation. | [KiD-A source extraction](../studies/kinematic-clouds/README.md) · [Storm particle fates](../docs/studies/examples/thermodynamics/prescribed-clouds/kid_squall_line.py) |
| 6 | Hourly frontal trajectory replay with source-specific conversion from ICON water mass fractions to the dry-air basis | [KIT retrieval and checksums](../studies/kinematic-clouds/frontal/README.md) · [Trajectory replay](../docs/studies/examples/thermodynamics/prescribed-clouds/frontal_trajectory.py) |

The sections below preserve the original design and acceptance rationale.
The first case uses an explicit dry-air carrier and the paper-era
`37967bce` normalization. The parcel-history and open-inlet stages precede
KiD-A because its column and squall examples use those interfaces.
Live host exchange and two-way solver integration have their own
[CFD coupling plan](cfd-coupling.md).

## 1. Establish the package boundary with one eddy

Today `SpatialFlow.sample` returns six columns of wind and thermodynamics.
The same class constructs aerosol parcel traces and integrates grid face
transfers. `FlowFactory` constructs both spatial providers and replay
providers. The Lund cloud-eddy study also evaluates a study-specific wind on
device. These give us existing consumers against which to test the split.
[SpatialFlow](../particula/coupling/flows.py) ·
[Factory](../particula/coupling/flow_factory.py) ·
[Lund study](../studies/lund-freezing/cloud-eddy/physics.py)

| Proposed owner | Responsibility in the first delivery |
| --- | --- |
| `particula/flow/kinematic/stratocumulus.py` | Evaluate the published eddy, its streamfunction and the reference dry-air density it requires. Accept positions in metres and elapsed time in seconds. Return east, north and upward air velocities in m/s for an array of shape `(n, 3)`. A vertical section has zero northward wind and a declared physical thickness when used as a grid. |
| `particula/flow/` | Own the spatial sampling convention and reusable atmospheric profiles. Pair the wind with an explicit temperature (K), pressure (Pa) and water-vapor mixing ratio (kg/kg dry air) profile for a case. Expose the eddy from its concrete module first. Keep imports independent of aerosol state, grid runners and replay files. |
| `particula/coupling/` | Adapt wind and profiles to the current six-column sample, parcel traces and accepted grid intervals. Keep grid geometry, inventories, mixing, particle slip, boundary actions, recording and host exchange here. Register the eddy as a spatial provider through the existing factory so current examples have a familiar entry point. |
| `particula/dynamics/` | Continue to own prognostic parcel thermodynamics and microphysics. Each experiment states whether it samples an environmental humidity history or evolves a parcel's vapor, temperature and liquid water. Book any prescribed reservoir exchange explicitly. |

Use the eddy in Arabas et al., section 2, on its 1.5 km by 1.5 km domain.
For width $L$, depth $H$, dry-air density $\rho_d(z)$, and mass
streamfunction amplitude $A$ in kg m⁻¹ s⁻¹, use

$$
\psi=-A\sin(\pi z/H)\cos(2\pi x/L),\qquad
\rho_d u=-\partial_z\psi,\qquad \rho_d w=\partial_x\psi .
$$

Match the paper's sign, normalization, density profile and physical
coordinates against its reference setup. Use the published horizontally periodic geometry and impermeable vertical boundaries. Record the resulting peak wind
and its location. A speed parameter and a mass-streamfunction amplitude
have different units. Keep the separate KiD-A peak-wind cases (0.25 and
1 m/s) as named sensitivity runs with their own initialization and timing.
[Arabas et al., equations 1–2](https://gmd.copernicus.org/articles/8/1677/2015/) ·
[KiD-A case specifications](https://adehill.github.io/KiD-A/)

### Grid and parcel acceptance

- **Parcel.** Integrate an off-center zero-slip marker with the point
  sampler. In the steady field, its streamfunction stays constant. Compare a
  crossing time against independent quadrature along that streamline. Check
  stations in both branches, periodic wrap, stagnation points, and zero
  normal velocity at the lid and floor.
- **Grid.** Begin with constant density. A difference of streamfunction at
  face endpoints, multiplied by slice thickness and elapsed time, gives the
  signed dry-air mass crossing the face. Divide by the constant density to
  obtain the existing swept-volume input in m³. Evaluate a shared face once.
  Check opposite signs in adjacent cells and zero summed dry-mass flux in each cell.
- **Stratified case.** Use the same endpoint oracle for dry mass with
  varying density. Test a uniform tracer mixing ratio $q$ initialized as
  $q M_{d,i}$ kg in cell $i$, where $M_{d,i}$ is integrated cell dry-air
  mass. Transport must preserve both the mixing ratio and total tracer mass.
  If the current volume-based update fails this test, add an explicit
  dry-mass forcing representation and donor mixing-ratio update for this
  path. Keep units and measure in recording metadata, version any new
  archive layout and retain reading of existing volume-based forcing.
  Qualify the stratified grid only after this test passes. [Existing volume-flux contract](../docs/theory/dynamics/prescribed-transport.md)
- **Backend.** Use NumPy as the reference implementation and
  compare point fields, transfers and transported inventories separately on
  Warp CPU and actual CUDA for supported device paths. Document host
  orchestration of parcel tracing and recording. A device-sampled wind
  alone does not qualify device-resident end-to-end transport.

## 2. Ship the first test and example through normal user entry points

Publish a single example asking *how closely do an air marker and a tracer
patch follow the same eddy?* Construct the flow using its documented import,
release a zero-slip marker and a compact passive patch in the rising branch,
and record and replay the grid forcing. Plot the streamfunction and marker
path, the grid concentration at common times, and the tracer mass residual.
Compare patch centroid and spread under mesh and timestep refinement. A
finite patch samples shear and a grid introduces numerical diffusion, so
use the marker streamline and inventory balance as separate controls.

| Test level | Required evidence |
| --- | --- |
| Unit, adjacent to `flow/kinematic` | Independent analytical velocities at interior points, dimensions, phase and signs, vertical boundaries, periodicity, and dry-mass continuity. Cover zero amplitude, empty batches, invalid shape, nonfinite input, nonpositive density and out-of-domain height. Specify the domain policy for each family. |
| Coupling, adjacent to existing grid tests | Verify face orientation, slice thickness, time integration and dimensions. Compare a direct interval with its saved/reloaded equivalent. Verify a rejected interval leaves time and inventories unchanged. Exercise historical volume-based replay. |
| Integration, in `particula/integration_tests/` | Use the public factory, parcel trace, recording and grid runner. Close budgets for a passive named gas and a discrete aerosol bin. Check represented counts, particulate species kg and gas kg separately, including unequal physical cell volumes. Compare a restarted run to uninterrupted execution. |
| Worked example, in `examples_tests/` | Run a compact deterministic case using the example's actual calculation path. Replot from saved values. Run the registered full example separately to generate the published result. |

Choose tolerances from floating-point precision, independent reference
accuracy and observed refinement before accepting a result. Record maximum
errors, mass residuals, resolutions and backend with the first example.

## 3. Migrate established providers behind the working adapters

Move the reusable physics of uniform wind, soundings, changing soundings
and the prescribed dune into `particula.flow` after both eddy consumers
work. Move the velocity/profile parts of the dune first. Its bed impact,
pickup and parcel construction have separate consumers. Keep replay
builders, grid runs and mixing with coupling. Reuse the current factory
and preserve documented imports, existing strategy keys, accepted-interval
timing, SI columns, archive interpretation and checkpoint signatures for
existing cases. Exercise the OpenFOAM cavity, turning-sounding and dune
regressions before switching their internal providers. The study-local Lund
eddy becomes a reuse candidate only after comparing its equations, boundary
conditions and device behavior. [Current usage](../docs/guide/processes/parcels.md) ·
[Coupling regression suite](../particula/coupling/tests) ·
[CFD replay control](../docs/studies/validation/prescribed-flow/cavity_replay.py)

## 4. Expand by meteorological regime and forcing capability

Implement each row with the named source, a reproducible parameter set, an
independent reference and a particle or parcel use case. Spatial fields can
drive point trajectories and grids once their face transfers are qualified.
A column or trajectory can drive parcel experiments directly. Promote a
parcel history to a spatial case only when a source also specifies its
horizontal structure, closure and boundaries.

| Case | What to deliver | Acceptance comparison |
| --- | --- | --- |
| Marine stratocumulus | Use the steady eddy above. Add KiD-A spin-up and weak/strong wind cases as explicit presets. | Reproduce the specified ramp and peak speeds. Compare circulation time and aerosol residence for the two speeds. [KiD-A](https://adehill.github.io/KiD-A/) |
| Shallow cumulus | Implement the time-dependent Hawaiian shower streamfunction, its compensating flow and background shear. Provide the simpler KiD-A vertical-column updraft separately. | Check the published 1, 8 and 2 m/s updraft stages and positions against Appendix A. Test accepted intervals across forcing knots and split at face-flow reversals so each donor is represented. [Morrison & Grabowski](https://journals.ametsoc.org/abstract/journals/atsc/64/8/jas3980.xml) |
| Orographic and lenticular cloud | Implement a linear mountain wave for a documented ridge, reference wind and stratification. Keep the existing kinematic dune available for its terrain-following applications. | Recover the linear lower-boundary condition $w=U\,dh/dx$, the predicted vertical wavelength or evanescent decay, and vanishing perturbation for flat terrain. Record the small-slope and stability assumptions. [Smith & Barstad](https://training.weather.gov/wdtd/courses/woc/winter/physiogeographic/cool-season-orographic/story_content/external_files/Smith%20and%20Barstad%202004.pdf) |
| Wave-driven cirrus | Supply a parcel vertical-velocity history with amplitude, period and phase. Start with the published 0.30 m/s amplitude and 600 s period. | Compare integrated height to the exact sinusoidal displacement, including zero net displacement over a period. Test the temperature and ice response separately if an ice process is enabled. [Cirrus parcel experiment](https://journals.ametsoc.org/view/journals/atsc/55/11/1520-0469_1998_055_1940_dioccf_2.0.co_2.xml) |
| Cumulonimbus in a squall line | Recover the published 2-D storm-relative prescription with its narrow convective core, broad stratiform ascent and underlying descent. Capture the sounding, shear, boundary fluxes and reference frame with the case. | Compare velocity sections, widths, extrema and air and tracer transfers through the open boundaries. Track particle residence and exit by region. [Sławinska et al.](https://doi.org/10.1002/qj.450) |
| Frontal altostratus and nimbostratus | Add a sourced warm-conveyor-belt parcel history with pressure, time and thermodynamic provenance. Use geometric height or a documented pressure-to-height conversion where required by the consumer. | Reproduce the source trajectory's timing and total ascent; test interpolation at the original times. The 600 hPa in 48 h selection criterion alone cannot determine a velocity history. [Frontal case](https://journals.ametsoc.org/view/journals/atsc/70/2/jas-d-12-0147.1.xml) · [Trajectory selection](https://acp.copernicus.org/articles/24/14073/2024/) |

For each literature case, pin the equation/table or reference-code revision,
input units, coordinate system and parameter provenance. For downloadable
inputs record retrieval instructions, source and checksum. If a figure is
the only reference, state digitization uncertainty. Report an idealization
as such until its source comparison is available. Large-scale subsidence
from a stratocumulus LES belongs among background forcings. Its prescribed
descent cannot supply cloud-scale overturning. [DYCOMS-II RF01](https://doi.org/10.1175/MWR2930.1)

## 5. Demonstrate particle response and document the physics

Each example below should answer one question with a paired control. Include
new class docstrings alongside their implementations. Consolidate derivations
and cross-case guidance once the corresponding flows have been checked.

| Worked example | Forcing and observable result |
| --- | --- |
| Which particles stay in the stratocumulus circulation? | Release an air marker and two settling size classes at the same position. Plot trajectories, first bed-contact times and suspended/deposited fractions. Recover the zero-slip marker and still-air settling time as controls. Close represented number and species mass across all fates. |
| How does transient cumulus ascent change warm-cloud activation? | Hold aerosol and the initial sounding fixed. Compare the transient ascent with a stated reference updraft. Plot parcel cooling, supersaturation and activated fraction against height and time. Check the zero-updraft equilibrium and close total water and dry aerosol budgets using the prognostic parcel path. |
| How much additional spread comes from unresolved motion? | Compare equal releases with zero and specified eddy diffusivity. Recover variance growth $2Kt$ in each unbounded uniform-wind direction, then measure spread in the eddy. Report ensemble size, sampling uncertainty and grid refinement separately. [Existing puff control](../docs/studies/examples/gas-transport/turbulent_puff.py) |
| When does a wave expose particles to supersaturation? | Compare mountain-wave crossings or cirrus parcels with different phases. Plot vertical motion and time above a stated saturation threshold. Add growth or freezing only for a supported process with an explicit water budget and an independent response check. |

Add a cloud-flow theory page under `docs/theory/dynamics/` covering
streamfunctions, density weighting, coordinate frames, atmospheric profiles
and applicability by regime. Extend the existing prescribed-transport page
with the face-integral derivation, flux measure, interval segmentation and
particle slip. Extend the parcel guide with a choice between point, parcel,
grid and recorded inputs. Each theory section links to a calculation that
exercises it. [Transport theory](../docs/theory/dynamics/prescribed-transport.md) ·
[Parcel guide](../docs/guide/processes/parcels.md)

Use Particula's Google-style module, class and function docstrings. Document
axes and array shapes, SI units, sign, reference density and frame, domain
and boundary behavior, time dependence, supported devices and actual
exceptions. Cite the primary equation at its implementation. Explain the
difference between prescribed air velocity and particle slip, ambient vapor
and prognostic parcel water, and represented number and number density at
their public interfaces. [Docstring conventions](../plugins/particula-helper/references/docstrings.md)

Publish the examples as percent-cell Python under `docs/studies/examples/`,
with a question, explained code, labeled figures and limitations. Register
each full run and replot in `website/examples.json`. Save compact figure
values, units and provenance alongside the code through `website/results/`.
Connect each study, theory page and guide in the topic registry and navigation.
[Authoring](../website/AUTHORING.md) · [Topic and page placement](../docs/contribute/documentation.md)

## Completion evidence

For each delivery, run the adjacent unit and integration tests with warnings
as errors and the existing coupling regressions affected by that delivery.
Run the matching example tests, Ruff, and the repository type checks for
implementation changes. Record NumPy, Warp CPU and CUDA results separately,
including device, precision and any skipped comparisons. Refresh each
registered full example with `python scripts/docs_examples.py refresh KEY`
and verify its saved-data replot. Run `scripts/docs_topics.py`,
`scripts/check_docs_structure.py`, the example registry checks and the
website build. Inspect the rendered plots, captions and links. Keep durable
comparison results with the prescribed-flow validation studies, with a row
per case recording forcing capability, reference error, budget closure,
tested backend and remaining limitations. [Repository checks](../plugins/particula-helper/references/repository-validation.md) ·
[Prescribed-flow validation](../docs/studies/validation/prescribed-flow/index.md)

# Condensation and chemistry

<a id="condensation"></a>

Compare vapor transfer, particle growth and chemical reaction rates with independent reference calculations.

## Diagnose a disagreement in particle growth

Suppose two calculations conserve total material but predict different particle sizes at the end of an interval. Conservation checks the combined particle and vapor inventory. To check how quickly material moved between them, compare the same particle radius or vapor concentration at matching physical times.

| Question | Comparison to run |
| --- | --- |
| How long should idealized growth take on the CPU? | The [independent radius calculation](../material-properties/process-references.md#compare-dilution-before-and-after-growth) fixes the target at 1.2 µm. Choose the row matching your vapor supply and dilution, then compare radii at that row’s duration. |
| Does the direct GPU step implement its specified update? | Start with the [independent four-substep calculation](direct-kernel/gpu_condensation_parity_walkthrough.py). Use the same initial inventories and step duration, then inspect the particle and gas changes together. |
| Does a fixed step resolve the growth or evaporation? | Use the [condensation timestep study](stiffness.md). Hold the initial state and physical duration fixed and compare the endpoint at smaller steps. Two implementations can agree while sharing the same timestep error. |
| Can the interval between coupled process updates explain the difference? | Follow the [split-step refinement procedure](../../../guide/processes/numerical-integration.md#check-the-split-interval-against-the-accuracy-you-need). Reduce the outer interval with fixed component tolerances, then check the component tolerances separately. |

## When two vapors move in opposite directions

If a droplet gains water and loses an organic, its radius alone can hide
an error in either transfer. In the [two-vapor box](../../examples/thermodynamics/activity/aiomfac_closed_box.py),
check each initial gas pressure against that vapor’s equilibrium pressure
over the curved droplet. In the first case the gas is 2% above equilibrium
for water and 20% below for butanediol. The particle fluxes should start
positive for water and negative for butanediol.

Next add the gas and particle mass concentrations for each species at
each observation. If both sums stay constant but the radius drifts from
the reference, compare the individual reservoir changes at finer steps.
When using an [activity table](aiomfac-sparse/index.md), repeat with
direct activities at the same step size to isolate the effect of
interpolation.

## When the starting size is the unknown

If a fit returns an unexpected starting radius, first run the growth model
from a known radius and refine the timestep. Check both the final radius
and its sensitivity to the starting size. The [initial-size study](initial-size/index.md#what-the-optimizer-differentiates)
reports both errors at 1.4 s. Once those errors are small enough for your
measurement, [check the channel widths](initial-size/index.md#recovery-noise-and-resolution).
Broad channels can give a close fit while placing particles in a size
range that was empty in the synthetic sample.

<!-- STUDY_LIST_START -->
- [Adaptive integration and splitting assessment](adaptive/index.md)
- [Check CUDA condensation against independent equations](direct-kernel/gpu_condensation_parity_walkthrough.py)
- [Condensation error across a measured timestep grid](stiffness.md)
- [Native gas chemistry qualification](gas-chemistry.md)
- [Recovering initial size after closed-box condensation](initial-size/index.md)
- [Resolved chemistry qualification](resolved-chemistry.md)
- [When sparse AIOMFAC activity tables pay off](aiomfac-sparse/index.md)
<!-- STUDY_LIST_END -->

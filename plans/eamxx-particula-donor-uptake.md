# Particula donor-cell uptake plan

**Local implementation.** The opt-in CPU exchange now covers donor residence, a two-gas reaction, subsaturated particle water, latent heat and wet optics. The dry endpoint control remains available. The results and reproduction commands are in the [qualification runbook](../scripts/eamxx/wet-validation.md) and [illustrated report](../scripts/eamxx/report/summary.html#wet-exchange). The design below records the original scope and control experiments.

The first change belongs in the Particula CPU trajectory split. A particle can spend most of an exchange in a vapor-rich layer and finish in a poor one. The current live callback advances the particle, then uses its destination cell for the entire uptake interval. In the five-layer crossing this conserved mass but underestimated growth by 90.54% at a 100 s exchange. The prescribed, straight-path experiment already recovered the analytic loss from every donor by splitting at layer faces. The proposed work brings that behavior into the live exchange. The existing periodic SCREAM fixture supplies the fields needed to start. [Measured crossing](../scripts/eamxx/capability-validation.md) · [Current callback](../particula/coupling/eamxx_split.py)

## First implementation

1. **Record where exposure occurred.** Extend the resolved trajectory integrator to accumulate seconds by particle ID and host cell during each accepted interval. Use actual crossings of horizontal faces and pressure interfaces, including the periodic seam. Keep the previous interface geometry for moving-layer interpolation and restart. The sum of residence times for each particle must equal the elapsed interval. The first release call has zero elapsed exposure.
2. **Share a finite vapor supply.** Start with the existing controlled uptake law, freezing particle surface area over the exchange. For each donor, sum represented surface area times residence time and apply the first-order depletion law once to that cell’s available vapor. Allocate the resulting mass to visiting particles in proportion to their contributions, converting represented kg to kg per physical particle using the number weights. Debit the gas in the donor even if all its visitors have moved on. Preserve the current endpoint calculation as a comparison option.
3. **Couple the result on the same clock.** Return the depleted vapor as kg/kg moist air for the next EAMxx transport step. Diagnose CCN and optics at each particle’s final position from its updated dry mass. Save the uptake mode and any previous-frame data needed for an exact continuation. The initial comparison treats the incoming transported vapor as the available cell reservoir over the exchange. This is a splitting approximation to test by changing the exchange interval.
4. **Qualify turbulent residence separately.** Begin with resolved motion on fixed layers. Then test moving interfaces and SHOC-driven vertical motion on saved forcing. Resolved advection and the stochastic operator each represent the same physical interval. Construct a combined path approximation and refine its substeps against a reference; counting a full interval for each operator would double the exposure. Retain persistent IDs and repeatable random draws.

## What counts as a successful change?

| Check | Required observation |
| --- | --- |
| Analytic five-layer crossing | Recover the known residence times of 34, 50, 36, 32 and 48 s, each donor’s vapor loss, and total dry growth at 100, 50 and 25 s. A particle held in one cell must recover the original surface-area law. |
| Competition for one donor | Send particles with unequal weights and surface areas through the same finite reservoir. Reordering them must preserve per-ID gains to roundoff. Gas stays nonnegative; the weighted gains assigned to each donor equal its gas loss in kg. |
| Geometry and turbulence | Test seam crossings and moving pressure faces with known crossing times. On fixed SHOC forcing compare residence, donor losses and growth under timestep refinement; report stochastic sampling uncertainty separately. |
| Live CASS and restart | Run matched endpoint and residence cases from the same release. Verify cell gas debits, total represented number, per-particle dry growth and the next incoming atmosphere fields. On the original rank layout, compare uninterrupted and restarted results across a crossing without applying the debit twice. |

The prototype and analytic references are in the [column experiments](../scripts/eamxx/capability_columns.py). Extend the [split tests](../particula/coupling/tests/eamxx_split_test.py), [case runner](../scripts/eamxx/run_case.py) and [qualification measurements](../scripts/eamxx/measure_capabilities.py) alongside the callback. Record compact donor losses, growth and conservation residuals before selecting a new live default.

## What follows the donor calculation?

**Energy.** For a non-water species with a specified condensation enthalpy in J/kg, calculate signed joules in each donor from the accepted phase transfer. Validate that diagnostic first. Applying it to SCREAM temperature depends on agreeing on the host’s tracer and energy update convention. The current live callback reads temperature and exchanges dry aerosol and non-water vapor.

**Scaling.** Profile the replicated CPU calculation, then compare it with local neighbor exchange on the same frozen fields, particle IDs and rank layouts. The distributed replay supplies a correctness reference. Local ownership and halo geometry are the relevant SCREAM requests. [Migration experiments](../scripts/eamxx/capability-validation.md)

**Later aerosol-water study.** Prescribe humidity histories and follow wet radius through humidification, drying and short supersaturation pulses. A live water and heat exchange would need separate water budgets, cloud activation ownership, and an agreed atmospheric humidity history. SCREAM currently owns cloud water and latent heating. [SCREAM software request and report](../scripts/eamxx/report/summary.html#scream-request)

---
description: Find equations, assumptions, and validation comparisons for aerosol condensation, nucleation, coagulation, optical properties, and cloud activation.
---

# Theory

Start with the physical quantity you want to predict. Each route below leads
to equations and their assumptions. For implementation details, use the
[Guide](../guide/index.md). For runnable comparisons, use the [Studies](../studies/index.md).

## 3 · Aerosol populations and single-particle mechanics

To compare peaks on different size axes, follow the same particles through
[§3.1 Size distributions and coordinate transformations](properties/size-distributions.md).

## When do particles form, grow or activate?

- To predict the appearance of new particles, start with the [nucleation rate](dynamics/nucleation-equations.md). To predict vapor uptake or evaporation by existing particles, use the [condensation equations](dynamics/condensation-equations.md).
- To determine how composition changes the vapor pressure at a particle surface or how material partitions between phases, start with [activity and phase equilibrium](thermodynamics/index.md).
- For a population exposed to a specified water supersaturation, calculate the [critical dry diameter and equilibrium CCN number](thermodynamics/kappa-kohler-activation.md). For a rising parcel whose supersaturation evolves with cooling and water uptake, follow the [parcel water and energy budgets](thermodynamics/parcel-dynamics.md).

## How often do particles collide?

- For thermal encounters between aerosol particles, derive the [Brownian kernel and distinct-pair count](dynamics/brownian-coagulation.md). When attraction, repulsion or polarization affects capture, continue to [interparticle forces](dynamics/interparticle-forces.md).
- For ion attachment to a particle, use [ion–particle encounters](dynamics/ion-particle-encounters.md). For droplet collisions in turbulent clouds, use [cloud-droplet coagulation](dynamics/cloud-droplet-coagulation/index.md).
- For gas properties used in drag and diffusion, see [air viscosity and molecular mean free path](properties/air-transport.md). The [viscosity](../studies/examples/gas-transport/dynamic-viscosity.py) and [mean free path](../studies/examples/gas-transport/mean-free-path.py) examples evaluate those quantities.

## Where does the aerosol travel?

- Start with [emission from a finite dust bed](dynamics/surface-emission.md) for a wind-driven source. To follow the emitted material, use [prescribed transport](dynamics/prescribed-transport.md) for drift, turbulent dispersion and conservative replay.
- For organized air motion, follow [tracer paths in a stratocumulus eddy](dynamics/stratocumulus-eddy.md) or [waves over a mountain ridge](dynamics/linear-mountain-waves.md). The [KiD-A cloud cases](dynamics/kid-cloud-forcing.md) and [storm-relative squall line](dynamics/kid-squall-line.md) supply prescribed winds for microphysics comparisons.
- To connect the timing of uplift to particle activation, use [parcel displacement and pressure work](dynamics/parcel-wind-histories.md).

## What would an instrument observe?

Follow [spectral transport](optics/spectral-transport.md) to calculate direct and diffuse light in an aerosol column. For a satellite viewing that column over a reflecting surface, continue to [directional radiance and sensor bands](optics/surface-and-sensor.md).

If different physical mechanisms predict similar observations, use [power, significance and process identifiability](methods/experimental-design.md) to ask whether the proposed measurements can distinguish them.

Software architecture and acceleration material is under Contribute in the navigation.

---
description: Explore aerosol theory by question or chapter, from particle size distributions and growth to cloud activation, transport and optical measurements.
---

# Theory

Why can the peak of a size distribution move from 10 to 50 nm even when
no particle grows? In [§3.1 Size distributions and coordinate transformations](properties/size-distributions.md),
follow the same particles across two plots and see how to recover their
number concentration.

Browse the [chapter outline](#chapter-outline) or start with a question below.
For implementation details, see the [Guide](../guide/index.md). For runnable
comparisons, see the [Studies](../studies/index.md).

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

## Chapter outline

Expand a chapter to see its sections. Linked titles open complete sections.
Plain text marks planned sections. The articles above cover related topics
as the collection grows.

<details>
<summary>1 · Atmospheric state, thermodynamics and Earth-system budgets</summary>

- 1.1 Air composition and concentration measures
- 1.2 Trace constituents, sources and residence times
- 1.3 Elemental budgets and biogeochemical cycles
- 1.4 Hydrostatic balance and parcel thermodynamics
- 1.5 Atmospheric structure and Earth-system reservoirs

</details>

<details>
<summary>2 · Atmospheric chemistry and photochemistry</summary>

- 2.1 Reaction kinetics and chemical families
- 2.2 Actinic flux and photolysis rates
- 2.3 Tropospheric and stratospheric ozone chemistry
- 2.4 Oxidation pathways and aerosol precursors
- 2.5 Aqueous chemistry and mass-transfer limits

</details>

<details open>
<summary>3 · Aerosol populations and single-particle mechanics</summary>

- [3.1 Size distributions and coordinate transformations](properties/size-distributions.md)
- 3.2 Modes, moments and composition
- 3.3 Drag, inertia and settling
- 3.4 Equivalent diameters and size-selective sampling
- 3.5 Brownian motion and particle diffusion

</details>

<details>
<summary>4 · Aerosol thermodynamics and mass transfer</summary>

- 4.1 Vapor pressure, activity and curvature
- 4.2 Nonideal mixtures and phase separation
- 4.3 Organic aerosol partitioning
- 4.4 Condensation and evaporation kinetics

</details>

<details>
<summary>5 · Aerosol population dynamics</summary>

- 5.1 Nucleation and survival of molecular clusters
- 5.2 Coagulation kernels and collision statistics
- 5.3 General dynamic equation and size discretization

</details>

<details>
<summary>6 · Cloud microphysics and deposition</summary>

- 6.1 Köhler theory and cloud activation
- 6.2 Droplet spectra, entrainment and warm rain
- 6.3 Mixed-phase clouds and ice microphysics
- 6.4 Cloud processing, scavenging and wet deposition
- 6.5 Dry deposition and surface resistance
- 6.6 Cloud modification and electrification

</details>

<details>
<summary>7 · Atmospheric dynamics, weather and transport</summary>

- 7.1 Forces, balanced flow and general circulation
- 7.2 Boundary-layer turbulence and entrainment
- 7.3 Atmospheric diffusion and plume dispersion
- 7.4 Air-mass histories and weather systems
- 7.5 Surface heterogeneity and local circulation

</details>

<details>
<summary>8 · Aerosol optics and radiative transfer</summary>

- 8.1 Optical constants, efficiencies and cross sections
- 8.2 Sphere scattering, asymptotic limits and morphology
- 8.3 Population extinction, optical depth and visibility
- 8.4 Phase functions and angular scattering
- 8.5 Radiative transfer, heating and remote sensing

</details>

<details>
<summary>9 · Climate dynamics, transport models and inference</summary>

- 9.1 Aerosol radiative effects and cloud adjustments
- 9.2 Climate forcing, sensitivity and feedback
- 9.3 Chemical transport models and numerical methods
- 9.4 Receptor models and concentration statistics
- 9.5 Climate variability, attribution and prediction

</details>

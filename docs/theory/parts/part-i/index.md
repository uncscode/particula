---
description: Follow particle size from a number distribution through growth, transport and light scattering. Look up symbols, units and worked examples in Part I.
---

# I · Foundations of Aerosol Science

*The Life of a Particle*

**[Index for this part](subject-index.md)** · [Keywords](#keywords) · [Symbols and units](#symbols-and-units)

A peak in a size distribution moves from 10 to 50 nm. Did the particles
grow? In [§I.3.1](../../properties/size-distributions.md#theory-3.1-p1)
the particles stayed the same and only the way we drew the bins changed.
In [§I.5.3](../../dynamics/general-dynamic-equation.md#theory-5.3.1)
vapor adds material and particles cross the bin edges. How can we tell
what happened to the particles from the quantities we can measure?

## Follow particle size

These are separate examples. Carry the definition of size from one to the
next and check what each example assumes about the particles. Use Back to return to this route after each stop.

1. **Count the particles.** Compare [two bins of equal height](../../properties/size-distributions.md#theory-3.1.3-p6)
   in §I.3.1. Recover the count in each. Then switch to the dry spheres
   in §I.3.2 and compare their [surface areas and volumes](../../properties/modes-moments.md#theory-3.2-p1).
2. **Watch a drop change size.** In [§I.4.4](../../thermodynamics/condensation-kinetics.md#theory-4.4.1-p2)
   the diameter spans the whole drop. In [§I.6.1](../../clouds/kohler-activation.md#theory-6.1.1-p3)
   identify the dry radius and the wet radius before following the drop
   through activation.
3. **Follow the motion.** A sphere can [sink through rising air](../../properties/drag-inertia-settling.md#theory-3.3-p1)
   and still move upward. Read how [surface resistance](../../clouds/dry-deposition.md#theory-6.5.2-p2)
   enters the calculation of [arrival at the ground](../../clouds/dry-deposition.md#theory-6.5.3-p1)
   in §I.6.5. For smoke carried downwind, ask how much air
   [shares the smoke](../../dynamics/boundary-layer.md#theory-7.2-p1).
4. **Look through the haze.** In [§I.8.3](../../optics/population-extinction.md#theory-8.3.2-p1)
   start with bin counts again. Weight each by its mean extinction cross
   section. Which bin takes more light out of the beam?

## Read from the beginning

Start with ratios, units and a little algebra. Logarithms enter when we
compare size intervals by their ratios. The expanded derivations use
calculus. On a first pass, follow the figures and worked examples.

[Chapter I.1](../../thermodynamics/air-composition.md) follows a parcel of air
as its volume changes. [I.2](../../chemistry/reaction-kinetics.md) lets the
molecules react. When the products enter particles, we need both a way to
[describe a population in I.3](../../properties/size-distributions.md) and a
way to [predict vapor exchange in I.4](../../thermodynamics/vapor-pressure.md).
[I.5](../../dynamics/nucleation-survival.md) puts formation, growth,
collisions and losses on one size axis.

Which particles [become cloud drops or reach a surface in I.6](../../clouds/kohler-activation.md)?
Where does the [wind carry the rest in I.7](../../dynamics/balanced-flow.md)?
[I.8](../../optics/cross-sections.md) follows light through the particles.
[I.9](../../climate/aerosol-radiative-effects.md) asks how they change the
energy budget and [what observations can tell us](../../climate/inverse-problems.md#theory-9.7-fig2)
when several explanations fit.

Coming from a measurement or an application? Start with the
[diameter that matches the instrument response](../../properties/equivalent-diameters.md#theory-3.4.2).
If two sizes give the same reading, try the
[second channel in §I.3.4](../../properties/equivalent-diameters.md#theory-3.4.4).

## Keywords

- **What changed in the air?** [Residence time](../../thermodynamics/residence-times.md#theory-1.2.3),
  [photolysis (light-driven dissociation)](../../chemistry/actinic-flux.md#theory-2.2.3).
- **What changed in the population?** [Size distribution (size spectrum)](../../properties/size-distributions.md#theory-3.1.1),
  [general dynamic equation (GDE)](../../dynamics/general-dynamic-equation.md#theory-5.3.2).
- **Will a particle grow?** [Water activity](../../thermodynamics/vapor-pressure.md#theory-4.1.2),
  [Köhler activation (cloud activation)](../../clouds/kohler-activation.md#theory-6.1.2).
- **Where did it go?** [Dry deposition](../../clouds/dry-deposition.md#theory-6.5.1-p3),
  [plume dispersion](../../dynamics/plume-dispersion.md#theory-7.3.3).
- **What can we infer?** [Optical depth](../../optics/population-extinction.md#theory-8.3.3-p1),
  [inverse problems (retrieval)](../../climate/inverse-problems.md#theory-9.7.1).

## Symbols and units

Read the subscript and the context together. A unit of 1 means the
quantity is dimensionless. The links open the local definitions.

| Symbol | Meaning | Unit | Context |
| --- | --- | --- | --- |
| $D$ | Particle diameter | nm | [Size bins §I.3.1](../../properties/size-distributions.md#theory-3.1.1-p2) |
| $D_a$ | Aerodynamic diameter | µm | [Settling match §I.3.4](../../properties/equivalent-diameters.md#theory-3.4.2-p1) |
| $D_m$ | Mobility diameter | µm | [Equal mechanical mobility §I.3.4](../../properties/equivalent-diameters.md#theory-3.4.2-p10) |
| $D_1$ | Single-charge diameter | nm | [Assumed charge §I.3.4](../../properties/equivalent-diameters.md#theory-3.4.2-p11) |
| $r_\text{d}$ | Dry particle radius | m | [Solute §I.6.1](../../clouds/kohler-activation.md#theory-6.1.1-p3) |
| $r$ | Wet drop radius | m | [Solution §I.6.1](../../clouds/kohler-activation.md#theory-6.1.1-p3) |
| $N_i$ | Number concentration in a bin | cm⁻³ | [Counting §I.3.1](../../properties/size-distributions.md#theory-3.1-p2) |
| $N_i$ | Number concentration in a bin | m⁻³ | [Extinction sum §I.8.3](../../optics/population-extinction.md#theory-8.3.2-p2) |
| $N$ | Energy imbalance | W m⁻² | [Climate §I.9.2](../../climate/forcing-sensitivity-feedback.md#theory-9.2.1-p1) |
| $J$ | Branch photolysis frequency | s⁻¹ | [Photochemistry §I.2.2](../../chemistry/actinic-flux.md#theory-2.2.3-p2) |
| $J_{i+1/2}$ | Net cluster flux across a size step | clusters m⁻³ s⁻¹ | [Cluster balance §I.5.1](../../dynamics/nucleation-survival.md#theory-5.1.2-p2) |
| $J(D)$ | Formation rate at diameter $D$ | clusters m⁻³ s⁻¹ | [Steady flux §I.5.1](../../dynamics/nucleation-survival.md#theory-5.1.2-p5) |
| $J$ | Cost of a candidate solution | 1 | [Retrieval §I.9.7](../../climate/inverse-problems.md#theory-9.7.2-p2) |
| $K$ | Coagulation kernel | m³ s⁻¹ | [Pair collisions §I.5.2](../../dynamics/coagulation-statistics.md#theory-5.2.1-p1) |
| $K$ | Eddy diffusivity | m² s⁻¹ | [Smoke dispersion §I.7.3](../../dynamics/plume-dispersion.md#theory-7.3.2-p5) |
| $K$ | Matrix of response weights | 1 | [Measurement channels §I.9.7](../../climate/inverse-problems.md#theory-9.7.1-p2) |
| $B$ | Mechanical mobility | m s⁻¹ N⁻¹ | [Drag §I.3.3](../../properties/drag-inertia-settling.md#theory-3.3.1-p3) |
| $Z$ | Electrical mobility | m² V⁻¹ s⁻¹ | [Drift §I.3.6](../../properties/electrical-mobility.md#theory-3.6.3-p2) |
| $S$ | Saturation ratio | 1 | [Vapor pressure §I.4.1](../../thermodynamics/vapor-pressure.md#theory-4.1.1-p3) |
| $s$ | Supersaturation | 1, often % | [Activation §I.6.1](../../clouds/kohler-activation.md#theory-6.1.1-p1) |
| $\kappa$ | Adiabatic exponent | 1 | [Expansion §I.1.4](../../thermodynamics/hydrostatic-balance.md#theory-1.4.2-eq2) |
| $\kappa$ | Path curvature | m⁻¹ | [Wind §I.7.1](../../dynamics/balanced-flow.md#theory-7.1.2-p14) |
| $\kappa$ | von Kármán constant | 1 | [Turbulence §I.7.2](../../dynamics/boundary-layer.md#theory-7.2.2-p12) |
| $\kappa$ | Particle diffusivity | m² s⁻¹ | [Brownian motion §I.3.5](../../properties/brownian-motion.md#theory-3.5.1-p3) |
| $\kappa_\text{g}$ | Vapor diffusivity | m² s⁻¹ | [Uptake §I.4.4](../../thermodynamics/condensation-kinetics.md#theory-4.4.1-p2) |
| $\kappa$ | Hygroscopicity parameter | 1 | [Water uptake §I.6.1](../../clouds/kohler-activation.md#theory-6.1.1-p2) |
| $\kappa_\text{HGF}$ | Hygroscopicity parameter inferred from growth below saturation | 1 | [Growth factor §II.3.1](../../measurements/hygroscopic-growth.md#theory-10.19.1-p14) |
| $\kappa_\text{CCN}$ | Hygroscopicity parameter inferred from droplet activation | 1 | [Activation §II.3.2](../../measurements/ccn-counters.md#theory-10.20.2-p16) |
| $\lambda$ | Mean free path | nm | [Air molecules §I.3.3](../../properties/drag-inertia-settling.md#theory-3.3.1-p1) |
| $\lambda_0$ | Vacuum wavelength | m | [Scattering §I.8.2](../../optics/sphere-limits.md#theory-8.2.1-p4) |
| $\lambda$ | Feedback parameter | W m⁻² K⁻¹ | [Climate §I.9.2](../../climate/forcing-sensitivity-feedback.md#theory-9.2.1-p2) |
| $\lambda$ | Dilution rate | h⁻¹ | [Chamber §I.9.6](../../climate/chamber-budgets.md#theory-9.6.1-p2) |
| $\tau$ | Residence time | h | [Room inventory §I.1.2](../../thermodynamics/residence-times.md#theory-1.2.3-p1) |
| $\tau$ | Relaxation time | s | [Particle response §I.3.3](../../properties/drag-inertia-settling.md#theory-3.3.2-p2) |
| $\tau$ | Optical depth | 1 | [Beam attenuation §I.8.3](../../optics/population-extinction.md#theory-8.3.3-p1) |

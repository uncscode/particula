---
description: Follow a particle from the inlet to a reported concentration, compare instruments and find the symbols and methods used in Part III of The Particula Handbook.
---

# Part III · Aerosol Measurement and Characterization

<a id="part-ii--aerosol-measurement-and-characterization"></a>

*Making the Invisible Measurable*

**[Index for this part](subject-index.md)** · [Keywords](#keywords) · [Symbols](#symbols)

Two counters draw the same air. One sorts particles by how fast they drift in an electric field. The other sorts them by the light they scatter. If both report a concentration for the same range of sizes, should the numbers agree?

Start with two ideas. A number concentration tells you how many particles occupy a volume of air. A size bin groups particles between two limits. To compare the counts, you need to know which air each instrument sampled and what put a particle on one side of a bin edge. If you arrive from another part with a measurement in hand, start with the [quantity you want to interpret](#keywords).

## Follow one count

1. **Which particles arrived?** Follow the [inlet and sampling line in III.1.1](../../measurements/inlet-sampling.md#theory-10.1-p1). A particle can reach the end of the tube and still escape detection. In [III.1.2](../../measurements/condensation-counters.md#theory-10.6.2-p1), find the volume the counter actually examined.
2. **Which bin got the count?** In [III.1.3](../../measurements/mobility-scans.md#theory-10.7.1-p3), a second charge changes the size that can pass the classifier. In [III.1.6](../../measurements/optical-counters-and-spectrometers.md#theory-10.10.1-eq3), the size label belongs to a calibration sphere giving the same pulse.
3. **Can one counter predict the other?** In the synthetic comparison in [III.1.8](../../measurements/electrical-and-optical-sizing.md#theory-10.2.4), hide the measured count in one optical bin and predict it from the mobility histogram. The prediction is 438.5 cm⁻³ where the known distribution gives 480.4 cm⁻³. See [what the histogram leaves out](../../measurements/electrical-and-optical-sizing.md#theory-10.2.4-p4).

**A detour into Part IV.** What if the readings agree? Jump to [IV.3.5](../../measurements/field-closure.md#theory-10.5-p1). In a different synthetic example, two estimates of extinction agree exactly. Trace the air back to the inlet they share to find what both missed.

The comparison in III.1.8 uses both instruments, so section 10.2 follows the sections that introduce them. The key 10.2 stays with the article when the order changes. The Roman numerals show the reading order.

Next, [weigh a filter](../../measurements/filter-gravimetry.md) and ask what share of the mass you can identify. Then [humidify the particles](../../measurements/hygroscopic-growth.md) to see how much their diameters change.

## Keywords

- **III.1 · How many particles, and how large?** Start with a [condensation particle counter (CPC)](../../measurements/condensation-counters.md#theory-10.6.1) for totals or a [scanning mobility particle sizer (SMPS)](../../measurements/mobility-scans.md#theory-10.7.2) for a distribution.
- **III.2 · What did the filter collect?** Compare [filter gravimetry](../../measurements/filter-gravimetry.md#theory-10.12-p1) with the [chemical mass budget](../../measurements/mass-closure.md#theory-10.3-p1). How much of the weight can the measured components explain?
- **III.3 · What changes when particles take up water?** Follow the [growth factor](../../measurements/hygroscopic-growth.md#theory-10.19.1-p2) below saturation, then ask what a [cloud condensation nuclei (CCN) counter](../../measurements/ccn-counters.md#theory-10.20.2-p15) detects.
## Symbols

Read the subscript and the units with the letter. A unit of 1 means the quantity is dimensionless. Follow the section number for the local definition.

| Symbol | Meaning | Unit | Context |
| --- | --- | --- | --- |
| $D$ | Sphere diameter | m | Inlet [III.1.1](../../measurements/inlet-sampling.md#theory-10.1.1-p2) |
| $D_a$ | Aerodynamic diameter | m | Separator [III.2.1](../../measurements/filter-gravimetry.md#theory-10.12.1-p1) |
| $D_\alpha, D_\gamma$ | Effective species numbers for the average particle and the bulk | 1 | Mixing state [III.2.5](../../measurements/single-particle-mass-spectra.md#theory-10.16.3-p7) |
| $F$ | Activated fraction | 1 | CCN [III.3.2](../../measurements/ccn-counters.md#theory-10.20.2-p2) |
| $g$ | Wet diameter divided by dry diameter | 1 | Growth [III.3.1](../../measurements/hygroscopic-growth.md#theory-10.19.1-p2) |
| $k$ | Spring stiffness | N m⁻¹ | Microbalance [III.2.2](../../measurements/continuous-mass-monitors.md#theory-10.13.2-p2) |
| $k$ | Mass of organic matter per mass of organic carbon | 1 | Filter [III.2.3](../../measurements/filter-chemistry.md#theory-10.14.3-p9) |
| $N$ | Number concentration in a bin | cm⁻³ | Inlet example [III.1.1](../../measurements/inlet-sampling.md#theory-10.1.2-p4) |
| $N$ | Particles counted in a fixed time | particles | Grid [III.1.7](../../measurements/microscopy-morphology-and-particle-images.md#theory-10.11.1-p2) |
| $n(D)$ | Number concentration per unit diameter | m⁻⁴ | Sampling [III.1.1](../../measurements/inlet-sampling.md#theory-10.1.1-p2) |
| $P$ | Separator penetration | 1 | Filter [III.2.1](../../measurements/filter-gravimetry.md#theory-10.12.1-p2) |
| $P$ | Lens transmission of evaporable mass | 1 | Spectrometer [III.2.4](../../measurements/aerosol-mass-spectrometry.md#theory-10.15.1-p6) |
| $P_i$ | Mass passing the channel cut divided by mass passing the scale inlet | 1 | Budget [III.2.8](../../measurements/mass-closure.md#theory-10.3.1-p4) |
| $Q_\mathrm{c}$ | Counted flow | cm³ s⁻¹ | CPC [III.1.2](../../measurements/condensation-counters.md#theory-10.6.2-p1) |
| $R_i$ | Reported mass per mass received | 1 | Budget [III.2.8](../../measurements/mass-closure.md#theory-10.3.1-p4) |
| $R_s$ | Relative ionization efficiency | 1 | Spectrometer [III.2.4](../../measurements/aerosol-mass-spectrometry.md#theory-10.15.3-p2) |
| $S$ | Butanol saturation ratio | 1 | CPC [III.1.2](../../measurements/condensation-counters.md#theory-10.6.1-p3) |
| $T$ | Air temperature | K | Diffusion [III.1.1](../../measurements/inlet-sampling.md#theory-10.1.1-p17) |
| $Z$ | Electrical mobility magnitude | m² V⁻¹ s⁻¹ | Classifier [III.1.3](../../measurements/mobility-scans.md#theory-10.7.1-p2) |
| $\eta$ | Ratio of downstream to upstream concentration at one size | 1 | Sampling step [III.1.1](../../measurements/inlet-sampling.md#theory-10.1.1-p3) |
| $\kappa$ | Particle diffusivity | m² s⁻¹ | Tube [III.1.1](../../measurements/inlet-sampling.md#theory-10.1.1-p17) |
| $\kappa$ | Hygroscopicity parameter | 1 | Growth [III.3.1](../../measurements/hygroscopic-growth.md#theory-10.19.1-p5) |
| $\kappa_\text{HGF}$ | Hygroscopicity parameter inferred from growth below saturation | 1 | [Growth factor §III.3.1](../../measurements/hygroscopic-growth.md#theory-10.19.1-p14) |
| $\kappa_\text{CCN}$ | Hygroscopicity parameter inferred from droplet activation | 1 | [Activation §III.3.2](../../measurements/ccn-counters.md#theory-10.20.2-p16) |
| $\rho_\mathrm{eff}$ | Effective density | kg m⁻³ | Mass classifier [III.2.6](../../measurements/particle-mass-classifiers.md#theory-10.17.1-p19) |
| $\rho$ | Similarity of two concentration records in a fit | 1 | Budget [III.2.8](../../measurements/mass-closure.md#theory-10.3.2-p29) |
| $\tau$ | Particle relaxation time | s | Inlet [III.1.1](../../measurements/inlet-sampling.md#theory-10.1.1-p5) |
| $\chi$ | Combined X-ray mass attenuation coefficient | m² kg⁻¹ | Filter [III.2.3](../../measurements/filter-chemistry.md#theory-10.14.2-p6) |
| $\chi$ | Mixing-state index | 1 | Single particles [III.2.5](../../measurements/single-particle-mass-spectra.md#theory-10.16.3-p7) |

[Begin with the inlet](../../measurements/inlet-sampling.md#theory-10.1-p1) · [Index for this part](subject-index.md)

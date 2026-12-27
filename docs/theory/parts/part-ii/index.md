---
description: Follow a particle from the inlet to a reported concentration, compare instruments and find the symbols and methods used in Part II of The Particula Handbook of Aerosol Science.
---

# Part II · Aerosol Measurement and Characterization

*Making the Invisible Measurable*

**[Index for this part](subject-index.md)** · [Keywords](#keywords) · [Symbols](#symbols)

Two counters draw the same air. One sorts particles by how fast they drift in an electric field. The other sorts them by the light they scatter. If both report a concentration for the same range of sizes, should the numbers agree?

Start with two ideas. A number concentration tells you how many particles occupy a volume of air. A size bin groups particles between two limits. To compare the counts, you need to know which air each instrument sampled and what put a particle on one side of a bin edge. If you arrive from another part with a measurement in hand, start with the [quantity you want to interpret](#keywords).

## Follow one count

1. **Which particles arrived?** Follow the [inlet and sampling line in II.1.1](../../measurements/inlet-sampling.md#theory-10.1-p1). A particle can reach the end of the tube and still escape detection. In [II.1.2](../../measurements/condensation-counters.md#theory-10.6.2-p1), find the volume the counter actually examined.
2. **Which bin got the count?** In [II.1.3](../../measurements/mobility-scans.md#theory-10.7.1-p3), a second charge changes the size that can pass the classifier. In [II.1.6](../../measurements/optical-counters-and-spectrometers.md#theory-10.10.1-eq3), the size label belongs to a calibration sphere giving the same pulse.
3. **Can one counter predict the other?** In the synthetic comparison in [II.1.8](../../measurements/electrical-and-optical-sizing.md#theory-10.2.4), hide the measured count in one optical bin and predict it from the mobility histogram. The prediction is 438.5 cm⁻³ where the known distribution gives 480.4 cm⁻³. See [what the histogram leaves out](../../measurements/electrical-and-optical-sizing.md#theory-10.2.4-p4).
4. **What if the readings agree?** Jump to [II.6.5](../../measurements/field-closure.md#theory-10.5-p1). In a different synthetic example, two estimates of extinction agree exactly. Trace the air back to the inlet they share to find what both missed.

The handbook places these sections in reading order. The pages keep their original numbers, so II.1.8 opens page 10.2 and II.6.5 opens page 10.5.

## Keywords

- **II.1 · How many particles, and how large?** Start with a [condensation particle counter (CPC)](../../measurements/condensation-counters.md#theory-10.6.1) for totals or a [scanning mobility particle sizer (SMPS)](../../measurements/mobility-scans.md#theory-10.7.2) for a distribution.
- **II.2 · What did the filter collect?** Compare [filter gravimetry](../../measurements/filter-gravimetry.md#theory-10.12-p1) with the [chemical mass budget](../../measurements/mass-closure.md#theory-10.3-p1). How much of the weight can the measured components explain?
- **II.3 · What changes when particles take up water?** Follow the [growth factor](../../measurements/hygroscopic-growth.md#theory-10.19.1-p2) below saturation, then ask what a [cloud condensation nuclei (CCN) counter](../../measurements/ccn-counters.md#theory-10.20.2-p15) detects.
- **II.4 · Where did the light go?** Compare [scattering by wet and dry particles](../../measurements/nephelometers.md#theory-10.23.2) with [absorption inferred from extinction and scattering](../../measurements/cavity-extinction.md#theory-10.25.2).
- **II.5 · How much haze lies overhead, and at what height?** Compare [aerosol optical depth (AOD)](../../measurements/sun-photometers.md#theory-10.26.1-p3) with a [lidar profile](../../measurements/elastic-lidar.md#theory-10.27.1).
- **II.6 · Which air does a measurement represent?** Match [surface, profile and column observations](../../measurements/column-representativeness.md#theory-10.4-p1) before testing [field closure](../../measurements/field-closure.md#theory-10.5-p1), the agreement between a prediction and an observation.

## Symbols

Read the subscript and the units with the letter. A unit of 1 means the quantity is dimensionless. Follow the section number for the local definition.

| Symbol | Meaning | Unit | Context |
| --- | --- | --- | --- |
| $D$ | Sphere diameter | m | Inlet [II.1.1](../../measurements/inlet-sampling.md#theory-10.1.1-p2) |
| $D_a$ | Aerodynamic diameter | m | Separator [II.2.1](../../measurements/filter-gravimetry.md#theory-10.12.1-p1) |
| $D_\alpha, D_\gamma$ | Effective species numbers for the average particle and the bulk | 1 | Mixing state [II.2.5](../../measurements/single-particle-mass-spectra.md#theory-10.16.3-p7) |
| $F$ | Activated fraction | 1 | CCN [II.3.2](../../measurements/ccn-counters.md#theory-10.20.2-p2) |
| $F$ | Collected fraction | 1 | Nephelometer [II.4.1](../../measurements/nephelometers.md#theory-10.23.1-p3) |
| $g$ | Wet diameter divided by dry diameter | 1 | Growth [II.3.1](../../measurements/hygroscopic-growth.md#theory-10.19.1-p2) |
| $k$ | Spring stiffness | N m⁻¹ | Microbalance [II.2.2](../../measurements/continuous-mass-monitors.md#theory-10.13.2-p2) |
| $k$ | Mass of organic matter per mass of organic carbon | 1 | Filter [II.2.3](../../measurements/filter-chemistry.md#theory-10.14.3-p9) |
| $m$ | Relative air mass | 1 | Sun photometer [II.5.1](../../measurements/sun-photometers.md#theory-10.26.1-p2) |
| $N$ | Number concentration in a bin | cm⁻³ | Inlet example [II.1.1](../../measurements/inlet-sampling.md#theory-10.1.2-p4) |
| $N$ | Particles counted in a fixed time | particles | Grid [II.1.7](../../measurements/microscopy-morphology-and-particle-images.md#theory-10.11.1-p2) |
| $n(D)$ | Number concentration per unit diameter | m⁻⁴ | Sampling [II.1.1](../../measurements/inlet-sampling.md#theory-10.1.1-p2) |
| $P$ | Separator penetration | 1 | Filter [II.2.1](../../measurements/filter-gravimetry.md#theory-10.12.1-p2) |
| $P$ | Lens transmission of evaporable mass | 1 | Spectrometer [II.2.4](../../measurements/aerosol-mass-spectrometry.md#theory-10.15.1-p6) |
| $P_i$ | Mass passing the channel cut divided by mass passing the scale inlet | 1 | Budget [II.2.8](../../measurements/mass-closure.md#theory-10.3.1-p4) |
| $Q_\mathrm{c}$ | Counted flow | cm³ s⁻¹ | CPC [II.1.2](../../measurements/condensation-counters.md#theory-10.6.2-p1) |
| $R_i$ | Reported mass per mass received | 1 | Budget [II.2.8](../../measurements/mass-closure.md#theory-10.3.1-p4) |
| $R_s$ | Relative ionization efficiency | 1 | Spectrometer [II.2.4](../../measurements/aerosol-mass-spectrometry.md#theory-10.15.3-p2) |
| $S$ | Butanol saturation ratio | 1 | CPC [II.1.2](../../measurements/condensation-counters.md#theory-10.6.1-p3) |
| $S$ | Lidar ratio | sr | Elastic lidar [II.5.2](../../measurements/elastic-lidar.md#theory-10.27.2-p1) |
| $T$ | Air temperature | K | Diffusion [II.1.1](../../measurements/inlet-sampling.md#theory-10.1.1-p17) |
| $T$ | Total delay | s | Aircraft [II.6.1](../../measurements/mobile-profiles.md#theory-10.33.1-p22) |
| $Z$ | Electrical mobility magnitude | m² V⁻¹ s⁻¹ | Classifier [II.1.3](../../measurements/mobility-scans.md#theory-10.7.1-p2) |
| $\beta_\mathrm{ext}$ | Extinction coefficient | m⁻¹ | Sun photometer [II.5.1](../../measurements/sun-photometers.md#theory-10.26.1-p4) |
| $\beta$ | Backscatter coefficient | km⁻¹ sr⁻¹ | Elastic lidar [II.5.2](../../measurements/elastic-lidar.md#theory-10.27.1-p3) |
| $\beta(\theta)$ | Angular scattering coefficient | m⁻¹ sr⁻¹ | Nephelometer [II.4.1](../../measurements/nephelometers.md#theory-10.23.1-p2) |
| $\eta$ | Ratio of downstream to upstream concentration at one size | 1 | Sampling step [II.1.1](../../measurements/inlet-sampling.md#theory-10.1.1-p3) |
| $\kappa$ | Particle diffusivity | m² s⁻¹ | Tube [II.1.1](../../measurements/inlet-sampling.md#theory-10.1.1-p17) |
| $\kappa$ | Hygroscopicity parameter | 1 | Growth [II.3.1](../../measurements/hygroscopic-growth.md#theory-10.19.1-p5) |
| $\kappa_\text{HGF}$ | Hygroscopicity parameter inferred from growth below saturation | 1 | [Growth factor §II.3.1](../../measurements/hygroscopic-growth.md#theory-10.19.1-p14) |
| $\kappa_\text{CCN}$ | Hygroscopicity parameter inferred from droplet activation | 1 | [Activation §II.3.2](../../measurements/ccn-counters.md#theory-10.20.2-p16) |
| $\rho_\mathrm{eff}$ | Effective density | kg m⁻³ | Mass classifier [II.2.6](../../measurements/particle-mass-classifiers.md#theory-10.17.1-p19) |
| $\rho$ | Similarity of two concentration records in a fit | 1 | Budget [II.2.8](../../measurements/mass-closure.md#theory-10.3.2-p29) |
| $\tau$ | Particle relaxation time | s | Inlet [II.1.1](../../measurements/inlet-sampling.md#theory-10.1.1-p5) |
| $\tau$ | Instrument response time | s | Aircraft [II.6.1](../../measurements/mobile-profiles.md#theory-10.33.1-p21) |
| $\tau$ | Total vertical optical depth | 1 | Sun photometer [II.5.1](../../measurements/sun-photometers.md#theory-10.26.1-p2) |
| $\tau_\mathrm{aer}$ | Aerosol optical depth | 1 | Sun photometer [II.5.1](../../measurements/sun-photometers.md#theory-10.26.1-p3) |
| $\chi$ | Combined X-ray mass attenuation coefficient | m² kg⁻¹ | Filter [II.2.3](../../measurements/filter-chemistry.md#theory-10.14.2-p6) |
| $\chi$ | Mixing-state index | 1 | Single particles [II.2.5](../../measurements/single-particle-mass-spectra.md#theory-10.16.3-p7) |

[Begin with the inlet](../../measurements/inlet-sampling.md#theory-10.1-p1) · [Index for this part](subject-index.md)

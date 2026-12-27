# Particles with the same water uptake at Puijo can activate at different supersaturations

On 11 October 2014, the more hygroscopic 120 nm particles grew to 1.41 times their dry diameter at 90% relative humidity. Three chemical mixtures reproduce that measurement. At 0.22% supersaturation, the sulfate–core and pinic-acid examples would activate, while the glycol-rich example would remain below its critical supersaturation. Which organic molecules we assume changes both the inferred sulfate content and the predicted response in a cloud.

## Organic material and sulfate accounted for 78% of the measured campaign mass

The Puijo tower had a chemical record spanning all four cloud dates. From 8 October to 4 November, organic aerosol contributed 48% of the measured mass on average, sulfate 30%, ammonium 8%, equivalent black carbon 8%, nitrate 5% and chloride less than 1%. The campaign had 95% coverage over 641 hours. The overlap of valid hourly chemistry samples with the individual clouds remains uncertain. [Väisänen et al. (2020), Table 1 and Figure 1](https://doi.org/10.1080/16000889.2020.1799687)

The measured ammonium supplied about 60% of the amount needed to neutralize all sulfate and nitrate, based on the mean concentrations we read from Figure 1. We therefore tested partly neutralized salts alongside ammonium sulfate. Other counterions and organic nitrate could also affect this calculation. Assigning the measured ions to specific salts requires assumptions.

## One growth measurement leaves two composition fractions coupled

For each of the four clouds, Väisänen and colleagues reported two growth groups at each of two dry sizes. Each of those 16 observations constrains how much water the particles acquired. A small amount of a strongly hygroscopic solute can yield the same water volume as a larger amount of a less hygroscopic solute. [Väisänen et al. (2016), Table 1](https://doi.org/10.5194/acp-16-10385-2016)

We used Particula to fit the soluble fraction of the dry particle and the salt fraction of that soluble material. For spherical particles with additive volumes, a diameter growth factor of 1.41 requires about 1.80 dry particle volumes of water. We corrected for droplet curvature and calculated the water taken up per unit soluble volume. Automatic differentiation located combinations of the two fractions that supplied the required water. A separate sweep across 401 salt fractions traced the compatible mixtures.

The simplest calculation assigns each species a constant hygroscopicity, κ, and averages by dry volume. Every mixture with the same effective κ then follows the same growth curve. AIOMFAC allows the interactions among water, ions and organic molecules to change as the particle dilutes. We used pentaethylene glycol as a soluble organic surrogate and neutral pinic acid as an example of a boreal oxidation product. We assumed water surface tension of 0.072 N m⁻¹ and allowed an inert dry component. [Petters and Kreidenweis (2007)](https://doi.org/10.5194/acp-7-1961-2007) · [Zuend et al. (2008)](https://doi.org/10.5194/acp-8-4559-2008) · [Zuend et al. (2011)](https://doi.org/10.5194/acp-11-9155-2011)

## The growth curves separate above the measured humidity

The glycol-rich particles grew least at 98% relative humidity and needed the greatest supersaturation to activate. The pinic-acid example showed the opposite response. All four curves pass through the same observation at 90%.

![The four predicted growth curves agree at the measured 90% relative humidity and diverge as the particles approach water saturation.](../../../images/puijo-activation/humidogram.webp)

*The point shows the high-growth group at 120 nm. Its bar gives the reported ±4.5% uncertainty in growth factor. The pinic-acid curve ends at 98% because the phase calculation became ambiguous just above that humidity.*

The examples below also fit the 150 nm growth factor of 1.42. Within each example we held the salt share of soluble material fixed across sizes and adjusted the soluble fraction. We calculated the critical supersaturation at the maximum of each particle’s equilibrium saturation curve.

| 11 October high-growth particles | Glycol-rich | Pinic-acid-rich | Sulfate and inert core |
| --- | ---: | ---: | ---: |
| Ammonium sulfate at 120 nm, dry volume | 11.1% | 40.9% | 45.3% |
| Organic solute at 120 nm, dry volume | 87.3% | 57.8% | 0% |
| Inert material at 120 nm, dry volume | 1.6% | 1.3% | 54.7% |
| Predicted growth factor at 98% RH, 120 nm | 1.913 | 2.080 | 1.991 |
| Critical supersaturation at 120 nm | 0.2533% | 0.1715% | 0.1856% |
| Critical supersaturation at 150 nm | 0.1804% | 0.1211% | 0.1305% |

The sulfate percentages depend on which part of the particle you count. In the glycol-rich particle at 120 nm, the two solutes occupy 11.1% + 87.3% = 98.4% of the dry volume. Ammonium sulfate therefore accounts for about 11.3% of the soluble volume, consistent with the 11.25% input before rounding. In the sulfate–core particle the entire soluble fraction is ammonium sulfate, even though it occupies only 45.3% of the dry particle. The [mixing calculations](ascent.md) label these endpoints by the sulfate share of soluble material.

Phase separation explains part of the inferred salt requirement. The pinic-rich example formed two liquids at 90% relative humidity and one dilute liquid near activation. Allowing the two liquids raised the minimum ammonium sulfate content at 120 nm from 30.5% to 40.8% by dry volume. The glycol family admitted about 11–45% at the same measured growth.

## The inferred species masses depend on extrapolating beyond two dry diameters

Two populations that fit the same growth measurements assigned over four times as much sulfate ion to one aerosol as to the other. We split the measured number spectrum between groups, interpolating the observed group fractions between 120 and 150 nm. For each group we converted particle counts to mass using spherical dry volume, fitted composition and species densities. The dotted lines mark the two measured diameters. Most of the mass lies to their right, where we had to assume that the 150 nm composition persisted.

![The organic-rich and sulfate–core mixtures fit the same measured growth. The largest masses in both inferred spectra lie above 150 nm.](../../../images/puijo-activation/chemical_size_spectra.webp)

*The areas show dry mass per unit log₁₀ diameter. The organic-rich example uses 12% ammonium sulfate by soluble volume on the composition grid, close to the 11.25% used in the threshold calculation.*

Across the full measured spectrum, the two examples gave 0.083 and 0.355 µg m⁻³ of sulfate ion. The figure shows the mass of the entire ammonium sulfate salt. Treating all inert material as black carbon would require 0.803 and 1.406 µg m⁻³ at an assumed density of 1,800 kg m⁻³. Both exceed the campaign’s hourly 90th percentile of 0.522 µg m⁻³. The unknown event concentration and extrapolation to larger sizes limit that comparison.

Restricting the pinic-rich calculation to the high-growth group between 120 and 150 nm gives a testable prediction of 16.8 ng m⁻³ of pinic acid. At Hyytiälä, another Finnish site, Vestenius and colleagues measured an autumn mean of 3.6 ng m⁻³ across the whole sampled fine aerosol in a different period. The Puijo example would require substantial enrichment in a narrow size band. [Vestenius et al. (2014)](https://doi.org/10.5194/acp-14-7883-2014)

## Stronger growth on 13 October required more salt in every tested family

The high-growth 150 nm particles reached a growth factor of 1.71 on 13 October. Even at the low end of the instrument allowance, the mixtures below required roughly half or more of the dry volume as salt. The range across rows shows how strongly that lower bound depends on the assumed organic material and the activity model.

| Model | Minimum salt volume at measured growth | Minimum allowing ±4.5% growth error |
| --- | ---: | ---: |
| Volume-weighted species κ | 72.8% | 56.2% |
| Ammonium sulfate and glycol, AIOMFAC | 91.0% | 57.4% |
| Partly neutralized sulfate and glycol, AIOMFAC | 76.3% | 52.8% |
| Ammonium sulfate and pinic acid, AIOMFAC | 95.7% | 79.5% |

The ion activity model extrapolates to the cold event temperatures. Using room-temperature activities while retaining the event temperature for curvature lowered the partly neutralized minimum from 53% to 50%. Other water-absorbing compounds could carry some of the inferred salt volume.

## Water competition persisted when the salts changed

The [droplet gain from converting low-growth particles](water.md) changed little across two salt mixtures on 11 October. For each mixture we fitted the four observed growth factors, then selected ascent distributions consistent with the count and inlet fractions. All three calculations retained roughly two-thirds of the gain predicted under the original humidity history.

| Water uptake model | Extra droplets per cm³ | Share of gain retained |
| --- | ---: | ---: |
| Two growth groups with effective κ | 41.9–57.5 | 60.9–70.0% |
| Ammonium sulfate and inert material | 42.2–58.0 | 60.7–70.4% |
| Ammonium sulfate, bisulfate, nitrate and inert material | 42.0–57.8 | 60.3–70.1% |

Allowing different ascent mixtures can compensate for differences in the activity curves. A more direct chemical test would select high-growth 120 nm particles and scan a cloud condensation nuclei counter over 0.16–0.31% supersaturation. Propagating the original growth uncertainty expands the neutral sulfate–glycol family’s thresholds to 0.168–0.304%, making one set point ambiguous. A transition near 0.25% would favor the glycol-rich example over the two lower-threshold examples at nominal growth. Concurrent size-selected sulfate and organic mass would test the compositions themselves.

[Study overview](index.md) · [Particle variability](variability.md) · [Data and reproduction](replay.md)

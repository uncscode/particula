# Can droplet optics explain the changing Raman bands?

Two Raman bands of the same protonated glycine molecule changed relative to one another as the trapped droplet shrank. Between 64 and 82 minutes, the measured 1740/878 cm⁻¹ peak-height ratio fell 22.9%. A model that changed only the droplet optics predicted a 22.7% decline. The same calculation predicted that sulfate would weaken relative to total glycine and that protonated glycine would strengthen relative to its zwitterion. The measurements went the other way on both counts. Reading the bands together gives a test of which changes could come from the light field alone. [Angle and Grassian, Figure 4a](https://doi.org/10.1039/D2SC06994F)

## A prediction from the same droplet at two times

Light can circulate around a spherical droplet and reinforce particular wavelengths. As the radius or refractive index changes, a resonance can pass through one chemical band while leaving its neighbor nearly unaffected. Narrow peaks between the chemical bands let us estimate the size of the droplet that produced the spectra. Under the preferred assignment, three resonance positions at 64 minutes and seven at 82 minutes give radii of 4.179 and 4.061 µm. The corresponding refractive indices at 570 nm are 1.4005 and 1.4062. Other peaks provide a check on the spacing, although we used both complete spectra when identifying the resonance families. [Published spectra and instrument description](https://pmc.ncbi.nlm.nih.gov/articles/PMC10266444/)

We calculated the electric field inside a homogeneous sphere for the 532 nm excitation and for collection at each Raman wavelength. The central calculation averages the intensities over spherical shells and assumes finite resonance widths. We set five intrinsic molecular band strengths using only the 64-minute peak heights. At 82 minutes we applied the optical response for the later geometry, integrated the signal across detector channels and fitted the synthetic peaks with the same procedure used on the measurements. The modeled molecular amounts and intrinsic band strengths stayed fixed through the comparison.

![Four panels overlay the 64-minute measurement, the 82-minute measurement and the fixed-composition prediction at 82 minutes for glycine, sulfate, nitrate and carbonyl.](../../../images/angle-glycine/opt-spectra.webp)

*Figure 1. Each panel is normalized to the total-glycine signal and scaled to its 64-minute maximum. The model predicts the broad 82-minute molecular bands. The narrow spikes visible above some of those bands are in the measured spectrum.*

| Peak-height ratio | Measured change | Central optical prediction | Closest joint optical fit |
| --- | ---: | ---: | ---: |
| Sulfate / total glycine | +10.0% | −16.4% | −8.6% |
| Nitrate / total glycine | +1.2% | −23.1% | −15.5% |
| Glycinium / zwitterion (878 / 898 cm⁻¹) | −32.3% | +14.3% | −24.9% |
| Two glycinium bands (1740 / 878 cm⁻¹) | −22.9% | −22.7% | −8.6% |

Each change is relative to the corresponding 64-minute ratio. Total glycine is estimated from the calibrated sum of the 878 and 898 cm⁻¹ signals. Removing narrow features from the measured spectra changes the exact numbers. Across three such treatments sulfate still rises by 7–14% and glycinium relative to zwitterion still falls by 22–31%. The nitrate-to-glycine change spans both signs.

## How much can a different resonance assignment change the answer?

The closest joint fit improves the prediction for the two glycine forms at the expense of the two bands from the same ion. For the latter pair (1740/878 cm⁻¹), the measured ratio fell to 0.7709 times its initial value. The closest joint fit left it at 0.9141. The declines differ by 14.3 percentage points, but the predicted ratio is about 18.6% too high ($0.9141/0.7709 - 1$). This was the largest relative error among the four ratios for that fit.

We varied the inferred radius independently at each time over ±2 nm in 0.125 nm steps. The 13,068 combinations covered two assignments at each time and three assumed levels of resonance damping. We evaluated the optical comparison on an NVIDIA GeForce RTX 5060 and fitted the molecular peaks for every combination on CPU. We selected the case with the smallest maximum relative error across all four 82-to-64-minute fold changes. Although 219 combinations recovered both the sulfate rise and the decline in glycinium relative to zwitterion, none of the 13,068 reproduced all four fold changes to within 10%.

![Measured changes and their peak-extraction sensitivity beside the central optical prediction and the grid case with the smallest maximum relative error across the four ratios.](../../../images/angle-glycine/opt-ratios.webp)

*Figure 2. The closest joint fit moves glycinium relative to zwitterion toward its measured decline. It also weakens the predicted decline between the two bands of the same glycinium ion. Black lines show the range across choices of peak extraction.*

The earlier sulfate excursion remains harder to interpret. Selected peaks in Figure 4b give a 28.5% sulfate-to-glycine rise from 4.8 to 22.3 minutes. The averaged Figure 4a spectra give only a 2.8% rise from 1.3 to 23 minutes. The two comparisons use different initial times and different treatments of optical interference. The supplementary size tracks have no documented match to that droplet at the earlier times. The late pair supplies the better constraint for asking which chemical changes could account for the remaining signal. [Chemical process fits](process-fits.md) · [Raman tests that could distinguish the pathways](raman-tests.md) · [Study overview](index.md)

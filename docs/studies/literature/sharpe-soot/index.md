# A soot core can absorb most of the light and still escape an X-ray map

![A soot core occupies 10 percent of a 200 nm model particle and accounts for 65 percent of its absorption at 870 nm.](../../../images/sharpe-soot/toc.svg)

In a **200 nm model sphere**, a core occupying a tenth of the volume accounted for 60% of absorption at 450 nm and 65% at 870 nm. Yet a simulated X-ray map gave no soot label at any of 29 sites. This example assumes a noiseless scan, a concentric coating and spectra divided by their maxima. Dividing by the carbon jump instead flagged one site.

Which reading should guide a model of smoke absorption? An X-ray image measures chemical features along paths through the particle. Absorbed power depends on the optical properties and electric field throughout its volume. Neither the number of colored pixels nor a close optical match settles where that power goes.

## The published index agrees with the fitted area labels for 36 of 37 spectra

[Sharpe and colleagues](https://doi.org/10.1021/acs.analchem.6c04225) use scanning transmission X-ray microscopy to distinguish soot from brown carbon. Both materials can give a strong aromatic signal at 285.4 eV. The authors also look for a graphitic feature near 307 eV. They compare its fitted area with the aromatic area over a full scan, then use only four energies to estimate which regions contain soot.

We recovered the 37 points from their Figure 3. All 12 spectra above the fitted area ratio cutoff of 0.3 also exceeded the Soot Index cutoff of 0.1. Of the 25 below the ratio cutoff, one sample from flaming wood crossed the index threshold. This reproduces the authors’ count on the spectra they used to set the threshold. **The comparison is between two readings of the same spectra.** It gives no independent error rate for pixels.

![Only one of the 25 low-ratio spectra and all 12 high-ratio spectra exceed the index cutoff. The flaming particle has 917 soot labels among 1,517 sites, including 45 of 49 in the selected disk.](../../../images/sharpe-soot/agreement.webp)

*Left, Soot Index values from Figure 3 ranked within each group. The dashed line marks 0.1. Right, the proportions of sites labeled soot (teal) and brown carbon (gold) in Figures 4A and 4B. The disk and surrounding ring lie within the flaming particle. The bars count projected columns and carry no mass scale.*

In Figure 4B the conventional aromatic screen marked 1,517 sites on a particle from flaming combustion. The index reassigned 600 of them (39.6%) to brown carbon. On the laboratory brown carbon proxy it reassigned all 1,526 flagged sites. In the flaming particle, adjacent sites differed about as often as a random shuffle predicted. [One small patch stood out](maps.md), but swapping just one pair of labels weakened the evidence. In a separate check on the reference spectra, [omitting the 307 eV peak](spectra.md) worsened all eight reconstructed soot fits.

## When does the core become visible?

Sharpe et al. already suggest that a coating can obscure soot. We asked when that would change an optical decision. We assigned a diesel spectrum to the core and a pyrolysis-oil spectrum to its coating. We computed X-ray transmission with twice as much carbon-edge contrast per unit path in the core. Separately, we chose visible and near-infrared refractive indices from the literature and calculated where the optical power went. No visible optical constant came from an X-ray peak.

![With a 35 nm beam the index crosses 0.1 at core volume fractions of 4.6, 10.3 or 20.4 percent depending on the divisor. The core absorbs half the power near 6 percent.](../../../images/sharpe-soot/crossings.webp)

*The dashed vertical line marks a 10% core. The shaded range applies to the full spectral maximum with the cutoff fixed at 0.1. Changing the divisor while keeping that cutoff changes the classifier. Curves describe one material pair and one centered beam.*

The core absorbed a majority at both wavelengths above 6.8% of the volume. With the full maximum as divisor, the central site first passed at 20.4%. Varying the assumed contrast ratio from one to three moved that crossing from 39.3% to 12.8%. The maximum of four readings put that crossing at 10.3% and the carbon jump at 4.6%. The figures [constrain the scale of the reference spectra](bands.md) without establishing how to scale a four-point map.

We then [recalibrated the cutoff](core.md) to match the fitted area labels. Equally accurate full-peak rules put the crossing between 7.7% and 11.4%. Substituting a single published marker for our reading of spectrum S12 moved the midpoint estimate from 9.3% to 21.3%. Even a small change in the calibration can decide whether the 10% core appears.

Noise can put a label in the wrong place. At 4,096 assumed blank counts per energy, 58% of the simulated host-only particles had a positive site somewhere. The same test gave 67% for particles with a 10% core. To judge a map, we need a negative control at the same thickness and exposure.

The coating matters as much as the rule. With stronger absorption in the organic material, the same 10% core accounted for just 19% at 450 nm and 39% at 870 nm. [The calculation](core.md) separates the effects of composition, optical constants and mixing. [Moving the core](geometry.md) can also change which particles enter a survey of soot positions.

## Where does the absorbed power go?

We constructed three sets of optical constants for the same sphere. The particles look almost identical in absorption and scattering while coated. In one, most of the energy goes to the core. In the other two, more goes to the coating. The difference becomes visible when the seed is measured before coating.

![Three models nearly coincide for coated absorption and scattering. The core receives 39 to 65 percent of the power. Bare scattering separates the models most clearly in blue light.](../../../images/sharpe-soot/where-power-goes.webp)

*Calculated cross sections and core shares. The three alternatives obey the same oscillator strength budgets. The reference and lower-index alternatives also agree in bare absorption at 450 and 870 nm. These constructed materials test what the observations can resolve.*

[Independent flame measurements](closure.md) challenge the core that scatters least and also strain the reference sphere. The spread of particle masses limits that test. In a [separate wildfire archive](imaging.md), the assumed organic thickness also changed the inferred soot fraction. [Darker organic material](optics.md) could reproduce much of the additional absorption. [Heating](controls.md) changed both chemical and optical classifications in laboratory controls.

For the next experiment, measure the same seed population bare and after coating to two sizes. Use a common count and keep the absolute absorption and scattering measurements at 450 and 870 nm. In [eight alternative fits](closure.md), the absorption ratio for nominal diameters of 400 and 200 nm exceeded the reference prediction by 24–28% in 870 nm light. All eight fits put both coated diameters 2 nm above nominal. A change in coating composition could erase the difference. Image the cores, check the coating and repeat the maps with raw counts and an explicit calibration.

[Reproduce the analysis and download the tables](data.md) or [try the four-wavelength wildfire example](absorption.py).

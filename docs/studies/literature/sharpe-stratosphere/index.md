# Do soot positions in stratospheric particles constrain absorption?

![NASA’s ER-2 above two model particles. At the same projected offset of 0.40 host radii, the smaller soot core has moved half its available distance and the larger core four fifths.](../../../images/sharpe-stratosphere/toc.svg)

A modeler estimating how much sunlight soot absorbs needs to know which particles hold most of the soot mass. [Sharpe, Li and colleagues](https://doi.org/10.1039/D5EA00127G) imaged 2,865 particles collected over North America. They detected elemental carbon (EC) in 135. In projection, the EC center lay an average of 0.40 particle radii from the particle center. How much does that position tell us?

We reconstructed six flight samples. We then used Particula to compare model populations that fit the reported sizes, flight compositions and projected positions within stated tolerances. For **compact soot cores from 40 to 300 nm**, two populations with the same EC mass by host size can differ in absorption at 550 nm by up to **6.18 m² per gram of EC** on our grid. Requiring identical predicted offset histograms leaves 6.16. Matching the mass-weighted mean core diameter instead leaves **1.57 m²/g EC**.

These differences measure how far two models can disagree. They assume each EC label identifies soot. Testing that assumption and measuring absorption in air require independent observations.

## Why the size of the inclusion matters

A transparent coating can concentrate light inside an absorbing inclusion. Moving that inclusion changes the local field. Its size and the thickness of the surrounding material also matter. [Calculations for wildfire smoke](https://doi.org/10.1038/s41467-024-50070-0) and [measurements of individual soot particles](https://doi.org/10.1038/ngeo2901) already give good reasons to doubt a single enhancement factor.

The Dynamics and Chemistry of the Summer Stratosphere campaign (DCOTSS) adds a rare view inside individual particles sampled largely in the lower stratosphere. The authors used scanning transmission X-ray microscopy (STXM) to map organic material, inorganic material and EC. They suggested that soot often sits near the surface of an inorganic inclusion inside organic material. A modeler might use the projected soot positions to adjust the absorption of a population of coated spheres.

That requires two links. First, how far from the center could the soot have been given its size? Second, which positions belong to the particles that carry most of the soot mass? The published pooled histogram loses both links. We measured the cost of losing them by searching for the largest optical disagreement left after imposing each available observation.

## Larger particles more often carry an EC label

The [supplement, Table S1](https://www.rsc.org/suppdata/d5/ea/d5ea00127g/d5ea00127g1.pdf) counts 135 EC-bearing particles. Multiplying the heights of the size bars by their EC-bearing fractions in [Figure 3A](https://www.osti.gov/servlets/purl/3017296) recovers 134.4 across the six flights. Before opening the last two flight panels, we predicted that EC would be more frequent above 316 nm on both. The reconstructed fraction rose from 1.38% to 4.14% on RF21 and from 1.54% to 37.15% on RF23. We had already seen the pooled panel and totals. The two flights check how that total splits across sizes.

![On all six flights, the fraction bearing EC increases above 316 nm. Over the narrower overlap range the optical counter records more small particles relative to large ones than the images do.](../../../images/sharpe-stratosphere/field.webp)

*Figure 1. Reconstructed number fractions and instrument comparison. Shading identifies the two panels checked last. A uses the size bars from 100 to 866 nm. B divides the sum in the five smaller bins by the sum in the three larger bins, with centers from 165 to 453 nm and the same 316 nm split. Each instrument supplies its own ratio.*

The in-flight optical counter saw a stronger contribution from small particles on every flight. Differences in collection, survival on the substrate or diameter assignment could all produce this pattern. Even within one size range, preferential collection of soot-bearing particles remains possible. We use the imaged population as the reference throughout. [Flight counts, sampling and denominator checks](observations.md)

Larger deposits cover more pixels. Under the paper’s dome model, a constant chance of detection per unit area predicts 87 and 82 large positives in two reconstructions with 94 and 85. Randomly placed isolated marks on disks would produce too many offsets near the edge. The [test on published particle outlines](selection.md) changes its answer when we exclude a 35 nm border. Retaining the detection mask would help distinguish these explanations.

If all 135 labels identify absorbers, replacing their size distribution with the dome prediction changes the [compact absorption gaps](optics.md#does-the-size-allocation-change-the-modeling-decision) by less than 5%. Treating the reported diameter as the width of a disk changes one gap by 21%. Once EC mass agrees in each fine size bin, matching mean core diameter still reduces the gap at least threefold under all 20 combinations of allocation, particle counts and inventory we tested with the main optical model.

The chemical label also matters. In a separate set of fitted spectra, several brown-carbon specimens exceed the same nominal EC threshold. Two disputed labels could reverse the size ordering on RF21 in one feasible reconstruction. A [proposed remeasurement](audit.md) shows why checking only the particles already labeled EC would miss an important source of error.

## The mean offset admits two geometries

The opening illustration shows why the core size matters even in a perfect image. Both centers lie 0.40 host radii from the middle in projection. The smaller core has radius 0.20 times the host radius, so its center can travel 0.80 host radii. Its projected offset covers half that distance. The larger core has half the host radius and covers 0.40 / 0.50 = 80% of its available distance. Either core could also be displaced along the line of sight.

Across many particles, different placements can therefore give the same mean. For random viewing directions, the observed mean offset of 0.403 is consistent with centers distributed uniformly through the available volume if the average core-to-host radius ratio is 0.316. It also fits centers at the outermost allowed radius if the average ratio is 0.487. This second model puts the soot against the host boundary. The distance to an internal inorganic boundary would require another map.

![Nine offsets reach 0.7 or more. A single size ratio misses that tail. Changing how flight composition is averaged reverses which of two placement rules fits more closely.](../../../images/sharpe-stratosphere/location.webp)

*Figure 2. A compares 136 marks in the paper’s Figure 6 with a uniform-volume model with one core-to-host ratio chosen to match the mean. B allows different core sizes. For each placement rule we minimized the largest difference in cumulative fraction at nine bin edges. The dashed line shows a sampling scale for 136 independent marks. Flights share collection conditions, so it serves only as a sensitivity reference.*

Nine marks lie at or beyond 0.7, impossible with the single ratio in Figure 2A. Allow the ratio to vary and both placement rules approach the binned distribution. Which fits more closely depends on whether we average each particle’s EC fraction or divide total EC mass by total particle mass when interpreting Table S4. [Why the composition weights matter](observations.md#how-should-the-flight-compositions-be-weighted)

## A mass measurement changes the optical comparison

The mass absorption cross section (MAC) is total absorption cross section divided by EC mass. For each measurement choice we built two model populations that agree on the quantities specified and differ as much as possible in MAC. Each contains one compact core per EC-bearing particle and a transparent host. We allowed the positions and sizes to differ wherever the data left room. Each row below has its own pair. The gap describes what the measurements leave unresolved within this model. It is neither a confidence interval nor an estimate of atmospheric MAC.

![At matched host-bin EC mass, the high-absorption population places more mass in smaller cores. Matching the mean core diameter or a binary mixing index reduces the largest gap far more than matching offsets.](../../../images/sharpe-stratosphere/compact.webp)

*Figure 3. Simulated compact cores of 40–300 nm at 550 nm. A shows the two populations in the Mass row. B starts with carrier counts by flight and size, flight composition constraints, the pooled offset data and equal total EC mass. That common mass can vary from pair to pair, giving an Images gap of 7.01 versus 6.81 at fixed 1% EC in the [bulk comparison](optics.md#what-do-images-add-to-a-bulk-measurement). Mass adds equal EC mass in each of 12 occupied host bins. Each plus sign adds one requirement to Mass. Joint sizes matches the entire host-by-core size table.*

The two populations in Figure 3A give **13.17 and 6.99 m²/g EC**. They have the same average EC mass per carrier, 2.88 femtograms. Yet a randomly chosen gram of soot is distributed among cores averaging 148 nm in one and 257 nm in the other. In the second population, 39% of EC mass sits in the largest allowed cores. The published position histogram gives each of those particles the same weight as one carrying just a trace of EC.

Matching the mass-weighted mean diameter (D₄₃) closes much of that gap. So does a binary mixing index (χ₂) that describes how evenly EC mass is spread among hosts. The published three-component index also reflects organic and inorganic material in particles without EC. Substituting it for χ₂ would change the test. [Optics, mass constraints and numerical checks](optics.md)

## What to retain from the next measurement

Keep the EC mass, host size and projected displacement together for each particle. For compact cores, even five broad host bins plus one D₄₃ leave a maximum gap of 1.80 m²/g EC. Recording the whole core spectrum separately from host size leaves 2.27. The ranking reverses at 405 nm. [Wavelength and resolution tests](optics.md#how-much-resolution-is-enough)

For irregular soot the benefit depends on the available particles. In one [aggregate library](aggregates.md), matching the same diameter reduces the gap by 29% within a selected size window and by 52% across the full archive. A second library shows little improvement. In six urban size distributions, adding the diameter at least halved the modeled range in all six with spherical optics. It did so in none with an alternative response that depends on how thoroughly the soot is coated. We would test the optical response before replacing individual particle records with a few averages.

A useful flight comparison would measure refractory black carbon mass by core size, coating and absorption over the same sampling intervals. It would align inlet transmission and detection limits before asking whether the measured absorption falls inside the prediction. The [DCOTSS instrument list](https://asdc.larc.nasa.gov/wagdocuments/517/DCOTSS_Instrument_List.pdf) and the archive entries we checked did not identify a matched soot photometer and absorption product for these samples.

If the question concerns position itself, [a calibration calculation](experiment.md) sets a demanding precision target. In a 400 nm host with a 200 nm core, 2.5 nm displacement accuracy would suffice for one test. A simulated 35 nm image grid rarely met it. Establishing where soot sits relative to an **inorganic inclusion** would also require locating that boundary.

[Download the measurements, reproduce the figures and check the calculations](data.md)

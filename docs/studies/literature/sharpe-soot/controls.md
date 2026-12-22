# Heating can move brown carbon across two soot screens

Heating can move organic material across an X-ray classification threshold. It can also produce particles that emit light when heated by a laser. We tested each response on separate laboratory materials. None was the [Richland particle](imaging.md), and no experiment here measured the X-ray Soot Index and laser incandescence on the same sample.

## Four waste condensates cross the aromatic threshold after heating

In a separate heating study, [Sharpe et al.](https://doi.org/10.1080/02786826.2026.2759833) examined organic particles from several sources. In their [supplement, Table S2 and Figures S10–S11](https://doi.org/10.6084/m9.figshare.35050379.v1), four materials came from steam condensates collected during cured-in-place pipe installation. The authors nebulized and dried the material and heated particles on grids in an electron microscope. Compare the cold circles with the hot squares on the left. The right panel asks a different question about laser detection of biomass-derived nanochar.

![All four condensates cross the dotted aromatic threshold after heating. In a separate experiment a laser screen flags less than half the detected nanochar at either current from 350 to 550 °C.](../../../images/sharpe-soot/heating.webp)

*Left, digitized aromatic signals relative to graphite, with independent ±0.10 eV alignment ranges. Right, fraction of each published nanochar histogram above a diameter ratio of 1.4. Lines join the five common temperatures shown. The dotted lines mark separate decision criteria.*

| Material | Reported normalized sp², 25 to 389 °C | Our aromatic score, 25 to 389 °C | Our graphitic-to-aromatic area ratio at 389 °C |
|---|---:|---:|---:|
| X1 | 0.09 → 0.44 | 0.120 → 0.460 | 0.414 |
| X2 | 0.08 → 0.45 | 0.117 → 0.493 | 0.374 |
| X4 | 0.24 → 0.56 | 0.243 → 0.587 | 0.443 |
| X5 | 0.28 → 0.58 | 0.290 → 0.589 | 0.497 |

The reported normalized sp² values and our [digitized point scores](spectra.md) have separate definitions. All four point scores move from below 0.35 to above it, even with the sampled energy offsets. Three heated area ratios overlap the range of the eight soot references. The cold X5 ratio was already 0.726 and **fell** on heating. A rise in the aromatic score need not imply growth of the graphitic-like peak relative to the aromatic peak.

There is a further difference between drawing a component and needing it to explain the curve. We [refit each total without the 307 eV feature](spectra.md), scaling both sets of images to 198.2 vertical pixels per plotted unit. At 389 °C the additional error above 295 eV was 0.11, 0.07, 0.23 and 0.42 pixels for X1, X2, X4 and X5. None reached the one-pixel criterion that all eight soot references met. The largest increase was 0.50 with wider bounds and 0.34 when we evaluated those wider fits on visible blue marks alone. Thus heating changed the aromatic classification without making a distinct 307 eV component necessary by this test.

A normalized signal can rise when other material leaves the particle. The [companion heating study](../sharpe-graphitization/index.md) quantifies how much material would have to leave for that explanation to work. Distinguishing loss from conversion requires the absolute optical depth integrated over the same original support, including positions that go blank. A second visit without heating should match the dose, dwell and scan order. An increase in the absolute band integral beyond the measurement error would challenge pure removal of unchanged material. It would still leave the history of the carbon unresolved.

## Three hot spectra also cross the four-energy cutoff

We expected all four heated condensates to remain below the Soot Index threshold. Three crossed it. We applied the [printed equation](bands.md) to the normalized fitted curves, using the full maximum as the divisor. The local curvature $K$ measures how far the 307 eV signal rises above its neighbors at 301 and 315 eV, divided by the carbon jump.

| Material | SI at 25 °C | SI at 389 °C | Hot SI from visible data marks | Hot $K$ |
|---|---:|---:|---:|---:|
| X1 | −0.029 | 0.178 | 0.170 | −0.007 |
| X2 | −0.044 | 0.136 | 0.128 | −0.035 |
| X4 | −0.077 | 0.171 | 0.169 | 0.009 |
| X5 | −0.038 | 0.003 | 0.006 | −0.116 |

The index compares 307 eV with 288.5 eV. A decline in the oxygenated feature can raise the index without a new maximum near 307 eV. All four hot curves had little positive curvature, whereas the twelve reference curves above the fitted area cutoff had $K>0.07$. Heating therefore complicates an inference about origin. It could have formed new carbon structures or removed oxygenated material. We have no evidence that these treatments occurred in the imaged smoke.

Curvature is an imperfect safeguard. We tried cutoffs that excluded one source group at a time, using the widest interval between tied optimal thresholds. The 37 reference curves yielded two errors for curvature, three for peak-normalized SI and 16 for the aromatic ratio. We had already seen these data. At a fixed curvature cutoff of 0.05 all seven [Hopkins et al.](https://doi.org/10.1016/j.jaerosci.2007.03.009) materials reused in Sharpe’s set passed when read from the earlier figures. Only two of six other spectra in Hopkins Figure 4g–l passed. Several lie near the cutoff. We would not adopt this as a new classifier.

Two more checks show how a single gate can control the outcome. In the earlier study, spark-discharge Palas carbon passed the aromatic gate but gave SI −0.038. Amorphous carbon gave SI 0.297 but a graphite score of only 0.307. Substituting the public routine's graphite factor raised the latter to 0.374. Neither result establishes visible absorption. [Schnaiter et al.](https://doi.org/10.1016/S0021-8502(03)00361-6) measured spark-discharge material separately. Combining those optical constants with a different specimen's X-ray curve would not validate a paired prediction.

## A scattering screen misses mature nanochar

[Corbin et al.](https://doi.org/10.1126/sciadv.aei7816) produced nanochar by heating biomass-burning organics. They found that mature nanochar could resemble soot in the single-particle soot photometer (SP2). We used their [archived Figure 6 and Figure S11 data](https://doi.org/10.5281/zenodo.22970386) to ask whether a fixed threshold would make a safe interference check. The figure data give the ratio of the scattering-equivalent core diameter to the refractory-black-carbon mass-equivalent diameter. Both diameters rely on calibration. This is a different measurement from ordinary scattering at 550 nm.

Before reading the S11c and S11e histograms we set a flag at a ratio of 1.4 or greater. We wanted to retain at least 95% of the laboratory soot histogram and flag at least 90% of the nanochar weight at 350, 450 and 550 °C. We normalized each column by its own sum and used the plotted bin centers. The results are conditional on a particle producing a usable signal.

The rule flagged 4.1% of the laboratory soot weight. At 350 °C it flagged only 16.7% and 45.3% of the nanochar at the two current settings, below our expectation even for this less mature material. At 450 °C those shares fell to 15.4% and 7.9%. At 550 °C both were below 8%. Even choosing the best upper threshold separately at 450 °C while retaining 95% of the soot would flag only 22.3% and 15.8%.

The result also holds in a size range near the 134 nm diameter of a compact sphere containing the [assigned soot mass](imaging.md). Among 10,516 valid entries with refractory mass-equivalent diameters of 120–150 nm in the 450 °C, 4,000 mA file, only 103 reached 1.4. Recomputing the ratio from every usable diameter pair added 329 entries and no flags. This is a size check on a different current setting. It gives no estimate of nanochar abundance in air.

## Agreement at one wavelength can give the wrong answer

An absorption instrument converts absorption to equivalent black carbon (eBC) by dividing by an assumed soot mass absorption cross section. The SP2 estimates refractory black carbon (rBC) by laser-induced incandescence at 1064 nm. At a fixed treatment temperature we asked whether the two reported fractions agree within 25% of the rBC fraction. We chose the 25% tolerance for this test.

The archive contains a normalization ambiguity. The paper uses a soot reference of 8 m²/g at 550 nm with inverse wavelength dependence. Dividing each measured mass absorption cross section by $8(550/\lambda)$ gives a fraction if both masses use the same basis. For the 25 positive wavelength–row combinations with matching Figure S3 densities, the archived fraction divided by this calculated fraction equals the numerical density in g/cm³ to within 0.000009. One 50 °C measurement is negative at 870 nm but its archived fraction is positive. The 250 °C row lacks a matching density. We retained the two normalizations because the plotted numbers alone cannot establish which denominator was used at each step.

At 450 °C three optical readings averaged 3.81 and 0.696 m²/g at 450 and 870 nm. The rBC fraction was 0.17. At 870 nm the archived eBC fraction of 0.206 and the calculated fraction of 0.138 give eBC/rBC ratios of 1.21 and 0.81. Both pass despite the source being laboratory nanochar. This comparison assumes that the two temperature axes refer to the same treatments. The SP2 values have two decimal places and no row-level uncertainty in this extract.

## A two-wavelength rule rejects known soot too

Across eight optical rows with an SP2 temperature match, none passed at both wavelengths under either normalization. Repeated optical rows share the same SP2 value at that temperature. One had zero reported rBC and could not pass. The failure is predictable from the spectral slope. For both eBC estimates to fall between 0.75 and 1.25 times a common positive rBC value, the 450-to-870 nm absorption Ångström exponent must lie within

$$
1\pm\frac{\log(1.25/0.75)}{\log(870/450)}=1\pm0.775.
$$

The nanochar values spanned 1.95–3.51. A slope inside the interval would be necessary but insufficient for agreement.

As a specificity check we gave the calculation the exact soot mass. We tested six spherical core diameters from 70 to 300 nm at two [soot indices](optics.md). We included bare spheres, transparent shells at outer-to-core diameter ratios 1.5 and 2, and an absorbing organic shell at 1.5. Only two of 12 bare cases and 11 of 36 coated cases passed. For example, a 135 nm sphere at $1.95+0.79i$ gave ratios of 0.90 and 0.75. A transparent coating that increased the diameter to 202.5 nm raised the 450 nm ratio to 1.32, outside the test.

A useful calibration experiment would split a size-selected aerosol between a grid sampler, the SP2 at two laser powers and absorption and scattering instruments. Include bare and coated flame soot, young and mature nanochar, mixtures of known mass and repeat exposures without heating. An operational soot check would need to retain the known soot across sizes and coatings while rejecting the known char. Neither shortcut here met both requirements.

[Return to the study](index.md) · [Optical calculations](optics.md) · [Tables and replay](data.md)

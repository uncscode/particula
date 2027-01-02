# What the desorption records tell us about volatility

We recovered a large contrast between pure levoglucosan and pyrolysis mixtures from [Xie et al. (2026), Figure 2A and Dataset S1](https://doi.org/10.1073/pnas.2614944123). For three of the six curves we checked, the figure key and workbook put the same tracer on opposite sides of the proposed chamber threshold. Two differences are large and one is close to the cutoff. A temperature check shows why the original peak records matter more than the color key.

## The workbook recovers the published markers

The authors heated the samples in helium, starting at 298 K for 0.4 min, ramping at 70 K/min to 623 K and holding for two minutes. They measured ion intensity during desorption, estimated an apparent enthalpy from an Arrhenius slope and extrapolated a pressure from the signal peak to 298 K. Filter sections and pipetted condensates followed different preparation routes. The signal at C₆H₁₀O₅ can include unresolved isomers. A change in mixing, thermal decomposition or ionization during heating could change its shape.

We selected the 13 C₆H₁₀O₅ records in the oil, wood and manufactured board groups (B, W and F). We express the effective saturation concentration ($C^*$) in µg/m³ and report the base-ten logarithm of its numerical value. This apparent $C^*$ comes from the heating experiment. Applying it to equilibrium in suspended particles requires a [transfer assumption](transport.md). Relative to the published pure mean of 4.07, the mixtures are 1.37 to 4.31 decades lower. Reading marker centers in panel A reproduces the pairs to within 0.016 decade and 0.28 kJ/mol. A four-pixel reading error corresponds to about 0.058 decade and 0.82 kJ/mol. This checks transcription. We have no independent precision estimate for the individual mixtures.

A [thermodenuder inversion by Zhang et al. (2024), Figure 2](https://doi.org/10.1021/acs.estlett.4c00608) gave log₁₀ concentrations of $0.7\pm0.2$ for solid levoglucosan and $1.1\pm0.1$ for the liquid. Their spruce smoke estimate was $1.8\pm0.1$ assuming liquid particles at 50% relative humidity. W1c lies near the solid estimate. That numerical agreement cannot identify the phase, and the spruce comparison shows why a matrix need not always reduce apparent volatility.

The agreement weakens when we trace the same quantities through the temperature curves. In the right panel below, the two ends of each line should agree if the keyed curve uses the tabulated pair. The dotted line marks 11 µg/m³, the [chamber comparison](experiment.md) chosen for this study.

![All fourteen pairs agree with the markers in panel A. W1b and W1c cross the chamber threshold by large margins and W13 crosses by a small margin.](../../../images/xie-matrix/assay.webp)

*Left, the 13 workbook entries and pure reference against digitized marker centers. Right, six selected checks of the Figure 2B legend. Diamonds show the intercept recovered by fitting the color trace. Agreement at 298 K alone does not check the enthalpy.*

| Sample | Workbook log₁₀ C* | Curve keyed to sample | Workbook $H$ (kJ/mol) | Curve $H$ (kJ/mol) |
|---|---:|---:|---:|---:|
| W1a | −0.240 | 0.415 | 110 | 101.3 |
| W1b | 1.580 | 0.687 | 92 | 102.4 |
| W1c | 0.680 | 1.689 | 102 | 91.0 |
| F11 | 0.720 | 0.740 | 90 | 87.8 |
| W11 | 2.700 | 2.734 | 66 | 65.1 |
| W13 | 1.060 | 1.034 | 77 | 76.4 |

Compare both concentration columns with $\log_{10}(11)\approx1.0414$. W1b moves from above the threshold to below it and W1c moves the other way. **W13 also crosses**, from 11.48 to 10.81 µg/m³. To recover those values, select W13 at `tolerance` 12 and `upper_k` 450 in the [archived `line_fits.csv`](replay.md) and raise ten to the powers `table_log` and `log_fit`. The W13 difference is only 0.026 decade. A small change in the inferred concentration could change its classification, so we would prioritize the much larger W1b and W1c discrepancies when checking the original traces.

The color keyed to W1b follows the workbook pair for W1c closely. We cannot establish the intended identities from a raster. Near the crossing of thin curves, antialiasing can turn one color into another. We therefore kept each key as printed and varied the permitted color distance and fit range. The inferred log values for W1b span 0.685–0.688 and those for W1c span 1.681–1.689. At pixel column 1358 the strong matches to the W1c and W11 keys are 62 pixels apart. A check independent of color also fails to recover the lowest tabulated curve. At 298.05 K the lowest visible ink is near 0.37 while the W1a pair predicts −0.237. The [data guide](replay.md) specifies the coordinate transformations.

## A literal pressure reconstruction puts 251 peaks above the ramp

Temperature and pressure enter the extrapolation together. Supplemental Note 1 cites the stoichiometric reference described by [West et al. (2023)](https://doi.org/10.1021/acs.analchem.3c00923). [Xie et al. (2024), equation 7](https://www.osti.gov/pages/servlets/purl/2371849) give its full expression. For a formula CₓHᵧO𝓏 the peak reference in pascals is

$$
p_{\mathrm{ref}}=\frac{\phi\,(0.21)(101325)}{x+y/4-z/2}.
$$

The earlier work used the upper estimate $\phi=1$. For C₆H₁₀O₅ that gives 3546.375 Pa. We tested whether this literal choice could generate the printed values. With positive enthalpy $H$ in J/mol, pressure at 298 K must satisfy

$$
p_{298}\le p_{\mathrm{ref}}\le p_{298}
\exp\left[\frac{H}{R}\left(\frac1{298}-\frac1{623}\right)\right].
$$

This check uses the endpoints alone. It allows arbitrary desorption histories between them. We verified the ideal-gas conversion between workbook pressures and mass concentrations on all 1,548 records, then limited the pressure test to the 1,418 containing only carbon, hydrogen and oxygen.

Under this reference, about 18% of the 1,418 tested records require peaks above 623 K. With the supplement's gas constant of 8.3145 J/(mol K) and 298 K we count 251 rows above the upper limit. Using 8.314, which reproduces the workbook conversion exactly at 298 K, gives 250. Using 298.15 K gives 256. This variation reflects numerical conventions on a fixed set of records.

| Change to the calculation | Rows above the limit |
|---|---:|
| Published ramp and full reference | 251 |
| Raise the end temperature to 648 K | 167 |
| Raise it to 723 K | 51 |
| Keep 623 K and halve the reference | 144 |
| Halve it, raise H by 0.5 kJ/mol and raise log pressure by 0.05 | 116 |
| Halve it, raise H by 5 kJ/mol and raise log pressure by 0.05 | 51 |

A common scale change cannot recover every record. Row 1459 requires a multiplier of at least 0.0976 to put its peak at or above 298 K. Row 1420 requires at most 0.0221 to keep its peak below 623 K. The best common multiplier still misses ten rows. Multiplying instead by the relative ion abundance of each formula leaves three rows too hot and 28 too cold. That abundance proxies mole fraction through an assumed response factor. We have no evidence that it belongs in the peak-pressure equation.

## Douglas fir signals peak below the inferred temperatures

Dataset S1 omits the individual peaks. We compared the inferred temperatures with the strongest visible signals in Figure S4. The oil panel admits the inferred temperatures for both samples. The Douglas fir panel gives a different result.

![The full reference puts W13 and F13 above 623 K. The strongest visible Douglas fir signals lie below the three inferred peak temperatures.](../../../images/xie-matrix/calibration.webp)

*Left, peaks implied by the workbook with two reference pressures. Right, the colored bands span all temperatures with visible signal within 6 or 25 image pixels of the highest signal in each panel. These are sensitivity bands for reading the graphic. They do not resolve overlapping traces or quantify measurement error.*

In panel S4e the narrow band runs from 442 to 479 K and the broad band from 438 to 494 K. The W1a, W1b and W1c rows imply 538, 514 and 523 K. Even if we assign the top of this panel to W1a and use its tabulated 110 kJ/mol, the broad band permits 5.25 to 163 µg/m³. The proposed 11 µg/m³ comparison switches sides at 480.5 K. We cannot select W1a as a confidently low value from this check.

We also asked whether each **sample** could have its own pressure multiplier. The ramp alone permits this. If the strongest signal in S4b represents B1, the 25-pixel band requires a multiplier of at least 0.303. Yet row 247 in the same sample requires a multiplier no greater than 0.065. Allowing favorable shifts of 5 kJ/mol, 0.05 decade in pressure and 2 K can reconcile those limits. These allowances are deliberate sensitivity tests.

A second graphic tests the same reference without assigning a particular ion. In Figure S3 the authors show three B1 measurements. For a neutral CHO formula with at least one oxygen and nonnegative double-bond equivalents, $y\le 2x+2$. The molecular mass in g/mol divided by $x+y/4-z/2$ is therefore at least 9.3 for positive oxygen demand. Inserting this conservative bound at 623 K gives

$$
H+10.9364\log_{10} C^*_{298}\ge86.42
$$

with $H$ now in kJ/mol and concentrations in µg/m³. In each replicate we found at least one colored mark for which the left side stays below 82 even allowing a 16-pixel shift toward agreement on both axes. This is a check of the scatter envelope conditional on formula class and the pressure convention. The figure does not identify those individual points.

A different reference, a different peak definition or a processing step absent from the workbook could explain it. The decisive records would be the original ion traces, temperature histories, peak selections, fit windows and the pressure assigned at each peak. Throughout this study we keep the tabulated values unchanged.

## The fitted enthalpy also sets the extrapolated concentration

For a fixed peak temperature the same enthalpy enters both axes of the published enthalpy–volatility plot. Differentiating the extrapolation gives

$$
\frac{\partial \log_{10}C^*_{298}}{\partial H}
=-\frac{1000}{R\ln 10}\left(\frac{1}{298}-\frac{1}{T_{\rm peak}}\right)
$$

for $H$ in kJ/mol. At a 500 K peak a 10 kJ/mol change moves the inferred concentration by 0.71 decade. Slope and intercept errors therefore move together.

The 14 pure levoglucosan runs in Table S2 give a regression of $H$ on log concentration of −12.9 kJ/mol per decade with correlation −0.75. Restricting to the twelve 70 K/min runs gives −14.2 and −0.80. This covariance exists without changing chemical identity. It cannot establish how much of the mixture trend comes from entropy, kinetics or the estimation procedure.

Changing the volume deposited at fixed concentration in runs 3–7 gives a slope of −0.77 in log concentration per decade of loaded mass. Changing solution concentration at fixed volume in runs 11–14 gives +0.064. Runs 3 and 14 have the same nominal settings and differ by 0.3 decade. The groups are small and there is no comparable repeat series for W1c or F11. Independent [work on filter desorption and sample loading](https://doi.org/10.1021/acs.est.5c18488) motivates testing two deposit masses as well as two ramp rates.

The supplement estimates mole fraction from integrated ion signal. Across the 13 pyrolysis samples the log apparent concentration shift relative to the pure reference has slope 0.414 against log signal fraction. Leaving out one sample at a time gives 0.159–0.606. A simple proportional dilution rule would have slope one under equal response. This comparison cannot isolate an activity coefficient because the signal fraction, host composition and phase state all change together.

For the next step we would repeat the same extract at two loadings and several ramp rates, then measure [uptake by suspended particles](experiment.md) from that extract. A change in apparent concentration with loading alone would undermine transfer of the heated value to a fixed equilibrium model.

[Choose a second formula](tracers.md) · [Check the oil residue](oil.md) · [Return to the study](index.md)

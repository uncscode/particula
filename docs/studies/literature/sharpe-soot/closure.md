# Which measurement would identify the main absorber?

The simplest experiment would measure absorption and scattering at several wavelengths. It could reject many proposed optical constants. Even with the geometry known exactly, however, we found two passive models of a coated sphere that agree closely on both spectra and assign most of the absorbed power to different materials. Measuring a seed before coating helps. A separate measurement of the coating helps if its properties carry over. The most promising comparison uses a common count before and after coating.

## How different can the materials be?

We kept the [200 nm particle and its 92.83 nm core](core.md) fixed. The reference soot has imaginary refractive index $k=0.79$. Lowering that to 0.50 and setting the coating to $k=0.08876(550\,\mathrm{nm}/\lambda)^{0.337}$ reproduces the reference absorption at 450 and 870 nm. The core share falls from 60% to 39% in blue light and from 65% to 41% in the near infrared. We fitted those two absorption values. At 550 and 660 nm the differences stayed below 1.5%.

How much does this reversal depend on choosing the materials? We paired two soot indices with 18 prescribed coating spectra from the [wildfire and nanochar comparisons](optics.md). In 12 of the 36 cases the coating absorbed more than half the light at 450, 550, 660 and 870 nm. **None of those 12 matched the reference sphere** in both absorption and scattering across all four wavelengths. We allowed ±5% on each prediction and required the intervals to overlap. The closest case required ±27.4%.

We then [searched a wider range of indices](../../../../studies/sharpe-soot/screen.py) at the same diameters. For each choice of core index and coating real index, we fitted coating loss at 450 and 870 nm and used a power law between them. Of 3,016 solutions with exponents from 0 to 2.5, 380 gave a coating majority and matched both signals at all four wavelengths under the ±5% rule. The two searches used different material ranges. These counts show how much the choice of materials matters, without estimating how often such particles occur in smoke.

The fit lets coating loss vary independently of the real index. Real and imaginary refractive indices are linked across frequency, so we next tested whether that link rules out a reversal. For photon energy $E$ we used a sum of damped resonances,

$$
m^2(E)=1+\sum_\ell\frac{F_\ell}{E_\ell^2-E^2-i\gamma_\ell E}.
$$

Nonnegative strengths and positive damping give a passive response with the $e^{-i\omega t}$ convention. We kept the same budgets in each model. Core and coating have 400 and 250 eV² for low-energy oscillators and 200 and 100 eV² for a common set of carbon-edge terms within each material. These are assumed budgets. The construction tests mathematical consistency without identifying molecular transitions.

For the dispersive reference we approximated the constant-index core and wavelength-dependent host from the [first sphere test](core.md). Its 450 nm core share is 60.3%, compared with 60.0% in that test. We fitted the two edge shapes by nonnegative least squares, put unused edge strength at 500 eV and evaluated the full complex square root. A linear optimization approximated each target dielectric function at 81 energies spanning 405–1,064 nm. An additional nonlinear fit adjusted the low-energy strengths to match coated absorption, coated scattering and bare absorption at 450 and 870 nm. We supply that third set of coefficients so the [independent forward calculation](../../../../studies/sharpe-soot/witnesses.py) can check it directly.

A narrow 0.10 eV edge width left errors of 0.28 optical depth between the fitting points when we checked every 0.01 eV. At 0.25 eV edge width and 0.35 eV low-energy width the largest error was 0.0391 for the core and 0.0209 for the coating on assumed 200 nm paths. Edge widths of 0.5 and 1 eV did worse than our 0.05 criterion. Changing among the three retained models moved the edge optical depths by at most 0.000006. This is agreement between models. The larger errors against the digitized curves still matter. The central SI became 0.0827 with the full maximum but 0.1001 with the four-point maximum, just across the cutoff.

| Model at 450 nm | Core $n+ik$ | Host $n+ik$ | Core share | Bare scattering, µm² |
|---|---|---|---:|---:|
| Reference | 1.946 + 0.800i | 1.490 + 0.062i | 60.3% | 0.001329 |
| Lower core loss | 1.951 + 0.502i | 1.490 + 0.095i | 39.2% | 0.001021 |
| Lower core index | 1.385 + 0.616i | 1.592 + 0.081i | 45.9% | 0.000585 |

The [spectral comparison](index.md) shows all three. Between the reference and the lower-index case the largest relative difference over a 1 nm grid from 450 through 870 nm was 1.36% or less in coated absorption and 1.03% or less in scattering. Yet the core took 60.3–64.5% in the first and 42.6–45.9% in the second. Equal bare absorption at the two endpoints also failed to settle the assignment. The lower-index core reaches $n=1.25$ at 870 nm. Whether a real soot seed can behave like this is a separate empirical question.

## Bare flame particles challenge both sphere models

We digitized 470 absorption points and 15 albedo boxes from [Forestieri et al. (2018), Figures 2, 4, 5 and 6](https://acp.copernicus.org/articles/18/12141/2018/). The [associated record](https://doi.org/10.25338/B8JP4V) did not yield downloadable raw tables during this study. We applied the three predictions without fitting to these plots.

![Absorption measurements on two fuels favor the reference and lower-index cores over the lower-loss core. Albedo is higher in both methane groups than the lower-index sphere predicts. The ethylene box covers all three central predictions.](../../../images/sharpe-soot/bare-flames.webp)

*Left, medians and interquartile ranges of modeled divided by measured absorption at the diameter of each point. Right, measured albedo quartiles at size parameter 0.54 and bare sphere predictions across 0.45–0.63. Fresh includes nascent and nascent–denuded methane particles. Stripped denotes coated–denuded particles. Absorption points and albedo bins cannot be paired individually.*

For 75–110 nm volume-equivalent diameters, the median predicted-to-measured absorption ratios at 532 nm were 0.92 and 0.91 for the reference and lower-index models in methane (27 points). For ethylene the pooled ratios were 1.01 and 1.02 (22 points). The lower-loss model gave 0.61 and 0.67. It fails a 20% median tolerance in both. Methane at 630 nm gave 1.08, 1.07 and 0.72, respectively, across 25 points.

At 532 nm the size parameter $x=\pi d/\lambda=0.54$ corresponds to 91.4 nm. We assigned the gray methane boxes to the nascent series and corrected the apparent −0.05 offset, consistent with the plotted positions. The caption calls the shifted boxes black in one sentence. The observed albedo interquartile ranges were 0.136–0.219 for nascent methane and 0.194–0.224 after coating and denuding. The latter bin has only five observations. The bare reference and lower-index spheres give 0.117 and 0.048 at the center. Both fall below the methane ranges. The denuded ethylene interval of 0.006–0.145 spans both predictions.

### How much can shape change that result?

For a bare homogeneous particle of solid volume $V$, scalar susceptibility $\chi=m^2-1$ with positive imaginary part and vacuum wave number $k_0$, an upper bound on scattering per absorption is

$$
\frac{C_{\rm sca}}{C_{\rm abs}}
\leq \frac{k_0^3 V}{6\pi}\frac{|\chi|^2}{\operatorname{Im}\chi}.
$$

This is a one-sided test for a local, nonmagnetic material. It holds at any orientation. Related material and radiation bounds appear in [Miller et al.](https://doi.org/10.1364/OE.24.003329) and [Gustafsson et al.](https://doi.org/10.1088/1367-2630/ab83d3).

To see the volume dependence, write the far-field amplitude as $k_0^2/(4\pi)$ times the transverse projection of the Fourier integral of $\chi\mathbf E$ over the solid. The triangle inequality for the angular root-mean-square norm and the angular integral of the squared transverse projection give a factor $8\pi/3$ in power. The squared integral of $|\chi\mathbf E|$ is at most $V|\chi|^2\int|\mathbf E|^2dV$. Absorption is proportional to $k_0\operatorname{Im}\chi\int|\mathbf E|^2dV$. Dividing cancels the unknown internal field. Residual coating, anisotropic carbon or a change of material violates the single-susceptibility assumption.

At the upper edge of the bin, 106.7 nm, the lower-index bound is 0.091. The lower methane quartiles expressed as scattering per absorption, $\omega/(1-\omega)$ for albedo $\omega$, give 0.158 and 0.241. Both exceed the bound by more than our target 25%. Even the reference has a bound of only 0.160 at the bin center. Treating all particles as a single size strains that model too.

**The size distribution can change the decision.** For an ensemble the bound uses absorption-weighted solid volume. If absorption is proportional to mass and the number distribution of mass is lognormal with geometric standard deviation $s$, multiply the arithmetic mean volume by $\exp[(\ln s)^2]$. At $s=2$ that factor is 1.62. We do not know the appropriate value for each plotted box.

Section 3.3 of Forestieri et al. corrects both extinction and absorption for multiply charged particles. Assuming both coefficients scale with mass gives the same multiplier for each, which cancels in albedo. If larger particles scatter disproportionately, their effect can remain. For the paper's illustrative 5% doubly charged by number at four times the mass, the volume factor is $(0.95+16\times0.05)/(0.95+4\times0.05)=1.52$. Combining this example with $s=1.3$ raises the upper-edge bound to 0.149. Increasing absorption relative to extinction by 5% would lower the two quartile ratios to 0.102 and 0.181. Neither then clears the 25% margin. We lack bin-specific charge and mass data to select between these cases.

A neighboring bin shows why the reference needs the same scrutiny. For six gray methane observations at size parameter 0.36 the lower quartile gives 0.094 scattering per absorption. The reference ceiling is 0.047 at the center and 0.092 at the upper edge. A 5% increase in absorption relative to extinction reduces the observed ratio to 0.042.

The methane result is a reason to test the lower-index model on matched seeds. It cannot eliminate a coating majority in general. The flame particles, the imaged particles and the constructed optical materials have no established sample identity.

## A three-arm test of where the energy goes

Measure a size-selected bare seed, the same seed population after coating, and a 200 nm aerosol of the organic material alone. Monitor charge, number, size and optical calibration in each arm. Collect seeds before coating because [removing the coating by heating](controls.md) can change the seed.

For the reference and lower-index bare spheres, 450 nm scattering is promising. Under the same size uncertainty this test failed to separate the reference and lower-loss cases. We used 0.51 Mm⁻¹ as the ten-second noise scale and 4% for calibration following [the instrument evaluation in section 2.5](https://amt.copernicus.org/articles/16/4229/2023/). We added an assumed 2% number uncertainty. We allowed median diameters from 90.83 to 94.83 nm in 1 nm steps and geometric standard deviations of 1 or 1.03. With six independent ten-second blocks, intervals of ±1.96 noise standard errors plus the systematic margins separate above approximately 2,075 particles cm⁻³. A single block requires about 5,083 cm⁻³. Those thresholds distinguish this pair under the stated noise model. They exclude drift and uncertainty in the scattering angular correction.

We then let the two complex indices vary independently at each wavelength. We searched for a rival with at most 49.99% core absorption and minimized the largest $|u-v|/(u+v)$ over the measured cross sections. This is the fractional tolerance **on each prediction** at which their intervals touch. A 5% tolerance allows a ratio of 1.105. Separate number errors multiply all optical channels in an arm by a common factor. They add to that tolerance. Neither allowance is a measured instrument uncertainty.

| Constraint added to bare and coated absorption and scattering | 450 nm | 870 nm |
|---|---:|---:|
| None | 0.79% | 2.25% |
| Intervals of ±15% on each prediction of coating $k$ overlap | 0.79% | 6.06% |
| Actual coating $k$ within 15% of its reference value | 6.27% | 12.42% |
| Exact size and count for organic-only control, identical material | 6.26% | 10.68% |
| Uncertain size and count for organic-only control, identical material | 4.82% | 9.07% |
| Same control with $n$ within 0.02 and $k$ within 15% of the actual coating | 1.27% | 5.14% |
| Same control with $n$ within 0.02 and $k$ within 20% | 0.79% | 3.78% |

We allowed the core and outer diameters to vary by ±2 nm and the two number scales by ±5%. The uncertain control had those same allowances. Each cell is an achieved discrepancy from a local search. We used three initial materials, adding eight starting points for the strict coating constraint and selected controls. A large entry cannot establish that every other solution fails.

The difference between the two $k$ rows changes the experimental priority. Overlapping intervals admit a 35.3% increase. A direct constraint on the actual coating made the test more discriminating than even a size-selected control in this search. An isolated organic particle may have a different composition, water content or density from the coating. At a 20% allowance on coating loss, the organic control added no discrimination at 450 nm. A nonabsorbing seed coated in parallel could check whether the organic aerosol represents the deposited material. Its size, refractive index and wetting behavior would need separate controls. A further measurement after growing the same coating to 300, 400 or 500 nm gave 5.6%, 7.1% and 7.6% at 870 nm, respectively, with a common diameter offset and an additional number uncertainty.

## Can the rival fit every wavelength at once?

We kept the oscillator budgets above, fixed the edge terms and fitted nonnegative strengths at 88 lower energies per material. We linearized the optical predictions about successive dielectric functions at 23 points equally spaced in photon energy, then [checked the nonlinear predictions](../../../../studies/sharpe-soot/triple.py) at all 421 integer wavelengths from 450 to 870 nm. The six measurements are absorption and total scattering for each of the three arms. A scattering instrument with a limited angular range would need its own forward calculation.

One solution put **46.6–49.8%** of the power in the core while the reference put 60.3–64.5% there. The largest discrepancy, in bare absorption at 487 nm, required ±4.53% on each prediction for overlap. The larger prediction was 1.095 times the smaller. This is a narrow reversal. The two populations have different assumed metrology. We increased the core and coated diameters by 2 nm, decreased the organic diameter by 2 nm and applied number factors of 1.05, 1 and 0.95 to the bare, coated and organic arms. The organic-only $k$ was 13–19% lower than the coating’s. Their real indices differed by at most 0.0191.

With exact sizes and numbers we found only an 8.65% fit at that 20% material allowance. With the shifts but identical organics it was 9.73%. Requiring a core share below 45% raised the mismatch to 8.81% even with the shifts and 20% allowance. The alternative has little margin. The change in calculated carbon-edge optical depth on an equal 200 nm material path was below 0.000013. Different actual diameters would change the projected optical depth. We did not fit a common measured X-ray map to these two particles.

![A rival model overpredicts coated absorption and underpredicts bare absorption. In separate optimizations the smallest difference in the paired ratio was about 3% at 450 nm and 14 to 16% at 870 nm.](../../../images/sharpe-soot/paired.webp)

*Top, one six-signal fit with the specified number factors. Shading shows the raw differences allowed by ±5% per prediction. Bottom, independent searches at each wavelength. The left band marks a factor of 1.03. The last two rows require the four absolute signals to agree as well. The number error applies separately to the two arms.*

## Test the ratio on the same seed population

The differences between the two models tend to have opposite signs for coated and bare absorption. A common count makes that pattern visible. Let $H$ be total absorption after coating divided by absorption of the bare seeds, per seed, and $E$ be the corresponding ratio using only power dissipated in the coated core in the numerator. The desired core share is $E/H$. Measuring $H$ alone leaves the internal field enhancement $E$ unknown.

We [refitted the spectra](../../../../studies/sharpe-soot/paired_optics.py) allowing the three sizes and number factors to move continuously inside their limits. We added two possible targets. One compares the 450-to-870 nm scattering ratio in each of the organic-only and coated arms. The other compares $H$ across the spectrum using a separate measurement with a common count. Each ratio must be within a factor of 1.03 of its reference. That target is stricter than the pointwise interval test.

For a ±5% number range, a rival with less than half the energy in the core met the two scattering ratios within a factor of 1.027 and the six signals at 4.66% tolerance. It missed the absorption ratio by a factor of 1.216 at worst. We found no solution meeting the joint targets with $H$, even allowing ±10% number errors. Two initial solutions for each setting gave 32 attempts overall. We rejected one for exceeding the requested share on the fine grid. This search cannot exclude other solutions.

For a simpler test we [removed the organic-only arm and the spectral constraint](../../../../studies/sharpe-soot/enhancement.py). We allowed core $n$ from 1.2 to 2.6 and $k$ from 0.10 to 1.50, coating $n$ from 1.25 to 1.80 and $k$ from 0.005 to 0.30. We screened 65,536 points from a scrambled Sobol sequence and tried twelve constrained local fits per setting. Absorption and scattering within one arm share a number factor. The paired measurement of $H$ uses neither factor.

Without the absolute signals we matched $H$ to numerical precision with either phase in the majority. Requiring all four signals at ±5% per prediction and allowing ±10% number error, the closest rival we found at 450 nm gave 3.045 against a reference of 2.962. At 870 nm it gave 2.880 against 2.521. A factor of 1.03 would miss the blue difference and resolve the near-infrared one for these rivals just under half. Requiring the rival core share to stay at or below 45% increased the smallest factors we found to 1.142 and 1.278, respectively.

### Test a second coating thickness before relying on the ratio

This design builds on earlier work. [Lack and Cappa](https://acp.copernicus.org/articles/10/4207/2010/) calculated how an absorbing coating changes lensing. [Cappa et al.](https://doi.org/10.1126/science.1223447) compared modeled and measured enhancement in California. [Liu et al.](https://doi.org/10.1038/ngeo2901) related enhancement to the amount of other material associated with individual black carbon particles. The additional question here is whether matching those kinds of observables would identify where the energy went.

The blue versus near-infrared preference above depends on letting each wavelength have its own optical constants. Of 32 full-spectrum searches, eight produced solutions that met all their assigned targets. They came from the signal-only and scattering-color searches. Their $H$ values at 200 nm exceeded the reference by 13–22% at 450 nm and 21–22% at 870 nm. A wavelength ratio can remove much of the common excess. Measure the absolute coated-to-bare change at both wavelengths.

We [carried all eight solutions forward](../../../../studies/sharpe-soot/check_ratio.py) without refitting. Keep the seed fixed and grow the coating from 200 to 400 nm nominal outer diameter. Compare absorption in the two states using the same beam. All eight fits reached the upper limit of the allowed diameter offset. We carried that offset through both states, so the alternatives use 202 and 402 nm while the reference uses 200 and 400 nm. For fixed particle number the bare measurement cancels. At 870 nm the rival models predicted a **24–28% larger ratio** than the reference. At 450 nm the excess was 10–11%. These are eight related fits to a constructed target. They have no sampling weights.

Changing only the second diameter to 398, 400 or 402 nm left an excess of 20–28% at 870 nm. Also reducing the imaginary coating index in that state by 10% left 11–18%. A reduction of 21–27% restored equality at this wavelength with the real index fixed. That last test varies a single optical constant and does not enforce a common dispersive material across thicknesses.

Shape is another limit. At 532 nm, replacing the reference sphere by the [two equal-volume aggregates](geometry.md) changed $H$ from 2.95 to 2.57–2.60. For the lower-index alternative it changed from 2.95 to 3.02–3.05. The direction depends on the material. Without morphology and coating controls a discrepancy of that scale could be mistaken for evidence about which phase absorbed the light.

Start with a common inlet, count losses on each path and alternate coated and bypass streams through the same absorption instrument. Keep the absolute signals. Independently check core size and shape before and after coating and test the count ratio on two bypass streams. A change in seed structure, evaporation or preferential loss can also shift $H$. Verify the 3% target on that apparatus. If the ratio is computed from the same two uncertain absolute readings, it adds no independent information.

---
theorySection: true
theorySymbols:
  σ: local-extinction@theory-10.4.1-p1
  τ: local-optical-depth@theory-10.4.1-p3
  z: local-height@theory-10.4.1-p3
  k: local-layer-number@theory-10.4.1-p3
  c: local-dry-mass-concentration@theory-10.4.1-p5
  α: local-extinction-per-dry-mass@theory-10.4.1-p5
  f: local-humidity-growth-of-extinction@theory-10.4.1-p5
  h: local-equivalent-height@theory-10.4.1-p12
  b: local-blind-zone@theory-10.4.2-p5
  g: local-relative-scale-error@theory-10.4.2-p7
  δ: local-small-error@theory-10.4.2-p10
  ε: local-scale-error-of-one-profile@theory-10.4.2-p10
  m: local-bin-number@theory-10.4.2-p10
  X: local-field-value@theory-10.4.3-p2
  s: local-spread-of-the-field@theory-10.4.3-p2
  ρ: local-correlation@theory-10.4.3-p2
  x: local-distance@theory-10.4.3-p2
  L: local-correlation-length@theory-10.4.3-p2
  l: local-line-length@theory-10.4.3-p10
  a: local-length-ratio@theory-10.4.3-p10
description: Compare a ground sample, a lidar profile and an optical depth, and learn how far the ground can differ when the columns agree.
---

# 10.4 Surface, profile and column representativeness

<a id="theory-10.4"></a>
<a id="theory-10.4-fig1"></a>
![Two columns of air side by side under one Sun, both with optical depth 0.20. On the left the haze lies in the lower half, around a person standing at the ground, where the dry mass is 21 micrograms per cubic meter. On the right the haze lies in the upper half, above the person, and the dry mass at the ground is 2.4 micrograms per cubic meter.](../../images/column-representativeness/toc.svg)

<a id="theory-10.4-p1"></a>
A sun photometer measures how much the particles in a whole column of air dim the sunlight. The result is the optical depth. Can two columns with equal optical depth have different concentrations at the ground? Yes. In our synthetic case both have an optical depth of 0.20. One has its haze near the ground, with 21.3 µg m⁻³ of dry particles in the air you breathe. The other has the same haze higher up and 2.4 µg m⁻³ at the ground, nine times less. **The column fixes a sum and leaves its order open. A profile fixes the order only as far down as it can be trusted.**

## Knowledge graph

<a id="theory-10.4-fig2"></a>
<img src="../../images/column-representativeness/graph.svg" width="400" alt="Concept map in three regions, read from top to bottom. In Section 10.4.1, one field of extinction is sampled at a point by a surface sample, summed over all heights by a column and averaged in bins aloft by a lidar profile. The column forgets the order: A, with haze below, and B, with haze aloft, both sum to 0.20. That leaves the dry mass at the ground open, 21 or 2.4 micrograms per cubic meter. Dry mass is extinction at the ground divided by extinction per dry mass times humidity growth. In Section 10.4.2, the profile gives the order down to 0.5 km. For column C, 0.20 minus 0.15 leaves a hidden part of 0.050 ± 0.018, a mean of 0.10 per kilometer where the true ground value is 0.18. In Section 10.4.3, this mean is compared with a surface sample at the same place, time window and humidity. The outcome depends on the mean minus the ground sample, in units of its error. Below 1, as in A with 0.0, they are consistent, which is no proof. From 1 to 2, as in C with a sampler 10 km away and 1.6, it is a hint to repeat. Above 2, as in C with 2.2, find the cause. There it is a thin haze." />

<a id="theory-10.4-p2"></a>
Start at the top. One field of particles is averaged in three ways: at a point, over a whole column, and in bins of height by a lidar, which times the echo of a laser pulse. The column adds up extinction, the dimming of light by particles, and forgets the order. In the middle region the lidar gives the order back, but only above its lowest trusted height. Column minus profile tells how much is hidden below, as a mean. At the bottom this result meets a surface sample. The comparison is fair only at the same place, time and humidity, and it is judged by the size of the difference in units of its error. One error means one standard deviation here, and so does every ± on this page. A, B and C are three made-up columns that you will meet in a moment.

<a id="theory-10.4.1"></a>
## 10.4.1 Point and path averages

<a id="theory-10.4.1-p1"></a>
We follow one quantity through this section. The extinction $\sigma$ is the share of a light beam that particles remove per length of path, for a path so short that the share stays small. We give it in km⁻¹, for green light at 550 nm. (In some sections $\sigma$ is a standard deviation. Here it is always extinction.) It varies with place, height and time, and each instrument averages it in its own way.

| Measurement | What it averages | What stays open |
| --- | --- | --- |
| Surface sample | One point, over the sampling time | The air above and beside it |
| Lidar bin | One stretch of height, over the averaging time | Where inside the bin the particles are |
| Sun photometer | The path to the Sun, reported as a vertical sum | The order of the layers |
| Satellite pixel | The column, over an area, worked out from reflected sunlight | The order, and the place inside the pixel |

<a id="theory-10.4.1-p2"></a>
Our case is synthetic. All three columns are chosen, and all three hold their particles below 2 km. A and B swap the same two layers. C has the ground air of A in a haze only 250 m deep, and we need it in the second part.

| Height (km) | A, haze below (km⁻¹) | B, haze aloft (km⁻¹) | C, shallow haze (km⁻¹) |
| --- | ---: | ---: | ---: |
| 1 to 2 | 0.02 | 0.18 | 0.14 |
| 0.25 to 1 | 0.18 | 0.02 | 0.02 |
| 0 to 0.25 | 0.18 | 0.02 | 0.18 |

### Equal sums, different ground

<a id="theory-10.4.1-p3"></a>
The [optical depth](../optics/population-extinction.md#theory-8.3.3-eq1) $\tau$ is extinction added up over height. It has no unit. Number the layers with $k$, and let layer $k$ have the extinction $\sigma_k$ and the thickness $\Delta z_k$, where $z$ is height. For A and B, with their two layers of 1 km,

<a id="theory-10.4.1-eq1"></a>
[Equation 10.4.1.1](#theory-10.4.1-eq1)

$$
\begin{aligned}
\tau&=\sum_k\sigma_k\,\Delta z_k\\
&=0.18\times1+0.02\times1\\
&=0.02\times1+0.18\times1=0.20 .
\end{aligned}
$$

<a id="theory-10.4.1-p4"></a>
C gives 0.18 × 0.25 + 0.02 × 0.75 + 0.14 × 1 = 0.20 as well. Swap the terms of a sum and nothing changes, so a [sun photometer](sun-photometers.md#theory-10.26.1) reads the same under all three. The air at the ground differs ninefold in extinction between A and B. More precise photometry will not help, because the two columns are truly equal in what it measures. From space, [light absorbed by oxygen](../optics/radiative-transfer.md#theory-8.5.3-p11) can in principle hint at the height of the haze. For a smoke plume, ask [how much of the smoke reaches the mixed air below](../dynamics/plume-rise.md#theory-13.2.2-p27).

<a id="theory-10.4.1-fig1"></a>
<img src="../../images/column-representativeness/columns.svg" width="430" alt="Extinction against height for three synthetic columns, each with optical depth 0.20. In A it is 0.18 per kilometer below 1 km and 0.02 above. In B the order is reversed. In C it is 0.18 in the lowest 250 m, 0.02 up to 1 km and 0.14 above. Dry mass at the ground is 21.3, 2.4 and 21.3 micrograms per cubic meter. Below 0.5 km, shaded, the lidar is not trusted. A constant fill in C continues 0.02 down to the ground and misses the haze." />

[Figure 10.4.1.1](#theory-10.4.1-fig1) · The three synthetic columns. Colored areas are equal, because each is an optical depth $\tau$ of 0.20. The last line of each heading is the dry mass at the ground. Gray marks the lowest 0.5 km, where Section 10.4.2 does not trust the lidar. The dashed line in C is what you get by carrying the lowest trusted value down to the ground.

### From extinction to dry mass

<a id="theory-10.4.1-p5"></a>
A filter at the ground reports dry particle mass per volume of air. Call it $c$, in µg m⁻³. Two factors connect it to extinction. The extinction per dry mass $\alpha$, in m² g⁻¹, is the extinction of the dry particles divided by their mass in the same volume of air. The growth $f$ is extinction at the humidity of the air divided by extinction when dry. Let $\sigma_{\mathrm{sfc}}$ be the extinction at the ground, or surface. Then

<a id="theory-10.4.1-eq2"></a>
[Equation 10.4.1.2](#theory-10.4.1-eq2)

$$
c=\frac{\sigma_{\mathrm{sfc}}}{\alpha\,f}.
$$

<a id="theory-10.4.1-p6"></a>
We take the fine particles of [Section 10.23](nephelometers.md#theory-10.23.1-fig1): ammonium sulfate with a median diameter of 0.20 µm by number, when dry, and a geometric standard deviation of 1.6. With a density of 1.77 g cm⁻³, Mie theory, the calculation for light and a single sphere, gives $\alpha=4.20$ m² g⁻¹. At 74% relative humidity the particles have [taken up water](nephelometers.md#theory-10.23.2-p4), and $f=2.01$. Both numbers come from the program near the end. We assume that all three columns hold these particles, at 74% humidity at the ground.

<a id="theory-10.4.1-p7"></a>
Now the units. An extinction of 0.18 km⁻¹ is 180 per million meters (Mm⁻¹), and Mm⁻¹ divided by m² g⁻¹ gives µg m⁻³. The ground air of A and C holds 180/(4.20 × 2.01) = 21.3 µg m⁻³, and that of B holds 20/(4.20 × 2.01) = 2.4.

<a id="theory-10.4.1-p8"></a>
These particles absorb no light and stay dissolved. For particles that absorb, extinction and scattering grow by different factors. A salt crystal that has not yet dissolved does not grow at all.

### Humidity and particle size matter too

<a id="theory-10.4.1-p9"></a>
Order is one reason for different ground air at equal optical depth. The other two sit in $f$ and $\alpha$. Change one at a time, and keep $\tau$ at 0.20. The masses use unrounded factors.

| What differs | Compared | Ground mass (µg m⁻³) | Ratio |
| --- | --- | ---: | ---: |
| Order of the layers | A and B | 21.3 and 2.4 | 9.0 |
| Humidity at the ground, extinction kept at 0.18 km⁻¹ | 40% ($f=1.23$) and 85% ($f=3.03$) | 34.9 and 14.1 | 2.47 |
| Extinction per dry mass, growth kept at 2.01 | 1.97 and 4.20 m² g⁻¹ | 45.4 and 21.3 | 2.13 |

<a id="theory-10.4.1-p10"></a>
The value of 1.97 belongs to smaller particles, with a median of 0.10 µm. They take up water in the same proportion, but their extinction rises more steeply with size, so $f=2.40$ at 74%. That brings the ratio in the last row down from 2.13 to 1.78, so do not treat the two factors as independent.

<a id="theory-10.4.1-p11"></a>
The ratios multiply, and they can work for or against each other. Put A at 40% humidity and B at 85%, and the ground masses differ by 9.0 × 2.47 = 22 times. Put A at 85% and B at 40%, and only 9.0/2.47 = 3.6 is left. Report the direction of each effect with its size. For a smoke layer with fixed extinction per unit mass, compare [two ways the average optical depth can fall](../dynamics/stratospheric-layers.md#theory-15.3.2-p7).

### A ratio that looks like a height

<a id="theory-10.4.1-p12"></a>
People often turn a column into a ground value by dividing by a height. The height that works is the equivalent height $h_{\mathrm{eq}}$, the depth that a uniform column would need to have the same optical depth with the ground’s extinction,

<a id="theory-10.4.1-eq3"></a>
[Equation 10.4.1.3](#theory-10.4.1-eq3)

$$
h_{\mathrm{eq}}=\frac{\tau}{\sigma_{\mathrm{sfc}}},\qquad c=\frac{\tau}{h_{\mathrm{eq}}\,\alpha\,f}.
$$

<a id="theory-10.4.1-p13"></a>
In A it is 0.20/0.18 = 1.11 km. In B it is 0.20/0.02 = 10 km, although no particle lies above 2 km. So $h_{\mathrm{eq}}$ is a ratio and says nothing about where a layer ends. You need the ground value to calculate it, and the ground value was the question.

<a id="theory-10.4.1-p14"></a>
Even a well-mixed layer is not a safe case. Fill 1 km evenly with our dry particles and let the humidity rise linearly from 45% at the ground to 85% at the top. The growth is 1.28 at the ground and averages 1.79 over the layer. The equivalent height is then 1 km × 1.79/1.28 = 1.40 km. If you divided $\tau$ by the true depth of 1 km, you would put the ground mass 40% too high.

### What field measurements show

<a id="theory-10.4.1-p15"></a>
In July 2011 an aircraft flew profiles over ground sites near Baltimore and Washington [[1]](#crumeyrolle "Crumeyrolle et al. (2014) · p. 2141, Sects. 2–3 · 14 flights and 247 profiles in July 2011 over six sites, hourly PM₂.₅ at three."). The authors added up the measured extinction to an optical depth and compared it with PM₂.₅ at the ground, the mass of particles smaller than 2.5 µm. For profiles whose air was well mixed, stirred evenly up to one height, the fitted slope was 74 µg m⁻³ per unit of optical depth, and the fit explained 82% of the variance ($R^2=0.82$). With an aerosol layer aloft the slope was 46.3 and $R^2$ was 0.51 [[1]](#crumeyrolle "Crumeyrolle et al. (2014) · p. 2147, Fig. 6 · Slope 74 with R² 0.82 for well-mixed cases, slope 46.3 with R² 0.51 with a layer aloft. Few points, three sites pooled.").

<a id="theory-10.4.1-p16"></a>
Suppose you used the well-mixed line under a layer aloft. Your PM₂.₅ would be too high, by a factor of about 1.2 at an optical depth of 0.20 and about 1.3 at 0.35, where the well-mixed data end. Near 0.1 the lines cross, and below that the error reverses. (We read these factors from the drawn lines. The paper’s text gives 1.6, the ratio of the slopes, and calls it an underestimate. Its abstract speaks of an overestimate by a factor of 5 that the paper does not derive, so we do not use it.) This is one month in one region [[1]](#crumeyrolle "Crumeyrolle et al. (2014) · p. 2147, Fig. 6 · Factors read by us from the two drawn lines. The printed intercepts do not match the lines.").

<a id="theory-10.4.1-p17"></a>
A second study pooled 193 flights over many cities and compared an airborne lidar with ground monitors within 10 km and 15 minutes [[2]](#ferrare "Ferrare et al. (2025) · pp. 7740–7741 · 193 flights from 2010 to 2024, matched within 10 km and 15 min, 2382 matches."). Dividing the optical depth by the height of the mixed layer did not improve the match much, because in some places much of the haze lay above that layer [[2]](#ferrare "Ferrare et al. (2025) · p. 7740 · Scaling by mixed-layer height did not significantly improve the overall correlation."). Fitted models then predicted PM₂.₅ for data left out of the fit. The correlation $R$ between predicted and measured values was 0.37 from optical depth alone. With the height of the mixed layer as a second input it was 0.58. From the light scattered back by roughly the lowest 200 m of air it was 0.75 [[2]](#ferrare "Ferrare et al. (2025) · p. 7744, Fig. 4a–c, and pp. 7740 and 7743 for the 200 m · Correlations on the withheld fifth. Panel c is backscatter alone by its label and Table 2, although the printed caption lists more inputs.").

<a id="theory-10.4.1-p18"></a>
The data left out were a random fifth of the matches, from the same campaigns as the rest [[2]](#ferrare "Ferrare et al. (2025) · pp. 7740–7741 · About 80% of the matched sets chosen at random for training, the remaining sets used for testing."). They were not new cities. [Section 10.35](sensor-calibration.md#theory-10.35.2-eq4) shows why such a split can flatter a fit, so do not expect the same correlations in a city the models have never seen.

<a id="theory-10.4.2"></a>
## 10.4.2 Vertical resolution and blind zones

<a id="theory-10.4.2-p1"></a>
How much of the order can a lidar give back? It would tell A from B at once, because it puts the haze at its height. What can it still hide? Two things: detail finer than its averaging length, and the air below its lowest trusted height. Looking down from orbit, we face a different limit when [a cloud hides the lower haze](spaceborne-lidar.md#theory-10.32.2-p49).

<a id="theory-10.4.2-p2"></a>
Take averaging first. Suppose a bin of 500 m could reach down to the ground in column C. It would report the mean of 0.18 and 0.02, which is 0.10 km⁻¹. The optical depth of the bin, 0.05, is exact, and the haze at the ground looks 1.8 times weaker than it is.

<a id="theory-10.4.2-p3"></a>
In clean air a layer of thickness $d$ inside a longer bin of length $\Delta$ shows only the share $d/\Delta$ of its extinction, and less if a bin edge cuts through it. [Section 10.28](raman-hsrl-lidar.md#theory-10.28.2-p10) shows a similar loss for a lidar that fits a slope over 60 to 600 m. There the peak keeps more than $d/\Delta$, because a fitted slope gives most weight to the middle of its window. For the same question about resolution in size, see [how one retrieved bin averages its neighbors](../climate/inverse-problems.md#theory-9.7.2-p12).

### The lowest air is the hardest to see

<a id="theory-10.4.2-p4"></a>
Close to a lidar, the laser beam and the view of the receiver [do not fully overlap](elastic-lidar.md#theory-10.27.1-p14). One handbook gives full overlap from about 575 m up for the wide receiver of its lidar and from about 6 km for the narrow one [[3]](#hsrl "Bambha et al. (2025) · p. 2, Table 1 · Overlap from about 575 m for the wide receiver (700 µrad) and about 6 km for the narrow one (100 µrad)."). A correction can reach lower, at the price of its own error. Looking down from an aircraft has limits too. In the study of many cities the lowest extinction generally lay 200 to 350 m above the ground [[2]](#ferrare "Ferrare et al. (2025) · p. 7744 · Lowest extinction generally 200–350 m above the surface.").

<a id="theory-10.4.2-p5"></a>
In our case we trust the lidar from $z_b=0.5$ km upward. The subscript $b$ marks the blind zone below that height. Let $\tau_{\mathrm{above}}$ be the lidar’s extinction added up from $z_b$ to the top. The photometer saw the whole column, so the difference lies in the blind zone if both saw the same air. Dividing it by the depth gives the mean extinction there,

<a id="theory-10.4.2-eq1"></a>
[Equation 10.4.2.1](#theory-10.4.2-eq1)

$$
\tau_b=\tau-\tau_{\mathrm{above}},\qquad \overline{\sigma}_b=\frac{\tau_b}{z_b}.
$$

<a id="theory-10.4.2-p6"></a>
In C the lidar finds 0.5 × 0.02 + 1 × 0.14 = 0.15. The blind zone holds 0.20 − 0.15 = 0.05, a mean of 0.10 km⁻¹. The truth at the ground is 0.18. **The difference gives the mean of the blind zone. It equals the ground value only if that zone is uniform.** It also needs the same place, time and wavelength, and no particles above the lidar’s top. An unseen optical depth of 0.01 up there would add 0.02 km⁻¹ to the mean.

### How uncertain is the difference?

<a id="theory-10.4.2-p7"></a>
The photometer has an error, with a standard deviation written sd. We use 0.01, a value given for [field instruments](sun-photometers.md#theory-10.26.1-p10). The lidar has a scale error that multiplies the whole profile by the same factor. Let $g$ be its relative standard deviation. We choose 10%. If the two are independent,

<a id="theory-10.4.2-eq2"></a>
[Equation 10.4.2.2](#theory-10.4.2-eq2)

$$
\mathrm{sd}(\tau_b)=\sqrt{\mathrm{sd}(\tau)^2+\left(g\,\tau_{\mathrm{above}}\right)^2}.
$$

<a id="theory-10.4.2-p8"></a>
For C this is √(0.010² + 0.015²) = 0.018. Divide by 0.5 km for the error of the mean. The last column is the truth, which the lidar cannot see. Random noise in the bins is left out here and in the program.

| Column | $\tau_{\mathrm{above}}$ | $\tau_b$ ± sd | Mean of the blind zone ± sd (km⁻¹) | True extinction at the ground (km⁻¹) |
| --- | ---: | ---: | ---: | ---: |
| A | 0.11 | 0.090 ± 0.015 | 0.18 ± 0.03 | 0.18 |
| B | 0.19 | 0.010 ± 0.021 | 0.02 ± 0.04 | 0.02 |
| C | 0.15 | 0.050 ± 0.018 | 0.10 ± 0.04 | 0.18 |

<a id="theory-10.4.2-p9"></a>
Would a lower trusted height help? Lower $z_b$ to 0.25 km in C. The mean becomes 0.045/0.25 = 0.18 km⁻¹, the truth, because the haze now fills the whole blind zone. The error doubles to ±0.07, since nearly the same ±0.018 is divided by half the depth. Raise $z_b$ to 1 km and you get 0.06 ± 0.02, more precise and further from the truth. **A shallow blind zone gives a noisier mean of the right air.**

<details class="theory-proof">
<summary>Show full derivation · Why the scale error does not average out</summary>

<a id="theory-10.4.2-p10"></a>
Write $\delta$ for a small error. Let the lidar have bins of equal length $\Delta z$, numbered $m$, each with its own random error $\delta\sigma_m$. All bins share one scale error $\varepsilon$, whose standard deviation is $g$. Subtract the true values, then add the variances of the independent parts.

<a id="theory-10.4.2-eq3" tabindex="-1"></a>
[Equation 10.4.2.3](#theory-10.4.2-eq3) · Shared errors add before squaring

$$
\begin{aligned}
\delta\tau_b&=\delta\tau-\sum_m\left(\varepsilon\,\sigma_m+\delta\sigma_m\right)\Delta z\\
&=\delta\tau-\varepsilon\,\tau_{\mathrm{above}}-\Delta z\sum_m\delta\sigma_m,\\
\mathrm{var}(\tau_b)&=\mathrm{var}(\tau)+g^2\tau_{\mathrm{above}}^2\\
&\quad+\Delta z^2\sum_m\mathrm{var}(\delta\sigma_m).
\end{aligned}
$$

<a id="theory-10.4.2-p11"></a>
Take 30 bins of 50 m with a random error of 0.01 km⁻¹ each. The last term is then $(0.05\times0.01)^2\times30$, and its square root is 0.0027. That raises the error for B from 0.021 to 0.022 and leaves the others unchanged. Now leave the noise out again. If you wrongly gave every bin its own scale error of 10%, the error for C would come out as 0.010 instead of 0.018.

</details>

<a id="theory-10.4.2-p12"></a>
In B the hidden part is smaller than its own error. That is still a result: it is an upper limit. The error of its mean is 0.043 km⁻¹ before rounding. Two errors above the value is 0.02 + 2 × 0.043 = 0.11 km⁻¹, so B is unlikely to hide a blind zone filled evenly with A’s 0.18. A thin haze could still be there.

<a id="theory-10.4.2-p13"></a>
The value can even come out negative. Suppose many teams measured B, each with its own calibrations and with normally distributed errors. About a third of them would find less than nothing in the blind zone. Keep negative values when you average. Setting them to zero would raise the mean of all teams by almost half. A single team gains little by measuring longer, since both of its calibration errors stay the same.

### Three ways to fill the blind zone

<a id="theory-10.4.2-p14"></a>
Many profiles are drawn down to the ground anyway. Something then has to fill the lowest part. Try the three usual ways on C, without measurement errors.

| Fill below 0.5 km | Ground extinction (km⁻¹) | Ground mass (µg m⁻³) | Whole column |
| --- | ---: | ---: | ---: |
| Zero | 0 | 0 | 0.15 |
| Constant, from the lowest trusted bin | 0.02 | 2.4 | 0.16 |
| Difference spread evenly | 0.10 | 11.9 | 0.20, by construction |
| Truth | 0.18 | 21.3 | 0.20 |

<a id="theory-10.4.2-p15"></a>
None finds the truth. The constant fill makes C look like B at the ground. Its one warning is the column, 0.16 instead of 0.20. By [Equation 10.4.2.2](#theory-10.4.2-eq2), with the lidar’s 10% now acting on 0.16, that gap is 0.040 ± 0.019, or 2.1 errors. That is just enough to look for a cause, and easy to overlook.

<a id="theory-10.4.2-p16"></a>
The warning disappears if the photometer has already been used. An ordinary lidar needs a [lidar ratio](elastic-lidar.md#theory-10.27.2-p1), extinction over backscatter in steradians (sr), and it is often [chosen so that the column matches a photometer](elastic-lidar.md#theory-10.27.2-p22). We calculated the noise-free return of C with a true ratio of 50 sr, in nearly the air of [Section 10.27](elastic-lidar.md#theory-10.27.2-p1), which derives the same inversion. (At 532 nm its molecules send back 0.00158 km⁻¹ sr⁻¹ at the ground, falling by a factor of e every 9.9 km.) Then we worked back from that return to extinction, from clean air at 4 km down to 0.5 km, with a constant fill below, and adjusted the ratio until the column was 0.20.

<a id="theory-10.4.2-p17"></a>
The match came at about 70 sr, a value that would pass for [smoke](elastic-lidar.md#theory-10.27.2-p3). The columns now agree perfectly, and the ground extinction reads about 0.02 km⁻¹ where the truth is 0.18. **Agreement with an instrument that was used for tuning is no test.** Use a profile that never saw the photometer, such as one from a [Raman or high-spectral-resolution lidar](raman-hsrl-lidar.md#theory-10.28.1-p27), which gets extinction without a lidar ratio.

<a id="theory-10.4.2-p18"></a>
A constant fill can be reasonable. The aircraft near Baltimore measured nothing below about 300 m, and the authors filled that part with a constant. It was typically less than 16% of the optical depth [[1]](#crumeyrolle "Crumeyrolle et al. (2014) · p. 2143 · Constant extinction from the lowest aircraft level to the surface, typically less than 16% of the optical depth."). Ozone supported the choice: its values at the lowest flight level and at the ground agreed closely [[1]](#crumeyrolle "Crumeyrolle et al. (2014) · p. 2143, Fig. 2 · Ozone at the lowest aircraft level against the ground, correlation coefficient 0.98 and slope 1.01."). These were summer days with a well-mixed lower layer. But ozone is not the particles. A sun photometer read about 1.23 times the filled aircraft column [[1]](#crumeyrolle "Crumeyrolle et al. (2014) · p. 2143, Fig. 3 · Slope of nearly 1.23 against AERONET, R² 0.96, 114 profiles within one hour."). That is a real column minus profile, and the authors list too little haze below the lowest level as only one of several possible causes. Others are aerosol above the flight, clouds in the photometer’s view, changes in time and a bias in the photometer. The gap alone cannot tell which.

### One more fact finds the ground value

<a id="theory-10.4.2-p19"></a>
Suppose a second instrument, for example a [ceilometer with full overlap near 70 m](elastic-lidar.md#theory-10.27.1-p15), sees the top of the haze at 250 m. Assume two uniform layers, with the lidar’s lowest value of 0.02 above the haze. Of the hidden 0.05, the lidar’s 0.02 km⁻¹ over 0.5 km explains 0.01. The other 0.04 must then fit into 0.25 km. The ground extinction is 0.02 + 0.04/0.25 = 0.18 km⁻¹, the truth. With a depth of 200 m it would be 0.22, and with 300 m 0.15. The error at the ground is ±0.07 km⁻¹, as for a lidar trusted down to 250 m, and the haze depth adds its own. The thinner the haze, the higher the ground value can be. Column and profile alone set no upper limit.

<a id="theory-10.4.2-p20"></a>
Better still, measure the lowest air. A sampler at the ground gives its lower end, and [an aircraft or a tether](mobile-profiles.md#theory-10.33.2-p25) can fill in the part between.

<a id="theory-10.4.3"></a>
## 10.4.3 Collocation in space and time

<a id="theory-10.4.3-p1"></a>
So far all instruments looked at the same air. Usually they do not, and you have to collocate them, that is, bring them to the same place and time. The lidar stands 10 km from the filter, or the satellite passes overhead 30 minutes before the reading. How large a difference should you expect, even with perfect instruments? (A flux tower asks the same about [the ground upwind](turbulent-fluxes.md#theory-10.34.2-p26) that supplies its air.)

### Two places

<a id="theory-10.4.3-p2"></a>
Let $X$ be the quantity you compare, for example extinction at the ground. Its standard deviation over the region is $s$, the spread of the field. Two values $X_1$ and $X_2$ at places a distance $x$ apart have the correlation $\rho$, which is 1 for identical variations and 0 for unrelated ones. We choose an exponential loss of correlation with a correlation length $L=50$ km. The spread and the mean are the same everywhere. Then

<a id="theory-10.4.3-eq1"></a>
[Equation 10.4.3.1](#theory-10.4.3-eq1)

$$
\mathrm{sd}(X_1-X_2)=s\sqrt{2\,(1-\rho)},\qquad \rho=e^{-x/L}.
$$

<a id="theory-10.4.3-p3"></a>
At 10 km, $\rho=0.82$ and the difference has a standard deviation of 0.60 $s$. We choose a spread of 30% of the mean, so two perfect instruments 10 km apart differ by 18% of the mean. At 1 km it is 0.20 $s$, or 6%. To stay below 10% they must stand within 2.9 km. A correlation of 0.82 sounds good and still allows this much.

<a id="theory-10.4.3-p4"></a>
Real air can be kinder or harsher. A low-flying aircraft measured the optical depth above it along level tracks. At a distance of 10 km the correlation was 0.98 in Alaska, where the particles had come from far away. In Canada, near fresh smoke, it was 0.59 [[4]](#shinozuka "Shinozuka & Redemann (2011) · p. 8493, Table 1 · Autocorrelation of 499 nm optical depth at a lag of 10 km, 0.98 in the Alaska phase and 0.59 in the Canada phase."). There a station stayed above 0.8 only within 3 km [[4]](#shinozuka "Shinozuka & Redemann (2011) · p. 8493 · Correlation above 0.8 from a station within 3 km in air like that of the Canada phase."). These numbers are for the column. Do not carry them over to the ground.

### The wind turns minutes into kilometers

<a id="theory-10.4.3-p5"></a>
Assume that the pattern of haze drifts past unchanged with the wind. We choose 5 m s⁻¹. In 33 minutes, 10 km of air passes the station. A reading that is 33 minutes late then costs as much as a station 10 km away.

<a id="theory-10.4.3-p6"></a>
This also works in your favor. A satellite reports the mean over a pixel, a square 10 km wide here, at one instant. A station reads one point. Average the station over a window centered on the overpass, and it samples a line of air through the pixel. How long should the window be?

<a id="theory-10.4.3-fig1"></a>
<img src="../../images/column-representativeness/window.svg" width="430" alt="Standard deviation of station minus pixel, in units of the spread of the field, against the averaging window. For a station at the center of a 10 km pixel it falls from 0.22 for one instant to 0.10 near 43 minutes and rises again to 0.19 at 100 minutes. For a station at the crosswind edge it starts at 0.35 and stays above 0.27." />

[Figure 10.4.3.1](#theory-10.4.3-fig1) · Calculated mismatch between a station and the mean of a 10 km pixel. It is the standard deviation of their difference, divided by the spread $s$ of the field. The correlation length is 50 km and the wind 5 m s⁻¹, both chosen. Both report the same quantity, without instrument error. In the shaded range, 32 to 55 minutes, the solid curve lies within 10% of its minimum. The dashed station stands at the middle of a side that runs along the wind.

<a id="theory-10.4.3-p7"></a>
A single instant leaves 0.22 $s$. The best window, 43 minutes, leaves 0.10 $s$. With our spread of 30%, that is 6.6% and 2.9% of the mean. The minimum is flat, so start from **the time the wind needs to cross the pixel**. Here that is 33 minutes, and it leaves almost the same 0.10 $s$. A much longer window brings in air that was never in the pixel. After 200 minutes the mismatch is 0.34 $s$, worse than no averaging.

<a id="theory-10.4.3-p8"></a>
The mismatch never reaches zero, because the station samples one line and the pixel is a square. A station at the crosswind edge does worse. It starts at 0.35 $s$, and its best window, about an hour, leaves 0.27 $s$. No window repairs that position. An offset along the wind is easier to mend: shift the window by the time the wind needs to cover it. A station 5 km downwind of the center meets the center’s air 17 minutes after the overpass.

<a id="theory-10.4.3-p9"></a>
The curves have no short formula. The variance of a difference needs the average correlation of all pairs of points within the station’s line, within the square, and between the two. The program near the end adds them up with [Equation 10.4.3.1](#theory-10.4.3-eq1) for $\rho$ and combines them as in the first line of the box below.

<details class="theory-proof">
<summary>Show full derivation · A station against an average</summary>

<a id="theory-10.4.3-p10"></a>
Expand the variance of a difference of two averages: add the two variances and subtract twice the covariance. Each is $s^2$ times a mean correlation $\overline{\rho}$ over all pairs of points: within the first average (11), within the second (22) or between them (12). For two single points this gives [Equation 10.4.3.1](#theory-10.4.3-eq1). Next, compare one instant at a station with the mean along a straight line centered on it, such as a flight leg. Let the line have the length $\ell$, and let $a=\ell/L$.

<a id="theory-10.4.3-p11"></a>
Two points picked at random on the line are a distance $x$ apart. Short distances fit in more places than long ones, so $x$ has the probability density $2(\ell-x)/\ell^2$ between 0 and $\ell$. For the center, the distance to a random point runs evenly from 0 to $\ell/2$. Weight $e^{-x/L}$ with these and integrate, by parts for the first.

<a id="theory-10.4.3-eq2" tabindex="-1"></a>
[Equation 10.4.3.2](#theory-10.4.3-eq2) · Within, within, between

$$
\begin{aligned}
\mathrm{var}(\overline{X}_1-\overline{X}_2)&=s^2\left(\overline{\rho}_{11}+\overline{\rho}_{22}-2\,\overline{\rho}_{12}\right),\\
\overline{\rho}_{\mathrm{line}}&=\frac{2}{\ell^2}\int_0^{\ell}(\ell-x)\,e^{-x/L}\,dx\\
&=\frac{2\,(a-1+e^{-a})}{a^2},\\
\overline{\rho}_{\mathrm{center,line}}&=\frac{2}{\ell}\int_0^{\ell/2}e^{-x/L}\,dx\\
&=\frac{2\,(1-e^{-a/2})}{a},\\
\mathrm{var}(X-\overline{X}_{\mathrm{line}})&=s^2\left(1+\overline{\rho}_{\mathrm{line}}-2\,\overline{\rho}_{\mathrm{center,line}}\right).
\end{aligned}
$$

<a id="theory-10.4.3-p12"></a>
A very short line is a point. Both averages then go to 1 and the variance to 0, as it should. For a line of 10 km, $a=0.2$. The mean correlations are 0.9365 and 0.9516, and the variance is 0.0333 $s^2$. The station differs from the leg by 0.18 $s$. From a square pixel of the same width it differs by more, 0.22 $s$, because the square also holds air to both sides of the line.

</details>

### Ground against column, finished

<a id="theory-10.4.3-p13"></a>
Now both parts meet. A sampler at the ground gives the extinction there, after conversion to the humidity of the air. We compare it with the mean of the blind zone and divide the difference by its error. Take the sampler and its conversion as perfect. In the last row it stands 10 km away and happens to read 0.18 too, but that reading carries a mismatch of 18% of the regional mean. We set that mean to 0.18 km⁻¹, so the mismatch is 0.033 km⁻¹, and the combined error is √(0.036² + 0.033²) = 0.049. (These rows use the errors before rounding. The truth was put in, so A and B differ by exactly nothing. Real readings would scatter.)

| Case | Ground sample (km⁻¹) | Mean of the blind zone ± error of the difference (km⁻¹) | Difference in units of that error | Outcome |
| --- | ---: | ---: | ---: | --- |
| A | 0.18 | 0.18 ± 0.03 | 0.0 | Consistent |
| B | 0.02 | 0.02 ± 0.04 | 0.0 | Consistent |
| C | 0.18 | 0.10 ± 0.04 | 2.2 | Find the cause |
| C, sampler 10 km away | 0.18 | 0.10 ± 0.05 | 1.6 | A hint, repeat |

<a id="theory-10.4.3-p14"></a>
We chose the limits: below 1 is consistent, above 2 asks for a cause. Consistent is no proof. In B any ground value up to 0.06 km⁻¹ would pass, three times the truth.

<a id="theory-10.4.3-p15"></a>
In C every instrument is right, and still they differ. The cause is the shape of the haze, a thin layer that the mean dilutes. If you assume the two layers of [Section 10.4.2](#theory-10.4.2-p19), the ground sample gives the depth of the haze. The optical depth of 0.04 left over there is the haze’s excess of 0.18 − 0.02 = 0.16 km⁻¹ times its depth, so the depth is 0.25 km. Ten kilometers of distance would have blurred this into a hint.

<a id="theory-10.4.3-p16"></a>
In real data you would not know that. A wrong conversion can imitate C perfectly. Fill the blind zone evenly with 0.10 km⁻¹ of the smaller particles of [Section 10.4.1](#theory-10.4.1-p10), and a filter finds 21 µg m⁻³. Convert that with our 4.20 and 2.01, and you get 0.18 km⁻¹ again, 2.2 errors too high, with no shallow haze at all. So give the conversion an error too. With 20% for $\alpha f$, C itself falls from 2.2 to 1.6 errors. **The size of a difference does not name its cause.** An instrument that sees the lowest air, such as a ceilometer, can show whether a thin haze is there.

### What can averaging repair?

<a id="theory-10.4.3-p17"></a>
It helps to separate four errors: random noise in the instruments, their calibration, mismatch in place and time, and layering, the unknown link between the ground and the column.

| What you add | Noise | Calibration | Mismatch | Layering |
| --- | --- | --- | --- | --- |
| More readings in the same window | Falls | Stays | Stays | Stays |
| A window of about one pixel crossing | Falls | Stays | Falls | Stays |
| More independent overpasses, then their mean | Falls | Stays | Random part falls | Random part falls, a steady offset stays |

<a id="theory-10.4.3-p18"></a>
For independent overpasses the random part falls with the square root of their number. Our 6.6% for single instants becomes 2.1% after ten. The ±0.018 of C’s hidden part does not shrink like that, because the same lidar and photometer carry their calibration errors into every overpass. A station that always stands in cleaner air than the rest of its pixel keeps that offset forever.

<a id="theory-10.4.3-p19"></a>
How much does layering weigh? [Figure 10.4.3.1](#theory-10.4.3-fig1) compares the same quantity at the station and in the pixel. Now compare the ground with the optical depth above it, each divided by its own spread. The aircraft data near Baltimore had $R^2$ of 0.82 in well-mixed air and 0.51 with a layer aloft, so their correlations were 0.91 and 0.71. [Equation 10.4.3.1](#theory-10.4.3-eq1) turns these into 0.43 and 0.76. Our best window left 0.10. Only a correlation above 0.995 would bring 0.43 that low.

<a id="theory-10.4.3-p20"></a>
The comparison is rough. Our 0.10 belongs to a chosen field, and those correlations also contain humidity, particle type and instrument error. Still, the gap is wide. **With links like these between ground and column, a good window is not enough. You need a profile as well, and it helps down to its lowest trusted height.**

### When the wind rule fails

<a id="theory-10.4.3-p21"></a>
The rule needs a pattern that keeps its shape. Take haze of constant amount in a layer that grows from 0.75 km to 1 km in one hour and to 1.25 km in the next, so its concentration falls as one over the depth. Compare with the overpass at the middle of those two hours. The mean of the hour before is 15% too high, and that of the hour after 11% too low. One hour centered on the overpass is within 1%. Center your window. If you must shift it for a station up- or downwind, a layer that grows this fast adds an error of the same kind.

<a id="theory-10.4.3-p22"></a>
Winds also differ with height. At 3 m s⁻¹ our pixel takes 56 minutes to cross, and at 12 m s⁻¹ it takes 14. No single window suits a column with both. The photometer adds a shift of its own, because it looks along a slant toward the Sun. With the Sun 60° from overhead, its beam is already 3.5 km to one side at a height of 2 km.

<a id="theory-10.4.3-p23"></a>
A model study asked how well one site represents a large square, using simulated hourly PM₂.₅ at the ground. Averaging over about 6 hours worked best for squares of 210 km, and 4 hours for 110 km. Its authors call the link between crossing time and best window “rather tenuous”, and seldom found it at the ground [[5]](#schutgens "Schutgens et al. (2017) · p. 9773, Fig. 22, and Table 5, p. 9775 · Averaging of 6 h for 210 km and 4 h for 110 km, and the weak link with transit time. Simulated fields without instrument error."). So use the crossing time as a first guess, and try half and twice the window. In our own field these leave 0.15 and 0.13 $s$ at the center, so expect some change. A small change shows only that the choice of window matters little. The station at the crosswind edge hardly changes at all, from 0.31 to 0.27 $s$, and still misses its pixel.

### Calculate the case yourself

<a id="theory-10.4.3-p24"></a>
The program computes the two factors for our particles, then the optical depth, ground mass and blind zone of each column, and the mismatch in units of $s$, first for two points and then for a station against a pixel. Particula supplies the water uptake, the Mie calculation and the optical depth. The rest is numpy. In the output, “hidden” is $\tau_b$ with its standard deviation, and “mean” is the mean extinction of the blind zone.

```python
import numpy as np
from particula import optics
from particula.optics.humidity import hydrate_index, subsaturated_growth

# Nephelometer fine mode, 1000 per cm³, median diameter 0.20 µm, spread 1.6.
steps = np.linspace(-5, 6, 400)
number = 1e9 * np.exp(-(steps**2) / 2) / np.exp(-(steps**2) / 2).sum()  # m⁻³
dry_radius = 0.10e-6 * 1.6**steps  # m
kappa, dry_index, water_index = 0.53, 1.53, 1.333  # water uptake, refraction
dry_mass = 1770 * np.sum(number * 4 / 3 * np.pi * dry_radius**3)  # kg m⁻³


def extinction_of(humidity):
    """Extinction in m⁻¹ at 550 nm after water uptake without curvature."""
    radius, water = subsaturated_growth(dry_radius, humidity, kappa, 0.0)
    index = hydrate_index(dry_index, water_index, water)
    efficiency = optics.get_mie_efficiencies(radius, 550e-9, index)
    areas = optics.get_cross_sections(efficiency, radius).extinction
    return np.sum(number * areas)


humidity = 0.74
per_mass, _ = optics.get_mass_specific_opacity(extinction_of(0.0), dry_mass)
growth = extinction_of(humidity) / extinction_of(0.0)
print(f"{per_mass / 1e3:.2f} m² g⁻¹ dry, growth of extinction {growth:.2f}")

thickness = np.array([0.25, 0.25, 0.50, 1.00]) * 1e3  # m, ground first
columns = {  # extinction in km⁻¹
    "A": [0.18, 0.18, 0.18, 0.02],
    "B": [0.02, 0.02, 0.02, 0.18],
    "C": [0.18, 0.02, 0.02, 0.14],
}
apart = np.sqrt(2 * (1 - np.exp(-10 / 50)))  # two points 10 km apart, units of s
for name, profile in columns.items():
    sigma = np.array(profile) / 1e3  # m⁻¹
    column = optics.get_column_optics(sigma, thickness)
    surface_mass = sigma[0] / (per_mass * growth) * 1e9  # µg m⁻³
    above = column.layer_optical_depth[2:].sum()  # the lidar starts at 500 m
    hidden = column.optical_depth - above
    error = np.hypot(0.01, 0.10 * above)  # photometer, lidar scale
    print(
        f"{name}: depth {column.optical_depth:.2f}, mass {surface_mass:.1f} µg m⁻³, "
        f"hidden {hidden:.3f} ± {error:.3f}, "
        f"mean {hidden / 0.5:.2f} ± {error / 0.5:.2f} km⁻¹"
    )
    ground = sigma[0] * 1e3  # km⁻¹, a perfect sample
    excess = abs(ground - hidden / 0.5)
    far = np.hypot(error / 0.5, 0.30 * apart * ground)  # adds the mismatch
    print(
        f"   ground sample differs by {excess / (error / 0.5):.1f} errors, "
        f"from 10 km away by {excess / far:.1f}"
    )


def alike(a, b):
    """Mean correlation of all pairs of points, for a 50 km correlation length."""
    return np.exp(-abs(a[:, None] - b) / 50).mean()


def mismatch(minutes, crosswind=0.0):
    """Station window against a 10 km pixel, wind 5 m/s, in units of s."""
    # Where the sampled air is at the overpass, in km: along the wind + 1j * across.
    station = np.linspace(-0.5, 0.5, 201) * minutes * 60 * 0.005 + 1j * crosswind
    cells = (np.arange(40) + 0.5) / 4 - 5
    pixel = (cells + 1j * cells[:, None]).ravel()
    within = alike(station, station) + alike(pixel, pixel)
    return np.sqrt(within - 2 * alike(station, pixel))


print(f"two points 10 km apart: {apart:.2f} s")
for minutes in (0, 33, 43, 60, 100):
    center, edge = mismatch(minutes), mismatch(minutes, crosswind=5)
    print(f"{minutes:3d} min: center {center:.2f} s, edge {edge:.2f} s")
```

```text
4.20 m² g⁻¹ dry, growth of extinction 2.01
A: depth 0.20, mass 21.3 µg m⁻³, hidden 0.090 ± 0.015, mean 0.18 ± 0.03 km⁻¹
   ground sample differs by 0.0 errors, from 10 km away by 0.0
B: depth 0.20, mass 2.4 µg m⁻³, hidden 0.010 ± 0.021, mean 0.02 ± 0.04 km⁻¹
   ground sample differs by 0.0 errors, from 10 km away by 0.0
C: depth 0.20, mass 21.3 µg m⁻³, hidden 0.050 ± 0.018, mean 0.10 ± 0.04 km⁻¹
   ground sample differs by 2.2 errors, from 10 km away by 1.6
two points 10 km apart: 0.60 s
  0 min: center 0.22 s, edge 0.35 s
 33 min: center 0.10 s, edge 0.28 s
 43 min: center 0.10 s, edge 0.28 s
 60 min: center 0.11 s, edge 0.27 s
100 min: center 0.19 s, edge 0.29 s
```

<a id="theory-10.4.3-p25"></a>
Set `humidity` to 0.85 and predict the first seven lines before you run it. For the smaller particles, use `0.05e-6` in `dry_radius`. The growth rises to 3.03, and the ground masses fall to 14.1, 1.6 and 14.1 µg m⁻³. The optical depths, hidden parts and errors stay the same, because we kept the extinction. More of it is now water. The ratio of A to B is still nine, since both columns changed alike.

### Work in this order

1. **State** which quantity you compare, over what area and time, and how large a difference would matter to you.
2. **Place** the station near the middle of the pixel and away from local sources. Set up the lidar beside it. Find the lowest height at which you trust its profile, and check which instruments helped to calibrate it.
3. **Record** surface extinction or dry mass, humidity, wind, profile and optical depth on one clock. Keep the short readings, so you can choose the window later.
4. **Convert** all optical data to one wavelength and leave out times with cloud in the path.
5. **Average** over a window centered on the overpass, first as long as the wind needs to cross the pixel. If the station lies upwind of the center, center the window earlier, and if downwind, later, by the time the wind needs for that distance. Repeat with half and twice that window, and report how much the result changes. This tests the window, not the position of the station.
6. **Subtract** the profile above the lowest trusted height from the column. A photometer beside the lidar can share its window. A satellite gives one instant over an area, so there the mismatch between lidar and pixel also goes into the error. Give the difference with its error, and keep negative values.
7. **Name** your fill of the blind zone, and compare the mean extinction there with the value at the ground. First bring the ground value to extinction at the humidity of the air. Multiply a dry mass by $\alpha$ and $f$. Multiply an optical reading by $f$ of the air over $f$ of the sample, because a dried sample at 40% humidity can still hold water ($f=1.23$ in our case). Divide the difference by its full error, with mismatch and conversion included. If the ground is higher, a shallow haze is one possible cause. A wrong $\alpha$ or $f$, a local source or a calibration error can look the same. Look at the lowest air with another instrument before you choose.
8. **Repeat** for many independent overpasses. Report the mean difference and its scatter beside your estimates of noise and mismatch. What they cannot explain points to layering, humidity, particle type, station position or calibration.

### What did you observe?

| What you observed | What it establishes | What is still open |
| --- | --- | --- |
| Two columns with equal optical depth | Their extinction adds up to the same sum, within the errors | Order, humidity, particle type, and so the ground mass |
| Column minus profile above two errors | The column holds more extinction than the trusted profile | It may lie below the trusted height or above the lidar’s top. Place, time or wavelength may differ, or a calibration error is larger than assumed |
| Column minus profile between one and two errors | A hint | Whether it repeats, with the calibrations checked |
| Column minus profile between minus one and plus one error | An upper limit: the hidden part is probably below its value plus two errors | A thin haze at the ground may still hide below that limit |
| Column minus profile more than two errors below zero | The profile adds up to more than the column, so an assumption fails | Calibration, cloud, wavelength, place or time |
| A filled profile that adds up to the column | The two sums agree | The ground value. If the photometer helped to tune the profile, nothing was tested |
| Station and pixel agree at one overpass | The difference was small that time | Other days. Two errors may have canceled |
| Ground sample and blind-zone mean within one error | No difference found at this precision | A haze too weak or too thin for this error, or errors that cancel |
| Ground sample and blind-zone mean differ by more than two errors | Probably at least one assumption between them fails, or an error is larger than stated | Layering, humidity, particle type, station position, calibration, or a window that did not match after all |

### Check your understanding

1. Dust with an extinction of 0.10 km⁻¹ arrives above column A, between 2 and 3 km. The ground air does not change. What is the optical depth now, and what ground extinction do you get with the old equivalent height of 1.11 km? What does the blind zone seem to hold if the lidar’s range ends at 2 km?
2. A layer with clean air above it is 0.5 km deep in the morning and has the extinction 0.36 km⁻¹. By afternoon it is 1.5 km deep. No particles are added or lost, and the humidity stays at 74%. How do the optical depth and the ground mass change? What does our lidar see in the morning?
3. The ground extinction is 0.18 km⁻¹ at 95% humidity, where the program gives a growth of 7.50. What is the dry mass, and what would you report with the growth for 74%?

<details>
<summary>Show the answers</summary>

1. The optical depth is 0.30. Dividing by 1.11 km gives 0.27 km⁻¹, 50% above the true 0.18. If the lidar misses the dust, the blind zone seems to hold 0.09 + 0.10 = 0.19, a mean of 0.38 instead of 0.18 km⁻¹.
2. The optical depth stays at 0.18. The extinction falls to 0.12 km⁻¹, and the ground mass from 43 to 14 µg m⁻³. In the morning all the haze lies below 0.5 km, so our lidar sees clean air.
3. It is 180/(4.20 × 7.50) = 5.7 µg m⁻³. With 2.01 you would report 21.3, 3.7 times too much. At such humidity a small error in the humidity reading matters a great deal, so dry the sample.

</details>

### Can equal columns hide different ground air?

> Yes. In our synthetic case the ground mass differs ninefold at one optical depth, and humidity and particle type can add to that or offset it. A profile shows the order of the layers down to its lowest trusted height. Below it, column minus profile gives only a mean, and only if the profile was not tuned to that column. Start with a window of about one pixel crossing, and report how much half and twice that window change the result. Then measure the ground itself.

<a id="theory-10.4.3-p26"></a>
Know the limits of our numbers. The three columns, the exponential correlation, its 50 km, the wind of 5 m s⁻¹, the spread of 30%, the blind height of 0.5 km and the lidar’s scale error of 10% are all chosen. The ways in which a column can mislead do not depend on them. The sizes do, and so does the ranking of the errors. We found no published pair of columns that tests our swap directly, and no measured correlation length for mass at the ground.

<a id="theory-10.4.3-p27"></a>
We now have a surface value, a profile and a column, each with its own error. When do they together count as a test of your understanding, and when do they only repeat a shared assumption? [Independent tests of field closure](field-closure.md#theory-10.5-p1) takes up that question.

[Part IV opening and symbols](../parts/observations-remote-sensing/index.md) · [Index for Part IV](../parts/observations-remote-sensing/subject-index.md)

## Sources

<a id="crumeyrolle"></a>
[1] S. Crumeyrolle, G. Chen, L. Ziemba, A. Beyersdorf, L. Thornhill, E. Winstead, R. H. Moore, M. A. Shook, C. Hudgins and B. E. Anderson (2014). Factors that influence surface PM₂.₅ values inferred from satellite observations: perspective gained for the US Baltimore–Washington metropolitan area during DISCOVER-AQ. *Atmospheric Chemistry and Physics* 14, 2139–2153. [doi:10.5194/acp-14-2139-2014](https://doi.org/10.5194/acp-14-2139-2014). Pp. 2141, 2143 and 2147, Fig. 6. Return to [the two slopes](#theory-10.4.1-p15), [the spread between cases](#theory-10.4.1-p16) or [the filled part](#theory-10.4.2-p18).

<a id="ferrare"></a>
[2] R. Ferrare, J. Hair, T. Shingler, C. Hostetler and coauthors (2025). Particulate matter concentrations derived from airborne high spectral resolution lidar measurements using machine learning regression. *Atmospheric Measurement Techniques* 18, 7735–7766. [doi:10.5194/amt-18-7735-2025](https://doi.org/10.5194/amt-18-7735-2025). Pp. 7740–7741 and 7744, Fig. 4. Return to [the correlations](#theory-10.4.1-p17), [the random split](#theory-10.4.1-p18) or [the lowest extinction](#theory-10.4.2-p4).

<a id="hsrl"></a>
[3] R. Bambha and coauthors (2025). *High-Spectral-Resolution Lidar (HSRL) Instrument Handbook*. DOE/SC-ARM-TR-157. [PDF at ARM](https://www.arm.gov/publications/tech_reports/handbooks/hsrl_handbook.pdf). P. 2, Table 1. [Return to the overlap heights](#theory-10.4.2-p4).

<a id="shinozuka"></a>
[4] Y. Shinozuka and J. Redemann (2011). Horizontal variability of aerosol optical depth observed during the ARCTAS airborne experiment. *Atmospheric Chemistry and Physics* 11, 8489–8495. [doi:10.5194/acp-11-8489-2011](https://doi.org/10.5194/acp-11-8489-2011). P. 8493, Table 1. [Return to the measured correlations](#theory-10.4.3-p4).

<a id="schutgens"></a>
[5] N. Schutgens, S. Tsyro, E. Gryspeerdt, D. Goto, N. Weigum, M. Schulz and P. Stier (2017). On the spatio-temporal representativeness of observations. *Atmospheric Chemistry and Physics* 17, 9761–9780. [doi:10.5194/acp-17-9761-2017](https://doi.org/10.5194/acp-17-9761-2017). Pp. 9773 and 9775, Table 5. [Return to the averaging times](#theory-10.4.3-p23).

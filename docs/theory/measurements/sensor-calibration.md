---
theorySection: true
theorySymbols:
  c: local-mass-concentration@theory-10.35.1-p1
  A: local-first-site@theory-10.35.1-p1
  B: local-second-site@theory-10.35.1-p1
  X: local-reference-reading@theory-10.35.1-p3
  Y: local-sensor-reading@theory-10.35.1-p3
  m: local-fitted-slope@theory-10.35.1-p3
  b: local-fitted-intercept@theory-10.35.1-p3
  σ: local-standard-deviation@theory-10.35.1-p10
  E: local-correction-error@theory-10.35.1-p7
  ε: local-sensor-random-error@theory-10.35.1-p7
  λ: local-flattening-factor@theory-10.35.1-p10
  δ: local-reference-random-error@theory-10.35.1-p10
  n: local-number-of-hourly-values@theory-10.35.1-p13
  t: local-time@theory-10.35.1-p13
  j: local-hours-apart@theory-10.35.1-p14
  h: local-relative-humidity-fraction@theory-10.35.1-p16
  H: local-humidity-ratio@theory-10.35.1-p16
  κ: local-hygroscopicity-parameter@theory-10.35.1-p16
  G: local-volume-growth@theory-10.35.1-p16
  K: local-sensor-gain@theory-10.35.1-p19
  k: local-number-of-fitted-sites@theory-10.35.2-p17
  s: local-site-slope-deviation@theory-10.35.2-p17
  γ: local-gain-drift-rate@theory-10.35.2-p23
  L: local-error-limit@theory-10.35.2-p23
  φ: local-keep-probability@theory-10.35.2-p31
description: Fit a cheap optical sensor beside a reference, carry the correction to a wetter site, and learn which tests show whether it still holds and which only seem to.
---

# 10.35 Sensor networks and field calibration

<a id="theory-10.35"></a>
<a id="theory-10.35-fig1"></a>
![One sensor and one correction at two sites. In the drier air, where the correction was fitted, the corrected bar is as tall as the reference bar. The same correction is carried by an arrow to a site with wetter air and other particles, which hold more water. There the corrected bar is 1.9 times as tall as the reference bar.](../../images/sensor-calibration/toc.svg)

<a id="theory-10.35-p1"></a>
A low-cost optical sensor stands beside a reference monitor, an instrument trusted to give the dry mass of the particles. We fit a line to the paired readings and use it to correct the sensor, and on average the two now agree. Then we carry the sensor, with the same correction, to a wetter place where the particles attract more water. Does the calibration travel between sites? In our synthetic case it does not. At the new site the true dry mass is 10 µg m⁻³ on average, and the corrected readings average 19.2. Nothing in the sensor changed. The fit had corrected the average response to one site’s water and particles, and those stayed behind. The small error at home gave little warning. We try four forms of correction. At home the typical error of each, the root of the mean squared error, is about 1 µg m⁻³. At the new site it ranges from 3.5 to 11.3. **A good fit at home cannot tell you which correction will travel.** A test beside a reference at the new site can.

## Knowledge graph

<a id="theory-10.35-fig2"></a>
<img src="../../images/sensor-calibration/graph.svg" width="400" alt="Concept map in two regions, read from top to bottom. In the first, Section 10.35.1, a sensor that sees light scattered by wet particles stands beside a reference that gives dry mass. Their readings give a collocation fit with a slope and an intercept. The slope hides this site’s humidity, its particles and the sensor gain. Inverting the fit gives the correction, sensor minus intercept, divided by slope. In the second, Section 10.35.2, the correction is carried unchanged to a test record, a whole site or season left out of the fit, not random hours. Drift rescales the record and missing humid hours skew it. Comparing the record with its reference gives bias and scatter. The home site has bias 0 and scatter 1.2 micrograms per cubic meter. The wetter site with other particles has bias plus 9.2 and scatter 6.6. If both are within their limits the correction passed here. If one is above its limit, it failed here. If the result is unclear, test longer. After a failure, fit again there and ask why. A repeat collocation finds a changed slope, a dry particle standard finds the sensor gain, the ratio of an undried to a dried channel finds the joint effect of humidity and water uptake, and filtered air finds the intercept only." />

<a id="theory-10.35-p2"></a>
Start at the top. A sensor and a reference sample the same air side by side, which is called collocation. The slope of the fitted line hides three things that belonged to that place and that sensor: the humidity, the particles and the gain, which is how strongly the sensor answers to dry mass. Turn the line around and you have the correction. In the lower region it is carried unchanged to a record that no fit has seen. The sensor may drift and readings may go missing, and both affect that record. A reference there gives two numbers in µg m⁻³. The bias is the average of corrected minus true, and the scatter is the standard deviation of the same difference. You set a limit for each from what you need the data for. If the uncertainty reaches across a limit, keep testing. If the correction fails, fit again at the new site, and use the added checks at the bottom to find the cause.

<a id="theory-10.35.1"></a>
## 10.35.1 Collocation and environmental response

<a id="theory-10.35.1-p1"></a>
Our case is synthetic. The sensor shines light on undried particles and reports a mass from the light they scatter. What we want is the true dry mass per volume of air, $c$, in µg m⁻³. (Some sections use $c$ for a number of particles. Here it is a mass.) Site A is home, where we fit, and site B is where we go next. We give both the same dry mass, and the sensor is the same, so any difference comes from the air it meets.

| Chosen value | Site A | Site B |
| --- | ---: | ---: |
| Dry mass, mean ± hourly standard deviation (µg m⁻³) | 10 ± 5 | 10 ± 5 |
| Mean humidity ratio, defined below | 1 | 3 |
| Matching relative humidity in the sensor (%) | 50 | 75 |
| Nine hours in ten lie between, in % relative humidity | 35 and 63 | 61 and 83 |
| Hygroscopicity parameter κ, defined below | 0.3 | 0.5 |
| Sensor gain, defined below | 1 | 1 |
| Sensor intercept ± hourly random error (µg m⁻³) | 2 ± 1 | 2 ± 1 |

<a id="theory-10.35.1-p2"></a>
The mean of 10 is close to the 9 µg m⁻³ of a large set of sensors collocated across the United States [[1]](#barkjohn "Barkjohn et al. (2021) · abstract, p. 4617, and p. 4622 · Mean reference concentration of 9 µg m⁻³."). The humidity is the one inside the sensor. That study quotes humidity readings inside such sensors 9.7 to 24.3% below the air outside, because the electronics warm the air [[1]](#barkjohn "Barkjohn et al. (2021) · p. 4624, and p. 4631 on the electronics · Sensor humidity 9.7 to 24.3% drier and 2.7 to 5.3 °C warmer than ambient, quoted from other papers. The paper does not say whether the percentages are relative."). Humidity and dry mass vary independently here, an assumption we relax once, for missing records.

### Fit the line, then turn it around

<a id="theory-10.35.1-p3"></a>
Let $Y$ be the sensor reading and $X$ the reference reading of the same hour, both in µg m⁻³. For now the reference is exact, so $X=c$. Fit a straight line with slope $m$ and intercept $b$, with the sensor on the vertical axis. The corrected reading $\hat c$ then follows by turning the line around,

<a id="theory-10.35.1-eq1"></a>
[Equation 10.35.1.1](#theory-10.35.1-eq1)

$$
Y=m\,X+b,\qquad \hat c=\frac{Y-b}{m}.
$$

<a id="theory-10.35.1-p4"></a>
The U.S. Environmental Protection Agency (EPA) teaches this fit and this correction, and asks for a separate one for each sensor [[2]](#epa "U.S. EPA, collocation guide · PDF pp. 38–39 · Sensor equals slope times reference plus intercept, its inversion, and one fit per sensor."). It places the two within 10 m of each other [[2]](#epa "U.S. EPA, collocation guide · PDF p. 19 · Sensors within 10 meters of the reference, inlets at about the same height."). Our site A has $m=1.3$ and $b=2$. True air at 10 µg m⁻³ reads 15, and the correction returns (15 − 2)/1.3 = 10.

<a id="theory-10.35.1-p6"></a>
Least squares picks the line with the smallest mean squared residual, the vertical distance from a point to the line. Two of its properties matter below. The residuals average to zero on the fitted pairs, for good data or bad, so zero bias there is no evidence that the correction works. And the slope is the covariance of $X$ and $Y$ divided by the variance of $X$. The covariance, written cov, is the average product of the two departures from their means.

<details class="theory-proof">
<summary>Show full derivation · The least-squares line</summary>

<a id="theory-10.35.1-p5"></a>
Choose $m$ and $b$ to make the average of $(Y-mX-b)^2$ as small as possible. Overbars mark averages over the pairs, $\sigma$ is a standard deviation and its subscript names the quantity. Setting the derivative with respect to $b$ to zero gives the intercept. That line also makes the residuals average to zero. Put the intercept back and set the derivative with respect to $m$ to zero.

<a id="theory-10.35.1-eq2" tabindex="-1"></a>
[Equation 10.35.1.2](#theory-10.35.1-eq2) · Intercept, then slope

$$
\begin{aligned}
b&=\overline{Y}-m\,\overline{X},\\
0&=\overline{(X-\overline{X})\left[Y-\overline{Y}-m\,(X-\overline{X})\right]},\\
m&=\frac{\mathrm{cov}(X,Y)}{\sigma_X^2}.
\end{aligned}
$$

</details>

### A wrong slope is a bias too

<a id="theory-10.35.1-p7"></a>
Suppose the sensor really follows another line, with slope $m_{\mathrm{true}}$ and intercept $b_{\mathrm{true}}$, plus a random error $\varepsilon$. We still use $m$ and $b$. Call the error of the corrected reading $E$, corrected minus true. Put the true line into [Equation 10.35.1.1](#theory-10.35.1-eq1) and subtract $c$,

<a id="theory-10.35.1-eq3"></a>
[Equation 10.35.1.3](#theory-10.35.1-eq3)

$$
E=\hat c-c=\left(\frac{m_{\mathrm{true}}}{m}-1\right)c+\frac{b_{\mathrm{true}}-b}{m}+\frac{\varepsilon}{m}.
$$

<a id="theory-10.35.1-p8"></a>
The last term averages out. The other two do not. A wrong intercept adds the same error to every hour. A wrong slope adds an error that grows with the concentration. If the true slope is 1.9 and we use 1.3, air at 5, 10 and 20 µg m⁻³ comes out 2.3, 4.6 and 9.2 too high. In very clean air that error all but disappears, so a check in clean air will not find it. The EPA guide says that bias “is the intercept value” [[2]](#epa "U.S. EPA, collocation guide · PDF p. 42 · Bias defined as the intercept."). On this page, bias is the average error over a record, and a wrong slope contributes to it just as a wrong intercept does.

### A noisy reference flattens the slope

<a id="theory-10.35.1-p10"></a>
References have random errors too. Call that error $\delta$, so that $X=c+\delta$. It spreads the points sideways, and least squares answers with a line that is too flat. Let $\sigma$ be a standard deviation, with $\sigma_c$ for the true mass and $\sigma_\delta$ for the reference error. Then the fit to a long record finds only a share $\lambda$ of the true slope, the share of the variance of $X$ that belongs to the true mass,

<a id="theory-10.35.1-eq4"></a>
[Equation 10.35.1.4](#theory-10.35.1-eq4)

$$
m_{\mathrm{fit}}=\lambda\,m_{\mathrm{true}},\qquad \lambda=\frac{\sigma_c^2}{\sigma_c^2+\sigma_\delta^2}.
$$

<a id="theory-10.35.1-p11"></a>
Give the reference a random error of 2 µg m⁻³ in each hour. Then $\lambda=25/29=0.862$, and the slope drops from 1.30 to 1.12. The intercept rises to 3.79 to make up for it. The correction is still right at the mean of 10, but it returns 1.3 too little at 2 µg m⁻³ and 2.4 too much at 25. The average error is zero and hides both. Notice what sets the damage. It is the reference error compared with the *range of concentrations* you met, not the number of pairs.

<details class="theory-proof">
<summary>Show full derivation · Where the flattening comes from</summary>

<a id="theory-10.35.1-p12"></a>
Let $\delta$ average to zero and be independent of $c$ and $\varepsilon$. It adds to the variance of $X$ but not to the covariance with $Y=m_{\mathrm{true}}\,c+b_{\mathrm{true}}+\varepsilon$. Use [Equation 10.35.1.2](#theory-10.35.1-eq2), then turn the flattened line around for air at $c$ with no random error.

<a id="theory-10.35.1-eq5" tabindex="-1"></a>
[Equation 10.35.1.5](#theory-10.35.1-eq5) · Slope, intercept and error

$$
\begin{aligned}
\mathrm{cov}(X,Y)&=m_{\mathrm{true}}\,\sigma_c^2,\qquad \sigma_X^2=\sigma_c^2+\sigma_\delta^2,\\
m_{\mathrm{fit}}&=\frac{m_{\mathrm{true}}\,\sigma_c^2}{\sigma_c^2+\sigma_\delta^2}=\lambda\,m_{\mathrm{true}},\\
b_{\mathrm{fit}}&=b_{\mathrm{true}}+(1-\lambda)\,m_{\mathrm{true}}\,\overline{c},\\
\hat c-c&=\left(\frac1\lambda-1\right)\left(c-\overline{c}\right).
\end{aligned}
$$

</details>

<a id="theory-10.35.1-p13"></a>
Averaging repairs this if the error forgets faster than the air changes. Let $n$ hourly values go into each average. The reference errors of different hours are independent, so their variance falls as $1/n$. The true mass keeps most of its variance, because one hour resembles the next. We let that resemblance fade by a factor $e$ in $t_e=24$ h, the memory of the air.

| Average | Variance of true mass | Variance of reference error | λ | Fitted slope |
| ---: | ---: | ---: | ---: | ---: |
| 1 h | 25.0 | 4.00 | 0.862 | 1.12 |
| 8 h | 22.5 | 0.50 | 0.978 | 1.27 |
| 24 h | 18.4 | 0.17 | 0.991 | 1.29 |

<a id="theory-10.35.1-p15"></a>
Daily means bring the slope back to within 1% of 1.30. Average sensor and reference over the same interval, since the slope belongs to both. Averaging cannot remove an error that all hours share. If the reference reads 10% high throughout, the slope is 1.3/1.1 = 1.18 at any interval. Random error in the *sensor* does not flatten this fit. It only widens the scatter.

<details class="theory-proof">
<summary>Show full derivation · The variance of an average</summary>

<a id="theory-10.35.1-p14"></a>
Take $n$ hourly values in a row, with standard deviation $\sigma$, and let the correlation between two values $j$ steps of one hour apart be $e^{-j\times1\,\mathrm{h}/t_e}$. The variance of their mean is the average covariance over all $n^2$ pairings. A separation $j$ occurs $n-j$ times in each order. With $\sigma^2=25$ and $t_e=24$ h the result is 22.5 for 8 hours and 18.4 for 24. For independent values the sum is zero, and $\sigma^2/n$ gives the column for the reference error.

<a id="theory-10.35.1-eq6" tabindex="-1"></a>
[Equation 10.35.1.6](#theory-10.35.1-eq6) · Neighbors that resemble each other

$$
\sigma_{\mathrm{mean}}^2=\frac{\sigma^2}{n}\left[1+2\sum_{j=1}^{n-1}\left(1-\frac{j}{n}\right)e^{-j\times 1\,\mathrm{h}/t_e}\right].
$$

</details>

### What the slope keeps hidden

<a id="theory-10.35.1-p16"></a>
Why is the slope 1.3 and not 1? The gain is 1, but the particles are wet. The sensor sees them with their water, and the reference reports them dry. Let $h$ be the relative humidity inside the sensor as a fraction. The humidity ratio $H$ compares it with what is missing to saturation. (Weather tables use the same name for the mass of water vapor per mass of dry air. That is another quantity.) The [hygroscopicity parameter](nephelometers.md#theory-10.23.2-p3) $\kappa$, a pure number, says how much water a volume of dry material attracts. Together they give the growth $G$, the wet volume of the particles over their dry volume,

<a id="theory-10.35.1-eq7"></a>
[Equation 10.35.1.7](#theory-10.35.1-eq7)

$$
H=\frac{h}{1-h},\qquad G=1+\kappa H.
$$

<a id="theory-10.35.1-p17"></a>
At 50% humidity $H=1$, and at 75% it is 3. Within each site we let $\ln H$ vary normally with a standard deviation of 0.35, so nine hours in ten lie between 35 and 63% at site A and between 61 and 83% at site B. A $\kappa$ of 0.3 ± 0.1 is typical over continents [[3]](#crilley "Crilley et al. (2018) · p. 718 · Continental average κ of 0.3 ± 0.1."), and [ammonium sulfate](filter-gravimetry.md#theory-10.12.2-p6) has 0.53, so our 0.5 stands for particles rich in salt.

<a id="theory-10.35.1-p27"></a>
The relation adds the volume of the water to the dry volume and neglects the curvature of the surface. [Section 10.23](nephelometers.md#theory-10.23.2-p3) introduces it for the diameter, whose growth is the cube root of $G$. Particles with $\kappa=0.3$ swell to 1.3 times their dry volume at 50% humidity and to 1.9 times at 75%. With $\kappa=0.5$ they swell to 1.5 and 2.5 times.

<a id="theory-10.35.1-p19"></a>
Now comes the assumption that carries the rest of this page. **We assume that the sensor’s signal follows the wet volume of the particles.** The gain $K$ is the signal per unit of dry mass when the particles hold no water, and it is constant here. Then

<a id="theory-10.35.1-eq8"></a>
[Equation 10.35.1.8](#theory-10.35.1-eq8) · Model assumption

$$
Y=K\,(1+\kappa H)\,c+b+\varepsilon .
$$

<a id="theory-10.35.1-p20"></a>
Real light scattering is not a volume. In the example of [Section 10.23](nephelometers.md#theory-10.23.2-p4), ammonium sulfate at 85% humidity scatters 3.03 times its dry light while its volume grows 4.00 times. Water makes a particle larger but also lowers its refractive index. A salt crystal that has not yet dissolved holds no water at all. Dry particles of another size, density or refractive index also scatter differently per unit of mass, so in real air $K$ belongs to the particles as well as to the sensor. We hold it constant. So trust the structure of what follows, and take the numbers as those of a model. For a counter that sizes individual particles, compare [how water changes the pulse](optical-counters-and-spectrometers.md#theory-10.10.2-p8).

<a id="theory-10.35.1-p21"></a>
Fit a line through a long record at site A. Subscripts name the site, and an overbar marks an average over the record. The slope is the covariance divided by the variance, as above. Humidity varies independently of the dry mass, so it enters the covariance only through its mean, and the random error drops out,

<a id="theory-10.35.1-eq9"></a>
[Equation 10.35.1.9](#theory-10.35.1-eq9)

$$
\begin{aligned}
m_A&=\frac{\mathrm{cov}(c,Y)}{\sigma_c^2}=K\left(1+\kappa_A\overline{H}_A\right)\\
&=1\times(1+0.3\times1)=1.3 .
\end{aligned}
$$

<a id="theory-10.35.1-p22"></a>
Here is the answer to why a calibration is local. The number 1.3 looks like a property of the sensor. It combines the gain, the mean humidity ratio of site A and the assumed hygroscopicity parameter for site A’s particles. Nothing in the line says so. What happens if we carry it to other air?

<a id="theory-10.35.2"></a>
## 10.35.2 Drift, transfer and out-of-sample tests

<a id="theory-10.35.2-p1"></a>
To test calibration transfer, freeze the correction. That means the slope and intercept from site A stay fixed, whatever the new data say. Then compare the corrected record with a reference at the new site. The bias is the mean error, and the scatter is the standard deviation of the error about that mean. Report both, because longer averages can shrink the scatter but not the bias. In the field you subtract the reference and not the truth, so its own random error adds to the scatter. With 2 µg m⁻³ in each hour, a scatter of 1.2 would be measured as $\sqrt{1.2^2+2^2}=2.3$. That error also tilts a plot of the errors against the reference. Even a perfect correction then seems to read high in clean air and low in polluted air. Average first, until the reference error is small. The root-mean-square (RMS) error contains both bias and scatter. Square $E$, written as its mean plus a departure, and average. The cross term vanishes because the departures average to zero,

<a id="theory-10.35.2-eq1"></a>
[Equation 10.35.2.1](#theory-10.35.2-eq1)

$$
\overline{E^2}=\mathrm{bias}^2+\mathrm{scatter}^2,\qquad \mathrm{bias}=\overline{E}.
$$

<a id="theory-10.35.2-p4"></a>
Write $m_B=K(1+\kappa_B\overline{H}_B)$ for the slope that a fit at site B would have given. Average [Equation 10.35.1.3](#theory-10.35.1-eq3) over a long record at B, with humidity still independent of the dry mass. The intercept has not changed, so only the slope term is left,

<a id="theory-10.35.2-eq2"></a>
[Equation 10.35.2.2](#theory-10.35.2-eq2)

$$
\mathrm{bias}=\left(\frac{m_B}{m_A}-1\right)\overline{c}=\left(\frac{1+\kappa_B\overline{H}_B}{1+\kappa_A\overline{H}_A}-1\right)\overline{c}.
$$

<a id="theory-10.35.2-p5"></a>
The gain cancels because we hold it constant, for both kinds of particles. To see what the water and the particles each do, change one at a time. All errors are in µg m⁻³, for hourly values.

| Where the frozen correction is tested | True slope | Bias | Scatter | RMS error |
| --- | ---: | ---: | ---: | ---: |
| Site A again | 1.3 | 0 | 1.2 | 1.2 |
| Wetter, same particles | 1.9 | +4.6 | 3.7 | 5.9 |
| Same humidity, other particles | 1.5 | +1.5 | 1.9 | 2.4 |
| Site B, both changes | 2.5 | **+9.2** | **6.6** | **11.3** |

<a id="theory-10.35.2-p6"></a>
Suppose you need a bias within 2 and a scatter within 3. Site A passes, and so do the other particles at unchanged humidity. Wetter air fails on both, and so does site B, where the readings come out at 2.5/1.3 = 1.92 times the truth. The two single changes do not add up to it, because water enters as the product of $\kappa$ and $H$. The correction is still better than none, though. The raw sensor at B reads (2.5 − 1) × 10 + 2 = 17 µg m⁻³ too high on average.

<a id="theory-10.35.2-p3"></a>
If the new particles also scatter differently when dry, multiply the ratio in [Equation 10.35.2.2](#theory-10.35.2-eq2) by $K_B/K_A$. Take particles with $\kappa=0.1$ in the humidity of site A. The equation alone gives 1.1/1.3, a bias of −1.5. If they also scatter 1.5 times as much light per unit of dry mass, a value chosen for illustration, the ratio is 1.5 × 1.1/1.3 = 1.27 and the bias is +2.7. Neither a humidity term nor a drier would remove it.

<a id="theory-10.35.2-p7"></a>
Look at the scatter too. At B it is more than five times as large, and it is tempting to blame a noisy sensor. The sensor’s noise is the same as before. It supplies only 0.6 of the 43.6 (µg m⁻³)² of error variance, about 1% ([Equation 10.35.2.3](#theory-10.35.2-eq3)). The rest has two parts of nearly equal size. One is the humidity, which varies from hour to hour while the correction assumes one value. The other is the wrong slope itself. It would scatter the errors even at constant humidity, because the concentration varies. **Larger scatter at a new site need not be noise.** Figure 10.35.2.1 shows both effects.

<a id="theory-10.35.2-fig1"></a>
<img src="../../images/sensor-calibration/transfer.svg" width="430" alt="Corrected reading against true dry mass from 0 to 30 micrograms per cubic meter. At site A the points hug the line where corrected equals true, with bias 0 and scatter 1.2. At site B they fan out around a line 1.92 times as steep, with bias plus 9.2, scatter 6.6 and RMS error 11.3, and the gap widens as the mass rises." />

[Figure 10.35.2.1](#theory-10.35.2-fig1) · One frozen correction at two sites. The scatter is 1.2 µg m⁻³ at site A (50% humidity, $\kappa=0.3$) and 6.6 at site B (75%, $\kappa=0.5$). Points are 300 synthetic hours per site, drawn with seed 1035. A few fall outside the axes. Lines and errors are the long-run values of the table. The scatter at B counts both the fan around the dashed line and its widening gap from the solid one.

<details class="theory-proof">
<summary>Show full derivation · Three sources of scatter</summary>

<a id="theory-10.35.2-p8"></a>
The error at B is $E=(KG/m_A-1)\,c+\varepsilon/m_A$. Here $G$, $c$ and $\varepsilon$ are independent, and $KG/m_A$ has the mean $m_B/m_A$. Average $E^2$ first. Both the wrong mean slope and the varying humidity multiply $c$, so each comes with $\overline{c^2}=\overline{c}^{\,2}+\sigma_c^2$. Then subtract the square of the bias, $(m_B/m_A-1)^2\,\overline{c}^{\,2}$. It removes the mean concentration from the slope term only. The standard deviation of 0.35 for $\ln H$ makes $\sigma_H=\overline{H}\sqrt{e^{0.35^2}-1}=0.361\,\overline{H}$, or 1.08 at site B. The scatter is $\sqrt{43.6}=6.6$. With the values of site A the same formula gives 1.2, and there the middle term is zero.

<a id="theory-10.35.2-eq3" tabindex="-1"></a>
[Equation 10.35.2.3](#theory-10.35.2-eq3) · Varying humidity, varying concentration, sensor noise

$$
\begin{aligned}
\overline{E^2}&=\left[\left(\frac{m_B}{m_A}-1\right)^2+\left(\frac{K\kappa_B\sigma_H}{m_A}\right)^2\right]\\
&\quad\times\left(\overline{c}^{\,2}+\sigma_c^2\right)+\frac{\sigma_\varepsilon^2}{m_A^2},\\
\mathrm{scatter}^2&=\left(\frac{K\kappa_B\sigma_H}{m_A}\right)^2\left(\overline{c}^{\,2}+\sigma_c^2\right)\\
&\quad+\left(\frac{m_B}{m_A}-1\right)^2\sigma_c^2+\frac{\sigma_\varepsilon^2}{m_A^2}\\
&=21.7+21.3+0.6=43.6 .
\end{aligned}
$$

</details>

### Four fits that agree at home

<a id="theory-10.35.2-p10"></a>
The obvious repair is to give the fit a humidity term. We fit three more corrections at site A, using the humidity that the sensor logs. In the *growth form* the slope follows $1+\kappa H$, and the fit finds the gain and $\kappa$. In the second the slope is a straight line in $h$. In the third one slope serves all humidities and a multiple of $h$ is added to the reading. Turned around, the fits at site A are these.

| Correction | Corrected reading $\hat c$ |
| --- | --- |
| Simple slope | $(Y-2)/1.3$ |
| Growth form | $(Y-2)/(1+0.3H)$ |
| Slope linear in $h$ | $(Y-2)/(0.70+1.24h)$ |
| Added $h$ term | $(Y+4.0-12.4h)/1.3$ |

<a id="theory-10.35.2-p9"></a>
Now test them. The first number is the bias and the second the RMS error, in µg m⁻³.

| Fitted at site A | Tested at A | Wetter | Other particles | Site B |
| --- | ---: | ---: | ---: | ---: |
| Simple slope | 0 / 1.2 | +4.6 / 5.9 | +1.5 / 2.4 | +9.2 / 11.3 |
| Growth form | 0 / 0.8 | 0 / 0.5 | +1.5 / 1.9 | +3.1 / 3.5 |
| Slope linear in $h$ | 0 / 0.8 | +1.8 / 2.6 | +1.5 / 1.9 | +5.4 / 6.7 |
| Added $h$ term | 0 / 0.9 | +2.3 / 4.0 | +1.5 / 2.1 | +6.9 / 9.3 |

<a id="theory-10.35.2-p11"></a>
Read the first column. At home the four look alike, all between 0.8 and 1.2. Read the last one, and they range from 3.5 to 11.3. A humidity term takes out some or all of the bias from wetter air. The added term subtracts the same amount from clean and polluted air, although the water grows with the mass, so it keeps a large RMS error. In clean, humid air it can even return a negative mass. The growth form even improves in wetter air, from 0.8 to 0.5, because it divides the sensor’s noise by a larger response. No humidity term takes out the bias from other particles, because the sensor logs humidity and not hygroscopicity. Could you have seen this at home? In part. Sort the errors of the simple slope by the logged humidity. They average −1.0 µg m⁻³ below 40% and +1.8 above 60%, so humidity clearly matters. But the home data do not show which humidity term holds in wetter air, or what other particles will do.

<a id="theory-10.35.2-p12"></a>
Why can site A not tell the straight line from the growth form? Draw the line that touches the curve at $h=0.5$, which is $1.3+1.2\,(h-0.5)$. At 65% humidity the true growth is only 5% above it, and at site A just 3 hours in 100 are more humid than that. At 75% the gap is 19%. At 90% the true growth is twice the line. The data from home hardly contain the difference.

<a id="theory-10.35.2-p13"></a>
Do not take the table as advice to use the growth form. It wins here because we made the data with it. In real air, two field studies compared such forms and found an added humidity term, our last row, as good as a growth form or better [[1]](#barkjohn "Barkjohn et al. (2021) · p. 4624 and Table 2, p. 4625 · Added linear humidity term with RMSE 2.52 against 2.86 for a nonlinear growth term, on the full data set.") [[4]](#campmier "Campmier et al. (2023) · p. 4366 · Models with an added humidity term better than the growth form by at least 3% in Delhi and Hamirpur, comparable in Bengaluru."). They compared them on the fitted data or at the home site, so this does not show which form travels. A test at B can choose among the four. After that choice B is [no longer an independent test](../climate/chamber-budgets.md#theory-9.6.3-p25), and the winner needs another site to confirm it.

<a id="theory-10.35.2-p14"></a>
The program below makes the synthetic hours, fits all four corrections at site A and tests them unchanged. It uses seed 1035 and two million independent hours per visit, which stand for a very long record. The reference is exact, except for the slope printed as “noisy reference”, which repeats the hourly case of [Equation 10.35.1.4](#theory-10.35.1-eq4). Particula supplies the water, and the rest is least squares. In the output, “other” stands for other particles.

```python
import numpy as np
import particula as par

rng = np.random.default_rng(1035)
hours = 2_000_000  # independent hours in each visit


def visit(mean_ratio, kappa):
    """Return the true dry mass, the humidity and the reading, hour by hour."""
    spread = np.log(1 + 0.5**2)  # mass with mean 10 and standard deviation 5
    mass = 10 * np.exp(np.sqrt(spread) * rng.normal(size=hours) - spread / 2)
    ratio = mean_ratio * np.exp(0.35 * rng.normal(size=hours) - 0.35**2 / 2)
    humidity = ratio / (1 + ratio)
    # Volume of water per volume of dry particles; masses are in µg m⁻³
    water = par.particles.get_water_volume_from_kappa(1.0, kappa, humidity)
    reading = (1 + water) * mass + 2.0 + rng.normal(size=hours)
    return mass, humidity, reading


def fit(target, *columns):  # least squares, with the intercept last
    design = np.column_stack([*columns, np.ones(hours)])
    return np.linalg.lstsq(design, target, rcond=None)[0]


mass, humidity, reading = visit(mean_ratio=1.0, kappa=0.3)  # site A
m, b = fit(reading, mass)
noisy_slope = fit(reading, mass + 2 * rng.normal(size=hours))[0]
print(f"slope {m:.2f}, intercept {b:.2f}, noisy reference {noisy_slope:.2f}")
g0, g1, g2 = fit(reading, mass, mass * humidity / (1 - humidity))
s0, s1, s2 = fit(reading, mass, mass * humidity)
a0, a1, a2 = fit(reading, mass, humidity)
corrections = {  # reading y and humidity h in, corrected reading out
    "simple slope": lambda y, h: (y - b) / m,
    "growth form": lambda y, h: (y - g2) / (g0 + g1 * h / (1 - h)),
    "slope linear in h": lambda y, h: (y - s2) / (s0 + s1 * h),
    "added h term": lambda y, h: (y - a2 - a1 * h) / a0,
}
sites = {"A": (1, 0.3), "wetter": (3, 0.3), "other": (1, 0.5), "B": (3, 0.5)}
visits = [visit(*conditions) for conditions in sites.values()]
print("bias/RMS error    " + "".join(f"{name:>11s}" for name in sites))
for name, correct in corrections.items():
    row = f"{name:18s}"
    for mass, humidity, reading in visits:
        error = correct(reading, humidity) - mass
        bias = round(error.mean(), 1) + 0.0  # avoids printing -0.0
        row += f"{bias:6.1f}/{np.sqrt(np.mean(error**2)):4.1f}"
    print(row)
```

```text
slope 1.30, intercept 2.00, noisy reference 1.12
bias/RMS error              A     wetter      other          B
simple slope         0.0/ 1.2   4.6/ 5.9   1.5/ 2.4   9.2/11.3
growth form          0.0/ 0.8   0.0/ 0.5   1.5/ 1.9   3.1/ 3.5
slope linear in h    0.0/ 0.8   1.8/ 2.6   1.5/ 1.9   5.4/ 6.7
added h term         0.0/ 0.9   2.3/ 4.0   1.5/ 2.1   6.9/ 9.3
```

<a id="theory-10.35.2-p15"></a>
In `sites`, change B to `(3, 0.1)` and predict its bias in the first row before you run the program. The growth is 1 + 0.1 × 3 = 1.3, the same as at A, so the bias of the simple slope vanishes. The simple correction travels, but by luck. Wetter air and less hygroscopic particles have canceled. The ranking changes too. The growth form is now the worst of the four, with a bias of −3.1 and an RMS error of 3.5, and the simple slope is the best, back at 1.2. One success at one site does not show that a correction handles humidity.

<a id="theory-10.35.2-p16"></a>
Even the right form breaks down near saturation. Take the growth form with the right $\kappa=0.3$. At 95% humidity the growth is 6.7, and at 96% it is 8.2. An error of one point in the humidity reading now changes the corrected mass by a fifth. Near saturation, dry the sample, or leave the hour out and count it as a lost hour (see below).

### What published tests show

<a id="theory-10.35.2-p35"></a>
Has anyone frozen a correction and moved it? Campmier and colleagues ran low-cost optical sensors of one model beside reference monitors in Delhi, in rural Hamirpur in the north of India and in Bengaluru in the south. They fitted one annual correction per site, each with a humidity term, and tested each at all three sites on data left out of the fits [[4]](#campmier "Campmier et al. (2023) · p. 4366, Eqs. 2–4, and p. 4371, Fig. 6 · Annual site models tested at every site on held-out data."). Their error measure is the normalized RMS error, the RMS error scaled to the concentration at the site and given in percent. They fitted the reference on the sensor, the other way round from ours, so there it is random error in the sensor that flattens the line and pulls corrected values toward the mean of the home site.

| Tested in | Fitted in Delhi | Fitted in Hamirpur | Fitted in Bengaluru |
| --- | ---: | ---: | ---: |
| Delhi | **31.7** | 34.6 | 34.5 |
| Hamirpur | 38.8 | **21.3** | 23.9 |
| Bengaluru | 70.8 | 23.8 | **19.5** |

<a id="theory-10.35.2-p36"></a>
Every correction works best at home, in bold. Away from home the results differ widely. In Bengaluru, Delhi’s correction gives 70.8% and reads 10.4 µg m⁻³ too low on average, while Hamirpur’s gives 23.8%, close to the local 19.5% [[4]](#campmier "Campmier et al. (2023) · p. 4371, Fig. 6, panels b and c · Normalized RMS errors and mean bias errors by training and test site. The paper’s bias is reference minus corrected, the opposite of ours, so its 10.41 is a low reading. The sign follows from p. 4366 and Fig. 2, p. 4367."). Yet Hamirpur and Delhi are both in the north. In this test, distance did not predict which correction travels. Nor did the slopes differ much. The three corrections multiply the sensor reading by 0.50 to 0.55. What differs is the added part, a constant plus a humidity term. From the printed equations we calculate that at 45% humidity Delhi’s and Bengaluru’s each add 8 µg m⁻³. At Delhi’s median humidity of 41% in the sensor, they still agree within 4 µg m⁻³. At Bengaluru’s 63%, Delhi’s adds −9 and Bengaluru’s +5. That is why Delhi’s reads low [[4]](#campmier "Campmier et al. (2023) · p. 4366, Eqs. 2–4, and p. 4360, Table 1 · Median humidities of 41.0 and 62.9%. Multipliers 0.546, 0.496 and 0.515, constants 50.3, 22.0 and 14.1, and humidity coefficients −0.936, −0.296 and −0.139 for Delhi, Hamirpur and Bengaluru."). A correction can fail through its added terms as well as through its slope. The authors point to the kind of aerosol and to the range of concentrations [[4]](#campmier "Campmier et al. (2023) · p. 4369 · Hamirpur’s aerosol overlaps with Bengaluru’s in species and in mass concentration range."). They did not measure particle size or composition beside the sensors, so the cause remains an inference.

<a id="theory-10.35.2-p37"></a>
A second study fitted one correction with a humidity term to 50 sensors in 16 states, then left out one state at a time [[1]](#barkjohn "Barkjohn et al. (2021) · p. 4617, and p. 4626, Sect. 5.1 · Data set and the leave-one-state-out design."). On all the data its bias is zero, as least squares guarantees. In the state left out, the bias ranged from −3 to +2.8 µg m⁻³, with a median of −0.5 [[1]](#barkjohn "Barkjohn et al. (2021) · Supplement, Table S8, p. 14 · Mean bias error of the additive humidity model on the full data and on left-out states, with the caption on why the fitted bias is zero."). Compare that range with a mean near 9. The raw sensors did worse, up to +11.3. Seasons matter like sites. In Delhi, four-week fits from after the monsoon and from winter gave normalized RMS errors above 100% in March and April [[4]](#campmier "Campmier et al. (2023) · p. 4367, Sect. 3.5.1 · Post-monsoon and winter four-week models evaluated on March and April data.").

### Why a random split flatters

<a id="theory-10.35.2-p17"></a>
Suppose you hold out a random tenth of the rows. Each test hour then comes from a site, and often from a day, that the fit has already seen. How much does this hide? Let $m$ now be the mean slope over many unrelated sites with the same spread of dry mass, and let each site have its own true slope, $m_{\mathrm{true}}=m(1+s)$, where $s$ differs from site to site with a standard deviation $\sigma_s$. Fit one correction to $k$ sites with equal amounts of data. Let $\sigma_{\mathrm{in}}$ be the scatter left within a site. To first order in $s$, the mean squared errors are

<a id="theory-10.35.2-eq4"></a>
[Equation 10.35.2.4](#theory-10.35.2-eq4)

$$
\begin{aligned}
\overline{E^2}_{\mathrm{random\ rows}}&=\sigma_{\mathrm{in}}^2+\sigma_s^2\left(\overline{c}^{\,2}+\sigma_c^2\right)\left(1-\frac1k\right),\\
\overline{E^2}_{\mathrm{new\ site}}&=\sigma_{\mathrm{in}}^2+\sigma_s^2\left(\overline{c}^{\,2}+\sigma_c^2\right)\left(1+\frac1k\right).
\end{aligned}
$$

<a id="theory-10.35.2-p18"></a>
Assume that site slopes differ by $\sigma_s=0.20$, and take $\sigma_{\mathrm{in}}=1.21$, the unrounded scatter at site A. RMS errors are in µg m⁻³.

| Sites in the fit | Random rows held out | Whole site held out |
| ---: | ---: | ---: |
| 1 | 1.2 | 3.4 |
| 4 | 2.3 | 2.8 |
| 16 | 2.5 | 2.6 |

<a id="theory-10.35.2-p19"></a>
With one site, a random split reports 1.2 and the next site delivers 3.4. More hours from that site will not change the 1.2 into a warning. Hold out the kind of thing you want to predict. For a new site, hold out whole sites. For next season, hold out whole seasons.

<details class="theory-proof">
<summary>Show full derivation · Seen and unseen sites</summary>

<a id="theory-10.35.2-p20"></a>
Fit one line through the origin after removing a known intercept. With equal data from each site the fitted slope is $m(1+\overline{s})$, where $\overline{s}$ is the mean over the $k$ sites. An hour from a site with deviation $s$ then has the error $(s-\overline{s})\,c$, to first order, on top of the scatter within the site. A site in the fit pulls $\overline{s}$ toward itself, and a new site does not. For the squared error, multiply the results below by the mean of $c^2$, which is $\overline{c}^{\,2}+\sigma_c^2=125$, and add $\sigma_{\mathrm{in}}^2=1.46$.

<a id="theory-10.35.2-eq5" tabindex="-1"></a>
[Equation 10.35.2.5](#theory-10.35.2-eq5) · The same mean, inside and outside

$$
\begin{aligned}
\overline{(s-\overline{s})^2}_{\mathrm{seen}}&=\sigma_s^2-\frac{2\sigma_s^2}{k}+\frac{\sigma_s^2}{k}\\
&=\sigma_s^2\left(1-\frac1k\right),\\
\overline{(s-\overline{s})^2}_{\mathrm{new}}&=\sigma_s^2+\frac{\sigma_s^2}{k}=\sigma_s^2\left(1+\frac1k\right).
\end{aligned}
$$

</details>

### How many pairs do you really have?

<a id="theory-10.35.2-p21"></a>
[As with eddies in a flux record](turbulent-fluxes.md#theory-10.34.1-p31), neighboring hours repeat each other, so a count of pairs overstates what you know. [Equation 10.35.1.6](#theory-10.35.1-eq6) says by how much. Let $n$ now be the number of hourly values in the record. Each hour resembles the hours for about one memory $t_e$ before it and one after it. If the record is much longer than $t_e$, and $t_e$ much longer than an hour, then about $2\,t_e$ hourly values count as one independent value of the mean. The number of independent values is

<a id="theory-10.35.2-eq6"></a>
[Equation 10.35.2.6](#theory-10.35.2-eq6)

$$
n_{\mathrm{eff}}\approx\frac{n\times 1\,\mathrm{h}}{2\,t_e}.
$$

<a id="theory-10.35.2-p22"></a>
The top is the length of the record. A week of five-minute readings is 168 h long and holds 3.5 independent values, however many rows it has. The EPA guide suggests about two weeks for hourly data, and at least 500 pairs [[2]](#epa "U.S. EPA, collocation guide · PDF p. 21 · About 500 or more valid data pairs and 2 weeks for 1-hour data."). Two weeks hold only 336 hours, and 500 hours take 21 days. With a memory of 24 h, those 500 pairs are worth about 10 independent values of the mean concentration. For a slope the count differs, because there the memory of the residuals matters as well. And no count tells you whether the record covered the humid days. That depends on the range, so check it separately.

<a id="theory-10.35.2-p38"></a>
The same count tells you how long to test, since the bias is uncertain by about the scatter divided by $\sqrt{n_{\mathrm{eff}}}$. We calculated it for our model with a memory of 24 h in both mass and humidity. (The program above draws independent hours, so it cannot show this.) At site B, where the scatter is 6.6, two weeks give the bias to ±2.3, one standard deviation, and half a year to ±0.7. A bias of 9.2 is far beyond a limit of 2 either way. With the other particles at unchanged humidity the bias is 1.5, the scatter 1.9, and two weeks give ±0.6. That bias is clearly not zero, but it is too close to the limit of 2 to call. Half a year, with ±0.2, would settle it.

### When the gain drifts

<a id="theory-10.35.2-p23"></a>
Stay at site A and wait. A laser can weaken and optics can collect dirt, and the handbook of one small optical counter describes both [[5]](#pops "Petters & Petters (2026) · pp. 6–7 · A widening gap between units as the sign of a failing laser, and counts in filtered air from dirt or leaks."). Let the gain change at a relative rate $\gamma$, so that after a time $t$ it is $K(1+\gamma t)$. The slope changes with it, and by [Equation 10.35.1.3](#theory-10.35.1-eq3) the frozen correction picks up a bias. If you accept a relative bias of at most $L$, that sets the time to the next check,

<a id="theory-10.35.2-eq7"></a>
[Equation 10.35.2.7](#theory-10.35.2-eq7)

$$
\mathrm{bias}(t)=\gamma\,t\,\overline{c},\qquad t_{\mathrm{check}}\le\frac{L}{|\gamma|}.
$$

<a id="theory-10.35.2-p24"></a>
We assume a loss of 2% per month. No source we found gives such a rate for a single unit. After six months the mean of 10 is reported as 8.8, and after a year as 7.6. A limit of 5% is reached after 2.5 months. The check must also be sharp enough. Two checks, each with a relative standard deviation of 3%, differ by chance with a standard deviation of 4.2%. To see a 5% change at twice its random error, each check must be good to 5%/(2√2) = 1.8%.

<a id="theory-10.35.2-p39"></a>
A repeat collocation is far from that sharp. We drew 3000 records at site A from the same model, in which $\ln c$ and $\ln H$ each keep a share $e^{-1/24}$ of their departure from one hour to the next. The reference was exact. Slopes fitted to two weeks of data scattered by 7%. Two such fits can differ by 10% with no drift at all, and half a year still leaves 2.4%. If filtered air fixes the intercept, use the mean of $Y-b$ over the mean of $X$ instead. That ratio scattered by 3.2% after two weeks and by 1.6% after eight. For a short schedule, follow the gain with a dry particle standard, if it repeats to within 1.8%.

<a id="theory-10.35.2-p25"></a>
Now suppose you have only the record. The simple correction gives a mean that has fallen by 12% in six months, while the logged humidity ratio stayed at 1. Has the sensor aged? Take [Equation 10.35.1.8](#theory-10.35.1-eq8), without the random error, and let everything depend on time,

<a id="theory-10.35.2-eq8"></a>
[Equation 10.35.2.8](#theory-10.35.2-eq8)

$$
Y=K(t)\,\left[1+\kappa(t)\,H(t)\right]c(t)+b(t).
$$

<a id="theory-10.35.2-p26"></a>
One record gives the sum on the right and never its parts. The mean reading has gone from 15 to 13.44, and four stories fit it equally well.

| Story | What changed in six months | Mean reading |
| --- | --- | ---: |
| The gain fell | $K$ from 1 to 0.88 | 0.88 × 1.3 × 10 + 2 = 13.44 |
| The particles changed | $\kappa$ from 0.30 to 0.144 | 1 × 1.144 × 10 + 2 = 13.44 |
| The air got cleaner | $c$ from 10 to 8.8 | 1 × 1.3 × 8.8 + 2 = 13.44 |
| The intercept fell | $b$ from 2 to 0.44 | 1 × 1.3 × 10 + 0.44 = 13.44 |

<a id="theory-10.35.2-p27"></a>
This is not only theory. In one field study a counter seemed to have drifted between September and January. The mean humidity had meanwhile risen from 84 to 91%. After a humidity correction the authors saw no evidence of drift over the four months, although their conclusions still say that one of four units appeared to drift [[3]](#crilley "Crilley et al. (2018) · p. 718, and conclusions, p. 719 · Apparent drift removed by the humidity correction, and the statement that one of four units appeared to drift."). To settle such a case you need a measurement that holds some of the factors fixed.

| Added check | What it finds | What stays open |
| --- | --- | --- |
| Humidity probe beside a reference hygrometer | An error of the logged humidity | Everything about the particle signal |
| Zero air, passed through a filter | The intercept, and leaks or dirt | Everything about the slope |
| Dry particle standard, a known amount of test particles | The gain $K$, for that size and material | Particles and concentration |
| Dried channel beside the undried one, their gains matched again on dry air at each check | The growth $1+\kappa H$, from the ratio of the two after removing the intercepts | Gain and concentration |
| Repeat collocation with the reference | The slope, so a changed response is told from changed air | Whether gain or particles changed it |

<a id="theory-10.35.2-p28"></a>
If the slope has moved while the standard and the ratio have not, suspect the size or the material of the dry particles. Only the repeat collocation notices them. The zero check deserves a warning. A clean zero says nothing about the gain. The same handbook notes that dirt or a leak shows up as counts in filtered air [[5]](#pops "Petters & Petters (2026) · p. 7 · The counter does not report zero on filtered air if it is dirty or leaking."). A sensor could pass this test and have lost a third of its gain.

<a id="theory-10.35.2-fig2"></a>
<img src="../../images/sensor-calibration/drift.svg" width="430" alt="Three panels over 12 months. Panel a: the corrected mean falls in a straight line from 10 to 7.6 micrograms per cubic meter and leaves the 5 percent band at 2.5 months. A falling gain and particles that take up less water give the same line. Panel b: the reading of a dry standard falls from 1 to 0.76 if the gain falls and stays at 1 if the particles changed. Panel c: the ratio of an undried to a dried channel stays at 1.3 if the gain falls and drops to 1 if the particles changed." />

[Figure 10.35.2.2](#theory-10.35.2-fig2) · Calculated from [Equation 10.35.2.8](#theory-10.35.2-eq8) at a humidity ratio of 1 and a true mean of 10 µg m⁻³, without random error and with the intercept unchanged and removed. (a) Two explanations of one record. (b) The dry standard, relative to its first reading. (c) The undried channel over the dried one, both sharing one gain. Solid lines are the falling gain, dashed lines the changing particles, which end at 11.5 months, when no water is left.

<a id="theory-10.35.2-p29"></a>
The dashed story ends early. Particles cannot hold less than no water. In our model the most that a loss of water uptake can take away is 1 − 1/1.3 = 23%, and the record gets there after 11.5 months. If the corrected mean falls further while the humidity stays the same, water uptake alone cannot explain it.

<a id="theory-10.35.2-p30"></a>
Network averages do not replace these checks. Across many units in the United States, the error of corrected values changed by −0.12 µg m⁻³ per year on average [[6]](#desouza "deSouza et al. (2022), preprint · p. 2, and Table 4, p. 22 · Change in the error of corrected values of −0.12 µg m⁻³ per year, 95% interval −0.13 to −0.11."). The change was larger after about 3.5 years of operation, where the data were few [[6]](#desouza "deSouza et al. (2022), preprint · pp. 2, 22–23 and 25 · Larger change in the bias after 30,000 hours, or 3.5 years, with an uncertain shape because of few measurements."), so do not extend the yearly number to old sensors. It is a mean over units, sites and seasons, and neither shows nor excludes a drift in yours.

### When records go missing

<a id="theory-10.35.2-p31"></a>
Sensors lose power, quality checks remove hours, and you may have cut the hours near saturation yourself. Does it matter which hours? Let $\varphi$ be the probability that an hour is kept, which may depend on the state of the air. In a long record each state of the air then counts in proportion to how often it occurs and how often it is kept. Divide by the mean of $\varphi$, which is the kept share, and subtract the mean over all hours,

<a id="theory-10.35.2-eq9"></a>
[Equation 10.35.2.9](#theory-10.35.2-eq9)

$$
\overline{c}_{\mathrm{kept}}-\overline{c}=\frac{\overline{c\,\varphi}}{\overline{\varphi}}-\overline{c}=\frac{\mathrm{cov}(c,\varphi)}{\overline{\varphi}} .
$$

<a id="theory-10.35.2-p32"></a>
If $\varphi$ has nothing to do with $c$, the true mean of the kept hours is safe. If it has, a longer record does not help. The equation holds for the corrected reading $\hat c$ and the error $E$ as well, and those can shift even when the true mean does not. Suppose site B keeps 90% of its hours up to $H=3$ and 30% of the more humid ones, whatever the mass. The true mean stays 10, but the reported bias falls from 9.2 to 7.7. For a loss that touches both, let site B switch between two states with the same overall means as before. Now the humid hours are also the polluted ones, and they are lost more often. The last column is $(G/1.3-1)\,c$.

| State | Share of hours | $c$ (µg m⁻³) | $H$ | Kept | Error of the frozen correction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Drier | 0.75 | 8 | 2 | 90% | +4.3 |
| Humid | 0.25 | 16 | 6 | 30% | +33.2 |

<a id="theory-10.35.2-p33"></a>
Three quarters of the hours survive, enough for a rule that asks for 75% complete data, such as the one used for reference days in the U.S. study above [[1]](#barkjohn "Barkjohn et al. (2021) · p. 4620 · At least 18 valid hours, 75% data completeness, for a reference day."). Yet the kept hours have a mean true mass of (0.75 × 0.9 × 8 + 0.25 × 0.3 × 16)/0.75 = 8.8, not 10. The error report suffers in the same way. Over the kept hours the mean error is +7.2, and over all hours +11.5. (Why not the +9.2 of [Equation 10.35.2.2](#theory-10.35.2-eq2)? That needs humidity and mass to vary independently. Here they rise together, which adds $K\kappa_B\,\mathrm{cov}(H,c)/m_A=0.5\times6/1.3=2.3$.) Here the gaps make the correction look better than it is. Lose the dry hours instead and it would look worse.

<a id="theory-10.35.2-p34"></a>
Weight each kept hour by $1/\varphi$ and the mean returns to 10. That works only if you know $\varphi$ and no state is lost completely. Losses like these are real. Hamirpur lost about 14% of its campaign hours to power cuts, mostly before the monsoon [[4]](#campmier "Campmier et al. (2023) · p. 4363 · Power losses of about 14% of campaign hours, concentrated in the pre-monsoon period."). The size of the resulting bias was not estimated.

### Work in this order

1. **Log** the humidity inside the sensor at the new site, or in similar air, and note the likely range of concentrations. The fit has to cover both ranges. That lets you test a humidity term, but it does not cover other particles.
2. **Collocate** each sensor with a reference, inlets within about 10 m, until the record covers those ranges. Judge its length in days or weather episodes, not in pairs. If home air cannot cover them, step 6 is an extrapolation.
3. **Record** baselines during the collocation: filtered air, a dry standard, the humidity probe beside a reference hygrometer and, if you have one, a dried channel. Without them, later checks have nothing to compare with.
4. **Average** both records over the same interval, long enough that the random error of the reference is small beside the spread of the averages, but not so long that the daily swing in humidity disappears. First dry the hours near saturation, or leave them out and count them as lost in step 8. Apply a correction that uses humidity to each hour, and average the corrected values. To fit the growth form to averages, average the product of $H$ and the reference, not $H$ alone, because humidity and mass often vary together.
5. **Fit** the simple line and at least one form that uses the logged humidity, and turn each around. Plot the errors against humidity. Store the coefficients and the ranges of humidity and concentration behind them.
6. **Test** the frozen corrections beside a reference at a site or in a season that no fit has seen. Report bias and scatter separately, against limits set beforehand. Plot the errors against concentration even if both pass, since a wrong slope and a wrong intercept can cancel in the mean. Allow for the random error of the reference, and test until the bias is known much better than its limit. If it fails, fit again there and hold out another site or season. If you pick a form here, confirm it at another site.
7. **Repeat** the baselines and the collocation on a schedule. Start with short intervals, estimate the drift rate from the repeats, then divide $L$ by the largest rate that they do not rule out. A dry standard cannot see a change of particles, and a two-week fit cannot see a small drift.
8. **Compare** humidity and concentration in kept and lost hours before you report a mean. Take the lost hours from the reference, or at least their humidity from a weather station. If they differ, weight the kept hours or name what is missing.

### What did you observe?

| What you observed | What it establishes | What is still open |
| --- | --- | --- |
| Small error on the pairs used for the fit | The line describes the average response there | Whether it holds anywhere else |
| Small bias and scatter at one site left out of the fit | It works at that site, in that period | Other sites and seasons. Two changes may have canceled |
| An error that grows in proportion to concentration | The slope does not fit this air | Water, particles or gain |
| An error that changes sign between clean and polluted air | Slope and intercept are wrong together, or the test reference is noisy | Average first. If it stays negative, then positive, suspect a fit flattened at home. If positive, then negative, a raised intercept with a lower response |
| An error that is the same in clean and polluted air | An added term no longer fits | The intercept, for example dirt or a leak, or the humidity term if there is one |
| Larger scatter at the new site | The errors differ more from hour to hour | A wrong slope, a response that varies, or noise in either instrument. Plot the error against concentration, then against humidity |
| A corrected record that slowly falls | The reading fell, or the logged humidity rose if the correction uses it | Gain, growth, concentration, intercept or humidity probe. Use the added checks |
| Fewer hours kept in humid air | The report describes the kept hours | The mean and the error over all hours |

### Check your understanding

1. The sensor and correction from site A go to a place with $\kappa=0.4$ and 60% humidity in the sensor. The true mass is 15 µg m⁻³. What does the sensor read, and what does the correction return?
2. The sensor goes from site A to a desert town with the same kind of particles and 20% humidity. In which direction is the bias, and how large is it in percent?
3. After a year at site A the corrected mean is 30% lower. The humidity ratio is still about 1. Can a loss of water uptake alone explain this?

<details>
<summary>Show the answers</summary>

1. $H=0.6/0.4=1.5$ and $G=1+0.4\times1.5=1.6$. The sensor reads 1.6 × 15 + 2 = 26. The correction returns 24/1.3 = 18.5, which is 3.5 or 23% too high.
2. $H=0.25$ and $G=1.075$. The correction returns 1.075/1.3 = 0.83 of the truth, so it reads 17% low. The slope is not “too high” or “too low” in itself. It belongs to site A.
3. No. With no water uptake at all the fall would be 23%. Something else must have changed too: the gain, the concentration, the intercept, or how strongly the dry particles scatter. This rests on the assumption that the signal follows the wet volume.

</details>

### Does the calibration travel?

> Do not count on it beyond the conditions in which it was fitted and tested. The slope contains one site’s humidity and particles as well as the sensor’s gain, and a good fit there does not reveal which correction will hold elsewhere. Freeze the correction and test it beside a reference at a site or in a season left out of the fit. Report bias and scatter. Afterwards, repeat the collocation and keep checking the intercept, the gain, the water uptake and the lost hours.

<a id="theory-10.35.2-p46"></a>
Know the limits of our numbers. The carried case is synthetic, with a signal that follows the wet volume, one gain for all dry particles, a reference that is exactly dry and no daily cycle. Real reference filters [can keep some water](filter-gravimetry.md#theory-10.12.2-eq2). The size of each error depends on these choices. The reasons for the errors do not. The published tests show that corrections can fail or succeed away from home, but not which property of the air decided it. A corrected sensor describes the air at its inlet. How large an area does that one point stand for, and how do you compare it with a flight or a view from space? [Surface, profile and column representativeness](column-representativeness.md#theory-10.4-p1) takes up that question.

[Part IV opening and symbols](../parts/observations-remote-sensing/index.md) · [Index for Part IV](../parts/observations-remote-sensing/subject-index.md)

## Sources

<a id="barkjohn"></a>
[1] Karoline K. Barkjohn, Brett Gantt and Andrea L. Clements (2021). Development and application of a United States-wide correction for PM₂.₅ data collected with the PurpleAir sensor. *Atmospheric Measurement Techniques* 14, 4617–4637. [doi:10.5194/amt-14-4617-2021](https://doi.org/10.5194/amt-14-4617-2021). Pp. 4617, 4620, 4622, 4624–4626, 4631, and Supplement, Table S8. Return to [the mean mass and the humidity in the sensor](#theory-10.35.1-p2), [the forms compared](#theory-10.35.2-p13), [the states left out](#theory-10.35.2-p37) or [the completeness rule](#theory-10.35.2-p33).

<a id="epa"></a>
[2] U.S. Environmental Protection Agency, National Exposure Research Laboratory (undated). *How to Evaluate Low-Cost Sensors by Collocation with Federal Reference Method Monitors*. [PDF](https://www.epa.gov/sites/default/files/2018-01/documents/collocation_instruction_guide.pdf). PDF pp. 19, 21, 38–39 and 42. Return to [the fit, its inversion and the distance](#theory-10.35.1-p4), [the word bias](#theory-10.35.1-p8) or [the number of pairs](#theory-10.35.2-p22).

<a id="crilley"></a>
[3] Leigh R. Crilley, Marvin Shaw, Ryan Pound, Louisa J. Kramer, Robin Price, Stuart Young, Alastair C. Lewis and Francis D. Pope (2018). Evaluation of a low-cost optical particle counter (Alphasense OPC-N2) for ambient air monitoring. *Atmospheric Measurement Techniques* 11, 709–720. [doi:10.5194/amt-11-709-2018](https://doi.org/10.5194/amt-11-709-2018). Pp. 718–719. Return to [the typical κ](#theory-10.35.1-p17) or [the apparent drift](#theory-10.35.2-p27).

<a id="campmier"></a>
[4] Mark Joseph Campmier, Jonathan Gingrich, Saumya Singh, Nisar Baig, Shahzad Gani, Adithi Upadhya, Pratyush Agrawal, Meenakshi Kushwaha, Harsh Raj Mishra, Ajay Pillarisetti, Sreekanth Vakacherla, Ravi Kant Pathak and Joshua S. Apte (2023). Seasonally optimized calibrations improve low-cost sensor performance: long-term field evaluation of PurpleAir sensors in urban and rural India. *Atmospheric Measurement Techniques* 16, 4357–4374. [doi:10.5194/amt-16-4357-2023](https://doi.org/10.5194/amt-16-4357-2023). Pp. 4360, 4363, 4366–4367, 4369 and 4371, Fig. 6. Return to [the forms compared](#theory-10.35.2-p13), [the design](#theory-10.35.2-p35), [the matrix](#theory-10.35.2-p36), [the seasons](#theory-10.35.2-p37) or [the lost hours](#theory-10.35.2-p34).

<a id="pops"></a>
[5] S. S. Petters and M. D. Petters (2026). *Network of Modified Portable Optical Particle Spectrometers Instrument Handbook*. DOE/SC-ARM-TR-328. [PDF at OSTI](https://www.osti.gov/servlets/purl/3012391). Pp. 6–7. Return to [the causes of drift](#theory-10.35.2-p23) or [the zero check](#theory-10.35.2-p28).

<a id="desouza"></a>
[6] Priyanka deSouza, Karoline Barkjohn, Andrea Clements, Jenny Lee, Ralph Kahn, Ben Crawford and Patrick Kinney (2022). An analysis of degradation in low-cost particulate matter sensors. Preprint, [arXiv:2210.14759](https://arxiv.org/abs/2210.14759). Pp. 2, 22–23 (Table 4 on p. 22) and 25. Later published in *Environmental Science: Atmospheres*, [doi:10.1039/D2EA00142J](https://doi.org/10.1039/D2EA00142J). We cite the preprint. [Return to the network average](#theory-10.35.2-p30).

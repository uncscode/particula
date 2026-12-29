---
theorySection: true
theorySymbols:
  M: local-total-mass@theory-9.4.1-p2
  S: local-source-contribution@theory-9.4.1-p2
  f: local-marker-fraction@theory-9.4.1-p2
  m: local-marker-reading@theory-9.4.1-p2
  ε: local-reading-error@theory-9.4.1-p2
  σ: local-standard-deviation@theory-9.4.1-p2
  δ: local-fraction-shift@theory-9.4.1-p7
  g: local-tracer-fraction@theory-9.4.1-p11
  y: local-tracer-reading@theory-9.4.1-p11
  w: local-marker-weight@theory-9.4.1-p17
  q: local-blended-mass@theory-9.4.1-p21
  x: local-hourly-total@theory-9.4.2-p2
  h: local-hour-of-day@theory-9.4.2-p2
  k: local-high-hour-count@theory-9.4.2-p2
  u: local-block-score@theory-9.4.3-p6
  J: local-weighted-misfit@theory-9.4.1-p45
  b: local-number-of-blocks@theory-9.4.3-p6
  j: local-block-index@theory-9.4.3-p6
description: Split one high hour between two sources, test the split with a tracer kept out of the fit, and find out how often a short record was really high.
---

# 9.4 Receptor models and concentration statistics

<a id="theory-9.4"></a>
<a id="theory-9.4-fig1"></a>
![A level balance holds two equal stacks, each totaling 40 µg m⁻³. The left stack is 30 from source A and 10 from source B. The right stack is 20 from each. The total alone cannot show which split is right.](../../images/receptor-models/toc.svg)

<a id="theory-9.4-p1"></a>
[Section 9.3](transport-models.md#theory-9.3.3-p22) followed smoke from its source to a monitor. Now work back from a single hour at the monitor. In this synthetic example, call an hour high if its mean exceeds 25 µg m⁻³. This limit is illustrative. The monitor reads 40, and two accounts fit the total. In account 1, A supplies 30 and B supplies 10. In account 2, each supplies 20. **Would the hour still be high if A contributed half as much and B stayed the same?** The first account leaves exactly 25, the second 30. Both sources contain two measured species in known proportions. One, the *marker*, separates the accounts by only one measurement standard deviation. We keep the other, the *tracer*, out of the fit. It separates them by ten. Even then, a small error can tip the answer at 25. To ask how often the air was high, we need a different kind of evidence, a record of totals over time.

## Knowledge graph

<a id="theory-9.4-fig2"></a>
![The record has 84 of 192 hours and 3 of 8 daily means above 25 µg m⁻³. At a total of 40, the 30/10 and 20/20 splits predict marker readings of 8.2 and 8.0, one measurement SD apart. Their tracer readings of 6 and 8 are ten SDs apart. Halving A leaves 25 and 30 respectively.](../../images/receptor-models/graph.svg)

<a id="theory-9.4-p2"></a>
Two questions start from the high hour in the center of the map. The lower left panel uses its chemistry to ask which source supplied the mass. There the two splits predict marker readings one standard deviation apart and tracer readings ten apart. The arrow along the bottom carries that result to the lower right panel, where a tracer reading of 6.0 µg m⁻³ favors the split that falls to 25 when A is halved. Marker and tracer together put that remaining total at 25 ± 0.5, so whether the hour would stay high is still open. The upper panels follow the total through the other hours to ask how often the air was high. Our hour starts the outlined six-hour stretch on day 2 of an eight-day record. It counts among the 84 high hours, while its day averages 17.5 and is not counted on the right. A better tracer sharpens the first answer and adds no days to the record. More days of totals can help estimate the frequency, but they leave this hour’s split where it was.

<a id="theory-9.4.1"></a>
## 9.4.1 Source mixtures and identifiability

<a id="theory-9.4.1-p1"></a>
A *receptor model* starts from the composition of the air at the monitor. If we know what fraction of each source’s mass is a given species, we can add up the species that any mixture would bring. The method that solves this sum for the source amounts is called *chemical mass balance*. It assumes that the *profiles*, the lists of mass fractions, represent the local sources, that every major primary source is included and that the fitted species survive the trip unchanged [[1]](#belis "Belis et al. (2019) · pp. 58–59 · Known profiles, stable species and all major primary sources included.").

<a id="theory-9.4.1-p2"></a>
Let $M$ be the total particle mass concentration, and let $S_\text{A}$ and $S_\text{B}$ be the contributions of the two sources, all in µg m⁻³ for the same air volume and size range. We take $M=40$ as exact and assume no other source or background. A marker species makes up a fraction $f_\text{A}=0.21$ of A’s mass and $f_\text{B}=0.19$ of B’s. Its measured concentration $m$ is 8.2 µg m⁻³. The error $\varepsilon$ is independent and Gaussian, with zero mean and a standard deviation (SD) $\sigma=0.2$ µg m⁻³. Known fractions multiply unknown amounts [[2]](#chow "Chow et al. (2007) · p. 1743, Eq. 1 · Ambient species as a sum of profile fractions times source contributions, plus a residual.").

<a id="theory-9.4.1-eq1"></a>
[Equation 9.4.1.1](#theory-9.4.1-eq1) · Two sources, one total and one marker

$$
\begin{aligned}
M&=S_\text{A}+S_\text{B},\\
m&=f_\text{A}S_\text{A}+f_\text{B}S_\text{B}+\varepsilon .
\end{aligned}
$$

<a id="theory-9.4.1-p3"></a>
Try both accounts by hand. The first predicts 0.21 × 30 + 0.19 × 10 = 8.2 µg m⁻³ of marker. The second predicts 8.0. Moving 10 µg m⁻³ of mass from A to B changes the reading by only 0.2, the size of the measurement SD. The *contrast* between the fractions, 0.02, carries the information, however large the fractions themselves are. A split is *identifiable* if no other split would give the same noise-free readings. Any nonzero contrast achieves that here, but a small one leaves the split hard to measure. Eliminate $S_\text{B}$ to see how that contrast controls the estimate $\hat S_\text{A}$ and its SD, $\sigma_\text{A}$.

<a id="theory-9.4.1-eq2"></a>
[Equation 9.4.1.2](#theory-9.4.1-eq2) · A small contrast magnifies a small error

$$
\begin{aligned}
\hat S_\text{A}&=\frac{m-f_\text{B}M}{f_\text{A}-f_\text{B}}=30,\\
\sigma_\text{A}&=\frac{\sigma}{\lvert f_\text{A}-f_\text{B}\rvert}=10 .
\end{aligned}
$$

<a id="theory-9.4.1-p4"></a>
The marker gives an estimate of 30 ± 10 µg m⁻³ for A, where ± gives one SD. This SD is *conditional*. It says how far the estimate would scatter if we measured this one hour again and again, with the total and the profiles exactly right. If A really contributes 30, about 16% of those repeats would put A above 40 and B below zero. Nothing in the fit keeps the amounts positive, so its scatter can extend past the physically possible range of 0 to 40.

<details class="theory-proof">
<summary>Show full derivation · The split, its SD and a shifted profile (Equations 9.4.1.3–9.4.1.4)</summary>

<a id="theory-9.4.1-p5"></a>
Put $S_\text{B}=M-S_\text{A}$ into the second line of [Equation 9.4.1.1](#theory-9.4.1-eq1) and collect the terms in $S_\text{A}$.

<a id="theory-9.4.1-eq3" tabindex="-1"></a>
[Equation 9.4.1.3](#theory-9.4.1-eq3) · One unknown and one reading

$$
\begin{aligned}
m-f_\text{B}M&=(f_\text{A}-f_\text{B})\,S_\text{A}+\varepsilon,\\
\hat S_\text{A}&=S_\text{A}+\frac{\varepsilon}{f_\text{A}-f_\text{B}} .
\end{aligned}
$$

<a id="theory-9.4.1-p6"></a>
The estimate is the truth plus the reading error divided by the contrast. Its SD is therefore $\sigma/\lvert f_\text{A}-f_\text{B}\rvert=0.2/0.02=10$. Since $M$ is fixed, B has the same SD and its errors are exactly opposite. If the fractions are equal, the first line no longer contains $S_\text{A}$ and no split can be found.

<a id="theory-9.4.1-p7"></a>
Now hold the readings fixed and let both assumed fractions be too large by $\delta$. The contrast stays the same while the numerator changes.

<a id="theory-9.4.1-eq4" tabindex="-1"></a>
[Equation 9.4.1.4](#theory-9.4.1-eq4) · Both fractions shifted together

$$
\begin{aligned}
\hat S_\text{A}(\delta)&=\frac{m-(f_\text{B}+\delta)M}{f_\text{A}-f_\text{B}}\\
&=\hat S_\text{A}(0)-\frac{\delta M}{f_\text{A}-f_\text{B}} .
\end{aligned}
$$

<a id="theory-9.4.1-p8"></a>
With $\delta=0.005$ the shift is 0.005 × 40/0.02 = 10 µg m⁻³. The same algebra shows how much rests on the total. Raising $M$ by 1 µg m⁻³ at a fixed reading moves the estimate of A by $-f_\text{B}/(f_\text{A}-f_\text{B})=-9.5$.

</details>

### Does a large share make a good marker?

<a id="theory-9.4.1-p9"></a>
Measured profiles show the same difference between a large fraction and a useful one. Compare two composite profiles used for Fresno, California, given as a percent of emitted PM2.5 with the SDs of the composite profiles [[2]](#chow "Chow et al. (2007) · Table 1, p. 1744, and p. 1746 · Gasoline vehicle and hardwood combustion profiles, with standard deviations of the composites.").

| Species | Gasoline vehicles, % | Hardwood burning, % |
| --- | ---: | ---: |
| Organic carbon | 58.8 ± 21.6 | 58.3 ± 4.7 |
| Water-soluble potassium | 0.070 ± 0.068 | 2.94 ± 0.33 |

<a id="theory-9.4.1-p10"></a>
Here the SD describes variation in the source profiles. The earlier 0.2 µg m⁻³ described measurement noise at the monitor. The two organic carbon values differ by 0.44 percentage points before rounding, far less than either SD, so organic carbon says almost nothing about which source you have. Its large share is not the problem. With equal measurement SDs and exact profiles, fractions of 0.80 and 0.55 would separate two sources far better than our 0.21 and 0.19. Potassium is a small share of either, yet the hardwood mean is about 40 times the gasoline mean. The gasoline SD is almost as large as its mean, so treat that ratio cautiously. The potassium contrast helps separate this pair. Whether it separates your sources depends on what else is in the air, because softwood smoke and road dust in the same table contain potassium too.

### Predict a species before you look at it

<a id="theory-9.4.1-p11"></a>
Return to A and B. A second species, the *tracer*, makes up $g_\text{A}=0.10$ of A’s mass and $g_\text{B}=0.30$ of B’s. Its concentration $y$ was measured with the same SD of 0.2 µg m⁻³ and an independent error. We kept it out of the fit. Write down what the fitted split predicts, with an SD that counts the uncertain split as well as the new measurement.

<a id="theory-9.4.1-eq5"></a>
[Equation 9.4.1.5](#theory-9.4.1-eq5) · Predict the withheld tracer

$$
\begin{aligned}
\hat y&=g_\text{A}\hat S_\text{A}+g_\text{B}(M-\hat S_\text{A})=6.0,\\
\sigma_\text{pred}^2&=(g_\text{A}-g_\text{B})^2\sigma_\text{A}^2+\sigma^2\\
&=4.00+0.04 .
\end{aligned}
$$

<a id="theory-9.4.1-p12"></a>
The prediction is 6.0 ± 2.01 µg m⁻³. This block repeats the fit and the prediction. It runs on its own.

```python
import numpy as np

# Benchmark hour: mass concentrations in µg m⁻³, sources ordered A, B.
total_mass = 40.0  # treated as exact
marker_fraction = np.array([0.21, 0.19])
tracer_fraction = np.array([0.10, 0.30])
measured_marker = 8.2
measurement_sd = 0.2


def fit_source_a(reading, fraction):
    """Return source-A mass and its conditional SD when B = total - A."""
    contrast = fraction[0] - fraction[1]
    if contrast == 0:
        raise ValueError("Equal fractions cannot identify a split")
    source_a = (reading - fraction[1] * total_mass) / contrast
    return source_a, measurement_sd / abs(contrast)


# 1. Fit the marker only, then predict the tracer before opening it.
marker_a, marker_a_sd = fit_source_a(measured_marker, marker_fraction)
predicted_tracer = tracer_fraction @ [marker_a, total_mass - marker_a]
tracer_contrast = tracer_fraction[0] - tracer_fraction[1]
predictive_sd = np.hypot(tracer_contrast * marker_a_sd, measurement_sd)
print(f"marker fit: A = {marker_a:.1f} ± {marker_a_sd:.1f}")
print(f"tracer prediction: {predicted_tracer:.1f} ± {predictive_sd:.2f}")
```

```text
marker fit: A = 30.0 ± 10.0
tracer prediction: 6.0 ± 2.01
```

<a id="theory-9.4.1-p13"></a>
Now open the tracer. It reads 6.0. What that tells us depends on what we compare it with. The next block sets the two *fixed* accounts from the opening against both readings, then combines the marker and the tracer into one estimate. Run it after the first.

```python
measured_tracer = 6.0  # µg m⁻³, opened after prediction
# Compare the fixed splits 30/10 and 20/20 with both readings.
for source_mass in np.array([[30.0, 10.0], [20.0, 20.0]]):
    marker_gap = measured_marker - marker_fraction @ source_mass
    tracer_gap = measured_tracer - tracer_fraction @ source_mass
    print(f"A/B = {source_mass[0]:.0f}/{source_mass[1]:.0f}: "
          f"marker {marker_gap / measurement_sd:+z.1f} SD, "
          f"tracer {tracer_gap / measurement_sd:+z.1f} SD")

# Combine the two independent estimates.
tracer_a, tracer_a_sd = fit_source_a(measured_tracer, tracer_fraction)
weights = np.array([marker_a_sd, tracer_a_sd]) ** -2
joint_a = weights @ [marker_a, tracer_a] / weights.sum()
print(f"joint fit: A = {joint_a:.1f} ± {weights.sum() ** -0.5:.3f}")
```

```text
A/B = 30/10: marker +0.0 SD, tracer +0.0 SD
A/B = 20/20: marker +1.0 SD, tracer -10.0 SD
joint fit: A = 30.0 ± 0.995
```

<a id="theory-9.4.1-p14"></a>
The marker leaves the 20/20 account just 1 SD away. The tracer puts it 10 SD away. That account is *fixed*. We stated its amounts without using the readings, so its prediction has no fitting error and only the measurement SD of 0.2 counts. The *fitted* split came from the marker and carries that reading’s error, so its prediction is uncertain by 2.01. The tracer read exactly what the marker fit predicted, and that residual is zero. To see how weak a test this is, suppose the tracer had read 8.0 instead.

| Tracer reading | Compared with | Predicted | Gap | SD of the gap | Gap in SDs |
| --- | --- | ---: | ---: | ---: | ---: |
| 6.0, observed | Fixed 20/20 | 8.0 | −2.0 | 0.20 | −10.0 |
| 6.0, observed | Marker fit | 6.0 | 0.0 | 2.01 | 0.0 |
| 8.0, supposed | Fixed 30/10 | 6.0 | +2.0 | 0.20 | +10.0 |
| 8.0, supposed | Marker fit | 6.0 | +2.0 | 2.01 | +1.0 |

<a id="theory-9.4.1-p41"></a>
Readings, predictions and gaps are in µg m⁻³. In the last two rows the same gap of 2 rules out a fixed account and leaves the marker fit standing. **The tracer strongly separates two stated accounts and only weakly tests the marker fit.** Say which comparison you made. The observed readings match the first account exactly because we built them without noise.

<a id="theory-9.4.1-p32"></a>
Particula’s [experimental design tools](../../guide/experimental-design.md) can score a withheld species too. This program returns to the marker-only fit and the supposed tracer reading of 8.0. It fits A with B equal to the total minus A, and the mask passed as `heldout` keeps the tracer out. It runs on its own.

```python
import numpy as np
from particula import experimental_design as ed


def species(marker, tracer):
    """A single sample with two species in micrograms per cubic meter."""
    return ed.Signals(
        [0], ("marker", "tracer"), ("ug m^-3", "ug m^-3"),
        [[marker, tracer]],
    )


def mixture(parameters):
    source_a = parameters[0]
    source_b = 40.0 - source_a
    return species(
        0.21 * source_a + 0.19 * source_b,
        0.10 * source_a + 0.30 * source_b,
    )


# Alternative reading of 8.0. Fit only the marker.
fit = ed.fit_observations(
    species(8.2, 8.0), {"mix": mixture},
    starts=[[20.0]], bounds=([0.0], [40.0]),
    covariance=np.eye(2) * 0.2**2,
    heldout=np.array([[False, True]]),
)["mix"]
estimated_a = fit.parameters[0]
variance_a = fit.parameter_covariance[0, 0]
prediction = 0.10 * estimated_a + 0.30 * (40.0 - estimated_a)
variance = 0.2**2 + (0.10 - 0.30)**2 * variance_a
print(f"A: {estimated_a:.1f} ± {np.sqrt(variance_a):.1f} µg m⁻³")
print(f"Fixed parameters: {fit.heldout_score:.3f}")
print(f"With fit uncertainty: {(8.0 - prediction)**2 / (2 * variance):.3f}")
```

```text
A: 30.0 ± 10.0 µg m⁻³
Fixed parameters: 50.000
With fit uncertainty: 0.495
```

<a id="theory-9.4.1-p43"></a>
Both scores are half of a squared standardized gap, and both use the gap of 2 from the prediction of 6.0. Particula’s `heldout_score` holds the fitted split fixed, which gives $(2/0.2)^2/2=50$. The last line adds the uncertainty of the split and gives $2^2/(2\times4.04)\approx0.495$ by [Equation 9.4.1.5](#theory-9.4.1-eq5). It asks how surprising the reading is when the marker fit itself can vary.

<a id="theory-9.4.1-p44"></a>
Three conditions stand behind the ± 10. The measurement SDs are fixed at 0.2 and independent, and the misfit does not rescale them. The total and profiles are exact. The bounds keep A between 0 and 40 µg m⁻³, and the estimate of 30 lies inside them, so it agrees with [Equation 9.4.1.2](#theory-9.4.1-eq2). The SD describes the fit near 30 and ignores the bounds. If the estimate lands on a bound, Particula returns no covariance and the last score cannot be computed this way.

<a id="theory-9.4.1-p15"></a>
Back at the observed reading of 6.0, the tracer gives its own estimate of A, 30 ± 1 µg m⁻³. To combine it with the marker’s 30 ± 10, weight each by the inverse of its variance, 1/100 for the marker and 1 for the tracer. The tracer gets 100 of the 101 parts of statistical weight, and the joint estimate is 30 ± 0.995 µg m⁻³. Here the two estimates agree, so any weights would have given 30.

<a id="theory-9.4.1-p33"></a>
Suppose the tracer had read 6.8 instead, with the marker still at 8.2. The weights then matter.

| Used in the estimate | Calculation | A, µg m⁻³ |
| --- | --- | ---: |
| Marker, 8.2 | (8.2 − 0.19 × 40)/0.02 | 30 ± 10 |
| Tracer, 6.8 | (6.8 − 0.30 × 40)/(−0.20) | 26 ± 1 |
| Both | (1 × 30 + 100 × 26)/101 | 26.04 ± 0.995 |

<a id="theory-9.4.1-p34"></a>
The joint SD is unchanged, because it depends on the contrasts and the noise and not on what the instruments read. Is a gap of 4 between the estimates too large? The reading is 0.8 above the fitted prediction of 6.0, which is 0.4 prediction SD, so marker and tracer are compatible. The fixed accounts fare worse. The reading is 4 measurement SDs above the 30/10 prediction and 6 below the 20/20 one. Neither stated account fits, and a split between them does. To see this, set `measured_tracer = 6.8` in the second block and run it again. It prints the joint estimate to one decimal, as 26.0. Once the tracer has joined the fit, it is no longer an independent test. The misfit left in the joint fit is the same 0.4 SD discrepancy, so do not count it as a second check.

<a id="theory-9.4.1-p42"></a>
What if the prediction fails badly? Had the tracer read 12.0, it would miss the fitted prediction by 3.0 prediction SDs. The tracer alone would give A as 0 ± 1, against 30 ± 10 from the marker. The formula would still return a joint value of 0.30 ± 0.995, and that small SD carries no warning of the conflict. Do not report the joint value yet. Recheck both readings and their SDs, then the total, the profiles and the source list. Until you find the cause, report the two estimates separately and leave the split unresolved.

<a id="theory-9.4.1-p35"></a>
The two measurements have equal noise here, so the contrast determines their relative weights. If the marker fractions had been 0.30 and 0.10, the reading would have been 10.0 and the marker by itself would have given 30 ± 1. If both had been 0.20, every split would give 8.0 and no number of repeats would help.

<details class="theory-proof">
<summary>Show full derivation · Prediction error and the joint estimate (Equations 9.4.1.6–9.4.1.7)</summary>

<a id="theory-9.4.1-p16"></a>
Return to the original marker fractions, 0.21 and 0.19. Write $\varepsilon_y$ for the tracer’s own error. Subtract the prediction in [Equation 9.4.1.5](#theory-9.4.1-eq5) from the reading and use [Equation 9.4.1.3](#theory-9.4.1-eq3) for the error in $\hat S_\text{A}$.

<a id="theory-9.4.1-eq6" tabindex="-1"></a>
[Equation 9.4.1.6](#theory-9.4.1-eq6) · Two independent errors in one comparison

$$
\begin{aligned}
y-\hat y&=\varepsilon_y-(g_\text{A}-g_\text{B})(\hat S_\text{A}-S_\text{A})\\
&=\varepsilon_y+10\,\varepsilon .
\end{aligned}
$$

<a id="theory-9.4.1-p17"></a>
Both errors have an SD of 0.2, so the variance is $0.04+100\times0.04=4.04$ µg² m⁻⁶. A fixed account has no fitted error, and only $\varepsilon_y$ remains. After the comparison, use [Equation 9.4.1.2](#theory-9.4.1-eq2) with the tracer’s numbers to get a second estimate of A. Call the two estimates $\hat S_\text{marker}$ and $\hat S_\text{tracer}$, with SDs of 10 and 1. Give the marker a weight $w$ and the tracer $1-w$, so that the weighted mean stays centered on the truth. With an exact total their errors are independent, and the variances add.

<a id="theory-9.4.1-eq7" tabindex="-1"></a>
[Equation 9.4.1.7](#theory-9.4.1-eq7) · Combine marker and tracer

$$
\begin{aligned}
\hat S_\text{joint}&=w\hat S_\text{marker}+(1-w)\hat S_\text{tracer},\\
\sigma_\text{joint}^2&=10^2w^2+1^2(1-w)^2,\\
w&=\frac{1/10^2}{1/10^2+1/1^2}=\frac{1}{101},\\
\frac{1}{\sigma_\text{joint}^2}&=\frac{1}{10^2}+\frac{1}{1^2}=1.01,\\
\sigma_\text{joint}&=0.995 .
\end{aligned}
$$

<a id="theory-9.4.1-p36"></a>
The third line is the weight that makes the second line smallest, where $100w=1-w$. For estimates of 30 and 26 the first line gives $(30+100\times26)/101=26.04$.

</details>

### Would half of A clear the limit?

<a id="theory-9.4.1-p18"></a>
Halve A’s contribution at the monitor and hold B fixed. What remains is $40-S_\text{A}/2$, which drops to 25 or less only if A supplied at least 30. With the total exact, the SD of what remains is half the SD of A.

| Account | Marker | Tracer | Total | Total left with half of A | Above 25? |
| --- | ---: | ---: | ---: | ---: | --- |
| A 30, B 10 | 8.2 | 6.0 | 40 | 25 | No |
| A 20, B 20 | 8.0 | 8.0 | 40 | 30 | Yes |

<a id="theory-9.4.1-p19"></a>
All amounts are in µg m⁻³. The marker alone leaves 25 ± 5 and the joint fit leaves 25 ± 0.5. The second is ten times sharper, yet neither settles the question. If the truth is exactly 30, symmetric errors put half of all repeated estimates on each side of the limit. With the stated profiles the 6.0 reading ruled out the fixed 20/20 account, but it cannot turn an estimate on the boundary into a firm yes or no. Had the tracer read 6.8, the joint fit would leave 26.98 ± 0.50, about four SDs above the limit, and the hour would still be high under the same assumptions. Report the remaining total and its SD along with the verdict. This is arithmetic for one hour at one place. It does not predict what a change in emissions would do.

### What the fit takes for granted

<a id="theory-9.4.1-p39"></a>
Start with the total, which we took as exact. Both estimates of A use it. Suppose the mass monitor had read 41 and the marker still read 8.2 and the tracer still read 6.0. Keep the original weights for this comparison.

| Total used | A from marker | A from tracer | A from both | Total left with half of A |
| ---: | ---: | ---: | ---: | ---: |
| 40 | 30.0 | 30.0 | 30.00 | 25.00 |
| 41 | 20.5 | 31.5 | 31.39 | 25.30 |

<a id="theory-9.4.1-p40"></a>
All amounts are in µg m⁻³. The joint estimate shifts by 1.39, more than its quoted SD of 0.995. That SD is conditional on the total and leaves this shift out. One error in the total also pushes the marker estimate down and the tracer estimate up *together*. Their errors are then correlated, with a negative covariance, and the independent weighting above no longer applies. See [how the shared total changes the weights](#theory-9.4.1-p37).

<a id="theory-9.4.1-p47"></a>
With a real mass monitor, fit the total as a third reading with its own error. Suppose that error is independent with an SD of 1 µg m⁻³. Choose A and B to fit the total, marker and tracer together, giving each reading a weight of one over its variance.

| Total reading | A | B | Fitted total | Fitted total left with half of A |
| ---: | ---: | ---: | ---: | ---: |
| 40 | 30.00 ± 1.37 | 10.00 ± 1.03 | 40.00 ± 0.67 | 25.00 ± 0.54 |
| 41 | 30.63 ± 1.37 | 9.82 ± 1.03 | 40.45 ± 0.67 | 25.14 ± 0.54 |

<a id="theory-9.4.1-p48"></a>
All amounts are in µg m⁻³. Halving the SD of A no longer works. It would give 0.68, but that shortcut needs an exact total, where any error in A is matched by an opposite error in B. Now B has its own SD, and what remains is $S_\text{A}/2+S_\text{B}$ with both amounts fitted. Their errors partly cancel, which leaves an SD of 0.54.

<a id="theory-9.4.1-p49"></a>
Use the fitted total too. When the monitor reads 41, the two species pull the fitted total down to 40.45. Subtracting half of the fitted A from the raw 41 instead gives 25.68 ± 0.91, a different and less precise estimate. The fitted 25.14 ± 0.54 is only about a quarter of an SD above the limit, so the answer for half of A stays open.

<details class="theory-proof">
<summary>Show full derivation · A shared total and the three-reading fit (Equations 9.4.1.8–9.4.1.10)</summary>

<a id="theory-9.4.1-p37" tabindex="-1"></a>
**Two estimates that share a total.** Both estimates use the same $M$. Raising it by 1 µg m⁻³ at fixed readings moves the marker estimate by $-0.19/0.02=-9.5$ and the tracer estimate by $-0.30/(-0.20)=+1.5$. With the original weights of 1/101 and 100/101, the joint estimate moves by $(-9.5+100\times1.5)/101=+1.39$. Now give the total an independent error with an SD of 1 µg m⁻³. The two variances grow to $100+9.5^2=190.25$ and $1+1.5^2=3.25$, and the shared error adds a covariance of $-9.5\times1.5=-14.25$.

<a id="theory-9.4.1-p38"></a>
Keep the old weights and the variance of the joint estimate is $100/101+(140.5/101)^2\approx2.93$, an SD of 1.71. Minimizing again with the covariance included moves the marker’s weight to $(3.25+14.25)/222=0.079$, where $222=190.25+3.25+2\times14.25$. The variance is then $(190.25\times3.25-14.25^2)/222=1.87$, an SD of 1.37. Leaving out the covariance would treat one error in the total as two unrelated ones and report 1.79.

<a id="theory-9.4.1-p45"></a>
**One fit to three readings.** The same answer for A comes from fitting all three readings at once, and this route also gives B. Let $M$ now be the total’s reading, with an SD of $\sigma_M=1$ µg m⁻³. The best amounts minimize the weighted misfit $J$, the sum of squared gaps, each divided by its variance.

<a id="theory-9.4.1-eq8" tabindex="-1"></a>
[Equation 9.4.1.8](#theory-9.4.1-eq8) · Misfit of three readings

$$
\begin{aligned}
J&=(M-S_\text{A}-S_\text{B})^2/\sigma_M^2\\
&\quad+(m-f_\text{A}S_\text{A}-f_\text{B}S_\text{B})^2/\sigma^2\\
&\quad+(y-g_\text{A}S_\text{A}-g_\text{B}S_\text{B})^2/\sigma^2 .
\end{aligned}
$$

<a id="theory-9.4.1-p50"></a>
The weights are $1/\sigma_M^2=1$ and $1/\sigma^2=25$, both in (µg m⁻³)⁻², so $J$ has no units. Set its slope with respect to each amount to zero. For example, the first coefficient is $1+25(0.21^2+0.10^2)=2.3525$.

<a id="theory-9.4.1-eq9" tabindex="-1"></a>
[Equation 9.4.1.9](#theory-9.4.1-eq9) · Two linear equations for the two amounts

$$
\begin{aligned}
2.3525\,\hat S_\text{A}+2.7475\,\hat S_\text{B}&=M+25(0.21m+0.10y),\\
2.7475\,\hat S_\text{A}+4.1525\,\hat S_\text{B}&=M+25(0.19m+0.30y) .
\end{aligned}
$$

<a id="theory-9.4.1-p51"></a>
With $M=41$, $m=8.2$ and $y=6.0$ µg m⁻³ the right sides are 99.05 and 124.95 (µg m⁻³)⁻¹. The determinant of the coefficients is $2.3525\times4.1525-2.7475^2=2.22$ (µg m⁻³)⁻⁴. Solving gives 30.63 for A and 9.82 for B, both in µg m⁻³. Because each weight is one over a variance, inverting the coefficients gives the variances and covariance of the estimates in µg² m⁻⁶. They are $4.1525/2.22=1.8705$ for A, $2.3525/2.22=1.0597$ for B and $-2.7475/2.22=-1.2376$ for the pair. The SD of A is again 1.37. Now combine them for the total left with half of A.

<a id="theory-9.4.1-eq10" tabindex="-1"></a>
[Equation 9.4.1.10](#theory-9.4.1-eq10) · Total left with half of A

$$
\begin{aligned}
\hat S_\text{left}&=\tfrac12\hat S_\text{A}+\hat S_\text{B}=25.14,\\
\sigma_\text{left}^2&=\tfrac14\sigma_\text{A}^2+\sigma_\text{B}^2+\text{cov}\\
&=0.4676+1.0597-1.2376\\
&=0.2897,\\
\sigma_\text{left}&=0.54 .
\end{aligned}
$$

<a id="theory-9.4.1-p52"></a>
The covariance enters once because $2\times\tfrac12=1$. None of the variances depends on the readings. A total reading of 40 therefore gives the same SDs, with 25.00 left.

</details>

<a id="theory-9.4.1-p20"></a>
Next, the profiles. Return to a total of 40, raise both marker fractions by 0.005 and leave the readings alone. The marker-only estimate for A falls by 0.005 × 40/0.02 = 10, from 30 to 20 µg m⁻³, a shift as large as its SD. [Equation 9.4.1.4](#theory-9.4.1-eq4) gives the shift for any common change in the fractions. The fit with the wrong fractions then predicts 8.0 for the tracer, and a reading of 6.0 misses by only 1.0 prediction SD. Averaging repeated marker measurements preserves this bias but can expose it. With 25 independent measurements of the same sample averaging 8.2, the marker’s contribution to the prediction SD falls from 2 to 0.4. Against one independent tracer reading, the same gap of 2 is now $2/\sqrt{0.4^2+0.2^2}=4.47$ prediction SDs.

<a id="theory-9.4.1-p31"></a>
With one reading of each species, the wrong marker fractions move the joint estimate of A by only 0.1 because the tracer carries almost all the weight. Check the tracer profile too. Keep the original marker fractions but change B’s tracer fraction from 0.30 to 0.20. The 20/20 account now predicts exactly the 6.0 we measured. Make both changes at once and 20/20 also fits the marker, since 0.215 × 20 + 0.195 × 20 = 8.2. That account matches all three readings exactly, yet halving A would leave 30. No number of repeats on this sample could reject it. Only independent evidence on the local profiles could.

<a id="theory-9.4.1-p21"></a>
A perfect fit does not show that the list of sources is complete either. Add a third source whose profile is an even blend of A and B. Take $q$ from each of them and give $2q$ to the newcomer, as in [Equation 9.4.1.11](#theory-9.4.1-eq11). For $q$ from 0 to 10 µg m⁻³ the total, the marker and the tracer stay exactly the same, while A’s share falls from 75% to as little as 50%. At that endpoint A supplies 20, B supplies zero and the third source supplies 20. Halving A alone leaves 30, above the limit, despite the same tracer reading of 6. When profiles are nearly alike, the usual remedies are to combine them or to drop one [[1]](#belis "Belis et al. (2019) · p. 54 · Similar profiles are combined, or one is dropped."). A trustworthy sum is often more useful than an unreliable split.

<a id="theory-9.4.1-p22"></a>
Omitting species can also mislead a fit. For winter averages from midnight to 05:00 in Fresno, one trial left out both the organic species and the cooking source. It gave gasoline vehicles 30 ± 7 µg m⁻³, and the fitted contributions from diesel and softwood burning fell to zero. With the organic species restored, still without cooking, gasoline fell to 2.4 ± 1.4. The trial that gave 30 had a lower reported chi-square, 0.4 against 1.2. The two trials fit different sets of species, so the smaller number alone cannot rank the explanations. The authors judged it unrealistic [[2]](#chow "Chow et al. (2007) · Table 4 and text, p. 1748, cases 7 and 8 · A close fit with an unrealistic gasoline contribution."). Good fit statistics are necessary, yet they do not guarantee realistic contributions [[2]](#chow "Chow et al. (2007) · p. 1743 · Acceptable performance measures do not guarantee realistic contributions.").

### When the profiles are unknown too

<a id="theory-9.4.1-p23"></a>
So far we supplied the profiles. With many samples, *factor analysis* can estimate both the profiles and the contributions from the data. *Positive matrix factorization* is a common form, which looks for non-negative factors. The price is a new ambiguity. Several pairs of profiles and contributions can reproduce the same data, and requiring positive numbers does not generally leave just one [[1]](#belis "Belis et al. (2019) · pp. 63 and 65 · Many mathematically correct factorizations, and non-negativity alone not generally sufficient."). Known profiles leave us asking how much of each source there was. Unknown ones also leave us asking what the factors are. A factor is a pattern in the data, and giving it a source’s name is a judgment that needs outside evidence.

<details class="theory-proof">
<summary>Show full derivation · Two changes that no fit can see (Equations 9.4.1.11–9.4.1.12)</summary>

<a id="theory-9.4.1-p24"></a>
**Known profiles, extra source.** Let source C contain the average of the A and B fractions, 0.20 for both species. Move $q$ out of each original source.

<a id="theory-9.4.1-eq11" tabindex="-1"></a>
[Equation 9.4.1.11](#theory-9.4.1-eq11) · A blended source leaves the marker unchanged

$$
\begin{aligned}
m&=f_\text{A}(30-q)+f_\text{B}(10-q)\\
&\quad+\tfrac12(f_\text{A}+f_\text{B})\,2q\\
&=30f_\text{A}+10f_\text{B} .
\end{aligned}
$$

<a id="theory-9.4.1-p25"></a>
Every term in $q$ cancels. The same happens for the tracer, for the total and for any other species that C blends evenly.

<a id="theory-9.4.1-p26"></a>
**Unknown profiles.** Replace A’s profile by nine parts A and one part B, and leave B’s alone. Primes mark the new factor and its partner.

<a id="theory-9.4.1-eq12" tabindex="-1"></a>
[Equation 9.4.1.12](#theory-9.4.1-eq12) · Another pair of factors for the same data

$$
\begin{aligned}
f_\text{A}'&=0.9f_\text{A}+0.1f_\text{B},\\
S_\text{A}'&=S_\text{A}/0.9,\\
S_\text{B}'&=S_\text{B}-S_\text{A}/9 .
\end{aligned}
$$

<a id="theory-9.4.1-p27"></a>
Our hour becomes 33.3 and 6.7 µg m⁻³, with the same marker, tracer and total. If A is positive and B is more than one ninth of A in every sample, both new contributions stay positive, so positivity does not choose between the pairs. A sample with A and no B would exclude this one.

</details>

<a id="theory-9.4.1-p28"></a>
Two common checks on a factor solution answer different questions. Neither gives a factor its name.

| | Bootstrap | Displacement |
| --- | --- | --- |
| What changes | Samples are redrawn with replacement and the factors are fitted again | One profile value is moved and the rest are fitted again, until the misfit rises by a chosen amount |
| What it probes | Dependence on which samples were in the record | How far factors can trade off and still fit |
| Main weakness | Covers only part of the trade-off between factors | Too narrow if the data errors are understated or correlated |

<a id="theory-9.4.1-p29"></a>
Use them together, since each misses something the other sees [[1]](#belis "Belis et al. (2019) · pp. 150–153 · What bootstrap and displacement cover, and their limits."). The rise in misfit during displacement is the displaced value minus the best one, so it is never negative if the best fit was found [[3]](#paatero "Paatero et al. (2014) · p. 786, Eqs. 6–7 · The change in misfit relative to the optimum, and its ceiling.").

<a id="theory-9.4.1-p30"></a>
Return to the hour when the monitor read 40. The source split may be uncertain, but that hour still counts as high. How often do such hours occur?

<a id="theory-9.4.2"></a>
## 9.4.2 Sampling distributions

<a id="theory-9.4.2-p1"></a>
The tracer reduced the SD of our estimate for A from 10 to about 1 µg m⁻³ for one hour. Now look at how the total itself varies from hour to hour. That spread is a property of the air, and a perfect instrument would still see it. This part counts it with hourly values, daily means and daily maxima from one record. How much those counts might vary between records comes in [§9.4.3](#theory-9.4.3). Before counting, choose an averaging time. Reported concentrations usually refer to a fixed averaging time [[4]](#sp "Seinfeld & Pandis (2016) · §26.5, p. 1072 · Concentration as a random variable with a fixed averaging time.").

<a id="theory-9.4.2-p2"></a>
Our record has eight days of hourly totals. Each day is four six-hour stretches at either 10 or 40 µg m⁻³, and the hour we split is the first high one, beginning at 18:00 on day 2. Let $x_h$ be the value of $M$ in hour $h$ of one day (counting from 1 at midnight, so $x_{19}=40$ on day 2), and let $k$ be the number of its hours at 40. The daily mean $\bar x$ follows directly.

<a id="theory-9.4.2-eq1"></a>
[Equation 9.4.2.1](#theory-9.4.2-eq1) · From high hours to a high day

$$
\bar x=\frac{1}{24}\sum_{h=1}^{24}x_h=10+\frac{30k}{24} .
$$

<a id="theory-9.4.2-p3"></a>
A daily mean exceeds 25 only when more than 12 hours are high. Day 8 has exactly 12. Its mean is 25, and we count only values *above* the limit, so it does not qualify. Before reading on, use the figure to count the high hours, the high daily means and the days with at least one high hour. The code after the figure checks your counts, then starts the 24-hour average at each hour of the day.

<a id="theory-9.4.2-fig1"></a>
![Two panels on one eight-day time axis with a limit of 25 µg m⁻³. In the top panel, hourly totals are 10 or 40, and 84 of 192 hours are above the limit, in unbroken stretches of 6, 48 and 30 hours. In the bottom panel, the daily means are 10, 17.5, 32.5, 40, 17.5, 10, 32.5 and 25, so 3 of 8 are above the limit. Day 8 equals it and is not counted.](../../images/receptor-models/windows.svg)

**Figure 9.4.2.1.** The same air gives two different fractions above 25 µg m⁻³. Dark bars are above the limit. The synthetic hourly totals (top) are high for 84 of 192 hours, in three unbroken stretches. The daily means (bottom) are high on 3 of 8 days. Day 2 has six high hours and a low mean. Day 8 equals the limit and is not counted. See [Equation 9.4.2.1](#theory-9.4.2-eq1).

```python
import numpy as np

# Eight days of four six-hour stretches, expanded to hourly means (µg m⁻³).
six_hour_mass = np.array([
    [10, 10, 10, 10], [10, 10, 10, 40], [10, 40, 40, 40], [40, 40, 40, 40],
    [40, 10, 10, 10], [10, 10, 10, 10], [10, 40, 40, 40], [40, 40, 10, 10],
])
hourly_mass = np.repeat(six_hour_mass, 6, axis=1)
limit = 25.0

hourly_high = hourly_mass > limit
daily_mean = hourly_mass.mean(axis=1)
daily_mean_high = daily_mean > limit
daily_max_high = hourly_mass.max(axis=1) > limit
print("daily means:", daily_mean)
for name, high in [("hourly values", hourly_high),
                   ("daily means", daily_mean_high),
                   ("daily maxima", daily_max_high)]:
    print(f"{name}: {high.sum()}/{high.size} = {high.mean():.4f}")

# Start the 24 h average at every hour, keeping complete windows only.
hours_by_result = {}
for start_hour in range(24):
    kept = hourly_mass.ravel()[start_hour:]
    windows = kept[: kept.size // 24 * 24].reshape(-1, 24).mean(axis=1)
    result = f"{(windows > limit).sum()}/{windows.size}"
    hours_by_result.setdefault(result, []).append(start_hour)
for result, start_hours in hours_by_result.items():
    print(f"{result} windows high, starting hours:", *start_hours)
```

```text
daily means: [10.  17.5 32.5 40.  17.5 10.  32.5 25. ]
hourly values: 84/192 = 0.4375
daily means: 3/8 = 0.3750
daily maxima: 6/8 = 0.7500
3/8 windows high, starting hours: 0
3/7 windows high, starting hours: 1 2 3 4 5 6 7 8 9 10 11 12 18
4/7 windows high, starting hours: 13 14 15 16 17 19 20 21 22 23
```

<a id="theory-9.4.2-p4"></a>
The record is high for 44% of hours, 38% of daily means and 75% of daily maxima. All three are correct counts of different events. An *average* mixes high and low hours, so a short peak can vanish into a low day. A *maximum* keeps the peak and forgets how long it lasted. The daily maximum here is still a one-hour value. Only the counting unit has become a day.

<a id="theory-9.4.2-p5"></a>
The starting hour changes the daily fraction in two ways. The first comes from the *ends* of the record. Any start after midnight cuts hours from day 1 and day 8 and leaves seven complete windows. From 01:00 to 12:00, and again at 18:00, three windows are high. The fraction rises from 3/8 to 3/7 because the denominator fell while the count stayed at three. The hours cut from the two ends hold at most 11 high hours, too few to make a high day even if joined.

<a id="theory-9.4.2-p9"></a>
The second is a real change of *grouping*. Compare starts that all leave seven windows. At 12:00, the window that opens on day 2 holds exactly 12 high hours, averages 25 and is not counted. At 13:00 it loses a low hour and gains a high one. With 13 high hours it averages 26.25, and the count rises from three to four. An unchanged count can hide regrouping too. At midnight the high windows start on days 3, 4 and 7. At 18:00 they start on days 2, 3 and 7, and the one from day 4 averages exactly 25. Of the 23 starts after midnight, 13 give 3/7 and 10 give 4/7. The air is the same each time. State the starting hour with the averaging time.

<a id="theory-9.4.2-p6"></a>
When using [measurement collections](../../guide/data-model/measurement-collections.md), check how much time each average covers. With a noon start, the first and last windows each contain only 12 hours. Both can show full coverage of the selected time inside that window. For this continuous record, keep rows with 86,400 seconds of exposure to count complete days.

<a id="theory-9.4.2-p10"></a>
How the high hours are spread over the days matters even more. Spread the same 84 high hours evenly, 10 or 11 per day, and the hourly fraction stays at 0.4375 while no daily mean is above 25.

<a id="theory-9.4.2-p8"></a>
A study of ozone illustrates a different choice. Keep the one-hour averaging time and count either high hours or days with at least one high hour. Curves fitted to hourly values from Pasadena in 1971 give an expected 605 hours a year above 12 parts per hundred million. Curves fitted to the daily maximum of those hourly values give 152 days [[4]](#sp "Seinfeld & Pandis (2016) · §26.9, p. 1082 · Expected exceedances for the hourly and daily-maximum Weibull fits."). Always state the averaging time, the counting unit, the period and the limit together.

<a id="theory-9.4.2-p7"></a>
Back in our eight days, 84 of 192 hours were high, which is 0.4375 exactly. How well would it stand for other eight-day records?

<a id="theory-9.4.3"></a>
## 9.4.3 Exceedance probabilities

<a id="theory-9.4.3-p1"></a>
The number 0.4375 can answer three questions, and it answers them with different authority.

| Question | Answer | What it needs |
| --- | --- | --- |
| What fraction of the recorded hours was high? | 84/192 = 0.4375 | Counting |
| If I pick one recorded hour at random, what is the chance that it was high? | 0.4375 | Equal chances for every recorded hour |
| What is the chance that a future hour will be high? | Not settled by the count | Evidence that the future resembles this record |

<a id="theory-9.4.3-p2"></a>
Textbook formulas for the third question often assume that successive values are independent and share one distribution. The number of exceedances is then binomial [[4]](#sp "Seinfeld & Pandis (2016) · §§26.7.1 and 26.8, pp. 1079–1080 · Independent, identically distributed values and the binomial count."). With 192 independent hours the SD of the fraction would be $\sqrt{0.4375\times0.5625/192}=0.036$. That looks precise until you look back at [Figure 9.4.2.1](#theory-9.4.2-fig1). The high hours come in three stretches, and once an hour is high the next one usually is too. Neighboring hours therefore carry less evidence than independent hours would. Dependence need not change the expected fraction, but it can change how much the fraction varies from one record to another.

### Resample whole days

<a id="theory-9.4.3-p3"></a>
How much would the gap between the hourly and daily fractions vary across records? Resample whole days to keep the sequence within each day. A stretch that crosses midnight can still be cut in two. Draw eight days from the record with replacement, compute the fractions and repeat. Give each day two scores, its hourly fraction and a 1 or 0 for whether its mean was high. Draw the two scores *together*, because the same weather produced both.

| Day | High hours | Hourly fraction | Daily mean high | Difference |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 0 | 0 | 0 |
| 2 | 6 | 0.25 | 0 | 0.25 |
| 3 | 18 | 0.75 | 1 | −0.25 |
| 4 | 24 | 1 | 1 | 0 |
| 5 | 6 | 0.25 | 0 | 0.25 |
| 6 | 0 | 0 | 0 | 0 |
| 7 | 18 | 0.75 | 1 | −0.25 |
| 8 | 12 | 0.50 | 0 | 0.50 |
| Mean | 10.5 | 0.4375 | 0.375 | 0.0625 |

<a id="theory-9.4.3-p4"></a>
Weather can also persist from one day to the next. A *block bootstrap* cuts the series into equal runs and draws whole runs with replacement. It relies on a series whose statistics do not drift and whose memory is short compared with a block [[5]](#dasgupta "DasGupta (2008), author’s PDF · §29.18, opening and item (a), p. 479 · Non-overlapping block bootstrap for a stationary series with short-range dependence."). Here we resample a record to study high concentrations. The earlier bootstrap refitted source profiles. We try blocks of one day and of two.

<a id="theory-9.4.3-p6"></a>
No random draws are needed for the SD. Let $u_j$ be the mean score of block $j$, for either fraction or for their difference, and let $b$ be the number of blocks. The mean of $b$ independent draws has the SD $\sigma_b$. The code below evaluates it for each block choice. Run it after the hourly block.

<a id="theory-9.4.3-eq1"></a>
[Equation 9.4.3.1](#theory-9.4.3-eq1) · Spread of a resampled fraction

$$
\sigma_b=\frac{1}{b}\sqrt{\sum_{j=1}^{b}(u_j-\bar u)^2} .
$$

<details class="theory-proof">
<summary>Show full derivation · Block SD and the paired difference (Equations 9.4.3.2–9.4.3.3)</summary>

<a id="theory-9.4.3-p7"></a>
One draw picks each block with probability $1/b$, so its variance is the mean squared departure from $\bar u$. The average of $b$ independent draws divides that variance by $b$.

<a id="theory-9.4.3-eq2" tabindex="-1"></a>
[Equation 9.4.3.2](#theory-9.4.3-eq2) · Variance of one draw, then of their mean

$$
\sigma_b^2=\frac{1}{b}\left[\frac{1}{b}\sum_{j=1}^{b}(u_j-\bar u)^2\right] .
$$

<a id="theory-9.4.3-p8"></a>
For one-day blocks the squared departures sum to 31/32 for the hourly fraction, 15/8 for the daily-mean fraction and 15/32 for the difference. Divide by $8^2$ and take the root to get 0.1230, 0.1712 and 0.0856. The difference also follows from the two fractions and their covariance, 19/1024.

<a id="theory-9.4.3-eq3" tabindex="-1"></a>
[Equation 9.4.3.3](#theory-9.4.3-eq3) · Why the pairing matters

$$
\begin{aligned}
\sigma_\text{diff}^2&=\sigma_\text{hour}^2+\sigma_\text{day}^2-2\,\text{cov}\\
&=\frac{31}{2048}+\frac{60}{2048}-\frac{76}{2048}\\
&=\frac{15}{2048} .
\end{aligned}
$$

<a id="theory-9.4.3-p9"></a>
Drawing the two fractions from separate sets of days would drop the covariance and give 0.211 in place of 0.0856.

</details>

```python
import numpy as np

# Run after the hourly example: reuses hourly_high and daily_mean_high.
daily_scores = np.column_stack([hourly_high.mean(axis=1), daily_mean_high])
# Columns: hourly fraction, daily-mean fraction, and their paired difference.
daily_scores = np.column_stack([daily_scores, daily_scores @ [1, -1]])


def show(name, values):
    print(f"{name:<22}" + "".join(f"{value:9.4f}" for value in values))


def resampling_sd(days_in_blocks):
    """SD of the mean of count independent draws with replacement."""
    block_scores = daily_scores[days_in_blocks].mean(axis=1)
    count = len(block_scores)
    return block_scores.std(axis=0) / np.sqrt(count)


print(f"{'':<22}   hourly    daily     diff")
show("record", daily_scores.mean(axis=0))
hourly_fraction = hourly_high.mean()
naive_sd = np.sqrt(hourly_fraction * (1 - hourly_fraction) / hourly_high.size)
print(f"{'192 separate hours SD':<22}{naive_sd:9.4f}")
# For independent whole-day draws the exact SD needs no enumeration.
show("one-day blocks SD", daily_scores.std(axis=0) / np.sqrt(8))
show("two-day blocks SD", resampling_sd(np.arange(8).reshape(4, 2)))
# Shift by one day: days 1 and 8 have no partner and are dropped.
show("shifted record", daily_scores[1:7].mean(axis=0))
show("shifted blocks SD", resampling_sd(np.arange(1, 7).reshape(3, 2)))
```

```text
                         hourly    daily     diff
record                   0.4375   0.3750   0.0625
192 separate hours SD    0.0358
one-day blocks SD        0.1230   0.1712   0.0856
two-day blocks SD        0.1624   0.2073   0.0541
shifted record           0.5000   0.5000   0.0000
shifted blocks SD        0.0589   0.0000   0.0589
```

<a id="theory-9.4.3-p10"></a>
Whole days give the hourly fraction an SD of 0.123, more than three times the value for independent hours. Two-day blocks raise it to 0.162. The same blocks *lower* the SD of the difference, from 0.086 to 0.054. The observed gap of 0.0625 sits between those two SDs. Longer blocks can widen one uncertainty and narrow another, depending on what you are estimating and which days happen to be paired.

<a id="theory-9.4.3-p11"></a>
The last two rows show how fragile this is. Start the two-day blocks on day 2, and days 1 and 8 have no partner and are dropped. Over the six days that remain, the hourly fraction and the daily-mean fraction are both 0.5, so their difference is zero. The SDs behave differently. Each pair of days contains exactly one high daily mean, so every resample gives a daily-mean fraction of 0.5 and its SD is zero. The hourly fraction still varies between pairs. It has an SD of 0.059, and so does the difference. The zero comes from three blocks that happen to agree and gives no assurance about the air. Eight days cannot tell us how long a block should be, and these SDs describe our resampling choices. They cannot serve as confidence limits for a future rate.

### How often was source A high by itself?

<a id="theory-9.4.3-p12"></a>
We cannot say. We measured composition for one hour out of 192. A supplied about 30 µg m⁻³ in that hour, which is above 25. In the other 83 high hours, A could have supplied all of the 40 or none of it, and in the low hours it could not have passed 10. If we accept the split for the measured hour, A was above 25 for at least 1 hour and at most 84. Allow the blended third source from [the same hour](#theory-9.4.1-p21) and even the lower bound falls to zero. Applying a 75% share to the whole record would replace that wide range with a guess. To narrow it, measure composition in more hours, chosen across different high stretches.

<a id="theory-9.4.3-p13"></a>
The two kinds of uncertainty call for different work.

| Question | Quantity needed | What improves the answer |
| --- | --- | --- |
| Was this hour high? | Total | A better mass measurement |
| Which source supplied most of it? | Split for this hour | Species with strong contrast, local profiles, a complete source list |
| Would it be high with half of A? | Total left after halving A, its SD and its distance from 25 | The same, plus a better mass measurement. A value on the limit stays undecided |
| How often was the record high? | All totals, one averaging time | A complete record |
| How often will it be high? | Totals and a case that conditions persist | More independent weather, seasons and years |
| How often was A high by itself? | Split in many hours | Composition through the record |

### What can one high hour tell us?

> Can we tell which source supplied most of a high hour, and how often the air was high? The total of 40 µg m⁻³ allows both 30 from A with 10 from B and 20 from each. A marker with nearly equal fractions gives A as 30 ± 10. A tracer with a strong contrast rejects the 20/20 account and sharpens A to 30 ± 1, provided the total is exact, the profiles are right and no source is missing. Half of A would leave 25 ± 0.5, on the limit, so that answer stays open. The record was high for 44% of its hours and 38% of its midnight-to-midnight means. Those are counts of what happened. Calling either one a probability for the future needs evidence that the future resembles these eight days.

<a id="theory-9.4.3-p14"></a>
Two other sections meet the same obstacle. In [§9.6](chamber-budgets.md#theory-9.6.3-p26) one decay curve fixes a sum of losses and hides its parts. In [§9.7](inverse-problems.md#theory-9.7.3-p11) nearly equal profiles appear as a small singular value, a direction the data barely see. Both choose the next measurement by its contrast, as we did with the tracer. The question about the future remains. What if the chance of a high hour changes over time? [Section 9.5](climate-variability.md#theory-9.5) asks how to recognize a change when the climate itself varies, and what it takes to assign that change to a cause.

[Part II opening and symbols](../parts/weather-climate/index.md) · [Index for Part II](../parts/weather-climate/subject-index.md)

## Sources

<a id="belis"></a>
[1] C. A. Belis, O. Favez, M. Mircea and coauthors (2019). *European guide on air pollution source apportionment with receptor models*, revised version 2019. EUR 29816 EN, Publications Office of the European Union. [doi:10.2760/439106](https://doi.org/10.2760/439106). Pp. 54, 58–59, 63, 65 and 150–153. The two-source case and the blended source are our own. Return to [the assumptions](#theory-9.4.1-p1), [similar profiles](#theory-9.4.1-p21), [unknown profiles](#theory-9.4.1-p23) or [the two checks](#theory-9.4.1-p29).

<a id="chow"></a>
[2] J. C. Chow, J. G. Watson, D. H. Lowenthal and coauthors (2007). Evaluation of organic markers for chemical mass balance source apportionment at the Fresno Supersite. *Atmospheric Chemistry and Physics* 7, 1741–1754. [doi:10.5194/acp-7-1741-2007](https://doi.org/10.5194/acp-7-1741-2007). Pp. 1743–1744, 1746 and 1748, Eq. 1 and Tables 1 and 4. Profile values are rounded. Return to [the mass balance](#theory-9.4.1-p2), [the measured profiles](#theory-9.4.1-p9) or [the misleading fit](#theory-9.4.1-p22).

<a id="paatero"></a>
[3] P. Paatero, S. Eberly, S. G. Brown and G. A. Norris (2014). Methods for estimating uncertainty in factor analytic solutions. *Atmospheric Measurement Techniques* 7, 781–797. [doi:10.5194/amt-7-781-2014](https://doi.org/10.5194/amt-7-781-2014). P. 786, Eqs. 6–7. Return to [displacement](#theory-9.4.1-p29).

<a id="sp"></a>
[4] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). §§26.5–26.9, pp. 1072 and 1078–1083. Return to [averaging time](#theory-9.4.2-p1), [the ozone record](#theory-9.4.2-p8) or [the binomial count](#theory-9.4.3-p2).

<a id="dasgupta"></a>
[5] Anirban DasGupta (2008). “The Bootstrap.” In *Asymptotic Theory of Statistics and Probability*, Springer. [doi:10.1007/978-0-387-75971-5_29](https://doi.org/10.1007/978-0-387-75971-5_29). §29.18, opening and item (a), p. 479 of the [author’s PDF](https://www.stat.purdue.edu/~dasgupta/bootstrap.pdf#page=29), whose page numbers differ from the book. The record, the scores and all the resampling results are our own. Return to [block resampling](#theory-9.4.3-p4).

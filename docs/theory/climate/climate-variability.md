---
theorySection: true
theorySymbols:
  π: local-circle-constant@theory-9.5.1-p2
  P: local-miss-probability@theory-9.5.2-p32
  T: local-monthly-temperature@theory-9.5.1-p2
  t: local-month-number@theory-9.5.1-p2
  X: local-unforced-variability@theory-9.5.1-p2
  φ: local-monthly-persistence@theory-9.5.1-p3
  σ: local-standard-deviation@theory-9.5.1-p3
  e: local-standard-normal-draw@theory-9.5.1-p3
  D: local-last-minus-first-contrast@theory-9.5.1-p6
  k: local-window-length-years@theory-9.5.1-p6
  n: local-window-length-months@theory-9.5.1-p6
  b: local-calendar-month-baseline@theory-9.5.1-p11
  s: local-contrast-standard-deviation@theory-9.5.1-p16
  v: local-window-mean-variance@theory-9.5.1-p19
  c: local-window-covariance@theory-9.5.1-p19
  h: local-lag-or-lead-months@theory-9.5.1-p18
  r: local-standardized-forced-change@theory-9.5.2-p32
  Φ: local-standard-normal-cdf@theory-9.5.2-p32
  z: local-cutoff-in-standard-deviations@theory-9.5.2-p4
  y: local-observed-change@theory-9.5.2-p19
  x: local-expected-response@theory-9.5.2-p19
  β: local-response-scale@theory-9.5.2-p19
  ε: local-unforced-remainder@theory-9.5.2-p19
  m: local-calendar-month-index@theory-9.5.1-p11
  δ: local-shift-between-scales@theory-9.5.2-p21
  i: local-disturbance-index@theory-9.5.3-p5
description: Test a 40-year warming against chance, see why the same record fits two causes, and learn when a forecast depends on the starting state or the scenario.
---

# 9.5 Climate variability, attribution and prediction

<a id="theory-9.5"></a>
<a id="theory-9.5-fig1"></a>
![A schematic chart recorder draws one rising temperature trace. Below it, cause A and cause B each point to the same trace. The question reads, which one drove it?](../../images/climate-variability/toc.svg)

<a id="theory-9.5-p1"></a>
[Section 9.4](receptor-models.md#theory-9.4.3-p14) asked whether high pollution hours might become more frequent. To see how we could recognize a change, try a record we can build ourselves. In 40 years of monthly temperatures, the last five years average 0.949 K warmer than the first five. A difference of one kelvin (K) equals a difference of one degree Celsius. **Could chance explain the warming? What caused it? What comes next?** The change narrowly clears a test when we know how the temperature varies on its own. Estimating that variability from the same record reverses the answer. Two causes fit every month equally well, yet they can lead to different futures.

## Knowledge graph

<a id="theory-9.5-fig2"></a>
![A map of what one constructed 40-year temperature record does and does not settle. In the center, a single jagged trace of annual mean anomalies ends 0.95 K warmer in its last five years than in its first five. Four panels surround it. Top left, the record is compared with no-trend controls that use the same averaging windows. Its difference lies just outside the 95% range for 5-year means (0.95 against 0.91 K) and inside the range for 1, 10 and 20 years. The range allows for looking at all four. Top right, two causes, A and B, fit the same trace equally well. Taking away A leaves 0.25 K if A drove the trend and 0.95 K if B did. Bottom left, a forecast begins with the present state. The last monthly departure is +0.075 K. A separate example starting 0.6 K above the trend has an expected 0.51 K left after 1 month and 0.09 K after 1 year. Bottom right, a projection depends on the scenario. If A stops rising now, the forced warming over 20 years is 0.4 K if B drives the trend and 0 K if A does. Links around the edge join the panels. One month-to-month memory sets both the width of the control ranges and how long the starting state helps. The cause picks the branch of the scenario. By 2 years the start adds 0.01 K and a continuing trend adds 0.04 K.](../../images/climate-variability/graph.svg)

<a id="theory-9.5-p2"></a>
Start from the trace in the center. The arrow to the upper left compares it with chance. Each row there is one averaging length, and only the five-year difference passes the end of its gray bar. The arrow to the upper right asks what change would remain without driver A. The trace fits either driver and every mixture of the two. If A supplied half the trend, removing it would leave 0.60 K of the five-year difference.

<a id="theory-9.5-p3"></a>
The two lower panels look ahead, and an outer link leads down to each. On the left, the month-to-month memory that sets the length of the gray bars also sets how long a starting state helps a forecast. The record itself ends only 0.075 K above its season and trend, too little to watch fade, so the panel draws a separate example that starts 0.6 K above. On the right, the cause we could not identify decides which branch the climate follows if A stops rising. The bracket at the bottom compares the two influences after 2 years. By then the example start adds 0.01 K and a continuing trend adds 0.04 K.

<a id="theory-9.5-p4"></a>
The comparison of the two ends comes first. Every January is cold and every July is warm, whatever the trend does. [When does that cycle cancel on its own](#theory-9.5.1-p9), and when must we remove it?

<a id="theory-9.5.1"></a>
## 9.5.1 Seasonality and internal variability

<a id="theory-9.5.1-p1"></a>
Suppose July is 12 K warmer than January every year. Beside that swing, a trend of 0.02 K per year is easy to miss. The seasonal cycle repeats, so we can remove it. *Internal variability* also moves the temperature. It comes from the climate itself, through weather, ocean heat exchange and events such as El Niño, without any outside push. [Section 9.2](forcing-sensitivity-feedback.md#theory-9.2.3-p16) shows how random disturbances and heat storage produce it. It never repeats exactly, so we describe its size and its memory.

<a id="theory-9.5.1-p2"></a>
A driver acts from outside the climate, as a change in sunlight does. We call the response it produces a *forced* change. Our record combines a seasonal cycle, a forced trend and internal variability. Let $T_t$ be the mean temperature of month $t$ in °C at one place. Months run from $t=0$, January of year 1, to $t=479$, December of year 40. Let $X_t$ be the internal variability in K. It is the *unforced departure*, the distance of month $t$ above or below the season and trend together.

<a id="theory-9.5.1-eq1" tabindex="-1"></a>
[Equation 9.5.1.1](#theory-9.5.1-eq1) · Season, trend and variability

$$
T_t=\underbrace{12-6\cos\frac{2\pi t}{12}}_{\text{season}}+\underbrace{0.02\,\frac{t}{12}}_{\text{trend}}+X_t .
$$

<a id="theory-9.5.1-p3"></a>
In the equation, the mean of 12 is in °C, the seasonal amplitude is 6 K and 0.02 is in K per year, so the $t/12$ in the trend counts years. The variability has a memory. Each month keeps a share $\phi=0.85$ of the last month’s unforced departure and adds a new random disturbance. Here $\sigma=0.6$ K is the standard deviation (SD) of $X_t$, and each $e_t$ is an independent draw from a normal distribution with mean 0 and SD 1. The first month is $X_0=\sigma e_0$.

<a id="theory-9.5.1-eq2" tabindex="-1"></a>
[Equation 9.5.1.2](#theory-9.5.1-eq2) · Variability that remembers last month

$$
X_t=\phi X_{t-1}+\sigma\sqrt{1-\phi^2}\,e_t .
$$

<a id="theory-9.5.1-p4"></a>
The square root keeps the SD at 0.6 K in every month. All of these values are chosen for teaching. The record is neither an observation nor the output of a climate model or of Particula.

### Compare like months with like

<a id="theory-9.5.1-p5"></a>
An *anomaly* is the difference from a baseline average. It differs from $X_t$ because it still contains the trend. To remove the season, average all the Januaries in a baseline period and subtract that mean from every January. Do the same for each calendar month. We use the first 20 years as the baseline.

<a id="theory-9.5.1-p6"></a>
Now summarize the change by one number, the *contrast* $D_k$. It is the mean of the last $k$ years minus the mean of the first $k$ years, in K. Each window holds $n=12k$ months.

<a id="theory-9.5.1-eq3" tabindex="-1"></a>
[Equation 9.5.1.3](#theory-9.5.1-eq3) · Last years minus first years

$$
D_k=\frac{1}{n}\sum_{t=480-n}^{479}T_t-\frac{1}{n}\sum_{t=0}^{n-1}T_t .
$$

<a id="theory-9.5.1-p7"></a>
The centers of the two windows are $40-k$ years apart, so the trend adds $0.02(40-k)$ K to the contrast. For five-year windows that is 0.02 × 35 = 0.700 K. This block builds the record and measures the contrast. The later blocks use its names, so run them in order.

```python
import numpy as np

year_count = 40
month_count = 12 * year_count
month = np.arange(month_count)
trend_per_year = 0.02  # K per year
marginal_deviation = 0.6  # K
monthly_persistence = 0.85

seasonal_cycle = 12.0 - 6.0 * np.cos(2.0 * np.pi * month / 12.0)
forced_change = trend_per_year * month / 12.0


def persistent_variability(standard_draws, persistence):
    """Turn standard normal draws (..., month) into variability in K."""
    variability = np.empty_like(standard_draws)
    variability[..., 0] = marginal_deviation * standard_draws[..., 0]
    innovation_deviation = marginal_deviation * np.sqrt(1.0 - persistence**2)
    for index in range(1, standard_draws.shape[-1]):
        variability[..., index] = (
            persistence * variability[..., index - 1]
            + innovation_deviation * standard_draws[..., index]
        )
    return variability


def contrast_weights(window_years):
    """Weight months to give last-window mean minus first-window mean."""
    if not 1 <= window_years <= year_count // 2:
        raise ValueError("window_years must be from 1 to 20")
    window_months = 12 * window_years
    weights = np.zeros(month_count)
    weights[:window_months] = -1.0 / window_months
    weights[-window_months:] = 1.0 / window_months
    return weights


record_draws = np.random.default_rng(95).standard_normal(month_count)
unforced_variability = persistent_variability(
    record_draws, monthly_persistence
)
temperature = seasonal_cycle + forced_change + unforced_variability

temperature_by_year = temperature.reshape(year_count, 12)
monthly_baseline = temperature_by_year[:20].mean(axis=0)
anomaly = (temperature_by_year - monthly_baseline).ravel()

five_year_weights = contrast_weights(5)
print(f"January baseline: {monthly_baseline[0]:.2f} °C")
print(f"July baseline: {monthly_baseline[6]:.2f} °C")
print(f"Change from temperature: {five_year_weights @ temperature:.3f} K")
print(f"Change from anomalies: {five_year_weights @ anomaly:.3f} K")
print(f"Forced part: {five_year_weights @ forced_change:.3f} K")
print(f"Unforced part: {five_year_weights @ unforced_variability:.3f} K")
```

```text
January baseline: 6.28 °C
July baseline: 18.33 °C
Change from temperature: 0.949 K
Change from anomalies: 0.949 K
Forced part: 0.700 K
Unforced part: 0.249 K
```

<a id="theory-9.5.1-p8"></a>
Try one month by hand. The first January is 5.88 °C and the January baseline is 6.28 °C, so its anomaly is −0.40 K. It was cool even for a January.

<a id="theory-9.5.1-p9"></a>
The raw temperatures and the anomalies give the same contrast of 0.949 K. Each window holds every calendar month equally often, so [the season and the baseline cancel](#theory-9.5.1-p11). Missing months can break this balance. If the January of year 38 is lost, the last window is missing a cold month and the raw five-year contrast rises by 0.10 K on average. Anomalies avoid most of that error. Use them, and still check which months are missing.

<a id="theory-9.5.1-p10"></a>
The last two lines of output split the 0.949 K into its parts. We know them only because we built the record. Chance added 0.249 K to a forced 0.700 K. An observer sees only the sum.

<details class="theory-proof">
<summary>Show full derivation · Why the baseline cancels and what the trend adds (Equations 9.5.1.4–9.5.1.5)</summary>

<a id="theory-9.5.1-p11" tabindex="-1"></a>
Let $b_m$ be the baseline of calendar month $m$, from 1 to 12. The anomaly of month $t$ is $T_t-b_{m(t)}$. With $k$ complete years, each window contains every calendar month $k$ times. Write $D_k^{\text{anomaly}}$ for the contrast of the anomalies.

<a id="theory-9.5.1-eq4" tabindex="-1"></a>
[Equation 9.5.1.4](#theory-9.5.1-eq4) · The same baseline leaves both windows

$$
\begin{aligned}
D_k^{\text{anomaly}}&=D_k-\left[\frac{k}{n}\sum_{m=1}^{12}b_m-\frac{k}{n}\sum_{m=1}^{12}b_m\right]\\
&=D_k .
\end{aligned}
$$

<a id="theory-9.5.1-p12"></a>
This holds for any baseline, including one estimated from a noisy record that overlaps the first window. The seasonal term cancels for the same reason.

<a id="theory-9.5.1-p13"></a>
For the trend, average the month numbers. The first window has mean $(n-1)/2$. The last has mean $479-(n-1)/2$. Subtract them, convert to years and multiply by the rate.

<a id="theory-9.5.1-eq5" tabindex="-1"></a>
[Equation 9.5.1.5](#theory-9.5.1-eq5) · Forced part of the contrast

$$
\begin{aligned}
479-(n-1)&=480-12k,\\
0.02\,\frac{480-12k}{12}&=0.02\,(40-k)\ \text{K} .
\end{aligned}
$$

<a id="theory-9.5.1-p14"></a>
For the missing January, 59 months remain in the last window. January is 6 K below the annual mean, so the seasonal part of the window mean rises by 6/59 = 0.102 K.

<a id="theory-9.5.1-p30"></a>
Hourly observations need the same care before you average them into months. Use true calendar months, because twelve 30-day windows from 1 January 2023 end on 27 December. Check the coverage too. If the first ten days of February 2024 are missing, only 19 of 29 days remain. The [measurement collections guide](../../guide/data-model/measurement-collections.md) shows how Particula handles averaging windows.

</details>

### How far can temperature wander without a trend?

<a id="theory-9.5.1-p15"></a>
A warm month tends to follow a warm month, so 60 months carry less evidence than 60 separate draws. With $\phi=0.85$, the mean of a five-year window is as uncertain as the mean of only 5.4 independent months. Longer windows average away more of the variability.

<a id="theory-9.5.1-p16"></a>
Imagine many records with the same variability and no trend. We call them *controls*. Their contrasts scatter around zero with an SD of $s_k$. The size $\sigma$ and memory $\phi$ of the variability fix its value, as [the derivation](#theory-9.5.1-eq9) shows. Because the variability is normal, 95% of controls fall within 1.96 of these SDs. For one window length chosen before looking at the record, that gives the *one-window limit*.

<a id="theory-9.5.1-eq6" tabindex="-1"></a>
[Equation 9.5.1.6](#theory-9.5.1-eq6) · One-window limit for five years, chosen in advance

$$
\pm1.96\,s_5=\pm1.96\times0.3645=\pm0.714\ \text{K} .
$$

<a id="theory-9.5.1-p17"></a>
If we wrongly treat the months as independent, the SD shrinks to $0.6\sqrt{2/60}=0.110$ K, which is 3.3 times too small. A test meant to raise a false alarm in 5% of trend-free records would then raise one in 56% of them.

<details class="theory-proof">
<summary>Show full derivation · SD of a contrast with memory (Equations 9.5.1.7–9.5.1.9)</summary>

<a id="theory-9.5.1-p18"></a>
Apply [Equation 9.5.1.2](#theory-9.5.1-eq2) repeatedly. Each step multiplies the link to the starting month by $\phi$, so two months that are $h$ apart have covariance $\sigma^2\phi^h$.

<a id="theory-9.5.1-p19"></a>
Let $v$ be the variance of one window mean and $c$ the covariance between the two window means, both in K². One window has $n$ pairs of a month with itself and $2(n-h)$ ordered pairs at each separation $h$.

<a id="theory-9.5.1-eq7" tabindex="-1"></a>
[Equation 9.5.1.7](#theory-9.5.1-eq7) · Variance of one window mean

$$
\begin{aligned}
v&=\frac{\sigma^2}{n^2}\left[n+2\sum_{h=1}^{n-1}(n-h)\phi^h\right]\\
&=\frac{\sigma^2}{n^2}\left[n\,\frac{1+\phi}{1-\phi}-\frac{2\phi(1-\phi^n)}{(1-\phi)^2}\right] .
\end{aligned}
$$

<a id="theory-9.5.1-p20"></a>
Now pair each month of the first window with each month of the last. The closest pair is $480-2n+1$ months apart, and the double sum splits into two equal geometric sums.

<a id="theory-9.5.1-eq8" tabindex="-1"></a>
[Equation 9.5.1.8](#theory-9.5.1-eq8) · Covariance between the windows

$$
c=\frac{\sigma^2}{n^2}\,\phi^{\,480-2n+1}\left(\frac{1-\phi^n}{1-\phi}\right)^2 .
$$

<a id="theory-9.5.1-p21"></a>
The variance of a difference is the sum of the two variances minus twice the covariance.

<a id="theory-9.5.1-eq9" tabindex="-1"></a>
[Equation 9.5.1.9](#theory-9.5.1-eq9) · SD of the contrast

$$
s_k=\sqrt{2(v-c)} .
$$

<a id="theory-9.5.1-p22"></a>
For five years, $n=60$. The bracket in $v$ is 740.0 − 75.6 = 664.4, so $v=0.36\times664.4/3600=0.06644$ K². The windows are 30 years apart and $c$ is negligible, which gives $s_5=\sqrt{0.13289}=0.3645$ K. One independent month has variance 0.36 K², and 0.36/0.06644 = 5.4 is the number of independent months quoted above. Among our four lengths at $\phi=0.85$, the covariance matters only for the 20-year windows, which touch.

</details>

### Remove El Niño as well?

<a id="theory-9.5.1-p23"></a>
A real record can be compared with other measurements. Santer and coauthors studied satellite temperatures of the lower atmosphere from 1979 to 2012. After subtracting each calendar month’s mean, they fitted the El Niño and volcanic signals together, using Pacific sea surface temperature to estimate the El Niño contribution. With that contribution removed, the cooling after the El Chichón and Pinatubo eruptions became easier to compare with models [[1]](#santer "Santer et al. (2014) · p. 185 and Fig. 1, p. 186 · Monthly anomalies, regression on an El Niño index, and clearer volcanic cooling."). The cleaned record depends on the chosen index and on the assumed duration of the volcanic response [[1]](#santer "Santer et al. (2014) · Methods, p. 188 · Niño 3.4 index and 40-month volcanic decay time."). It is an adjusted observation and does not show how the climate would have evolved without El Niño or the eruptions.

<a id="theory-9.5.1-p24"></a>
Back in our synthetic record, we have a contrast and a one-window limit of ±0.714 K. That limit suits a single comparison chosen in advance. Does it settle the first question for 0.949 K?

<a id="theory-9.5.2"></a>
## 9.5.2 Forced trends and attribution

<a id="theory-9.5.2-p1"></a>
The drivers of a forced change include volcanic eruptions, the Sun and human emissions. *Detection* asks whether a change is larger than internal variability would plausibly produce [[2]](#glossary "IPCC (2021) · Annex VII, p. 2226 · Definition of detection."). *Attribution* asks how much each cause contributed [[3]](#chen "Chen et al. (2021) · Cross-Working Group Box: Attribution, p. 204 · Definition of attribution."). Take detection first.

### Four windows, one record

<a id="theory-9.5.2-p2"></a>
Five years was not the only possible comparison. We calculated the contrast for windows of 1, 5, 10 and 20 years, looked at all four, and only then chose five years as the example. Here are all of them.

```python
normal_quantile = 1.959964  # central 95% of a normal distribution


def control_deviation(weights, persistence):
    """Return the no-trend standard deviation of a contrast in K."""
    month_separation = np.abs(month[:, None] - month[None, :])
    covariance = marginal_deviation**2 * persistence**month_separation
    return np.sqrt(weights @ covariance @ weights)


window_choices = (1, 5, 10, 20)
print("years  observed  forced  one-window limit  forced/limit")
for window_years in window_choices:
    weights = contrast_weights(window_years)
    observed_contrast = weights @ anomaly
    forced_contrast = weights @ forced_change
    one_window_limit = normal_quantile * control_deviation(
        weights, monthly_persistence
    )
    print(
        f"{window_years:5d}  {observed_contrast:8.3f}"
        f"  {forced_contrast:6.3f}  {one_window_limit:16.3f}"
        f"  {forced_contrast / one_window_limit:12.2f}"
    )
```

```text
years  observed  forced  one-window limit  forced/limit
    1     0.153   0.780             1.264          0.62
    5     0.949   0.700             0.714          0.98
   10     0.463   0.600             0.519          1.16
   20     0.302   0.400             0.370          1.08
```

<a id="theory-9.5.2-p3"></a>
Only the five-year contrast passes its one-window limit, but each window gave chance another opportunity. When we [simulate 20,000 records without a trend](#theory-9.5.2-p13), at least one of the four contrasts passes its own limit in about 15% of them. A 5% limit for each window does not give a 5% limit for the search.

<a id="theory-9.5.2-p4"></a>
The *Bonferroni* correction divides the 5% among the four windows, so each gets 1.25%. A contrast can cross either the upper or the lower limit, so each end gets 0.625%. Let $z$ be the number of SDs that a normal variable exceeds with that probability. We call $z$ the *cutoff*, a number of SDs that all four windows share. Multiplying it by each window’s own $s_k$ gives that window’s *adjusted limit* in K.

<a id="theory-9.5.2-eq1" tabindex="-1"></a>
[Equation 9.5.2.1](#theory-9.5.2-eq1) · The adjusted limit for five years, allowing for four windows

$$
\begin{aligned}
\Pr(\text{above }z)&=\frac{0.05}{2\times4}=0.00625,\\
z&=2.4977,\\
z\,s_5&=2.4977\times0.36454\approx0.911\ \text{K} .
\end{aligned}
$$

<a id="theory-9.5.2-p5"></a>
Run this after the block above.

```python
from statistics import NormalDist

family_quantile = NormalDist().inv_cdf(1 - 0.05 / (2 * len(window_choices)))
print(f"adjusted cutoff: {family_quantile:.4f} SDs")
print("years  observed  one-window limit  adjusted limit  outside adjusted")
for window_years in window_choices:
    weights = contrast_weights(window_years)
    deviation = control_deviation(weights, monthly_persistence)
    observed_contrast = weights @ anomaly
    family_limit = family_quantile * deviation
    print(
        f"{window_years:5d}  {observed_contrast:8.3f}"
        f"  {normal_quantile * deviation:16.3f}  {family_limit:14.3f}"
        f"  {abs(observed_contrast) > family_limit}"
    )
```

```text
adjusted cutoff: 2.4977 SDs
years  observed  one-window limit  adjusted limit  outside adjusted
    1     0.153             1.264           1.611  False
    5     0.949             0.714           0.911  True
   10     0.463             0.519           0.662  False
   20     0.302             0.370           0.471  False
```

<a id="theory-9.5.2-fig1"></a>
![Panel A shows annual anomalies from the 40-year record. The first five years average −0.244 K and the last five +0.705 K, a difference of 0.949 K. Panel B shows the last-minus-first contrast for four window lengths with 95% no-trend ranges that cover all four. The contrasts for 1, 10 and 20 years are inside. The five-year contrast of 0.949 K is just outside ±0.911 K.](../../images/climate-variability/windows.svg)

**Figure 9.5.2.1.** One contrast in four is narrowly outside. **A.** Annual means of the monthly anomalies, relative to years 1–20. Thick lines mark the first and last five-year means. **B.** The Bonferroni bars span ±2.4977 SDs of each contrast under the known noise model without a trend. Together they cover all four contrasts in at least 95% of unforced records. Black and magenta marks show the record’s contrasts, each the last mean minus the first. Five years was chosen as the example after all four contrasts were inspected.

<a id="theory-9.5.2-p6"></a>
The five-year contrast of 0.949 K still passes its adjusted limit, by 0.038 K. The record contains more change than this model of chance would usually give, even after four looks. Report it as a narrow result and show the other three rows. Do not read 0.949 K as the size of the forced change, though. The trend alone supplied 0.700 K, which would not have passed. A record passes more easily when chance adds to the trend, so a contrast that just passes tends to overstate it, as this one does.

<details class="theory-proof">
<summary>Show full derivation · Why dividing by four is enough (Equations 9.5.2.2–9.5.2.3)</summary>

<a id="theory-9.5.2-p7"></a>
Suppose there is no trend. Each contrast divided by its SD is a normal variable with mean 0 and SD 1. By symmetry it lies beyond $\pm z$ with probability 2 × 0.00625 = 0.0125. The chance that at least one of several events happens is never more than the sum of their chances, because the sum counts any overlap more than once.

<a id="theory-9.5.2-eq2" tabindex="-1"></a>
[Equation 9.5.2.2](#theory-9.5.2-eq2) · Bound for the family

$$
\begin{aligned}
\Pr(\text{any of four beyond }z)&\le\sum_{k}\Pr(\lvert D_k\rvert>z\,s_k)\\
&=4\times0.0125=0.05 .
\end{aligned}
$$

<a id="theory-9.5.2-p8"></a>
The bound does not require independent contrasts. Our windows share months, and the 5- and 10-year contrasts have a correlation of 0.73. The overlap makes the bound cautious. Integrating the four correlated variables together gives a numerical cutoff of 2.4247 SDs, or 0.884 K for five years. The same integration gives the 15% chance quoted for four separate 1.96 limits.

<a id="theory-9.5.2-p9"></a>
You can also turn the limits around. The observed contrast is 0.949/0.3645 = 2.603 SDs. A single normal variable lies at least that far from zero with probability 0.0092. Multiply by four looks.

<a id="theory-9.5.2-eq3" tabindex="-1"></a>
[Equation 9.5.2.3](#theory-9.5.2-eq3) · Adjusted probability

$$
4\times0.0092=0.037<0.05 .
$$

<a id="theory-9.5.2-p10"></a>
This is an upper bound on the chance that a trend-free record would give some window as extreme as ours. It is not the probability that our record has no trend.

</details>

<a id="theory-9.5.2-p11"></a>
The 5% is a promise about a procedure. Generate trend-free records from [Equation 9.5.1.2](#theory-9.5.1-eq2) with $\sigma=0.6$ K and $\phi=0.85$, compare the same four windows each time, and at most 5% of the records will pass any adjusted limit. Each part of that sentence is a condition.

- **The four windows are fixed.** If we had also tried other lengths, places, seasons or variables, they would have to be counted. The same goes for choosing this record because it looked interesting. Ours is an example built to teach the method.
- **The model of chance is right.** Our variability forgets within a year or so. Slower ocean swings can widen the limits, even if the SD and the correlation between successive months stay the same. How much depends on whether each window samples a whole swing or only part of one.
- **The size and memory are known.** We set both. With a real record you would have to estimate them.

### Is a longer average always better?

<a id="theory-9.5.2-p12"></a>
With the size and memory still known, look again at the column labelled `forced/limit` in the first output of §9.5.2. The forced part relative to the limit rises from 0.62 to 1.16 at ten years, then falls to 1.08 at 20. Longer windows are steadier, but their centers move closer together and less of the trend lies between them. For a record of this length, windows of [about 13 years](#theory-9.5.2-p32) give the trend its best chance.

<a id="theory-9.5.2-p34"></a>
Even so, a real trend can hide. With its one-window limit, the five-year comparison would miss this trend in [52% of records](#theory-9.5.2-p32). The adjusted limits miss it more often.

| Window, years | Forced part, in SDs of the contrast | Records in which the adjusted limit misses the trend |
| ---: | ---: | ---: |
| 1 | 1.21 | 90% |
| 5 | 1.92 | 72% |
| 10 | 2.26 | 59% |
| 20 | 2.12 | 65% |

<a id="theory-9.5.2-p35"></a>
Three of our contrasts fell inside their limits. With miss rates this high, that gives little reason to dismiss the trend.

<details class="theory-proof">
<summary>Show full derivation · Missed trends and false alarms (Equation 9.5.2.4)</summary>

<a id="theory-9.5.2-p32" tabindex="-1"></a>
With the trend present, the five-year difference has mean 0.700 K and SD 0.36454 K. Divide by that SD and the mean becomes $r=1.9202$. A miss means the result falls between $-z$ and $z$. Subtract $r$ from both ends to use the standard normal cumulative probability $\Phi$. For any other window use $r=0.02\,(40-k)/s_k$, the middle column of the table above. Evaluate that ratio for every whole number of years from 1 to 20, the longest two windows that fit without overlap. It peaks at 2.31 for $k=13$. This comparison uses the stipulated trend and noise law, without searching the observed temperatures. In the next equation $z$ denotes the cutoff for the test we choose, either 1.96 for one prespecified window or 2.4977 for the four together.

<a id="theory-9.5.2-eq4" tabindex="-1"></a>
[Equation 9.5.2.4](#theory-9.5.2-eq4) · Chance of missing the trend in the five-year comparison

$$
\begin{aligned}
P_\text{miss}&=\Phi(z-r)-\Phi(-z-r)\\
&\approx 0.516 \quad (z=1.96),\\
&\approx 0.718 \quad (z=2.4977).
\end{aligned}
$$

<a id="theory-9.5.2-p33"></a>
For a false alarm, reverse the question. How often would any window cross its limit if the trend were zero?

<a id="theory-9.5.2-p13" tabindex="-1"></a>
These controls use a separate seed and contain no trend. Processing 500 at a time keeps the memory small.

```python
control_count = 20_000
batch_size = 500
control_generator = np.random.default_rng(950)
weight_table = np.column_stack(
    [contrast_weights(years) for years in window_choices]
)
control_contrasts = np.empty((control_count, len(window_choices)))
for start in range(0, control_count, batch_size):
    control_draws = control_generator.standard_normal(
        (batch_size, month_count)
    )
    control_records = persistent_variability(
        control_draws, monthly_persistence
    )
    control_contrasts[start : start + batch_size] = (
        control_records @ weight_table
    )

lower_limits, upper_limits = np.quantile(
    control_contrasts, [0.025, 0.975], axis=0
)
print("years  exact limits (K)   simulated limits (K)")
for column, window_years in enumerate(window_choices):
    half_width = normal_quantile * control_deviation(
        weight_table[:, column], monthly_persistence
    )
    print(
        f"{window_years:5d}  {-half_width:6.3f} to {half_width:5.3f}"
        f"    {lower_limits[column]:6.3f} to {upper_limits[column]:5.3f}"
    )
```

```text
years  exact limits (K)   simulated limits (K)
    1  -1.264 to 1.264    -1.275 to 1.258
    5  -0.714 to 0.714    -0.718 to 0.720
   10  -0.519 to 0.519    -0.519 to 0.513
   20  -0.370 to 0.370    -0.374 to 0.366
```

<a id="theory-9.5.2-p14" tabindex="-1"></a>
Now count the records in which any of the four contrasts passes its limit.

```python
control_deviations = np.array(
    [control_deviation(weights, monthly_persistence)
     for weights in weight_table.T]
)
largest_departure = np.abs(control_contrasts / control_deviations).max(axis=1)
for name, cutoff in (("one window", normal_quantile),
                     ("adjusted", family_quantile)):
    share = np.mean(largest_departure > cutoff)
    print(f"{name} cutoff: {share:.1%} of records")
```

```text
one window cutoff: 14.8% of records
adjusted cutoff: 4.1% of records
```

<a id="theory-9.5.2-p15"></a>
The simulated limits differ slightly from the exact ones because the number of controls is finite. The one-window cutoff raises about three times as many false alarms as intended, and the adjusted cutoff stays below 5%. Both calculations use the same model of variability. Their agreement checks the arithmetic. It cannot tell us whether the model describes a real climate.

</details>

### What changes when we estimate the noise?

<a id="theory-9.5.2-p36"></a>
What if the record itself is all we have? We now have to estimate both the size and the memory of the variability. Fit a straight line to the anomalies by least squares and treat what remains as the variability. Its SD and the correlation between successive months stand in for $\sigma$ and $\phi$.

```python
fitted_line = np.polyval(np.polyfit(month, anomaly, 1), month)
residual = anomaly - fitted_line
residual_deviation = residual.std()
residual_persistence = np.corrcoef(residual[:-1], residual[1:])[0, 1]

print("noise      SD (K)  persistence  adjusted limit (K)  outside")
for noise_name, noise_deviation, noise_persistence in (
    ("known", marginal_deviation, monthly_persistence),
    ("estimated", residual_deviation, residual_persistence),
):
    size_ratio = noise_deviation / marginal_deviation
    noise_limit = family_quantile * size_ratio * control_deviation(
        five_year_weights, noise_persistence
    )
    is_outside = abs(five_year_weights @ anomaly) > noise_limit
    print(
        f"{noise_name:9s}  {noise_deviation:6.3f}  {noise_persistence:11.3f}"
        f"  {noise_limit:18.3f}  {is_outside}"
    )
```

```text
noise      SD (K)  persistence  adjusted limit (K)  outside
known       0.600        0.850               0.911  True
estimated   0.684        0.883               1.166  False
```

<a id="theory-9.5.2-p37"></a>
The same 0.949 K now falls inside a wider limit of 1.17 K. That number is a sensitivity check. It carries **no 5% guarantee**. The record supplied both the contrast and the noise estimates, and another sample could give a narrower limit instead. To test the false-alarm rate of this procedure, fit the line and estimate the noise afresh in every trend-free simulation before comparing all four contrasts with their new limits. If plausible noise models disagree on whether the change stands out, report which assumptions reverse the answer. Here we can find the turning point by varying just the memory.

### What if the climate remembers longer?

<a id="theory-9.5.2-p16"></a>
Keep the record and the 0.6 K SD. Change only the memory assumed for the controls, and compare the five-year contrast with both of its limits. We looked at four windows, so the adjusted limit decides.

```python
five_year_contrast = five_year_weights @ anomaly
print(f"five-year contrast: {five_year_contrast:.3f} K")
print("persistence  one-window limit  adjusted limit  outside adjusted")
for assumed_persistence in (0.0, 0.85, 0.87, 0.95):
    deviation = control_deviation(five_year_weights, assumed_persistence)
    one_window_limit = normal_quantile * deviation
    adjusted_limit = family_quantile * deviation
    print(
        f"{assumed_persistence:11.2f}  {one_window_limit:16.3f}"
        f"  {adjusted_limit:14.3f}"
        f"  {abs(five_year_contrast) > adjusted_limit}"
    )
```

```text
five-year contrast: 0.949 K
persistence  one-window limit  adjusted limit  outside adjusted
       0.00             0.215           0.274  True
       0.85             0.714           0.911  True
       0.87             0.764           0.974  False
       0.95             1.114           1.420  False
```

<a id="theory-9.5.2-p17"></a>
A small change is enough. At 0.87 the adjusted limit is 0.974 K and the contrast falls inside, although it would still pass the one-window limit of 0.764 K. As the assumed persistence rises from 0.85, the result first reverses near 0.8625. At 0.95 the contrast falls inside both limits. The data did not change, and neither did the trend we put in. Our model of chance did.

<a id="theory-9.5.2-p38"></a>
That is the question an observer faces, with one record in hand and some doubt about the controls. A climate that really had the longer memory would also have produced a different record. Build that record from the same random draws and test it against controls with the same memory.

```python
longer_persistence = 0.87
longer_record = (
    seasonal_cycle
    + forced_change
    + persistent_variability(record_draws, longer_persistence)
)
longer_contrast = five_year_weights @ longer_record
longer_limit = family_quantile * control_deviation(
    five_year_weights, longer_persistence
)
print(f"new record contrast: {longer_contrast:.3f} K")
print(f"adjusted limit: {longer_limit:.3f} K")
```

```text
new record contrast: 0.992 K
adjusted limit: 0.974 K
```

<a id="theory-9.5.2-p39"></a>
The limit is the same 0.974 K, but the new record’s contrast is 0.992 K and it passes. The two results do not conflict. The table asks whether our own record is unusual if the controls remember longer. The new record shows what one climate with that memory could have done, and other draws would give other contrasts. To judge an observed record, hold it fixed and vary the controls.

<a id="theory-9.5.2-p40"></a>
Published detection studies usually take the variability from climate model runs in which the forcing does not change. If those runs vary too little, a study can detect a change that is not there. Authors therefore compare the variance of the runs with what remains of the observations after the fit [[4]](#eyring "Eyring et al. (2021) · §3.2.1, pp. 429–430 · Too little simulated variability can cause spurious detection. Residual variance is the usual check.").

### Take the cause away

<a id="theory-9.5.2-p18"></a>
Suppose the trend is real and drivers A and B are both candidates. To say that A caused the warming, compare the record with a *counterfactual*, a world in which A is absent and everything else is the same [[3]](#chen "Chen et al. (2021) · Cross-Working Group Box: Attribution, pp. 204–205 · Attribution and the hypothetical world without the driver of interest."). In one world A supplies the whole trend. In the other, B does. We assume that the two effects add, and that removing A changes neither B nor the internal variability. Remove A from each world.

```python
candidate_shares = {"A drove it": 1.0, "B drove it": 0.0}
world_records = {}
for world_name, candidate_share in candidate_shares.items():
    candidate_effect = candidate_share * forced_change
    rival_effect = (1.0 - candidate_share) * forced_change
    world_records[world_name] = (
        seasonal_cycle
        + candidate_effect
        + rival_effect
        + unforced_variability
    )
    without_candidate = world_records[world_name] - candidate_effect
    record_change = five_year_weights @ world_records[world_name]
    remaining_change = five_year_weights @ without_candidate
    print(
        f"{world_name}: record {record_change:.3f} K,"
        f" without A {remaining_change:.3f} K"
    )
records_match = np.array_equal(*world_records.values())
print(f"Records identical: {records_match}")
```

```text
A drove it: record 0.949 K, without A 0.249 K
B drove it: record 0.949 K, without A 0.949 K
Records identical: True
```

<a id="theory-9.5.2-p24"></a>
Without A, the change is 0.249 K in one world and 0.949 K in the other. Yet the two records are identical in all 480 months. No test of this series can tell the worlds apart, and more months would help only if the predicted responses diverged. **Detecting a change and naming its cause need different evidence.**

<a id="theory-9.5.2-p19"></a>
The missing evidence is a difference between the drivers. Attribution studies look for one in the pattern of the response over space and time, called a *fingerprint*. One temperature series now becomes a long list. Let $y$ hold the observed changes at many places and times, in K. Let $x_\text{A}$ and $x_\text{B}$ hold the response expected from each driver at the same places and times, also in K and usually from climate models. The scales $\beta_\text{A}$ and $\beta_\text{B}$ are fitted numbers without units, and $\varepsilon$ is the internal variability at all those places and times, as $X_t$ was for our one place [[4]](#eyring "Eyring et al. (2021) · §3.2.1, pp. 429–430 · Observed change as a sum of scaled forced responses plus internal variability, described in words.").

<a id="theory-9.5.2-eq5" tabindex="-1"></a>
[Equation 9.5.2.5](#theory-9.5.2-eq5) · Scale each expected response to fit the observations

$$
y=\beta_\text{A}x_\text{A}+\beta_\text{B}x_\text{B}+\varepsilon .
$$

<a id="theory-9.5.2-p20"></a>
An uncertainty interval gives a range of scale factors compatible with the observations under the assumed variability. If the interval for $\beta_\text{A}$ lies above zero, the response to A is detected. If the interval also includes 1, the modeled size agrees with the observations, which supports attributing part of the change to A [[4]](#eyring "Eyring et al. (2021) · §3.2.1, p. 429 · Interpretation of scaling factors relative to zero and one.").

<a id="theory-9.5.2-p41"></a>
Our record is the special case of one place and 480 months. To form $y$, subtract the known seasonal cycle from each temperature. Here both forced responses start at zero at $t=0$. We use that starting point rather than the 20-year baseline for the anomalies in [Section 9.5.1](#theory-9.5.1-p9). Both drivers produce the same response in every month, so $x_\text{A}=x_\text{B}$ and we can estimate only the sum of the scales. Internal variability makes even that sum uncertain. This is the trouble we met with [two sources of equal composition](receptor-models.md#theory-9.4.1-p35). An equal five-year contrast alone would not be enough to cause it. Suppose B’s effect grew with the square of time and also added 0.700 K between the two windows. The contrasts would match, but the monthly responses would differ by up to 0.20 K during the record. The full series could distinguish these fingerprints in principle. To judge how reliably, we would have to compare the whole pattern of differences with the size and memory of the variability.

<a id="theory-9.5.2-p42"></a>
To separate A from B, measure where they should differ. One might warm the nights more than the days, warm one region first, or cool the upper atmosphere. Direct measurements of how strongly each driver changed help too.

<details class="theory-proof">
<summary>Show full derivation · Equal histories leave only a sum (Equation 9.5.2.6)</summary>

<a id="theory-9.5.2-p21"></a>
Put $x_\text{B}=x_\text{A}$ into [Equation 9.5.2.5](#theory-9.5.2-eq5). Then move any amount $\delta$ from one scale to the other.

<a id="theory-9.5.2-eq6" tabindex="-1"></a>
[Equation 9.5.2.6](#theory-9.5.2-eq6) · Trading one cause for the other

$$
\begin{aligned}
y&=(\beta_\text{A}+\beta_\text{B})\,x_\text{A}+\varepsilon\\
&=\left[(\beta_\text{A}-\delta)+(\beta_\text{B}+\delta)\right]x_\text{A}+\varepsilon .
\end{aligned}
$$

<a id="theory-9.5.2-p22"></a>
The predicted record is the same for every $\delta$. World A has scales of 1 and 0, world B has 0 and 1, and the data favor neither. If you preferred one cause before seeing this record, the record gives you no reason to change your mind.

</details>

### What does a real counterfactual contain?

<a id="theory-9.5.2-p23"></a>
We cannot observe the world without a driver, so climate models simulate it. The choice of what to leave in matters.

| Simulation | What changes from outside | What it can test |
| --- | --- | --- |
| Control | Nothing | How far internal variability can go |
| Natural only | Sun and volcanoes | What would have happened without human influence |
| All forcing | Sun, volcanoes and human influence | Whether the known drivers together match the record |

<a id="theory-9.5.2-p25"></a>
Our constructed five-year difference would be unusual under the control model. In a real record that passed the same test, a natural driver could still be responsible, so studies compare with natural-only simulations too. For the real climate, the IPCC finds that all-forcing simulations span the observed temperature change in every region it shows. Natural-only simulations fail to do so in recent decades, except in Antarctica [[4]](#eyring "Eyring et al. (2021) · Fig. 3.9, p. 441, and p. 442 · All-forcing and natural-only simulations against observed regional temperatures."). The IPCC gives global warming in °C, and a difference of 1 °C equals 1 K. The assessed human contribution to warming from 1850–1900 to 2010–2019 is 1.07 °C, *likely* between 0.8 and 1.3 °C. The assessed range for natural forcing is −0.1 to +0.1 °C. The observed warming is 1.06 °C, *very likely* between 0.88 and 1.21 °C [[4]](#eyring "Eyring et al. (2021) · §3.3.1.1.2 and Table 3.1, p. 442 · Assessed contributions to global surface air temperature change.").

<a id="theory-9.5.2-p26"></a>
The IPCC’s conclusion rests on patterns, several drivers and many simulations. It also inherits their weaknesses. Models can share errors, and most of these studies do not directly account for uncertainty in the forcing [[4]](#eyring "Eyring et al. (2021) · p. 442 · Common forcing sets and other reasons for using likely ranges."). If a model was adjusted to match the observed warming, its match to that warming is weaker evidence [[4]](#eyring "Eyring et al. (2021) · Introduction to §3.2, p. 429 · Tuning to observations limits independent evaluation."). Our single series has none of the information that would separate its two drivers. Does that matter for predicting what comes next?

<a id="theory-9.5.3"></a>
## 9.5.3 Weather forecasts and climate projections

<a id="theory-9.5.3-p1"></a>
A weather forecast starts from the best estimate of today’s atmosphere and surface and carries it forward [[5]](#ecmwf "ECMWF, Data assimilation · Introductory text · A forecast needs the current state of the atmosphere, land and oceans."). A climate *projection* describes the response to an assumed path of emissions, concentrations and land use. It is conditional on that path [[2]](#glossary "IPCC (2021) · Annex VII, pp. 2223 and 2244 · Climate projection, and projections as conditional on assumptions."). Between them, *climate predictions* start from an observed climate state, especially the ocean, and also include changing forcing. They cover seasons to about a decade [[6]](#boer "Boer et al. (2016) · Introduction and Fig. 1, p. 3752 · Decadal prediction combines an initial-value problem with a forced boundary-value problem.") [[7]](#lee "Lee et al. (2021) · §4.2.3, p. 563 · Initialization from the observed state and ocean memory.") [[2]](#glossary "IPCC (2021) · Annex VII, p. 2223 · Seasonal to decadal predictions.").

| Product | Starts from | Needs an assumed path? | How to check it |
| --- | --- | --- | --- |
| Weather forecast | Today’s weather | No | Compare next Tuesday with next Tuesday |
| Climate prediction | The observed climate state | Yes | Score many past predictions |
| Climate projection | A state not matched to today’s variability | Yes | Compare statistics, using the forcing that occurred |

<a id="theory-9.5.3-p2"></a>
Rain on one Tuesday in 2050 in a projection is one possible day in that model’s climate. Its value lies in the statistics of many such days.

### Where did December leave us?

<a id="theory-9.5.3-p3"></a>
Our record contains monthly means and no weather. Forecasting its next month is closest to a climate prediction, because it uses both a start and an assumed path. The start is December’s unforced departure $X_{479}$, measured from the season and trend together. We can calculate it because we built both. The anomaly from §9.5.1 is a different number, so print the two side by side.

```python
december_path = seasonal_cycle[-1] + forced_change[-1]
actual_departure = temperature[-1] - december_path
december_anomaly = anomaly[-1]
print(f"December of year 40: {temperature[-1]:.3f} °C")
print(f"Season and trend: {december_path:.3f} °C")
print(f"Unforced departure: {actual_departure:+.3f} K")
print(f"Anomaly from years 1-20: {december_anomaly:+.3f} K")
```

```text
December of year 40: 7.677 °C
Season and trend: 7.602 °C
Unforced departure: +0.075 K
Anomaly from years 1-20: +0.545 K
```

<a id="theory-9.5.3-p14"></a>
December was only 0.075 K above its path. The anomaly also includes 0.59 K of trend since the baseline years, less 0.12 K because chance made the baseline Decembers warm. Let $h$ count months ahead from that December. The expected unforced departure and the SD around it are

<a id="theory-9.5.3-eq1" tabindex="-1"></a>
[Equation 9.5.3.1](#theory-9.5.3-eq1) · What remains of a known start

$$
\begin{aligned}
\text{expected departure}&=\phi^{h}X_{479},\\
\text{SD}&=\sigma\sqrt{1-\phi^{2h}} .
\end{aligned}
$$

<details class="theory-proof">
<summary>Show full derivation · Forecast from a known start (Equation 9.5.3.2)</summary>

<a id="theory-9.5.3-p5"></a>
Apply [Equation 9.5.1.2](#theory-9.5.1-eq2) $h$ times from a known $X_t$. Each disturbance is multiplied by $\phi$ at every later step. Let $i$ count the steps since a disturbance entered.

<a id="theory-9.5.3-eq2" tabindex="-1"></a>
[Equation 9.5.3.2](#theory-9.5.3-eq2) · Known start plus new disturbances

$$
\begin{aligned}
X_{t+h}&=\phi^hX_t+\sigma\sqrt{1-\phi^2}\sum_{i=0}^{h-1}\phi^{i}e_{t+h-i},\\
\text{variance}&=\sigma^2(1-\phi^2)\sum_{i=0}^{h-1}\phi^{2i}\\
&=\sigma^2(1-\phi^{2h}) .
\end{aligned}
$$

<a id="theory-9.5.3-p6"></a>
The disturbances have mean zero, so $\phi^hX_t$ is the expected departure. At $h=0$ the variance is zero, and at long leads it returns to $\sigma^2$.

</details>

### Will January be warmer than 7 °C?

<a id="theory-9.5.3-p7"></a>
Say a heating plan depends on whether a January averages above 7 °C. The seasonal cycle puts January at 6 °C, and by year 41 the trend has added 0.80 K. Take next January, with the trend continuing. One month on, 0.85 of December’s 0.075 K is left, or 0.064 K, and the SD around the expected value is 0.316 K. Use this start, then see what happens if you mistake the anomaly for it.

```python
def chance_above(threshold, forecast_month, start_departure, trend_continues):
    """Return expected January temperature and chance above a threshold."""
    if forecast_month < month_count or forecast_month % 12 != 0:
        raise ValueError("Choose a January after the record ends.")
    lead = forecast_month - (month_count - 1)  # months after December
    forced_month = forecast_month if trend_continues else month_count - 1
    expected = 6.0 + trend_per_year * forced_month / 12.0
    expected += start_departure * monthly_persistence**lead
    deviation = marginal_deviation * np.sqrt(
        1.0 - monthly_persistence ** (2 * lead)
    )
    return expected, 1.0 - NormalDist(expected, deviation).cdf(threshold)


next_january = month_count
for start_name, start_departure in (
    ("unforced departure", actual_departure),
    ("anomaly by mistake", december_anomaly),
):
    expected, chance = chance_above(7.0, next_january, start_departure, True)
    print(
        f"{start_name} {start_departure:+.3f} K:"
        f" {expected:.2f} °C, {chance:.0%} above 7 °C"
    )
```

```text
unforced departure +0.075 K: 6.86 °C, 33% above 7 °C
anomaly by mistake +0.545 K: 7.26 °C, 80% above 7 °C
```

<a id="theory-9.5.3-p16"></a>
The actual start gives a 33% chance. The anomaly gives 80%, because it already contains the trend and the forecast adds the trend again. That one mistake moves the answer across even odds.

### How long does a warm start last?

<a id="theory-9.5.3-p15"></a>
The actual start was too small to follow for long. From here on, leave the record’s December behind and suppose that it had been 0.6 K above its path, one SD of the variability.

| Lead | Left of the +0.6 K start, K | SD, K | Forced change since the start, K |
| ---: | ---: | ---: | ---: |
| 1 month | 0.510 | 0.316 | 0.002 |
| 6 months | 0.226 | 0.556 | 0.010 |
| 12 months | 0.085 | 0.594 | 0.020 |
| 24 months | 0.012 | 0.600 | 0.040 |
| 20 years | less than 0.001 | 0.600 | 0.400 |

<a id="theory-9.5.3-p4"></a>
A start of this size dominates the first months. The last column assumes that the trend continues. The start and the trend add equal amounts when $0.6\phi^h=0.02h/12$, after about 18 months. By then neither shifts a single month by much compared with its spread, an SD of almost 0.6 K.

### What about a January 20 years later?

<a id="theory-9.5.3-p17"></a>
Compare two example starts, 0.6 K above the path and 0.6 K below. For each, ask about next January and the January 20 years after it. Then keep the warm start and change the path, so that driver A stops rising after December of year 40. If A was the cause, the forced warming stays at its last value. If B was the cause, it continues. We assume that the forced temperature responds at once and that B keeps its past rate. With [heat storage](forcing-sensitivity-feedback.md#theory-9.2), warming could continue after a driver levels off.

```python
print("January of  start    forced trend  expected  chance above 7 °C")
for forecast_year in (41, 61):
    january = 12 * (forecast_year - 1)
    for start_departure, trend_continues in (
        (0.6, True), (-0.6, True), (0.6, False)
    ):
        expected, chance = chance_above(
            7.0, january, start_departure, trend_continues
        )
        path = "continues" if trend_continues else "stops"
        print(
            f"year {forecast_year}     {start_departure:+.1f} K"
            f"   {path:12s}  {expected:5.2f} °C  {chance:.0%}"
        )
```

```text
January of  start    forced trend  expected  chance above 7 °C
year 41     +0.6 K   continues      7.31 °C  84%
year 41     -0.6 K   continues      6.29 °C  1%
year 41     +0.6 K   stops          7.31 °C  84%
year 61     +0.6 K   continues      7.20 °C  63%
year 61     -0.6 K   continues      7.20 °C  63%
year 61     +0.6 K   stops          6.80 °C  37%
```

<a id="theory-9.5.3-p8"></a>
Next January depends on the start. A December 0.6 K above its path gives a chance of 84%, and one 0.6 K below gives 1%. Stopping the trend changes almost nothing. Twenty years later the start no longer matters. The chance is 63% if the trend continues and 37% if it stops. No observation of this December can choose between those two numbers. You need to know what caused the trend and what that cause will do next.

<a id="theory-9.5.3-p9"></a>
This is why attribution matters for a projection. If A stops rising, the expected forced warming over those 20 years is 0 K if A was the driver and 0.4 K if B was. If each supplied half, it is 0.2 K, and the chance for the later January is about 50%. The record we started with fits all three.

<a id="theory-9.5.3-p10"></a>
Real climates have memory on many time scales, so the change from start to path is gradual and depends on the variable and the place. For global sea surface temperature, the IPCC finds that external forcing contributes more skill than the starting state except in about the first year [[7]](#lee "Lee et al. (2021) · §4.2.3, p. 564 · Forcing contributes more skill than predicting internal variability except in the early stages, about one year for global sea surface temperature."). Our 18 months answers a narrower question. It compares two contributions to one expected temperature, for one chosen start and trend, and does not measure forecast skill.

<a id="theory-9.5.3-p11"></a>
How should you judge a projection when year 61 arrives? One January at 6.5 °C would not refute it. With the trend continuing, about one January in eight would be at least that cold. First check whether the driver followed the assumed path. Then compare averages over several years with the range that internal variability allows, as in [§9.5.2](#theory-9.5.2).

### What can one warming record tell us?

> In our constructed record, the last five years were 0.949 K warmer than the first five. That narrowly exceeds 0.911 K, the five-year limit when we look at four window lengths and know how the variability behaves. At most 5% of trend-free records made by that same process would pass any of the four limits. Fitting the noise to this record gives 1.17 K and reverses the result. That sensitivity check has no 5% guarantee. The record alone cannot name the cause, because two drivers with the same response in every month leave identical temperatures. A forecast for next month needs the present unforced departure. For a projection 20 years ahead, identifying the cause matters when the drivers follow different paths and produce different warming.

<a id="theory-9.5.3-p12"></a>
This chapter has followed one line of questions about the climate. Particles change [the energy balance](aerosol-radiative-effects.md#theory-9.1), and the climate [responds with feedbacks and delay](forcing-sensitivity-feedback.md#theory-9.2). To know the particles, we carried them [from source to monitor](transport-models.md#theory-9.3) and then worked [back from monitor to source](receptor-models.md#theory-9.4). The monitor and the warming record pose a common problem. To separate two possible causes, look for a measurement on which their predictions differ.

<a id="theory-9.5.3-p13"></a>
The Earth gives us one record and no second world to compare it with. A laboratory chamber can be emptied and refilled with a different starting mixture. What can a second run test that the first cannot? [Section 9.6](chamber-budgets.md#theory-9.6) uses synthetic chamber records to find out, and [Section 9.7](inverse-problems.md#theory-9.7) shows how to tell which features of an answer came from the observations.

[Part II opening and symbols](../parts/weather-climate/index.md) · [Index for Part II](../parts/weather-climate/subject-index.md)

## Sources

<a id="santer"></a>
[1] B. D. Santer and coauthors (2014). Volcanic contribution to decadal changes in tropospheric temperature. *Nature Geoscience* 7, 185–189. [doi:10.1038/ngeo2098](https://doi.org/10.1038/ngeo2098). [Open copy at NASA](https://ntrs.nasa.gov/citations/20150000723). Pp. 185–186 and 188, Fig. 1 and Methods. Return to [removing El Niño](#theory-9.5.1-p23).

<a id="glossary"></a>
[2] IPCC (2021). Annex VII: Glossary. In *Climate Change 2021: The Physical Science Basis*, Cambridge University Press, pp. 2215–2256. [doi:10.1017/9781009157896.022](https://doi.org/10.1017/9781009157896.022). [PDF](https://www.ipcc.ch/report/ar6/wg1/downloads/report/IPCC_AR6_WGI_AnnexVII.pdf). Pp. 2223, 2226 and 2244. Return to [detection](#theory-9.5.2-p1) or [the projection](#theory-9.5.3-p1).

<a id="chen"></a>
[3] D. Chen and coauthors (2021). Framing, Context, and Methods. In *Climate Change 2021: The Physical Science Basis*, IPCC, Cambridge University Press, pp. 147–286. [doi:10.1017/9781009157896.003](https://doi.org/10.1017/9781009157896.003). [PDF](https://www.ipcc.ch/report/ar6/wg1/downloads/report/IPCC_AR6_WGI_Chapter01.pdf). Cross-Working Group Box: Attribution, pp. 204–205. Return to [attribution](#theory-9.5.2-p1) or [the counterfactual](#theory-9.5.2-p18).

<a id="eyring"></a>
[4] V. Eyring and coauthors (2021). Human Influence on the Climate System. In *Climate Change 2021: The Physical Science Basis*, IPCC, Cambridge University Press, pp. 423–552. [doi:10.1017/9781009157896.005](https://doi.org/10.1017/9781009157896.005). [PDF](https://www.ipcc.ch/report/ar6/wg1/downloads/report/IPCC_AR6_WGI_Chapter03.pdf). §§3.2.1 and 3.3.1.1.2, pp. 429–430 and 441–442, Fig. 3.9 and Table 3.1. Our equation puts the chapter’s description into symbols. Return to [the variability check](#theory-9.5.2-p40), [the fingerprints](#theory-9.5.2-p19), [the scales](#theory-9.5.2-p20), [the simulations](#theory-9.5.2-p25) or [their limits](#theory-9.5.2-p26).

<a id="ecmwf"></a>
[5] European Centre for Medium-Range Weather Forecasts. [Data assimilation](https://www.ecmwf.int/en/research/data-assimilation). Undated web page, read 26 December 2026. Return to [the weather forecast](#theory-9.5.3-p1).

<a id="boer"></a>
[6] G. J. Boer, D. M. Smith, C. Cassou and coauthors (2016). The Decadal Climate Prediction Project (DCPP) contribution to CMIP6. *Geoscientific Model Development* 9, 3751–3777. [doi:10.5194/gmd-9-3751-2016](https://doi.org/10.5194/gmd-9-3751-2016). P. 3752 and Fig. 1. Return to [climate predictions](#theory-9.5.3-p1).

<a id="lee"></a>
[7] J.-Y. Lee, J. Marotzke, G. Bala and coauthors (2021). Future Global Climate: Scenario-Based Projections and Near-Term Information. In *Climate Change 2021: The Physical Science Basis*, IPCC, Cambridge University Press, pp. 553–672. [doi:10.1017/9781009157896.006](https://doi.org/10.1017/9781009157896.006). [PDF](https://www.ipcc.ch/report/ar6/wg1/downloads/report/IPCC_AR6_WGI_Chapter04.pdf). §4.2.3, pp. 563–564. Return to [initialization](#theory-9.5.3-p1) or [the first year](#theory-9.5.3-p10).

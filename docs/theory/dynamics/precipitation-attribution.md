---
theorySection: true
theorySymbols:
  C: local-station-number-concentration@theory-14.2.1-p4
  t: local-time@theory-14.2.1-p4
  α: local-apparent-loss-coefficient@theory-14.2.1-p4
  U: local-upwind-number-concentration@theory-14.2.1-p6
  τ: local-travel-time@theory-14.2.1-p6
  g: local-dry-transfer-factor@theory-14.2.1-p33
  B: local-predicted-dry-concentration@theory-14.2.1-p33
  H: local-logarithmic-shortfall@theory-14.2.1-p33
  m: local-minutes-after-noon@theory-14.2.1-p8
  u: natural-log-size@theory-14.2.1-p10
  n: number-spectrum@theory-14.2.1-p10
  J: local-number-flux-in-size@theory-14.2.1-p10
  s: local-time-along-path@theory-14.2.1-p10
  S: local-emission-rate@theory-14.2.1-p11
  M: local-mixing-rate@theory-14.2.1-p11
  K: local-collision-number-tendency@theory-14.2.1-p11
  k: local-dry-loss-coefficient@theory-14.2.1-p11
  I: local-rain-indicator@theory-14.2.1-p11
  λ: local-collection-coefficient@theory-14.2.1-p11
  T: local-wet-transit-time@theory-14.2.1-p18
  D: diameter@theory-14.2.1-p22
  V: local-drop-fall-speed@theory-14.2.1-p22
  E: local-collection-efficiency@theory-14.2.1-p22
  π: local-circle-constant@theory-14.2.1-p22
  f: local-drop-spectrum@theory-14.2.1-p23
  R: local-rain-rate@theory-14.2.1-p23
  P: local-observed-mean-depth@theory-14.2.2-p6
  F: local-forecast-mean-depth@theory-14.2.2-p6
  Q: local-adjusted-rainfall-ratio@theory-14.2.2-p7
  p: local-randomization-probability@theory-14.2.2-p9
description: Rain fell near Nanjing and a band of particles faded in the record. What came in on the wind? Then ask how much rain would have fallen without seeding.
---

# 14.2 Precipitation and event attribution

<a id="theory-14.2"></a>
<a id="theory-14.2-fig1"></a>
![Two ways to see fewer particles at a station in rain. Above, many particles enter the rainy stretch and fewer reach the station. Below, the incoming air already carries fewer particles. The dots illustrate relative abundance.](../../images/precipitation-attribution/toc.svg)

<a id="theory-14.2-p1"></a>
Near Nanjing on the afternoon of 24 August 2014, a particle counter showed a strong band around 100 nm in diameter. Around the time of heavy rain, the band faded sharply. Did the drops carry those particles to the ground? Look back along the wind. Calculated paths for air arriving earlier and later at the station reach in opposite directions, first south, then north. **Different air appears to have arrived.** How many particles did that air bring with it? The paths alone cannot tell us. [[1]](#supplement "Niu et al. (2023) · Supplement pp. 3–5 · Figs. S2–S4 · 24–25 August")

## Knowledge graph

<a id="theory-14.2-fig2"></a>
<img src="../../images/precipitation-attribution/graph.svg" width="440" alt="Wind sets which earlier upwind counts to use to predict arrivals without rain. Compare that prediction with counts by size in rain. For eligible periods randomly assigned to seeding or no seeding, divide the target rainfall ratio by the ratio of forecasts without seeding to adjust for weather. Wind can carry rain beyond the target in either group." />

<a id="theory-14.2-p2"></a>
When [fog cleared](fog-visibility.md#theory-14.1.2-p29), we asked what had left the instrument’s view. Here we can put a second instrument upwind. In [two invented showers](#theory-14.2.1), the count at the rainy station **falls by half**. In one, the final count matches what we would expect without rain. In the other, it falls **50% below that prediction**. Even then, the drops in our model collect far too little to explain the difference.

<a id="theory-14.2-p3"></a>
Now turn the question around. Can adding particles to clouds make more rain fall? In [the randomized Israel 4 trial](#theory-14.2.2), researchers used forecasts to adjust for weather differences between groups. They estimated **1.8% more rain** over the target, with a 95% interval from an 11% decrease to a 16% increase. Wind can carry rain beyond the target in either group. [[2]](#israel "Benjamini et al. (2023) · Table 2 · primary target and 95% interval")

<a id="theory-14.2.1"></a>
## 14.2.1 Scavenging versus advection

### Which sizes fell first near Nanjing?

<a id="theory-14.2.1-p1"></a>
Did every size fade at once? Rain can carry particles out of the air when falling drops catch them. This is one form of *wet scavenging*. How well a drop catches a particle depends on the sizes of both. At the SORPES station near Nanjing, Niu and colleagues measured how particle number varied with diameter from 6 to 800 nm every ten minutes. The band in the August record shows number per logarithmic interval of diameter. To count particles across a band, [integrate over that interval](../properties/size-distributions.md). That count says nothing directly about the mass deposited on the ground. [[3]](#niu "Niu et al. (2023) · §§2.1–2.2 · site and measurements")

<a id="theory-14.2.1-p30"></a>
Of 382 rain events with particle data, 170 met the team’s rain and surface weather criteria. The team required wind speeds below 4 m/s and a change in wind direction of at most 90° from start to finish. Two patterns stood out. [[3]](#niu "Niu et al. (2023) · §§2.1–2.2 and 3.1 · instruments, selection and groups")

| Pattern among screened events | Events | What changed |
| --- | ---: | --- |
| Gradual | 122 | The smallest particles declined first. The decline spread toward 100 nm. |
| Abrupt | 48 | Many sizes declined together near the end of rain. The strongest apparent removal lay around 70–300 nm. |

<a id="theory-14.2.1-p2"></a>
The authors grouped events by the particle changes themselves. In their Figure 3 the gradual records line up at the end of rain. The abrupt records line up at the rapid fall in particles, while rain can still be falling. So **48 of 170** describes how often they saw the abrupt pattern in this sample. It tells us neither how often rain caused it nor how long after rain began to expect it. [[3]](#niu "Niu et al. (2023) · Figs. 2–3 · size dependence and time origins")

<a id="theory-14.2.1-p3"></a>
Try [a gas that rain scarcely removes](air-mass-histories.md#theory-7.4.3-p3). The authors report a significant decline in carbon monoxide (CO) for the abrupt group and no significant change for the gradual group. Together with the estimated paths back from the station, this supports *advection*, the wind carrying different air past the monitor. Some abrupt cases lacked a clear change in path. And [two air masses can have much the same CO](air-mass-histories.md#theory-7.4.3-p4). In §7.4 we used CO to [estimate the mixture of two known air masses](air-mass-histories.md#theory-7.4.3-p5). Here we want to know how many particles of each size the wind brings in. We can measure them upwind and use CO to check the timing. [[3]](#niu "Niu et al. (2023) · §§3.2–3.3 · trajectories and group CO in Fig. 7a")

### What would have arrived without rain?

<a id="theory-14.2.1-p4"></a>
What can one station tell us? In each of two **invented showers**, rain lasts from noon to 13:00 and the station number concentration $C$ falls from **8,000 to 4,000** particles per reference cm³. We count particles outside drops with dry electrical mobility diameters from 100 nm up to but excluding 150 nm. Each reference cm³ represents the same mass of dry air. For positive counts at times $t_0$ and $t_1$ in seconds, the *apparent loss coefficient* $\alpha$ expresses the decline as a constant fractional rate.

<a id="theory-14.2.1-eq1" tabindex="-1"></a>
[Equation 14.2.1.1](#theory-14.2.1-eq1) · What one station sees

$$
\alpha=-\frac{\ln[C(t_1)/C(t_0)]}{t_1-t_0}
=\frac{\ln 2}{3600\ \text{s}}
\approx 1.93\times10^{-4}\ \text{s}^{-1}.
$$

<a id="theory-14.2.1-p5"></a>
The two showers give the same rate. But the station samples a succession of air parcels. How many particles did each bring in? Niu and colleagues used before and after medians and the rain duration in this calculation. We use instantaneous endpoints so that we can follow each arrival. [[3]](#niu "Niu et al. (2023) · §2.3 · Eqs. 1–3 and before and after medians")

<a id="theory-14.2.1-p6"></a>
Put a matching monitor 9 km upwind in dry air. Use the same size band and reference volume at both sites. Use a wind of 5 m/s along the route, faster than the Nanjing study allowed. The travel time $\tau$ is 9,000 divided by 5, or 1,800 seconds. Pair noon with 11:30 upwind and 13:00 with 12:30. Call the upwind concentration $U$.

<a id="theory-14.2.1-p33"></a>
On comparable dry days, divide the station count by the earlier upwind count to estimate the dry transfer factor $g$. Multiply the incoming count by $g$ to predict the dry arrival $B$. We can express the difference between prediction and observation as a dimensionless *logarithmic shortfall* $H$ or as a *fractional shortfall* $1-C/B$.

<a id="theory-14.2.1-eq2" tabindex="-1"></a>
[Equation 14.2.1.2](#theory-14.2.1-eq2) · Compare the same arrival

$$
\begin{aligned}
B(t)&=g(t)\,U(t-\tau),\\
H(t)&=\ln[B(t)/C(t)],\\
1-C(t)/B(t)&=1-\exp[-H(t)].
\end{aligned}
$$

<a id="theory-14.2.1-p7"></a>
Start with $g=1$, so we expect the earlier upwind count to arrive unchanged in dry air. In the **abrupt shower** (panel A), the upwind count halves at 12:20 and CO falls from 160 to 100 parts per billion. Both changes reach the station at 12:50, just as predicted. The shortfall is zero throughout. Replacement alone suffices, though a source could also have offset a loss.

<a id="theory-14.2.1-fig1"></a>
![Both invented showers start at noon. Both count axes start at zero. In A the upwind count halves 20 minutes after noon. After 40 minutes the station still reads 8,000 particles per reference cm³. After 50 minutes the dry prediction and station count fall together to 4,000. In B the dry prediction stays at 8,000. Ten minutes after noon, steady collection predicts 4,000 while the station reads 7,127. Both reach 4,000 by the end of the hour.](../../images/precipitation-attribution/charts.svg)

**Figure 14.2.1.1.** Each station reading samples a different arrival. In A, shift the dashed upwind record 30 minutes later to predict the station count. In B, we chose a steady collection rate to match the last reading. Rain covers only the final 3 km of the route. From 12:10 onward each parcel has spent ten minutes in rain, so the dash-dot prediction levels off while the station count keeps falling.

<a id="theory-14.2.1-p9"></a>
A *residual* like $H$ includes any error in our prediction. At 12:40 in panel A, the station reads 8,000 and the upwind monitor reads 4,000. Comparing simultaneous readings invents a doubling.

<a id="theory-14.2.1-p34"></a>
Would a 40-minute trip fit? At 12:40 we would use the noon count upwind and correctly predict 8,000. But at **12:55** we would use 12:15 upwind and still predict 8,000. The station already reads 4,000. Those extra ten minutes invent a **50% loss**. Check the timing of the whole step in both CO and particle counts. A single match can mislead.

<a id="theory-14.2.1-p8"></a>
In the **gradual shower** (panel B), CO holds at 160 parts per billion at both sites. The upwind count stays at 8,000. At the station we set $C=8000\times 2^{-m/60}$ in particles per reference cm³, where $m$ counts minutes after noon. At 13:00 we expected 8,000 and found 4,000. The fractional shortfall is **50%** and the logarithmic shortfall is $H=\ln 2\approx0.693$.

<a id="theory-14.2.1-p31"></a>
Even with the timing right, particles can grow out of the size band. To attribute the whole shortfall to drops, we must follow the same air, keep dry losses unchanged and rule out other changes in the count.

<details class="theory-proof">
<summary>Show full derivation · When does the shortfall measure capture?</summary>

<a id="theory-14.2.1-p10"></a>
Follow the air for time $s$ in seconds. Divide particle number by dry air mass and multiply by one fixed reference dry air density. Expansion alone now leaves the concentration unchanged. Use the same inlet, drying and size calibration at both sites. Seinfeld and Pandis write the number balance in particle volume. Here we use [logarithmic diameter](../properties/size-distributions.md#theory-3.1.2-p1). Let $u$ be the natural logarithm of the ratio of dry diameter to 1 nm, and $n_u$ the concentration per unit $u$. As particles grow, their number flux across a size boundary is $J=n_u\,\mathrm du/\mathrm ds$. Integrate from the lower to the upper edge of the band. [[4]](#drops "Seinfeld and Pandis (2016) · §13.5, p. 559 · Eq. 13.86 and Table 13.4 · number balance and growth")

<a id="theory-14.2.1-eq3" tabindex="-1"></a>
[Equation 14.2.1.3](#theory-14.2.1-eq3) · Number in the band and change due to growth

$$
\begin{aligned}
C&=\int_{u_{\text{low}}}^{u_{\text{high}}}n_u\,\mathrm du,\\
-\int_{u_{\text{low}}}^{u_{\text{high}}}
\frac{\partial J}{\partial u}\,\mathrm du
&=J(u_{\text{low}})-J(u_{\text{high}}).
\end{aligned}
$$

<a id="theory-14.2.1-p11"></a>
Add emissions $S$, net mixing $M$ including exchange with air above, and the net change $K$ from coagulation and breakup. A dry sink acts at rate $k$. Falling drops collect particles at a number-weighted rate $\lambda$ in this band. Both rates have units s⁻¹. Set $I=1$ in below-cloud rain and zero elsewhere. With no cloud exchange or return from evaporating drops the balance along the path is

<a id="theory-14.2.1-eq4" tabindex="-1"></a>
[Equation 14.2.1.4](#theory-14.2.1-eq4)

$$
\begin{aligned}
\frac{\mathrm d C}{\mathrm d s}
&= S+M+K+J(u_{\text{low}})-J(u_{\text{high}})\\
&\quad -(k+I\lambda)C.
\end{aligned}
$$

<a id="theory-14.2.1-p12"></a>
Each term counts particles per reference cm³ per second. Sum adjacent bands and the flux at each shared edge cancels. Coagulation can still reduce the total count. The transfer factor $g$ estimated on dry days can include mixing and emissions. Only in the following loss model do we identify it with survival against the dry sink alone. Keep just the two proportional losses. For a single connected path with positive counts, divide by $C$ and integrate from departure to arrival.

<a id="theory-14.2.1-eq5" tabindex="-1"></a>
[Equation 14.2.1.5](#theory-14.2.1-eq5) · Survival along the route

$$
\begin{aligned}
\ln\frac{C(t)}{U(t-\tau)}
&=-\int_{t-\tau}^{t} k\,\mathrm ds
  -\int_{t-\tau}^{t} I\lambda\,\mathrm ds,\\
g(t)&=\exp\left[-\int_{t-\tau}^{t} k\,\mathrm ds\right],\\
C(t)&=g(t)U(t-\tau)
\exp\left[-\int_{t-\tau}^{t} I\lambda\,\mathrm ds\right].
\end{aligned}
$$

<a id="theory-14.2.1-p13"></a>
If the dry loss would have been the same without rain, [Equation 14.2.1.2](#theory-14.2.1-eq2) now gives $H=\int_{t-\tau}^t I\lambda\,\mathrm ds$. Substitute $\ln C=\ln B-H$ into the station estimate and subtract the endpoint values.

<a id="theory-14.2.1-eq6" tabindex="-1"></a>
[Equation 14.2.1.6](#theory-14.2.1-eq6) · Change in supply and change in attenuation

$$
\alpha=\frac{\ln[B(t_0)/B(t_1)]+H(t_1)-H(t_0)}{t_1-t_0}.
$$

<a id="theory-14.2.1-p14"></a>
Constant attenuation cancels. The station could see no change even while every arriving parcel loses half its particles. In the abrupt shower the first term accounts for the entire apparent loss. Collection alone can only reduce the count in a parcel. Yet if successive parcels start with equal counts and spend progressively less time in rain at the same positive rate, more particles survive each trip. The station count rises and $\alpha$ is negative.

<a id="theory-14.2.1-p35"></a>
A source halfway along the route experiences only the remaining exposure. If several paths mix, add their contributions before taking the logarithm. A single path integral then generally fails. For a reading below detection, use the measurement limit to bound the result wherever possible. The logarithm of zero is undefined.

</details>

### How long was each parcel in rain?

<a id="theory-14.2.1-p15"></a>
Suppose steady rain covers the last 3 km of the route throughout the gradual shower. The station saw rain for **60 minutes**. The last parcel left the upwind monitor at 12:30 and travelled for **30 minutes**. It entered the rainy stretch at 12:50 and spent **10 minutes** there. To halve the count by collection alone takes six times the station rate. Dividing $\ln 2$ by 600 seconds gives **1.16 × 10⁻³ s⁻¹**. Dividing by one sixth of an hour gives the same rate in hourly units, **4.16 h⁻¹**.

<a id="theory-14.2.1-p16"></a>
What does that rate predict at **12:10**? From then on, every arrival has had the full ten minutes in rain. The count should already be **4,000** and stay there. The gradual record in panel B still reads **7,127**. A steady loss over this fixed stretch fails the timing test. Changing rain coverage or collection efficiency would change the prediction.

<a id="theory-14.2.1-p17"></a>
Keep both monitor records fixed. The first four lines show how changing the assumed travel time affects the fractional shortfall in panel A. A negative value means more particles arrived than predicted. In panel B, setting $g=0.8$ lowers the final dry prediction from 8,000 to 6,400 and leaves **37.5%** missing. The last two lines give the collection rates needed to explain each deficit in 600 seconds.

```python
from math import log

travel_minutes = 9000 / 5 / 60
for minute, lag in [(40, 0), (40, travel_minutes), (40, 40), (55, 40)]:
    upstream = 4000 if minute - lag >= 20 else 8000
    station = 4000 if minute >= 50 else 8000
    shortfall = 1 - station / upstream
    print(f"12:{minute}, lag {lag:g} min, fractional shortfall {shortfall:.0%}")

exposure_seconds = 3000 / 5
for dry_transfer in (1.0, 0.8):
    predicted = dry_transfer * 8000
    required_rate = log(predicted / 4000) / exposure_seconds
    shortfall = 1 - 4000 / predicted
    print(f"13:00, fractional shortfall {shortfall:.1%}, {required_rate:.3g} s^-1")
```

```text
12:40, lag 0 min, fractional shortfall -100%
12:40, lag 30 min, fractional shortfall 0%
12:40, lag 40 min, fractional shortfall 0%
12:55, lag 40 min, fractional shortfall 50%
13:00, fractional shortfall 50.0%, 0.00116 s^-1
13:00, fractional shortfall 37.5%, 0.000783 s^-1
```

<details class="theory-proof">
<summary>Show full derivation · The plateau and the dry comparison</summary>

<a id="theory-14.2.1-p18"></a>
Here $T$ measures seconds in rain. Integrate the rain indicator $I$ along the parcel’s path. During the shower a parcel can be wet for at most the time since noon or the time needed to cross 3 km, whichever is shorter. For a constant collection rate and steady supply, [Equation 14.2.1.5](#theory-14.2.1-eq5) reduces to

<a id="theory-14.2.1-eq7" tabindex="-1"></a>
[Equation 14.2.1.7](#theory-14.2.1-eq7)

$$
\begin{aligned}
T(t)&=\int_{t-\tau}^t I\,\mathrm ds
=\min(60m,600)\ \text{s},\\
C(t)/B(t)&=\exp[-\lambda T(t)],\\
\lambda&=\frac{\ln[B(t)/C(t)]}{T(t)}
\quad (T(t)>0).
\end{aligned}
$$

<a id="theory-14.2.1-p19"></a>
At 13:00, $B/C=2$. At 12:10, the same exposure gives $8000\exp[-\ln 2]=4000$. The invented record gives $8000\times 2^{-10/60}\approx7127$. Fit those first ten minutes instead and the model stays at 7,127 for the next fifty. When the rate varies, $H/T$ gives only the mean over the wet part of that path, still assuming that collection explains the whole shortfall.

<a id="theory-14.2.1-p20"></a>
Now use $g=0.8$ at 13:00. The predicted count is $0.8\times8000=6400$. The fractional shortfall is $1-4000/6400=0.375$ and $H=\ln(1.6)\approx0.470$. The required rate falls to $\ln(1.6)/600\approx 7.83\times10^{-4}$ s⁻¹. But the same factor at noon would predict 6,400 when we saw 8,000. We need independent evidence that transfer changed. Let it fall as $g=2^{-m/60}$ and we reproduce the entire gradual curve with no collection at all.

</details>

<a id="theory-14.2.1-p21"></a>
On dry days with similar wind, sources and mixing depth, match changes at the two monitors to estimate travel time $\tau$. Use the paired counts to estimate $g$. Set aside some comparable dry passages and see how widely their station-to-upwind ratios vary at that lag. For the shower, trace the air through successive radar images and check the rain against gauges along the route to estimate wet exposure.

<a id="theory-14.2.1-p36"></a>
A rain front can move at a different speed from the air. A wind shift can break the connection between monitors. Even with the right timing, mixing in air poor in particles but similar in CO can hide a change in supply. Sources along the route can raise $g$ above one.

<a id="theory-14.2.1-p37"></a>
How much spread would change our conclusion? At 13:00 in panel B, $g=0.5$ predicts exactly 4,000. That same factor at noon would predict 4,000 when we saw 8,000. A match at the end cannot explain the whole hour. Suppose the dry passages we set aside suggest a range of 0.45 to 0.55. The predicted count then runs from 3,600 to 4,400 and the fractional shortfall from **−11.1% to +9.1%**. Even its sign is uncertain.

### Could the drops collect that many particles?

<a id="theory-14.2.1-p22"></a>
Could falling drops below cloud account for the **50%** missing in panel B with $g=1$? A falling drop of diameter $D$ [sweeps out a cylinder](../clouds/cloud-processing-wet-deposition.md#theory-6.4.3-p1). Its cross section is $\pi D^2/4$ and here $V$ denotes its fall speed. Many small particles follow the air around the drop. The *collection efficiency* $E$ compares what the drop collects with what lay in the swept volume. [[4]](#drops "Seinfeld and Pandis (2016) · §20.3 · collision kernel and Fig. 20.6")

<a id="theory-14.2.1-p38"></a>
Compare two showers at 1 mm/h, each with a single drop diameter. Assume spherical particles at water density and at their dry size. Neglect vertical air motion and the particle’s size and settling speed relative to the drop’s. We chose generous upper values of $E$ above the Slinn curves for particle radii of 0.05–0.075 µm, the radii in our band. [[4]](#drops "Seinfeld and Pandis (2016) · Fig. 20.6 · Slinn model efficiencies")

<a id="theory-14.2.1-p39"></a>
At fixed rain rate the drop speed cancels. With rain rate $R$ in mm/h, $D$ in mm and a constant mean efficiency weighted by particle number in the band, the collection rate is $\lambda=3RE/(2D)$ in h⁻¹. Compare the **4.16 h⁻¹** needed to halve the count in ten minutes with the higher of the two rates below. At **0.075 h⁻¹**, only **1.24%** would be captured.

| Drop diameter (mm) | Generous upper value of $E$ | Rate at that value (h⁻¹) | Loss in 10 min |
| ---: | ---: | ---: | ---: |
| 2 | 0.001 | 0.00075 | 0.0125% |
| 0.2 | 0.01 | 0.075 | 1.24% |

<a id="theory-14.2.1-p40"></a>
How hard would it have to rain? Holding $D$ and $E$ fixed makes the collection rate proportional to the rain rate. With 0.2 mm drops and $E=0.01$, halving the count in ten minutes would take about **55 mm/h**. A change in the drop spectrum or efficiency would change that estimate.

<details class="theory-proof">
<summary>Show full derivation · From falling water to the fraction collected</summary>

<a id="theory-14.2.1-p23"></a>
Take $D$ in metres and $V$ in m/s. Let $f(D)\,\mathrm dD$ count drops per m³ in a narrow diameter interval, so $f$ has units m⁻⁴. Neglect vertical air motion and the fall speed and diameter of the aerosol relative to those of a drop. For a given particle size, multiply each drop’s swept volume per second by its efficiency and sum over drops per unit volume. For the rain rate $R$ in m/s, multiply drop volume by the number crossing unit area per second. [[3]](#niu "Niu et al. (2023) · Eq. 2 · collection by a drop spectrum") [[4]](#drops "Seinfeld and Pandis (2016) · Eq. 20.45 · number collisions")

<a id="theory-14.2.1-eq8" tabindex="-1"></a>
[Equation 14.2.1.8](#theory-14.2.1-eq8) · Collection and water flux

$$
\begin{aligned}
\lambda&=\int_0^\infty \frac{\pi D^2}{4}VE f(D)\,\mathrm dD,\\
R&=\int_0^\infty \frac{\pi D^3}{6}V f(D)\,\mathrm dD.
\end{aligned}
$$

<a id="theory-14.2.1-p24"></a>
The first integrand is the second times $3E/(2D)$. For a spectrum, average that factor with each size’s share of the water flux. For a single drop diameter and fixed efficiency, the factor comes outside the integral. For a band of aerosol sizes, average $E$ at each drop diameter, weighting each aerosol size by its current share of the number in the band. The next exponential assumes that this average and the rain rate stay constant during exposure. Use the same time unit for rain and collection, and the same length unit for rain depth and drop diameter.

<a id="theory-14.2.1-eq9" tabindex="-1"></a>
[Equation 14.2.1.9](#theory-14.2.1-eq9) · One diameter of drop

$$
\begin{aligned}
\lambda&=\frac{3R E}{2D},\\
1-C/B&=1-\exp\left[-\frac{3R E T}{2D}\right],\\
E_{\text{half}}&=\frac{2D\ln 2}{3RT}.
\end{aligned}
$$

<a id="theory-14.2.1-p25"></a>
The efficiency curves use particle **radius**. Halve 100–150 nm and convert to 0.05–0.075 µm. We chose loose upper values above the curves of Slinn (1983) reproduced by Seinfeld and Pandis across this interval. This also bounds the mean over particles in the band. For 0.2 mm drops, $3\times1\times0.01/(2\times0.2)=0.075$ h⁻¹. Ten minutes is one sixth of an hour, so the loss is $1-\exp(-0.075/6)\approx0.01242$. Halving would require $E\approx0.555$. For 2 mm drops the diameter is ten times larger and our upper efficiency ten times smaller. Divide the rate by 100 to get 0.00075 h⁻¹, then $1-\exp(-0.00075/6)\approx0.000125$. [[4]](#drops "Seinfeld and Pandis (2016) · Fig. 20.6 and Eqs. 20.55–20.57 · model efficiencies and collection rate")

<a id="theory-14.2.1-p29"></a>
We checked the swept volume with `get_sedimentation_kernel_sp2016` from Particula’s `particula.dynamics.coagulation.sedimentation_kernel` module. For a point particle at rest, use zero radius and settling speed. Give the drop its radius and fall speed. With `calculate_collision_efficiency=False` the pair kernel gives the volume swept per second at unit efficiency. Multiply by the prescribed efficiency and the number of drops per cubic metre. This checks the geometry. We still have to supply the efficiency. The [sedimentation coagulation guide](../../guide/processes/coagulation.md#sedimentation-coagulation) describes how Particula uses settling in a particle population. [[4]](#drops "Seinfeld and Pandis (2016) · §13A.3, p. 562 · Eq. 13A.4 · gravitational collection") [[5]](#software "Particula 0.5.0 · sedimentation kernel · geometric cross section")

</details>

<a id="theory-14.2.1-p26"></a>
These limits apply to the two model rains. A gauge alone gives no drop spectrum, and damp particles can grow before collection. Measure the drop spectrum and the sizes of the damp particles and predict a second band’s response before looking at its record. On the model efficiency curves, diffusion helps 15–25 nm particles reach the drops more readily than 100–150 nm particles. A reliably smaller shortfall in the finer band would challenge the model. Check each band’s dry transfer, the order of the size scans and whether a neighbouring band gained what this one lost. [[4]](#drops "Seinfeld and Pandis (2016) · Fig. 20.6 · size dependence of capture")

### What reaches the ground?

<a id="theory-14.2.1-p27"></a>
The calculation follows particles caught below cloud. [Scavenging can also begin inside a cloud](air-mass-histories.md#theory-7.4.3-p1) when water condenses on a particle or a cloud drop captures it. Evaporation can return material to the air. When does capture [count as deposition on snow](snow-impurities.md#theory-14.5.1-p16)? [[4]](#drops "Seinfeld and Pandis (2016) · pp. 856 and 874 · evaporation and in-cloud collection")

<a id="theory-14.2.1-p32"></a>
To check what reached the ground, multiply the concentration of a substance in collected rain by the water depth. If the concentration varies, weight each sample by its share of the collected water volume before taking the mean. A milligram per litre in 1 mm of rain gives 1 mg/m² because each square metre received one litre. That mass includes material carried down from the cloud. It cannot tell us how many particles the drops picked up below it.

<a id="theory-14.2.1-p28"></a>
What if we sample the air that remains after rain? In Canadian wildfire smoke, the answer depended on which plume served as the comparison. Taylor and colleagues sampled three plumes. For the one likely to have met precipitation, the slope of black carbon **mass concentration** against CO was about 11% of that in a plume of similar age, but 19% of that in an older plume. The core diameter dividing the black carbon mass in half was 152 nm in the plume likely to have met precipitation, compared with 194 and 196 nm in the others. [[6]](#smoke "Taylor et al. (2014) · Tables 1–2 · slopes and core sizes")

<a id="theory-14.2.1-p41"></a>
In the plume that likely met precipitation, the larger cores appear to have been lost preferentially. That is consistent with cloud activation, though the flight could not isolate that mechanism. Our below-cloud model favoured capture of finer particles when we counted whole particles by dry diameter. Here we compare mass by core diameter, and the initial mixture in the wet plume is unknown. Neither slope ratio gives the fraction deposited. [[6]](#smoke "Taylor et al. (2014) · Figs. 1–3 and 5 · Tables 1–2 · plume histories and black carbon")

<a id="theory-14.2.2"></a>
## 14.2.2 Matched storms and counterfactuals

### What would the storm have done without seeding?

<a id="theory-14.2.2-p1"></a>
We could not choose which smoke plume met rain. In a trial, we can randomly assign eligible periods to seeding or no seeding. Suppose an aircraft releases silver iodide to encourage ice to form in a cloud. A town downwind gets rain. This time the outcome is **precipitation**. Fix the target area and time window in advance and measure the mean depth of water that reached the ground in millimetres. What would have fallen there had the aircraft made no release? That missing outcome is the *counterfactual*. We can never observe both versions of this storm.

<a id="theory-14.2.2-p2"></a>
We can choose comparable opportunities. Match storms on moisture, rising motion, stage of development, wind and terrain before any release. If crews pick the most promising clouds, an unmeasured difference can still favour seeding. A stronger design decides eligibility first, then [uses chance to assign seeding or no seeding](../clouds/cloud-modification-electrification.md#theory-6.6.1-p5). Keep each period in its assigned group even if delivery fails. Count a measured zero as zero. Dropping dry periods would let the very outcome we want to explain choose the sample.

<a id="theory-14.2.2-p3"></a>
The Israel 4 experiment randomized eligible periods across seven rainy seasons from 2013/14 through 2019/20. Forecast rain, cold cloud tops, winds that could carry the material toward the target and operational checks helped determine eligibility. Only then did staff open a concealed assignment envelope. Seeding could use aircraft or ground generators. The unit was a 24- or 48-hour period. Of **206 periods**, 103 were assigned to seeding and 103 to no seeding. The 206 periods covered 231 rain days. Counting each day or gauge as a separate assignment would inflate the sample. No individual storm had an exact twin. [[2]](#israel "Benjamini et al. (2023) · §§3a–g and 4a · Figs. 1–2 and Table 1 · eligibility and assignment")

### Why does a difference of 2.50 mm give such a small estimate?

<a id="theory-14.2.2-p4"></a>
The primary target near Lake Kinneret had 36 planned gauges. The only gauge in subarea N9 never reported, so the estimate covers N6–N8. The researchers excluded missing readings from the average instead of entering zeros. The periods assigned to seeding got 2.50 mm more rain on average. The unseeded periods provide the control. To account for weather differences, the researchers later applied a forecast model without seeding to both groups. It predicted more rain in the group assigned to seeding. Chance can give one group more promising weather, even in a randomized experiment. [[2]](#israel "Benjamini et al. (2023) · §§3h, 4a–b, Table 2 · gauge coverage and primary target means per period")

| Mean depth per period (mm) | Assigned seeding | Assigned no seeding |
| --- | ---: | ---: |
| Gauges | 15.77 | 13.27 |
| Forecast without seeding | 11.90 | 10.21 |

<a id="theory-14.2.2-p5"></a>
The researchers compared the observed ratio with the ratio expected from weather alone. Gauges gave about 19% more rain in the first group. Forecasts already favoured it by about 17%. Dividing the gauge ratio by the forecast ratio gives $(15.77/13.27)/(11.90/10.21)\approx1.020$, or **about 2%** more rain using the rounded means. The paper reports **+1.8%**, with a **95% bootstrap interval from −11% to +16%**. This experiment leaves room for a useful gain and for a decrease. It establishes neither increased rainfall nor zero effect. [[2]](#israel "Benjamini et al. (2023) · §§3h and 4b · adjusted ratio and uncertainty")

<details class="theory-proof">
<summary>Show full derivation · Compare the two rainfall ratios</summary>

<a id="theory-14.2.2-p6"></a>
For each period, average the reporting gauges in N6–N8 and the forecasts at their corresponding grid points separately. Whenever a gauge is missing, omit its forecast point too. The N9 point therefore drops out every time. Average those period values within each assignment group. Write $P$ for the observed mean depth and $F$ for the forecast mean depth, both in mm. Subscripts 1 and 0 mean assigned seeding and assigned no seeding. The researchers applied the COSMO forecasts retrospectively, choosing them over another model because they tracked rain better on unseeded days. The randomly unseeded periods supply the observed control. The forecast helps account for weather differences between groups. [[2]](#israel "Benjamini et al. (2023) · §3h · forecasts, reporting gauges and double ratio")

<a id="theory-14.2.2-p7"></a>
Imagine that the gauges in both groups receive the same multiple of forecast rain. Then $P_1/F_1=P_0/F_0$, even if the forecast underpredicts every group mean. Divide these two multiples to cancel that common factor. Rearranging gives the adjusted ratio $Q$.

<a id="theory-14.2.2-eq1" tabindex="-1"></a>
[Equation 14.2.2.1](#theory-14.2.2-eq1) · Arithmetic with the printed means

$$
\begin{aligned}
Q&=\frac{P_1/F_1}{P_0/F_0}
=\frac{P_1/P_0}{F_1/F_0}\\
&=\frac{15.77/13.27}{11.90/10.21}
\approx\frac{1.18839}{1.16552}\approx1.01962,\\
100(Q-1)&\approx1.96.
\end{aligned}
$$

<a id="theory-14.2.2-p8"></a>
The table prints depths to hundredths of a millimetre. The unrounded means are unknown. As an illustration, using 15.7651 and 10.2051 in the numerator and 13.2749 and 11.9049 in the denominator gives about 1.018, consistent with the published ratio. The arithmetic uses ratios of group means, so an individual zero needs no adjustment. A common multiplier cancels, but forecast errors that differ systematically between groups need not cancel.

<a id="theory-14.2.2-p9"></a>
The four means leave out the scatter across periods. The authors used a bootstrap, repeatedly resampling the data to estimate how much the ratio could vary. Subtract one from each reported endpoint, 0.89 and 1.16, then multiply by 100 to get −11% and +16%. Separately, they reassigned periods 10,000 times under the trial’s assignment rules, allowing for the recorded assignment errors. The one-sided randomization test gave $p=0.40$. Under the hypothesis of no effect, a result more favourable to seeding was common. [[2]](#israel "Benjamini et al. (2023) · §§3h–i and 4a–b · randomization test and bootstrap interval")

</details>

<a id="theory-14.2.2-p10"></a>
Even a precise estimate for the target would leave a question about where the rain fell. Wind can carry rain beyond the target in either group. Trace where a release could travel, including into a control area or a later control period. Look beyond the target and past the end of the window. If rain fell earlier or farther upwind, one gauge could gain water while a wider region gained none. Even clear evidence that a release produced ice would leave open how much of that water would have fallen anyway.

<a id="theory-14.2.2-p11"></a>
Back at Nanjing, how much of the fading band did rain remove? We would need upwind counts by size and CO at the right times, comparable dry passages, the extent of rain along the path and measurements of what reached the ground. For seeding, the question is how much extra water reached the target. [Israel 4’s weather-adjusted estimate](#theory-14.2.2-p5) was a **1.8% increase**, but its 95% interval ran from **−11% to +16%**. Even with random assignment, we cannot tell whether the target gained rain.

<a id="theory-14.2.2-p12"></a>
In [§14.3](storm-electricity.md#theory-14.3-p1) we follow another property that a storm can carry from place to place. When a sensor finds a layer of electric charge, where did the charges separate and how did they get there?

[Part III opening and symbols](../parts/part-iii/index.md) · [Index for Part III](../parts/part-iii/subject-index.md)

## Sources

<a id="supplement"></a>
[1] G. Niu and others (2023). [Supplement to *The variation in the particle number size distribution during the rainfall*](https://doi.org/10.5194/acp-23-7521-2023-supplement). [PDF pp. 3–5](https://acp.copernicus.org/articles/23/7521/2023/acp-23-7521-2023-supplement.pdf#page=3), Figs. S2–S4. Return to [the August event and the three calculated paths](#theory-14.2-p1).

<a id="israel"></a>
[2] Y. Benjamini and others (2023). [The Israel 4 Cloud Seeding Experiment: Primary Results](https://doi.org/10.1175/JAMC-D-22-0077.1). *Journal of Applied Meteorology and Climatology* 62, 317–327. Pp. 318–323 (PDF 2–7), §§3–4, Figs. 1–3 and Tables 1–2. Return to [the estimate](#theory-14.2-p3), [assignment](#theory-14.2.2-p3), [gauge means](#theory-14.2.2-p4), [the comparison](#theory-14.2.2-p5), [forecast pairing](#theory-14.2.2-p6) or [uncertainty](#theory-14.2.2-p9).

<a id="niu"></a>
[3] G. Niu and others (2023). [The variation in the particle number size distribution during the rainfall: wet scavenging and air mass changing](https://doi.org/10.5194/acp-23-7521-2023). *Atmospheric Chemistry and Physics* 23, 7521–7534. Pp. 7522–7526 and 7528–7531 (PDF 2–6 and 8–11), §§2–3, Eqs. 1–3, Figs. 2–3 and 7. Return to [the measurements](#theory-14.2.1-p1), [screening](#theory-14.2.1-p30), [the two clocks](#theory-14.2.1-p2), [CO](#theory-14.2.1-p3), [the apparent rate](#theory-14.2.1-p5) or [the collection integral](#theory-14.2.1-p23).

<a id="drops"></a>
[4] J. H. Seinfeld and S. N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. Wiley, ISBN 9781118947401. §§13.5 and 13A.3, pp. 559 and 562 (PDF 587 and 590), Table 13.4 and Eqs. 13.86 and 13A.4. Chapter 20 and §§20.3–20.4, pp. 856, 869, 872 and 874 (PDF 884, 897, 900 and 902), Eqs. 20.45 and 20.55–20.57 and Fig. 20.6. Return to [the number balance](#theory-14.2.1-p10), [the two drop sizes](#theory-14.2.1-p22), [the swept volume](#theory-14.2.1-p23), [the choice of upper values](#theory-14.2.1-p38), [the efficiency limits](#theory-14.2.1-p25), [the pair kernel](#theory-14.2.1-p29), [the second particle band](#theory-14.2.1-p26) or [in-cloud capture](#theory-14.2.1-p27).

<a id="software"></a>
[5] Particula Developers. [Particula](https://doi.org/10.5281/zenodo.6634653), version 0.5.0. [Sedimentation kernel at the revision used](https://github.com/uncscode/particula/blob/e776ddd57d287006d3b7efce834f256bc1b0f334/particula/dynamics/coagulation/sedimentation_kernel.py#L61-L122). Return to [the geometric check](#theory-14.2.1-p29).

<a id="smoke"></a>
[6] J. W. Taylor and others (2014). [Size-dependent wet removal of black carbon in Canadian biomass burning plumes](https://doi.org/10.5194/acp-14-13755-2014). *Atmospheric Chemistry and Physics* 14, 13755–13771. Pp. 13757–13764 and 13766 (PDF 3–10 and 12), §§2.3–2.4, 3.1 and 3.2.2, Figs. 1–3 and 5, Tables 1–2. Return to [the comparison plumes](#theory-14.2.1-p28) or [the interpretation](#theory-14.2.1-p41).

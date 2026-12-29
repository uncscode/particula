---
theorySection: true
theorySymbols:
  C: local-number-concentration@theory-18.5.1-p3
  v: local-effective-deposition-speed@theory-18.5.1-p4
  A: local-surface-area@theory-18.5.1-p5
  t: local-exposure-time@theory-18.5.1-p5
  μ: local-expected-arrivals@theory-18.5.1-p5
  n: local-number-of-steps@theory-18.5.1-p10
  V: local-air-volume@theory-18.5.1-p13
  S: local-particle-source@theory-18.5.2-p10
  R: local-recirculated-flow@theory-18.5.2-p10
  η: local-assembly-efficiency@theory-18.5.2-p10
  L: local-other-clean-air-flow@theory-18.5.2-p10
  K: local-total-clean-air-flow@theory-18.5.2-p11
  τ: local-room-response-time@theory-18.5.2-p13
  f: local-break-even-speed-factor@theory-18.5.2-p18
description: Compare the air a particle counter samples with the air a wafer samples, and see how a cleaner room can still leave more particles on a surface.
---

# 18.5 Cleanrooms and surface contamination

<a id="theory-18.5"></a>
<a id="theory-18.5-fig1"></a>
![An airborne particle counter reads low. Below it, a bare witness wafer is clean at first and holds one speck later.](../../images/cleanrooms-and-surface-contamination/toc.svg)

<a id="theory-18.5-p1"></a>
A counter draws in one liter of room air and finds no particles. Beside it lies a *witness wafer*, a bare silicon disk left out to show what lands. We watch a marked patch of 1 cm² on it, clean at the start. After 100 minutes the patch has a speck on it. Is the counter wrong? Not necessarily. The two took different samples of the air, and neither could see what the other caught.

<a id="theory-18.5-p2"></a>
[Section 18.4](industrial-collectors-and-emissions-accounting.md#theory-18.4.2-p29) left us with this question. **Can a low airborne count guarantee a clean surface?** No. A count describes the air that was sampled. What lands also depends on how long the surface waits, how large it is and how readily particles cross to it. In our worked example, air ten times cleaner leaves the same average number of particles on a patch that waits ten times longer. Later we *recirculate* the air of a room, sending it through a filter and back, and double the recirculating flow just as a ten-minute exposure starts. The expected deposit falls by 43%. If we separately assume that particles also cross to the wafer twice as fast throughout, it rises by 14% instead.

## Knowledge graph

<a id="theory-18.5-fig2"></a>
<img src="../../images/cleanrooms-and-surface-contamination/graph.svg" width="360" alt="A counter and a wafer sample the same steady air at 1000 particles per cubic meter. With independent Poisson samples, the 1 L counter reads zero in 37% of trials. Even in those trials a 1 cm² wafer has about a 5.8% chance of at least one arrival over 100 minutes. Its effective deposition speed of 0.1 mm/s gives equivalent air volumes of 6 mL in ten minutes and 60 mL in 100 minutes and a mean of 0.06 arrivals in 100 minutes. A landing need not cause a defect. In a separate ten-minute example doubling recirculation as exposure starts lowers mean air concentration by 43%. The dashed arrow marks a separate assumption. If effective deposition speed also doubles, expected arrivals rise by 14%. Temperature and charge can affect that speed.">

<a id="theory-18.5-p3"></a>
Begin with the counter and the wafer, which share the same room air. The counter takes a full liter. In 100 minutes the patch collects, on average, as many particles as 60 mL of that air holds. The green bars show this equivalent volume growing as the wafer waits. The broken link between the two boxes says that a zero in one does not rule out a hit in the other. We take the two samples to be independent.

<a id="theory-18.5-p4"></a>
Below the wafer, an arrival is not yet a defect. The box at the bottom is a *separate* ten-minute case. Its solid arrow is recirculation cleaning the room air. Its dashed arrow is an assumption, that particles also reach the wafer faster. The two pull in opposite directions. All the numbers are predictions for an illustrative case.

<a id="theory-18.5.1"></a>
## 18.5.1 Rare counts and surface defects

### What does each one sample?

<a id="theory-18.5.1-p1"></a>
“Clean” can refer to at least five different things. Before we calculate, keep them apart.

| What we could count | What it leaves open |
| --- | --- |
| Particles in the air a counter sampled | Air elsewhere, or at another time |
| Particles per volume of air beside the wafer | How many of them land |
| Particles that landed | How many stay |
| Particles found on inspection | Those too small or too faint to find |
| Defects | Whether a particle caused the failure |

<a id="theory-18.5.1-p2"></a>
We follow the first three. Take inert particles in one narrow band of sizes around 1 micrometer (µm, a millionth of a meter), and let the counter and the wafer refer to that same band. The counter misses none of them. Every particle that lands *stays*, and nothing arrives by touch, in a liquid or from handling. These are our choices, made to isolate the air.

<a id="theory-18.5.1-p3"></a>
Let $C$ be the *number concentration*, the average number of particles per cubic meter of air. We take $C=1{,}000$ per cubic meter, steady, and the same at the counter and the wafer. A liter is a thousandth of a cubic meter, so a one-liter sample holds one particle on average.

<a id="theory-18.5.1-p4"></a>
How much air does the wafer sample? Divide the particles that land on each square meter per second by the concentration in the air. The result has units of speed. It is the *deposition speed* $v$ [[1]](#sp "Seinfeld & Pandis (2016) · §19.1, pp. 829–830, Eq. 19.1 · Deposition flux as a speed times the concentration at a stated reference height."). Flow, diffusion, settling and drift are all folded into it, so $v$ is not the speed of the air or of any one particle. Its value depends on where $C$ is measured. We use the air just outside the thin layer that the wafer itself depletes, and take $v=0.1\,\mathrm{mm/s}$.

<a id="theory-18.5.1-p5"></a>
Now watch the sensitive area $A$, our marked patch of 1 cm², for a time $t$. Multiply the concentration by the deposition speed, the area and the time to get $\mu$, the number of particles expected to land.

<a id="theory-18.5.1-eq1"></a>
[Equation 18.5.1.1](#theory-18.5.1-eq1)

$$
\mu=C\,v\,A\,t.
$$

<a id="theory-18.5.1-p6"></a>
The product $vAt$ is a volume. In 10 minutes it is 6 milliliters (mL), and in 100 minutes it is 60 mL. On average the patch collects as many particles as that much air contains. No such column of air slides down onto the wafer. This *equivalent* volume only lets us compare the patch with the counter’s 1,000 mL.

### Cleaner air, longer wait

<a id="theory-18.5.1-p7"></a>
Even over 100 minutes the patch samples much less air than the counter did, so most of the time nothing lands. To find how often, we use a *Poisson model*. Particles arrive singly at a steady average rate, and counts in disjoint time intervals are independent. The chance of at least one arrival is

<a id="theory-18.5.1-eq2"></a>
[Equation 18.5.1.2](#theory-18.5.1-eq2)

$$
\text{chance of any}=1-\exp(-\mu).
$$

| Particles per m³ | Exposure | Expected to land, $\mu$ | Chance of any |
| ---: | ---: | ---: | ---: |
| 1,000 | 10 min | 0.006 | 0.60% |
| 1,000 | 100 min | 0.060 | 5.8% |
| 100 | 100 min | 0.006 | 0.60% |

<a id="theory-18.5.1-p8"></a>
Compare the first and last rows. The air is ten times cleaner, the patch waits ten times longer, and the expected number is the same. A longer wait can cancel the whole benefit of cleaner air.

<details class="theory-proof">
<summary>Show full derivation · The same chance from two directions</summary>

<a id="theory-18.5.1-p9"></a>
**From the surface.** Each second, $CvA$ particles land on average. With $C$ in m⁻³, $v$ in m/s and $A$ in m², that is a number per second. Multiply by $t$ to reach [Equation 18.5.1.1](#theory-18.5.1-eq1). If the concentration or the speed changes with time, multiply each short interval by its $CvA$ and add the results.

<a id="theory-18.5.1-p10"></a>
Now return to steady air and a constant speed, so that equal steps of time have equal averages. Divide the exposure into $n$ such steps. In this approximation each step gives one landing with probability $\mu/n$ and none otherwise. The steps are independent, so the chances of *no* landing multiply. As the steps get shorter, the product approaches the probability of zero arrivals.

<a id="theory-18.5.1-eq3" tabindex="-1"></a>
[Equation 18.5.1.3](#theory-18.5.1-eq3) · Every step empty, as $n$ grows very large

$$
\begin{aligned}
\text{chance of none}&=\left(1-\frac{\mu}{n}\right)^{n}\\[5pt]
&\longrightarrow\exp(-\mu).
\end{aligned}
$$

<a id="theory-18.5.1-p11"></a>
**From the air.** Now fill an equivalent volume of 60 mL with air at 1,000 particles per cubic meter. The average content is $1{,}000\times6\times10^{-5}=0.06$ particles. If particles are scattered independently, cutting the *volume* into $n$ small cells gives the same product. The chance that the volume is empty is therefore the same, $\exp(-0.06)=94.2\%$.

<a id="theory-18.5.1-p12"></a>
**Check the limits.** With no time, no area or no particles, $\mu=0$ and the chance of any is zero. When $\mu$ is small the chance is close to $\mu$ itself, which is why 0.006 gives 0.60%.

</details>

### What does a zero rule out?

<a id="theory-18.5.1-p13"></a>
How often should we expect zero counts? Return to the counter that sampled one liter and keep the air at a *known* 1,000 particles per cubic meter. Treat the sampled air with the same Poisson model. The expected number is now the concentration times the sampled volume $V_\text{air}$, which is one particle. The chance of none is $\exp(-C\,V_\text{air})=\exp(-1)$, or 37%. A zero is an ordinary result here.

<a id="theory-18.5.1-p16"></a>
Does that zero make a hit on the patch less likely? In this known, steady air, with independent samples, it does not. A zero on the counter and at least one arrival on the patch happen together in $0.37\times0.058$, or about 2%, of trials. Among the trials with a zero, the chance of a hit is still 5.8%. The two instruments always catch different particles, but that alone does not make them independent. A burst that reached both would raise both counts.

<a id="theory-18.5.1-p22"></a>
Now suppose that we do *not* know the concentration, and the zero is all we have. How high must the concentration be before the chance of a zero falls to 5%?

<a id="theory-18.5.1-eq4"></a>
[Equation 18.5.1.4](#theory-18.5.1-eq4)

$$
C_{95}=\frac{-\ln 0.05}{V_\text{air}}\approx\frac{3.0}{V_\text{air}}.
$$

<a id="theory-18.5.1-p14"></a>
For one liter, $C_{95}$ is about 3,000 per cubic meter, *three times* the concentration we chose. This is a one-sided 95% upper limit. In any air dirtier than that, a sample like ours would read zero less than 5% of the time. The limit does not give the true value a 95% chance of lying below 3,000. It rests on [independent counts at a steady average rate](../measurements/inlet-sampling.md#theory-10.1.2-p5) and on a counter that misses nothing. To bring the limit down to 100 per cubic meter, about 30 liters would have to read zero.

<a id="theory-18.5.1-p15"></a>
What would the limit mean for the patch? At 3,000 per cubic meter, 0.18 particles are expected in 100 minutes, and the chance of any is 16%. So this zero cannot exclude even our 5.8% case. We may carry the limit across only if the sample stands for the air beside the wafer during the whole exposure, and only if we know $v$.

The program repeats the table and the limit. It needs only standard Python.

```python
import math

deposition_speed = 1e-4  # m/s, assumed
sensitive_area = 1e-4  # m², which is 1 cm²


def expected_arrivals(mean_concentration, minutes, speed_factor=1.0):
    """Mean number landing, from the average concentration in 1/m³."""
    exposure_time = minutes * 60  # s
    speed = deposition_speed * speed_factor
    return mean_concentration * speed * sensitive_area * exposure_time


def chance_of_any(expected):
    """Chance of at least one arrival, if arrivals are independent."""
    return -math.expm1(-expected)


for concentration, minutes in ((1000, 10), (1000, 100), (100, 100)):
    expected = expected_arrivals(concentration, minutes)
    print(f"{concentration:4d} per m³, {minutes:3d} min: "
          f"{expected:.3f} expected, {chance_of_any(expected):.2%} chance of any")

sampled_volume = 1e-3  # m³, which is 1 liter
upper_limit = -math.log(0.05) / sampled_volume
print(f"zero in 1 L: 95% upper limit {upper_limit:.0f} per m³")
```

```text
1000 per m³,  10 min: 0.006 expected, 0.60% chance of any
1000 per m³, 100 min: 0.060 expected, 5.82% chance of any
 100 per m³, 100 min: 0.006 expected, 0.60% chance of any
zero in 1 L: 95% upper limit 2996 per m³
```

### Groups, hotspots and bursts

<a id="theory-18.5.1-p17"></a>
The formula for the chance needs independent arrivals. Suppose instead that particles land in tight groups of ten, and that the groups arrive as a Poisson process. Keep the average at 0.06 particles in 100 minutes. Then only 0.006 groups are expected, and the chance of any arrival falls to 0.60%. Spread over 1,000 such areas, both cases leave about 60 particles. The single arrivals mark about 58 areas and the groups only about 6, usually with ten particles on each. *The same average can hide very different risks.*

<a id="theory-18.5.1-p18"></a>
A *hotspot* is a different failure. If the air beside the wafer holds ten times the concentration at the counter throughout, the average itself rises to 0.6 and the chance of any to 45%. The counter is right about its own air and wrong about the wafer’s.

<a id="theory-18.5.1-p21"></a>
A short *burst* can escape the counter altogether. Let all the particles come in one minute at 100,000 per cubic meter, with clean air before and after. The average over 100 minutes is still 1,000 per cubic meter, so 0.06 are still expected to land if $v$ does not change. For Poisson arrivals during that minute the chance of a hit is still 5.8%. Yet a liter drawn before or after that minute reads zero every time. No limit calculated from it can warn us, because the sample never met the burst.

### A speck is not yet a defect

<a id="theory-18.5.1-p19"></a>
Our count stops when a particle lands. An inspection counts something narrower, the particles that were *retained* and then *detected*. Some may leave before anyone looks, and some that stay may be missed. Even a particle that stays may sit where it does no harm, while another bridges two conducting lines. Each step needs its own measurement on the same surface, so we give no defect probability.

<a id="theory-18.5.1-p20"></a>
So far only the air and the clock have changed. We held $v$ at 0.1 mm/s without asking what sets it. What if two wafers wait equally long in the same air and one collects faster?

<a id="theory-18.5.2"></a>
## 18.5.2 Recirculation and directed drift

### Similar air, twice the deposit

<a id="theory-18.5.2-p1"></a>
In a paper published in 1988, Chirifu and colleagues reported a comparison of this kind from a clean booth. They blew charged latex spheres, 1 µm across, down onto a bare, horizontal 10 cm wafer, counted the particles in the air approaching it, and counted those on its surface as time passed. A metal plate behind the wafer held it at a chosen voltage. Compare two runs after 600 seconds [[2]](#chirifu "Chirifu et al. (1988) · Fig. 1 and Table 2, p. 22, and Fig. 6, p. 25, PDF pp. 2 and 5 · Upstream concentrations are printed in the legend. Deposits are our approximate readings of the plotted points at 600 s.").

| Wafer voltage | In the air, per cm³ | On the wafer, per cm² |
| ---: | ---: | ---: |
| 50 V | 0.066 | about 1.9 |
| 100 V | 0.067 | about 3.7 |

<a id="theory-18.5.2-p2"></a>
The air was nearly the same and the deposit about twice as large. The authors divide the deposit per area and time by the concentration in the *upstream* air approaching the wafer. It is the same ratio as ours, with a different reference point [[2]](#chirifu "Chirifu et al. (1988) · Eq. 3 and text, pp. 24–25, PDF pp. 4–5 · Upstream measurement and deposition velocity as flux over airborne concentration."). From our readings it is roughly 0.5 mm/s at 50 V and 0.9 mm/s at 100 V. Their own plot of speeds puts the two nearer 0.3 and 0.8 [[2]](#chirifu "Chirifu et al. (1988) · Fig. 8, p. 25, PDF p. 5 · Our approximate readings on a logarithmic axis, 1.0 µm, horizontal wafer."). The direction is clear, but the exact ratio is not. At 4,000 V the air held the *fewest* particles of all the runs, 0.054 per cm³, and the deposit grew fastest.

<a id="theory-18.5.2-p3"></a>
Why would voltage matter? Most of these particles carried negative charge, and a positive wafer pulls them in. That is our inference, reading the voltages printed without a sign as positive [[2]](#chirifu "Chirifu et al. (1988) · Table 2, p. 22, Eqs. 1–2 and Figs. 2–3, p. 23, PDF pp. 2–3 · Sign convention and measured charge distributions. The attraction is our inference from the signs."). The direction comes from [the charge and the field together](../properties/electrical-mobility.md#theory-3.6.3-eq1). Reverse one sign and the drift reverses, so “charged” alone does not tell us whether a wafer collects more. Nor does one speed describe every spot. On a *vertical* wafer held at 50 V or more, points near the edge collected faster than the center, while at 0 V they collected more slowly [[2]](#chirifu "Chirifu et al. (1988) · Fig. 9, p. 26, PDF p. 6 · Vertical wafer in vertical flow, 1.0 µm particles.").

<a id="theory-18.5.2-p4"></a>
In the two runs in our table, the air held about 66,000 particles per cubic meter, far more than in our example. The wafer had a bare conducting surface [[2]](#chirifu "Chirifu et al. (1988) · Text, p. 23, and Fig. 6, p. 25, PDF pp. 3 and 5 · Wafer surface and upstream concentrations."). The speeds belong to that wafer and those particles, but the lesson reaches further. Similar air can leave different deposits.

### Which way does a warm wafer push?

<a id="theory-18.5.2-p5"></a>
Temperature can also steer particles. In air that is warmer on one side, [a particle usually drifts toward the cooler side](../properties/drag-inertia-settling.md#theory-3.3.4-p2). To keep the direction clear, state the difference as wafer *minus* air. Other conditions being equal, if the wafer is warmer, the drift is away from it and $v$ falls. If the wafer is cooler, the drift is toward it and $v$ rises.

<a id="theory-18.5.2-p6"></a>
A separate experiment, shown by David Pui at a 1991 workshop, tested the warm side. For particles near 1.1 µm, the points with no temperature difference lie around 0.05 mm/s. With the wafer 10 K warmer they lie around 0.001 mm/s, tens of times lower. At 2 µm the same 10 K took the speed only from about 0.15 to 0.09 mm/s [[3]](#pui "Pui, in Baumgardner et al. (1991) · Figs. 26–27 and text, pp. 161–162, PDF pp. 179–180 · Our approximate readings of the experimental markers. Fig. 26 gives temperature differences in kelvin. Fig. 27 uses the same labels without the unit.").

<a id="theory-18.5.2-p7"></a>
From 0.05 to 1 µm, the talk describes a range where no deposition occurs on a warm wafer [[3]](#pui "Pui, in Baumgardner et al. (1991) · Fig. 26 and text, p. 161, PDF p. 179 · Numerical calculation for a warm wafer."). This is a calculation, and its curve drops off the bottom of the plot. The speed there is below the lowest value plotted, not necessarily zero. No warm-wafer point was plotted below 1 µm. The talk also expects a cold wafer to do the reverse, but it shows no measurement of one.

### Would faster air do the same?

<a id="theory-18.5.2-p29"></a>
More recirculation might also mean faster air past the wafer. The same talk shows calculated deposition speeds for free-standing horizontal wafers, 125 and 200 mm across, in smooth downward flow at 6.35 to 50.8 cm/s [[3]](#pui "Pui, in Baumgardner et al. (1991) · Fig. 25 and text, pp. 159–160, PDF pp. 177–178 · Numerical calculation for horizontal wafers in vertical laminar flow."). For the smallest particles, faster air thins the layer they must diffuse across, and more of them land. Near 1 µm the curves nearly coincide. For our size band and that arrangement, faster air alone gives no reason to expect a doubling.

<a id="theory-18.5.2-p8"></a>
These are two separate experiments and a calculation. Pui gives no particle charge for the temperature comparison [[3]](#pui "Pui (1991) · Figs. 26–27, pp. 161–162, PDF pp. 179–180 · No charge condition is given for the measured points."), and none of them covers a turbulent room, so we cannot multiply one effect by another.

<a id="theory-18.5.2-p25"></a>
We found no single study that reports the air beside the wafer, the deposit, the exposure, the charge, the temperature difference and tested defects together. In what follows, the room is therefore invented, and we *choose* how much $v$ changes.

### Clean the room faster

<a id="theory-18.5.2-p9"></a>
Leave the smooth downward flows and put our wafer, with its 1 cm² patch, in a room of 100 m³. This room is *well mixed*. At every moment the air beside the wafer holds the same concentration $C$ as the rest of the room. A steady source, independent of the air flow, releases particles into it. A loop draws room air through a filter and sends it back. At the moment the wafer is uncovered, we double the flow through that loop. By how much does the deposit fall?

<a id="theory-18.5.2-p10"></a>
Let $S=1{,}000$ particles per second enter from the source. The loop carries $R=1\,\mathrm{m^3/s}$, and the *whole filter assembly* removes a fraction $\eta=0.9$ of the particles in it, by number, at both flows. The effect is as if 0.9 of each cubic meter that goes around came back perfectly clean. All other losses together act like a further $L=0.1\,\mathrm{m^3/s}$ of clean air. They cover exhaust, replaced by particle-free air, and particles that settle on the room’s surfaces.

<a id="theory-18.5.2-p11"></a>
Add the loop’s clean share, $\eta R$, to $L$ to get the total clean-air flow $K$. With $V_\text{room}$ for the volume of the room, the number of particles in the air changes as the source adds them and the clean air removes them.

<a id="theory-18.5.2-eq1"></a>
[Equation 18.5.2.1](#theory-18.5.2-eq1)

$$
V_\text{room}\frac{dC}{dt}=S-KC,
\qquad
K=\eta R+L.
$$

<a id="theory-18.5.2-p12"></a>
The wafer can be left out of this balance. The patch’s $vA$ is only $10^{-8}\,\mathrm{m^3/s}$, far too little to change the room count. [The local filter loop in §19.3](../indoor/recirculation-connected-rooms.md#theory-19.3.1-p3) builds the same kind of balance for dust *mass*, with hourly rates, and treats the air that slips around a filter separately. Our 0.9 already includes it.

<a id="theory-18.5.2-p13"></a>
Before the change, $K=1.0\,\mathrm{m^3/s}$ and the room is steady at $C_\text{old}=S/K=1{,}000$ per cubic meter. Doubling $R$ raises $K$ only to 1.9 m³/s, because we hold the other losses fixed. From here on, $K$ is this new value. The concentration heads for $C_\text{new}=S/K=526$ per cubic meter, with a response time $\tau=V_\text{room}/K$ of 53 seconds.

<a id="theory-18.5.2-p30"></a>
The concentration now changes while the wafer waits. In each short interval, $CvA$ times the length of that interval is expected to land. If $v$ stays constant, these add up to $\overline{C}\,vAt$, where $\overline{C}$ is the *time average* of the concentration over the exposure. If $v$ changed during the exposure too, we would have to average the product $vC$. Here the average is

<a id="theory-18.5.2-eq2"></a>
[Equation 18.5.2.2](#theory-18.5.2-eq2)

$$
\overline{C}=C_\text{new}+\left(C_\text{old}-C_\text{new}\right)\frac{\tau}{t}\left[1-\exp\!\left(-\frac{t}{\tau}\right)\right].
$$

<a id="theory-18.5.2-p14"></a>
Over 10 minutes the average is 568 per cubic meter. If $v$ stays the same, the expected deposit falls from 0.0060 to 0.0034, a drop of **43%**. The final concentration is 47% lower, but the wafer was already exposed while the air was clearing.

<details class="theory-proof">
<summary>Show full derivation · The average, and a check by counting particles</summary>

<a id="theory-18.5.2-p15"></a>
**From the balance.** At the new steady value nothing changes, so $0=S-KC_\text{new}$. Subtract this from [Equation 18.5.2.1](#theory-18.5.2-eq1) and divide by $V_\text{room}$. The source cancels, and what remains is the *excess* over the new steady value. Since $C_\text{new}$ is constant, the excess shrinks in proportion to itself, starting from $C_\text{old}-C_\text{new}$. Average that excess from the start of the exposure to its end at $t$, with $t'$ for the time in between. Adding $C_\text{new}$ back gives [Equation 18.5.2.2](#theory-18.5.2-eq2).

<a id="theory-18.5.2-eq3" tabindex="-1"></a>
[Equation 18.5.2.3](#theory-18.5.2-eq3) · The excess decays, then its average

$$
\begin{aligned}
\frac{dC}{dt}&=-\frac{C-C_\text{new}}{\tau},\\[5pt]
C(t)-C_\text{new}&=\left(C_\text{old}-C_\text{new}\right)\exp\!\left(-\frac{t}{\tau}\right),\\[5pt]
\overline{C}-C_\text{new}&=\frac{1}{t}\int_0^{t}\left[C(t')-C_\text{new}\right]dt'\\[5pt]
&=\left(C_\text{old}-C_\text{new}\right)\frac{\tau}{t}\left[1-\exp\!\left(-\frac{t}{\tau}\right)\right].
\end{aligned}
$$

<a id="theory-18.5.2-p16"></a>
**From the particles.** The second route needs no integral of the curve. Count what entered and what is left in the air. The rest was removed, and with the new $K$ removal totals $K\,\overline{C}\,t$.

<a id="theory-18.5.2-eq4" tabindex="-1"></a>
[Equation 18.5.2.4](#theory-18.5.2-eq4) · Entered, plus the fall in the airborne stock

$$
K\,\overline{C}\,t=S\,t+V_\text{room}\left[C_\text{old}-C(t)\right].
$$

<a id="theory-18.5.2-p17"></a>
In 600 s, 600,000 particles enter. The stock in the air falls from 100,000 to 52,632, which adds 47,368. So 647,368 were removed. Divide by 1.9 m³/s and by 600 s to get 568 per cubic meter, the same average. **Check the limits.** For a very short exposure $\overline{C}$ stays at $C_\text{old}$, and for a very long one it tends to $C_\text{new}$. If the flow does not change, it is $C_\text{old}$ throughout.

</details>

### When faster deposition outweighs cleaner air

<a id="theory-18.5.2-p18"></a>
How much faster would particles have to land to erase that 43% drop? Suppose $v$ is higher by a factor $f$ from the moment the exposure begins until it ends. An electric field or a cooler wafer might do that. We have no measurement showing that stronger recirculation would, so this is a separate assumption. It applies only at the wafer, which leaves the room’s other losses $L$ as they were. The deposit is unchanged when $f\,\overline{C}$ equals the old concentration.

<a id="theory-18.5.2-eq5"></a>
[Equation 18.5.2.5](#theory-18.5.2-eq5)

$$
f=\frac{C_\text{old}}{\overline{C}}.
$$

<a id="theory-18.5.2-fig1"></a>
<img src="../../images/cleanrooms-and-surface-contamination/threshold.svg" width="360" alt="Break-even deposition speed-up against exposure time from 0.1 to 1000 minutes, on a logarithmic time axis. Recirculation doubles as exposure starts. The curve rises from almost 1 through 1.236 at 1 minute and 1.761 at 10 minutes, and levels off toward 1.9. Above the curve, more particles are expected to land than without the change. Below it, fewer land. A deposition speed 1.5 times the original breaks even at 2.8 minutes.">

**Figure 18.5.2.1.** The rise in deposition speed that cancels cleaner air, calculated for our invented room. Exposure starts when the recirculation doubles. The solid line is $f$ from [Equation 18.5.2.5](#theory-18.5.2-eq5), and the dashed line is its limit for long exposures. The dotted line marks a speed 1.5 times the old one, and the open circle where it breaks even. Every point compares two wafers exposed for the *same* time. Each deposition speed stays constant during that time.

<a id="theory-18.5.2-p19"></a>
Follow the dotted line from left to right. At 1.5 times the speed, exposures shorter than 2.8 minutes collect more, on average, than unchanged ones of the same length. Longer exposures collect less. These are *totals*. The arrival *rate* falls below its old value sooner, after 64 seconds, when the concentration has dropped to two thirds. The early lead then takes until 2.8 minutes to disappear. The table gives the expected deposit relative to a wafer exposed for the same time with neither change.

| Exposure | Average per m³ | Same speed | 1.5 times | 2 times |
| ---: | ---: | ---: | ---: | ---: |
| 1 min | 809 | 0.81 | **1.21** | 1.62 |
| 10 min | 568 | 0.57 | **0.85** | 1.14 |
| 100 min | 530 | 0.53 | 0.80 | 1.06 |

<a id="theory-18.5.2-p20"></a>
At twice the speed the answer never flips, because $f$ never exceeds 1.9 in this room. The wafer is then expected to collect more at every duration, even though the concentration ends up 47% lower. The limit of 1.9 comes from our chosen flows and efficiency, and another room can have a different one.

Run the next block after the first. It averages the room air over the exposure and compares equal times.

```python
room_volume = 100.0  # m³
particle_source = 1000.0  # particles per second
assembly_efficiency = 0.9  # by number, any bypass included
other_clean_air = 0.1  # m³/s, equivalent


def room_concentrations(minutes, old_flow=1.0, new_flow=2.0):
    """Return initial and exposure-mean concentrations in 1/m³."""
    exposure_time = minutes * 60  # s
    old_clean_air = assembly_efficiency * old_flow + other_clean_air
    new_clean_air = assembly_efficiency * new_flow + other_clean_air
    old_steady = particle_source / old_clean_air
    new_steady = particle_source / new_clean_air
    response_time = room_volume / new_clean_air
    elapsed = exposure_time / response_time
    excess_share = -math.expm1(-elapsed) / elapsed
    average = new_steady + (old_steady - new_steady) * excess_share
    return old_steady, average


for minutes in (1, 10, 100):
    initial, average = room_concentrations(minutes)
    unchanged = expected_arrivals(initial, minutes)
    ratios = [expected_arrivals(average, minutes, factor) / unchanged
              for factor in (1.0, 1.5, 2.0)]
    print(f"{minutes:3d} min: average {average:.0f} per m³, "
          f"break-even {initial / average:.2f}, "
          "ratios " + ", ".join(f"{ratio:.2f}" for ratio in ratios))
```

```text
  1 min: average 809 per m³, break-even 1.24, ratios 0.81, 1.21, 1.62
 10 min: average 568 per m³, break-even 1.76, ratios 0.57, 0.85, 1.14
100 min: average 530 per m³, break-even 1.89, ratios 0.53, 0.80, 1.06
```

<a id="theory-18.5.2-p21"></a>
**Try it.** Let the room settle for an hour at the higher flow *before* uncovering the wafer. If deposition speed rises to 1.5 times its old value, do we still expect more arrivals in the first minute? Keep the old 1,000 per cubic meter as the reference. The air now stays at about 526, so the ratio of expected arrivals is $1.5/1.9$, about 0.79, even for a short exposure. Doubling the speed still gives *more* arrivals, since $2/1.9$ is about 1.05.

### Measuring air and deposits together

<a id="theory-18.5.2-p22"></a>
Suppose a report says that the room count fell by half after a filter change, and concludes that the wafers are cleaner. To test it, change one setting at a time, holding flow fixed for the filter test and keeping the same filter for the flow test. Before and after the change, make the same *paired* measurement. Expose equal areas for equal times, and for the whole exposure sample the air *beside* the wafers in the same size band. Handle a matching set of wafers, the *blanks*, in the same way but keep them covered. In both runs, record air speed beside the wafer, voltage, particle charge and wafer-minus-air temperature difference.

<a id="theory-18.5.2-p24"></a>
**How many wafers would it take?** A whole wafer 10 cm across has 78.5 cm². If it collected evenly at our 0.1 mm/s, we would expect only 4.7 particles in 100 minutes at 1,000 per cubic meter, few enough for chance to hide a drop of half. So expose ten wafers together, and let particles arrive singly and independently. At the original flow the ten should collect about 47. Reset the room, then uncover ten more as the flow doubles. At unchanged $v$ they should collect about 25, because the average over *100* minutes is 47% lower. Each total is uncertain by [about its square root](../measurements/inlet-sampling.md#theory-10.1.2-p5), or 7 and 5. Arrivals in independent Poisson groups of ten would make those uncertainties about three times larger.

<a id="theory-18.5.2-p31"></a>
**What does the blank correct?** The average of matched blanks *estimates* what handling adds to an average wafer. It misses a speck that falls only when a cover comes off, and it brings scatter of its own. In an invented example, inspection finds 57 and 35 particles on the two exposed sets, and 10 on the ten blanks of each. The corrected totals are 47 and 25, a drop of 22. If all four totals are independent Poisson counts, their variances add. Estimating each variance by its count gives a standard error for the drop of about $\sqrt{57+35+10+10}$, or 11, half the drop itself. Sharing one set of blanks between the runs, or handling that varies from batch to batch, would change that sum.

<a id="theory-18.5.2-p32"></a>
A corrected total can come out near zero, or even negative, by chance. That means no *resolved* excess over handling. It does not show that nothing landed, and we should not divide by it. Read the table only when a difference stands out above this scatter. It assumes *matched recovery*, the same share of landed particles retained and detected in both runs, so that the share cancels in the ratio of the two deposits.

| Air beside the wafer | Wafer, less mean blank | What it suggests if recovery is matched |
| --- | --- | --- |
| Falls | Falls in proportion | Cleaner air, same deposition speed |
| Falls | Falls *more* than in proportion | Slower deposition, or air that cleared more than the counter showed |
| Falls | Falls less, or rises | Faster deposition, or arrivals the counter missed |
| Same | Rises or falls | A change in deposition speed or a missed exposure |
| Same, though the room count fell | Same | The room count does not represent the air there |
| Any | Usual average, but in clusters | The local rate may vary, or particles may arrive together |

<a id="theory-18.5.2-p23"></a>
Divide the corrected deposit by area, time and measured average concentration, and the result is only an *apparent* speed. If the counter reports half the true average, perhaps because it missed a burst, the apparent speed doubles. If only half the arrivals are retained and detected, it halves. Make both errors at once and it looks right. Sampling for half the time in steady air, by contrast, adds scatter but no bias.

<a id="theory-18.5.2-p33"></a>
Different causes can give the same inspection result. Hold deposition speed fixed and let the average concentration fall by 43% while recovery doubles from 40% to 80%. The expected count after blank correction rises by 14%, just as in our faster-deposition case, yet 43% *fewer* particles landed. A second air counter alone cannot detect a change in recovery. So test each cause by itself. A second instrument that follows short bursts beside the wafer checks the air. Wafers carrying a known number of particles, handled and inspected in the same way, check recovery. If both hold, vary voltage, temperature difference or air speed one at a time to see which reproduces the effect. If they do not, leave the cause open.

<a id="theory-18.5.2-p28"></a>
For clusters, compare maps of repeated exposures. If the same edge fills first each time, the local deposition speed or concentration may be higher there, even when particles arrive one by one. To test for groups, compare counts on the same patch across repeated exposures. More scatter than the Poisson model predicts could mean that particles arrived together or that exposure varied between runs.

<a id="theory-18.5.2-p26"></a>
> A low airborne count cannot guarantee a clean surface. A zero in one liter still allows about 3,000 particles per cubic meter at the 95% limit, and even known, steady air gives only an expected number of arrivals. In our example, air ten times cleaner leaves the same expected deposit after ten times the wait. Doubling the recirculation as exposure starts cuts the expected 10-minute deposit by 43%. If we separately assume that particles also reach the wafer twice as fast throughout, that deposit rises by 14% instead. To judge a surface, inspect it, and allow for particles that left or were missed. To judge a device, test the device.

<a id="theory-18.5.2-p27"></a>
This closes the chapter. We have followed particles made on purpose in a [dryer](industrial-sprays-and-drying.md#theory-18.1) or a [furnace](high-temperature-particle-synthesis.md#theory-18.2), and dust set loose by [handling and grinding](mining-and-mineral-processing.md#theory-18.3). Each particle can end in the *product*, in a [collector](industrial-collectors-and-emissions-accounting.md#theory-18.4), as a *deposit*, or as an *escape* to the air outside. A reading at one does not tell us about the others. In the rooms where people live, the air outside can come back in. When does it raise the count indoors? [Section 19.1](../indoor/entry-air-exchange.md#theory-19.1) begins there.

[Part VI opening and symbols](../parts/part-iv/index.md) · [Index for this part](../parts/part-iv/subject-index.md)

## Sources

<a id="sp"></a>
[1] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781119221166](https://books.google.com/books?vid=ISBN9781119221166). §19.1, pp. 829–830, Eq. 19.1. The book treats deposition from the atmosphere to the ground. We apply the same definition to a wafer.
Return to [the deposition speed](#theory-18.5.1-p4).

<a id="chirifu"></a>
[2] Satoru Chirifu, Masanori Inoue, Soichiro Sakata, Takanori Yoshida and Takao Okada (1988). *Study of Aerosol Deposition on Wafer Surface: Experimental Analysis*. Transactions of the Society of Heating, Air-Conditioning and Sanitary Engineers of Japan 13(37), 21–27. [doi:10.18948/shase.13.37_21](https://doi.org/10.18948/shase.13.37_21). Tables 1–2, Eqs. 1–3 and Figs. 2–4, 6, 8 and 9, printed pp. 22–26 (PDF pp. 2–6). Deposits and speeds are our approximate readings of the plots, which have no error bars. We do not use the speeds at 0 V as a baseline, because Figs. 4 and 8 disagree by more than ten times for the same particle size.
Return to [the two runs](#theory-18.5.2-p1), [the measured speed](#theory-18.5.2-p2), [charge and position](#theory-18.5.2-p3) or [the wafer surface](#theory-18.5.2-p4).

<a id="pui"></a>
[3] David Y. H. Pui, *Aerosol Sampling and Transport*, in Darrel Baumgardner, Barry Huebert and Chuck Wilson (July 1991), *Meeting Review: Airborne Aerosol Inlet Workshop*. NCAR Technical Note NCAR/TN-362+1A. [NASA record 19920008175](https://ntrs.nasa.gov/citations/19920008175). Printed pp. 159–162 (PDF pp. 177–180), Figs. 25–27. This is the transcript of a talk. Fig. 25 is calculated, for horizontal wafers in vertical laminar flow. For Figs. 26–27 the talk gives no particle charge, airborne counts, exposure times or error bars.
Return to [the warm wafer](#theory-18.5.2-p6), [the calculated gap](#theory-18.5.2-p7), [the air speed](#theory-18.5.2-p29) or [the comparison limit](#theory-18.5.2-p8).

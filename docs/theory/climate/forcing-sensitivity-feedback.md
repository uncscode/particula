---
theorySection: true
theorySymbols:
  F: local-forcing@theory-9.2.1-p1
  N: local-energy-imbalance@theory-9.2.1-p1
  T: local-global-temperature-change@theory-9.2.1-p1
  λ: local-feedback-parameter@theory-9.2.1-p2
  S: local-solar-irradiance@theory-9.2.1-p4
  A: local-planetary-albedo@theory-9.2.1-p4
  σ: local-stefan-boltzmann-constant@theory-9.2.1-p4
  ε: local-effective-emissivity@theory-9.2.1-p5
  C: local-heat-capacity-per-area@theory-9.2.1-p11
  t: local-time-since-forcing@theory-9.2.1-p11
  τ: local-time-constant@theory-9.2.1-p12
  c: local-feedback-contribution@theory-9.2.2-p2
  i: local-process-index@theory-9.2.2-p2
  f: local-feedback-factor@theory-9.2.2-p4
  x: local-responding-property@theory-9.2.2-p6
  p: local-probability-density@theory-9.2.2-p8
  γ: local-heat-exchange-coefficient@theory-9.2.3-p2
  a: local-share-of-warming@theory-9.2.3-p4
  ξ: local-random-flux@theory-9.2.3-p17
  s: local-standard-deviation@theory-9.2.3-p18
  m: local-one-step-memory@theory-9.2.3-p21
  n: local-step-number@theory-9.2.3-p21
  η: local-deep-uptake-efficacy@theory-9.2.3-p26
description: Give the planet one push of 3.9 W m⁻², follow the warming from the Planck response alone and with the other feedbacks too, and separate what is forced, what responds, what is delayed and what is noise.
---

# 9.2 Climate forcing, sensitivity and feedback

<a id="theory-9.2"></a>
<a id="theory-9.2-fig1"></a>
![One sudden push and what becomes of it. A downward arrow marks an imposed forcing of +3.9 W m⁻². Bars on one scale show the warming it causes, 1.18 K with the Planck response alone, and 3.25 K at the end with the other feedbacks too, water vapor, clouds and ice. The second bar is filled only to 2.34 K, the 72% reached 70 years after the push in a simple two-reservoir model with illustrative values. Both bars are marked as an example model. Below, variability is the temperature wandering around a dashed zero line. It averages to zero.](../../images/forcing-sensitivity-feedback/toc.svg)

<a id="theory-9.2-p1"></a>
How do forcing, feedback and variability differ? [Section 9.1](aerosol-radiative-effects.md) ended with a change in flux. Here we ask how far the temperature moves and how long it takes. Start with a planet in balance. Switch on a push that at first makes it gain 3.9 W m⁻² more than it loses, and keep the push on. Its size is close to the push from doubling carbon dioxide. If a warmer planet did nothing but emit more infrared radiation, called the *Planck response*, the surface would warm by **1.18 K** and stop. That response is already a feedback, the one that restores balance. Add the other feedbacks, from water vapor, clouds and ice, which together weaken that restoring, and our illustrative model warms by **3.25 K**. It takes its time. After seventy years the model’s surface has warmed by 2.34 K, only 72% of the way. Meanwhile weather and ocean currents keep disturbing the energy flow, and the temperature wanders. The push is the *forcing*. The change in energy flow that the warming brings about is *feedback*. The wandering is *internal variability*, and in our model the disturbances that drive it are *noise*. Forcing, feedback and noise are all flows of energy in W m⁻², so how can we tell them apart?

## Knowledge graph

<a id="theory-9.2-fig2"></a>
![A map of what sets the warming, for one illustrative case. Two fluxes that do not depend on the warming T reach the energy imbalance N, which is absorbed sunlight minus emitted heat and is zero at the start. Forcing F, here a sudden step of +3.9 W m⁻², is imposed from outside, ignores T and includes adjustments. It pushes N up. Noise ignores T, arises inside the climate, averages to zero and drives variability. It jiggles N. N and the surface warming T form a loop. N warms T, more slowly with more heat capacity C. The feedback flux λT, marked as the one that follows the warming, lowers N until N is zero. Its size is set by the restoring response λ, the extra energy lost per kelvin of warming. λ is the Planck response, 3.3, minus the other feedbacks, 2.1, which leaves 1.2 W m⁻² K⁻¹. The surface gives heat to the deep ocean through the exchange γ, which delays the surface warming. Two results sit at the bottom. How fast? In the shallow model the time constant C/λ is 6.7 years. In the two-reservoir model a fast part, 62% of the warming, has a time constant of 4.2 years, and a slow part, 38%, has one of about 230 years. A smaller λ is slower. How far? F/λ, 3.25 K, for any C and γ, and the same in both models. A smaller λ goes farther.](../../images/forcing-sensitivity-feedback/graph.svg)

<a id="theory-9.2-p2"></a>
Which flux follows the warming? Start at the top with the forcing $F$, the push. It is imposed from outside and ignores the warming $T$. It includes *adjustments*, the changes in air, clouds and some surface properties that the push would cause even with the global surface temperature held fixed. Beside it, the noise from weather and ocean ignores $T$ too, but it arises inside the climate and averages to zero. Both reach the energy imbalance $N$, the rate at which the planet gains heat. On the map, “zero at the start” means before the push and without noise. At the moment the push is switched on, $N$ jumps to 3.9 W m⁻² while $T$ is still zero. Then $N$ falls as the planet warms, although $F$ stays at 3.9. The flux that lowers it comes back from below, along the arrow that points up. Only the feedback follows the warming, by an amount $\lambda T$. Here $\lambda$ is the extra energy the planet loses for each kelvin of warming, so a larger $\lambda$ means less warming. We call it the *restoring response*. It is the Planck response less the part that the other feedbacks cancel. So two questions sort the three fluxes. Does it follow the warming? If not, is it imposed, or does the climate make it by itself?

<a id="theory-9.2-p3"></a>
Now follow the loop. An imbalance adds heat, heat raises the temperature, and a warmer planet loses more energy. The loop comes to rest when that extra loss equals the forcing. Two numbers, $F$ and $\lambda$, fix how far the warming goes. The heat capacity $C$, which is the heat the ocean stores per kelvin, and the exchange $\gamma$ with deep water do not appear in that answer. They decide how fast it goes. A *time constant* is the time a warming takes to cover 63% of the way to its own end. In the *shallow model*, which has only the upper ocean, it is 6.7 years. The *two-reservoir model* adds the deep ocean and splits the warming into two parts that start together. The fast part, 62% of the warming, has a time constant of 4.2 years. The slow part, the other 38%, has one of about 230 years. Those shares are what each part adds in the end. After four years the fast part has covered 63% of its own 62%, and the slow part has hardly begun, so only about 40% of the whole warming is there. The fast part is quicker than the shallow model because the cold deep ocean draws heat too, so the surface pauses sooner, at a lower temperature, and warms further as the deep ocean catches up. A smaller $\lambda$ makes the warming both larger and slower.

<a id="theory-9.2-p4"></a>
Each idea has its place below. Forcing is in [§9.2.1](#theory-9.2.1), feedback is in [§9.2.2](#theory-9.2.2), and variability is in §9.2.3 under [Internal variability](#theory-9.2.3-p16), after the delay caused by the deep ocean. Until then we leave the noise out. What does the loop look like as an equation?

<a id="theory-9.2.1"></a>
## 9.2.1 Energy balance and forcing

<a id="theory-9.2.1-p1"></a>
Average over the whole globe and draw the boundary at the top of the atmosphere. Let $N$ be the *energy imbalance*, the change in net downward energy flux from the starting balance, in W m⁻². Positive $N$ means the planet gains energy, the [sign used in §9.1](aerosol-radiative-effects.md#theory-9.1.1-p1). Let $T$ be the change in global surface temperature from that balance, in K. The IPCC, the Intergovernmental Panel on Climate Change, uses the global mean temperature of the air near the surface [[1]](#ar6 "Forster et al. (2021) · §7.1, p. 929 · Global surface air temperature is the measure of surface temperature change."). Our models use the warming of the upper ocean in its place. The *forcing* $F$, in W m⁻², is the imbalance a perturbation causes when the global surface temperature has not changed. Our planet starts in balance, so here $N$ is also the whole difference between absorbed sunlight and emitted heat. For a planet that starts out of balance the two differ, and $N$ is the change.

<a id="theory-9.2.1-p2"></a>
Warming changes the flux as well. For small changes that response is proportional to $T$. We write it as $-\lambda T$. The restoring response $\lambda$, in W m⁻² K⁻¹, says how much more energy the planet loses for each kelvin of warming. Many texts call it the *feedback parameter*. A stable climate has $\lambda>0$.

<a id="theory-9.2.1-eq1"></a>
[Equation 9.2.1.1](#theory-9.2.1-eq1) · The energy budget

$$
N=F-\lambda T .
$$

<a id="theory-9.2.1-p3"></a>
The equation already separates forcing from feedback. $F$ is the part that remains at $T=0$. The feedback term is the part that scales with $T$.

<a id="theory-9.2.1-p21"></a>
Check the sign and the definition whenever you meet $\lambda$ elsewhere. The IPCC assessment uses the same budget with the opposite sign for the coefficient. It writes $\Delta N=\Delta F+\alpha\,\Delta T$, so its $\alpha=-\lambda$ is negative [[1]](#ar6 "Forster et al. (2021) · Box 7.1, Eq. 7.1, pp. 931–932 · Linear energy budget at the top of the atmosphere and the sign of the feedback parameter."). Seinfeld and Pandis use the same letter for the reciprocal, a warming per W m⁻² [[2]](#sp "Seinfeld & Pandis (2016) · §23.7.1, pp. 952–953, Eqs. 23.20–23.21 · A sensitivity in K per W m⁻², written with the same letter."). Wallace and Hobbs use that sensitivity too [[3]](#wh "Wallace & Hobbs (2006) · p. 446, Eqs. 10.11–10.12 · A single layer responds to a step in forcing with a time constant equal to heat capacity per area times sensitivity."). To get the response time of a single layer, multiply its heat capacity per unit area by their sensitivity or divide it by our restoring strength.

<a id="theory-9.2.1-p19"></a>
The sign carries over from §9.1, but the letters do not. There, $F$ was a flux, $N$ a number of droplets and $T$ a transmitted fraction. That section also counted only sunlight, over one column. Here $N$ counts sunlight and infrared radiation over the globe. We still need a value for $\lambda$, and the simplest one comes from the starting balance.

### How strongly does a warmer planet emit?

<a id="theory-9.2.1-p4"></a>
Sunlight arrives with an irradiance $S_0=1361$ W m⁻² on a surface facing the Sun. The planet reflects a fraction $A=0.30$, its *planetary albedo*. This is the albedo of the whole planet, not of one cloud. A sphere has four times the area of the disk that intercepts the light, so the planet absorbs 238 W m⁻² averaged over its surface. In balance it emits the same amount. A black surface emits $\sigma$ times the fourth power of its absolute temperature, where $\sigma=5.67\times10^{-8}$ W m⁻² K⁻⁴ is the Stefan–Boltzmann constant. The temperature that matches is the *emission temperature* $T_{\mathrm{em}}$, about 255 K [[2]](#sp "Seinfeld & Pandis (2016) · Chapter 23, p. 937, Eq. 23.1 · Equilibrium emission temperature of 255 K, with a solar irradiance of 1368 W m⁻²."). A second textbook agrees [[4]](#stull "Stull (2017) · Chapter 21, p. 794, Eq. 21.3 · Emission temperature of 255.1 K, computed with an albedo of 0.294 instead of 0.30.").

<a id="theory-9.2.1-eq2"></a>
[Equation 9.2.1.2](#theory-9.2.1-eq2) · Absorbed sunlight equals emitted infrared

$$
\frac{S_0(1-A)}{4}=\sigma T_{\mathrm{em}}^4=\varepsilon\sigma T_{\mathrm{sfc}}^4 .
$$

<a id="theory-9.2.1-p5"></a>
The surface is warmer than that. Take its absolute temperature as $T_{\mathrm{sfc}}=288$ K, about 33 K above the emission temperature. Gases and clouds absorb infrared radiation from below and emit less to space from colder air. We sum up that effect in one number, the *effective emissivity* $\varepsilon=0.61$. It is the emission to space divided by $\sigma T_{\mathrm{sfc}}^4$. It is a bookkeeping device and says nothing about how well the ground itself emits.

<a id="theory-9.2.1-p6"></a>
Now warm the surface a little and hold everything else fixed. Emission to space rises. The rise per kelvin is the *Planck response* $\lambda_0$.

<a id="theory-9.2.1-eq3"></a>
[Equation 9.2.1.3](#theory-9.2.1-eq3) · The Planck response

$$
\lambda_0=4\varepsilon\sigma T_{\mathrm{sfc}}^3 .
$$

<a id="theory-9.2.1-p7"></a>
This gives 3.3 W m⁻² K⁻¹. The IPCC assesses the Planck response at −3.22 W m⁻² K⁻¹ in its sign [[1]](#ar6 "Forster et al. (2021) · Table 7.10, p. 978 · Assessed Planck response, with a very likely range of −3.4 to −3.0 W m⁻² K⁻¹."). Our single layer, with $\varepsilon$ held fixed, agrees to within 3%. For a doubling of carbon dioxide, a cloud textbook that uses our sign for $\lambda$ gets 1.22 K from the Planck response alone [[5]](#lm "Lohmann & Mahrt (2026) · §12.3, p. 421, Eq. 12.7 · Warming for doubled carbon dioxide from the Planck response alone."). Our 3.9 W m⁻² gives $3.9/3.31=1.18$ K.

<a id="theory-9.2.1-p20"></a>
The Planck response is itself a feedback, because it follows the warming, and it is counted inside $\lambda$. So we never compare a planet with feedbacks to one without. We compare the Planck response alone with the Planck response *and the other feedbacks*, such as water vapor, clouds and ice. The Planck response restores balance. The others together weaken that restoring, so the total $\lambda$ is smaller than $\lambda_0$.

### What belongs to the forcing?

<a id="theory-9.2.1-p8"></a>
Section 9.1 followed an [instantaneous change in flux](aerosol-radiative-effects.md#theory-9.1.1-p16) for one column, with nothing else allowed to respond. A global budget needs the *effective radiative forcing*. It is a global mean at the top of the atmosphere, and it includes adjustments. An *adjustment* is a response to the perturbation itself, in air temperature, water vapor, clouds or some surface properties, such as the brightness of the ground where vegetation changes. A *feedback* is a response to the change in global surface temperature [[1]](#ar6 "Forster et al. (2021) · Box 7.1, pp. 931–932, and §7.3.1, p. 941 · Adjustments and feedbacks separated by dependence on global surface temperature."). Adjustments usually take hours to months and feedbacks a year or more, but speed is not the definition. The test is whether the perturbation would cause the change with the global surface temperature held fixed. One cloud can do three things. Part of its change can be an adjustment to the carbon dioxide itself, part a feedback on the warming, and part a fluctuation that needs neither. Only the first part belongs to the forcing.

<a id="theory-9.2.1-p9"></a>
Doubled carbon dioxide shows the size of the difference. Its assessed effective forcing is 3.93 ± 0.47 W m⁻², where the range is 5–95%. Of this, 3.75 W m⁻² is the forcing after only the stratosphere has adjusted, and adjustments in the lower atmosphere and at the surface add 0.18 [[1]](#ar6 "Forster et al. (2021) · §7.3.2.1 and Table 7.4, p. 945 · Effective radiative forcing for doubled carbon dioxide and its adjustments."). We round the total to $F=3.9$ W m⁻² for our running example.

### What happens after a sudden push?

<a id="theory-9.2.1-p11"></a>
An imbalance has to go somewhere. Observations put 91% of the recent energy gain in the ocean [[1]](#ar6 "Forster et al. (2021) · §7.2.2.2, pp. 937–938 · Share of the energy gain taken up by the ocean."). So treat the climate as one well-mixed reservoir of water with *heat capacity* $C$ per unit area of the globe. $C$ is the heat stored per square meter for each kelvin of warming. We measure it in W yr m⁻² K⁻¹, where 1 W yr is $3.16\times10^7$ J. In these units its value equals the flux, in W m⁻², that warms the reservoir by 1 K in one year. The rate of warming with time $t$, in years since the forcing began, is the imbalance divided by $C$. This step assumes that all the heat warms one body.

<a id="theory-9.2.1-eq4"></a>
[Equation 9.2.1.4](#theory-9.2.1-eq4) · One reservoir

$$
C\frac{dT}{dt}=N=F-\lambda T .
$$

<a id="theory-9.2.1-p12"></a>
Switch on a constant $F$ at $t=0$, a *step* in the forcing. The warming rises quickly at first and then levels off. The *time constant* $\tau$, in years, is the time to cover 63% of the distance to the final warming. (In §9.1 the letter was an optical depth.) Seinfeld and Pandis reach the same form for a planet whose only response is its extra emission [[2]](#sp "Seinfeld & Pandis (2016) · §23.7.1, pp. 952–953, Eqs. 23.16–23.21 · Step response of a single heat reservoir. Eq. 23.18 is misprinted there, with a plus sign on the restoring term and without σ. Eq. 23.19 is right.").

<a id="theory-9.2.1-eq5"></a>
[Equation 9.2.1.5](#theory-9.2.1-eq5) · Warming and imbalance after a step

$$
\begin{aligned}
T&=\frac{F}{\lambda}\left(1-e^{-t/\tau}\right),\\
N&=F\,e^{-t/\tau},\qquad \tau=\frac{C}{\lambda} .
\end{aligned}
$$

<a id="theory-9.2.1-p13"></a>
The forcing and the imbalance are equal only at the first instant. After that $F$ stays at 3.9 W m⁻² while $N$ falls toward zero. The planet stops warming when the feedback term has grown to cancel the forcing. The push has not gone away. It has been matched.

<a id="theory-9.2.1-p14"></a>
Try $C=8$ W yr m⁻² K⁻¹, about 90 m of water over the 70% of the globe that is ocean. This is the shallow model, so it will warm faster than the example that opened the section. Section 9.2.3 adds the deep ocean. The code compares the Planck response alone with a smaller $\lambda$ of 1.2 W m⁻² K⁻¹, which §9.2.2 explains. Predict first. Which case is further from its final warming after one year?

```python
import numpy as np

stefan_boltzmann = 5.670374419e-8  # W/m²/K⁴
solar_irradiance = 1361.0  # W/m²
albedo = 0.30
surface_temperature = 288.0  # K

absorbed = solar_irradiance * (1 - albedo) / 4
emission_temperature = (absorbed / stefan_boltzmann) ** 0.25
emissivity = absorbed / (stefan_boltzmann * surface_temperature**4)
planck = 4 * emissivity * stefan_boltzmann * surface_temperature**3
print(f"absorbed sunlight      {absorbed:6.1f} W/m²")
print(f"emission temperature   {emission_temperature:6.1f} K")
print(f"effective emissivity   {emissivity:6.3f}")
print(f"Planck response        {planck:6.2f} W/m²/K")

forcing = 3.9  # W/m²
heat_capacity = 8.0  # W yr/m²/K, shallow model
years = np.array([1, 10, 70])
for name, feedback in (("Planck only", planck), ("with other feedbacks", 1.2)):
    time_constant = heat_capacity / feedback  # yr
    final = forcing / feedback  # K
    warming = final * (1 - np.exp(-years / time_constant))
    imbalance = forcing - feedback * warming
    print(f"\n{name}: final {final:.2f} K, tau {time_constant:.1f} yr")
    for year, kelvin, flux in zip(years, warming, imbalance):
        print(f"  year {year:2d}  T {kelvin:5.2f} K  N {flux:5.2f} W/m²")
```

```text
absorbed sunlight       238.2 W/m²
emission temperature    254.6 K
effective emissivity    0.611
Planck response          3.31 W/m²/K

Planck only: final 1.18 K, tau 2.4 yr
  year  1  T  0.40 K  N  2.58 W/m²
  year 10  T  1.16 K  N  0.06 W/m²
  year 70  T  1.18 K  N  0.00 W/m²

with other feedbacks: final 3.25 K, tau 6.7 yr
  year  1  T  0.45 K  N  3.36 W/m²
  year 10  T  2.52 K  N  0.87 W/m²
  year 70  T  3.25 K  N  0.00 W/m²
```

<a id="theory-9.2.1-p15"></a>
The case with the other feedbacks is further away. After one year it has covered 14% of its distance, against 34% for the Planck response alone. Yet the two have warmed by almost the same amount, 0.45 and 0.40 K. The initial rate is $F/C=0.49$ K per year, and it does not contain $\lambda$. Early warming tells us about heat capacity and very little about where the warming ends. The case with the other feedbacks also takes longer, 6.7 years against 2.4, because a weaker restoring response needs more warming to match the same forcing.

<details class="theory-proof">
<summary>Show full derivation · From the balance to the step response (Equations 9.2.1.6–9.2.1.7)</summary>

<a id="theory-9.2.1-p16"></a>
Let the surface warm from $T_{\mathrm{sfc}}$ to $T_{\mathrm{sfc}}+T$ with $\varepsilon$, $A$ and $S_0$ fixed. Expand the emission in powers of $T$ and use [Equation 9.2.1.2](#theory-9.2.1-eq2) to cancel the terms that balance.

<a id="theory-9.2.1-eq6" tabindex="-1"></a>
[Equation 9.2.1.6](#theory-9.2.1-eq6) · Linearize the emission

$$
\begin{aligned}
N&=F+\frac{S_0(1-A)}{4}-\varepsilon\sigma(T_{\mathrm{sfc}}+T)^4\\
&=F-4\varepsilon\sigma T_{\mathrm{sfc}}^3\,T-6\varepsilon\sigma T_{\mathrm{sfc}}^2\,T^2-\cdots\\
&\approx F-\lambda_0T .
\end{aligned}
$$

<a id="theory-9.2.1-p17"></a>
Dropping the $T^2$ term is an approximation, and [§9.2.3](#theory-9.2.3-p25) tests it. Now replace $\lambda_0$ by any constant $\lambda>0$ and start from $T=0$. Move the $\lambda T$ term in [Equation 9.2.1.4](#theory-9.2.1-eq4) to the left, multiply by $e^{\lambda t/C}$ and integrate from 0 to $t$.

<a id="theory-9.2.1-eq7" tabindex="-1"></a>
[Equation 9.2.1.7](#theory-9.2.1-eq7) · Integrate the budget

$$
\begin{aligned}
\frac{d}{dt}\left(T\,e^{\lambda t/C}\right)&=\frac{F}{C}\,e^{\lambda t/C},\\
T\,e^{\lambda t/C}&=\frac{F}{\lambda}\left(e^{\lambda t/C}-1\right),\\
T&=\frac{F}{\lambda}\left(1-e^{-\lambda t/C}\right) .
\end{aligned}
$$

<a id="theory-9.2.1-p18"></a>
Put this into $N=F-\lambda T$ to get $N=Fe^{-t/\tau}$ with $\tau=C/\lambda$. As a check, integrate $N$ over all time. The heat stored is $F\tau=CF/\lambda$, the heat capacity times the final warming.

</details>

<a id="theory-9.2.2"></a>
## 9.2.2 Feedbacks and equilibrium sensitivity

<a id="theory-9.2.2-p1"></a>
Why should $\lambda$ be 1.2 and not 3.3? A warmer planet does more than emit. Warm air can hold more water vapor, which traps infrared radiation. Snow and ice retreat and uncover darker ground. Clouds change. Each of these alters the flux at the top, and each follows the temperature.

<a id="theory-9.2.2-p2"></a>
Number the processes with $i$. Let $c_i$ be the extra downward flux that process $i$ brings for each kelvin of surface warming, in W m⁻² K⁻¹. A positive $c_i$ adds energy as the planet warms, so it amplifies. To first order the contributions add, and each positive one takes something away from the restoring response.

<a id="theory-9.2.2-eq1"></a>
[Equation 9.2.2.1](#theory-9.2.2-eq1) · Net restoring response

$$
\lambda=\lambda_0-\sum_i c_i .
$$

<a id="theory-9.2.2-p3"></a>
The table gives each response as the change in net downward flux per kelvin, in W m⁻² K⁻¹ and with the IPCC’s sign [[1]](#ar6 "Forster et al. (2021) · Table 7.10, p. 978 · Assessed feedback parameters with likely and very likely ranges."). A *very likely* range spans the 5–95% interval [[1]](#ar6 "Forster et al. (2021) · §7.1, p. 929 · Very likely ranges are 5–95%."). The Planck row is $-\lambda_0$, the four rows below it are the $c_i$, and the net is $-\lambda$. The *lapse rate* is the rate at which air cools with height. Its feedback comes from a change in that rate as the planet warms [[1]](#ar6 "Forster et al. (2021) · §7.4.2.2, p. 969 · The lapse-rate feedback as a flux change from a non-uniform change of the temperature profile."). The fifth row collects changes in vegetation and changes in gases other than carbon dioxide, such as methane and ozone, and in aerosol [[1]](#ar6 "Forster et al. (2021) · §7.4.2.5, pp. 975–976 · Biogeophysical and non-CO₂ biogeochemical feedbacks.").

| Response | Central value, W m⁻² K⁻¹ | Very likely range, W m⁻² K⁻¹ | Confidence |
| --- | ---: | ---: | --- |
| Planck | −3.22 | −3.4 to −3.0 | High |
| Water vapor and lapse rate | +1.30 | 1.1 to 1.5 | High |
| Clouds | +0.42 | −0.10 to 0.94 | High |
| Surface albedo | +0.35 | 0.10 to 0.60 | Medium |
| Biogeophysical and non-CO₂ biogeochemical | −0.01 | −0.27 to 0.25 | Low |
| **Net** | **−1.16** | −1.81 to −0.51 | Medium |

<a id="theory-9.2.2-p14"></a>
The cloud range is wide enough to include zero. Two signs are assessed as virtually certain. The responses other than Planck add to a positive sum, and the net value is negative in the IPCC’s sign [[1]](#ar6 "Forster et al. (2021) · p. 978 · Virtually certain signs of the net feedback and of the sum without the Planck response."). These feedbacks amplify the warming, and the climate still settles.

<a id="theory-9.2.2-p15"></a>
We use $\lambda=1.2$ W m⁻² K⁻¹, an illustrative value close to that net. With $\lambda_0=3.31$ it needs contributions that add to 2.11 W m⁻² K⁻¹.

### How far does the warming go?

<a id="theory-9.2.2-p4"></a>
At equilibrium $N=0$, so the final warming is $T_{\mathrm{eq}}=F/\lambda$, called `final` in the code. To see what the feedbacks did, compare it with the warming from the Planck response alone, $T_0=F/\lambda_0$. Let the *feedback factor* $f$ be the fraction of the Planck response that the other processes cancel, $f=\sum_i c_i/\lambda_0$. It has no unit, and it is not the cloud fraction of §9.1. Then $\lambda=\lambda_0(1-f)$. In our example $f=0.64$. Cancelling 64% of the restoring response leaves 36% of it, so the warming must be 1/0.36, or about 2.8 times, as large.

<a id="theory-9.2.2-eq2"></a>
[Equation 9.2.2.2](#theory-9.2.2-eq2) · Equilibrium warming

$$
T_{\mathrm{eq}}=\frac{F}{\lambda}=\frac{T_0}{1-f} .
$$

<a id="theory-9.2.2-p5"></a>
The 1.18 K of the Planck response alone becomes 3.25 K. Some texts call $1/(1-f)$ the gain [[2]](#sp "Seinfeld & Pandis (2016) · §23.7.1, pp. 953–954, Eqs. 23.22–23.25 · Gain in terms of the feedback factor.") and others use that word for $f$ [[4]](#stull "Stull (2017) · §21.4.1, pp. 806–807, Eqs. 21.24–21.29 · Gain in terms of the feedback factor, with a warning about a second definition."), so we avoid it. Factors $f$ from separate processes add. The amplifications $1/(1-f)$ do not. Two processes with $f=0.3$ each amplify by 1.43 alone and by 2.5 together.

<details class="theory-proof">
<summary>Show full derivation · Add the feedbacks and carry an uncertainty (Equations 9.2.2.3–9.2.2.4)</summary>

<a id="theory-9.2.2-p6"></a>
Let $x_i$ be a property that follows surface temperature, such as the water vapor in the air or the area of ice (not the cosine $x$ of §9.1). The imbalance depends on temperature directly through emission and indirectly through every $x_i$. Apply the chain rule.

<a id="theory-9.2.2-eq3" tabindex="-1"></a>
[Equation 9.2.2.3](#theory-9.2.2-eq3) · Direct and indirect paths

$$
\frac{dN}{dT}=-\lambda_0+\sum_i\frac{\partial N}{\partial x_i}\frac{dx_i}{dT}
=-\lambda_0+\sum_i c_i=-\lambda .
$$

<a id="theory-9.2.2-p7"></a>
Then $F/\lambda=F/[\lambda_0(1-f)]=T_0/(1-f)$. The value of $f$ depends on which $\lambda_0$ we choose. The value of $\lambda$ and the final warming do not. A property can also change for other reasons. The part of its change that the perturbation causes at fixed global surface temperature is an adjustment and belongs to $F$. The part that the climate makes by itself, without needing any change in $T$, is noise and belongs neither to $F$ nor to the sum.

<a id="theory-9.2.2-p8"></a>
What does an uncertain $\lambda$ do to the warming? Let $\lambda$ vary, with probability density $p_\lambda$, and keep $F>0$. Each $\lambda>0$ gives one finite warming $T_{\mathrm{eq}}=F/\lambda$. Equal probabilities must match in corresponding intervals, which gives the density $p_T$ of the finite warmings.

<a id="theory-9.2.2-eq4" tabindex="-1"></a>
[Equation 9.2.2.4](#theory-9.2.2-eq4) · Density of the warming

$$
p_T(T_{\mathrm{eq}})=p_\lambda\!\left(\frac{F}{T_{\mathrm{eq}}}\right)\frac{F}{T_{\mathrm{eq}}^2} .
$$

<a id="theory-9.2.2-p9"></a>
Any probability at $\lambda\le0$ has no stable equilibrium and is missing from $p_T$, which then integrates to less than 1. If $p_\lambda$ is normal, it approaches a small constant as $\lambda$ falls to zero. The density of the warming then falls only as $1/T_{\mathrm{eq}}^2$, and the mean does not exist, even if the cases with $\lambda\le0$ are discarded. Use the median and percentiles.

</details>

### Why is the upper end so hard to limit?

<a id="theory-9.2.2-p10"></a>
Lower $\lambda$ from 1.2 to 0.8 W m⁻² K⁻¹ and the final warming rises by 1.63 K, from 3.25 to 4.88 K. Raise it by the same amount, to 1.6, and the warming falls by only 0.81 K. Dividing by $\lambda$ stretches the high side. To see the same stretch in a range, keep $F=3.9$ W m⁻² and let $\lambda$ follow a normal distribution. Center it on 1.16 W m⁻² K⁻¹, the assessed net value in our sign, and give it a standard deviation of 0.40. Its central 90% then runs from 0.50 to 1.82 W m⁻² K⁻¹. That interval is 1.32 wide, close to the 1.30 between the very likely bounds in the table. The normal shape is our choice, to illustrate the algebra, and the result is not an assessed range. About 0.2% of the distribution has $\lambda\le0$. Those cases never settle, so we count their warming as unlimited, beyond every percentile quoted here. The median is 3.4 K and the 5–95% range runs from 2.1 to 7.8 K. The spread in $\lambda$ is symmetric, but the upper end of the warming lies more than three times as far from the median as the lower end. If the other feedbacks cancel a little more of the Planck response than expected, only a small $\lambda$ is left, and small differences in what is left become large differences in warming.

<a id="theory-9.2.2-p11"></a>
The assessed range comes from more than this algebra. The *equilibrium climate sensitivity* (ECS) is the final warming for a sustained doubling of carbon dioxide from its preindustrial value. It leaves out the slow response of ice sheets and any feedback of the climate on the carbon dioxide concentration itself [[1]](#ar6 "Forster et al. (2021) · Box 7.1, p. 933 · Definition of equilibrium climate sensitivity and what it excludes."). A change of 1 °C is a change of 1 K. The IPCC’s estimate from physical processes alone uses the same central net value, −1.16 in its sign, and nearly the same spread, with an uncertain forcing as well, so it lands close to our numbers. It is 3.4 °C, with a very likely range of 2.1 to 7.7 °C [[1]](#ar6 "Forster et al. (2021) · §7.5.1.1, p. 994 · Sensitivity from process evidence only.").

<a id="theory-9.2.2-p16"></a>
The combined assessment of all lines of evidence is tighter. Its best estimate is **3 °C**, with a *likely* range of 2.5 to 4 °C and a very likely range of 2 to 5 °C [[1]](#ar6 "Forster et al. (2021) · §7.5.5, pp. 1006–1007, with Table 7.13 · Combined assessment of equilibrium climate sensitivity."). Each likely bound was placed about halfway between the best estimate and the very likely bound. That best estimate corresponds to a $\lambda$ of 1.3 W m⁻² K⁻¹ in our sign, not 1.16. Our 3.25 K lies inside the likely range and is not the best estimate.

### Can we read the sensitivity from warming so far?

<a id="theory-9.2.2-p12"></a>
Rearrange the budget and it seems so. If we know the forcing, the imbalance and the warming to date, we can form the ratio $\lambda_{\mathrm{eff}}=(F-N)/T$, the *effective feedback parameter*. It says how far the planet’s energy loss has risen, in W m⁻², for each kelvin of warming to date. The IPCC did this with changes from 1850–1900 to 2006–2019. Its central values are $F=2.20$ W m⁻², $N=0.59$ W m⁻² and $T=1.03$ K [[1]](#ar6 "Forster et al. (2021) · §7.5.2.1, p. 996 · Changes in forcing, imbalance and temperature between 1850–1900 and 2006–2019."). This $N$ is a change and [not today’s whole imbalance](#theory-9.2.3-p40). The values give $\lambda_{\mathrm{eff}}=(2.20-0.59)/1.03=1.56$ W m⁻² K⁻¹. Divide the 3.93 W m⁻² of doubled carbon dioxide by that and the *effective* sensitivity is 2.5 °C, as the IPCC reports, with a 5–95% range of 1.6 to 4.8 °C [[1]](#ar6 "Forster et al. (2021) · §7.5.2.1, pp. 995–997 · Effective sensitivity from the historical record."). The calculation assumes that today’s ratio lasts until equilibrium. The final warming $F/\lambda$ needs the value at equilibrium instead.

<a id="theory-9.2.2-p17"></a>
The two need not agree. The energy lost per kelvin depends on where the surface warms, which is called the *pattern effect*. The IPCC has high confidence that $\lambda_{\mathrm{eff}}$, in our sign, will fall as the pattern of warming evolves, and low confidence that this happens within this century [[1]](#ar6 "Forster et al. (2021) · p. 992 · Confidence that the net feedback becomes less negative as the pattern of warming evolves."). A smaller value at the end means more warming. One allowance for that raises the estimate to 3.5 °C, with a range of 1.7 to 13.8 °C [[1]](#ar6 "Forster et al. (2021) · §7.5.2.1, pp. 995–997 · Sensitivity from the historical record with an allowance for the pattern effect.").

<a id="theory-9.2.2-p13"></a>
The numbers 2.5 and 3.5 are not two rival measurements of one quantity. The first is the sensitivity if today’s $\lambda_{\mathrm{eff}}$ persisted. The second estimates where the warming would end if $\lambda_{\mathrm{eff}}$ falls as the pattern evolves. Such a fall does not require the processes behind $\lambda$ to change. Section 9.2.3 shows a [model with a fixed $\lambda$](#theory-9.2.3-p51) in which $\lambda_{\mathrm{eff}}$ still falls. Both describe where the warming ends and not when. So far the model has one heat capacity and one time constant. Is one enough?

<a id="theory-9.2.3"></a>
## 9.2.3 Transient response

<a id="theory-9.2.3-p1"></a>
The upper ocean, stirred by wind, warms within years. The water below takes up heat slowly. A single $C$ has to stand for both. Seinfeld and Pandis quote about 1 GJ m⁻² K⁻¹ for one reservoir [[2]](#sp "Seinfeld & Pandis (2016) · §23.7.1, pp. 952–953, Eqs. 23.13–23.14 · Heat capacity of a one-reservoir climate."), which is 32 W yr m⁻² K⁻¹, four times that of our shallow model. With $\lambda=1.2$ it gives a time constant of 26 years, too slow for the surface and too fast for the deep ocean.

### What does a second reservoir change?

<a id="theory-9.2.3-p2"></a>
Split the ocean in two. The upper reservoir has heat capacity $C_{\mathrm{up}}$ and temperature change $T$, the same surface temperature as before. The deep reservoir has $C_{\mathrm{deep}}$ and $T_{\mathrm{deep}}$. Heat flows down in proportion to the temperature difference, with an *exchange coefficient* $\gamma$ in W m⁻² K⁻¹.

<a id="theory-9.2.3-eq1"></a>
[Equation 9.2.3.1](#theory-9.2.3-eq1) · Two reservoirs

$$
\begin{aligned}
C_{\mathrm{up}}\frac{dT}{dt}&=F-\lambda T-\gamma(T-T_{\mathrm{deep}}),\\
C_{\mathrm{deep}}\frac{dT_{\mathrm{deep}}}{dt}&=\gamma(T-T_{\mathrm{deep}}) .
\end{aligned}
$$

<a id="theory-9.2.3-p3"></a>
Add the two lines and the exchange cancels. Without noise, the total rate of heat storage per unit area is still $N=F-\lambda T$. Take $\lambda$ and $\gamma$ to be positive. At equilibrium the exchange stops, both reservoirs reach $F/\lambda$, and neither heat capacity nor $\gamma$ appears in the answer. We take $C_{\mathrm{up}}=8$ and $C_{\mathrm{deep}}=100$ W yr m⁻² K⁻¹ with $\gamma=0.7$ W m⁻² K⁻¹. The deep value is about 1100 m of water over the ocean area. All three are our own illustrative choices and not assessed values.

<a id="theory-9.2.3-p4"></a>
The step response, derived below, has two time constants, $\tau_{\mathrm{fast}}$ and $\tau_{\mathrm{slow}}$. Let $a_{\mathrm{fast}}$ and $a_{\mathrm{slow}}$ be the shares of the final surface warming that arrive with each. They add to 1.

<a id="theory-9.2.3-eq2"></a>
[Equation 9.2.3.2](#theory-9.2.3-eq2) · Surface warming after a step

$$
T=\frac{F}{\lambda}\left[1-a_{\mathrm{fast}}e^{-t/\tau_{\mathrm{fast}}}-a_{\mathrm{slow}}e^{-t/\tau_{\mathrm{slow}}}\right] .
$$

<a id="theory-9.2.3-p36"></a>
Why two stages? At first the deep ocean is still cold and draws heat at a rate $\gamma T$, on top of the $\lambda T$ lost to space. The surface behaves as if its restoring response were $\lambda+\gamma=1.9$ W m⁻² K⁻¹ instead of 1.2. It settles sooner, with a time constant of about $8/1.9=4.2$ years, but near $3.9/1.9=2.05$ K instead of 3.25 K. Then the deep water warms, its draw fades, and the surface creeps up the rest of the way with a time constant of about 230 years.

<a id="theory-9.2.3-p5"></a>
So the fast part carries 62% of the final warming and the slow part 38%. A share is not a date. The two parts run side by side, and the surface has covered 40% of the distance after 4.2 years and 62% only after 14. The IPCC describes the same split for its two-layer model, several years and then several centuries. There too the final warming depends only on the forcing and the net feedback [[1]](#ar6 "Forster et al. (2021) · §7.5.1.2, pp. 994–995 · Two time scales of a two-layer model and what sets its equilibrium.").

<details class="theory-proof">
<summary>Show full derivation · Two time constants and a steady ramp (Equations 9.2.3.3–9.2.3.5)</summary>

<a id="theory-9.2.3-p6"></a>
This derivation is ours. Measure both temperatures as departures from $F/\lambda$ and look for departures that shrink as $e^{-t/\tau}$. [Equation 9.2.3.1](#theory-9.2.3-eq1) allows this only if $1/\tau$ solves a quadratic equation. Its two roots have a known sum and product.

<a id="theory-9.2.3-eq3" tabindex="-1"></a>
[Equation 9.2.3.3](#theory-9.2.3-eq3) · Sum and product of the two rates

$$
\begin{aligned}
\frac{1}{\tau_{\mathrm{fast}}}+\frac{1}{\tau_{\mathrm{slow}}}&=\frac{\lambda+\gamma}{C_{\mathrm{up}}}+\frac{\gamma}{C_{\mathrm{deep}}},\\
\frac{1}{\tau_{\mathrm{fast}}\,\tau_{\mathrm{slow}}}&=\frac{\lambda\gamma}{C_{\mathrm{up}}C_{\mathrm{deep}}} .
\end{aligned}
$$

<a id="theory-9.2.3-p7"></a>
Both rates are real and positive for any positive parameters. When the deep reservoir is much larger, $\tau_{\mathrm{fast}}\approx C_{\mathrm{up}}/(\lambda+\gamma)$ and $\tau_{\mathrm{slow}}\approx C_{\mathrm{deep}}(1/\lambda+1/\gamma)$. These give 4.21 and 226 years, against the exact 4.16 and 229. Two starting conditions fix the shares. At $t=0$ the surface has not warmed, and its rate of warming is $F/C_{\mathrm{up}}$.

<a id="theory-9.2.3-eq4" tabindex="-1"></a>
[Equation 9.2.3.4](#theory-9.2.3-eq4) · Shares of the warming

$$
\begin{aligned}
a_{\mathrm{fast}}+a_{\mathrm{slow}}&=1,\\
\frac{a_{\mathrm{fast}}}{\tau_{\mathrm{fast}}}+\frac{a_{\mathrm{slow}}}{\tau_{\mathrm{slow}}}&=\frac{\lambda}{C_{\mathrm{up}}},\\
a_{\mathrm{fast}}&=\frac{\lambda/C_{\mathrm{up}}-1/\tau_{\mathrm{slow}}}{1/\tau_{\mathrm{fast}}-1/\tau_{\mathrm{slow}}} .
\end{aligned}
$$

<a id="theory-9.2.3-p8"></a>
The third line gives 0.618. For a forcing that grows steadily and reaches $F$ at time $t_{\mathrm{ramp}}$, add up the responses to many small steps, which means integrating [Equation 9.2.3.2](#theory-9.2.3-eq2). The result holds while the forcing is still growing.

<a id="theory-9.2.3-eq5" tabindex="-1"></a>
[Equation 9.2.3.5](#theory-9.2.3-eq5) · Warming under a ramp

$$
\begin{aligned}
T=\frac{F}{\lambda\,t_{\mathrm{ramp}}}\Big[t&-a_{\mathrm{fast}}\tau_{\mathrm{fast}}\left(1-e^{-t/\tau_{\mathrm{fast}}}\right)\\
&-a_{\mathrm{slow}}\tau_{\mathrm{slow}}\left(1-e^{-t/\tau_{\mathrm{slow}}}\right)\Big],\\
&\text{for }0\le t\le t_{\mathrm{ramp}} .
\end{aligned}
$$

</details>

<a id="theory-9.2.3-p9"></a>
Now compare three models that end at the same 3.25 K. The *two-reservoir model* is the one above. The *shallow model* keeps only the upper 8 W yr m⁻² K⁻¹. The *deep-mixed model* stirs both oceans into one reservoir of 108 W yr m⁻² K⁻¹. The code finds the two rates numerically and prints $T$, $T_{\mathrm{deep}}$ and $N$. It then adds a *ramp*, a forcing that grows steadily to 3.9 W m⁻² at year 70. A ramp is many small steps, so its warming at year 70 is the average of the step response over those 70 years ([Equation 9.2.3.5](#theory-9.2.3-eq5)). In the code, `lag` adds up how far the step response falls short of its final value. The `efficacy` stays at 1, where its terms change nothing, until we [discuss it below](#theory-9.2.3-p26).

```python
import numpy as np

forcing = 3.9  # W/m²
feedback = 1.2  # W/m²/K, lambda
upper, deep = 8.0, 100.0  # W yr/m²/K
exchange = 0.7  # W/m²/K, gamma
efficacy = 1.0  # no unit, eta, 1 means no pattern effect
ramp_years = 70.0  # time in which the ramp reaches the full forcing
final = forcing / feedback  # K, the same in every model

rate_matrix = np.array(
    [
        [-(feedback + efficacy * exchange) / upper, efficacy * exchange / upper],
        [exchange / deep, -exchange / deep],
    ]
)  # 1/yr
rates, vectors = np.linalg.eig(rate_matrix)
order = np.argsort(rates)
rates, vectors = rates[order], vectors[:, order]
parts = vectors * np.linalg.solve(vectors, [final, final])  # K, T and T_deep


def one_reservoir(year, heat_capacity):  # K after a step
    return final * (1 - np.exp(-year * feedback / heat_capacity))


def imbalance(surface, bottom):  # W/m², last term is zero when efficacy is 1
    drawn_down = exchange * (surface - bottom)
    return forcing - feedback * surface - (efficacy - 1) * drawn_down


print("time constants, yr:", (-1 / rates).round(1))
print("shares of warming: ", (parts[0] / final).round(2))
print("\n          two-reservoir model    shallow  deep-mixed")
print("year   T, K  T_deep, K  N, W/m²     T, K        T, K")
for year in (10, 70, 200, 300, 1000):
    surface, bottom = final - parts @ np.exp(rates * year)
    flux = imbalance(surface, bottom)
    print(f"{year:4d} {surface:6.3f} {bottom:10.3f} {flux:8.2f}", end="")
    print(f" {one_reservoir(year, upper):8.2f} {one_reservoir(year, upper + deep):11.2f}")

lag = parts @ (np.expm1(rates * ramp_years) / rates)  # K yr
surface, bottom = final - lag / ramp_years
flux = imbalance(surface, bottom)
print(f"\nramp, year {ramp_years:.0f}: T {surface:.2f} K, T_deep {bottom:.2f} K, T/T_eq {surface / final:.2f}")
print(f"N {flux:.2f} W/m², (F - N)/T {(forcing - flux) / surface:.2f} W/m²/K")
print(f"F/(lambda + eta*gamma): {forcing / (feedback + efficacy * exchange):.2f} K")
```

```text
time constants, yr: [  4.2 228.7]
shares of warming:  [0.62 0.38]

          two-reservoir model    shallow  deep-mixed
year   T, K  T_deep, K  N, W/m²     T, K        T, K
  10  1.879      0.087     1.65     2.52        0.34
  70  2.335      0.813     1.10     3.25        1.76
 200  2.732      1.869     0.62     3.25        2.90
 300  2.915      2.358     0.40     3.25        3.13
1000  3.234      3.208     0.02     3.25        3.25

ramp, year 70: T 2.06 K, T_deep 0.40 K, T/T_eq 0.63
N 1.43 W/m², (F - N)/T 1.20 W/m²/K
F/(lambda + eta*gamma): 2.05 K
```

<a id="theory-9.2.3-p11"></a>
No single reservoir matches both ends. The shallow model is finished within decades. The deep-mixed model starts far too slowly and then arrives too early. In the two-reservoir model the surface has covered 58% of the distance after 10 years and 72% after 70. It needs 307 years to reach 90%, against 207 in the deep-mixed model and 15 in the shallow model. The top panel of Figure 9.2.3.1 shows the three paths. Look for the pause after the first decade, where the fast part is done and the slow part has hardly begun. We return to the lower panel when we add noise.

<a id="theory-9.2.3-fig1"></a>
![Two panels show surface warming after a step forcing of 3.9 W m⁻². The top panel runs from year 1 to year 1000 on a logarithmic axis, and all three models head for 3.25 K. At year 10, the shallow model has warmed 2.52 K, the two-reservoir model 1.88 K and the deep-mixed model 0.34 K. At year 70 they stand at 3.25, 2.34 and 1.76 K. The bottom panel adds noise to the two-reservoir model. One noisy run wanders around the noise-free response, mostly within ±0.18 K, and the mean of 1000 runs lies on that response before and after the step. A line marks the final 3.25 K, still well above the surface at year 150.](../../images/forcing-sensitivity-feedback/response.svg)

[**Figure 9.2.3.1.**](#theory-9.2.3-fig1) Surface warming after a step of 3.9 W m⁻² with $\lambda=1.2$ W m⁻² K⁻¹. Top, three models with the same final warming that differ only in how they store heat. The two-reservoir curve is [Equation 9.2.3.2](#theory-9.2.3-eq2). The shallow and deep-mixed curves use [Equation 9.2.1.5](#theory-9.2.1-eq5) with 8 and 108 W yr m⁻² K⁻¹. Dotted lines mark years 10 and 70. Bottom, the two-reservoir model with an assumed [white-noise flux](#theory-9.2.3-p17) of 0.5 W m⁻² (standard deviation of yearly means), from 30 years before the step. The band is ±2 standard deviations of yearly mean temperature, 0.09 K each in this model. The single run was chosen to look typical, and the open circles average 1000 runs. At year 150 the surface is still far from its final 3.25 K.

### Which flux is which at a given year?

<a id="theory-9.2.3-p12"></a>
Read the budget at four times for the two-reservoir step. All values except the first two columns are in W m⁻².

| Year | $T$, K | Forcing $F$ | Feedback $-\lambda T$ | Imbalance $N$ |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.43 | 3.90 | −0.52 | 3.38 |
| 10 | 1.88 | 3.90 | −2.25 | 1.65 |
| 70 | 2.34 | 3.90 | −2.80 | 1.10 |
| 200 | 2.73 | 3.90 | −3.28 | 0.62 |

<a id="theory-9.2.3-p13"></a>
The forcing column never changes. The feedback grows only because the surface warms, and the imbalance is what is left. In this model without noise, a positive imbalance means that more warming is on its way *if the forcing stays fixed*. Suppose instead that the forcing is cut from 3.9 to 3.0 W m⁻² at year 10, which adds a second step of −0.9 W m⁻². $N$ is still positive, 0.75 W m⁻², yet the surface cools from 1.88 to 1.66 K by year 22 before it turns and climbs toward 2.50 K. To check, subtract 0.9/3.9 of the step response, started at year 10. The surface cools whenever $N$ is smaller than the heat drawn down, $\gamma(T-T_{\mathrm{deep}})$, which is 1.25 W m⁻² at the cut.

<a id="theory-9.2.3-p40"></a>
For the real planet the assessed imbalance was 0.79 W m⁻² for 2006–2018, with a very likely range of 0.52 to 1.06 [[1]](#ar6 "Forster et al. (2021) · §7.2.2.2, pp. 937–938 · Earth’s energy imbalance for 2006–2018."). This is the whole imbalance in those years. The 0.59 W m⁻² in the [estimate of §9.2.2](#theory-9.2.2-p12) is the change since 1850–1900, when the planet was already slightly out of balance. Our $N$ is a change from the start, like the 0.59. Only that kind of value belongs in $(F-N)/T$, because $F$ and $T$ are changes too. Put 0.79 there by mistake and the effective sensitivity comes out near 2.9 °C instead of 2.5.

### What if the forcing grows slowly?

<a id="theory-9.2.3-p14"></a>
Real forcings build up. The *transient climate response* (TCR) is the warming when carbon dioxide, rising by 1% per year from its preindustrial value, has doubled, about year 70 [[1]](#ar6 "Forster et al. (2021) · Box 7.1, p. 933 · Definition of the transient climate response."). Such a rise makes the forcing grow almost in a straight line, and in practice the TCR is a 20-year mean centered on the doubling [[1]](#ar6 "Forster et al. (2021) · §7.5, p. 993 · A 1% per year increase as an approximately linear increase in forcing, and the 20-year mean."). Our ramp imitates it. At year 70 the surface stands at **2.06 K**, a little under two thirds of its final value. This is one model’s value at the instant of doubling, our stand-in for the TCR. The step gave 2.34 K at year 70 because its full forcing had acted all along, so a point on a step curve is not a TCR. The IPCC’s best estimate of the TCR is 1.8 °C, with a likely range of 1.4 to 2.2 °C and a very likely range of 1.2 to 2.4 °C [[1]](#ar6 "Forster et al. (2021) · §7.5.5 and Table 7.14, p. 1007 · Combined assessment of the transient climate response."). Our 2.06 K lies inside the likely range and is not the best estimate.

<a id="theory-9.2.3-p15"></a>
The early pause at $F/(\lambda+\gamma)=2.05$ K almost equals the ramp value. Is that a rule? Solve the first line of [Equation 9.2.3.1](#theory-9.2.3-eq1) for the temperature, $T=(F+\gamma T_{\mathrm{deep}}-C_{\mathrm{up}}\,dT/dt)/(\lambda+\gamma)$. The shortcut leaves out the last two terms. At year 70 of the ramp, $T_{\mathrm{deep}}=0.40$ K adds $0.7\times0.40/1.9=0.15$ K, and the heat still going into the upper ocean takes away 0.14 K. Each is about 7% of the 2.06 K, and they nearly cancel. How well they cancel depends on the heat capacities, on $\gamma$ and on the length of the ramp. For $\lambda$ from 0.8 to 1.6 W m⁻² K⁻¹ with our other settings, the error stays within about 0.5%, so trying those values will not expose the problem. Start from the original code each time and change one value.

| Edit | Ramp, K | $F/(\lambda+\gamma)$, K | Error of the shortcut |
| --- | ---: | ---: | ---: |
| none | 2.06 | 2.05 | −0.4% |
| `exchange` to 1.4 | 1.72 | 1.50 | −13% |
| `deep` from 100 to 50 | 2.17 | 2.05 | −5% |
| `ramp_years` to 140 | 2.26 | 2.05 | −9% |

<a id="theory-9.2.3-p41"></a>
The IPCC uses a relation of this form for the TCR, with its own assessed coefficient in place of $\gamma$, which also includes the [efficacy](#theory-9.2.3-p26) of ocean heat uptake [[1]](#ar6 "Forster et al. (2021) · §7.5.1.2, pp. 994–995 · Simplified transient response of a two-layer model with an assessed coefficient for ocean heat uptake."). The form is useful once that coefficient has been assessed for the purpose. Our $\gamma$ has not.

### Internal variability: what the climate does without a push

<a id="theory-9.2.3-p16"></a>
Set $F=0$ and the temperature still moves. Weather and clouds disturb the flux at the top from year to year, the ocean trades heat between its surface and its depths, and the heat capacity adds up those disturbances. The IPCC describes the first kind for a single reservoir. Its memory turns rapid, uncorrelated fluctuations in the radiation balance into slow variations of temperature [[1]](#ar6 "Forster et al. (2021) · §7.5.4.1, p. 1004 · A single heat reservoir turns white noise in the radiation balance into red temperature variability."). The idea goes back to Hasselmann’s 1976 model of a stochastic climate, as cited there. The formulas below are our own derivation.

<a id="theory-9.2.3-p17"></a>
We represent the source of internal variability by a *random flux* $\xi$, in W m⁻². We take $\xi$ to be *white noise*. Its average is zero, and its value at one time tells nothing about its value at any other. This flux is what we put in. The variability of $T$ is what comes out. It does have a memory, and it includes the feedback on every wandering of $T$. We let $\xi$ enter at the top of the atmosphere, so the imbalance $N$ now contains it. That is a choice. Heat that moves between the surface and the deep ocean can also change $T$, without any random flux at the top, and [one test below](#theory-9.2.3-p31) puts the noise there instead. The shallow model keeps the algebra short. The two-reservoir model is closer to a real ocean and is the one in Figure 9.2.3.1.

<a id="theory-9.2.3-eq6"></a>
[Equation 9.2.3.6](#theory-9.2.3-eq6) · Forcing, feedback and noise in the shallow model

$$
C\frac{dT}{dt}=N=\underbrace{F}_{\text{imposed}}-\underbrace{\lambda T}_{\text{follows }T}+\underbrace{\xi}_{\text{zero on average}} .
$$

<a id="theory-9.2.3-p18"></a>
Let $s_{\mathrm{flux}}$ be the standard deviation of $\xi$ averaged over intervals of length $\Delta t$, here one year. State that interval whenever you give the number, because a shorter average of rapidly varying noise has a larger spread. The standard deviation $s_T$ of the shallow model’s temperature at an instant follows when $\Delta t$ is short compared with $\tau$.

<a id="theory-9.2.3-eq7"></a>
[Equation 9.2.3.7](#theory-9.2.3-eq7) · Spread of the unforced temperature

$$
s_T\approx s_{\mathrm{flux}}\sqrt{\frac{\Delta t}{2\lambda C}} .
$$

<a id="theory-9.2.3-p19"></a>
We *assume* $s_{\mathrm{flux}}=0.5$ W m⁻² for yearly means. The spreads of temperature and of trends below scale in proportion to that choice. For the shallow model the equation gives 0.11 K. The two-reservoir model has 0.09 K, because heat exchanged with the deep ocean pulls the surface back too. That number comes from the noise check below, and twice it is the band of ±0.18 K in Figure 9.2.3.1. In the shallow model, on average 86% of the departure at any instant is still there a year later, however strong the noise. That memory makes trends out of nothing. The optional check below simulates 4000 climates with each model, and the text after it gives the results you need. Predict which $\lambda$, 0.8, 1.2 or 1.6 W m⁻² K⁻¹, lets the temperature wander most.

<details class="theory-proof">
<summary>Show full derivation · From random flux to temperature spread (Equations 9.2.3.8–9.2.3.9)</summary>

<a id="theory-9.2.3-p21"></a>
Hold the random flux constant within each interval $\Delta t$ and number the intervals with $n$. Here $\xi_n$ is the mean flux over interval $n$, and $T_n$ is the temperature at the instant when that interval starts. Within one interval the budget is a step problem, so [Equation 9.2.1.5](#theory-9.2.1-eq5) applies with $F+\xi_n$ as the forcing. Let $m=e^{-\Delta t/\tau}$ be the *memory*, the part of a departure that survives one interval.

<a id="theory-9.2.3-eq8" tabindex="-1"></a>
[Equation 9.2.3.8](#theory-9.2.3-eq8) · One interval to the next

$$
T_{n+1}=m\,T_n+(1-m)\,\frac{F+\xi_n}{\lambda} .
$$

<a id="theory-9.2.3-p22"></a>
Average over many climates. The random flux drops out, and the mean settles at $F/\lambda$. Now take the variance. The noise in interval $n$ is independent of $T_n$, so variances add, and once the spread is steady it is the same on both sides.

<a id="theory-9.2.3-eq9" tabindex="-1"></a>
[Equation 9.2.3.9](#theory-9.2.3-eq9) · Steady spread

$$
\begin{aligned}
s_T^2&=m^2s_T^2+(1-m)^2\,\frac{s_{\mathrm{flux}}^2}{\lambda^2},\\
s_T^2&=\frac{s_{\mathrm{flux}}^2}{\lambda^2}\,\frac{1-m}{1+m}
=\frac{s_{\mathrm{flux}}^2}{\lambda^2}\tanh\frac{\Delta t}{2\tau}
\approx\frac{s_{\mathrm{flux}}^2\,\Delta t}{2\lambda C} .
\end{aligned}
$$

<a id="theory-9.2.3-p23"></a>
The last step uses $\tanh(\Delta t/2\tau)\approx\Delta t/2\tau$ and $\tau=C/\lambda$. For our three values of $\lambda$ it changes the spread by less than 0.2%.

</details>

<details class="theory-proof">
<summary>Show a worked check · Run 4000 noisy climates and measure spreads, trends and slopes (Equation 9.2.3.10)</summary>

<a id="theory-9.2.3-p37"></a>
Forcing is absent, so temperatures are measured from $F/\lambda$. The random flux changes 20 times a year, with a size that gives its yearly means a standard deviation of 0.5 W m⁻². `top` sends it through the top of the atmosphere, and `between` moves the same heat from the deep ocean to the upper one. The first 100 years are discarded. The two-reservoir cases take $\lambda$ and $\gamma$ from `feedback` and `exchange`, and so does the ramp in the block that follows, which alone uses `forcing` and `ramp_years`. The shallow cases list their own $\lambda$. The time steps are an approximation. In each step $N$ uses the temperature at the start, and the yearly mean of $T$ uses the middle.

```python
import numpy as np

random = np.random.default_rng(92)
flux_noise = 0.5  # W/m², standard deviation of yearly means, assumed
upper, deep = 8.0, 100.0  # W yr/m²/K
feedback, exchange = 1.2, 0.7  # W/m²/K, two-reservoir noise and ramp
forcing, ramp_years = 3.9, 70  # W/m² and years, the ramp, 150 years at most
steps, years, runs = 20, 250, 4000  # steps per year, years, climates


def simulate(feedback, exchange, top, between, growth=0.0):
    """Return yearly means of T in K and N in W/m² for every run."""
    surface = bottom = np.zeros(runs)  # K, measured from F/lambda
    warming, imbalance = np.zeros((2, years, runs))
    for step in range(years * steps):
        noise = random.normal(0, flux_noise * steps**0.5, runs)
        gain = growth * step / steps - feedback * surface + top * noise
        down = exchange * (surface - bottom) - between * noise
        change = (gain - down) / upper / steps
        warming[step // steps] += (surface + change / 2) / steps
        imbalance[step // steps] += gain / steps
        surface, bottom = surface + change, bottom + down / deep / steps
    return warming, imbalance


print("model, place of noise    lambda   mean  spread  30-yr trend  slope")
age = np.arange(30.0) - 14.5
for name, *settings in (
    ("shallow, top", 0.8, 0.0, 1, 0),
    ("shallow, top", 1.2, 0.0, 1, 0),
    ("shallow, top", 1.6, 0.0, 1, 0),
    ("two-reservoir, exchange", feedback, exchange, 0, 1),
    ("two-reservoir, top", feedback, exchange, 1, 0),
):
    warming, imbalance = (kind[100:] for kind in simulate(*settings))
    away = warming - warming.mean(axis=0)
    slope = np.mean((away * imbalance).sum(axis=0) / (away**2).sum(axis=0))
    trend = 10 * age @ warming.reshape(5, 30, runs) / (age @ age)
    print(f"{name:24s} {settings[0]:5.1f} {warming.mean().round(3) + 0:7.3f}", end="")
    print(f" {warming.std():7.3f} {trend.std():12.3f} {slope.round(2) + 0:6.2f}")
```

```text
model, place of noise    lambda   mean  spread  30-yr trend  slope
shallow, top               0.8   0.000   0.137        0.072   0.00
shallow, top               1.2   0.001   0.111        0.059   0.00
shallow, top               1.6   0.000   0.096        0.049   0.00
two-reservoir, exchange    1.2   0.001   0.086        0.043  -1.20
two-reservoir, top         1.2   0.000   0.088        0.043   0.69
```

<a id="theory-9.2.3-p38"></a>
The mean and the spread are in K. The trend column is the standard deviation of 30-year trends in K per decade. The last column is the slope of $N$ against $T$ over 150 years, in W m⁻² K⁻¹, averaged over the runs. We [use it later](#theory-9.2.3-p31). Temperatures here are yearly means, which are a little steadier than the temperature at an instant. [Equation 9.2.3.7](#theory-9.2.3-eq7) describes the instant and gives 0.140, 0.114 and 0.099 K for the three shallow cases. A trend is the least-squares slope through the yearly means. In the next equation $T_n$ is the mean over year $n$, not an instant, $t_n$ is the middle of that year and $\bar t$ is the mean time of the window.

<a id="theory-9.2.3-eq10" tabindex="-1"></a>
[Equation 9.2.3.10](#theory-9.2.3-eq10) · Least-squares trend

$$
\text{trend}=\frac{\sum_n(t_n-\bar t)\,T_n}{\sum_n(t_n-\bar t)^2} .
$$

<a id="theory-9.2.3-p39"></a>
When does a forced trend pass twice the spread of noise trends? Run these lines after the block above. They use its last case, the two-reservoir model with noise at the top, and a noise-free ramp of 3.9 W m⁻² in 70 years with the same $\lambda$ and $\gamma$. Each climate supplies many overlapping windows of noise. The search tries records of 3 to 70 years, the length of the ramp. `passed` is the share of all windows whose trend, with the forced trend added, is above the limit.

```python
windows = np.lib.stride_tricks.sliding_window_view
growth = forcing / ramp_years  # W/m² per year
forced = simulate(feedback, exchange, 0, 0, growth)[0][:, 0]  # K, no noise
for scale in (1, 2):  # times the assumed noise
    for length in range(3, ramp_years + 1):  # years since the ramp began
        age = np.arange(length) - (length - 1) / 2
        weights = 10 * age / (age @ age)  # turns K into K per decade
        chance = scale * windows(warming, length, axis=0) @ weights
        signal, limit = weights @ forced[:length], 2 * chance.std()
        if signal > limit:
            break
    else:
        print(f"noise x{scale}: no crossing through year {length}")
        continue
    passed = np.mean(signal + chance > limit)
    print(f"noise x{scale}: year {length}, forced {signal:.3f}", end="")
    print(f" > {limit:.3f} K per decade, passed by {passed:.0%} of windows")
```

```text
noise x1: year 14, forced 0.222 > 0.204 K per decade, passed by 57% of windows
noise x2: year 22, forced 0.256 > 0.250 K per decade, passed by 52% of windows
```

<a id="theory-9.2.3-p58"></a>
To test another planet, change the settings at the top of the first block and run both blocks again. `feedback` and `exchange` set $\lambda$ and $\gamma$, `upper` and `deep` the heat capacities, and the noise and the ramp share all four. `forcing` and `ramp_years` set the ramp, whose forcing must be positive here. With only `feedback = 0.8` changed, the first year becomes 13 instead of 14, and the second stays at 22. The noise trends are wider, but the forced trend grows by a little more.

With stronger noise the search can run out of years. Return to the original settings, set `flux_noise = 5.0` and run both blocks again. The first line then gives year 67, and the second reads `noise x2: no crossing through year 70`. That does not mean that there is no forced trend, or that it would never stand out. It means that no record from the 70-year ramp is long enough to pass this test.

<a id="theory-9.2.3-p57"></a>
Does a strong push hide the noise in a fit? The model is linear, so add the noise-free step of [Equation 9.2.1.5](#theory-9.2.1-eq5) to the shallow model’s temperature and flux fluctuations. This is a separate shallow case. It keeps its own $\lambda=1.2$ W m⁻² K⁻¹ and step of 3.9 W m⁻², whatever you set for the two-reservoir model. The next block also restores the original noise strength and restarts the random sequence. The fit is then the same after any of the changes above, except to `upper`, which it shares. The code measures $T$ from its mean in each run, so each fitted line has a free intercept.

```python
flux_noise = 0.5  # W/m², standard deviation of yearly means
random = np.random.default_rng(92)
warming, imbalance = (kind[100:] for kind in simulate(1.2, 0.0, 1, 0))  # shallow
left = np.exp(-1.2 * (np.arange(150) + 0.5) / upper)[:, None]  # N/F, mid-year
warming, imbalance = warming + 3.9 / 1.2 * (1 - left), imbalance + 3.9 * left
away = warming - warming.mean(axis=0)
slopes = (away * imbalance).sum(axis=0) / (away**2).sum(axis=0)
print(f"slope with a step: mean {slopes.mean():.2f}, spread {slopes.std():.2f} W/m²/K")
```

```text
slope with a step: mean -1.14, spread 0.08 W/m²/K
```

</details>

<a id="theory-9.2.3-p20"></a>
In the shallow model the temperature spreads are 0.14, 0.11 and 0.10 K for $\lambda$ of 0.8, 1.2 and 1.6 W m⁻² K⁻¹, and the mean stays at $F/\lambda$ in every case. In this linear model, noise moves the climate around its equilibrium and does not move the equilibrium. The smallest $\lambda$ gives the largest final warming, the widest wandering and the longest memory. A weak restoring response lets the same push and the same noise go further. With no forcing at all, 30-year trends in the shallow model with $\lambda=1.2$ have a spread of 0.06 K per decade.

<a id="theory-9.2.3-p24"></a>
How long until a forced trend stands out? Return to the two-reservoir model, as in the lower panel of Figure 9.2.3.1. The deep ocean steadies its surface, so noise alone gives 30-year trends with a smaller spread, 0.043 K per decade. That is a fitted change of about 0.13 K over the 30 years. Now run the 70-year ramp, and at each year compare the noise-free trend since the start with the spread of noise trends of the same length. The forced trend first exceeds twice that spread after 14 years. Double the assumed noise and it takes 22. These numbers come from the optional [noise check](#theory-9.2.3-p37), where you can [change the model](#theory-9.2.3-p58) for the noise and the ramp together. One record is less certain than that. Add the forced trend to every overlapping window of noise of the same length, and at year 14 only about 57% of the windows clear the threshold.

<a id="theory-9.2.3-p56"></a>
The 14 years rest on two assumptions about the noise, its strength and its lack of memory. In a separate calculation we gave the flux a memory, a correlation that decays exponentially with a time constant of two years, and kept the 0.5 W m⁻² for yearly means. The spread of 30-year trends doubled to 0.09 K per decade, and the wait again became 22 years. The noise check covers white noise only. Making that noise stronger does not give it a memory. If the noise in your record has memory, do not use the years found for white noise. They can come too early, as 14 does here, and the test needs noise with that memory. These are properties of the model and not detection times for the real climate.

### Where does the simple budget fail?

<a id="theory-9.2.3-p48"></a>
Four things can mislead us. $\lambda$ can change with temperature, it can seem to change with the pattern of ocean heat uptake, noise can hide it, and it can depend on what does the forcing. Take them in that order.

<a id="theory-9.2.3-p25"></a>
**The restoring response is not constant.** Emission rises as the fourth power of temperature, so the Planck response grows as the planet warms. Keep the full fourth power and hold the other feedbacks linear. At 3.9 W m⁻² the linear estimate is 4.5% too high, 3.25 K against 3.11. At 16 W m⁻² it is 17% too high, 13.3 K against 11.4. Other processes can bend the budget the other way. The IPCC expects $\lambda$, in our sign, to become smaller as the planet warms, which means more warming per W m⁻² [[1]](#ar6 "Forster et al. (2021) · Executive Summary, p. 926, and §7.4.3 · State dependence of the net feedback."). Do not carry one $\lambda$ to a much larger forcing.

<a id="theory-9.2.3-p26"></a>
**One global temperature hides the pattern.** The ocean takes up heat unevenly. Strong uptake around Antarctica is one reason why the Arctic warms more than the Antarctic [[1]](#ar6 "Forster et al. (2021) · §7.4.4.1, p. 984 · Surface heat uptake in the Southern Ocean and the contrast between polar regions."), and the flux at the top may respond to such a pattern. A simple model can imitate this with one more number, the *efficacy* $\eta$ of deep-ocean uptake, which has no unit. For each watt drawn down, the deep ocean still gains one watt, but the surface loses $\eta$ watts. Where do the other $\eta-1$ go? They leave to space at the top of the atmosphere, because in this model the pattern that comes with the uptake changes the planet’s radiation. So the budget at the top gains a term, $N=F-\lambda T-(\eta-1)\gamma(T-T_{\mathrm{deep}})$ ([Equation 9.2.3.11](#theory-9.2.3-eq11)), and $N$ is still the rate at which the two reservoirs together store heat. The new term is neither forcing nor noise. It arises from the warming, so it belongs with the feedback, but it depends on both temperatures and not on $T$ alone. With $\eta=1$, our model so far, it is zero.

<a id="theory-9.2.3-p51"></a>
What does the extra loss do to the [effective feedback parameter](#theory-9.2.2-p12)? Leave out noise and divide the budget by $T$, once it is not zero, to get $\lambda_{\mathrm{eff}}=(F-N)/T=\lambda+(\eta-1)\gamma(T-T_{\mathrm{deep}})/T$. The coefficient $\lambda$ is fixed and sets the final warming. The ratio $\lambda_{\mathrm{eff}}$ also counts the extra loss, which lasts only while the surface and the deep ocean differ. Compare the two at year 70 of the ramp. The column for $\eta=1.3$ comes from the [two-reservoir code](#theory-9.2.3-p9) with only `efficacy = 1.3` changed.

| Year 70 of the ramp, $F=3.9$ W m⁻² | $\eta=1$ | $\eta=1.3$ |
| --- | ---: | ---: |
| Surface warming $T$, K | 2.06 | 1.89 |
| Deep warming $T_{\mathrm{deep}}$, K | 0.40 | 0.37 |
| Loss that follows $T$, $\lambda T$, W m⁻² | 2.47 | 2.27 |
| Extra loss to space, $(\eta-1)\gamma(T-T_{\mathrm{deep}})$, W m⁻² | 0 | 0.32 |
| Rate of heat storage, $N$, W m⁻² | 1.43 | 1.31 |
| $\lambda_{\mathrm{eff}}=(F-N)/T$, W m⁻² K⁻¹ | 1.20 | 1.37 |
| Warming predicted by $F/\lambda_{\mathrm{eff}}$, K | 3.25 | 2.85 |
| Final warming $F/\lambda$, K | 3.25 | 3.25 |

<a id="theory-9.2.3-p53"></a>
In each column the two losses and the storage add to 3.9 W m⁻². With $\eta=1.3$ the extra 0.32 W m⁻² makes the restoring response look stronger than it is. After a step the same model starts at $\lambda_{\mathrm{eff}}=1.41$ W m⁻² K⁻¹, has 1.34 at year 70 and 1.27 at year 200, and approaches 1.2 as the deep ocean catches up. The effective value falls although $\lambda$ never changes. The historical 1.56 is a ratio of this kind, for the real planet. One such number cannot say how far it will fall. Nor is it always too high. Switch off a push and the surface can recover past the deep ocean, which reverses the sign of $T-T_{\mathrm{deep}}$ relative to $T$ and puts $\lambda_{\mathrm{eff}}$ below $\lambda$.

<a id="theory-9.2.3-p59"></a>
There is a second way to read $\lambda$ from a record, a *fitted line*. The pattern and the noise can both mislead it, so first see what it gives without either. Plot yearly values of $N$ against $T$ and draw the least-squares line with a free intercept, so that the fit chooses where the line meets $T=0$. The ratio $\lambda_{\mathrm{eff}}$ leaves no such choice. It takes $F$ as known and is minus the slope from the point $T=0$, $N=F$ to one observed point. The fitted slope is not told $F$. It describes how $N$ and $T$ change together over the years you choose. Without noise and with $\eta=1$, the budget is $N=F-\lambda T$. The ratio is then exactly $\lambda$ at any $T$ that is not zero, even while the forcing changes. The slope is exactly $-\lambda$, here −1.2 W m⁻² K⁻¹, if $T$ varies and the forcing is constant over the fitted years. The intercept is then $F$, and the line reaches $N=0$ at the final warming $F/\lambda$.

<a id="theory-9.2.3-p52"></a>
Constant forcing is a condition of the method, separate from the pattern and the noise, and it is easy to miss. In our 70-year ramp, without noise, $N$ rises from zero to 1.43 W m⁻² while $T$ rises from zero to 2.06 K. The ratio of these endpoints is +0.69 W m⁻² K⁻¹. A line fitted to the 70 mid-year values has a slope of +0.62. Both are positive because $F$ grows along with $T$, and one intercept cannot stand for a changing forcing. After the start, the ratio $(F-N)/T$ still gives 1.2 exactly. For a ramp, fit $N-F$ against $T$, and the slope is −1.2 again.

<details class="theory-proof">
<summary>Show full derivation · When the slope of N against T changes (Equations 9.2.3.11–9.2.3.12)</summary>

<a id="theory-9.2.3-p27"></a>
The efficacy multiplies the exchange in the first line of [Equation 9.2.3.1](#theory-9.2.3-eq1) only. The deep ocean still gains only the heat that is carried down, $\gamma(T-T_{\mathrm{deep}})$. Add the two storage rates to find $N$. What the surface loses beyond that heat appears as an extra loss at the top.

<a id="theory-9.2.3-eq11" tabindex="-1"></a>
[Equation 9.2.3.11](#theory-9.2.3-eq11) · Efficacy in the budget

$$
\begin{aligned}
C_{\mathrm{up}}\frac{dT}{dt}&=F-\lambda T-\eta\gamma(T-T_{\mathrm{deep}}),\\
N&=F-\lambda T-(\eta-1)\gamma(T-T_{\mathrm{deep}}) .
\end{aligned}
$$

<a id="theory-9.2.3-p28"></a>
Take a step, with the forcing held constant afterwards and no noise. If $\eta=1$, the extra term vanishes and $N$ against $T$ is exactly straight, however many time constants there are. If not, each part of the response has its own slope. For a part that decays with time constant $\tau$, the deep equation gives $T-T_{\mathrm{deep}}$ as a fixed multiple of $T$, both measured from equilibrium. Write $\tau_{\mathrm{ex}}=C_{\mathrm{deep}}/\gamma$, here 143 years. The equation holds for one part by itself. The slope of the whole curve is a blend, which moves from close to the fast part’s value to the slow part’s.

<a id="theory-9.2.3-eq12" tabindex="-1"></a>
[Equation 9.2.3.12](#theory-9.2.3-eq12) · Slope of one part of the response

$$
\frac{dN}{dT}=-\left[\lambda+(\eta-1)\gamma\,\frac{\tau_{\mathrm{ex}}}{\tau_{\mathrm{ex}}-\tau}\right] .
$$

<a id="theory-9.2.3-p29"></a>
With $\eta=1.3$ the time constants are 3.7 and 254 years. The fast part has $\tau<\tau_{\mathrm{ex}}$ and a slope of −1.42 W m⁻² K⁻¹. The slow part has $\tau>\tau_{\mathrm{ex}}$ and a slope of −0.93. Both $\lambda$ and the final warming $F/\lambda$ are unchanged. To repeat the fits quoted next, start from the original [two-reservoir code](#theory-9.2.3-p9), set only `efficacy = 1.3`, and add four lines at its end. First collect the middle of each year in an array, `year = np.arange(0.5, 20)` for years 1–20 or `np.arange(20.5, 150)` for years 21–150. Then `surface, bottom = final - parts @ np.exp(np.outer(rates, year))` and `flux = imbalance(surface, bottom)` give one value per year. Last, `slope, start = np.polyfit(surface, flux, 1)` fits the line, which reaches $N=0$ at `-start / slope`.

</details>

<a id="theory-9.2.3-p30"></a>
Now hold the forcing constant again and let the pattern act. It biases a fit too. Set $\eta=1.3$ in the two-reservoir model and, without noise, fit straight lines with a free intercept to yearly values of $N$ against $T$ after a step. The [lines to add](#theory-9.2.3-p29) are at the end of the derivation above. Here only the pattern term bends the line. Years 1–20 after the step give a slope of −1.39 W m⁻² K⁻¹, and years 21–150 give −0.93. Extend the early line to $N=0$ and it predicts 2.80 K, 14% less than the true 3.25 K. A fit to the early years overstates $\lambda$ and understates the final warming. The late slope is weaker than 1.2, although $\lambda_{\mathrm{eff}}$ stays above it, because the extra loss shrinks while $T$ still rises. This is our model’s analogue of the [pattern effect](#theory-9.2.2-p17), and it does not predict the size of the real one.

<a id="theory-9.2.3-p31"></a>
**Noise is not a clean experiment.** With noise, a fit of $N$ against $T$ need not return $-\lambda$, and what it returns depends on where the noise enters. Return to $\eta=1$ and a constant forcing, so that only noise can spoil the fit. A random flux $\xi$ at the top changes $N$ and then $T$, so the two are linked before any feedback acts.

<a id="theory-9.2.3-p60"></a>
The budget is now $N=F-\lambda T+\xi$. The ratio becomes $\lambda-\xi/T$, so the size of $T$ matters. A disturbance of 0.06 W m⁻² is under 2% of our push. Yet at $T=0.1$ K it turns a ratio of 1.2 into 0.6, and at 2.34 K into 1.17. The fitted slope becomes $-\lambda+\operatorname{cov}(T,\xi)/\operatorname{var}(T)$, with the covariance and the variance taken over the fitted points. Its error depends on how far $\xi$ and $T$ vary together, compared with how much $T$ varies. It can vanish by chance, but small noise does not guarantee that.

<a id="theory-9.2.3-p61"></a>
A strong push makes $T$ vary more and hides most of the error, but not all. With a step of 3.9 W m⁻² in the shallow model, fits to 150 noisy years give −1.14 on average, with a standard deviation of 0.08 ([code](#theory-9.2.3-p57)). So the slope after a step estimates $-\lambda=-1.20$ with a bias of 0.06, which averaging more runs does not remove. Take the step away and only the noise is left to set the slope. The slopes below are again averages of 150-year fits, from the [noise check](#theory-9.2.3-p37).

| Model, no step | Where the noise enters | Slope of $N$ against $T$, W m⁻² K⁻¹ |
| --- | --- | ---: |
| Shallow | Top of the atmosphere | 0.00 |
| Two-reservoir | Top of the atmosphere | +0.69 |
| Two-reservoir | Exchange between surface and deep ocean | −1.20 |

<a id="theory-9.2.3-p42"></a>
Take the rows in order. $N$ is the rate of heat storage. In the shallow model, the heat gained in a year is set by the temperature at its end minus the temperature at its start. A warm yearly mean is linked equally to both, so in steady state $N$ and $T$ are uncorrelated within the same year and the slope is zero. Across years they are related, because a gain of heat warms the years that follow.

<a id="theory-9.2.3-p54"></a>
In the two-reservoir model the exchange [cancelled from the total](#theory-9.2.3-p3), because the heat that the upper ocean gives up is the heat that the deep ocean gains. So why does it matter here? Count $N$ by where the heat is stored. It is $C_{\mathrm{up}}\,dT/dt$ in the upper ocean plus $C_{\mathrm{deep}}\,dT_{\mathrm{deep}}/dt=\gamma(T-T_{\mathrm{deep}})$ in the deep ocean. The first part adds nothing to the slope in steady state, as in the shallow model. The second does. The deep ocean hardly moves from year to year, so a warm year sends more heat down and the slope comes close to $\gamma=0.7$. The 150-year fits average +0.69, and a very long record would give +0.67. (The [endpoint ratio of the ramp](#theory-9.2.3-p52) is also +0.69, but it is not a fit and the match is a coincidence.)

<a id="theory-9.2.3-p55"></a>
Noise in the exchange only moves heat between the reservoirs. It cancels from $N$ and leaves $N=-\lambda T$, exactly in the underlying equations and up to time discretization in this check. So the place where the noise enters decides the slope, even though the surface wanders almost equally in both two-reservoir cases, by 0.09 K.

<a id="theory-9.2.3-p50"></a>
A real record can mix both kinds of noise. In a very long record of this model, two independent sources give an average of their slopes, +0.67 and −1.20, each weighted by what its source contributes to the variance of $T$. A fit to one short record can fall outside that range. A positive slope here does not mean an unstable climate. For the real climate, the IPCC finds that regressions on year-to-year variations measure feedbacks tied to internal variability and do not give the equilibrium sensitivity directly [[1]](#ar6 "Forster et al. (2021) · §7.5.2.3, p. 998 · Feedbacks from variability are not a direct estimate of equilibrium sensitivity.").

<a id="theory-9.2.3-p32"></a>
**Equal forcing need not mean equal warming.** Among agents spread over the globe $\lambda$ varies by less than 10%, with high confidence. For agents concentrated in some regions, confidence is low [[1]](#ar6 "Forster et al. (2021) · §7.3.1, p. 944 · Dependence of the feedback parameter on the forcing agent."). Haze often stays near its sources, so we would take care before putting the [aerosol values of §9.1](aerosol-radiative-effects.md#theory-9.1.3-p14) into $F/\lambda$.

### Try a more sensitive planet

<a id="theory-9.2.3-p33"></a>
Return to the model with a constant $\lambda$ and $\eta=1$. Keep the push at 3.9 W m⁻² and compare $\lambda=0.8$ with $\lambda=1.6$ W m⁻² K⁻¹. Which doubles, the final warming, the warming at year 70 of the ramp, or the temperature spread from noise? To check, start from the original [two-reservoir code](#theory-9.2.3-p9) and edit only `feedback`. The last row is for the shallow model and comes from the [noise check](#theory-9.2.3-p37). [Equation 9.2.3.7](#theory-9.2.3-eq7) gives the same two digits.

| Quantity | $\lambda=0.8$ | $\lambda=1.2$ | $\lambda=1.6$ |
| --- | ---: | ---: | ---: |
| Final warming, K | 4.88 | 3.25 | 2.44 |
| Ramp at year 70, K | 2.60 | 2.06 | 1.70 |
| Part of the final warming reached at year 70 of the ramp | 53% | 63% | 70% |
| Part reached 70 years after a sudden step | 62% | 72% | 78% |
| Fast and slow time constants, years | 5.2 and 273 | 4.2 and 229 | 3.5 and 207 |
| Temperature spread from noise, shallow model, K | 0.14 | 0.11 | 0.10 |

<a id="theory-9.2.3-p34"></a>
Only the final warming doubles. The ramp at year 70 differs by a factor of 1.5, and the shallow model’s temperature spread by 1.4. The step has always covered more of the way than the ramp, because the full push has acted for all 70 years. The more sensitive planet is further from its end when the forcing stops growing, so the warming so far is, by itself, a weak guide to where it ends.

<a id="theory-9.2.3-p43"></a>
Use the imbalance and the forcing as well, and the guide becomes exact in this model without noise and with $\eta=1$. At year 70 of the ramp with $\lambda=1.2$, $T=2.06$ K and $N=1.43$ W m⁻². The [budget method](#theory-9.2.2-p12) gives $(3.9-1.43)/2.06=1.2$ W m⁻² K⁻¹ and so 3.25 K, with no heat capacity needed. With $\eta=1.3$ the same method finds $\lambda_{\mathrm{eff}}=1.37$ and predicts 2.85 K, 12% too little, as [the table above](#theory-9.2.3-p51) shows. Use the $N$ that the code prints, which includes the extra loss. Leave that loss out and you only get back the 1.2 you put in.

### Apply this to another case

<a id="theory-9.2.3-p44"></a>
Switch on a cooling push of −1.0 W m⁻², as a global haze might give, and remove it after 20 years. Use the two-reservoir model with the values above. Before reading on, predict the sign of $N$ just after the removal, and whether the surface is back to normal 20 years later.

<a id="theory-9.2.3-p45"></a>
The model is linear, so removing the push is the same as adding a second step of +1.0 W m⁻² at year 20. Each temperature after the removal is the step response at the time since the push began, minus the step response at the time since it ended. At year 40 those times are 40 and 20 years. The second is 20 because 20 years have passed since the removal, not because the push lasted 20 years. Start from the original [two-reservoir code](#theory-9.2.3-p9), with `feedback = 1.2`, `efficacy = 1.0`, `exchange = 0.7` and capacities of 8 and 100. Set `forcing = -1.0`, put 20 and 40 in the list of years, and subtract the two rows. Do this only for $T$ and $T_{\mathrm{deep}}$. The $N$ and ramp lines that the code prints belong to a push that stays on, so ignore them. After the removal $F=0$, so $N=-\lambda T$.

| Time | $F$, W m⁻² | $T$, K | $T_{\mathrm{deep}}$, K | $-\lambda T$, W m⁻² | $N$, W m⁻² |
| --- | ---: | ---: | ---: | ---: | ---: |
| Year 20, before the removal | −1.0 | −0.537 | −0.056 | +0.64 | −0.36 |
| Year 20, just after | 0 | −0.537 | −0.056 | +0.64 | +0.64 |
| Year 40 | 0 | −0.029 | −0.065 | +0.03 | +0.03 |

<a id="theory-9.2.3-p46"></a>
At the surface the code prints −0.566 K at 40 years and −0.537 K at 20, which leaves −0.029 K. For the deep ocean it prints −0.121 and −0.056 K, which leaves −0.065 K. At year 20 the surface has covered 64% of the way to its equilibrium of −0.83 K. When the push ends, the forcing vanishes at once. The feedback does not, because the surface is still cold, so $N$ jumps from −0.36 to +0.64 W m⁻² and the planet gains heat. Twenty years later the surface has recovered 95% of its cooling. The deep ocean has recovered none. It is slightly colder than when the push ended, and it holds back the last 5% at the surface for centuries. The 95% belongs to this 20-year push. After a push of 100 years the deep ocean has cooled more, and 20 years bring back only 83% (subtract year 20 from year 120). Real haze stays near its sources, so this shows how the model behaves and does not predict what cleaner air would do.

### How do the three differ?

> How do forcing, feedback and variability differ? Ask what each flux depends on. Feedback follows the warming and grows in proportion to it. Forcing does not. It is imposed, and it would be there with the surface temperature unchanged. Noise does not follow the warming either, but the climate makes it by itself. It averages to zero and makes the temperature wander, which is internal variability. In a linear budget with a constant $\lambda$, forcing and feedback fix where the warming ends. Heat capacity, ocean exchange and feedback set how long it takes. Variability blurs the path without moving its end.

<a id="theory-9.2.3-p35"></a>
Look back at [§9.2.1](#theory-9.2.1) for forcing, [§9.2.2](#theory-9.2.2) for feedback and [Internal variability](#theory-9.2.3-p16) for the wandering. The constant $\lambda$ is the condition to watch. The budget is also a global mean. It leaves out regions, seasons, ice sheets and the carbon cycle, and apart from one test its noise is a flux at the top. All parameter values are illustrative, so test your own, starting each time from the original code. In the [two-reservoir code](#theory-9.2.3-p9) edit `feedback` for $\lambda$, `upper` and `deep` for the heat capacities, `exchange` for $\gamma$ and `efficacy` for $\eta$. To ask when a trend stands out from white noise, open the [noise check](#theory-9.2.3-p37) and follow [its instructions](#theory-9.2.3-p58), so that the noise and the ramp belong to the same model. If the trend never stands out, the ramp was too short for this test, which does not mean that there is no trend. The calculations use NumPy only, because Particula has no function for the global energy balance.

<a id="theory-9.2.3-p47"></a>
We took the forcing as given. For aerosols it depends on where the particles are, how long they stay and what they become on the way. How does a model carry them through the atmosphere? The next section, [§9.3](transport-models.md#theory-9.3-p1), takes up chemical transport models and their numerical methods. [Section 9.5](climate-variability.md#theory-9.5) returns to climate variability and asks how to attribute a change to its causes.

[Part II opening and symbols](../parts/weather-climate/index.md) · [Index for Part II](../parts/weather-climate/subject-index.md)

## Sources

<a id="ar6"></a>
[1] Piers Forster et al. (2021). “The Earth’s Energy Budget, Climate Feedbacks, and Climate Sensitivity.” In *Climate Change 2021: The Physical Science Basis*, Cambridge University Press, pp. 923–1054. [doi:10.1017/9781009157896.009](https://doi.org/10.1017/9781009157896.009). Executive Summary, p. 926, §7.1, p. 929, Box 7.1, pp. 931–933, §7.2.2.2, pp. 937–938, §7.3, pp. 941–945, §7.4.2, pp. 969–978, with Table 7.10, §7.4.3, §7.4.4.1, p. 984, and §7.5, pp. 992–1007. Return to [surface temperature](#theory-9.2.1-p1), [the budget](#theory-9.2.1-p21), [the Planck response](#theory-9.2.1-p7), [adjustments](#theory-9.2.1-p8), [doubled carbon dioxide](#theory-9.2.1-p9), [ocean heat](#theory-9.2.1-p11), [the feedback table](#theory-9.2.2-p3), [the certain signs](#theory-9.2.2-p14), [equilibrium sensitivity](#theory-9.2.2-p11), [the combined estimate](#theory-9.2.2-p16), [effective sensitivity](#theory-9.2.2-p12), [the pattern effect](#theory-9.2.2-p17), [two time scales](#theory-9.2.3-p5), [the imbalance today](#theory-9.2.3-p40), [the transient response](#theory-9.2.3-p14), [the shortcut](#theory-9.2.3-p41), [random flux](#theory-9.2.3-p16), [changing feedback](#theory-9.2.3-p25), [uneven ocean uptake](#theory-9.2.3-p26), [regression on variability](#theory-9.2.3-p50) or [different agents](#theory-9.2.3-p32).

<a id="sp"></a>
[2] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). Chapter 23, p. 937, Eq. 23.1, and §23.7.1, pp. 952–954, Eqs. 23.13–23.25 (Eq. 23.18 is misprinted, with a plus sign for a minus and no σ). Return to [the reciprocal](#theory-9.2.1-p21), [emission temperature](#theory-9.2.1-p4), [the step response](#theory-9.2.1-p12), [the feedback factor](#theory-9.2.2-p5) or [one heat capacity](#theory-9.2.3-p1).

<a id="wh"></a>
[3] John M. Wallace and Peter V. Hobbs (2006). *Atmospheric Science: An Introductory Survey*, 2nd ed. Academic Press. [ISBN 9780127329512](https://books.google.com/books?vid=ISBN9780127329512). P. 446, Eqs. 10.11–10.12. Return to [the one-layer response time](#theory-9.2.1-p21).

<a id="stull"></a>
[4] Roland Stull (2017). [*Practical Meteorology: An Algebra-based Survey of Atmospheric Science*](https://www.eoas.ubc.ca/books/Practical_Meteorology/), version 1.02b. University of British Columbia. Chapter 21, p. 794, Eq. 21.3 (with an albedo of 0.294), and §21.4.1, pp. 806–807, Eqs. 21.24–21.29. Return to [emission temperature](#theory-9.2.1-p4) or [the feedback factor](#theory-9.2.2-p5).

<a id="lm"></a>
[5] Ulrike Lohmann and Fabian Mahrt (2026). *An Introduction to Clouds*, 2nd ed. Cambridge University Press. [doi:10.1017/9781009485654](https://doi.org/10.1017/9781009485654). §12.3, p. 421, Eq. 12.7. Return to [the Planck response](#theory-9.2.1-p7).

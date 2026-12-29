---
theorySection: true
theorySymbols:
  I: local-electron-count@theory-10.13.1-p2
  μ: local-mass-attenuation-coefficient@theory-10.13.1-p2
  x: local-mass-per-area@theory-10.13.1-p2
  A: local-spot-area@theory-10.13.1-p4
  m: local-collected-mass@theory-10.13.1-p4
  c: local-mass-concentration@theory-10.13.1-p4
  V: local-sampled-air-volume@theory-10.13.1-p4
  σ: local-standard-uncertainty@theory-10.13.1-p11
  f: local-oscillation-frequency@theory-10.13.2-p2
  k: local-stiffness@theory-10.13.2-p2
  π: local-circle-constant@theory-10.13.2-p3
  K: local-frequency-to-mass-constant@theory-10.13.2-p3
  t: local-time@theory-10.13.2-p7
  Q: local-filter-flow@theory-10.13.2-p11
  y: local-tip-displacement@theory-10.13.2-p5
  δ: local-loss-shortfall@theory-10.13.2-p22
  τ: local-loss-time-constant@theory-10.13.2-p11
description: Turn electron counts and oscillation frequencies into hourly particle mass, then calculate how a heated inlet, a warm filter and a day of evaporation move the hourly mean away from the daily filter.
---

# 10.13 Continuous mass monitors

<a id="theory-10.13"></a>
<a id="theory-10.13-fig1"></a>
![One day of air measured twice. A thick level line is the mass on one daily filter. Twenty-four hourly values from an oscillating microbalance with one warm filter start near that level and settle below it, with small scatter, as nitrate evaporates. A dashed line marks the mean of the hourly values, and a bracket shows that it lies below the filter level. Heights are illustrative.](../../images/continuous-mass-monitors/toc.svg)

<a id="theory-10.13-p1"></a>
Each hourly value is a *change* in collected mass divided by the air sampled in that hour. A [daily filter](filter-gravimetry.md) collects one deposit for a whole day and is weighed later in a laboratory. Why might 24 hourly values disagree with it? Take a calculated day of steady air that brings 16.3 µg m⁻³ of fine particles to every instrument. Part of it is ammonium nitrate, which can evaporate after it is collected. A beta attenuation monitor, or beta monitor, collects each hour on a fresh spot of tape. If nothing evaporates and no water is weighed, its hours scatter around 16.3 and agree on average with the filter. A tapered element oscillating microbalance (TEOM) keeps one warm filter for days. Nitrate from earlier hours evaporates while new particles arrive, and each loss is subtracted from the hour in which it happens. At an illustrative rate of loss, the day averages 12.8 if the warm filter holds no nitrate at the start, as the picture sketches, and 12.5 on every later day of the same air. What a collector loses is subtracted from a later reading, or is never seen at all.

## Knowledge graph

<a id="theory-10.13-fig2"></a>
<img src="../../images/continuous-mass-monitors/graph.svg" width="510" alt="Map titled Why might hourly mass disagree with a daily filter? The top box shows three treatments of water and semivolatiles. An inlet heater has a set point of 35% relative humidity at the filter, and some water can stay. On a fixed warm filter at 30–50 °C, water, nitrate and organics can evaporate. Base minus reference uses particle-free flow to measure the loss and add it back. A bracket beside this box starts an arrow, labelled set this history, that leads to the condition on temperature, RH and time held further down. The heater acts on the beta monitor, which uses a fresh spot each hour. Fewer electrons counted give mass per area, and times spot area gives mass. Counting noise sets its scatter and it has no memory between hours. The warm filter and, in some units, base minus reference act on the TEOM, an oscillating element that keeps one filter for days. Its frequency falls as mass collects, and evaporation of earlier deposit makes later hours low, even below zero. Both feed the central statement: hourly value equals change in collected mass divided by air sampled that hour. Twenty-four values average to the daily filter of the previous section if all four conditions hold: the same size cut, the same air volume basis, the same temperature, RH and time held, and older deposit that stays unchanged. That filter can lose nitrate too." />

<a id="theory-10.13-p2"></a>
Read the map from the box with the largest lettering, *Hourly value = change in collected mass ÷ air sampled that hour*. Two instruments supply that change. The *Beta monitor* takes *a fresh spot each hour* and has *no memory between hours*. The *TEOM* keeps *one warm filter for days*, so an hour's change includes whatever older deposit lost in that hour. The top box shows what happens to water and to semivolatile material, the part that can evaporate at ordinary temperatures. An *Inlet heater* limits water. A *Fixed warm filter* drives off water and nitrate. In some units a particle-free reference flow measures the loss, so that it can be added back. Now follow the thick arrow down to the *Daily filter*. For calibrated instruments that sample the same air, on collectors that take up no vapour themselves, the 24 values average to it if four conditions hold.

1. Both have the same size cut, so their inlets admit the same particle sizes.
2. Both use the same air volume basis.
3. From the inlet to the weighing, both take their particles through the same temperatures and relative humidities (RH), for the same times and with the same air flow through the deposit. The arrow *set this history* leads here.
4. On a filter that stays for days, the deposit already there when the day starts neither gains nor loses mass that day.

<a id="theory-10.13-p3"></a>
These conditions are enough for agreement, but agreement does not prove them, because errors can cancel. Retained water can hide lost nitrate. Nor does agreement show that a reading is right, because both instruments can lose the same material. We begin with the beta monitor. How can counting electrons weigh anything at all?

<a id="theory-10.13.1"></a>
## 10.13.1 Beta attenuation and spot area

<a id="theory-10.13.1-p1"></a>
A **beta particle** is an electron emitted by a radioactive nucleus. In the monitor that we follow, a small carbon-14 source sits on one side of a filter **tape** and a detector sits on the other. The tape is a long ribbon of filter that moves on to a clean place for each measurement. Electrons that pass through the tape are counted. Particles on the tape scatter and stop some of them, so the count falls as the deposit grows. This loss is called **attenuation**.

<a id="theory-10.13.1-p2"></a>
Let $I$ be the number of electrons counted in a fixed counting time when the spot carries a deposit with **mass per area** $x$, in kg m⁻². Let $I_0$ be the number counted with no deposit on the spot and the clean tape in place. Suppose each thin layer removes the same fraction of the electrons that reach it, per unit of mass per area. That fraction is the mass attenuation coefficient $\mu$, in m² kg⁻¹. The manufacturer uses the exponential law that follows [[1]](#bam-manual "Met One, BAM 1020 manual, Rev Y · §1.7, PDF p. 9, and §11, PDF p. 108 · Carbon-14 source, tape and exponential attenuation law."),

<a id="theory-10.13.1-eq1"></a>
[Equation 10.13.1.1](#theory-10.13.1-eq1)

$$
I=I_0\,e^{-\mu x}.
$$

<a id="theory-10.13.1-p3"></a>
The electrons leave the source with many different energies, so there is no exact reason for a pure exponential. Researchers who built such gauges called its success a fortunate result of the shape of the energy spectrum [[2]](#jaklevic80 "Jaklevic et al. (1980) · Printed p. 8 · The exponential form is an approximation that follows from the beta spectrum."). It is an empirical law over the range where it has been checked.

### How do two counts become a concentration?

<a id="theory-10.13.1-p4"></a>
Count the same spot before and after sampling, for the same time, and call the counts $I_{\mathrm{before}}$ and $I_{\mathrm{after}}$. The first is $I_0$ for this spot. The tape attenuates both counts equally and cancels in their ratio. What remains is the mass per area of the deposit. Multiply by the **spot area** $A$, in m², to get the collected mass $\Delta m$ in kg. Divide by the sampled air volume $V$, in m³, to get the concentration $c$ in kg m⁻³.

<a id="theory-10.13.1-eq2"></a>
[Equation 10.13.1.2](#theory-10.13.1-eq2)

$$
\Delta m=\frac{A}{\mu}\,\ln\frac{I_{\mathrm{before}}}{I_{\mathrm{after}}},
\qquad
c=\frac{\Delta m}{V}.
$$

<a id="theory-10.13.1-p5"></a>
The second part is the filter's own [Equation 10.12.1.3](filter-gravimetry.md#theory-10.12.1-eq3), with the mass gain now inferred from electrons. It assumes that the deposit covers the spot evenly, that $\mu$ and the detector stay the same between the counts, and that nothing but particles changes on the spot.

<a id="theory-10.13.1-p6"></a>
Each hour in this monitor runs in a fixed order. It counts a clean spot for 8 minutes, samples through that spot for 42 minutes at 16.7 L min⁻¹, and counts the same spot again for 8 minutes. The remaining 2 minutes move the tape [[1]](#bam-manual "Met One, BAM 1020 manual, Rev Y · §§4.1–4.2, PDF pp. 30–32 · Timing of the hourly cycle."). The flow is the same as that of the [filter sampler we followed](filter-gravimetry.md#theory-10.12.1-p10), but the sampled volume is 0.700 m³ instead of a full cubic metre. The manual says that $\mu$, as entered in the instrument, is typically about 0.3 [[1]](#bam-manual "Met One, BAM 1020 manual, Rev Y · PDF pp. 49–50 and §11, PDF p. 108 · Typical entered coefficient, and the units of the attenuation law."). In the units of its attenuation law that is 0.3 cm² mg⁻¹, or 30 m² kg⁻¹. A bulletin for the same monitor gives the spot area as 1 cm² [[3]](#bam-bulletin "Met One bulletin (2011) · p. 1 · Nominal area of the sampled spot."). We use these as round, nominal values.

<details class="theory-proof">
<summary>Show full derivation · From thin layers to collected mass</summary>

<a id="theory-10.13.1-p7"></a>
A layer that adds $dx$ removes $\mu\,I\,dx$ of the $I$ electrons that reach it. Separate the variables and add up the layers from $x=0$, where the count is $I_0$. The tape's attenuation is already inside $I_0$. With $I_{\mathrm{open}}$ the count without any tape and $x_{\mathrm{tape}}$ the tape's mass per area, it is the same factor before and after sampling. The deposit adds $x_{\mathrm{dep}}$.

<a id="theory-10.13.1-eq3" tabindex="-1"></a>
[Equation 10.13.1.3](#theory-10.13.1-eq3) · The tape cancels

$$
\begin{aligned}
dI &= -\mu I\,dx,\qquad \ln\frac{I}{I_0}=-\mu x,\\
I_{\mathrm{before}} &= I_0=I_{\mathrm{open}}\,e^{-\mu x_{\mathrm{tape}}},\qquad I_{\mathrm{after}}=I_0\,e^{-\mu x_{\mathrm{dep}}},\\
\frac{I_{\mathrm{before}}}{I_{\mathrm{after}}} &= e^{\mu x_{\mathrm{dep}}},\\
\Delta m &= A\,x_{\mathrm{dep}}=\frac{A}{\mu}\ln\frac{I_{\mathrm{before}}}{I_{\mathrm{after}}} .
\end{aligned}
$$

<a id="theory-10.13.1-p8"></a>
The units check: m² ÷ (m² kg⁻¹) = kg. For the followed air, keeping an extra digit, 16.33 µg m⁻³ × 0.700 m³ is 11.4 µg on 1 cm², so $x_{\mathrm{dep}}=1.14\times10^{-4}$ kg m⁻². Then $\mu x_{\mathrm{dep}}=0.00343$ and the count falls by 0.34%. A tape that gains or loses water between the counts does not cancel. It enters the answer as particle mass.

</details>

### How large is one hour's signal beside the noise?

<a id="theory-10.13.1-p9"></a>
The air that we follow stays steady all day at 283 K. Of its 16.3 µg m⁻³, 12.5 is nonvolatile, including 5.0 of ammonium sulfate, and 3.8 is ammonium nitrate. One hour of it lowers the count by about a third of one percent. The arrow in the upper panel's inset shows how little that is. The lower panel shows what this does to a day of hourly values when the air never changes.

<a id="theory-10.13.1-fig1"></a>
<img src="../../images/continuous-mass-monitors/beta.svg" width="510" alt="Upper panel: the electron count relative to that of a clean spot falls smoothly from 1 to 0.41 as the deposit grows from 0 to 3 mg per square centimetre. An inset enlarges the start and shows that one hour of the followed air, 11.4 µg per square centimetre, lowers the count by 0.34%. Lower panel: 24 simulated hourly values lie between 8.8 and 25.5 µg per cubic metre around a true value of 16.3, with a band of plus or minus 5.3. Their 24 hour mean is 16.8 plus or minus 1.1." />

**Figure 10.13.1.1.** Counting noise alone scatters the hours, and averaging reduces it. Upper panel, the count relative to a clean spot, $I/I_0$, from [Equation 10.13.1.1](#theory-10.13.1-eq1) with $\mu=0.3$ cm² mg⁻¹. The inset axis is in µg cm⁻², a thousandth of the main unit. Lower panel, the points are one simulated day of steady air at 16.3 µg m⁻³. Each 8-minute count of a clean spot averages 1.6 million electrons, near the middle of the manufacturer's stated range. The band is one standard deviation of counting noise, ±5.3 µg m⁻³. The manufacturer's stated detection limit implies a band less than half as wide. The last point is the mean of the 24 hours with its calculated standard deviation, 16.8 ± 1.1 µg m⁻³.

<a id="theory-10.13.1-p10"></a>
Radioactive decay is random. If a count averages $I$, repeated counts have a standard deviation, their typical scatter about the average, of about $\sqrt I$. This is Poisson counting noise. The manual gives typical totals of 600,000 to 1,100,000 through clean tape in 4 minutes, or 1.2 to 2.2 million in 8 minutes [[1]](#bam-manual "Met One, BAM 1020 manual, Rev Y · §7.9, PDF p. 73 · Typical four-minute counts through clean tape."). We take 1.6 million, within that range. The deposit then removes about 5,480 electrons. The difference between the two counts scatters by about 1,790, so the signal is only about 3 times the noise.

<a id="theory-10.13.1-p11"></a>
Write $\sigma_{\mathrm{hour}}$ for the standard uncertainty, one standard deviation, of one hourly concentration from counting, and $\sigma_{\mathrm{day}}$ for that of the mean of 24. Both are in kg m⁻³.

<a id="theory-10.13.1-eq4"></a>
[Equation 10.13.1.4](#theory-10.13.1-eq4)

$$
\sigma_{\mathrm{hour}}=\frac{A}{\mu V}\sqrt{\frac{1}{I_{\mathrm{before}}}+\frac{1}{I_{\mathrm{after}}}},
\qquad
\sigma_{\mathrm{day}}=\frac{\sigma_{\mathrm{hour}}}{\sqrt{24}} .
$$

<a id="theory-10.13.1-p12"></a>
The first part follows because a small change $dI$ changes $\ln I$ by $dI/I$. A scatter of $\sqrt I$ in the count is then a scatter of $1/\sqrt I$ in its logarithm, and the variances of independent counts add. The second part holds because each hour has its own spot and its own two counts. Neither part includes errors in the flow, the tape or the humidity. The program turns two counts into a concentration and its uncertainty.

```python
import numpy as np

count_before = 1_600_000  # electrons counted through the clean spot
count_after = 1_594_522  # same counting time, after sampling
mass_coefficient = 30.0  # m^2/kg, instrument value (0.3 cm^2/mg)
spot_area = 1e-4  # m^2 (1 cm^2)
sampled_volume = 16.67e-3 * 42  # m^3 in the 42 min of sampling

mass_per_area = np.log(count_before / count_after) / mass_coefficient
collected_mass = mass_per_area * spot_area  # kg
concentration = collected_mass / sampled_volume  # kg/m^3

# Counts scatter by their square root, so ln(count) scatters by 1/sqrt(count).
log_ratio_uncertainty = np.sqrt(1 / count_before + 1 / count_after)
hour_uncertainty = (
    spot_area * log_ratio_uncertainty / (mass_coefficient * sampled_volume)
)
day_uncertainty = hour_uncertainty / np.sqrt(24)  # 24 separate spots

print(f"collected mass: {collected_mass * 1e9:.2f} µg")
print(f"one hour: {concentration * 1e9:.1f} µg/m^3")
print(f"counting uncertainty, one hour: {hour_uncertainty * 1e9:.1f} µg/m^3")
print(f"counting uncertainty, 24 h mean: {day_uncertainty * 1e9:.2f} µg/m^3")
```

<a id="theory-10.13.1-p13"></a>
It prints 11.43 µg, 16.3 µg m⁻³, 5.3 µg m⁻³ and 1.09 µg m⁻³. Two standard deviations of this two-count estimate are about 10.7 µg m⁻³ for an hour and 2.2 for a day. The manufacturer states detection limits, also at two standard deviations, of less than 4.8 µg m⁻³ for one hour and less than 1.0 for 24 hours [[1]](#bam-manual "Met One, BAM 1020 manual, Rev Y · §1.7, PDF p. 9 · Hourly and 24 h detection limits at two standard deviations, 8 min count."). Our estimate is about twice those limits. The manual does not say how they are derived, so we cannot explain the difference, and we do not tune the count to remove it. Real hours may scatter less than ours. To compare with the [filter's detection limit](filter-gravimetry.md#theory-10.12.2-p27), note that it used three standard deviations.

### Which errors survive averaging?

<a id="theory-10.13.1-p14"></a>
An error in the spot area survives. The beta monitor senses mass per area, and [Equation 10.13.1.2](#theory-10.13.1-eq2) multiplies it by an assumed $A$. Suppose the deposit really spreads over an area 5% larger than assumed. The same mass is thinner, and every hour reads 1/1.05 of its true value, which is 4.8% low. The mean of 24 hours is low by the same 4.8%. The factory scales each unit against a reference monitor in smoke, which can remove an error that was already there but not one that appears later [[1]](#bam-manual "Met One, BAM 1020 manual, Rev Y · PDF pp. 50 and 109 · Factory calibration factor from a comparison in smoke.").

<a id="theory-10.13.1-p15"></a>
The coefficient $\mu$ is another shared factor. The monitor tests it with a **span check**. Once an hour or once a day, if this check is switched on, it places a plastic foil of known mass per area, near 0.800 mg cm⁻², in the path of the electrons. The reading must agree within 5% [[1]](#bam-manual "Met One, BAM 1020 manual, Rev Y · §4.2, PDF pp. 31–32, and PDF p. 49 · Foil check, its tolerance and the foil's usual value."). The foil tests the source, the detector and $\mu$ for that plastic. It has no deposit edge and no air passes through it, so it cannot reveal a wrong spot area or a wrong flow.

### Does the coefficient depend on what the particles are?

<a id="theory-10.13.1-p16"></a>
Somewhat. For carbon-14 we cannot say by how much, because we found no measurements by material. Electrons lose energy mainly to the electrons in matter, and most light elements carry nearly the same number of electrons per gram. That is the argument for using one coefficient for a mixture. The manufacturer says that $\mu$ depends to a very good approximation on mass alone [[1]](#bam-manual "Met One, BAM 1020 manual, Rev Y · §11, PDF p. 108 · Stated independence of composition."). Scattering, which grows for heavier elements, adds a difference. Its size has been calculated for a gauge with another source, promethium-147, from a fit to laboratory measurements. Calibrated on polycarbonate, that gauge would read ammonium sulfate about 3% low and most elements between carbon and calcium about 20% high [[2]](#jaklevic80 "Jaklevic et al. (1980) · Eq. 3, printed p. 10, and Table 2 and text, printed p. 12 · Coefficients and errors calculated from a fit to promethium-147 measurements."). The effect is clear for that gauge, but these percentages must not be applied to carbon-14.

### What does the heated inlet do?

<a id="theory-10.13.1-p17"></a>
Water on damp particles also stops electrons, so it lowers the second count and is read as particle mass. The inlet therefore carries a heater. One configuration is used in the United States for PM₂.₅, the [particles that pass an inlet cut at 2.5 µm](filter-gravimetry.md#theory-10.12.1-p1). There the heater works at full power whenever the relative humidity (RH) at the tape rises above 35%, and at low power below that [[1]](#bam-manual "Met One, BAM 1020 manual, Rev Y · PDF p. 55 · Humidity set point and heater control for PM2.5."). It controls humidity and leaves the temperature to vary. Water can still remain. If the ammonium sulfate, 5.0 of the 16.3 µg m⁻³, stays a solution at 35% RH, it holds [0.23 g of water per gram](filter-gravimetry.md#theory-10.12.2-p9). Assuming that water attenuates like the particles, each hour gains 1.2 µg m⁻³ and reads 17.5. If the sulfate is crystalline it holds no water.

<a id="theory-10.13.1-p18"></a>
The heat that removes water also helps nitrate to leave. Ammonium nitrate evaporates as two gases, ammonia and nitric acid. Take our outside air at 283 K, with 80% RH. To bring it to 35% RH we must warm it to 296 K. At that temperature a cubic metre of air that arrives free of both vapours can take up to 16 µg from solid ammonium nitrate, by [Equation 10.12.2.6](filter-gravimetry.md#theory-10.12.2-eq6). Only 3.8 µg arrives, so all of it *could* leave. Without heating, at 283 K, the same calculation gives 3.0 µg. The previous section warned that a value for the solid is [not a ceiling](filter-gravimetry.md#theory-10.12.2-p23) when the nitrate is liquid. That warning matters at low humidity, where a droplet that fails to crystallize can give off more vapour than the solid. The salt dissolves above about 62% RH at 298 K, and at a somewhat higher humidity in the cold. At 80% RH we therefore take the solution to be the stable form. A stable solution gives off less vapour than the solid, or it would crystallize, so here 3.0 µg is still an upper limit. The limits of 16 and 3.0 µg say how much could leave a cubic metre's deposit. They do not say how much does leave within 42 minutes.

<a id="theory-10.13.1-p19"></a>
The fresh spot does protect the beta monitor from one problem. Whatever evaporates from this hour's spot after its second count is never measured again. Losses matter only between the two counts, and an hour's loss cannot make a later hour read low. What happens when the same filter stays in place for days?

<a id="theory-10.13.2"></a>
## 10.13.2 TEOM resonance and volatile losses

<a id="theory-10.13.2-p1"></a>
The TEOM, or **tapered element oscillating microbalance**, weighs its filter while air passes through it. The filter sits on the free end of a hollow tube that narrows toward the tip. The other end is clamped. Air flows through the filter and down the tube. An electronic circuit keeps the tube swinging at its **resonance**, the frequency at which it swings most easily. Added mass slows the swing.

<a id="theory-10.13.2-p2"></a>
Treat the tube as a spring of stiffness $k$, in N m⁻¹, that carries a mass $m_{\mathrm{osc}}$ in kg, the filter with its deposit plus the moving part of the tube. With little friction, its frequency $f$, in Hz, is

<a id="theory-10.13.2-eq1"></a>
[Equation 10.13.2.1](#theory-10.13.2-eq1)

$$
f=\frac{1}{2\pi}\sqrt{\frac{k}{m_{\mathrm{osc}}}} .
$$

<a id="theory-10.13.2-p3"></a>
Here $\pi$ is the circle constant. Solve for the mass at two times and subtract. If $k$ has not changed, the mass of tube and filter cancels, and one constant is left, $K_0=k/4\pi^2$ in kg Hz². The constant is specific to each instrument [[4]](#teom-manual "Thermo, TEOM 1400a manual · Eqs. 1–4 and text, PDF pp. 33–35 · Frequency and mass, with a calibration constant for each instrument."). The change in mass, which is negative if the filter became lighter, is then

<a id="theory-10.13.2-eq2"></a>
[Equation 10.13.2.2](#theory-10.13.2-eq2)

$$
\Delta m=K_0\left(\frac{1}{f_{\mathrm{after}}^2}-\frac{1}{f_{\mathrm{before}}^2}\right).
$$

<a id="theory-10.13.2-p4"></a>
Only 3.0 of the 16.7 L min⁻¹ that enter the inlet pass through this small filter. The rest bypasses it. Operating frequencies are generally 150 to 400 Hz [[5]](#colorado-teom "Colorado Air Pollution Control Division (2022) · PDF p. 11 · Main and bypass flows, and the usual frequency range."). In one hour the filter sees 0.180 m³, and our air brings 2.94 µg. Our sources give no typical $K_0$, so we choose 12 kg Hz² and 250 Hz to see the scale. The hour then lowers the frequency by 1.9 mHz (thousandths of a hertz), from 250.0000 to 249.9981 Hz.

<details class="theory-proof">
<summary>Show full derivation · From a spring to a mass change</summary>

<a id="theory-10.13.2-p5"></a>
Let $y$ be the sideways displacement of the tube's free end, in m, at time $t$, in s. The spring force $-ky$ accelerates the mass, and a swing at frequency $f$ solves the equation of motion. To see the size of a small change, take the differential of $m_{\mathrm{osc}}=K_0/f^2$.

<a id="theory-10.13.2-eq3" tabindex="-1"></a>
[Equation 10.13.2.3](#theory-10.13.2-eq3) · Resonance and sensitivity

$$
\begin{aligned}
m_{\mathrm{osc}}\frac{d^2y}{dt^2} &= -k\,y,\qquad y\propto\cos(2\pi f t),\\
(2\pi f)^2 &= \frac{k}{m_{\mathrm{osc}}}\quad\Rightarrow\quad m_{\mathrm{osc}}=\frac{k}{4\pi^2f^2}=\frac{K_0}{f^2},\\
\Delta m &\approx -\frac{2K_0}{f^3}\,\Delta f .
\end{aligned}
$$

<a id="theory-10.13.2-p6"></a>
With our illustrative constants $m_{\mathrm{osc}}=12/250^2=1.92\times10^{-4}$ kg, or 0.192 g. One microgram lowers $f$ by 0.65 mHz, and 2.94 µg by 1.9 mHz. The stiffness must hold just as steady. At fixed mass, $f^2$ follows $k$, so a fall in $k$ of 15 parts per million looks like 2.94 µg of new particles, a full hour of our air.

</details>

<a id="theory-10.13.2-p7"></a>
The oscillating tube, called the element, expands and contracts with temperature, so it is held at a fixed temperature. That temperature is warm because the particles must also be dried [[6]](#green07 "Green, Baker & Fuller (2007) · PDF p. 12 · Reasons for heating the element, and the materials it loses."). The hourly concentration follows from the deposit's mass $m(t)$ at the start and end of an hour, with $t$ the time in s and $V_{\mathrm{hour}}$ the air drawn through the filter in that hour, in m³. The difference is the $\Delta m$ of [Equation 10.13.2.2](#theory-10.13.2-eq2), and it can have either sign.

<a id="theory-10.13.2-eq4"></a>
[Equation 10.13.2.4](#theory-10.13.2-eq4)

$$
c_{\mathrm{hour}}=\frac{m(t_{\mathrm{end}})-m(t_{\mathrm{start}})}{V_{\mathrm{hour}}} .
$$

<a id="theory-10.13.2-p8"></a>
This looks like the beta monitor's formula, but here $m$ includes every earlier hour's deposit. The filter is changed only after it has collected a few milligrams, which at 15 µg m⁻³ takes about 63 days [[5]](#colorado-teom "Colorado Air Pollution Control Division (2022) · PDF p. 14 · Filter loading at replacement, and the typical life of a filter."). If old material evaporates faster than new material arrives, the hour is negative. The arithmetic is correct and the filter did get lighter. The concentration in the air was not negative.

### Does warming remove the water?

<a id="theory-10.13.2-p9"></a>
On our cold day it can. The TEOM that we follow keeps its filter at 30 °C, or 303 K, a setting used in some configurations. The manufacturer's default is 50 °C [[4]](#teom-manual "Thermo, TEOM 1400a manual · PDF pp. 5, 27 and 165 · Default and low-temperature settings."). Even if the outside air at 283 K is saturated, warming it to 303 K at the same pressure lowers its RH to 29%. That is below the 35% at which pure ammonium sulfate [has crystallized](filter-gravimetry.md#theory-10.12.2-p4). In all our calculations for this TEOM the deposit is therefore dry.

<a id="theory-10.13.2-p10"></a>
That choice has three limits. First, the sulfate must be in particles separate from the nitrate, or must have crystallized before it was collected. Mixed in one particle, the two salts could [stay liquid down to about 20% RH](filter-gravimetry.md#theory-10.12.2-p12), and the TEOM would weigh their water as well. Second, we neglect water on the separate nitrate, which may stay liquid at 29% RH. Third, the result belongs to cold air. On a saturated day at 298 K the same filter could see 75% RH. At 50 °C it would see 26%, and a dryer in the sample line is the alternative to that much heat.

### How fast does the nitrate leave?

<a id="theory-10.13.2-p11"></a>
We need a rule for the loss, and we choose the simplest one. Let $m_{\mathrm{held}}$ be the nitrate now on the filter, in kg, and $Q$ the flow through the filter, in m³ s⁻¹. The deposit's mass $m(t)$ is $m_{\mathrm{held}}$ plus all the nonvolatile mass collected so far. Nitrate arrives at concentration $c_{\mathrm{semi}}$ and nonvolatile material at $c_{\mathrm{fixed}}$. Suppose the loss rate is proportional to the nitrate held, with a time constant $\tau$ in s. If no more nitrate arrived, about 37% of it would be left after one $\tau$. We choose 2 h for illustration.

<a id="theory-10.13.2-eq5"></a>
[Equation 10.13.2.5](#theory-10.13.2-eq5)

$$
\frac{dm_{\mathrm{held}}}{dt}=Q\,c_{\mathrm{semi}}-\frac{m_{\mathrm{held}}}{\tau} .
$$

<a id="theory-10.13.2-p12"></a>
Keep the air steady. At any instant the report $c_{\mathrm{report}}(t)$ is the mass arriving minus the mass leaving per unit time, divided by the flow. The hourly value $c_{\mathrm{hour}}$ is the mean of this report over the hour. We call a filter **clean** when it holds no nitrate, although it may hold weeks of nonvolatile deposit. Let the filter start with a nitrate load $m_{\mathrm{start}}$, in kg, which is zero for a clean filter. The first line below is the report at time $t$ after the start. The second is the mean of the report from the start to time $t$.

<a id="theory-10.13.2-eq6"></a>
[Equation 10.13.2.6](#theory-10.13.2-eq6)

$$
\begin{aligned}
c_{\mathrm{report}}(t) &= c_{\mathrm{fixed}}+\left(c_{\mathrm{semi}}-\frac{m_{\mathrm{start}}}{Q\,\tau}\right)e^{-t/\tau},\\
c_{\mathrm{mean}}(t) &= c_{\mathrm{fixed}}+\left(c_{\mathrm{semi}}\,\tau-\frac{m_{\mathrm{start}}}{Q}\right)\frac{1-e^{-t/\tau}}{t} .
\end{aligned}
$$

<a id="theory-10.13.2-p13"></a>
At the first instant a clean filter has nothing to lose, and the full 16.3 µg m⁻³ is reported. Use one unit of time for $Q$, $t$ and $\tau$. In hours, the flow of 3.0 L min⁻¹ is $Q=0.180$ m³ h⁻¹. For the first hourly value, put $t=1$ h, $\tau=2$ h and $m_{\mathrm{start}}=0$ in the second line, which gives $12.5+3.0=15.5$ µg m⁻³. The nitrate held then grows until losses match arrivals. This **settled load** is $Q\,c_{\mathrm{semi}}\,\tau$, or 1.4 µg here. From then on the report is 12.5 µg m⁻³, although nitrate still arrives and some is still on the filter. A filter that already carries the settled load when the day starts reads 12.5 from the first hour, because both brackets are then zero. For any later hour, use the nitrate on the filter at the start of that hour as $m_{\mathrm{start}}$. The first line of [Equation 10.13.2.7](#theory-10.13.2-eq7) gives that load, and the program below updates it hour by hour.

<a id="theory-10.13.2-fig1"></a>
<img src="../../images/continuous-mass-monitors/teom.svg" width="510" alt="Upper panel: hourly values over 24 hours from a warm filter that holds no nitrate at the start, while 16.3 µg per cubic metre arrive, 12.5 of it nonvolatile. For a loss time of 0.5 hours the values reach 12.5 within about three hours. For 2 hours they fall from 15.5 to 12.5 by about hour 10. For 8 hours they fall from 16.1 to 12.7 at the end of the day. The 24 hour means are 12.58, 12.82 and 13.71. Lower panel: with a 2 hour loss time all the nitrate arrives in the first 12 hours, when the arriving level is 20.2. The first hour reads 18.5 and later ones fall to 12.5. When the nitrate stops, the next hour reads 6.5, below the 12.5 that is still arriving, and the values then climb back. The arriving mean is 16.3 and the reported mean 12.5." />

**Figure 10.13.2.1.** A warm filter that keeps its deposit reports arrivals minus losses. Upper panel, steady air and three loss times $\tau$, all illustrative. Lower panel, $\tau=2$ h, with the whole day's nitrate arriving in the first 12 hours at 7.67 µg m⁻³, so 20.2 arrives in those hours (dashed). In the hatched area the monitor reads less than the nonvolatile mass still arriving, because earlier nitrate is leaving. The points are hourly means. Both filters hold no nitrate at the start.

<a id="theory-10.13.2-p14"></a>
Look at hour 13, the first point after the 12 h mark in the lower panel. The nonvolatile input has not changed, yet the reading falls by about half, from 12.5 to 6.5 µg m⁻³. The air did change once, when the nitrate stopped and the arriving mass fell from 20.2 to 12.5. A reader who took each hour as the air of that hour would instead see a fall to 6.5 and a slow recovery that never happened. With less nonvolatile material the same hour is negative. The filter holds 2.75 µg of nitrate when the nitrate stops, and it loses 1.08 µg in the next hour, or 6.0 µg m⁻³. If only 4.0 µg m⁻³ of nonvolatile material arrived, hour 13 would read 4.0 − 6.0 = −2.0 µg m⁻³. The program repeats both cases with $\tau=2$ h and checks the humidity at the filter.

```python
import numpy as np
import particula as par

# Highest humidity at the filter: saturated outside air, warmed (K)
outside_temperature, filter_temperature = 283.0, 303.0
saturation = par.gas.get_buck_vapor_pressure(
    np.array([outside_temperature, filter_temperature])
)
print(f"highest RH at the filter: {saturation[0] / saturation[1]:.0%}")

nonvolatile = 12.5  # µg/m^3
hourly_volume = 3e-3 * 60  # m^3 through the filter
time_constant = 2.0  # h, illustrative

nitrate_cases = {
    "nitrate all day": np.full(24, 3.83),  # µg/m^3 arriving in each hour
    "nitrate for 12 h": np.repeat([7.67, 0.0], 12),
}
for name, nitrate in nitrate_cases.items():
    held = 0.0  # µg of nitrate on the filter, clean at the start
    reported = []
    for arriving in nitrate:
        limit = hourly_volume * arriving * time_constant
        held_next = limit + (held - limit) * np.exp(-1 / time_constant)
        reported.append(nonvolatile + (held_next - held) / hourly_volume)
        held = held_next
    print(
        f"{name}: hour 1 {reported[0]:.1f}, hour 12 {reported[11]:.1f}, "
        f"hour 13 {reported[12]:.1f}, day {np.mean(reported):.1f} µg/m^3"
    )
```

<a id="theory-10.13.2-p15"></a>
It prints 29%. With nitrate all day, hours 1, 12 and 13 read 15.5, 12.5 and 12.5 µg m⁻³ and the day averages 12.8. With nitrate for 12 hours they read 18.5, 12.5 and 6.5, and the day averages 12.5. In both cases 16.3 µg m⁻³ arrived on average.

<details class="theory-proof">
<summary>Show full derivation · Loading, loss and the hourly mean</summary>

<a id="theory-10.13.2-p16"></a>
Let the filter hold $m_{\mathrm{start}}$ of nitrate at $t=0$. Multiply [Equation 10.13.2.5](#theory-10.13.2-eq5) by $e^{t/\tau}$ and integrate at constant $c_{\mathrm{semi}}$. The report is the nonvolatile input plus the rate of change of the held nitrate, divided by the flow.

<a id="theory-10.13.2-eq7" tabindex="-1"></a>
[Equation 10.13.2.7](#theory-10.13.2-eq7) · Any starting load

$$
\begin{aligned}
m_{\mathrm{held}}(t) &= Qc_{\mathrm{semi}}\tau\left(1-e^{-t/\tau}\right)+m_{\mathrm{start}}\,e^{-t/\tau},\\
c_{\mathrm{report}}(t) &= c_{\mathrm{fixed}}+\frac{1}{Q}\frac{dm_{\mathrm{held}}}{dt}\\
&= c_{\mathrm{fixed}}+\left(c_{\mathrm{semi}}-\frac{m_{\mathrm{start}}}{Q\tau}\right)e^{-t/\tau} .
\end{aligned}
$$

<a id="theory-10.13.2-p17"></a>
The last line is the first line of [Equation 10.13.2.6](#theory-10.13.2-eq6). Integrate it from 0 to $t$ and divide by $t$ to obtain the second. At long times the filter holds the settled load $Qc_{\mathrm{semi}}\tau$, whatever it held at the start. For a clean start the mean over 24 hours is 12.8 µg m⁻³, so only 8% of the day's nitrate appears in it.

</details>

### Is two hours a reasonable time constant?

<a id="theory-10.13.2-p18"></a>
Two hours is the right order of magnitude for one related measurement, and no more than that. A report for the United Kingdom compared hourly nitrate with the evaporation measured by a TEOM with a reference flow, described below. The match improved when the evaporation was shifted by 2 hours. The report also quotes an earlier study with lags between 40 and 100 minutes [[6]](#green07 "Green, Baker & Fuller (2007) · PDF p. 13 · Two-hour shift in London, and lags quoted from Hering et al. (2004), which we have not read."). These are delays between two records. Nobody fitted our $\tau$ to them, and we found no fitted value for a filter at 30 °C or at 50 °C.

<a id="theory-10.13.2-p19"></a>
The rule itself is also a choice. At 303 K a cubic metre of vapour-free air can carry off up to 38 µg of solid ammonium nitrate, ten times what arrives. If the air left the filter saturated, nitrate would not build up at all. Our finite $\tau$ stands for evaporation too slow to reach that limit. In the other direction, the linear rule has no ceiling. After a heavy nitrate episode it could predict a loss above 38 µg m⁻³, more than the air can take up from the solid, and there it fails.

### Can the loss be measured and added back?

<a id="theory-10.13.2-p20"></a>
Some TEOMs, called filter dynamics measurement systems (FDMS), try to. They first dry the sample with a **diffusion dryer**, a membrane tube that takes up water vapour, so the filter can run at 30 °C [[6]](#green07 "Green, Baker & Fuller (2007) · PDF p. 12 · The dryer allows 30 °C instead of 50 °C."). Then they switch between two flows every 6 minutes. The **base flow** is sampled air with its particles. The **reference flow** is the same air after a cold filter at 4 °C has removed them, so it brings no particles and only shows what the loaded filter gains or loses [[7]](#ecology-fdms "Washington State Department of Ecology (2015), Publication 00-02-007 · PDF p. 7 · Dryer, 6 min switching and cooled purge filter."). Manuals also call it the purge flow. Write $c_{\mathrm{base}}$ for the apparent concentration in the base flow and $c_{\mathrm{ref}}$ for that in the reference flow. Here *ref* marks a flow, and not the reference air volume of the previous section. $c_{\mathrm{ref}}$ is negative when the filter loses mass. In principle the restored value is

<a id="theory-10.13.2-eq8"></a>
[Equation 10.13.2.8](#theory-10.13.2-eq8)

$$
c_{\mathrm{restored}}=c_{\mathrm{base}}-c_{\mathrm{ref}} .
$$

<a id="theory-10.13.2-p21"></a>
If the filter loses as much per volume of air in both flows, the loss cancels and the arriving 16.3 µg m⁻³ is recovered. In our steady air nitrate arrives during only half of the time, so the settled filter holds half the nitrate that it would hold in continuous base flow. It therefore loses half as much, 1.9 µg m⁻³, in each flow. The base flow reads 16.3 − 1.9 = 14.4 µg m⁻³, the reference flow reads −1.9, and 14.4 − (−1.9) = 16.3. Switching alone then costs less than 0.1% of the nitrate, because 6 minutes is only one twentieth of $\tau=2$ h. Unequal losses matter more. If the loss in the reference flow is a tenth smaller than in the base flow, 95% of the nitrate is restored and the total is 16.1. The value stored for regulatory use has one more step, a proprietary equation applied to the difference [[7]](#ecology-fdms "Washington State Department of Ecology (2015), Publication 00-02-007 · PDF p. 7 · Equation applied to the raw mass concentration."). [Equation 10.13.2.8](#theory-10.13.2-eq8) therefore gives the principle and may not give the archived number.

<details class="theory-proof">
<summary>Show full derivation · What switching restores</summary>

<a id="theory-10.13.2-p22"></a>
Let $c_{\mathrm{baseloss}}$ and $c_{\mathrm{refloss}}$ be the losses per volume of air in the base and reference flows. After several $\tau$ the held nitrate settles into a repeating cycle. When $\tau$ is also much longer than 6 minutes, each loss is nearly constant within its half. The gain in one base period equals the loss in the reference period that follows. Write $c_{\mathrm{refloss}}=(1-\delta)\,c_{\mathrm{baseloss}}$, where $\delta$ is the fractional shortfall.

<a id="theory-10.13.2-eq9" tabindex="-1"></a>
[Equation 10.13.2.9](#theory-10.13.2-eq9) · Nitrate restored from unequal losses

$$
\begin{aligned}
c_{\mathrm{restored}} &= c_{\mathrm{fixed}}+c_{\mathrm{semi}}-c_{\mathrm{baseloss}}+c_{\mathrm{refloss}},\\
c_{\mathrm{semi}}-c_{\mathrm{baseloss}} &= c_{\mathrm{refloss}}\quad\Rightarrow\quad c_{\mathrm{baseloss}}=\frac{c_{\mathrm{semi}}}{2-\delta},\\
c_{\mathrm{restored}} &= c_{\mathrm{fixed}}+\frac{2(1-\delta)}{2-\delta}\,c_{\mathrm{semi}} .
\end{aligned}
$$

<a id="theory-10.13.2-p23"></a>
Equal losses, $\delta=0$, restore all the nitrate, and each is $3.83/2=1.92$ µg m⁻³. With $\delta=0.1$ the factor is $1.8/1.9=0.947$, and $12.5+0.947\times3.83=16.1$ µg m⁻³. If the reference flow strips more than the base flow, because its air carries less vapour, $\delta$ is negative and the result is too high.

</details>

<a id="theory-10.13.3"></a>
## 10.13.3 Hourly records beside the daily filter

<a id="theory-10.13.3-p1"></a>
Both monitors now report hours, and each hour depends on what its collector did with water and nitrate. We can set them beside the daily filter. What does a change in humidity do to each deposit? When do 24 hours average to the filter? How far apart are the instruments on one day of the same air?

### What if the humidity changes and the dry input does not?

<a id="theory-10.13.3-p2"></a>
Water shows the difference between one filter and many spots most clearly. Leave our cold day for a warmer, humid one with the same dry particles. The persistent filter is now neither warmed nor dried enough, and its sulfate stays a solution. Let the RH at the collector rise from 40 to 50% within one hour. By [Equation 10.12.2.2](filter-gravimetry.md#theory-10.12.2-eq2) each gram of sulfate takes up another 0.136 g of water. A persistent filter that has collected for one day holds 24 hours of sulfate, and all of it takes up water in that hour. The false signal is $0.136\times5.0\times24=16.3$ µg m⁻³, as large as all the dry mass that arrives in that hour. When the RH falls back, the same amount is subtracted, and if that happens on the same day the daily mean is unchanged. A fresh spot holds only this hour's sulfate, so its reading changes by at most $0.136\times5.0=0.7$ µg m⁻³, plus any water that the tape itself exchanges. The dry particles in the air were the same throughout.

### When do 24 hours average to the daily filter?

<a id="theory-10.13.3-p3"></a>
Add up 24 values of [Equation 10.13.2.4](#theory-10.13.2-eq4) from one persistent filter. Each hour's end is the next hour's start, so every mass in between cancels. With $t_0$ and $t_{24}$ the start and end of the day, and equal hourly volumes,

<a id="theory-10.13.3-eq1"></a>
[Equation 10.13.3.1](#theory-10.13.3-eq1)

$$
\frac{1}{24}\sum_{\mathrm{hours}}c_{\mathrm{hour}}=\frac{m(t_{24})-m(t_0)}{24\,V_{\mathrm{hour}}} .
$$

<a id="theory-10.13.3-p4"></a>
The mean is the day's change in the TEOM's own deposit, divided by the air. The averaging is exact, and it cannot repair a loss. Nor does it keep one day's nitrate in that day. Suppose a clean filter receives the day's nitrate only in the last 12 hours, at 7.67 µg m⁻³. At midnight it still holds 2.75 µg, so this day averages 13.1 µg m⁻³. When the same nitrate came in the first 12 hours the mean was 12.5. Now let our steady air follow. By the next midnight the filter holds only its settled load of 1.38 µg, so 1.37 µg of older nitrate has left. Divided by the day's 4.32 m³ that is 0.3 µg m⁻³, and the second day averages 12.2, below even the nonvolatile 12.5. Its first hour reads 9.5. Late nitrate raised one day and lowered the next.

<a id="theory-10.13.3-p5"></a>
The beta monitor needs its own statement. Its mean is $\frac{1}{24}\sum\Delta m/V$, the sum of the gains of 24 separate spots divided by the air drawn through all of them. No mass cancels between hours, and nothing is carried across midnight. It draws air for only 42 minutes of each hour, so if the air changes in the other 18 it has not sampled the same air as the filter.

<a id="theory-10.13.3-p6"></a>
The daily filter also starts without a deposit, but it is kept at a different temperature from either monitor and is weighed later in a room at 30–40% RH. The time held matters as much. A spot is counted within minutes of sampling, while the filter keeps the deposit of its first hour all day. Suppose that both were held at the same temperature and humidity and lost nitrate with $\tau=2$ h. When counted, a spot would still hold about 82% of its nitrate. A filter weighed at the end of the day would hold 8%. The two would report 15.6 and 12.8 µg m⁻³.

<a id="theory-10.13.3-p7"></a>
Now change water and nitrate at fixed dry input. In every row of the table the same steady air arrives all day, 12.5 µg m⁻³ nonvolatile and 3.8 ammonium nitrate. All instruments share the size cut and use the [actual volume](filter-gravimetry.md#theory-10.12.1-p9), at the temperature and pressure outside. We leave out counting noise, water on nitrate or on the tape, and adsorbed vapour. Sulfate and nitrate are separate particles. “Liquid” or “crystal” refers to the sulfate. Compare each day with the 16.3 µg m⁻³ that arrives.

| Instrument | Nitrate | Water when measured | Day (µg m⁻³) |
| --- | --- | --- | ---: |
| Daily filter | All kept | Crystal, none | 16.3 |
| Daily filter | All kept | Liquid at 40% RH | 17.8 |
| Daily filter | All lost by weighing | Crystal, none | 12.5 |
| Daily filter | All lost by weighing | Liquid at 40% RH | 14.0 |
| Beta monitor | All kept between counts | Crystal, none | 16.3 |
| Beta monitor | All kept between counts | Liquid at 35% RH | 17.5 |
| Beta monitor | Half lost between counts | Crystal, none | 14.4 |
| Beta monitor | All lost between counts | Crystal, none | 12.5 |
| TEOM, $\tau=2$ h | Lost, clean start | Crystal, none | 12.8 |
| TEOM, $\tau=2$ h | Lost, settled load at start | Crystal, none | 12.5 |
| TEOM, $\tau=2$ h | Lost, 2.75 µg carried over at start | Crystal, none | 12.2 |
| TEOM with base − reference | Restored, equal losses | Dried, none | 16.3 |

<a id="theory-10.13.3-p8"></a>
The sign of monitor minus filter is not fixed. A warm TEOM that reads 12.8 is 3.5 µg m⁻³ below a dry filter that kept its nitrate, and 0.3 above a dry filter that lost it. With the carried-over load it reads 0.3 below that same filter. Two instruments can also agree because both lost the same material. Agreement at 12.5 leaves 3.8 µg m⁻³ missing from both.

### What do paired measurements show?

<a id="theory-10.13.3-p9"></a>
Field pairs resemble particular rows of the table. The settled TEOM row, 12.5, beside the first daily filter row, 16.3, is a gap equal to the nitrate. Three studies show such gaps, and we have read only their abstracts. In a Bakersfield winter, a TEOM read lower than the filter by about the ammonium nitrate concentration, while a beta monitor correlated well with the filter [[8]](#chung01 "Chung et al. (2001) · Abstract · Winter comparison in Bakersfield, 1998–1999."). In Erfurt, 32 daily TEOM means were 0.74 of those from the filter of an impactor, a sampler that sorts particles by their inertia. When that filter was heated to 50 °C, the ratio became 1.06, as if the comparison had moved to a filter row marked “All lost”. Nitrate was very low there, so the authors inferred that semivolatile organics had been lost [[9]](#cyrys01 "Cyrys et al. (2001) · Abstract · TEOM and impactor, with and without heating the filter."). The filter itself can move from “All kept” toward “All lost” with the season. In a set of urban studies, a filter sampler lost less than a third as much semivolatile mass as a heated TEOM in cold winter conditions, and essentially as much in warm summer conditions [[10]](#wilson06 "Wilson et al. (2006) · Abstract · Filter loss relative to heated-TEOM loss by season.").

<a id="theory-10.13.3-p10"></a>
Hourly records show negative values as well, as our hour 13 did with little nonvolatile input. At Fort McMurray in Canada, with a TEOM at 40 °C, 34% of the hours in October 2012 were negative. That month's mean was only 1.7 µg m⁻³ [[11]](#hsu16 "Hsu et al. (2016) · Results · Share of negative hourly TEOM values, and the mean, in October 2012."). Beta monitors have no single sign of bias, and neither do the four beta rows when each is set beside the four filter rows. In 188 daily pairs from the United States, all at 55.5 µg m⁻³ or more, they averaged 78.6 µg m⁻³ against 79.4 on the filter [[12]](#hagler22 "Hagler et al. (2022) · Introduction · Paired beta monitor and filter means at high concentration."). Over two years in Queens, New York, the abstract reports both the beta monitor and the FDMS about 25% above the filter [[13]](#schwab06 "Schwab et al. (2006) · Abstract only · Two-year comparison in Queens, New York."). None of these studies tests our calculated day.

### What breaks each conversion to mass?

| Conversion | Fails when | What you would see |
| --- | --- | --- |
| Counts to mass per area | The deposit is uneven, or the exponential no longer fits | An error that changes with the loading, which one even foil at 0.8 mg cm⁻² cannot show |
| Mass per area to mass | The deposit area differs from the assumed 1 cm² | The same percentage error in every hour |
| One $\mu$ for all particles | Composition moves far from the calibration | An error that follows composition |
| Frequency to mass | Stiffness drifts with temperature | False mass of either sign |
| Mass change to concentration | Old deposit gains or loses water or nitrate | Low, high or negative hours that lag the air |
| Hourly mean to daily filter | One of the four matching conditions fails | A steady or seasonal offset, or one day high and the next low when nitrate arrives late |

### How should we compare an hourly record with a filter?

<a id="theory-10.13.3-p11"></a>
Work in this order.

1. Check that the size cut and the configuration are the ones you expect, and find out which adjustments the instrument has applied.
2. Undo any adjustment made for regulation, such as $3.00+1.03\,c$ with $c$ in µg m⁻³. Keep the factory calibration.
3. Convert both records to one volume basis.
4. Check the flow, the span and $K_0$. A wrong flow changes every hour by the same percentage. A steady record that is 23% low looks the same as a TEOM with its settled load, 12.5 beside 16.3.
5. Keep the negative hours, set aside hours with a known fault, and count the missing ones.

<a id="theory-10.13.3-p12"></a>
Only then average, and ask what water and nitrate did to the difference. The fifth step has support in practice. Operators of one beta network are told to keep small negative values, since hourly noise there is about 3 µg m⁻³ either way. When values fall below −10 µg m⁻³ they are told to check the monitor for a problem [[14]](#ecology-bam "Washington State Department of Ecology (2019), Publication 17-02-005 · §7.2, PDF p. 35 · Handling of negative hourly values."). Deleting the small negative values would raise the daily mean. If hours are missing, the mean describes only the hours that remain.

<a id="theory-10.13.3-p13"></a>
The second step matters because an approved monitor can report an adjusted value. In the United States an **equivalent method** is one that the Environmental Protection Agency has designated as such beside the [reference method](filter-gravimetry.md#theory-10.12.2-p1), the filter procedure that defines PM₂.₅ for regulation [[15]](#cfr53-1 "40 CFR §53.1 · Definition of equivalent method."). The listing covers one configuration, including the humidity set point, the counting time, the inlet and the cyclone that makes the size cut [[16]](#epa-list "U.S. EPA (July 2026) · PDF p. 15 · EQPM-0308-170 for the PM2.5 beta monitor."). An adjustment can be part of it. To count as an equivalent method for PM₁₀, the particles that pass a 10 µm cut, the older TEOM must report $3.00+1.03\,c$ [[4]](#teom-manual "Thermo, TEOM 1400a manual · PDF p. 94 · Constants required for the PM10 equivalent method."). That offset hides low and negative raw values. If the archive includes it, subtract 3.00 and divide by 1.03.

<a id="theory-10.13.3-p14"></a>
The third step can change the answer more than the nitrate did in some rows of the table. United States rules compare PM₂.₅ on actual volume and PM₁₀ on the volume at 25 °C and 760 mmHg [[17]](#cfr50-3 "40 CFR §50.3 · Reference conditions, and the exception for PM2.5."). At our [site at 83 kPa and 283 K](filter-gravimetry.md#theory-10.12.1-p12) the same deposit gives 16.3 µg m⁻³ on the first basis and 18.9 on the second.

### Check your understanding

1. A beta monitor counts 1,600,000 electrons before and 1,592,000 after sampling 0.700 m³ through 1 cm², with $\mu=0.3$ cm² mg⁻¹. What mass, concentration and counting uncertainty does it report? Suppose that the deposit really covers 1.05 cm² at the measured mass per area. What were the true mass and concentration, and how far off is the report?
2. A TEOM with $K_0=12$ kg Hz² falls from 250.0000 to 249.9980 Hz in an hour at 3.0 L min⁻¹. What does it report? In a later hour its filter starts with 2.0 µg of nitrate while our steady air arrives, 12.5 µg m⁻³ nonvolatile and 3.8 nitrate. With $\tau=2$ h, what does that hour read, and why is it below 12.5?
3. A warm TEOM and a daily filter both report 12.5 µg m⁻³ for the same day. Does this show that the air held 12.5?

<details>
<summary>Show the answers</summary>

1. $\ln(1.600/1.592)=0.00501$, so $x$ is 16.7 µg cm⁻² and the mass is 16.7 µg. Dividing by 0.700 m³ gives 23.9 µg m⁻³, and [Equation 10.13.1.4](#theory-10.13.1-eq4) with these counts gives ± 5.3 at one standard deviation. On 1.05 cm² the true mass was 5% larger, 17.5 µg, and the true concentration 25.1 ± 5.6 µg m⁻³. The monitor still assumes 1 cm² and reports 23.9, which is 1/1.05 of the true value, or 4.8% low. The span check would not reveal this.
2. $12\,(1/249.9980^2-1/250^2)$ is 3.07 µg, and dividing by 0.180 m³ gives 17.1 µg m⁻³. For the later hour use the second line of [Equation 10.13.2.6](#theory-10.13.2-eq6) with $t=1$ h, $\tau=2$ h and $Q=0.180$ m³ h⁻¹. The arriving nitrate adds 3.0 µg m⁻³. The starting load loses $2.0\,(1-e^{-0.5})=0.79$ µg, or 4.4 µg m⁻³. The reading is 12.5 + 3.0 − 4.4 = 11.1 µg m⁻³. It is below 12.5 because the filter holds more than its settled load of 1.4 µg, so nitrate leaves faster than it arrives.
3. No. Both may have lost the same nitrate. On our calculated day 16.3 µg m⁻³ arrived, and a warm TEOM with its settled load and a dry filter that lost its nitrate both read 12.5. A separate nitrate measurement, or the reference flow of an FDMS, would help to tell.

</details>

### So why might the hours disagree with the filter?

> An hourly monitor reports how much its own deposit changed, and a daily filter reports what one deposit weighed after conditioning. For calibrated instruments that sample the same air, on collectors that take up no vapour themselves, the 24 values average to the filter, within counting noise, if four conditions hold: the same size cut, the same air volume basis, the same history of temperature, humidity and air flow from the inlet to the weighing, and no change in what a persistent filter already held when the day began.

<a id="theory-10.13.3-p15"></a>
The differences fall into three groups. **Averaging shrinks** counting noise, from 5.3 to 1.1 µg m⁻³ at one standard deviation in our estimate. The manufacturer's limit for one hour implies less than 2.4 on the same basis. **What cancels within a day** on a persistent filter is mass that leaves and returns. A humidity rise that reverses before midnight swings the hours, but [Equation 10.13.3.1](#theory-10.13.3-eq1) returns the same mean. **What persists** is a wrong spot area, coefficient or flow, which stays in every hour, and nitrate lost before it is measured. While 16.3 µg m⁻³ arrives, the calculated TEOM day reads 12.8 if the filter starts without nitrate, 12.5 if it starts with its settled load, and 12.2 after a day whose nitrate came late. How large these effects are on a real day is the limit of this section. Our $\tau$ is assumed, and neither instrument says by itself which material was lost.

<a id="theory-10.13.3-p16"></a>
With every hourly mass value, record the instrument, its configuration and its size cut, the flow and the minutes sampled in each hour, and the volume basis with its temperature and pressure. Add the humidity set point or the filter temperature, and for a persistent filter its age. Say whether reference-flow, offset or slope corrections were applied, how negative values were handled, and what the last span, $K_0$ and flow checks showed.

<a id="theory-10.13.3-p17"></a>
Mass alone cannot tell nitrate from sulfate or water. If hourly and daily masses differ, we have to ask what the material was. Which chemical components make up the mass, and which of them can a filter or an online instrument identify? [Filter chemistry and online soluble ions](filter-chemistry.md#theory-10.14-p1) take up that question next.

[Part III opening and symbols](../parts/part-ii/index.md) · [Index for Part III](../parts/part-ii/subject-index.md)

## Sources

<a id="bam-manual"></a>
[1] Met One Instruments. *BAM 1020 Particulate Monitor Operation Manual*. BAM 1020-9800, Rev Y. [PDF](https://metone.com/wp-content/uploads/2021/08/BAM-1020-9800-Manual-Rev-Y.pdf). PDF pp. 9, 30–32, 49–50, 55, 73 and 108–109. Return to [the attenuation law](#theory-10.13.1-p2), [the hourly cycle](#theory-10.13.1-p6), [typical counts](#theory-10.13.1-p10), [the detection limits](#theory-10.13.1-p13), [the factory calibration](#theory-10.13.1-p14), [the span check](#theory-10.13.1-p15), [composition](#theory-10.13.1-p16) or [the heater](#theory-10.13.1-p17).

<a id="jaklevic80"></a>
[2] J. M. Jaklevic, R. C. Gatti, F. S. Goulding, B. W. Loo and A. C. Thompson (1980). *Aerosol Analysis for the Regional Air Pollution Study: Final Report*. Lawrence Berkeley Laboratory, LBL-6497. [PDF](https://www.osti.gov/servlets/purl/7048190). Printed pp. 8–12, Eq. 3 and Table 2. Return to [the exponential form](#theory-10.13.1-p3) or [coefficients by material](#theory-10.13.1-p16).

<a id="bam-bulletin"></a>
[3] Met One Instruments (2011). *BAM-1020 Filter Pressure Drop Setting*. Technical bulletin. [PDF](https://metone.com/wp-content/uploads/2019/04/bam-1020_filter_pressure_drop_setting.pdf). P. 1. Return to [the spot area](#theory-10.13.1-p6).

<a id="teom-manual"></a>
[4] Thermo Fisher Scientific. *TEOM Series 1400a Ambient Particulate Monitor Operating Manual*. [PDF](https://assets.thermofisher.com/TFS-Assets/LSG/manuals/EPM-manual-TEOM1400ab.pdf). PDF pp. 5, 27, 33–35, 94 and 165. Return to [frequency and mass](#theory-10.13.2-p3), [filter temperature](#theory-10.13.2-p9) or [the PM₁₀ constants](#theory-10.13.3-p13).

<a id="colorado-teom"></a>
[5] Colorado Air Pollution Control Division (2022). *Standard Operating Procedure for the Determination of Particulate Matter in Ambient Air Using a TEOM*. Appendix PM3, version 4. [PDF](https://www.colorado.gov/airquality/tech_doc_repository.aspx?action=open&file=AppPM3_SOP_TEOM_PM_Monitoring.pdf). PDF pp. 11 and 14. Return to [flows and frequency](#theory-10.13.2-p4) or [filter life](#theory-10.13.2-p8).

<a id="green07"></a>
[6] David Green, Timothy Baker and Gary Fuller (2007). *The King's College London Volatile Correction Model for PM10*. [PDF](https://uk-air.defra.gov.uk/assets/documents/reports/cat13/0711261345_KCL_Volatile_Correction_Model_for_PM10.pdf). PDF pp. 12–13. It quotes S. Hering and colleagues (2004), Atmospheric Environment 38, 5183–5192. Return to [why the element is heated](#theory-10.13.2-p7), [measured lags](#theory-10.13.2-p18) or [the dryer](#theory-10.13.2-p20).

<a id="ecology-fdms"></a>
[7] Washington State Department of Ecology (2015). *PM2.5 Tapered Element Oscillating Microbalance with Filter Dynamic Measurement System Operating Procedure*. Publication 00-02-007. [PDF](https://apps.ecology.wa.gov/publications/publications/0002007.pdf). PDF p. 7. Return to [the two flows](#theory-10.13.2-p20) or [the stored value](#theory-10.13.2-p21).

<a id="chung01"></a>
[8] A. Chung and colleagues (2001). *Comparison of Real-Time Instruments Used To Monitor Airborne Particulate Matter*. Journal of the Air & Waste Management Association 51, 109–120. [DOI 10.1080/10473289.2001.10464254](https://doi.org/10.1080/10473289.2001.10464254). Abstract only. Return to [the Bakersfield winter](#theory-10.13.3-p9).

<a id="cyrys01"></a>
[9] J. Cyrys and colleagues (2001). *PM2.5 measurements in ambient aerosol: comparison between Harvard impactor (HI) and the tapered element oscillating microbalance (TEOM) system*. Science of the Total Environment 278, 191–197. [DOI 10.1016/S0048-9697(01)00648-9](https://doi.org/10.1016/S0048-9697%2801%2900648-9). Abstract only. Return to [the heated filter in Erfurt](#theory-10.13.3-p9).

<a id="wilson06"></a>
[10] W. E. Wilson and colleagues (2006). *The Measurement of Fine Particulate Semivolatile Material in Urban Aerosols*. Journal of the Air & Waste Management Association 56, 384–397. [DOI 10.1080/10473289.2006.10464527](https://doi.org/10.1080/10473289.2006.10464527). Abstract only. Return to [filter losses by season](#theory-10.13.3-p9).

<a id="hsu16"></a>
[11] Y.-M. Hsu, X. Wang, J. C. Chow, J. G. Watson and K. E. Percy (2016). *Collocated comparisons of continuous and filter-based PM2.5 measurements at Fort McMurray, Alberta, Canada*. Journal of the Air & Waste Management Association 66, 329–339. [DOI 10.1080/10962247.2015.1136362](https://doi.org/10.1080/10962247.2015.1136362). Return to [negative hours](#theory-10.13.3-p10).

<a id="hagler22"></a>
[12] G. Hagler and colleagues (2022). *Evaluation of two collocated federal equivalent method PM2.5 instruments over a wide range of concentrations in Sarajevo, Bosnia and Herzegovina*. Atmospheric Pollution Research 13, 101374. [DOI 10.1016/j.apr.2022.101374](https://doi.org/10.1016/j.apr.2022.101374). Introduction. Return to [high concentrations](#theory-10.13.3-p10).

<a id="schwab06"></a>
[13] J. J. Schwab and colleagues (2006). *New York State Urban and Rural Measurements of Continuous PM2.5 Mass by FDMS, TEOM, and BAM*. Journal of the Air & Waste Management Association 56, 372–383. [DOI 10.1080/10473289.2006.10464523](https://doi.org/10.1080/10473289.2006.10464523). Abstract only. Return to [the Queens comparison](#theory-10.13.3-p10).

<a id="ecology-bam"></a>
[14] Washington State Department of Ecology (2019). *PM2.5 and PM10 Beta Attenuation Monitor Operating Procedure*. Publication 17-02-005. [PDF](https://gaftp.epa.gov/R10Tribalair/QAPP%20Materials/QAPP%20Examples/Category1_Regulatory/WDOE_BAM_SOP_2019.pdf). §7.2, PDF p. 35. Return to [negative values](#theory-10.13.3-p12).

<a id="cfr53-1"></a>
[15] Code of Federal Regulations, Title 40, §53.1. *Definitions*. [Legal Information Institute](https://www.law.cornell.edu/cfr/text/40/53.1). Return to [equivalent methods](#theory-10.13.3-p13).

<a id="epa-list"></a>
[16] U.S. Environmental Protection Agency (2026). *List of Designated Reference and Equivalent Methods*. 28 July 2026. [PDF](https://www.epa.gov/system/files/documents/2026-07/amtic-list-july-2026_508-compliant.pdf). PDF p. 15. Return to [listed configurations](#theory-10.13.3-p13).

<a id="cfr50-3"></a>
[17] Code of Federal Regulations, Title 40, §50.3. *Reference conditions*. [Legal Information Institute](https://www.law.cornell.edu/cfr/text/40/50.3). Return to [the volume basis](#theory-10.13.3-p14).

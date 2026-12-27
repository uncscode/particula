---
theorySection: true
theorySymbols:
  σ: local-optical-coefficient@theory-10.25.1-p1
  U: local-trapped-light-energy@theory-10.25.1-p5
  P: local-lamp-power@theory-10.25.1-p5
  t: local-time@theory-10.25.1-p5
  L: local-cavity-length@theory-10.25.1-p3
  R: local-mirror-reflectivity@theory-10.25.1-p3
  c: local-speed-of-light@theory-10.25.1-p3
  τ: local-decay-time@theory-10.25.1-p3
  θ: local-phase-lag@theory-10.25.1-p7
  f: local-modulation-frequency@theory-10.25.1-p7
  π: local-circle-constant@theory-10.25.1-p7
  i: local-imaginary-unit@theory-10.25.1-p9
  ω: local-single-scattering-albedo@theory-10.25.2-p2
  u: local-relative-uncertainty@theory-10.25.2-p3
  ρ: local-correlation@theory-10.25.2-p3
  δ: local-relative-error@theory-10.25.2-p5
  g: local-shared-scale-error@theory-10.25.2-p8
  r: local-ratio-error@theory-10.25.2-p8
description: Calculate aerosol extinction from cavity decay times or phase shifts, then find when extinction minus scattering gives a usable absorption coefficient.
---

# 10.25 Cavity extinction and optical closure

<a id="theory-10.25"></a>
<a id="theory-10.25-fig1"></a>
![Two ways to look at the same bright and dark particles. On the left, light bounces between two mirrors through the particles and grows fainter at each crossing. On the right, a beam crosses them and the bright ones turn light aside. Below, bars share one scale. Extinction is 168 and scattering 151, in inverse megametres, which leaves a short dark bar of 17 for absorption. Three error bars show one standard uncertainty of that difference. With separate scales it is plus or minus 103% and reaches down to zero absorption. With one shared scale for fine particles it is plus or minus 41%, and at best 19%.](../../images/cavity-extinction/toc.svg)

<a id="theory-10.25-p1"></a>
Can we measure absorption by subtracting scattering from extinction? An optical cavity measures *extinction*, all the light particles remove from a beam, by timing how fast light trapped between two mirrors fades. A nephelometer measures *scattering*, the light turned aside. The small remainder is *absorption*. Whether we can resolve it depends on how precisely the two measurements agree. In our example, scattering accounts for 90% of extinction. For submicron particles, the uncertainty from two separately calibrated instruments is as large as the absorption itself. We can put both instruments on one scale by matching their readings for small particles that absorb nothing. The nephelometer still misses light scattered nearly straight ahead, especially by coarse particles. Treating the range of modeled corrections for missed light as one standard deviation gives a relative uncertainty in absorption of 41% for fine particles and 83% when coarse particles are present. Even an exact correction leaves 19% with our assumed calibration. The samples must match, too. If the extinction cell is warmer, particles can lose water and the drop in scattering looks like lost absorption. When an independent absorption measurement agrees with the difference within their combined uncertainty, we call that *optical closure*.

## Knowledge graph

<a id="theory-10.25-fig2"></a>
<img src="../../images/cavity-extinction/graph.svg" width="440" alt="A map asking whether a small difference can be trusted. The same air, holding bright and dark particles, goes to two instruments. A cavity traps light between mirrors and times it. More particles mean a shorter time, read as a decay or as a phase lag under the same law, and the extinction is 168 inverse megametres. A nephelometer catches light turned aside, which gives a scattering of 151. It misses light turned only slightly, so correct that first. The two must match in humidity, wavelength, temperature and pressure. Bars drawn to one scale show the subtraction and leave 17 for absorption. When scattering nearly equals extinction, subtraction magnifies relative errors that the two instruments do not share. A card shows what survives as a share of absorption. At an albedo of 0.50 the uncertainty is 14% with separate scales, 7% with a shared one and 5% at best, when lost angles are corrected exactly. At 0.90 it is 103%, 41% for fine particles and 19% at best. One scale is set with non-absorbing particles. Last comes the question of whether the budget closes, which only an independent absorption can answer.">

<a id="theory-10.25-p2"></a>
Follow one parcel of air from the top into two instruments and down to the subtraction, where most of the extinction and scattering cancels. Both instruments must see the same humidity, wavelength, temperature and pressure. An error that both instruments share passes into the absorption once. Here a 1% error in scattering alone changes the inferred absorption by 9%.

<a id="theory-10.25-p3"></a>
*Single-scattering albedo* is the scattered share of the extinction, so a high albedo means bright particles and a small difference. The opening figure and the large card in the map show the fine-particle case. “Shared, at best” is the same shared scale when the unseen light is corrected exactly. At the bottom, an independent absorption measurement tests the result. Even agreement can hide errors that offset each other. The second subsection works out every number on the card. First we measure the extinction itself.

<a id="theory-10.25.1"></a>
## 10.25.1 Cavity phase and decay

<a id="theory-10.25.1-p1"></a>
We keep the air of [Section 10.24](filter-absorption.md#theory-10.24.1-p1). Its soot-like particles have an absorption coefficient $\sigma_{\mathrm{ap}}$ of 16.8 Mm⁻¹ for green light at 530 nm (inverse megametres, $10^{-6}$ m⁻¹). Such a coefficient is the share of light lost per metre of path, as long as that share is small. The soot also scatters 7.4 Mm⁻¹. Bright particles that absorb nothing are added until the total scattering coefficient $\sigma_{\mathrm{sp}}$ reaches 151.1 Mm⁻¹. The [extinction coefficient](../optics/population-extinction.md#theory-8.3.1) $\sigma_{\mathrm{ep}}$ is absorption plus scattering, 167.9 Mm⁻¹. All three refer to dry particles in air at 20 °C and 1 atm.

<a id="theory-10.25.1-p2"></a>
These are small numbers. A beam that crosses a cell 26 cm long loses only 44 millionths of its light to all these particles, and 4 millionths to absorption by the soot. An ordinary lamp flickers by far more than that. The remedy is to make the light cross the cell thousands of times.

### How do mirrors turn a small loss into a time?

<a id="theory-10.25.1-p3"></a>
Face two mirrors toward each other a distance $L$ apart. Each returns a share $R$ of the light that strikes it. Send in a short pulse. Every crossing loses a little to the mirrors, to the air and to the particles, so the light fades exponentially, like the ringing of a struck bell. The *ring-down time* $\tau$ is the time for the light to fall to $1/e$, about 37%. Let $\tau_0$ be its value when the cell holds the same air with its particles filtered out, and let $c$ be the speed of light. To get particle extinction, subtract the filtered decay rate $1/\tau_0$ from the sample rate $1/\tau$ and divide by the speed of light. If the sample fills only part of the cell, multiply by the ratio of the full length to the sample length [[1]](#davies18 "Davies et al. (2018) · p. 2316, Eq. 1 · Extinction from two ring-down times and the length ratio.")

<a id="theory-10.25.1-eq1"></a>
[Equation 10.25.1.1](#theory-10.25.1-eq1)

$$
\sigma_{\mathrm{ep}}=\frac{L}{L_{\mathrm{sample}}}\,\frac1c\left(\frac1\tau-\frac1{\tau_0}\right),\qquad
\frac1{\tau_0}=c\left[\frac{1-R}{L}+\sigma_{\mathrm{air}}\right].
$$

<a id="theory-10.25.1-p4"></a>
Here $L_{\mathrm{sample}}$ is the length that actually holds sample. It is shorter than $L$ because clean air is blown past the mirrors to protect them. The extinction of the particle-free air is $\sigma_{\mathrm{air}}$. We calculated about 13 Mm⁻¹ for it, from the scattering by air molecules at 530 nm, 20 °C and 1 atm. Lengths are in m, times in s and coefficients in m⁻¹.

<a id="theory-10.25.1-p6"></a>
Two features make this a strong measurement. The brightness of the pulse has dropped out, so a fading lamp does no harm. The mirrors have dropped out too, as long as they do not change between the filtered and the unfiltered reading. That is why an instrument switches to filtered air again and again.

<details class="theory-proof">
<summary>Show full derivation · Light leaking from a closed box</summary>

<a id="theory-10.25.1-p5"></a>
Let $U$ be the energy of the light in the cavity, in J, and $P(t)$ the power that enters it, in W. A crossing takes the time $L/c$. During one crossing the mirrors remove a share $1-R$, the air removes $\sigma_{\mathrm{air}}L$ and the particles remove $\sigma_{\mathrm{ep}}L_{\mathrm{sample}}$. All three shares are far below 1, so they add, and $-\ln R$ can be written as $1-R$. The error of that step is one part in ten thousand for $R=0.9998$.

<a id="theory-10.25.1-eq2" tabindex="-1"></a>
[Equation 10.25.1.2](#theory-10.25.1-eq2) · Energy balance for trapped light

$$
\begin{aligned}
\frac{dU}{dt}&=P(t)-\frac{U}{\tau},\qquad
\frac1\tau=\frac cL\left[(1-R)+\sigma_{\mathrm{air}}L+\sigma_{\mathrm{ep}}L_{\mathrm{sample}}\right],\\
P=0:\quad U(t)&=U(0)\,e^{-t/\tau} .
\end{aligned}
$$

<a id="theory-10.25.1-p10"></a>
Write $1/\tau$ once with particles and once without, and subtract. The mirror and air terms cancel, and dividing by $cL_{\mathrm{sample}}/L$ gives [Equation 10.25.1.1](#theory-10.25.1-eq1). A detector outside one mirror sees the light that leaks through it. That is a fixed share of $U$, so it decays and lags exactly as $U$ does. The balance assumes that every part of the trapped light sees the same loss. If different colors or beam paths decay at different rates, the sum is no longer one exponential, and a decay time and a phase give slightly different averages.

</details>

### How does a flashing lamp reveal the decay time?

<a id="theory-10.25.1-p7"></a>
A *cavity attenuated phase shift* monitor uses a light-emitting diode that switches on and off steadily, $f$ times a second. The light leaving the cavity follows the lamp late, because trapped light takes time to build up and to drain. The *phase lag* $\theta$ is the delay, as an angle within one cycle, of the part of the light that varies as a sine wave at the frequency $f$. More particles drain the cavity faster, so the lag shrinks. In terms of the lag $\theta_0$ in filtered air [[2]](#arm "Sedlacek (2016) · pp. 7–8, §9 · Extinction from the cotangents of two phase shifts, without the length ratio.")

<a id="theory-10.25.1-eq3"></a>
[Equation 10.25.1.3](#theory-10.25.1-eq3)

$$
\cot\theta=\frac{1}{2\pi f\,\tau},\qquad
\sigma_{\mathrm{ep}}=\frac{L}{L_{\mathrm{sample}}}\,\frac{2\pi f}{c}\left(\cot\theta-\cot\theta_0\right).
$$

<a id="theory-10.25.1-p8"></a>
Compare this with [Equation 10.25.1.1](#theory-10.25.1-eq1). Substituting the first relation into the second returns it, as long as the light decays as a single exponential. Ring-down and phase shift are two ways to read the same clock.

<a id="theory-10.25.1-p18"></a>
Two things still need checking against a standard. The first is the length ratio. In four phase-shift monitors the sample filled an effective 0.70 to 0.78 of the cell, so $L/L_{\mathrm{sample}}$ was about 1.3 to 1.4. Each was found by comparison with another instrument [[3]](#modini "Modini et al. (2021) · p. 824, §2.2.1 · Geometry correction factors of four monitors, determined against reference instruments."). In one ring-down cell the ratio was 1.15 to 1.17 for particles, by geometry, but only about 1.05 for ozone, which spreads into the clean air at the mirrors [[1]](#davies18 "Davies et al. (2018) · p. 2316 · Length ratios for aerosol by geometry and for ozone by experiment.").

<a id="theory-10.25.1-p19"></a>
The second is the zero of the phase. A decay time needs none, but a lag must be counted from the lamp’s own light. A constant error in that zero does not cancel between the two readings, because the cotangent is not a straight line.

<details class="theory-proof">
<summary>Show full derivation · Why the lag follows the decay time</summary>

<a id="theory-10.25.1-p9"></a>
Drive the energy balance with a lamp that varies as a sine wave at frequency $f$. Write the varying parts of $P$ and $U$ as complex amplitudes $P_1$ and $U_1$ times $e^{2\pi i f t}$, with $i=\sqrt{-1}$.

<a id="theory-10.25.1-eq4" tabindex="-1"></a>
[Equation 10.25.1.4](#theory-10.25.1-eq4) · A cavity delays a sine wave

$$
\begin{aligned}
2\pi i f\,U_1&=P_1-\frac{U_1}{\tau}
\quad\Rightarrow\quad
U_1=\frac{\tau P_1}{1+2\pi i f\tau},\\
\tan\theta&=2\pi f\tau .
\end{aligned}
$$

<a id="theory-10.25.1-p11"></a>
A real lamp switches on and off in a square wave, which is a sum of sine waves at $f$, $3f$, $5f$ and so on. The balance is linear, so each passes through on its own and the component at $f$ obeys [Equation 10.25.1.4](#theory-10.25.1-eq4) exactly. We checked this by sending a square wave through an exponential decay numerically. The angle must be that of the component at $f$ alone. An angle formed by counting light in four equal quarters of a cycle, as one patent describes [[4]](#patent "Kebabian & Freedman (2007) · columns 2 and 7 · Square-wave drive and four quarter-cycle counters."), also contains the higher sine waves. For example, start counting at lamp turn-on with equal on and off times. Estimate the cotangent by dividing the first two counts minus the last two by the middle two counts minus the first and last. Used in [Equation 10.25.1.3](#theory-10.25.1-eq3) without a correction, it would overstate the extinction of our air by about 43% in a full 26 cm cell at 17 kHz (239.5 instead of 167.9 Mm⁻¹). We do not know how commercial instruments convert their counts, so this is a warning for anyone who builds one and not a claim about a product.

</details>

### Work one reading

<a id="theory-10.25.1-p12"></a>
The program builds a cell from published values. It is 26 cm long [[5]](#petzold "Petzold et al. (2013) · p. 1142 · Cell length of the extinction monitor."), its mirrors return 0.9998 of the light, and its lamp is modulated at 17 kHz [[3]](#modini "Modini et al. (2021) · p. 822, §2.1 · Mirror reflectivity and modulation frequency."). The two sources describe related instruments, so read it as a typical cell and not as one product. Two short functions turn readings into extinction, one from a pair of decay times and one from a pair of lags. Each subtracts the filtered-air contribution and multiplies by the length ratio. The default `length_ratio=1.0` assumes a full cell. For an instrument with purge air, supply its calibrated ratio. The program first invents extinctions to make readings, with sample filling the whole cell, and then recovers them. Its last lines take a pair of times as you would measure them.

```python
import numpy as np

speed_of_light = 2.998e8  # m/s
cell_length = 0.26  # m
reflectivity = 0.9998  # share returned by each mirror
angular = 2 * np.pi * 17e3  # rad/s, lamp modulated at 17 kHz
air_loss = 13.1e-6  # m⁻¹, scattering by clean air at 530 nm

mirror_loss = (1 - reflectivity) / cell_length  # m⁻¹


def decay_time(particle_extinction):
    """Return the time for trapped light to fall to 1/e, in s."""
    total_loss = mirror_loss + air_loss + particle_extinction  # m⁻¹
    return 1 / (speed_of_light * total_loss)


def extinction_from_decay(time, clean_time, length_ratio=1.0):
    """Invert two decay times, with and without particles, in m⁻¹."""
    return length_ratio * (1 / time - 1 / clean_time) / speed_of_light


def extinction_from_lag(lag, clean_lag, length_ratio=1.0):
    """Invert two phase lags in radians, in m⁻¹."""
    change = 1 / np.tan(lag) - 1 / np.tan(clean_lag)
    return length_ratio * angular * change / speed_of_light


clean_time = decay_time(0.0)
clean_lag = np.arctan(angular * clean_time)
print(f"clean cell: {speed_of_light * clean_time / 1000:.2f} km of path")
print("extinction (Mm⁻¹) | decay (µs) | lag (deg) | from decay, from lag")
for extinction in (0.0, 16.8e-6, 167.9e-6, 1000e-6):
    time = decay_time(extinction)
    lag = np.arctan(angular * time)
    from_decay = extinction_from_decay(time, clean_time)
    from_lag = extinction_from_lag(lag, clean_lag)
    print(
        f"{extinction * 1e6:.1f} | {time * 1e6:.3f} | "
        f"{np.degrees(lag):.2f} | "
        f"{from_decay * 1e6:.1f}, {from_lag * 1e6:.1f}"
    )
print("one measured pair, 3.659 and 4.264 µs")
for ratio in (1.0, 1.3):
    result = extinction_from_decay(3.659e-6, 4.264e-6, ratio)
    print(f"length ratio {ratio}: {result * 1e6:.0f} Mm⁻¹")
```

```text
clean cell: 1.28 km of path
extinction (Mm⁻¹) | decay (µs) | lag (deg) | from decay, from lag
0.0 | 4.264 | 24.49 | 0.0, 0.0
16.8 | 4.174 | 24.03 | 16.8, 16.8
167.9 | 3.510 | 20.55 | 167.9, 167.9
1000.0 | 1.871 | 11.30 | 1000.0, 1000.0
one measured pair, 3.659 and 4.264 µs
length ratio 1.0: 129 Mm⁻¹
length ratio 1.3: 168 Mm⁻¹
```

<a id="theory-10.25.1-p13"></a>
Light in the clean cell travels 1.28 km, about five thousand crossings, before it falls to $1/e$. The soot’s absorption alone, 16.8 Mm⁻¹, shortens the decay from 4.264 to 4.174 µs, or 2%. Two percent of a few microseconds is easy to time, while four millionths of a brightness is not. The last two columns recover the extinction we put in. They must, because the program runs each equation forward and then backward. That checks the arithmetic, not the physics. The last lines show what the length ratio is worth. In a cell whose ratio is 1.3, the pair of times means 168 Mm⁻¹. Leave the ratio at 1 and you would report 129.

<a id="theory-10.25.1-p20"></a>
A change of 2% is too small to see in a plot, so [Figure 10.25.1.1](#theory-10.25.1-fig1) shows larger extinctions. In panel (a) they shorten the decay, and in panel (b) they shrink the lag.

<a id="theory-10.25.1-fig1"></a>
![Two plots of light leaving a 26 cm cell. In the upper plot the lamp stops at time zero and the light falls to 1/e in 4.26 microseconds in clean air, 3.51 with 167.9 inverse megametres of particles and 1.87 with 1000. In the lower plot the lamp switches at 17 kilohertz. The light climbs and falls behind it, most slowly in clean air. The lags are 24.5, 20.6 and 11.3 degrees.](../../images/cavity-extinction/decay.svg)

[Figure 10.25.1.1](#theory-10.25.1-fig1) · Calculated light leaving the 26 cm cell with sample along its full length. In (a) the lamp stops at time zero. In (b) it switches at 17 kHz, and curves show light leaving the cell relative to its steady maximum. The angles are the lags $\theta$ of the sine wave at that frequency. Particle extinctions of 0, 167.9 and 1000 Mm⁻¹ are compared. The largest is far above ordinary air and is included to make the change visible.

<a id="theory-10.25.1-p14"></a>
**Try this.** Predict what better mirrors do to the clean decay time and to the change caused by the soot’s absorption. Then set `reflectivity = 0.9999`. The path nearly doubles, to 2.51 km, and the same absorption now shortens the decay by 4% instead of 2%. The extinction it returns is unchanged. Better mirrors make the signal larger, not different.

### What can still go wrong in the cell?

<a id="theory-10.25.1-p15"></a>
Anything that changes between the two readings counts as particles. If both mirrors gather dirt and each returns one millionth less light, the monitor reports an extra 3.8 Mm⁻¹ in this 26 cm cell when the sample fills it. With a length ratio of 1.3, the same loss at both mirrors gives 5.0 Mm⁻¹. One dirty mirror adds half the corresponding amount. A wrong zero of the phase does not cancel either. One degree added to both lags lowers the extinction of our air by 8%. A gas that absorbs green light does no harm while it is present in both readings, because the filter removes particles and lets gases pass. A gas that changes in between does.

<a id="theory-10.25.1-p17"></a>
Large particles raise a different doubt. They throw much of their light almost straight ahead, and some of it can stay between the mirrors as if nothing had happened. The cell then reads low. We found no published size for this effect, so treat extinction by coarse dust or sea salt with extra care.

<a id="theory-10.25.1-p16"></a>
Noise is not the limit here. The handbook for one monitor states a detection limit of 0.25 Mm⁻¹ after a minute, three times the noise [[2]](#arm "Sedlacek (2016) · p. 5, §7.6 · Detection at a signal-to-noise ratio of 3 after 60 s."). Our 16.8 Mm⁻¹ of soot stands far above that. In clean air, with 1 Mm⁻¹ of absorption, noise and drift of the filtered-air reading would matter. For our sample the scale matters more. Published accuracies are about 5% for a phase-shift monitor [[6]](#perim "Perim de Faria et al. (2021) · p. 1642, Table 6 · Accuracies of extinction, scattering and albedo, credited to Onasch et al. (2015)."), and better than 2% for a ring-down cell [[7]](#davies19 "Davies et al. (2019) · p. 3423 · Accuracy of the ring-down extinction."). Neither source says how much of the spread its figure covers. The next subsection asks what an error of that size does to a difference.

<a id="theory-10.25.2"></a>
## 10.25.2 Extinction minus scattering and uncertainty

<a id="theory-10.25.2-p1"></a>
Now send the same air through a [nephelometer](nephelometers.md#theory-10.23-p1) as well. We write $\sigma_{\Delta}$ for the difference of the two *measured* coefficients, to keep it apart from the true absorption $\sigma_{\mathrm{ap}}$ that it estimates. From here on, symbols without the label “meas” are true values.

<a id="theory-10.25.2-eq1"></a>
[Equation 10.25.2.1](#theory-10.25.2-eq1)

$$
\sigma_{\Delta}=\sigma_{\mathrm{ep}}^{\mathrm{meas}}-\sigma_{\mathrm{sp}}^{\mathrm{meas}} .
$$

<a id="theory-10.25.2-p2"></a>
The two must describe the same air at the same wavelength, temperature, pressure and humidity. For our sample the difference is $167.9-151.1=16.8$ Mm⁻¹. Raise the scattering by one part in a hundred and the answer falls to 15.3, a change of nine parts in a hundred. The factor of nine is the ratio of scattering to absorption, $\omega/(1-\omega)$, where $\omega=\sigma_{\mathrm{sp}}/\sigma_{\mathrm{ep}}$ is the single-scattering albedo. It is 1 at an albedo of 0.50, 9 at 0.90 and 49 at 0.98. An error in extinction alone is multiplied by $1/(1-\omega)$, which is one more. Below an albedo of 0.50 the scattering multiplier is less than one. At 0.31, a 1% increase in scattering lowers inferred absorption by only 0.45%.

### How uncertain is the difference?

<a id="theory-10.25.2-p3"></a>
A *standard uncertainty* is one standard deviation. If errors are bell-shaped, about two in three are smaller than that. Let $u_{\mathrm{ep}}$ and $u_{\mathrm{sp}}$ be the relative standard uncertainties of extinction and scattering, and let $\rho$ be the correlation of their errors. It is 0 when the errors are unrelated and 1 when they always move together. The standard uncertainty of the difference $\sigma_{\Delta}$, divided by the true absorption $\sigma_{\mathrm{ap}}$, is

<a id="theory-10.25.2-eq2"></a>
[Equation 10.25.2.2](#theory-10.25.2-eq2)

$$
u_{\mathrm{ap}}=\frac{\sqrt{u_{\mathrm{ep}}^2+\omega^2u_{\mathrm{sp}}^2-2\rho\,\omega\,u_{\mathrm{ep}}u_{\mathrm{sp}}}}{1-\omega} .
$$

<a id="theory-10.25.2-p4"></a>
Try it for our air with $u_{\mathrm{ep}}=0.05$, $u_{\mathrm{sp}}=0.10$ and $\rho=0$. The 5% is the figure quoted above, and 10% is the upper value listed for a nephelometer and small particles [[6]](#perim "Perim de Faria et al. (2021) · p. 1642, Table 6 · Accuracy below 10% for a nephelometer and submicron particles."). We treat both as one standard uncertainty. The square root is $\sqrt{0.0025+0.0081}=0.103$. Dividing by $1-0.90$ gives 1.03, or 103%. The denominator does the damage. For our soot alone, with an albedo of 0.31, the same instruments give 9%.

<details class="theory-proof">
<summary>Show full derivation · How two errors combine in a difference</summary>

<a id="theory-10.25.2-p5"></a>
Let the measured values be $\sigma_{\mathrm{ep}}^{\mathrm{meas}}=\sigma_{\mathrm{ep}}(1+\delta_{\mathrm{ep}})$ and $\sigma_{\mathrm{sp}}^{\mathrm{meas}}=\sigma_{\mathrm{sp}}(1+\delta_{\mathrm{sp}})$. The relative errors $\delta_{\mathrm{ep}}$ and $\delta_{\mathrm{sp}}$ have zero mean, standard deviations $u_{\mathrm{ep}}$ and $u_{\mathrm{sp}}$, and correlation $\rho$. Subtract, divide by $\sigma_{\mathrm{ap}}=(1-\omega)\sigma_{\mathrm{ep}}$, then take the variance.

<a id="theory-10.25.2-eq3" tabindex="-1"></a>
[Equation 10.25.2.3](#theory-10.25.2-eq3) · Error and variance of the difference

$$
\begin{aligned}
\frac{\sigma_{\Delta}-\sigma_{\mathrm{ap}}}{\sigma_{\mathrm{ap}}}&=\frac{\delta_{\mathrm{ep}}-\omega\,\delta_{\mathrm{sp}}}{1-\omega},\\
u_{\mathrm{ap}}^2&=\frac{u_{\mathrm{ep}}^2+\omega^2u_{\mathrm{sp}}^2-2\rho\,\omega\,u_{\mathrm{ep}}u_{\mathrm{sp}}}{(1-\omega)^2} .
\end{aligned}
$$

<a id="theory-10.25.2-p6"></a>
The error is linear in $\delta_{\mathrm{ep}}$ and $\delta_{\mathrm{sp}}$, so the result is exact and not a small-error approximation. Perfect correlation ($\rho=1$) does not guarantee cancellation. It leaves $|u_{\mathrm{ep}}-\omega u_{\mathrm{sp}}|/(1-\omega)$, which is 40% in the example. At an albedo of 0.50 the same 5% and 10% errors cancel exactly because their *absolute* sizes match. That cancellation holds at just one albedo. Equal *fractional* errors instead pass through once at every albedo.

</details>

<a id="theory-10.25.2-p7"></a>
An uncertainty budget can include both random noise and uncertainty in the calibration. Averaging independent readings reduces the noise but leaves a fixed calibration error unchanged. An error that we do know has to be corrected before the formula is used. A common one is that a nephelometer misses light scattered nearly straight ahead or straight back, called *truncation*. In [Section 10.23](nephelometers.md#theory-10.23-p1) an ideal instrument needed a correction of 1.018 for these same bright particles, at the nearby wavelength of 550 nm. Leave that out and their scattering is 1.8% low. The missing light is then booked as absorption, about 15% too much for our dry air. Larger particles, including the same ones swollen with water, send more light forward, and the false absorption grows.

### What do the instruments share?

<a id="theory-10.25.2-p8"></a>
Extinction can set the scale for scattering, and that offers a way out. Pass particles that absorb nothing, small enough that truncation is minor, through both channels. Extinction and scattering must then be equal, so adjust the scattering scale until they are. One published design goes further and measures both in the same cell [[3]](#modini "Modini et al. (2021) · pp. 822–826, §§2.1–2.2 · One cell for both channels and scaling of scattering to extinction."). That adjustment already compensates for light missed from the calibration particles. Correct the sample only for the difference in angular response. For example, if the channel collects 98% of calibration scattering and 90% of sample scattering, multiply the calibrated sample reading by $0.98/0.90$, not $1/0.90$. An error in the common scale, such as a wrong $L/L_{\mathrm{sample}}$, now moves both channels by the same percentage. Mirror contamination and phase offsets need separate checks because they do not act as a shared multiplier. Call the relative uncertainty of the common scale $u_g$, and let $u_r$ be the uncertainty that remains in the ratio of the two channels.

<a id="theory-10.25.2-eq4"></a>
[Equation 10.25.2.4](#theory-10.25.2-eq4)

$$
u_{\mathrm{ap}}^2\approx u_g^2+\left(\frac{\omega}{1-\omega}\right)^2u_r^2 .
$$

<a id="theory-10.25.2-p9"></a>
This first-order estimate assumes that the scale and ratio errors are uncorrelated. The shared error passes through once and is not magnified. Only the ratio error is multiplied. With 5% in the scale and 2% in the ratio, our air gives $\sqrt{0.05^2+(9\times0.02)^2}=0.19$. Foster and colleagues used this same form with these values [[8]](#foster "Foster et al. (2019) · p. 3359, Eq. 4 · Absorption uncertainty from a 5% scale and a 2% ratio.").

<a id="theory-10.25.2-p22"></a>
Is 2% realistic? In a study of four such monitors, a single calibration fixed the ratio to 2% in three of them and 6% in the fourth [[3]](#modini "Modini et al. (2021) · p. 825, Table 1 · Precision and drift of the scattering calibration for four units."). Two of those three held it within 2.5% over time. In the third, the calibration constant fell by 16% in ten days and went on falling [[3]](#modini "Modini et al. (2021) · p. 833, §4 · Fall of the calibration constant from 0.63 to 0.53, then lower during the campaign."). So calibrate often, and check your own unit.

<a id="theory-10.25.2-p23"></a>
The ratio must also cover the truncation correction. The same study puts that in doubt by 4% for fine particles and 9% when coarse ones are present [[3]](#modini "Modini et al. (2021) · p. 825, Table 1, and pp. 838–839 · Uncertainty of the truncation correction."). Those figures are ranges over their model cases, and we treat each as one standard uncertainty. Unrelated errors combine as the square root of the sum of squares, so 2% and 4% make 4.5%. The absorption uncertainty at an albedo of 0.90 is then 41%. With coarse particles and 9% it would be 83%. The 19% case assumes exact truncation correction, 5% scale uncertainty and 2% ratio uncertainty. With the fourth monitor’s 6% ratio uncertainty, even exact truncation correction would leave 54%. The 103% estimate for separate instruments uses a submicron scattering specification, so it cannot serve as the coarse-particle baseline. These estimates exclude drift. If an additional 2.5% drift in the ratio is modeled as an independent standard uncertainty, the fine-particle result rises from 41% to 46%. A measured shift should instead be corrected.

<details class="theory-proof">
<summary>Show full derivation · A shared scale is not magnified</summary>

<a id="theory-10.25.2-p10"></a>
Let the shared scale be wrong by a relative error $g$, and the scattering channel by a further $r$. The measured values are $\sigma_{\mathrm{ep}}^{\mathrm{meas}}=\sigma_{\mathrm{ep}}(1+g)$ and $\sigma_{\mathrm{sp}}^{\mathrm{meas}}=\sigma_{\mathrm{sp}}(1+g)(1+r)$.

<a id="theory-10.25.2-eq5" tabindex="-1"></a>
[Equation 10.25.2.5](#theory-10.25.2-eq5) · The common factor leaves the difference

$$
\begin{aligned}
\sigma_{\Delta}&=(1+g)\left[\sigma_{\mathrm{ep}}-\sigma_{\mathrm{sp}}-r\,\sigma_{\mathrm{sp}}\right],\\
\frac{\sigma_{\Delta}-\sigma_{\mathrm{ap}}}{\sigma_{\mathrm{ap}}}&=g-\frac{\omega}{1-\omega}\,r-\frac{\omega}{1-\omega}\,g\,r .
\end{aligned}
$$

<a id="theory-10.25.2-p11"></a>
The last term is a product of two small errors and is dropped. If $g$ and $r$ are unrelated, their variances add and give [Equation 10.25.2.4](#theory-10.25.2-eq4). The measured albedo is $\omega^{\mathrm{meas}}=\omega(1+r)$, so the shared scale cancels. The relative uncertainty in albedo equals that in the ratio. It is 2% for calibration alone in this example and 4.5% when we include the independent 4% uncertainty in the fine-particle truncation correction. At an albedo of 0.90, the 2% calibration uncertainty alone contributes 18% to the relative uncertainty in absorption.

</details>

<a id="theory-10.25.2-p25"></a>
The second program applies both formulas at six albedos. The “shared” column assumes fine particles. To reproduce the coarse case, replace 0.04 with 0.09 in `unseen_light`. At an albedo of 0.90 the entry changes from 41% to 83%. It then draws many pairs of readings at random, to show what single readings look like when the error is large.

```python
import numpy as np

absorption = 16.79e-6  # m⁻¹, the soot of Section 10.24 at 530 nm


def absorption_error(albedo, extinction_error, scattering_error, correlation):
    """Return the relative standard uncertainty of the difference."""
    variance = (
        extinction_error**2
        + (albedo * scattering_error) ** 2
        - 2 * correlation * albedo * extinction_error * scattering_error
    )
    return np.sqrt(variance) / (1 - albedo)


def shared_scale_error(albedo, scale_error, ratio_error):
    """Return the same when both channels share one scale."""
    return np.hypot(scale_error, ratio_error * albedo / (1 - albedo))


unseen_light = np.hypot(0.02, 0.04)  # ratio and truncation doubt
print("uncertainty as a share of absorption")
print("albedo | separate | correlated | shared | shared, at best")
for albedo in (0.31, 0.50, 0.80, 0.90, 0.95, 0.98):
    separate = absorption_error(albedo, 0.05, 0.10, 0.0)
    correlated = absorption_error(albedo, 0.05, 0.10, 0.5)
    best = shared_scale_error(albedo, 0.05, 0.02)
    doubt = shared_scale_error(albedo, 0.05, unseen_light)
    print(
        f"{albedo:.2f} | {separate:.0%} | {correlated:.0%} | "
        f"{doubt:.0%} | {best:.0%}"
    )

random = np.random.default_rng(1025)
albedo = 0.95
true_extinction = absorption / (1 - albedo)
extinction = true_extinction * random.normal(1, 0.05, 400_000)
scattering = albedo * true_extinction * random.normal(1, 0.10, 400_000)
difference = extinction - scattering
print(f"albedo 0.95, separate: spread {difference.std() / absorption:.0%}")
print(f"below zero: {(difference < 0).mean():.0%}")
print(
    f"mean of all {difference.mean() * 1e6:.1f}, "
    f"of positives only {difference[difference > 0].mean() * 1e6:.1f} Mm⁻¹"
)
```

```text
uncertainty as a share of absorption
albedo | separate | correlated | shared | shared, at best
0.31 | 9% | 6% | 5% | 5%
0.50 | 14% | 10% | 7% | 5%
0.80 | 47% | 35% | 19% | 9%
0.90 | 103% | 78% | 41% | 19%
0.95 | 215% | 165% | 85% | 38%
0.98 | 550% | 424% | 219% | 98%
albedo 0.95, separate: spread 215%
below zero: 32%
mean of all 16.7, of positives only 35.8 Mm⁻¹
```

<a id="theory-10.25.2-p12"></a>
Read the table by columns, or follow the curves in [Figure 10.25.2.1](#theory-10.25.2-fig1), and ask where each passes 50%. Separate instruments do so at an albedo of 0.81. A shared scale holds out to 0.92 with the 4% doubt in truncation, and to 0.96 without it. Half correlation helps little. Even full correlation would leave 40% at an albedo of 0.90, because 5% and 10% are unequal. A shared scale removes the amplification of the common error, but the remaining ratio uncertainty can still be large. Here the fine-particle case gives 41%, close to the 40% for perfect correlation. We found no measured correlation for a real pair of instruments, so treat 0.5 as an illustration.

<a id="theory-10.25.2-p13"></a>
The last lines of the output show a quieter trap. Here the program draws fresh errors for every reading, as if all of the 5% and 10% were noise. At an albedo of 0.95 one reading in three is then negative. Those readings look absurd and invite deletion. Delete them and the mean of the rest is 35.8 Mm⁻¹, twice the truth. Keep them and the mean is right.

<a id="theory-10.25.2-p24"></a>
Now suppose the 5% and 10% are errors of scale instead, which stay fixed. The same one in three then means something else. One *pair of instruments* in three is negative on nearly every reading, and a thousand readings do not help. Only a calibration can. So average the negatives in, and if the average itself is negative, suspect the scale, the truncation correction or the humidity.

<a id="theory-10.25.2-fig1"></a>
![A plot of the uncertainty of absorption rising with single-scattering albedo on a logarithmic scale. With separate scales it passes 100% near an albedo of 0.90. With half-correlated errors it runs a little lower. With one shared scale and fine particles it is 41% at 0.90 when truncation is in doubt by 4%, and 19% at best.](../../images/cavity-extinction/difference.svg)

[Figure 10.25.2.1](#theory-10.25.2-fig1) · Calculated relative standard uncertainty of absorption by difference against single-scattering albedo, on a logarithmic scale, from [Equations 10.25.2.2](#theory-10.25.2-eq2) and [10.25.2.4](#theory-10.25.2-eq4). The horizontal labels give albedo, spaced logarithmically in $\omega/(1-\omega)$. Separate scales have 5% uncertainty in extinction and 10% in scattering, with correlation 0 (dashed) or 0.5 (dotted). The shared scale has 5% uncertainty and the ratio calibration has 2%. The dash-dotted curve includes 4% uncertainty in the fine-particle truncation correction. The solid curve assumes exact correction.

### Is it still the same air?

<a id="theory-10.25.2-p14"></a>
No calibration helps if the two instruments hold different particles. That is a danger for separate cells. One cell that serves both channels, as in the design above, gives both the same particles. Water is the usual cause. The bright particles take up water and scatter more as the relative humidity rises, as [Section 10.23](nephelometers.md#theory-10.23-p1) shows. One extinction monitor runs about 5 °C above its surroundings [[2]](#arm "Sedlacek (2016) · p. 5, §7.2 · Cell temperature above ambient, printed as ~5º."). Warmer air at the same vapor content has a lower relative humidity, so its particles are drier and smaller than those in a cooler nephelometer beside it.

<a id="theory-10.25.2-p15"></a>
The third program gives the bright particles the growth used in Section 10.23, with a hygroscopicity of 0.53. That number, often written κ, says how much water a particle takes up for its dry volume. We assume the bright particles retain liquid water and remain in equilibrium as humidity changes. The nephelometer sits at 20 °C and 40% relative humidity, where water has already raised the scattering from 151 to 183 Mm⁻¹. The extinction cell gets the same air, a few degrees warmer. The program keeps the soot dry and reports both coefficients at one temperature and pressure, so only water uptake differs. Here “false absorption” means inferred minus true absorption. A negative value means the subtraction misses some absorption. Particula supplies the vapor pressure, the growth and the scattering. Run it after the second program, in the same session.

```python
from particula import gas, optics
from particula.optics.humidity import hydrate_index, subsaturated_growth


def bright_scattering(relative_humidity):
    """Return scattering per 1000 bright particles per cm³, in m⁻¹."""
    deviations = np.linspace(-5, 5, 401)
    dry_radius = 0.10e-6 * np.exp(deviations * np.log(1.6))
    share = np.exp(-(deviations**2) / 2)
    number = 1000e6 * share / share.sum()  # m⁻³
    # Humidity is a fraction. A Kelvin length of 0 drops curvature.
    wet_radius, water_to_dry = subsaturated_growth(
        dry_radius, relative_humidity, kappa=0.53, kelvin_length=0.0
    )
    index = hydrate_index(1.53, 1.333, water_to_dry)
    efficiencies = optics.get_mie_efficiencies(wet_radius, 530e-9, index)
    areas = optics.get_cross_sections(efficiencies, wet_radius)
    return optics.get_population_optics(
        areas, efficiencies.asymmetry, number
    ).scattering


soot_scattering = 7.44e-6  # m⁻¹, taken as dry
dry_total = 9 * absorption  # scattering at a dry albedo of 0.90
number_factor = (dry_total - soot_scattering) / bright_scattering(0.0)
saturation = gas.get_buck_vapor_pressure  # Pa, over liquid water
room, room_humidity = 293.15, 0.40  # K and fraction, in the nephelometer
in_nephelometer = number_factor * bright_scattering(room_humidity)
print("cell warmer by | its RH | false absorption (Mm⁻¹) | share of true")
for warmer in (0.0, 1.0, 2.0, 5.0):  # K
    humidity = room_humidity * saturation(room) / saturation(room + warmer)
    false = number_factor * bright_scattering(humidity) - in_nephelometer
    print(
        f"{warmer:.0f} °C | {humidity:.1%} | {false * 1e6:.1f} | "
        f"{false / absorption:.0%}"
    )
```

```text
cell warmer by | its RH | false absorption (Mm⁻¹) | share of true
0 °C | 40.0% | 0.0 | 0%
1 °C | 37.6% | -3.2 | -19%
2 °C | 35.4% | -5.9 | -35%
5 °C | 29.5% | -12.2 | -72%
```

<a id="theory-10.25.2-p16"></a>
One degree of warming takes the extinction cell from 40% to 37.6% humidity and hides 19% of the absorption. At 5 °C the scattering difference alone takes 12.2 Mm⁻¹ from the true 16.8 Mm⁻¹, leaving about 4.6 Mm⁻¹ even with perfect instruments. In damper air it would hide more. Reversing which cell is warmer reverses the bias if the particles take up water reversibly. Particles that never take up water, or that have dried to solid salt, avoid this error. Dry both streams and check the residual while varying only the extinction cell temperature and then restoring it. The acceptable humidity depends on the particles and the error you can tolerate. [Figure 10.25.2.2](#theory-10.25.2-fig2) shows the loss growing with each degree.

<a id="theory-10.25.2-fig2"></a>
![A plot of false absorption against how much warmer the extinction cell is than a nephelometer at 20 °C and 40% relative humidity. Each degree that the cell is warmer hides more absorption, 19% at 1 °C and 72% at 5 °C.](../../images/cavity-extinction/warming.svg)

[Figure 10.25.2.2](#theory-10.25.2-fig2) · Calculated false absorption, as a percentage of the true value, when the extinction cell is warmer than a nephelometer at 20 °C and 40% relative humidity. The bright particles grow with a hygroscopicity of 0.53, the soot stays dry, and the dry albedo is 0.90.

### Does the budget close?

<a id="theory-10.25.2-p17"></a>
An optical *budget* is a sum, absorption plus scattering equals extinction. *Closure* means that absorption and scattering, each measured on its own, add up to the measured extinction within their combined uncertainty. For a test of the absolute scale, check how each instrument was calibrated. A photoacoustic cell, which hears the heat from absorbed light, can have its scale set in several ways. If extinction minus scattering set its scale, agreement on the calibration sample cannot independently verify that scale. A later comparison on larger particles can still reveal a change in the light missed by the nephelometer. The Bond correction for filters in [Section 10.24](filter-absorption.md#theory-10.24.1-eq7) was itself fitted to an extinction cell minus a nephelometer [[9]](#bond "Bond, Anderson & Campbell (1999) · pp. 592–593, Table 3 · Reference absorption from extinction minus scattering."). A filter corrected with it cannot prove that the subtraction is right.

<a id="theory-10.25.2-p18"></a>
Better evidence comes from an absorption measured another way. Carrico and colleagues compared extinction minus scattering with a photoacoustic instrument on dry nigrosin, a black dye, below 40% relative humidity. The paper calls that instrument independent but does not say how its scale was set. The authors corrected truncation with a salt that does not absorb, and shifted the photoacoustic result from 405 to 450 nm with an assumed color dependence. The two agreed within 5% for particles up to 350 nm across, and the difference method read about 10% higher at 400 nm [[10]](#carrico "Carrico et al. (2021) · PDF p. 13 · Ratio of difference to photoacoustic absorption by particle size."). That is a dark, dry aerosol from a laboratory. In field air with coarse particles, Modini and colleagues found that one plausible choice of truncation correction made 17% of the hourly absorptions negative [[3]](#modini "Modini et al. (2021) · p. 840, Fig. 8e · Negative hourly absorptions for one setting of the truncation correction.").

<a id="theory-10.25.2-p19"></a>
Before you test your own instruments, convert every coefficient to one temperature and pressure. As a separate check on air density, suppose only the extinction cell warms from 20 °C to 25 °C while the nephelometer stays at 20 °C. At equal pressure, even dry air in the warmer cell is less dense. Without the volume correction, extinction reads 1.7% low and our inferred absorption at an albedo of 0.90 reads 17% low. After converting to a common volume basis, test the instruments in this order.

1. Send small, dry particles that do not absorb through both channels, on another day or at another concentration than the calibration used. Check the difference in Mm⁻¹ because a percentage of zero absorption is undefined. If both coefficients are 100 Mm⁻¹ and the only uncertainty is 2% in their ratio, the standard uncertainty of the difference is 2 Mm⁻¹.
2. Repeat with larger ones. A difference that appears only now points to light sent nearly straight ahead, missed by the nephelometer or kept by the cavity.
3. Repeat with particles that take up water, at a second humidity. A difference that appears only now points to unlike cells, or to truncation that grew with the particles.
4. Then send absorbing particles, and compare with a photoacoustic cell calibrated with a gas, at the same wavelength.

<a id="theory-10.25.2-p20"></a>
**Try this.** Before measuring, compare your target with the shared scale uncertainty. Even a perfect ratio cannot beat that floor. Your air has an albedo of 0.95 and you need absorption to 30%. Solve [Equation 10.25.2.4](#theory-10.25.2-eq4) for the ratio error you can afford, $u_r=\sqrt{u_{\mathrm{ap}}^2-u_g^2}\,(1-\omega)/\omega$. With 5% in the scale it is $\sqrt{0.30^2-0.05^2}\times0.05/0.95\approx1.557\%$. Use 1.55% as a conservative cutoff for the combined ratio uncertainty, including calibration, truncation and any uncorrected drift. Check sample conditions separately. Our 2% calibration uncertainty alone exceeds the limit, even with perfect truncation correction. For this target, measure absorption directly.

### So can a small difference be trusted?

> For a single exponential decay, timing trapped light and measuring the phase lag at the drive frequency give the same extinction. Subtracting scattering then multiplies the errors that the two instruments do not share, 9 to 10 times at an albedo of 0.90 and about 50 times at 0.98. At 0.90, our separate instruments measuring submicron particles leave an uncertainty as large as the absorption. With one shared scale, our example gives 41% for fine particles and 83% when coarse particles are present. With 5% scale uncertainty, 2% ratio calibration uncertainty and no drift, correcting truncation exactly would bring both down to 19%.
>
> For dark particles, separate instruments can suffice if the signal is strong enough and the uncertainty meets your target. For bright ones, put both channels on one scale, correct truncation, match wavelength, humidity, temperature and pressure, and average the negative values in. If the ratio error you can achieve is still too large, measure absorption directly.

<a id="theory-10.25.2-p21"></a>
Three routes to absorption now stand side by side in this chapter. A filter collects particles and must be corrected for its own fibers. A photoacoustic cell hears heat and must be protected from gases and water. A difference inherits the scale, the angles and the humidity of two instruments. Their weaknesses differ, and that is their value. Independent calibrations let us test the scale itself. When two methods share a calibration, ask instead how well their agreement carries over to new particles. The cavity samples the air in its cell. When we [look toward the Sun](sun-photometers.md#theory-10.26.1-p4), how does extinction along the whole path enter the reading? Return to the [Part II reading routes](../parts/part-ii/index.md) or the [Part II index](../parts/part-ii/subject-index.md).

## Sources

<a id="davies18"></a>
[1] N. W. Davies and coauthors (2018). On the accuracy of aerosol photoacoustic spectrometer calibrations using absorption by ozone. *Atmospheric Measurement Techniques* 11, 2313–2324. [doi:10.5194/amt-11-2313-2018](https://doi.org/10.5194/amt-11-2313-2018). P. 2316, Eq. 1 and text. Return to [the ring-down equation](#theory-10.25.1-p3) or [the length ratio](#theory-10.25.1-p18).

<a id="arm"></a>
[2] A. J. Sedlacek (2016). *Cavity Attenuated Phase Shift Extinction (CAPS PMex) Monitor Instrument Handbook*. DOE/SC-ARM-TR-155. [Copy at OSTI](https://www.osti.gov/servlets/purl/1251390). Pp. 5–8, §§7 and 9. Return to [the phase-shift equation](#theory-10.25.1-p7), [the detection limit and accuracies](#theory-10.25.1-p16) or [the warmer cell](#theory-10.25.2-p14).

<a id="modini"></a>
[3] R. L. Modini and coauthors (2021). Detailed characterization of the CAPS single-scattering albedo monitor (CAPS PMssa) as a field-deployable instrument for measuring aerosol light absorption with the extinction-minus-scattering method. *Atmospheric Measurement Techniques* 14, 819–851. [doi:10.5194/amt-14-819-2021](https://doi.org/10.5194/amt-14-819-2021). Pp. 822–826, 833 and 838–840, Table 1, Fig. 8. Return to [the length ratio](#theory-10.25.1-p18), [the worked cell](#theory-10.25.1-p12), [the shared cell](#theory-10.25.2-p8), [the precision and drift of the ratio](#theory-10.25.2-p22), [the truncation correction](#theory-10.25.2-p23) or [the independent comparison](#theory-10.25.2-p18).

<a id="patent"></a>
[4] P. L. Kebabian and A. Freedman (2007). System and method for trace species detection using cavity attenuated phase shift spectroscopy with an incoherent light source. US Patent 7,301,639. Columns 2 and 7. Return to [the quarter-cycle counters](#theory-10.25.1-p11).

<a id="petzold"></a>
[5] A. Petzold, T. Onasch, P. Kebabian and A. Freedman (2013). Intercomparison of a Cavity Attenuated Phase Shift-based extinction monitor (CAPS PMex) with an integrating nephelometer and a filter-based absorption monitor. *Atmospheric Measurement Techniques* 6, 1141–1151. [doi:10.5194/amt-6-1141-2013](https://doi.org/10.5194/amt-6-1141-2013). P. 1142. Return to [the worked cell](#theory-10.25.1-p12).

<a id="perim"></a>
[6] J. Perim de Faria and coauthors (2021). Laboratory validation of a compact single-scattering albedo (SSA) monitor. *Atmospheric Measurement Techniques* 14, 1635–1653. [doi:10.5194/amt-14-1635-2021](https://doi.org/10.5194/amt-14-1635-2021). P. 1642, Table 6. The nephelometer row cites Anderson et al. (1996) and Massoli et al. (2010). The CAPS row credits T. B. Onasch and coauthors (2015), [doi:10.1080/02786826.2015.1022248](https://doi.org/10.1080/02786826.2015.1022248), of which we have read only the abstract. Return to [the detection limit and accuracies](#theory-10.25.1-p16) or [the assumed accuracies](#theory-10.25.2-p4).

<a id="davies19"></a>
[7] N. W. Davies and coauthors (2019). Evaluating biases in filter-based aerosol absorption measurements using photoacoustic spectroscopy. *Atmospheric Measurement Techniques* 12, 3417–3434. [doi:10.5194/amt-12-3417-2019](https://doi.org/10.5194/amt-12-3417-2019). P. 3423. Return to [the detection limit and accuracies](#theory-10.25.1-p16).

<a id="foster"></a>
[8] K. Foster, R. Pokhrel, M. Burkhart and S. Murphy (2019). A novel approach to calibrating a photoacoustic absorption spectrometer using polydisperse absorbing aerosol. *Atmospheric Measurement Techniques* 12, 3351–3363. [doi:10.5194/amt-12-3351-2019](https://doi.org/10.5194/amt-12-3351-2019). P. 3359, Eq. 4. Return to [the shared scale and its ratio](#theory-10.25.2-p9).

<a id="bond"></a>
[9] T. C. Bond, T. L. Anderson and D. Campbell (1999). Calibration and intercomparison of filter-based measurements of visible light absorption by aerosols. *Aerosol Science and Technology* 30, 582–600. [doi:10.1080/027868299304435](https://doi.org/10.1080/027868299304435). Pp. 592–593, Table 3. Return to [the filter calibration](#theory-10.25.2-p17).

<a id="carrico"></a>
[10] C. M. Carrico and coauthors (2021). Humidified single-scattering albedometer (H-CAPS-PMSSA): design, data analysis, and validation. *Aerosol Science and Technology* 55, 749–768. [doi:10.1080/02786826.2021.1895430](https://doi.org/10.1080/02786826.2021.1895430). [Copy at OSTI](https://www.osti.gov/servlets/purl/1772827), PDF p. 13. Return to [the independent comparison](#theory-10.25.2-p18).

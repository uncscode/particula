---
theorySection: true
theorySymbols:
  w: local-vertical-wind@theory-10.34.1-p1
  c: local-particle-concentration@theory-10.34.1-p1
  z: local-height@theory-10.34.1-p1
  m: local-measuring-height-mark@theory-10.34.1-p1
  σ: local-standard-deviation@theory-10.34.1-p1
  F: local-turbulent-particle-flux@theory-10.34.1-p2
  v: local-deposition-velocity@theory-10.34.1-p4
  r: local-correlation@theory-10.34.1-p5
  t: local-time@theory-10.34.1-p9
  s: local-applied-shift@theory-10.34.1-p10
  R: local-cross-covariance@theory-10.34.1-p10
  τ: local-response-time@theory-10.34.1-p12
  M: local-recorded-covariance@theory-10.34.1-p15
  x: local-residual-shift@theory-10.34.1-p15
  y: local-extra-delay@theory-10.34.1-p15
  f: local-frequency@theory-10.34.1-p20
  π: local-circle-constant@theory-10.34.1-p20
  N: local-total-counts@theory-10.34.1-p26
  Q: local-sample-flow@theory-10.34.1-p26
  δ: local-standard-error@theory-10.34.1-p26
  ε: local-counting-noise@theory-10.34.1-p29
  C: local-product-autocovariance@theory-10.34.1-p31
  S: local-net-source@theory-10.34.2-p2
  P: local-volume-source@theory-10.34.2-p5
  A: local-plume-amplitude@theory-10.34.2-p17
description: Turn fast wind and particle records from a tower into a flux, correct what the counter loses, and find what else you need before calling it deposition.
---

# 10.34 Turbulent fluxes and deposition measurements

<a id="theory-10.34"></a>
<a id="theory-10.34-fig1"></a>
![A tower above a forest carries a wind sensor and a particle inlet at 30 m. Descending air on the left holds more particles than rising air on the right, so particles move down on balance. A line at the top says that the mean number alone can’t tell up from down. A ledger at the bottom adds the flux at the sensor, counted positive upward, to the storage below it to give the net source or sink below.](../../images/turbulent-fluxes/toc.svg)

<a id="theory-10.34-p1"></a>
A particle counter on a tower above a forest reads 5000 cm⁻³, averaged over half an hour. Are the trees collecting particles or giving them off? Can a concentration record establish a surface flux? Not alone. The same mean fits a downward flux, an upward flux or none. You need the concentration and the vertical wind at the same place, both recorded fast enough to follow the eddies, the swirls of air that carry particles up and down. Together the two fast records give the flux through the height of the sensor. In our synthetic case that is 10 million particles per square meter per second, downward. We write it as −10 cm⁻³ m s⁻¹, because one such unit is a million particles per square meter per second and we count upward as positive. To get from there to the surface you must correct for the counter’s delay and slow response, average down the random errors, and add the change in the number of particles stored in the air below. If the concentration there rises by 10% per hour, some of the particles stay in the air, and the net removal below the sensor is 42% smaller than the flux. If it falls by 10% per hour, the removal is 42% larger. This holds if the turbulence is steady, the site is uniform and particles do not settle noticeably under gravity. Even then you have a net value for everything below the sensor. It is emission minus deposition, plus whatever forms, grows or is lost in the air.

## Knowledge graph

<a id="theory-10.34-fig2"></a>
<img src="../../images/turbulent-fluxes/graph.svg" width="400" alt="Concept map with two regions. In the upper region, flux at the sensor, a fast wind record multiplies a fast number record to give the covariance flux, positive upward. The number record first passes through sampling. The flux kept is 0.82 with a fast counter whose delay is not removed, 0.91 with a slow counter shifted by t_lag, and 0.94 with a slow counter at the peak. Random error makes the flux of one half-hour uncertain. With a fast counter it is 2 percent from counts and 38 percent from having few eddies. The counting error is worse for one size bin. Dividing by the mean number gives a deposition velocity of 2 millimeters per second at 30 meters. The flux passes a condition, turbulence steady and site uniform, into the lower region, below the sensor. There the flux of minus 10 plus storage of 4.2 gives a net source of minus 5.8 when the mean number rises 10 percent per hour. The net source is surface emission minus deposition, plus sources and sinks in the air below, so one net value has several unknowns. The deposition velocity measures deposition only if the other terms are small. Other methods measure other quantities. In the dust gradient method settling and deposition must be accounted for, and fog covariance is a net flux, with the gross flux 1.7 times the net at one site." />

<a id="theory-10.34-p2"></a>
Start at the top with the two fast records, wind and number. Their fluctuations, multiplied and averaged, give the covariance flux, the first of the two heavy boxes. The number record passes through the sampling system on the way. Two times describe that system. The line delay $t_{\mathrm{lag}}$ is the time the air spends in the tube, and the response time $\tau$ says how slowly the counter follows a change. The bars show the part of the flux that survives. The first bar is low only because the delay was left in. With its delay removed, the fast counter would keep everything. “At the peak” means at the time shift that makes the covariance largest in size, whatever its sign. The dashed arrow from random error is a warning. In one half-hour the counts matter little and the small number of eddies matters a lot. The 2% and 38% are for a fast counter. They are typical errors, one standard error each.

<a id="theory-10.34-p3"></a>
Now go down the long arrow into the lower region. It passes a condition. The turbulence must be steady and the site uniform. Steady turbulence does not mean a constant mean. The mean number may drift slowly, and that drift is what storage counts. The flux at 30 m is one part of the second heavy box, the net source or sink below, and storage is the other. Deposition, emission and what happens in the air all feed that box, so one net value cannot tell you any of them alone. The dashed line on the left is the shortcut from a deposition velocity to deposition, and its label says when you may take it. The last box lists methods that measure something else. We build the upper region first.

<a id="theory-10.34.1"></a>
## 10.34.1 Eddy covariance and spectral losses

<a id="theory-10.34.1-p1"></a>
Our tower is a synthetic teaching case. It stands above a forest, with a sonic anemometer, which times sound pulses to find the wind, and the inlet of a particle counter, both at $z_m=30$ m above the ground. The subscript marks the measuring height. The trees are 20 m tall. Let $w$ be the vertical wind, positive upward. (In [Section 10.33](mobile-profiles.md#theory-10.33.1-p1) $w$ was the vertical speed of the aircraft. Here it belongs to the air.) Let $c$ be the number of particles per cubic centimeter of air. An overbar marks the average over half an hour and a prime the departure from it, a split called Reynolds averaging. We choose a mean wind of 3 m s⁻¹ along the ground and a mean concentration $\overline{c}=5000$ cm⁻³. The standard deviations are $\sigma_w=0.5$ m s⁻¹ and $\sigma_c=100$ cm⁻³, 2% of the mean. Readings come ten times a second. We ignore changes in air density. On a real tower, heat and water vapor fluxes change it, and that needs a correction of its own.

### Particles move although the air does not

<a id="theory-10.34.1-p2"></a>
We turn the axes of the wind record so that over the half-hour as much air goes up as comes down, $\overline{w}=0$. This step matters. A leftover mean of only 2 mm s⁻¹, too small to notice on the anemometer, times the concentration of 5000 cm⁻³ would give 10 cm⁻³ m s⁻¹, as much as the whole flux we are looking for. With the mean removed, only the eddies count. If the descending air holds more particles than the rising air, particles still move down. The flux $F$ is the average product of the two departures, their covariance. [Section 7.2](../dynamics/boundary-layer.md#theory-7.2.2-eq1) used the same idea for heat. **We count $F$ as positive upward throughout.** A negative $F$ carries particles toward the ground. The [crop canopy budget](../agriculture/canopy-exchange.md#theory-17.1.1-p9) takes downward transfer as positive and tracks mass per ground area.

<a id="theory-10.34.1-eq1"></a>
[Equation 10.34.1.1](#theory-10.34.1-eq1)

$$
F=\overline{w'c'}.
$$

<a id="theory-10.34.1-p3"></a>
The method is called eddy covariance, and it measures the local flux at the measuring point [[1]](#sp "Seinfeld & Pandis (2016) · p. 850, §19.6.1.4 · Eddy covariance as a direct measure of the local flux at the measurement point."). The mean $\overline{c}$ does not appear in the equation. Reverse the sign of every $c'$ and $F$ reverses too, while $\overline{c}$ and $\sigma_c$ stay as they were. Two half-hours with the same mean, and even the same scatter, can therefore have opposite fluxes. No processing of $c$ alone can tell them apart.

<a id="theory-10.34.1-p4"></a>
Divide the flux by the mean concentration to get a speed. Here the deposition velocity $v_d$ describes eddy transport alone. It is positive when eddies carry particles down [[1]](#sp "Seinfeld & Pandis (2016) · pp. 829–830, Eq. 19.1 · Deposition velocity at a stated reference height, with downward flux negative."),

<a id="theory-10.34.1-eq2"></a>
[Equation 10.34.1.2](#theory-10.34.1-eq2)

$$
v_d=-\frac{F}{\overline{c}} .
$$

<a id="theory-10.34.1-p5"></a>
We set $v_d=2$ mm s⁻¹. Then $F=-0.002\times5000=-10$ cm⁻³ m s⁻¹. One of these units is 10⁶ particles per square meter per second, so the flux is −1.0 × 10⁷ m⁻² s⁻¹, the 10 million of the opening. The correlation between wind and concentration is $r=F/(\sigma_w\sigma_c)=-10/(0.5\times100)=-0.20$. It depends on the scatter we assumed. With $\sigma_c=200$ cm⁻³ the same flux needs only −0.10.

<a id="theory-10.34.1-p6"></a>
Signs differ between books and papers, so check them before you compare. One textbook defines $v_d$ as we do but, in its passage on eddy covariance, writes the flux as the negative of the covariance, positive downward [[1]](#sp "Seinfeld & Pandis (2016) · p. 850, §19.6.1.4 · Covariance flux written with a minus sign, against Eq. 19.1 on p. 829."). A study above the forest at Borden, Ontario, which we use below, reports an *exchange velocity*, $F/\overline{c}$, positive upward. That is $-v_d$ [[2]](#gordon "Gordon et al. (2011) · p. 6775 · Exchange velocity equals flux over mean concentration and is the negative of deposition velocity.").

<details class="theory-proof">
<summary>Show full derivation · Mean transport and eddy transport</summary>

<a id="theory-10.34.1-p7"></a>
Write $w=\overline{w}+w'$ and $c=\overline{c}+c'$ for a half-hour of steady turbulence. The average of a departure is zero, so the two mixed terms vanish.

<a id="theory-10.34.1-eq3" tabindex="-1"></a>
[Equation 10.34.1.3](#theory-10.34.1-eq3) · Split the average product

$$
\begin{aligned}
\overline{wc}&=\overline{w}\,\overline{c}+\overline{w}\,\overline{c'}+\overline{c}\,\overline{w'}+\overline{w'c'}\\
&=\overline{w}\,\overline{c}+\overline{w'c'}.
\end{aligned}
$$

<a id="theory-10.34.1-p8"></a>
Rotate the wind axes so that $\overline{w}=0$, and only the covariance is left. The covariance is the turbulent flux only. It leaves out gravitational settling, which carries particles down through the air. For the total downward mass flux, reverse the turbulent mass flux and add settling once, as in the [canopy budget](../agriculture/canopy-exchange.md#theory-17.1.1-p9). Neither term alone measures [gross surface uptake](../clouds/dry-deposition.md#theory-6.5.1-p3).

</details>

<a id="theory-10.34.1-p35"></a>
Could gravity alone supply 2 mm s⁻¹? Ask Particula for the settling speed of a particle 0.1 µm across.

```python
import particula as par

settling_speed = par.particles.get_particle_settling_velocity_via_system_state(
    particle_radius=0.05e-6,  # m, half of the 0.1 µm diameter
    particle_density=1500.0,  # kg/m³
    temperature=298.15,  # K
    pressure=101325.0,  # Pa
)
print(f"settling speed {settling_speed * 1e3:.4f} mm/s, deposition 2 mm/s")
```

```text
settling speed 0.0013 mm/s, deposition 2 mm/s
```

<a id="theory-10.34.1-p36"></a>
Gravity is about 1550 times too slow. At this density a particle would have to be 6.6 µm across to settle at 2 mm s⁻¹. For fine particles, then, a deposition velocity is not a falling speed. Eddies bring the particles down to the canopy, the layer of crowns and leaves, and other processes, such as diffusion through the thin layer of air next to a leaf, complete the trip. Those last steps belong to dry deposition and surface resistance ([Section 6.5](../clouds/dry-deposition.md#theory-6.5.2)). Since eddies carry this flux, the instruments must follow them.

### The wind arrives first

<a id="theory-10.34.1-p9"></a>
The anemometer reads the wind at once. The particles must first travel down a tube. As in [Section 10.33](mobile-profiles.md#theory-10.33.1-eq5), let $t_{\mathrm{lag}}$ be this line delay, here 2 s. By then the eddy may have moved on, and you pair the wind of one eddy with the particles of another. How much flux that costs depends on how long an eddy lasts at the tower. We call this the eddy time scale $t_e$.

<a id="theory-10.34.1-p48"></a>
For air that is not cooled from below, we use one rule. **In neutral or unstable air, the eddy time is about 1.9 times the height divided by the wind speed.** Over grass the height counts from the ground. Over a forest it counts from a level inside the canopy, which as a rule of thumb lies at about three quarters of the height of the trees. At one pine forest of 19 m it was put at 14 m [[3]](#peltola "Peltola et al. (2021) · p. 5074 · Tree height 19 m and zero-plane displacement height 14 m at Hyytiälä."). The factor comes from flat land. Sort the flux by how often the eddies that carry it pass the sensor, and the eddies around one frequency carry the most. In neutral or unstable air over flat land, that frequency is about 0.085 times wind speed over height [[4]](#massman "Massman (2000) · p. 189, Eq. 7 · Peak position 0.085 for neutral and unstable air, after Horst."). We call the number 0.085 the frequency factor. In the model below, the same frequency is $1/(2\pi t_e)$ ([Equation 10.34.1.11](#theory-10.34.1-eq11)), so the 1.9 of the rule is $1/(2\pi\times0.085)=1.87$. Three quarters of our 20 m trees is 15 m. That leaves 15 m of height, and $1.87\times15/3=9.4$ s. We round it to $t_e=10$ s. It is an order of magnitude, and we test 5 and 20 s below. One limit remains. Our sensor is only 1.5 tree heights above the ground, and so close above a canopy flat-land scaling is uncertain, even with the reduced height.

<a id="theory-10.34.1-p53"></a>
**Do not use this rule in stable air**, which is cooled from below, as on most clear nights. The eddies there are smaller and pass several times faster. The same source gives another frequency factor for that case, $n=2.0-1.915/(1+0.5\,z/L)$ [[4]](#massman "Massman (2000) · p. 189, Eq. 7 · For z/L > 0 the exponent is 1 and the peak position is 2.0 − 1.915/(1 + 0.5 z/L), after Horst."). Here $z/L$ is the height, over a forest counted from the level inside the canopy, divided by the [Obukhov length](../dynamics/boundary-layer.md#theory-7.2.2-p16) $L$. It is positive when the surface cools the air, and it grows as the air becomes more stable. With a wind speed $u$, the eddy time is $t_e=z/(2\pi nu)$. Take our tower in the same wind, on a night with $z/L=1$. Then $n=2.0-1.915/1.5=0.72$ instead of 0.085, and the eddy time is only $15/(2\pi\times0.72\times3)=1.1$ s. A counter with a response time of 1 s, shifted by the line delay, keeps 0.52 of the flux instead of 0.91. At $z/L=0.5$ the factor is 0.47, the eddy time 1.7 s and the part kept 0.63. (The parts kept come from the second line of [Equation 10.34.1.5](#theory-10.34.1-eq5), below.) Half and twice our eddy time do not cover this. The rest of the page is about neutral or unstable air.

<a id="theory-10.34.1-p10"></a>
Pair the wind at time $t$ with the concentration a time $s$ later, and average. The result, $R(s)=\overline{w'(t)\,c'(t+s)}$, is the cross-covariance, and $R(0)=F$. For this model we let it fade exponentially with the shift,

<a id="theory-10.34.1-eq4"></a>
[Equation 10.34.1.4](#theory-10.34.1-eq4)

$$
R(s)=F\,e^{-|s|/t_e}.
$$

<a id="theory-10.34.1-p11"></a>
At time $t$ the counter shows the air of $t-t_{\mathrm{lag}}$, 2 s earlier. If you do not shift the record back, the covariance you compute is therefore $R(-t_{\mathrm{lag}})$. The part of the flux kept is $e^{-2/10}=0.819$, a loss of 18%. For a fast counter, shifting the particle record back by 2 s recovers everything.

### The counter smooths what the eddies carry

<a id="theory-10.34.1-p12"></a>
A real counter also takes time to respond. We use the first-order response of [Equation 10.33.1.6](mobile-profiles.md#theory-10.33.1-eq6), with a response time $\tau=1$ s. This blurs the departures $c'$ but leaves $\overline{c}$ alone. The shift cannot restore what was blurred. How large is the loss? It depends on the shift you apply. One choice is the line delay. Another is the *peak*, the shift that makes the covariance largest in size, whatever its sign. For the exponential model we derive the three results below. The last needs $\tau\ne t_e$.

<a id="theory-10.34.1-eq5"></a>
[Equation 10.34.1.5](#theory-10.34.1-eq5) · Part of the flux kept

$$
\begin{aligned}
\mathrm{fast,\ no\ shift:}&\quad e^{-t_{\mathrm{lag}}/t_e},\\
\mathrm{slow,\ shift\ is\ the\ delay:}&\quad \frac{t_e}{t_e+\tau},\\
\mathrm{slow,\ at\ the\ peak:}&\quad \left(\frac{t_e+\tau}{2t_e}\right)^{\tau/(t_e-\tau)} .
\end{aligned}
$$

<a id="theory-10.34.1-p13"></a>
In our case these are 0.819, 0.909 and 0.936. [Figure 10.34.1.1](#theory-10.34.1-fig1) shows all three. The peak matters because it is a common way to find the delay. You try shifts until the covariance peaks [[3]](#peltola "Peltola et al. (2021) · pp. 5073–5074, §2.2 · Finding the time lag by maximizing the cross-covariance."). With a slow counter the peak comes late, here at 2.66 s instead of 2 s, because the response adds a lag of its own. The total delay of [Section 10.33](mobile-profiles.md#theory-10.33.1-p22), $T=t_{\mathrm{lag}}+\tau=3$ s, is the mean age of the reading. Shift by that and you keep 0.931, almost the peak.

<a id="theory-10.34.1-fig1"></a>
<img src="../../images/turbulent-fluxes/covariance.svg" width="430" alt="Covariance against applied shift from minus 6 to 12 seconds. A fast sensor without delay reaches the true flux of minus 10 at zero shift. A fast sensor that is 2 seconds late reaches it at a shift of 2 seconds and keeps 0.819 of it at zero shift. A slow sensor that is 2 seconds late never reaches it. It keeps 0.744 without a shift, 0.909 at 2 seconds and 0.936 at its peak, 2.66 seconds." />

[Figure 10.34.1.1](#theory-10.34.1-fig1) · Calculated covariance for the synthetic tower against the shift applied to the particle record. The line at −10 is the true flux. It is downward, so the curves dip, and the “peak” is the lowest point of a curve, where the covariance is largest in size. “Kept” is the covariance divided by the true flux. Markers show it for the late, fast counter without a shift, and for the late and slow counter without a shift, at the line delay and at the peak.

<a id="theory-10.34.1-p14"></a>
Now correct for the loss. At a shift of 2 s, multiply by $1+\tau/t_e=1.10$. At the peak, multiply by 1.069. Do not mix them. Take the covariance at the peak, multiply by 1.10, and you get $0.936\times1.10=1.029$ of the true flux, about 3% too much. **The correction must match the shift.**

<a id="theory-10.34.1-p45"></a>
Both corrections need the eddy time, so estimate it before you correct anything. The rule of height and wind speed is only a first guess. The averaged covariance holds a check on it. Take shifts $s$ shorter than the line delay. There the covariance is proportional to $e^{-(t_{\mathrm{lag}}-s)/t_e}$, even for a slow counter, because the response only lowers that side of the curve by a constant factor ([Equation 10.34.1.7](#theory-10.34.1-eq7)). What counts is how far the shift falls short of the line delay. Read the slow curve in Figure 10.34.1.1 at its two filled squares. The parts kept are 0.744 at 0 s and 0.909 at 2 s. Their ratio, 0.819, equals $e^{-2/t_e}$, so $t_e=2/\ln(0.909/0.744)=10$ s. Use the line delay of the tube here, not the peak, which a slow counter moves. With noisy records both the fade and the peak need care, as [the program](#theory-10.34.1-p49) will show.

<details class="theory-proof">
<summary>Show full derivation · A delayed, slow counter and the shift that looks best</summary>

<a id="theory-10.34.1-p15"></a>
Integrate the first-order response long after the start, as in [Equation 10.33.1.8](mobile-profiles.md#theory-10.33.1-eq8). The recorded concentration $c_{\mathrm{rec}}$ is an average of past air, weighted by $e^{-y/\tau}/\tau$ over the extra delay $y$. The weights add up to 1, so the mean is unchanged. Let the residual shift $x$ be the applied shift minus $t_{\mathrm{lag}}$, and let $M(x)$ be the covariance of the wind with the shifted record.

<a id="theory-10.34.1-eq6" tabindex="-1"></a>
[Equation 10.34.1.6](#theory-10.34.1-eq6) · The recorded covariance is a smoothed one

$$
M(x)=\int_0^\infty\frac{e^{-y/\tau}}{\tau}\,R(x-y)\,dy .
$$

<a id="theory-10.34.1-p16"></a>
Insert [Equation 10.34.1.4](#theory-10.34.1-eq4). For $x\le0$ the argument $x-y$ is never positive, and one integral is enough. For $x>0$, split the integral at $y=x$.

<a id="theory-10.34.1-eq7" tabindex="-1"></a>
[Equation 10.34.1.7](#theory-10.34.1-eq7) · Both sides of the line delay

$$
\begin{aligned}
x\le0:\quad\frac{M}{F}&=\frac{t_e}{t_e+\tau}\,e^{x/t_e},\\
x>0:\quad\frac{M}{F}&=\frac{t_e}{t_e-\tau}\left(e^{-x/t_e}-e^{-x/\tau}\right)\\
&\quad+\frac{t_e}{t_e+\tau}\,e^{-x/\tau}\\
&=\frac{t_e\,e^{-x/t_e}}{t_e-\tau}-\frac{2t_e\tau\,e^{-x/\tau}}{t_e^2-\tau^2}.
\end{aligned}
$$

<a id="theory-10.34.1-p17"></a>
At $x=0$ both give $t_e/(t_e+\tau)=10/11=0.909$. With no shift at all, $x=-2$ s and the part kept is $0.909\times0.819=0.744$. To find the largest covariance, differentiate the last line and set the result to zero.

<a id="theory-10.34.1-eq8" tabindex="-1"></a>
[Equation 10.34.1.8](#theory-10.34.1-eq8) · Where the covariance is largest

$$
\begin{aligned}
e^{x_{\mathrm{max}}(1/\tau-1/t_e)}&=\frac{2t_e}{t_e+\tau},\\
x_{\mathrm{max}}&=\frac{t_e\tau}{t_e-\tau}\,\ln\frac{2t_e}{t_e+\tau}.
\end{aligned}
$$

<a id="theory-10.34.1-p18"></a>
Here $x_{\mathrm{max}}=(10/9)\ln(20/11)=0.664$ s. The value there follows from a shortcut. Differentiate [Equation 10.34.1.6](#theory-10.34.1-eq6) and integrate by parts to get $\tau\,dM/dx=R(x)-M(x)$. At the maximum the left side is zero.

<a id="theory-10.34.1-eq9" tabindex="-1"></a>
[Equation 10.34.1.9](#theory-10.34.1-eq9) · The part kept at the largest covariance

$$
\begin{aligned}
\frac{M(x_{\mathrm{max}})}{F}&=\frac{R(x_{\mathrm{max}})}{F}=e^{-x_{\mathrm{max}}/t_e}\\
&=\left(\frac{t_e+\tau}{2t_e}\right)^{\tau/(t_e-\tau)} .
\end{aligned}
$$

<a id="theory-10.34.1-p19"></a>
This is $e^{-0.0664}=0.936$. The formulas need $\tau\ne t_e$. As $\tau$ approaches $t_e$, the residual shift tends to $\tau/2$ and the part kept to $e^{-1/2}=0.61$. Only the ratios $\tau/t_e$ and $t_{\mathrm{lag}}/t_e$ matter.

</details>

### Why low towers and strong winds are harder

<a id="theory-10.34.1-p20"></a>
The same loss can be read eddy by eddy. Let $f$ be frequency in cycles per second. The cospectrum $\mathrm{Co}(f)$ divides the flux among frequencies and integrates to $F$. Suppose the cross-covariance is symmetric in the shift, as in our model. Then a first-order sensor, shifted by exactly the line delay, multiplies the cospectrum by $1/[1+(2\pi f\tau)^2]$, its *transfer function* [[3]](#peltola "Peltola et al. (2021) · p. 5073, Eqs. 3–5 · Transfer function of a first-order sensor on the cospectrum, with no phase shift and no quadrature spectrum."). With $\pi$ the usual constant, the recorded flux $F_{\mathrm{rec}}$, the covariance that the slow counter gives at that shift, is

<a id="theory-10.34.1-eq10"></a>
[Equation 10.34.1.10](#theory-10.34.1-eq10)

$$
F_{\mathrm{rec}}=\int_0^\infty\frac{\mathrm{Co}(f)}{1+(2\pi f\tau)^2}\,df .
$$

<a id="theory-10.34.1-p21"></a>
Our counter halves the contribution at 0.16 Hz, or one cycle in 6 s. Slow eddies pass almost untouched and fast ones are lost. Close to the ground the eddies are smaller, so a lower sensor needs a faster instrument [[1]](#sp "Seinfeld & Pandis (2016) · p. 851, §19.7 · Smaller eddies carry more of the flux near the ground, so sensors must be faster."). A stronger wind sweeps the eddies past more quickly, and the loss grows with wind speed over height [[4]](#massman "Massman (2000) · p. 189, Eq. 7 · Loss as a function of response time times wind speed over height."). Work it out for the same tube and counter, with $t_e$ from the rule above. At 30 m we use 10 s, and half of that in twice the wind. The 10 m rows are for a short tower over open grass, where the height counts from the ground. In our forest, 10 m would be among the trees.

| Height, wind | Response time (s) | Eddy time (s) | Kept: fast, no shift | Kept: slow, shift 2 s | Kept: slow, at the peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| 30 m, 3 m s⁻¹ | 1 | 10 | 0.819 | 0.909 | 0.936 |
| 30 m, 3 m s⁻¹ | 0.3 | 10 | 0.819 | 0.971 | 0.980 |
| 30 m, 3 m s⁻¹ | 3 | 10 | 0.819 | 0.769 | 0.831 |
| 30 m, 6 m s⁻¹ | 1 | 5 | 0.670 | 0.833 | 0.880 |
| 10 m over grass, 3 m s⁻¹ | 1 | 6.24 | 0.726 | 0.862 | 0.901 |
| 10 m over grass, 6 m s⁻¹ | 1 | 3.12 | 0.527 | 0.757 | 0.822 |

<a id="theory-10.34.1-p22"></a>
Take the last row. The tube and the counter are the ones from our forest tower, yet they keep 76% of the flux at the line delay instead of 91%. If you also forget the shift, 40% is left. The table is as uncertain as the eddy time. With half and twice the eddy time, the 76% becomes 61% or 86%. For our forest tower at 3 m s⁻¹, an eddy time of 5 s instead of 10 lowers the part kept at a 2 s shift from 0.909 to 0.833, and 20 s raises it to 0.952.

<a id="theory-10.34.1-p25"></a>
The mismatch between shift and correction is a known problem too. For gas systems, Peltola and colleagues showed that finding the delay at the largest covariance overestimates the travel time. At that shift the loss is weaker, and its transfer function is roughly the square root of the one in [Equation 10.34.1.10](#theory-10.34.1-eq10) [[3]](#peltola "Peltola et al. (2021) · p. 5074, Eq. 10 · Approximate attenuation after the lag is set at the covariance maximum."). Ignoring this can bias fluxes by 10% or more for short towers with moderate losses [[3]](#peltola "Peltola et al. (2021) · pp. 5083–5084 · Bias of 10 % or above for short towers with moderate attenuation. The abstract, p. 5071, says up to 10 %."). For a tall tower with a wind of 3 m s⁻¹ and a response time of 0.8 s they calculated 3 to 4% [[3]](#peltola "Peltola et al. (2021) · p. 5080 · Example for an effective height of 20 m, 3 m/s and 0.8 s."). Our 3% is the same mild case.

<a id="theory-10.34.1-p23"></a>
Is the exponential model reasonable? Its cospectrum has the simple form that Massman uses for correction factors [[4]](#massman "Massman (2000) · p. 190, Eq. 8 · Cospectral model with a single peak frequency."). Two features are not real. The curve has a sharp corner at zero shift, where real ones are rounded. For a delay that is a very small part of the eddy time, the model therefore overstates the loss. And real cospectra are broader. A published formula for neutral and unstable air uses $(\tau/t_e)^{7/8}$ where our model has $\tau/t_e$ [[4]](#massman "Massman (2000) · p. 189, Eq. 7 · Loss formula with exponent 7/8 for neutral and unstable air, after Horst. Rewritten here with the eddy time."). With the same eddy time it keeps 0.88 of the flux at our forest tower, not 0.91, and 0.73 in the last row, not 0.76. So the model is not a bound in either direction. Expect errors of a few percent from its shape, besides those from the eddy time. (The storage in Section 10.34.2 uses the full 30 m, because that layer reaches the ground.)

<a id="theory-10.34.1-p24"></a>
Our delay of 2 s is longer than the two values from real instruments that we cite here, 0.2 and 0.3 s. We chose it to make the loss easy to see. A sea-spray study calculated a delay of 0.2 s for an optical counter on a 0.5 m inlet, and the covariance was largest at the same shift [[5]](#norris "Norris et al. (2008) · p. 557 · Inlet-to-sensor delay of 0.2 s, equal to the two-sample shift of largest covariance."). At Borden the air spent about 0.3 s in a 4 m tube [[2]](#gordon "Gordon et al. (2011) · p. 6774 · Tube length and residence time."). A longer line or a lower flow gives a longer delay. Our response time has a closer match. One common [condensation particle counter](condensation-counters.md#theory-10.6.1), which grows particles into droplets to count them, has a mixing time of 0.77 to 0.96 s [[6]](#wehner "Wehner et al. (2011) · p. 829, Eq. 3 and text · First-order model of a condensation counter and mixing times for the TSI 3010."). That is close to our 1 s.

<details class="theory-proof">
<summary>Show full derivation · The same 0.909 from the cospectrum</summary>

<a id="theory-10.34.1-p37"></a>
The cospectrum of a symmetric cross-covariance is its cosine transform. Put [Equation 10.34.1.4](#theory-10.34.1-eq4) in and integrate.

<a id="theory-10.34.1-eq11" tabindex="-1"></a>
[Equation 10.34.1.11](#theory-10.34.1-eq11) · Cospectrum of the exponential model

$$
\begin{aligned}
\mathrm{Co}(f)&=4\int_0^\infty R(s)\cos(2\pi fs)\,ds\\
&=\frac{4F\,t_e}{1+(2\pi f t_e)^2}.
\end{aligned}
$$

<a id="theory-10.34.1-p38"></a>
Its integral over all $f$ is $F$, and $f\,\mathrm{Co}(f)$ peaks at $1/(2\pi t_e)$, or 0.016 Hz. For the sensor, let the concentration oscillate at frequency $f$. The first-order equation scales it by $1/(1+2\pi\mathrm{i}f\tau)$, where $\mathrm{i}^2=-1$, once the line delay has been shifted away. The cospectrum of a symmetric $R$ is real, so only the real part of the factor counts, and that is $1/[1+(2\pi f\tau)^2]$. Use the standard integral of a product of two such fractions.

<a id="theory-10.34.1-eq12" tabindex="-1"></a>
[Equation 10.34.1.12](#theory-10.34.1-eq12) · Integrate over the eddies

$$
\begin{aligned}
\frac{F_{\mathrm{rec}}}{F}&=\int_0^\infty\frac{4t_e\,df}{\left[1+(2\pi ft_e)^2\right]\left[1+(2\pi f\tau)^2\right]}\\
&=\frac{4t_e}{2\pi}\cdot\frac{\pi}{2(t_e+\tau)}=\frac{t_e}{t_e+\tau}.
\end{aligned}
$$

<a id="theory-10.34.1-p39"></a>
This is the second line of [Equation 10.34.1.5](#theory-10.34.1-eq5), reached by another route. A numerical integration also gives 0.9091. The agreement checks the algebra. It says nothing about how well the model fits real air.

</details>

### Two random errors, one small and one large

<a id="theory-10.34.1-p26"></a>
Corrections deal with losses that always act in one direction. Random errors remain. The first comes from counting. Suppose the counter samples air at a volume flow $Q$ for an averaging time $t_{\mathrm{avg}}$ and counts $N$ particles in total. (Here $N$ is a plain number of counts, not a concentration.) Individual arrivals scatter as in [Section 10.1](inlet-sampling.md#theory-10.1.2-p5), and the wind multiplies that scatter. We state random errors as *standard errors*. The standard error is the typical distance between a result and the true value, the standard deviation you would find if you could repeat the measurement many times. From counting it is

<a id="theory-10.34.1-eq13"></a>
[Equation 10.34.1.13](#theory-10.34.1-eq13)

$$
\delta F_{\mathrm{count}}=\frac{\sigma_w\,\overline{c}}{\sqrt N},\qquad N=\overline{c}\,Q\,t_{\mathrm{avg}} .
$$

<a id="theory-10.34.1-p27"></a>
We derive this short form below from the counting term of a published error formula [[7]](#schmidt "Schmidt & Klemm (2008) · p. 7409, Eq. 4, second term, and p. 7410 · Counting statistics in the error of a particle flux."). Divide by the flux and the relative error is $(\sigma_w/v_d)/\sqrt N$. The factor in front is $0.5/0.002=250$. That is why a count good enough for a concentration can be useless for a flux. The error equals the flux when $N=250^2=62\,500$. That many counts fix a concentration to 0.4%. Take a flow of 1 L min⁻¹, as in one common counter [[8]](#armcpc "Singh & Kuang (2024) · §7.3, pp. 6–7 · Inlet flow of 1.0 L/min set by a critical orifice."), and compare the total count with one narrow size bin, the particles between two close diameters. It holds 50 cm⁻³ and has the same deposition velocity. At the same flow, its error is 20% because there are 100 times fewer particles to count. An instrument that sorts by size often counts only part of its sample flow in any one bin, or for only part of the time. The last two rows assume two such lower flows. Fluxes and errors are in cm⁻³ m s⁻¹.

| Counted | Concentration (cm⁻³) | Flow (L min⁻¹) | Counts in 30 min | Size of flux | Counting error | Error over flux |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All sizes | 5000 | 1 | 1.5 × 10⁸ | 10 | 0.204 | 2% |
| One size bin | 50 | 1 | 1.5 × 10⁶ | 0.10 | 0.020 | 20% |
| One size bin | 50 | 0.5 | 7.5 × 10⁵ | 0.10 | 0.029 | 29% |
| One size bin | 50 | 0.05 | 7.5 × 10⁴ | 0.10 | 0.091 | 91% |

<a id="theory-10.34.1-p46"></a>
The table divides by the true flux. A slow counter records less flux, but its counts scatter just as much. When you correct the flux, you must multiply the error by the same factor. For our counter at the line delay, 2.0% becomes 2.2%. For a counter that keeps half of the flux, the relative error doubles.

<a id="theory-10.34.1-p28"></a>
The second error remains even with a perfect counter. Half an hour contains a limited number of eddies, and another half-hour with the same weather would contain different ones. We call the result the *finite-record error*. Its size depends on how many independent samples the half-hour holds. Suppose that $w'$ and $c'$ each resemble their own earlier values less and less as time passes, and that the resemblance fades as $e^{-|s|/t_e}$, like $R$. We call this fading time the *memory*. Suppose also that $w'$ and $c'$ are jointly normal. The finite-record error, as a standard error, is then

<a id="theory-10.34.1-eq14"></a>
[Equation 10.34.1.14](#theory-10.34.1-eq14)

$$
\delta F_{\mathrm{turb}}=\sqrt{\frac{t_e}{t_{\mathrm{avg}}}\left(\sigma_w^2\sigma_c^2+F^2\right)} .
$$

<a id="theory-10.34.1-p40"></a>
That is $\sqrt{(10/1800)(2500+100)}=3.80$ cm⁻³ m s⁻¹, or 38% of the flux and 19 times the counting error. The two errors are independent, so add their squares. Here the total is still 3.8. A better counter would not help. One half-hour cannot fix this flux to better than about ±38%, one standard error. With our slow counter it is worse, because the correction of 1.10 stretches this error too, to 42%. (That the storage in the opening was also 42% of the flux is a coincidence. Smoothing also trims a little of the scatter, so this is slightly cautious.) Averaging independent, similar half-hours shrinks the error by the square root of their number. To reach 10% you need $(38/10)^2$, or 15 half-hours, with a fast counter and $(42/10)^2$, or 18, with ours. The result grows with the scatter we assumed. With $\sigma_c=50$ cm⁻³ the error is 20% of the flux, and with 200 it is 75%.

<a id="theory-10.34.1-p51"></a>
A size bin has both errors, and there neither is small. Take the bin of 50 cm⁻³ at 0.5 L min⁻¹. To calculate its finite-record error you need the scatter of that bin, with the counting noise removed. Assume 2% again, 1 cm⁻³. [Equation 10.34.1.14](#theory-10.34.1-eq14) then gives 0.038 cm⁻³ m s⁻¹, or 38% of the bin’s flux of 0.10. The table gives 0.029 for the counts. Together they make $\sqrt{0.038^2+0.029^2}=0.048$, or 48%, for one half-hour with a fast counter. A larger flow reduces only the counting part.

<a id="theory-10.34.1-p55"></a>
Counting noise must come out of the scatter first. The variance you measure for the concentration contains it. For readings of length $\Delta t$ it adds $\overline{c}/(Q\,\Delta t)$ ([Equation 10.34.1.15](#theory-10.34.1-eq15)), in cm⁻⁶ when $Q$ is in cm³ s⁻¹. Subtract that from the measured variance, and take the root to get $\sigma_c$. In this bin, with ten readings a second, it is $50/(8.33\times0.1)=60$ cm⁻⁶, a noise of 7.7 cm⁻³ against a true scatter of 1. Leave it in, and [Equation 10.34.1.14](#theory-10.34.1-eq14) gives an error of about 290% of the flux instead of 38%. If the difference of the two variances is too small to trust, you cannot get the scatter of the bin this way.

<details class="theory-proof">
<summary>Show full derivation · Error from counts and error from a short record</summary>

<a id="theory-10.34.1-p29"></a>
**Counts.** One reading lasts $\Delta t$ and samples a volume $Q\Delta t$. Its count has mean and variance $\overline{c}\,Q\Delta t$ for independent arrivals, if we neglect $c'$ in the rate. Divide by the volume. Each reading then carries a noise $\varepsilon$ in concentration with variance $\overline{c}/(Q\Delta t)$. This noise knows nothing of the wind, so it adds scatter to the flux and no bias. Average $w'\varepsilon$ over the $t_{\mathrm{avg}}/\Delta t$ readings. The noise of different readings is independent, so the variances add even though the wind has memory.

<a id="theory-10.34.1-eq15" tabindex="-1"></a>
[Equation 10.34.1.15](#theory-10.34.1-eq15) · The reading interval cancels

$$
\begin{aligned}
\sigma_\varepsilon^2&=\frac{\overline{c}}{Q\,\Delta t},\\
\delta F_{\mathrm{count}}^2&=\frac{\Delta t}{t_{\mathrm{avg}}}\,\sigma_w^2\sigma_\varepsilon^2=\frac{\sigma_w^2\,\overline{c}}{Q\,t_{\mathrm{avg}}}=\frac{\sigma_w^2\,\overline{c}^2}{N}.
\end{aligned}
$$

<a id="theory-10.34.1-p30"></a>
In the units of the problem, 1 L min⁻¹ is 16.67 cm³ s⁻¹, so $N=5000\times16.67\times1800=1.5\times10^8$ and $\delta F_{\mathrm{count}}=0.5\times5000/12247=0.204$.

<a id="theory-10.34.1-p31"></a>
**Eddies.** The flux is the average of the product $w'c'$. Let $C(s)$ be the autocovariance of that product, which says how long it remembers itself. For a record much longer than the memory, the variance of the average is $(2/t_{\mathrm{avg}})\int_0^\infty C\,ds$. Let $w'$ and $c'$ be jointly normal, and let their autocovariances fade as $e^{-|s|/t_e}$, like $R$. The fourth moment of normal variables then splits into products of covariances.

<a id="theory-10.34.1-eq16" tabindex="-1"></a>
[Equation 10.34.1.16](#theory-10.34.1-eq16) · Memory of the product

$$
\begin{aligned}
C(s)&=\left(\sigma_w^2\sigma_c^2+F^2\right)e^{-2|s|/t_e},\\
\delta F_{\mathrm{turb}}^2&\approx\frac{2}{t_{\mathrm{avg}}}\int_0^\infty C(s)\,ds\\
&=\frac{t_e}{t_{\mathrm{avg}}}\left(\sigma_w^2\sigma_c^2+F^2\right).
\end{aligned}
$$

<a id="theory-10.34.1-p32"></a>
The product forgets twice as fast as the wind, with a time scale of $t_e/2$. This is why the coefficient is $t_e/t_{\mathrm{avg}}$ and not twice that. The general form, with the measured time scale of the product, is the one used at Borden [[2]](#gordon "Gordon et al. (2011) · pp. 6777–6778, Eqs. 8–9 · Random error of a finite record from the variance and integral time scale of the product.").

</details>

### Run the tower

<a id="theory-10.34.1-p33"></a>
The program below makes one week of synthetic half-hours, 336 of them, in which the flux is −10 by construction. It delays the particle sample, smooths it, draws random counts, and then computes covariances as you would from a real tower. The column `model` comes from [Equation 10.34.1.5](#theory-10.34.1-eq5), so you can change the eddy time, the delay or the response and compare again. If you change `sensor_height`, change `eddy_time` with it, by the rule above. The synthetic air itself has no trend. The last lines read the eddy time from the fade, correct the flux, and add the storage term, explained in Section 10.34.2, that a trend would bring.

```python
import numpy as np

rng = np.random.default_rng(1034)
time_step, record_length = 0.1, 1800.0  # s
# The eddy time follows from height and wind by the rule in the text.
eddy_time, line_delay, response_time = 10.0, 2.0, 1.0  # s
sensor_height = 30.0  # m above the ground
mean_c, sigma_c, sigma_w = 5000.0, 100.0, 0.5  # cm⁻³, cm⁻³, m/s
true_flux = -0.002 * mean_c  # cm⁻³ m/s, from a 2 mm/s deposition velocity
sample_volume = 1000 / 60 * time_step  # cm³ per reading at 1 L/min
records = 336  # half-hours, one week
samples = round(record_length / time_step)
lag = round(line_delay / time_step)
spare = 100  # extra readings at each end, 10 s, so that shifts fit

# The model: parts of the flux kept (Equations 10.34.1.5 and 10.34.1.8).
fast_no_shift = np.exp(-line_delay / eddy_time)
slow_at_delay = eddy_time / (eddy_time + response_time)
extra_shift = np.log(2 * slow_at_delay) / (1 / response_time - 1 / eddy_time)
slow_at_peak = np.exp(-extra_shift / eddy_time)
peak = line_delay + extra_shift


def eddies(steps):
    """Random series with unit variance and memory exp(-|s|/eddy_time)."""
    keep = np.exp(-time_step / eddy_time)
    series = rng.normal(size=(steps, records))
    for step in range(1, steps):
        series[step] *= np.sqrt(1 - keep**2)
        series[step] += keep * series[step - 1]
    return series


steps = samples + 2 * spare
shared, other = eddies(steps), eddies(steps)
correlation = true_flux / (sigma_w * sigma_c)
wind = sigma_w * shared
air = mean_c + sigma_c * (
    correlation * shared + np.sqrt(1 - correlation**2) * other
)


def measure(sampled):
    """Delay the air in the tube, smooth it in the counter, then count."""
    late = np.vstack([np.repeat(sampled[:1], lag, axis=0), sampled[:-lag]])
    carry = np.exp(-time_step / response_time)
    smooth = late.copy()
    for step in range(1, steps):
        mean_input = 0.5 * (late[step - 1] + late[step])
        smooth[step] = mean_input + carry * (smooth[step - 1] - mean_input)
    return late, rng.poisson(smooth * sample_volume) / sample_volume


def covariance(signal, shift):
    """Pair the wind with the reading taken `shift` seconds later."""
    move = round(shift / time_step)
    w = wind[spare : spare + samples]
    c = signal[spare + move : spare + move + samples]
    return np.mean((w - w.mean(axis=0)) * (c - c.mean(axis=0)), axis=0)


late, counted = measure(air)
reference = covariance(air, 0.0)
print(f"record                shift  first half-hour  mean of {records}  kept  model")
for name, signal, shift, model in (
    ("air at the sensor", air, 0.0, 1.0),
    ("late", late, 0.0, fast_no_shift),
    ("late, slow, counted", counted, 0.0, slow_at_delay * fast_no_shift),
    ("late, slow, counted", counted, line_delay, slow_at_delay),
    ("late, slow, counted", counted, peak, slow_at_peak),
):
    flux = covariance(signal, shift)
    kept = flux.mean() / reference.mean()
    print(
        f"{name:21s} {shift:4.1f}  {flux[0]:15.2f}  {flux.mean():11.2f}"
        f"  {kept:.3f}  {model:.3f}"
    )
print(f"mean concentration {air.mean():.0f} in air, {counted.mean():.0f} counted")
print(f"scatter of one half-hour {reference.std(ddof=1):.2f} cm⁻³ m/s")

# Read the eddy time from the fade between the line delay and no shift.
at_delay, unshifted = covariance(counted, line_delay), covariance(counted, 0.0)
averaged = line_delay / np.log(at_delay.mean() / unshifted.mean())
print(f"eddy time from the averaged curve {averaged:.1f} s, set {eddy_time:.1f} s")
ratio = at_delay / unshifted
single = line_delay / np.log(ratio[ratio > 1])
low, high = np.percentile(single, [16, 84])
print(f"from single half-hours {low:.0f} to {high:.0f} s,", end=" ")
print(f"no value in {records - single.size} of {records}")

corrected = at_delay / slow_at_delay
error = corrected.std(ddof=1) / np.sqrt(records)
print("cm⁻³ m/s                  model  this week")
print(f"flux, corrected          {true_flux:6.2f}  {corrected.mean():9.2f}", end="")
print(f" ± {error:.2f}")
for trend in (0.10, -0.10):  # fraction per hour
    storage = sensor_height * trend * mean_c / 3600
    print(
        f"net source at {trend:+.0%}/h    {true_flux + storage:6.2f}"
        f"  {corrected.mean() + storage:9.2f}"
    )
```

```text
record                shift  first half-hour  mean of 336  kept  model
air at the sensor      0.0           -15.37       -10.26  1.000  1.000
late                   0.0           -12.18        -8.40  0.819  0.819
late, slow, counted    0.0           -10.58        -7.62  0.742  0.744
late, slow, counted    2.0           -13.59        -9.33  0.909  0.909
late, slow, counted    2.7           -14.39        -9.62  0.938  0.936
mean concentration 4999 in air, 4999 counted
scatter of one half-hour 3.92 cm⁻³ m/s
eddy time from the averaged curve 9.9 s, set 10.0 s
from single half-hours 6 to 19 s, no value in 12 of 336
cm⁻³ m/s                  model  this week
flux, corrected          -10.00     -10.26 ± 0.24
net source at +10%/h     -5.83      -6.09
net source at -10%/h    -14.17     -14.43
```

<a id="theory-10.34.1-p34"></a>
Look at the first half-hour. Its covariance at the sensor is −15.37, in air whose true flux is −10. That is ordinary for one half-hour. The 336 values scatter by 3.92, close to the 3.80 of [Equation 10.34.1.14](#theory-10.34.1-eq14), and their average is −10.26. One small bias is left in the program and in most field work. Subtracting each half-hour’s own mean removes the slowest eddies. In this model that costs $2t_e/t_{\mathrm{avg}}=20/1800$, or 1.1% of the flux, so the average to expect is −9.89. The week lies 0.37 from it, less than two standard errors, each $3.92/\sqrt{336}=0.21$. Real air has slower eddies too, and the loss can be larger.

<a id="theory-10.34.1-p52"></a>
The column `kept` compares each average with that of the same air measured without loss, so most of the shared scatter drops out and the parts kept agree with the model to within 0.002. The mean concentration is the same in the air and in the counts. It never showed that anything was lost. The last three lines, for the flux and the two net sources, set the model beside this week. The corrected flux is −10.26 ± 0.24 where the model has −10. (That it equals the first average is partly chance.) The same 0.26 carries into the net sources. That is why the week gives −6.09 and −14.43, and Section 10.34.2, which starts from exactly −10, uses −5.83 and −14.17.

<a id="theory-10.34.1-p49"></a>
The middle lines of the output read the eddy time from the fade of the covariance, as we did in [Figure 10.34.1.1](#theory-10.34.1-fig1). The average curve of 336 half-hours gives 9.9 s, close to the 10 s we put in. Single half-hours are no use. The middle two thirds of them run from 6 to 19 s, and 12 give no value at all. This reading is exact only for the exponential model. A real curve is rounded at the top and need not be symmetric, so another pair of shifts will give another number. Treat the result as an effective time and compare it with the rule. Then repeat the correction with half and twice the eddy time. Here the factor at the line delay would be 1.20 or 1.05 instead of 1.10.

<a id="theory-10.34.1-p50"></a>
**Do not search for the peak in each half-hour.** In a weak one the largest covariance is mostly noise. To see this, append the lines below to the program. The first check sets the true flux to zero, keeps everything else, and searches every half-hour for the largest size between 0 and 10 s in steps of 0.1 s. The second check compares each half-hour with six 5-minute pieces of itself, at the fixed shift of 2 s. It also adds a drift of 10% per hour. We use it in Section 10.34.2.

```python
# Check 1: search for the peak in half-hours whose true flux is zero.
_, idle = measure(mean_c + sigma_c * other)  # `other` ignores the wind
shifts = np.arange(101) * time_step  # window 0 to 10 s, step 0.1 s
size = np.abs([covariance(idle, shift) for shift in shifts])
best = size.argmax(axis=0)
edge = np.mean((best == 0) | (best == len(shifts) - 1))
fixed = np.abs(covariance(idle, line_delay))
print(f"zero flux: largest value at an edge in {edge:.2f} of half-hours")
print(f"zero flux: mean size {size.max(axis=0).mean() / fixed.mean():.2f}", end=" ")
print("times that at the line delay")

# Check 2: half-hours against six 5-minute pieces, and the fitted line.
clock = (np.arange(samples) - (samples - 1) / 2) * time_step  # s
drift = 0.10 * mean_c / 3600  # cm⁻³/s, a rise of 10% per hour
move = round(line_delay / time_step)
w = wind[spare : spare + samples]
steady = counted[spare + move : spare + move + samples]
rising = steady + drift * clock[:, None]
slope = clock @ rising / (clock @ clock)
level = rising - np.outer(clock, slope)
print("cm⁻³ m/s                     flux  scatter  pieces: less by  scatter")
for name, c in (
    ("no drift, mean removed", steady),
    ("drift, mean removed", rising),
    ("drift, line removed", level),
):
    whole = np.mean(w * (c - c.mean(axis=0)), axis=0)
    w6, c6 = (x.reshape(6, -1, records) for x in (w, c))
    pieces = np.mean((w6 - w6.mean(axis=1, keepdims=True)) * c6, axis=(0, 1))
    loss = 1 - pieces.mean() / whole.mean()
    print(
        f"{name:24s}  {whole.mean():7.2f}  {whole.std(ddof=1):7.2f}"
        f"  {loss:15.1%}  {(pieces - whole).std(ddof=1):7.2f}"
    )
storage = sensor_height * slope
print(f"storage from the line {storage.mean():.2f}", end=" ")
print(f"± {storage.std(ddof=1):.2f} for one half-hour")
```

```text
zero flux: largest value at an edge in 0.33 of half-hours
zero flux: mean size 1.33 times that at the line delay
cm⁻³ m/s                     flux  scatter  pieces: less by  scatter
no drift, mean removed      -9.33     3.94             7.2%     1.27
drift, mean removed         -9.22     5.14             6.0%     3.71
drift, line removed         -9.17     3.91             5.6%     1.16
storage from the line 4.18 ± 0.59 for one half-hour
```

<a id="theory-10.34.1-p54"></a>
With no flux at all, the search ends at an edge of its window in 0.33 of the half-hours, and the value it finds is on average 1.33 times as large in size as the covariance at a fixed 2 s. The first number varies with the random seed and the settings. Other seeds give up to about 0.44, and steps of 0.5 s give 0.45. The second changes less, from about 1.30 to 1.39 between seeds. So find the peak on a covariance curve averaged over many half-hours, or measure the delay. Search only where the peak can be, between the line delay and the line delay plus the response time. Then hold that one shift fixed for every half-hour.

### What corrections cost on a real tower

<a id="theory-10.34.1-p41"></a>
How large were such corrections for real particles? Gordon and colleagues measured at 33 m above the mixed forest at Borden, whose canopy is about 23 m high, with an instrument that reads at most once a second [[2]](#gordon "Gordon et al. (2011) · p. 6774, §§2.1–2.2 · Site, heights and sampling rate."). They kept 233 of 736 half-hours, those with wind from the chosen sector and a [friction velocity](../dynamics/boundary-layer.md#theory-7.2.2-p16) of at least 0.2 m s⁻¹ [[2]](#gordon "Gordon et al. (2011) · p. 6775, §3.1 · Filters on wind direction and friction velocity, 736 to 233 intervals."). The table gives the increase over the uncorrected flux [[2]](#gordon "Gordon et al. (2011) · pp. 6775–6776, §3.1 · Density, frequency and humidity corrections."). Only the water vapor part of the density correction was applied. For the humidity correction the authors put the uncertainty as large as the correction, because they did not know how far the particles dry inside the instrument [[2]](#gordon "Gordon et al. (2011) · p. 6776, §3.1 · Uncertainty of the humidity correction.").

| Correction | What it repairs | Mean of the individual increases | Increase of the mean flux |
| --- | --- | ---: | ---: |
| Density | Water vapor flux changes the volume of the air | never more than 1% | not given |
| Frequency | Flux carried faster than 1 Hz | 9.8% | 6.2% |
| Humidity | Particles swell in humid air and change size bin | 26% | 5.8% |

<a id="theory-10.34.1-p42"></a>
The humidity correction applies to fluxes in a size bin, because water moves particles between bins without adding any. Is it 26% or 5.8%? Both, for the same data. Five invented half-hours show how. Let the fluxes be −1, −1, −2, −16 and −20, and let the corrections add −0.50, −0.40, −0.40, −0.32 and −0.20. The individual changes are 50, 40, 20, 2 and 1%, and their mean is 22.6%. The summed change is 1.82 on 40, or 4.6%. Small fluxes dominate the first figure and large ones the second. Use the increase of the mean for total transport, and always say which one you report.

<a id="theory-10.34.1-p43"></a>
Random error remains after correction. In one size bin at 62 nm, 21.9% of the filtered half-hours had an upward flux significant at 95% confidence and 6.9% a downward one. About half lay within one standard error of zero [[2]](#gordon "Gordon et al. (2011) · p. 6778, Fig. 6 · Share of significant fluxes in the 62 nm bin, judged by the finite-record error."). The error there is that of the finite record, our second kind. So about 71% of the half-hours, taken one at a time, did not establish even a direction. Together they did. With no true flux and normal errors, chance would put about 2.5% on each side. The authors conclude that the dominance of upward fluxes is statistically significant and not due to random uncertainty [[2]](#gordon "Gordon et al. (2011) · p. 6778, §4.3 · Dominance of upward fluxes is significant at the 95% level.").

<a id="theory-10.34.1-p47"></a>
A collection of uncertain half-hours can thus answer a question that none of them answers alone, but only if you keep them all. Do not average only the significant ones, and do not drop the signs. Take our model with a true flux of zero. One half-hour then has an error of 3.73. The average size of the flux, without its sign, is 0.80 times that for normal scatter, or 3.0 cm⁻³ m s⁻¹. That is a flux made of noise. Average all the signed values that pass your quality filters.

<a id="theory-10.34.1-p44"></a>
Suppose all this is done, and −10 cm⁻³ m s⁻¹ is the well-averaged flux through 30 m. The trees are below. Did they receive all of it?

<a id="theory-10.34.2"></a>
## 10.34.2 Surface storage and net exchange

<a id="theory-10.34.2-p1"></a>
Draw a box from the ground to the sensor. Particles that enter through the top can reach the surface, but they can also stay in the air of the box and raise its concentration. To read deposition straight from the flux, you must assume that the flux does not change with height between the surface and the sensor [[1]](#sp "Seinfeld & Pandis (2016) · p. 850, §19.6.1.4 · Inferring deposition requires a flux that does not vary with height."). Why might a [meadow still collect particles during an upward flux](../clouds/dry-deposition.md#theory-6.5.1-p1)?

<a id="theory-10.34.2-p2"></a>
Let $S$ be the net source below the sensor per area of ground. It is the net of everything that adds or removes counted particles below $z_m$. At the surface that is emission minus deposition. In the air it is formation of new particles minus coagulation, in which particles collide and merge. If you count one size range, growth into it adds and growth out of it removes. $S$ is negative when removal wins. Assume that the forest is the same in all horizontal directions, so that no net gain or loss comes from the side (no advection), and neglect settling. Then the particles balance [[2]](#gordon "Gordon et al. (2011) · p. 6775, Eqs. 2–3 · Storage plus covariance flux equals the net source below the measuring height, with its assumptions."),

<a id="theory-10.34.2-eq1"></a>
[Equation 10.34.2.1](#theory-10.34.2-eq1)

$$
S=F(z_m)+\int_0^{z_m}\frac{\partial\overline{c}}{\partial t}\,dz .
$$

<a id="theory-10.34.2-p3"></a>
The second term is the storage. See what happens when we [leave storage out of a sea spray budget](../marine/spray-flux.md#theory-11.3.2-p26). If the concentration changes at the same rate at every height below the sensor, it takes one multiplication,

<a id="theory-10.34.2-eq2"></a>
[Equation 10.34.2.2](#theory-10.34.2-eq2)

$$
S=F(z_m)+z_m\,\frac{d\overline{c}}{dt}.
$$

<a id="theory-10.34.2-p4"></a>
Let the concentration rise by 10% per hour. That is 500 cm⁻³ in 3600 s, or 0.139 cm⁻³ s⁻¹, and over 30 m the storage is +4.17 cm⁻³ m s⁻¹. So $S=-10+4.17=-5.83$. Of the 10 units that pass the sensor, 4.17 stay in the air. Let it fall by 10% per hour and $S=-14.17$, because the box also gives up particles it held. The flux at 30 m is −10 in every row below, and we compare the speed it suggests with the net removal velocity, $-S/\overline{c}$.

| Trend per hour | Storage (cm⁻³ m s⁻¹) | Net source (cm⁻³ m s⁻¹) | Velocity from the flux (mm s⁻¹) | Net removal velocity (mm s⁻¹) |
| --- | ---: | ---: | ---: | ---: |
| +24% | +10.0 | 0 | 2.0 | 0 |
| +10% | +4.17 | −5.83 | 2.0 | 1.17 |
| 0 | 0 | −10.0 | 2.0 | 2.0 |
| −10% | −4.17 | −14.17 | 2.0 | 2.83 |

<a id="theory-10.34.2-p19"></a>
In the first row the layer below the sensor removes nothing on balance, and the flux still suggests 2 mm s⁻¹. The trend that hides the whole flux is $v_d/z_m$, here 24% per hour. Now take the 10 m tower over grass, with the same concentration and trend. The storage at 10% per hour is 1.39, a third as large, but in the same wind the slow counter keeps 0.86 of the flux instead of 0.91. A low sensor trades a storage error for a response error. It also sees more eddies in half an hour. For the same scatter its finite-record error is 30% of the flux, not 38%.

<a id="theory-10.34.2-p27"></a>
How sure is the budget of one half-hour at 30 m? The finite-record error is 3.8 for a fast counter, as before. A climbing concentration adds to it. It rises by 250 cm⁻³ during the record, and if you subtract only the mean, the eddies act on that rise too. This adds no bias on average, but it adds scatter with a standard error of 3.8 cm⁻³ m s⁻¹, equal to the finite-record error only by coincidence ([Equation 10.34.2.4](#theory-10.34.2-eq4)). The two are independent, and together they make 5.4, or 54% of the flux. Subtract a fitted straight line instead, and the second part is gone. **So for a fast counter the error is 3.8 with the line removed and 5.4 with only the mean removed.** Correcting our slow counter divides both by the part kept, 0.909, and makes them 4.2 and 5.9. The program printed 3.91 and 5.14, before that correction, where we expect about 3.8 and 5.4. One simulated week is itself a sample, and other seeds scatter around the expected values. The next figure shows the two errors for a fast counter.

<a id="theory-10.34.2-fig1"></a>
<img src="../../images/turbulent-fluxes/budget.svg" width="430" alt="Bars for the flux at 30 m, the storage and the net source. With the concentration rising 10 percent per hour the flux of minus 10 and storage of plus 4.17 give a net source of minus 5.83. With it falling 10 percent per hour, storage of minus 4.17 gives minus 14.17. Whiskers for one half-hour on the flux and on the net source show an error of 3.8 with a straight line removed, a longer one of 5.4 with only the mean removed, and a much smaller counting error of 0.2." />

[Figure 10.34.2.1](#theory-10.34.2-fig1) · Calculated budgets for two half-hours with the same flux at the sensor and opposite trends. Black whiskers, “line removed”, show the error with a straight line removed from the concentration, 3.8. Gray ones, “only mean removed”, show the error with nothing but the mean removed, 5.4. Thick marks show the counting error. All are for a fast counter. The storage has an error too, about 0.6, which is not drawn.

<a id="theory-10.34.2-p20"></a>
The storage and the finite-record error of one half-hour are about equal, 4.2 and 3.8. [Figure 10.34.2.1](#theory-10.34.2-fig1) therefore warns against two opposite mistakes. The first is to trust the net source of a single half-hour. It is uncertain by at least 3.8, whatever the storage. The second is to drop the storage because it is no larger than that error. $F$ and $S$ of one half-hour share the same flux error, so they always differ by exactly the storage. Average many half-hours with the same trend and the random error shrinks, while the 4.2 stays. It cancels only when rising and falling hours balance. Over days to weeks the storage averages out [[2]](#gordon "Gordon et al. (2011) · p. 6775 · Storage becomes negligible in averages over days to weeks."), and the mean flux at the sensor approaches the mean net source.

<details class="theory-proof">
<summary>Show full derivation · The balance of a box below the sensor</summary>

<a id="theory-10.34.2-p5"></a>
Let $P(z)$ be the net volume source at height $z$, in cm⁻³ s⁻¹. It is emission by leaves, formation and growth into the counted size range, minus uptake by leaves, coagulation and growth out of the range. With $\overline{w}=0$, no net horizontal transport, no settling and no molecular diffusion through $z_m$, the mean concentration changes only through $P$ and the change of the flux with height. Integrate from the ground to $z_m$.

<a id="theory-10.34.2-eq3" tabindex="-1"></a>
[Equation 10.34.2.3](#theory-10.34.2-eq3) · Integrate over height

$$
\begin{aligned}
\frac{\partial\overline{c}}{\partial t}&=-\frac{\partial F}{\partial z}+P,\\
\int_0^{z_m}\frac{\partial\overline{c}}{\partial t}\,dz&=F(0)-F(z_m)+\int_0^{z_m}P\,dz .
\end{aligned}
$$

<a id="theory-10.34.2-p6"></a>
Define $S=F(0)+\int_0^{z_m}P\,dz$, the exchange with the ground plus the exchange with everything in the air and on the leaves below the sensor. Rearranged, this is [Equation 10.34.2.1](#theory-10.34.2-eq1). For a trend that does not depend on height, the integral is $z_m$ times the trend.

</details>

### What the box can and cannot tell you

<a id="theory-10.34.2-p7"></a>
The balance gives one number, $S$, and $S$ is a net value. Emission of 20 with deposition of 26 gives the same −6 as deposition of 6 alone. So does deposition of 10 while 4 form in the air. $S$ is an exchange with the surface only if formation, growth and coagulation below the sensor are small. On a day when new particles form, or for a narrow size bin while particles grow, they may not be. The terms we neglected do not vanish either. If advection or settling matters, it ends up in the $S$ you calculate. So neither the flux nor the budget is, by itself, the deposition to the leaves. Separating [emission (§I.5.4)](../dynamics/surface-reservoirs.md#theory-5.4.2-p1), deposition and changes in the air takes other evidence.

<a id="theory-10.34.2-p8"></a>
Storage needs its own data. With one counter at the top you must assume the profile below. At Borden the authors computed storage from the change at 33 m. In support they found a mean difference of 3% between 2 m and 33 m for 62 nm particles [[2]](#gordon "Gordon et al. (2011) · p. 6779, §4.5, Eq. 10 · Storage from the change at one height and the 3% mean difference between 2 and 33 m."). A small mean difference does not guarantee equal trends at every hour. At night the signal at 2 m followed the one above by 80 to 130 minutes [[2]](#gordon "Gordon et al. (2011) · pp. 6783–6784 · Night-time lag of the concentration at 2 m."). If you can, measure at several heights.

<a id="theory-10.34.2-p28"></a>
The rate of change must come from a record full of eddies. Take the original record, before you subtract anything. Fit a straight line to the half-hour, and multiply its slope by the height. In our case the eddies give the result a standard error of 0.61 cm⁻³ m s⁻¹ ([Equation 10.34.2.6](#theory-10.34.2-eq6)), and in the week of the program it scatters by 0.59 around 4.18. That is 15% of the storage of 4.17 and small beside the error of the flux. With a fast counter that is 3.8, and the net source of one half-hour is uncertain by $\sqrt{3.8^2+0.61^2}=3.85$. With our slow counter, corrected, it is $\sqrt{4.2^2+0.61^2}=4.2$. If the trend lasts longer, use the difference between the means of the half-hours before and after, divided by one hour. That is less noisy, but it assumes that the trend stayed the same all that time.

<a id="theory-10.34.2-p9"></a>
What did that forest do? More often than not, the net source was upward, in 57% of the filtered intervals. Mean storage was negative for particles below 60 nm and slightly positive from 60 to 250 nm. The authors read these signs as a bias of the filtered hours, because with all 736 intervals the mean storage was much smaller [[2]](#gordon "Gordon et al. (2011) · p. 6779, §4.5 · Share of upward net source, sign of mean storage by size, and storage in the unfiltered data."). The authors report an average source of 3.1 × 10⁶ m⁻² s⁻¹ between 18 and 452 nm [[2]](#gordon "Gordon et al. (2011) · p. 6784 · Average source rate, 18–452 nm."). We call it an *apparent source*, because it is not an emission factor. Their explanation has two parts. Particles grow from about midday, and through the night they gain in size and number below the canopy, where the air mixes little. Later, cleaner air from above mixes in and dilutes them, and they leave upward [[2]](#gordon "Gordon et al. (2011) · p. 6784 · Growth from about midday and overnight below the canopy, then storage and dilution, as the explanation of the upward flux."). They add a caveat. Ammonium nitrate that evaporates from the particles could make fluxes look upward at small sizes. Their modeling suggests that this would not explain the peak fluxes above 60 nm, and they could not say how large the effect is [[2]](#gordon "Gordon et al. (2011) · p. 6784 · Ammonium nitrate evaporation as a possible cause of apparent upward fluxes at small sizes, not quantified.").

<a id="theory-10.34.2-p30"></a>
The two parts differ in our budget. Growth into the counted size range is a term inside $S$ by our definition. It is a real source of counted particles, though the leaves emit nothing. Storage is not a source. How can storage still appear in a net source that already includes a storage term? That term was computed from the change at 33 m alone. Our reading is that particles collected and released under the canopy, out of sight of that one counter, are missed by it. Their release then looks like a source. By our arithmetic, a fall of about 170 cm⁻³ per half-hour in the air below 33 m would send up as many particles. Our own example, with 2 mm s⁻¹ downward, is not a picture of Borden.

### When the half-hour itself fails

<a id="theory-10.34.2-p10"></a>
All of this assumes that the turbulence is steady within the half-hour, a condition called stationarity. The scatter of the wind and of the concentration, and their covariance, should not change from beginning to end. The mean may drift slowly, and our rising concentration does. Keep such a half-hour. The drift is the storage, and you add it. Subtract a fitted straight line from the concentration before you form the covariance, and the extra scatter of the drift goes, as we saw above. The price is about 2% of the flux, twice the loss from subtracting the mean. Subtracting the line does not remove the storage, which is a real change in the box, so calculate the storage from the original record. All this assumes that the wind does not change along with the drift.

<a id="theory-10.34.2-p11"></a>
A passing plume is worse. Let one drift by in the middle of the record and add up to 1000 cm⁻³, rising and falling as a Gaussian in time with a standard deviation of 100 s. The mean rises by 139 cm⁻³, under 3%. If the vertical wind does not follow the plume, ordinary eddies acting on it add a random error of 14.8 cm⁻³ m s⁻¹, one and a half times the flux. If instead the plume comes in a gentle updraft of the same shape, up to 0.1 m s⁻¹, the covariance shifts by +7.9. Our −10 becomes about −2, and an equal downdraft makes it −18. With the plume in the middle of the record, as here, subtracting a straight line removes neither.

<a id="theory-10.34.2-p12"></a>
**This is the failure boundary.** A covariance can be computed for any half-hour, and it always comes out as a number. In a half-hour like this one it does not establish a surface flux. Set the half-hour aside, by a rule you fixed beforehand.

<a id="theory-10.34.2-p26"></a>
We treat three other cases the same way. In weak turbulence at night, the eddies may not connect the sensor with the surface. (A windy night can pass a filter on turbulence and still be stable. Then the eddies pass several times faster, the loss is larger, and [the eddy-time rule](#theory-10.34.1-p53) does not apply.) In a size bin with too few counts, the noise exceeds the flux. And wind may come from beyond the edge of the forest. The edge matters because the measured air comes from upwind. The ground that supplies it is called the footprint. For fluxes of heat and momentum, uniform ground should reach upwind for about 100 times the measuring height or more, here 3 km. For material that deposits slowly, even more may be desirable [[1]](#sp "Seinfeld & Pandis (2016) · p. 851, §19.7 · Ratio of upwind fetch to height of order 100 or more for heat and momentum, and larger ratios for slowly depositing materials."). Fine particles at 2 mm s⁻¹ are such a case, so do not take 3 km as enough.

<details class="theory-proof">
<summary>Show full derivation · A trend and a plume inside the record, and the error of the storage</summary>

<a id="theory-10.34.2-p16"></a>
Add to the concentration a slow disturbance whose standard deviation within the record is $\sigma_{\mathrm{add}}$, and let it be much slower than the eddies. If the wind ignores it, its average product with $w'$ is zero with a standard error that follows from the memory of the wind, $\int_{-\infty}^{\infty}e^{-|s|/t_e}ds=2t_e$.

<a id="theory-10.34.2-eq4" tabindex="-1"></a>
[Equation 10.34.2.4](#theory-10.34.2-eq4) · Scatter from a slow disturbance

$$
\delta F_{\mathrm{add}}\approx\sigma_w\,\sigma_{\mathrm{add}}\sqrt{\frac{2t_e}{t_{\mathrm{avg}}}} .
$$

<a id="theory-10.34.2-p17"></a>
A straight rise of 250 cm⁻³ has $\sigma_{\mathrm{add}}=250/\sqrt{12}=72$ cm⁻³, so the error is $0.5\times72\times0.105=3.8$. For the plume, let $A_c$ be its height, $A_w$ the height of the updraft that comes with it, and $\sigma_{\mathrm{plume}}$ the duration of both, as a standard deviation in time. Integrate the squared Gaussian, subtract the square of its mean, and take the root. With $A_c=1000$ cm⁻³ and 100 s, $\sigma_{\mathrm{add}}=281$ cm⁻³ and the error is 14.8. The product of the plume and its updraft, with both means removed, gives the bias.

<a id="theory-10.34.2-eq5" tabindex="-1"></a>
[Equation 10.34.2.5](#theory-10.34.2-eq5) · Bias from a plume in an updraft

$$
\begin{aligned}
\Delta F&=A_wA_c\left[\frac{\sqrt\pi\,\sigma_{\mathrm{plume}}}{t_{\mathrm{avg}}}-\frac{2\pi\,\sigma_{\mathrm{plume}}^2}{t_{\mathrm{avg}}^2}\right]\\
&=100\,(0.0985-0.0194)=+7.9 .
\end{aligned}
$$

<a id="theory-10.34.2-p18"></a>
Both pieces fit well inside the record, 9 standard deviations on each side, so the Gaussian integrals may run to infinity.

<a id="theory-10.34.2-p29"></a>
The same memory sets the error of the storage. For independent readings a distance $\Delta t$ apart, the variance of a fitted slope is $12\,\sigma_c^2\,\Delta t/t_{\mathrm{avg}}^3$. Readings that remember each other for $t_e$ count as if they were $2t_e$ apart. Put that in, take the root and multiply by the height.

<a id="theory-10.34.2-eq6" tabindex="-1"></a>
[Equation 10.34.2.6](#theory-10.34.2-eq6) · Error of the storage from a fitted line

$$
\begin{aligned}
\delta S_{\mathrm{stor}}&\approx\frac{z_m\,\sigma_c}{t_{\mathrm{avg}}}\sqrt{\frac{24\,t_e}{t_{\mathrm{avg}}}}\\
&=\frac{30\times100}{1800}\sqrt{\frac{240}{1800}}=0.61 .
\end{aligned}
$$

</details>

### Other methods answer other questions

<a id="theory-10.34.2-p13"></a>
Before you compare your value with a published one, check that both describe the same quantity. Three examples follow.

<a id="theory-10.34.2-p21"></a>
**Dust.** Counters at two heights give a flux from the concentration gradient, through an [eddy diffusivity](../dynamics/plume-dispersion.md#theory-7.3.2-p5). For coarse dust that is not the emission. The emitted flux is the gradient flux, positive upward, plus $(v_{\mathrm{dep}}-v_{\mathrm{settle}})\,\overline{c}$, with the deposition and settling velocities both positive downward and the concentration taken between the two heights. This deposition velocity includes settling, so it is not the $-F/\overline{c}$ of [Equation 10.34.1.2](#theory-10.34.1-eq2) [[9]](#dust "González-Flórez et al. (2023) · p. 7184, Eq. 12 · Emitted dust flux from the gradient flux with deposition and settling terms.").

<a id="theory-10.34.2-p22"></a>
**Fog.** Covariance gives the net flux of droplets. The gross flux, the water delivered to leaves and soil, was 1.7 times the net at one cloud forest [[10]](#katata "Katata (2014) · p. 8149 · Net flux from covariance, gross deposition 1.7 times larger at one elfin cloud forest."). That factor holds for that site and for fog droplets, not for fine particles.

<a id="theory-10.34.2-p23"></a>
**Gas and heat.** The handbook of a network of flux towers gives instrument uncertainties of 4 to 6% for heat, momentum and carbon dioxide. It puts calibration, bias and alignment at about 10% and reports that the heat fluxes commonly fall 10 to 25% short of closing the energy balance [[11]](#ecor "Sullivan et al. (2026) · pp. 4 and 6–7, §§4.1–4.2 · Instrument uncertainties of 6, 5, 5 and 4%, about 10% from calibration, bias and vertical alignment, and energy-balance shortfall."). None of these figures is an uncertainty for particle fluxes.

### From a record to a surface exchange

<a id="theory-10.34.2-p14"></a>
Work in this order. No step needs a result from a later one.

1. Record the vertical wind and the concentration at one height, both fast enough for the eddies there. Ten readings a second for 30 minutes is common. Keep the original record.
2. Rotate the wind so that its mean vertical part is zero, because 2 mm s⁻¹ left over would carry as much as our whole flux. State your sign convention.
3. Find three times. Get the total delay from [a pulse of particles](mobile-profiles.md#theory-10.33.2-p20) and the line delay from the volume and flow of the tube. Their difference is the response time. It inherits the errors of both. With delays of 3 and 2 s, an error of 0.2 s in the line delay changes the response time of 1 s by 20%. Get a first eddy time from the rule of height and wind speed, in neutral or unstable air only. In stable air use [the stable frequency factor](#theory-10.34.1-p53), which gives a much shorter time, or set the half-hour aside.
4. Subtract the mean of the concentration in each half-hour. If the mean drifts, subtract a fitted straight line instead. State which you did, because the finite-record error follows from it. In our case, for a fast counter, it is 3.8 cm⁻³ m s⁻¹ with the line removed and 5.4 with only the mean removed. For our slow counter, once corrected, it is 4.2 and 5.9.
5. Reject half-hours with weak turbulence, plumes, trends that a straight line does not describe, or the wrong wind sector, by rules fixed in advance. Keep those with a slow, straight drift. As a diagnostic of steadiness, average the covariances of six 5-minute pieces and compare the result with the half-hour, all shifted by the line delay from step 3. Do this after removing the line, or the drift itself will fail the test. We know of no limit that holds everywhere, so set your own beforehand. Some difference is normal. In our synthetic week, with the line removed, it scatters by 1.2 cm⁻³ m s⁻¹, and the pieces give 5.6% less flux because each loses its slowest eddies. With only the mean removed, a drift of 10% per hour raises the scatter to 3.7 cm⁻³ m s⁻¹.
6. Average the covariance curves of the half-hours you kept. Choose one shift and hold it fixed for all of them. Use the line delay, or the peak of the averaged curve, searched only in a narrow window just after the line delay. Check the eddy time against the fade of the averaged curve at shifts shorter than the line delay. That check is only approximate for real air. Apply to the flux the correction that belongs to your shift. Repeat with half and twice the eddy time, and with the response time at both ends of its error. Report the range of corrected fluxes as the uncertainty of the correction.
7. Apply the density correction, and for size bins the humidity correction. [At Borden](#theory-10.34.1-p41) the first was never more than 1%. The second was 26% as the mean of the individual increases and 5.8% as the increase of the mean flux.
8. State the counting error and the finite-record error separately. Take [the counting noise out of the scatter](#theory-10.34.1-p55) before you calculate the second, and multiply both errors by the correction of step 6. Average signed fluxes over enough half-hours. If the range from step 6 is wider than the random error of that average, do not rest the result on an assumed eddy time and response. Measure the cospectrum or the response instead. Report how many half-hours you rejected, and when. The average covers only the ones you kept.
9. Add the storage below the sensor, over the same half-hours as the flux. Calculate it from the original record, not the one with the line removed. Take the rate of change from the slope of the fitted line, or from the difference between the means of the half-hours before and after, divided by the one hour between them. Multiply the rate by the height of the sensor, or use a profile if you have one. [Its error](#theory-10.34.2-p28) in our case is 0.6 cm⁻³ m s⁻¹ for one half-hour with the fitted line. Call the result the net source below the sensor. Call it a surface exchange only if you can show that formation, growth, coagulation, advection and settling are small.

| What you measured | What it establishes | What is still missing |
| --- | --- | --- |
| Mean concentration at one height | How many particles are in the air there | Any flux, even its direction |
| Fast concentration and fast vertical wind, as recorded | A covariance through the sensor height, too small in size on average if the counter is late or slow | Delay, response and random errors |
| The same, shifted and corrected, one half-hour of steady turbulence | The turbulent flux at the sensor, here to about ±42% with the slow counter and any drift removed as a line | More half-hours |
| Many such half-hours with errors stated | The mean turbulent flux through the sensor height, over the half-hours you kept only | Storage below the sensor, and a report of the rejected hours. [At Borden](#theory-10.34.2-p9) the filter changed the mean storage |
| The same, plus the concentration trend below | The net source of everything below the sensor, if the turbulence is steady, the site is uniform and settling is negligible | Formation, growth and coagulation in the air, and the split between emission and deposition |
| All of these plus an independent collector or budget over the same ground | A test of the deposition itself | We found no such paired data for particles |

<a id="theory-10.34.2-p24"></a>
Three questions to check yourself. The answers follow.

1. The mean is 2000 cm⁻³ and the flux +6 cm⁻³ m s⁻¹. What is the deposition velocity, and which way do particles go?
2. The eddy time is 10 s and the response time 3 s, and you shift by the line delay alone. What part of the flux is kept, and what is the correction?
3. A slow counter with a response time of 1 s stands at 10 m over grass, in a wind of 3.7 m s⁻¹, where the eddy time is 5 s. At the line delay it records a covariance of −2.5 cm⁻³ m s⁻¹. The mean is 2000 cm⁻³ and falls by 5% per hour. What are the flux, the storage and the net source below the sensor? Is that the deposition?

<a id="theory-10.34.2-p25"></a>
The answers are these. (1) −3 mm s⁻¹. The flux is upward, so a negative deposition velocity is not deposition. (2) $10/13=0.77$, so multiply by 1.30. (3) The part kept is $5/6$, so the flux is $-2.5\times1.20=-3.0$ cm⁻³ m s⁻¹. The storage is $10\times(-100/3600)=-0.28$, and the net source is −3.28. The net removal velocity is 1.64 mm s⁻¹, where the flux alone suggests 1.5. It is not the deposition alone, because emission and changes in the air are in it too.

### Can a concentration record establish a surface flux?

> Not alone. A mean concentration fits any flux. Record concentration and vertical wind at one point, both fast enough for the eddies, and their covariance gives the turbulent flux through that height, once losses are corrected and random errors averaged down. Add the storage below and you have the net source below the sensor, if the turbulence is steady, the site uniform and settling negligible. If little forms, grows or merges there, this is emission minus deposition, not deposition alone.

<a id="theory-10.34.2-p15"></a>
Our tower is synthetic. The losses rest on an exponential model with one eddy time, for neutral or unstable air, and the finite-record error rests on the scatter we assumed. They show how the errors scale, not how large they are at your site. There is also a gap in the evidence. None of the sources we used pairs a particle covariance flux with an independent collector or surface budget over the same ground, so we cannot say how well the whole procedure recovers true deposition. One tower sees one patch of land. To know whether many instruments in many places agree, and how to keep them in agreement, we need [sensor networks and field calibration](sensor-calibration.md#theory-10.35-p1).

[Part IV opening and symbols](../parts/observations-remote-sensing/index.md) · [Index for Part IV](../parts/observations-remote-sensing/subject-index.md)

## Sources

<a id="sp"></a>
[1] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). Pp. 829–830, Eq. 19.1. P. 850, §19.6.1.4. P. 851, §19.7. Return to [the method](#theory-10.34.1-p3), [deposition velocity](#theory-10.34.1-p4), [the signs](#theory-10.34.1-p6), [low sensors](#theory-10.34.1-p21), [flux and height](#theory-10.34.2-p1) or [the fetch](#theory-10.34.2-p26).

<a id="gordon"></a>
[2] M. Gordon, R. M. Staebler, J. Liggio, A. Vlasenko, S.-M. Li and K. Hayden (2011). Aerosol flux measurements above a mixed forest at Borden, Ontario. *Atmospheric Chemistry and Physics* 11, 6773–6786. [doi:10.5194/acp-11-6773-2011](https://doi.org/10.5194/acp-11-6773-2011). Pp. 6774–6779, Eqs. 2, 3 and 8–10, Fig. 6. Pp. 6783–6784. Return to [exchange velocity](#theory-10.34.1-p6), [the tube](#theory-10.34.1-p24), [the finite-record error](#theory-10.34.1-p32), [site, filters and corrections](#theory-10.34.1-p41), [significant fluxes](#theory-10.34.1-p43), [the balance](#theory-10.34.2-p2), [long averages](#theory-10.34.2-p20), [the profile below](#theory-10.34.2-p8) or [the net source](#theory-10.34.2-p9).

<a id="peltola"></a>
[3] O. Peltola, T. Aslan, A. Ibrom, E. Nemitz, Ü. Rannik and I. Mammarella (2021). The high-frequency response correction of eddy covariance fluxes – Part 1: An experimental approach and its interdependence with the time-lag estimation. *Atmospheric Measurement Techniques* 14, 5071–5088. [doi:10.5194/amt-14-5071-2021](https://doi.org/10.5194/amt-14-5071-2021). Abstract, p. 5071. Pp. 5073–5074, §2.2 and Eqs. 3–5 and 10. Pp. 5080 and 5083–5084. Gas systems. Return to [heights above a forest](#theory-10.34.1-p48), [finding the delay](#theory-10.34.1-p13), [the transfer function](#theory-10.34.1-p20) or [the shift and its correction](#theory-10.34.1-p25).

<a id="massman"></a>
[4] W. J. Massman (2000). A simple method for estimating frequency response corrections for eddy covariance systems. *Agricultural and Forest Meteorology* 104, 185–198. [Free copy from the US Forest Service](https://research.fs.usda.gov/treesearch/48429). P. 189, Eq. 7, which reproduces a formula by Horst (1997), and p. 190, Eq. 8. Flat terrain. Return to [the eddy time](#theory-10.34.1-p48), [stable air](#theory-10.34.1-p53), [wind and height](#theory-10.34.1-p21) or [the cospectral model](#theory-10.34.1-p23).

<a id="norris"></a>
[5] S. J. Norris, I. M. Brooks, G. de Leeuw, M. H. Smith, M. Moerman and J. J. N. Lingard (2008). Eddy covariance measurements of sea spray particles over the Atlantic Ocean. *Atmospheric Chemistry and Physics* 8, 555–563. [doi:10.5194/acp-8-555-2008](https://doi.org/10.5194/acp-8-555-2008). P. 557. Return to [measured delays](#theory-10.34.1-p24).

<a id="wehner"></a>
[6] B. Wehner, H. Siebert, M. Hermann, F. Ditas and A. Wiedensohler (2011). Characterisation of a new Fast CPC and its application for atmospheric particle measurements. *Atmospheric Measurement Techniques* 4, 823–833. [doi:10.5194/amt-4-823-2011](https://doi.org/10.5194/amt-4-823-2011). P. 829, Eq. 3. The mixing times are quoted there from earlier work. Return to [measured response times](#theory-10.34.1-p24).

<a id="schmidt"></a>
[7] A. Schmidt and O. Klemm (2008). Direct determination of highly size-resolved turbulent particle fluxes with the disjunct eddy covariance method and a 12-stage electrical low pressure impactor. *Atmospheric Chemistry and Physics* 8, 7405–7417. [doi:10.5194/acp-8-7405-2008](https://doi.org/10.5194/acp-8-7405-2008). P. 7409, Eq. 4, and p. 7410. The paper credits the formula to Buzorius et al. (2003). The short form on this page is our reduction. Return to [counting error](#theory-10.34.1-p27).

<a id="armcpc"></a>
[8] A. Singh and C. Kuang (2024). *Condensation Particle Counter (CPC) Instrument Handbook*. DOE/SC-ARM-TR-145. [Handbook at ARM](https://www.arm.gov/publications/tech_reports/handbooks/cpc_handbook.pdf). §7.3, pp. 6–7. Return to [the flow](#theory-10.34.1-p27).

<a id="dust"></a>
[9] C. González-Flórez, M. Klose, A. Alastuey, S. Dupont, J. Escribano, V. Etyemezian, A. Gonzalez-Romero, Y. Huang, K. Kandler, G. Nikolich, A. Panta, X. Querol, C. Reche, J. Yus-Díez and C. Pérez García-Pando (2023). Insights into the size-resolved dust emission from field measurements in the Moroccan Sahara. *Atmospheric Chemistry and Physics* 23, 7177–7212. [doi:10.5194/acp-23-7177-2023](https://doi.org/10.5194/acp-23-7177-2023). P. 7184, Eq. 12. Return to [dust](#theory-10.34.2-p21).

<a id="katata"></a>
[10] G. Katata (2014). Fogwater deposition modeling for terrestrial ecosystems: A review of developments and measurements. *Journal of Geophysical Research: Atmospheres* 119, 8137–8159. [doi:10.1002/2014JD021669](https://doi.org/10.1002/2014JD021669). P. 8149, which reports the factor from Eugster et al. (2006). Return to [fog](#theory-10.34.2-p22).

<a id="ecor"></a>
[11] R. C. Sullivan, S. Pal and D. R. Cook (2026). *Eddy Correlation Flux Measurement System (ECOR) Instrument Handbook*. DOE/SC-ARM-TR-333. [Record at OSTI](https://www.osti.gov/biblio/3029654). Pp. 4 and 6–7, §§4.1–4.2. Return to [gas and heat](#theory-10.34.2-p23).

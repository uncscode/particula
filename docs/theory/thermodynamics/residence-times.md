---
theorySection: true
theorySymbols:
  V: local-gas-volume@theory-1.2.1-p2
  Q: local-airflow@theory-1.2.1-p4
  m: local-mass@theory-1.2.1-p2
  ρ: local-mass-concentration@theory-1.2.1-p4
  S: local-source-rate@theory-1.2.1-p3
  λ: local-transfer-rate@theory-1.2.1-p5
  t: local-elapsed-time@theory-1.2.2-p2
  τ: local-residence-time@theory-1.2.3-p1
  γ: local-decay-rate@theory-1.2.3-p6
description: Balance a tracer between room air, exhaust and a surface that gives it back, then predict how fast the air clears after the source stops.
---

# 1.2 Trace constituents, sources and residence times

<a id="theory-1.2"></a>
<a id="theory-1.2-fig1"></a>
![Two ventilated rooms each hold 100 micrograms of tracer in the air with the source off. The clean sofa holds none and the loaded sofa holds 50 micrograms. The airborne mass falls to 1/e of its starting amount, about 36.8 percent, in 0.775 hours beside the clean sofa and in 1.322 hours beside the loaded one.](../../images/residence-times/toc.svg)

<a id="theory-1.2-p1"></a>
Two rooms give the same reading on an air monitor. The air in each room holds 100 µg of a *trace constituent*, here a gas too scarce to change the volume or flow of the air around it. We call it the tracer. Clean air flows through each 100 m³ room at a steady 100 m³ h⁻¹. All sources have just stopped. Each exhaust starts by removing 100 µg of tracer per hour, and that rate falls as the air clears. When will 1/e of the starting amount, about 36.8%, be left in the air? We use that mark because a well-mixed box with clean inflow and no loss except exhaust reaches it after 100 µg ÷ 100 µg h⁻¹ = 1 h, its *residence time*. Our rooms take 0.775 h and 1.322 h. The difference is in the sofa, which stands for any surface that can take up a gas and give it back. The first room had only a quick release, so the fabric is still clean and draws tracer from the air. In the second a steady source had loaded the fabric with 50 µg, and some of that returns as the air clears. The rooms, tracer and rates are synthetic, chosen to keep the arithmetic easy to follow.

## Knowledge graph

<a id="theory-1.2-fig2"></a>
<img src="/images/residence-times/graph.svg" width="640" alt="Map of a room after its sources have ended. At the top, a long source, now covered, has left 50 micrograms on a surface, and a brief pulse has left the surface empty. The air holds 100 micrograms either way. A solid outline encloses the air, which has two exits and one return. Tracer leaves through the exhaust or lands on the surface, which can give it back. A dashed outline encloses the air and the surface together and has one exit, the exhaust. After 1 hour the air holds about 45 micrograms after the long source, 29 after the pulse and 37 with no surface." />

<a id="theory-1.2-p2"></a>
Start at the top, where two histories have just ended. At *shutoff*, a lid stops a steady source that has loaded the surface, our sofa, with 50 µg. We assume the brief pulse found it empty. Either way the air holds 100 µg. Now follow the solid arrows, which carry tracer. Tracer lands on the surface and later returns to the air. Both arrows cross the solid outline around the air and stay inside the dashed outline around air and surface together. The exhaust arrow crosses both. The sofa can therefore lower the airborne concentration for a while, yet only the exhaust empties the room. The dotted arrows only link ideas. They lead down to one hour later, when the air holds about 45 µg after the long source and 29 µg after the pulse. With no sofa it would hold 37 µg.

<a id="theory-1.2-p3"></a>
In [§1.1](air-composition.md#theory-1.1.3-p17) we followed a fixed amount of ozone while its volume changed. Here the volume, temperature and pressure stay fixed and the amount changes, so concentration and amount rise and fall together. That section ended by asking how quickly a source must replace what is lost to keep the mass steady. We begin with exhaust as the loss. What adds tracer to this air, and what takes it away?

<a id="theory-1.2.1"></a>
## 1.2.1 Sources and sinks

<a id="theory-1.2.1-p1"></a>
Choose a boundary before naming a source or a sink. Whatever crosses it inward adds to the amount inside, and whatever crosses outward subtracts. Production and destruction inside the boundary count too [[1]](#sp "Seinfeld & Pandis (2016) · §2.1, p. 20, Eq. 2.1 · Mass balance for a stated volume with inflow, outflow, introduction and removal."). Our tracer does not react, which leaves only the crossings to count.

<a id="theory-1.2.1-p2"></a>
Draw the first boundary around the air. It encloses a volume $V=100$ m³ holding a tracer mass $m_\text{air}$. The sofa lies outside this boundary, even though it stands in the room. Its fabric holds a second mass, $m_\text{sofa}$. We write both masses in µg.

<a id="theory-1.2.1-p3"></a>
The source is a patch of flooring, separate from the sofa, with an area of 10 m². Each square metre releases 10 µg every hour. Such a *flux* is an amount per area per time, so multiply by the emitting area to get the source rate, $S=10\times10=100$ µg h⁻¹. Then divide by the air volume to find its effect on the concentration. With no losses, the patch would add $100/100=1$ µg m⁻³ every hour. The area belongs to the patch and the volume to the air.

<a id="theory-1.2.1-p4"></a>
Clean air enters at $Q=100$ m³ h⁻¹ and room air leaves at the same rate. This airflow stays constant. We assume the air is *well mixed*, so the exhaust carries the room’s own concentration, $\rho=m_\text{air}/V$ in µg m⁻³. Multiply that concentration by the airflow to find the mass leaving per hour.

<a id="theory-1.2.1-eq1"></a>
[Equation 1.2.1.1](#theory-1.2.1-eq1) · Tracer carried out by the exhaust

$$
Q\rho=\frac{Q}{V}\,m_\text{air}=\lambda_\text{ex}\,m_\text{air}.
$$

<a id="theory-1.2.1-p5"></a>
The exhaust coefficient $\lambda_\text{ex}=Q/V=1$ h⁻¹ turns the amount in the air into a removal rate. With 100 µg in the air, the exhaust removes 100 µg h⁻¹. When the air holds 50 µg, it removes 50 µg h⁻¹. The rate falls with the amount, so some tracer remains after an hour. (In [§3.3](../properties/drag-inertia-settling.md) the same letter $\lambda$ stands for the mean free path of a gas molecule.)

<a id="theory-1.2.1-p6"></a>
The sofa trades tracer in both directions, and each direction gets its own coefficient. We choose $\lambda_\text{up}=0.5$ h⁻¹ for uptake from the air and $\lambda_\text{re}=1$ h⁻¹ for return from the sofa. Each transfer is proportional to the amount in the reservoir it leaves. The same first approximation has served for carbon moving between large reservoirs [[1]](#sp "Seinfeld & Pandis (2016) · §22.2.2, p. 917, Eq. 22.17 · Exchange flux proportional to the amount in the donor reservoir.") and for smoke gases on indoor surfaces [[2]](#li "Li et al. (2023) · p. 2, Eqs. 1–2 · First-order adsorption to indoor surfaces and desorption from them."). Real fabric can fill up or hold tracer deep inside, and then a constant coefficient no longer describes it.

| Crossing | Rate (µg h⁻¹) | For the air | For the air and sofa together |
| --- | --- | --- | --- |
| Patch emission | $S$ | source | source |
| Exhaust | $\lambda_\text{ex}m_\text{air}$ | sink | sink |
| Uptake by the sofa | $\lambda_\text{up}m_\text{air}$ | sink | internal transfer |
| Return from the sofa | $\lambda_\text{re}m_\text{sofa}$ | source | internal transfer |

<a id="theory-1.2.1-p7"></a>
The last two rows change their meaning with the boundary. If emission continues for a long time, how much tracer ends up in each place?

<a id="theory-1.2.2"></a>
## 1.2.2 Reservoir mass balance

<a id="theory-1.2.2-p1"></a>
Read down the air column of the table, adding each source and subtracting each sink. Then do the same for the sofa. Uptake leaves one account and enters the other, so it appears twice with opposite signs. So does return.

<a id="theory-1.2.2-eq1"></a>
[Equation 1.2.2.1](#theory-1.2.2-eq1) · One balance for each reservoir

$$
\begin{aligned}
\frac{dm_\text{air}}{dt}&=S-\lambda_\text{ex}m_\text{air}-\lambda_\text{up}m_\text{air}+\lambda_\text{re}m_\text{sofa}, \\[4pt]
\frac{dm_\text{sofa}}{dt}&=\lambda_\text{up}m_\text{air}-\lambda_\text{re}m_\text{sofa}.
\end{aligned}
$$

<a id="theory-1.2.2-p2"></a>
Here $t$ is elapsed time in hours. With the source off, these are the equations Li and colleagues used for smoke gases that indoor surfaces take up and release [[2]](#li "Li et al. (2023) · p. 2, Eqs. 1–2 · Ventilation, adsorption and desorption with the source off."). They wrote both amounts per volume of room air. Multiplying by the fixed volume turns theirs into ours, and the source $S$ is our addition. Add the two lines and the sofa exchange cancels.

<a id="theory-1.2.2-eq2"></a>
[Equation 1.2.2.2](#theory-1.2.2-eq2) · Air and sofa together

$$
\frac{d}{dt}\left(m_\text{air}+m_\text{sofa}\right)=S-\lambda_\text{ex}m_\text{air}.
$$

<a id="theory-1.2.2-p3"></a>
Leave the patch emitting until nothing changes. The combined balance then needs the exhaust to match the source, which happens at 100 µg in the air. The sofa keeps collecting until return matches uptake, at 50 µg.

<details class="theory-proof">
<summary>Show full derivation · The steady amounts in air and sofa</summary>

<a id="theory-1.2.2-p4"></a>
At steady state both time derivatives are zero. Start with [Equation 1.2.2.2](#theory-1.2.2-eq2), where the sofa terms have already cancelled, and solve for the mass in the air.

<a id="theory-1.2.2-eq3" tabindex="-1"></a>
[Equation 1.2.2.3](#theory-1.2.2-eq3) · Steady mass in the air

$$
\begin{aligned}
0&=S-\lambda_\text{ex}m_\text{air}, \\[4pt]
m_\text{air}&=\frac{S}{\lambda_\text{ex}}=\frac{100}{1}=100.
\end{aligned}
$$

<a id="theory-1.2.2-p5"></a>
Put this mass into the second line of [Equation 1.2.2.1](#theory-1.2.2-eq1), again with a zero derivative.

<a id="theory-1.2.2-eq4" tabindex="-1"></a>
[Equation 1.2.2.4](#theory-1.2.2-eq4) · Steady mass in the sofa

$$
\begin{aligned}
0&=\lambda_\text{up}m_\text{air}-\lambda_\text{re}m_\text{sofa}, \\[4pt]
m_\text{sofa}&=\frac{\lambda_\text{up}}{\lambda_\text{re}}\,m_\text{air}\\[4pt]
&=\frac{0.5}{1}\times100=50.
\end{aligned}
$$

<a id="theory-1.2.2-p6"></a>
Both masses are in µg. Neither exchange coefficient appears in [Equation 1.2.2.3](#theory-1.2.2-eq3), so the steady air is the same with or without the sofa.

</details>

<a id="theory-1.2.2-p7"></a>
With 100 µg in the air and 50 µg on the sofa, uptake and return each run at 50 µg h⁻¹ and cancel. The air reads exactly as it would with no sofa.

<a id="theory-1.2.2-p8"></a>
This also answers the question from §1.1. To keep the mass steady, the source must match everything permanently lost. Here that is the 100 µg h⁻¹ in the exhaust. If a [reaction](../chemistry/reaction-kinetics.md#theory-2.1.2) also destroyed airborne tracer with a coefficient of 0.5 h⁻¹, it would remove another 50 µg h⁻¹ at 100 µg, and the source would have to supply 150 µg h⁻¹. The 50 µg on the fabric changes neither answer, and an air monitor cannot see it. Will it matter when we seal the patch under a lid?

<a id="theory-1.2.3"></a>
## 1.2.3 Residence time and e-folding time

<a id="theory-1.2.3-p1"></a>
A first guess for the time to reach $1/e$ uses only what the monitor and the exhaust show, 100 µg ÷ 100 µg h⁻¹ = 1 h. A residence time $\tau$ divides the amount inside a boundary by the rate at which it leaves [[1]](#sp "Seinfeld & Pandis (2016) · §2.1, p. 20, Eqs. 2.3–2.4 · Amount divided by removal plus outflow, or by supply at steady state."). The answer depends on the boundary and on the departures we count, so the steady room offers three.

| Amount ÷ departure rate | Time (h) | Average time for a newly emitted molecule |
| --- | ---: | --- |
| Air ÷ (exhaust + uptake), 100 ÷ 150 | 0.667 | One visit to the air, ended by the exhaust or the sofa |
| Air ÷ exhaust, 100 ÷ 100 | 1.000 | All visits to the air added together, until the exhaust takes the molecule |
| (Air + sofa) ÷ exhaust, 150 ÷ 100 | 1.500 | The whole stay in the room, including time on the sofa |

<a id="theory-1.2.3-p2"></a>
The first row counts every way out of the air, so it is the residence time of the tracer in the air. The middle row leaves out uptake. When does it also tell us how fast the air clears? Remove the sofa, stop the source and keep the supply air clean. In this *air only* room the exhaust is the one remaining term. It removes tracer in proportion to the amount left, so that amount decays exponentially [[1]](#sp "Seinfeld & Pandis (2016) · §25.2.1, p. 1016, Eqs. 25.7–25.8 · Box solution with emission and background air. We set both to zero.").

<a id="theory-1.2.3-eq1"></a>
[Equation 1.2.3.1](#theory-1.2.3-eq1) · One box after the source stops

$$
\begin{aligned}
m_\text{air}(t)&=m_\text{air}(0)\,e^{-t/\tau}, \\[4pt]
\tau&=\frac{m_\text{air}}{\lambda_\text{ex}m_\text{air}}=\frac{V}{Q}.
\end{aligned}
$$

<a id="theory-1.2.3-p3"></a>
After one residence time, $1/e$ of the tracer is left. After two, $1/e^2$ or about 14% is left. The time to fall by each factor of $e$ is the *e-folding time*. It equals the residence time in one well-mixed box with clean supply air, no other input and a constant loss coefficient. Particula covers this case. Its [dilution guide](../../guide/processes/dilution.md#convert-a-chamber-flow-reading-to-a-dilution-coefficient) turns a chamber’s airflow into the same coefficient, in SI units.

```python
import numpy as np
import particula as par

room_volume = 100.0  # m³
ventilation_flow = 100.0 / 3600.0  # m³/s
initial_air_mass = 100.0  # µg
elapsed_time = 3600.0  # s

dilution_coefficient = par.dynamics.get_volume_dilution_coefficient(
    volume=room_volume, input_flow_rate=ventilation_flow
)  # 1/s
remaining_air_mass = initial_air_mass * np.exp(
    -dilution_coefficient * elapsed_time
)
print(f"residence time: {1 / dilution_coefficient / 3600:.3f} h")
print(f"left in the air after 1 h: {remaining_air_mass:.2f} µg")
```

```text
residence time: 1.000 h
left in the air after 1 h: 36.79 µg
```

<a id="theory-1.2.3-p4"></a>
Clean supply air matters here. Suppose the supply begins to carry 0.4 µg m⁻³ at the moment the source stops. It brings in 40 µg h⁻¹, and the air levels off at 40 µg. The amount never reaches the 36.8 µg that marks $1/e$. Its excess over 40 µg still falls to $1/e$ in 1 h. So measure the supply air first. If the tracer it brings is steady, time the excess over that floor.

### Put the sofa back

<a id="theory-1.2.3-p5"></a>
Now compare two histories with the same 100 µg in the air at $t=0$ and no input afterwards. In the *pulse*, the tracer has just been released all at once beside a clean sofa. At *shutoff*, the patch has emitted until steady and is then sealed under a lid, leaving 50 µg on the sofa. [Equation 1.2.2.1](#theory-1.2.2-eq1) with $S=0$ governs both.

<a id="theory-1.2.3-eq2"></a>
[Equation 1.2.3.2](#theory-1.2.3-eq2) · Air mass in µg, with $t$ in hours

$$
\begin{aligned}
\text{pulse}\quad m_\text{air}&=\tfrac{100}{3}\,e^{-t/2}+\tfrac{200}{3}\,e^{-2t}, \\
\text{shutoff}\quad m_\text{air}&=\tfrac{200}{3}\,e^{-t/2}+\tfrac{100}{3}\,e^{-2t}.
\end{aligned}
$$

<details class="theory-proof">
<summary>Show full derivation · Two decay rates and two starting mixtures</summary>

<a id="theory-1.2.3-p6"></a>
Look for a solution in which air and sofa fade together, both proportional to $e^{-\gamma t}$ with one decay rate $\gamma$ in h⁻¹. Each time derivative becomes a factor $-\gamma$. Put this into [Equation 1.2.2.1](#theory-1.2.2-eq1) with $S=0$ and collect terms.

<a id="theory-1.2.3-eq3" tabindex="-1"></a>
[Equation 1.2.3.3](#theory-1.2.3-eq3) · Conditions on a shared decay

$$
\begin{aligned}
(\lambda_\text{ex}+\lambda_\text{up}-\gamma)\,m_\text{air}&=\lambda_\text{re}m_\text{sofa}, \\
(\lambda_\text{re}-\gamma)\,m_\text{sofa}&=\lambda_\text{up}m_\text{air}.
\end{aligned}
$$

<a id="theory-1.2.3-p7"></a>
Multiply the two lines together and divide out the masses, which are both nonzero because uptake and return link them. Expand the product, and the terms $\lambda_\text{up}\lambda_\text{re}$ cancel.

<a id="theory-1.2.3-eq4" tabindex="-1"></a>
[Equation 1.2.3.4](#theory-1.2.3-eq4) · The two decay rates

$$
\begin{aligned}
&(\lambda_\text{ex}+\lambda_\text{up}-\gamma)(\lambda_\text{re}-\gamma)\\
&\qquad=\lambda_\text{up}\lambda_\text{re}, \\[4pt]
&\gamma^2-(\lambda_\text{ex}+\lambda_\text{up}+\lambda_\text{re})\,\gamma\\
&\qquad+\lambda_\text{ex}\lambda_\text{re}=0, \\[4pt]
&\gamma^2-2.5\,\gamma+1=0,\\
&(\gamma-0.5)(\gamma-2)=0.
\end{aligned}
$$

<a id="theory-1.2.3-p8"></a>
The slow rate is 0.5 h⁻¹ and the fast rate is 2 h⁻¹. The second line of [Equation 1.2.3.3](#theory-1.2.3-eq3) gives the sofa term that goes with each. It is $0.5/(1-0.5)=1$ times the air term for the slow part and $0.5/(1-2)=-0.5$ times for the fast part. The minus sign belongs to one term of a sum. Only the sum is a physical mass, and it stays at or above zero. Call the two air amplitudes $m_\text{slow}$ and $m_\text{fast}$.

<a id="theory-1.2.3-eq5" tabindex="-1"></a>
[Equation 1.2.3.5](#theory-1.2.3-eq5) · Both reservoirs as a slow and a fast part

$$
\begin{aligned}
m_\text{air}(t)&=m_\text{slow}\,e^{-t/2}+m_\text{fast}\,e^{-2t}, \\
m_\text{sofa}(t)&=m_\text{slow}\,e^{-t/2}-\tfrac12\,m_\text{fast}\,e^{-2t}.
\end{aligned}
$$

<a id="theory-1.2.3-p9"></a>
Set $t=0$ and subtract the second line from the first. That isolates the fast amplitude, and the slow one is what remains of the starting air.

<a id="theory-1.2.3-eq6" tabindex="-1"></a>
[Equation 1.2.3.6](#theory-1.2.3-eq6) · Amplitudes from the starting amounts

$$
\begin{aligned}
m_\text{fast}&=\tfrac23\left[m_\text{air}(0)-m_\text{sofa}(0)\right], \\
m_\text{slow}&=m_\text{air}(0)-m_\text{fast}.
\end{aligned}
$$

<a id="theory-1.2.3-p10"></a>
The pulse starts with 100 and 0 µg, so the fast amplitude is 200/3 µg and the slow one 100/3 µg. The shutoff starts with 100 and 50 µg, which swaps them. Only the starting sofa mass differs. To find where the air reaches $100/e$, let $y=e^{-t/2}$, so that $e^{-2t}=y^4$. The pulse satisfies $y+2y^4=3/e$ and the shutoff $2y+y^4=3/e$. Solving numerically gives $y=0.6789$ and $y=0.5163$. Then $t=-2\ln y$, taken before rounding $y$, returns 0.775 and 1.322 h.

</details>

<a id="theory-1.2.3-p11"></a>
Both rooms contain the same two decays, with e-folding times of 0.5 h and 2 h. The fast one closes the gap between the air and sofa amounts, which for our coefficients shrinks to $1/e$ in 0.5 h. Once the two amounts are nearly equal, only about half of the tracer is airborne, where the exhaust can remove it. Air and sofa then drain together at half the exhaust coefficient, with an e-folding time of 2 h. The starting sofa decides how much of each decay the air receives. A clean sofa puts two thirds of the air mass into the fast part. A loaded sofa puts two thirds into the slow part. On the logarithmic axis below, a single exponential is straight and a mixture bends.

<a id="theory-1.2.3-fig1"></a>
<img src="/images/residence-times/plot.svg" width="430" alt="Line plot of tracer mass in air on a logarithmic scale against hours after input ends. The air in each room starts with 100 micrograms. The pulse room, whose sofa starts empty, first falls to 100/e, or 36.8 micrograms, at 0.775 hours. The air only room gets there at 1.000 hour and the shutoff room, with 50 micrograms on its sofa at the start, at 1.322 hours. A hollow marker at 2.01 hours shows where the pulse curve crosses above the straight air only line." />

[**Figure 1.2.3.1.**](#theory-1.2.3-fig1) Tracer mass in 100 m³ of air after all input stops, calculated from [Equations 1.2.3.1](#theory-1.2.3-eq1) and [1.2.3.2](#theory-1.2.3-eq2). “Stored” is the tracer on the sofa at the start. Filled markers show where each curve reaches $100/e\approx36.8$ µg. The hollow marker shows where pulse and air only are equal, at 2.01 h. The vertical axis is logarithmic and starts at 2.5 µg. All values are synthetic.

<a id="theory-1.2.3-p12"></a>
Follow the shutoff first. At the start its air loses 100 µg h⁻¹, just like the air only room, because uptake and return still cancel. Then the tracer leaves the air faster than it leaves the sofa, and return gets ahead. After 1 h the sofa takes up 22.5 µg h⁻¹ and returns 38.2. That net 15.7 µg h⁻¹ replaces about a third of what the exhaust removes, and the curve bends.

<a id="theory-1.2.3-p24"></a>
The pulse begins the other way. Its clean sofa takes up 50 µg h⁻¹ and returns nothing, so the air loses 150 µg h⁻¹. At about 0.92 h return catches up with uptake, then overtakes it. At that point the pulse room still has the least tracer in the air. It was also the first to reach $1/e$. Yet it draws level with the air only room at 2.01 h and holds more from then on.

| 2 h after the start (µg) | Pulse, clean sofa | Shutoff, loaded sofa |
| --- | ---: | ---: |
| In the air | 13.48 | 25.14 |
| On the sofa | 11.65 | 24.22 |
| Carried out by the exhaust | 74.86 | 100.64 |
| Total, from unrounded values | 100.00 | 150.00 |

<a id="theory-1.2.3-p13"></a>
Every microgram is accounted for. The exhaust has carried more out of the shutoff room, which still has more in its air. The 1 h ratio also keeps its meaning in the pulse. All 100 µg must eventually leave through the exhaust, and its coefficient is 1 h⁻¹. Each microgram therefore spends an average of 1 h airborne. Some of that hour comes after a stay on the sofa.

### Which decay time would we report?

<a id="theory-1.2.3-p14"></a>
Suppose we fit one exponential to these curves. The answer depends on when we look. For each window we took 201 evenly spaced times, both ends included, and fitted a straight line to $\ln[m_\text{air}(t)/m_\text{air}(0)]$ by unweighted least squares with a free intercept. The fitted time is $-1$ divided by the slope. The first row is a crossing time, with no fit.

| Time (h) | Pulse | Air only | Shutoff |
| --- | ---: | ---: | ---: |
| First reaches $1/e$ | 0.775 | 1.000 | 1.322 |
| Fit from 0 to 1 h | 0.813 | 1.000 | 1.259 |
| Fit from 4 to 8 h | 1.997 | 1.000 | 1.999 |

<a id="theory-1.2.3-p15"></a>
An early fit mixes both decays and remembers how the room began. Between 4 and 8 h, beyond the right edge of the figure, both sofa rooms give close to 2 h. Air and sofa then hold nearly equal amounts, so all the tracer in the room divided by the exhaust rate is also about 2 h. In the steady room the sofa held half as much as the air, and the same ratio was 1.5 h. State the window with any fitted time.

<a id="theory-1.2.3-p16"></a>
A test house filled with wood smoke showed a similar bend. The signal for one smoke gas, C₆H₆O₃, at first fell faster than an inert tracer and later fell more slowly [[2]](#li "Li et al. (2023) · p. 2, Results, and p. 3, Fig. 1B · Normalized decay of C6H6O3 and the inert tracer SF6, and the authors’ explanation."). The authors attribute this to surfaces that took up the gas and then released it. Our coefficients were chosen by hand and were not fitted to that house.

### Change the starting sofa

<a id="theory-1.2.3-p17"></a>
Before running the next block, predict what happens if the sofa starts with 100 µg, twice its steady load. What is the gap between air and sofa then? Particula’s dilution covers only the exhaust, so this teaching code integrates both balances with SciPy and uses none of the formulas above. It reports the first crossing within 8 h or tells you if there was none in that window.

```python
import numpy as np
from scipy.integrate import solve_ivp

room_volume = 100.0  # m³
ventilation_flow = 100.0  # m³/h, clean air in and room air out
uptake_rate = 0.5  # 1/h, air to sofa
return_rate = 1.0  # 1/h, sofa to air
initial_air_mass = 100.0  # µg


def mass_change(time, masses):
    air_mass, sofa_mass = masses  # µg
    exhaust = ventilation_flow / room_volume * air_mass
    net_uptake = uptake_rate * air_mass - return_rate * sofa_mass
    return [-exhaust - net_uptake, net_uptake]


def reaches_one_over_e(time, masses):
    return masses[0] - initial_air_mass / np.e


for initial_sofa_mass in (0.0, 50.0, 100.0):  # µg
    solution = solve_ivp(
        mass_change,
        (0.0, 8.0),  # h
        [initial_air_mass, initial_sofa_mass],
        events=reaches_one_over_e,
        rtol=1e-9,
        atol=1e-9,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    if not solution.t_events[0].size:
        print(f"{initial_sofa_mass:5.1f} µg on sofa: no crossing in 8 h")
        continue
    crossing_time = solution.t_events[0][0]
    print(f"{initial_sofa_mass:5.1f} µg on sofa: {crossing_time:.3f} h")
```

```text
  0.0 µg on sofa: 0.775 h
 50.0 µg on sofa: 1.322 h
100.0 µg on sofa: 2.000 h
```

<a id="theory-1.2.3-p18"></a>
The air and its exhaust start out identical in all three runs, and the crossing moves from 0.775 to 2.000 h. With 100 µg in each reservoir there is no gap to close, so the fast part vanishes and the room follows a single 2 h decay from the start. We can even choose a starting load (about 24.03 µg) so the air reaches $100/e$ in 1.000 h, just as in the air only room, although the curve bends. One crossing time therefore cannot show that a decay is a single exponential.

<a id="theory-1.2.3-p25"></a>
If the fabric never gave the tracer back, uptake would remove it from the air for good. The airborne mass would decay at 1.5 h⁻¹ and reach $1/e$ of its initial value in 0.667 h. Of every 3 µg lost from the air, 1 µg would stay on the sofa and 2 µg would leave through the exhaust. Return is what makes the long tail.

### Could something else draw the same curve?

<a id="theory-1.2.3-p19"></a>
Yes. Take the air only room and add a faint source that nobody noticed. Let it emit at the net rate at which our sofa returned tracer during the shutoff.

<a id="theory-1.2.3-eq7"></a>
[Equation 1.2.3.7](#theory-1.2.3-eq7) · A hidden source in µg h⁻¹ that mimics the sofa

$$
\begin{aligned}
S_\text{hidden}(t)&=\lambda_\text{re}m_\text{sofa}-\lambda_\text{up}m_\text{air}\\[4pt]
&=\tfrac{100}{3}\left(e^{-t/2}-e^{-2t}\right).
\end{aligned}
$$

<a id="theory-1.2.3-p20"></a>
This source starts at zero, peaks at 15.7 µg h⁻¹ after 0.92 h and fades. The air balance receives the same input either way, so the two air curves agree at every instant. Even a perfect air record could not tell them apart. What would you measure? Start with the tracer on the sofa, at shutoff and again later. In our model it falls from 50 to 24.2 µg in 2 h. Measure the supply air and the seal on the patch too, since either could hide a source. Poor mixing can also bend a decay, so sample more than one place.

### From a room to the atmosphere

<a id="theory-1.2.3-p21"></a>
Carbon dioxide shows the same difference between one visit to the air and the time an added amount takes to clear. A preindustrial budget holds 612 Pg of carbon in the atmosphere (1 Pg is 10¹⁵ g) and sends 176 Pg to land and ocean each year. The ratio is 3.5 years [[1]](#sp "Seinfeld & Pandis (2016) · §22.2.3, p. 921, with Fig. 22.8, p. 916 · Preindustrial atmospheric carbon divided by its gross outflow, after Schmitz (2002)."). That is the average length of one visit to the air, like the 0.667 h in our room. Land and ocean send carbon back, so an *added* amount lingers far longer [[3]](#wh "Wallace & Hobbs (2006) · p. 156, Box 5.1 and p. 453 · Carbon exchange shortens a single visit relative to the adjustment of the atmospheric excess."). In a separate comparison of carbon cycle models, 100 Pg of carbon was added to a background of 389 parts per million of CO₂. After 100 years, the atmosphere still held more carbon than in a run without the addition. That excess averaged about 41% of the added carbon, with a spread across models of ±13 percentage points (two standard deviations) [[4]](#joos "Joos et al. (2013) · Abstract, p. 2793, §4.1 and Eq. 11, p. 2801, and Table 5, p. 2803 · Pulse size, background, fitted fraction and spread."). Decay with an e-folding time of 3.5 years would have left essentially none. The 3.5 years describe one visit by a molecule. The 41% describes the excess that remains a century later.

### What the ratio could not tell us

<a id="theory-1.2.3-p22"></a>
Return to the two rooms. Dividing 100 µg by 100 µg h⁻¹ gave 1 h for the total time a molecule spends in the air. It also predicts the fall to $1/e$ in one well-mixed box once all sources stop, provided the supply air is clean, the loss coefficient stays constant and the exhaust is the only exit. The clean sofa added a second exit from the air and hurried the early fall. The loaded sofa gave tracer back and slowed it. The air reading at the start gave no warning of either. Once tracer can return, we need the exchange coefficients and both starting amounts to predict the curve.

> Name the boundary and the departures you counted. Before using a residence time to predict a decay, check that the source has stopped, test the supply air and find out what the surfaces hold.

<a id="theory-1.2.3-p23"></a>
Our tracer stayed the same molecule as it moved between the air and the sofa. Sulfur and carbon can change their chemical form on the way. How do we keep one account when the molecule changes and the element remains? The next section, [§1.3](elemental-budgets.md), follows elements through their reservoirs.

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="sp"></a>
[1] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). §2.1, p. 20, Eqs. 2.1 and 2.3–2.4, §22.2.2, p. 917, Eq. 22.17, §22.2.3, p. 921, with Fig. 22.8, p. 916, and §25.2.1, p. 1016, Eqs. 25.7–25.8. Return to [the mass balance](#theory-1.2.1-p1), [proportional exchange](#theory-1.2.1-p6), [the residence time](#theory-1.2.3-p1), [one-box decay](#theory-1.2.3-p2) or [the carbon budget](#theory-1.2.3-p21).

<a id="li"></a>
[2] Jienan Li, Michael F. Link, Shubhrangshu Pandit, Marc H. Webb and colleagues (2023). “The persistence of smoke VOCs indoors: Partitioning, surface cleaning, and air cleaning in a smoke-contaminated house.” *Science Advances* 9(41), eadh8263. [doi:10.1126/sciadv.adh8263](https://doi.org/10.1126/sciadv.adh8263), [open copy](https://pmc.ncbi.nlm.nih.gov/articles/PMC10575580/). Results and Eqs. 1–2, p. 2, and Fig. 1B, p. 3. Return to [the exchange law](#theory-1.2.1-p6), [the two balances](#theory-1.2.2-p2) or [the test house](#theory-1.2.3-p16).

<a id="wh"></a>
[3] John M. Wallace and Peter V. Hobbs (2006). *Atmospheric Science: An Introductory Survey*, 2nd ed. Academic Press. [ISBN 9780127329512](https://books.google.com/books?vid=ISBN9780127329512). P. 156, Box 5.1 and p. 453. Return to [carbon exchange](#theory-1.2.3-p21).

<a id="joos"></a>
[4] Fortunat Joos and colleagues (2013). “Carbon dioxide and climate impulse response functions for the computation of greenhouse gas metrics: a multi-model analysis.” *Atmospheric Chemistry and Physics* 13, 2793–2825. [doi:10.5194/acp-13-2793-2013](https://doi.org/10.5194/acp-13-2793-2013). Abstract, p. 2793, §4.1 and Eq. 11, p. 2801, and Table 5, p. 2803. [Return to the carbon pulse](#theory-1.2.3-p21).

---
theorySection: true
theorySymbols:
  A: local-room-a@theory-19.3-p1
  B: local-room-b@theory-19.3-p1
  C: local-particle-mass-concentration@theory-19.3.1-p1
  O: local-outdoor-mass-concentration@theory-19.3.1-p1
  V: local-room-volume@theory-19.3.1-p2
  Q: local-outdoor-flow@theory-19.3.1-p2
  P: local-penetration-fraction@theory-19.3.1-p2
  λ: local-air-exchange-rate@theory-19.3.1-p2
  R: local-return-flow@theory-19.3.1-p3
  b: local-bypass-fraction@theory-19.3.1-p3
  η: local-media-efficiency@theory-19.3.1-p3
  f: local-capture-rate@theory-19.3.1-p3
  β: local-non-exhaust-loss-rate@theory-19.3.1-p5
  k: local-total-loss-rate@theory-19.3.1-p5
  q: local-flow-each-way@theory-19.3.2-p1
  t: local-time-since-release-ended@theory-19.3.2-p2
  x: local-excess-mass-concentration@theory-19.3.2-p2
  J: local-net-transfer-rate@theory-19.3.2-p3
  M: local-airborne-excess-mass@theory-19.3.2-p3
  s: local-mass-generation-rate@theory-19.3.2-p4
  U: local-input-rate@theory-19.3.2-p4
  m: local-volume-weighted-mean@theory-19.3.2-p8
  g: local-mixing-rate@theory-19.3.2-p8
  W: local-total-volume@theory-19.3.2-p9
  D: local-concentration-difference@theory-19.3.2-p9
  τ: local-integration-time@theory-19.3.2-p13
  y: local-decay-factor@theory-19.3.2-p18
description: Test whether dust left in one room can supply both the rise in a second room and the mass it loses while filling.
---

# 19.3 Recirculation and connected rooms

<a id="theory-19.3"></a>
<a id="theory-19.3-fig1"></a>
![Air moves both ways between two rooms. More dust leaves A than comes back. B gains airborne dust without any local emission.](../../images/recirculation-connected-rooms/toc.svg)

<a id="theory-19.3-p1"></a>
The dust release in room A has ended. You have just [aired out room B](indoor-chemistry-surface-reservoirs.md#theory-19.2.2-p10), yet its dust concentration starts climbing again. **Could the dust still airborne in A account for the whole rise?**

<a id="theory-19.3-p2"></a>
Take each room’s steady concentration without the release as its own background. In this example A starts 90 µg/m³ above background, or 2,700 µg of excess dust in 30 m³. Assume airing leaves B exactly at its background. If airing leaves it below that level, [recovery alone can produce a rise](#theory-19.3.2-p22). By the time B peaks, it holds 450 µg and has lost another 225 µg locally. **A supplies all 675 µg on balance.**

## Knowledge graph

<a id="theory-19.3-fig2"></a>
<img src="../../images/recirculation-connected-rooms/graph.svg" width="440" alt="B starts at background and rises immediately because A starts 90 µg/m³ above background. At B’s peak 41.59 minutes later, A holds 30 µg/m³ in 30 m³ and B holds 7.5 µg/m³ in 60 m³. Equal flows of 20 cubic metres per hour carry 600 micrograms of excess dust per hour from A and 150 back. The difference matches B’s local loss of 450 micrograms per hour. With 20% bypass and 75% capture by the medium, each local loop captures 60% of the dust it draws in. Outdoor air brings no excess dust. Over the whole rise, net transfer of 675 µg supplies 450 µg retained in B plus 225 µg lost locally.">

<a id="theory-19.3-p3"></a>
Equal volumes of air cross each way, but at B’s peak each cubic metre from A carries four times as much excess dust as one from B. The difference between the two mass flows is 450 µg/h. At that instant B loses dust just as fast. The dashed arrow tracks B’s accumulated losses over the rise, 225 µg in all. Each loop handles one room volume per hour, so capturing 60% per pass contributes 0.6 h⁻¹ to the loss rate. How do gaps around the filter affect that capture?

<a id="theory-19.3.1"></a>
## 19.3.1 Filtered return flow

<a id="theory-19.3.1-p1"></a>
Exhaust and filters act on all the dust in the air. Start with the **total** indoor and outdoor mass concentrations $C$ and $O$ in µg/m³, using the same air-volume basis and [one dry geometric diameter interval](entry-air-exchange.md#theory-19.1.1-p1) including the lower edge and excluding the upper. The dust stays in that interval, with no reactions or release from surfaces. Each filter serves its own room. A separate, untreated opening connects the rooms.

<a id="theory-19.3.1-p2"></a>
To find how fast B loses dust, first follow the air that leaves the building. In a well-mixed room of fixed volume $V$ (m³), outdoor flow $Q$ (m³/h) replaces an equal exhaust flow. A fraction $P$ of the incoming dust mass penetrates the building. Apply the same outdoor balance as in §19.1 to mass in this interval. With exchange rate $\lambda=Q/V$ in h⁻¹, [the outdoor contribution](entry-air-exchange.md#theory-19.1.1-eq1) to the concentration slope is $\lambda(PO-C)$. More outdoor air can raise the slope whenever $PO>C$.

<a id="theory-19.3.1-p3"></a>
A local loop draws $R$ m³/h from the room and returns it to that same room. A fraction $b$ of the flow bypasses the filter untreated. At the operating flow, the medium captures a fraction $\eta$ of the dust reaching it [[1]](#air-cleaning "National Academies (2024) · Ch. 7, pp. 181 and 199 · Recirculation, gaps and removal at operating flow."). Both fractions lie between zero and one. The [filter gap calculation](../clouds/particle-capture-filtration.md#theory-6.7.3-p6) calls the bypass fraction $f$. Here $f$ measures how quickly the loop removes dust from the room. If both branches draw the same concentration and the ducts neither store, shed nor collect dust, the loop contributes $-fC$ to the slope. Its capture rate coefficient in h⁻¹ is

<a id="theory-19.3.1-eq1"></a>
[Equation 19.3.1.1](#theory-19.3.1-eq1)

$$
f=\frac{R}{V}(1-b)\eta.
$$

<details class="theory-proof">
<summary>Show full derivation · Follow one pass through the loop</summary>

<a id="theory-19.3.1-p4"></a>
The loop withdraws $RC$ µg/h. The bypass returns all its dust immediately and the medium passes the fraction $1-\eta$ of its share. Subtract the withdrawal from the two returns to get the net mass rate.

<a id="theory-19.3.1-eq2" tabindex="-1"></a>
[Equation 19.3.1.2](#theory-19.3.1-eq2) · Change in room air due to recirculation

$$
\begin{aligned}
bRC+(1-b)(1-\eta)RC-RC
&= -R(1-b)\eta C \\
&= -VfC.
\end{aligned}
$$

Divide by $V$ to recover the slope contribution with [Equation 19.3.1.1](#theory-19.3.1-eq1). Full bypass or zero capture restores every microgram withdrawn.

</details>

<a id="theory-19.3.1-p5"></a>
Suppose each loop handles one room volume per hour, so $R/V=1$ h⁻¹. Of every 100 µg drawn in, 20 µg bypass the medium. It catches 75% of the remaining 80 µg, so 60 µg stay on the filter and 40 µg return. That gives $f=0.6$ h⁻¹. Count it once in [the non-exhaust loss](entry-air-exchange.md#theory-19.1.1-p3) $\beta=\beta_{\rm other}+f$. Exhaust, filter capture and other losses such as deposition give each room a local loss coefficient $k=\lambda+\beta=0.3+0.6+0.1=1$ h⁻¹. Dust sent to the other room counts separately.

In the [ideal lunar cabin](../airless/lunar-surface-to-cabin-air.md#theory-24.4.2-p32), the filter catches every grain that reaches it. The cabin example follows two losses, filter capture and settling to the floor. It gives both rates per second, while the room balance uses hours.

<a id="theory-19.3.1-p6"></a>
A measured efficiency across the whole assembly already includes bypass. Use it in place of $(1-b)\eta$. A shared duct can carry dust from A to B. Multiply B’s supply flow by the concentration measured at its inlet downstream of the filter. Subtract the return flow drawn from B times the concentration at that pickup. This difference gives the duct’s net contribution to B. A mixed supply alone cannot tell you how much came from A. Repeat the balance for A. The downstream measurement already accounts for filtration in the duct. Omit the local filter term for that same flow.

In the [cleanroom in §18.5](../industry/cleanrooms-and-surface-contamination.md#theory-18.5.2-p10), the assembly efficiency already includes bypass. There the loop removes particles by number and flows are in cubic meters per second. To follow particles onto the wafer, we also need their [deposition speed](../industry/cleanrooms-and-surface-contamination.md#theory-18.5.1-p4).

In our example the rooms share only an untreated opening. What fraction of each room’s volume crosses in an hour?

<a id="theory-19.3.2"></a>
## 19.3.2 Coupled volumes and mixing delays

<a id="theory-19.3.2-p1"></a>
Room B holds twice as much air as A. With $V_A=30$ m³ and $V_B=60$ m³, the local loops draw 30 and 60 m³/h respectively, and outdoor flows are 9 and 18 m³/h. The untreated opening carries a constant $q=20$ m³/h each way, equivalent to two thirds of A’s volume per hour and one third of B’s. Air crosses without delay or particle loss and mixes immediately within each room.

<a id="theory-19.3.2-p2"></a>
Start the clock $t$ in hours when the release ends. To isolate the **excess** $x$ in µg/m³, subtract each room’s concentration without the release from its total concentration at the same time. Match flows, loss coefficients and subsequent inputs in both cases. Outdoor entry $\lambda PO$ then cancels, while exhaust still removes excess dust at rate $\lambda x$ per unit volume. Here the backgrounds are steady, $x_A(0)=90$ and $x_B(0)=0$ µg/m³, and the release never resumes.

<a id="theory-19.3.2-p3"></a>
Subtract the dust coming back from the dust going out of A. The net transfer $J=q(x_A-x_B)$ in µg/h enters B. Add the room masses to get the airborne stock $M=V_Ax_A+V_Bx_B$ in µg. In this special case of a two-zone particle balance [[2]](#two-zones "Du et al. (2012) · §3.3, p. 4644, Eqs. 4–5 · Transient particle inventories with local filtration."), primes denote hourly rates of change.

<a id="theory-19.3.2-eq1"></a>
[Equation 19.3.2.1](#theory-19.3.2-eq1) · Excess mass rates in µg/h

$$
\begin{aligned}
V_A x_A' &= -k_A V_A x_A-J,\\
V_B x_B' &= -k_B V_B x_B+J,\\
M' &= -k_A V_A x_A-k_B V_B x_B.
\end{aligned}
$$

<details class="theory-proof">
<summary>Show full derivation · Why the opening disappears from the total</summary>

<a id="theory-19.3.2-p4"></a>
Start with all the dust in each room. For local production $s$ in µg m⁻³ h⁻¹, the input $U=QPO+Vs$ in µg/h includes outdoor entry. The loss $kVC$ includes exhaust. Each outgoing stream through the opening carries the concentration of the room it leaves.

<a id="theory-19.3.2-eq2" tabindex="-1"></a>
[Equation 19.3.2.2](#theory-19.3.2-eq2) · Before subtracting background

$$
\begin{aligned}
V_A C_A' &= U_A-k_A V_A C_A-qC_A+qC_B,\\
V_B C_B' &= U_B-k_B V_B C_B+qC_A-qC_B.
\end{aligned}
$$

<a id="theory-19.3.2-p5"></a>
Subtract a second solution with the same flows, losses and subsequent inputs but no initial release. The inputs cancel in each room. The two transfer terms become $-J$ in A and $+J$ in B. Add the rows to recover [Equation 19.3.2.1](#theory-19.3.2-eq1) even if the loss coefficients differ. Adding concentration slopes directly would give equal weight to rooms of unequal volume.

</details>

<a id="theory-19.3.2-p6"></a>
At first A sends 1,800 µg/h and B sends no excess dust back. B starts gaining $1{,}800/60=30$ µg/m³ per hour immediately. As A clears, it sends less. As B fills, it sends more back and loses more locally. Watch where the lower curve turns while the upper one keeps falling.

<a id="theory-19.3.2-fig1"></a>
<img src="../../images/recirculation-connected-rooms/charts.svg" width="350" alt="Modeled excess falls from 90 to 30 µg/m³ in A while B rises from zero to its peak of 7.5 µg/m³ at 41.59 minutes. Both then fall. At the peak A + B retain half their initial excess mass. The lower panel magnifies the vertical scale tenfold.">

**Figure 19.3.2.1.** Modeled excess dust concentration after the release ends. The dashed line marks B’s peak at 41.59 minutes, when A has 30 µg/m³ and B has 7.5 µg/m³. The lower panel magnifies the concentration scale tenfold. Multiplying by the room volumes gives 900 µg in A and 450 µg in B. Together they retain half the original 2,700 µg.

<a id="theory-19.3.2-p7"></a>
At 41.59 minutes A sends $20\times30=600$ µg/h and B sends $20\times7.5=150$ µg/h back. The remaining 450 µg/h just replaces B’s local losses of $1\times60\times7.5=450$ µg/h. After the peak, A still supplies dust but can no longer replace all that B loses.

<a id="theory-19.3.2-p8"></a>
Two rates set the peak. Local losses shrink the volume-weighted mean $m=M/(V_A+V_B)$ from $m_0=30$ µg/m³. Exchange erases the concentration difference at an additional rate $g=q(1/V_A+1/V_B)=1$ h⁻¹. Suppose both rooms have the same constant loss coefficient $k>0$ and exchange at constant $g>0$. Initially only A has excess dust. B approaches a mean that is itself falling.

<a id="theory-19.3.2-eq3"></a>
[Equation 19.3.2.3](#theory-19.3.2-eq3) · Concentration in B and time of its maximum

$$
\begin{aligned}
x_B(t)&=m_0\exp(-kt)[1-\exp(-gt)],\\
t_{\text{peak}}&=\frac{\ln(1+g/k)}{g}.
\end{aligned}
$$

<details class="theory-proof">
<summary>Show full derivation · Separate the mean from the difference</summary>

<a id="theory-19.3.2-p9"></a>
Write $W=V_A+V_B$ for total volume in m³ and $D=x_A-x_B$ for the difference in µg/m³. Divide the sum in [Equation 19.3.2.1](#theory-19.3.2-eq1) by $W$. Then divide each room’s balance by its own volume and subtract B’s slope from A’s.

<a id="theory-19.3.2-eq4" tabindex="-1"></a>
[Equation 19.3.2.4](#theory-19.3.2-eq4) · Two decays

$$
\begin{aligned}
m'&=-km, & m&=m_0\exp(-kt),\\
D'&=-kD-J(1/V_A+1/V_B), & D&=D_0\exp[-(k+g)t].
\end{aligned}
$$

<a id="theory-19.3.2-p10"></a>
Here $J=qD$. Substitute $x_A=x_B+D$ into the total to get $Wm=Wx_B+V_AD$. Initially $V_AD_0=Wm_0$ because B starts at background. Subtracting $V_AD/W$ from the mean gives [the concentration in B](#theory-19.3.2-eq3). Differentiate the product to find the turn.

<a id="theory-19.3.2-eq5" tabindex="-1"></a>
[Equation 19.3.2.5](#theory-19.3.2-eq5)

$$
x_B'=m_0\exp(-kt)[(k+g)\exp(-gt)-k].
$$

<a id="theory-19.3.2-p11"></a>
The bracket falls strictly from $g$ toward $-k$. Its only zero occurs at $\exp(-gt)=k/(k+g)$. Taking natural logarithms gives [the peak time](#theory-19.3.2-eq3). Here both rates are 1 h⁻¹, so the peak comes at $\ln 2$ hours. The mean has halved to 15 µg/m³ and the difference has fallen from 90 to 22.5 µg/m³. Thus B holds $15-22.5/3=7.5$ µg/m³ and A holds $7.5+22.5=30$ µg/m³.

</details>

### Did A have enough dust?

<a id="theory-19.3.2-p12"></a>
At the peak we balanced rates in µg/h. How much dust crossed on balance over the whole rise? Apply [the stock test from §19.2](indoor-chemistry-surface-reservoirs.md#theory-19.2.2-p8). To find each room’s local loss, take the area under its excess concentration curve up to B’s peak, with time in hours. Multiply by the room volume and its constant local loss coefficient.

Over the first $\ln 2$ hours, the area under B’s curve is 3.75 µg h/m³. B loses $1\times60\times3.75=225$ µg locally. Add the 450 µg still airborne and B needs **675 µg**.

A’s area is 37.5 µg h/m³, so A loses $1\times30\times37.5=1{,}125$ µg locally. A started with 2,700 µg and still holds 900 µg. That leaves $2{,}700-900-1{,}125=675$ µg transferred on balance.

<details class="theory-proof">
<summary>Show full derivation · Count the dust removed during the rise</summary>

<a id="theory-19.3.2-p13"></a>
Expand [Equation 19.3.2.3](#theory-19.3.2-eq3) to get $x_B=m_0[\exp(-kt)-\exp(-(k+g)t)]$. Integrate each exponential from zero to time $t$ and multiply by $kV_B$. Let $\tau$ denote elapsed time in hours inside the integral. The first integral contributes a factor $1/k$ and the second contributes $1/(k+g)$.

<a id="theory-19.3.2-eq6" tabindex="-1"></a>
[Equation 19.3.2.6](#theory-19.3.2-eq6) · Cumulative local loss in B

$$
\begin{aligned}
\int_0^t kV_B x_B(\tau)\,d\tau
&= V_Bm_0\bigg[1-\exp(-kt)\\
&\quad-\frac{k}{k+g}\big(1-\exp(-(k+g)t)\big)\bigg].
\end{aligned}
$$

<a id="theory-19.3.2-p14"></a>
At the original peak, $g=k$ and $t=\ln(2)/k$, so the two exponentials are $1/2$ and $1/4$. B loses $1{,}800[(1-1/2)-(1-1/4)/2]=225$ µg.

Both rooms together lost $2{,}700-1{,}350=1{,}350$ µg. Subtract B’s 225 µg to get A’s 1,125 µg. As a separate check, integrate $J=1{,}800\exp(-2t)$ µg/h with $t$ expressed in hours. The net transfer is $1{,}800(1-1/4)/2=675$ µg. B sends back $q/(kV_B)=1/3$ times the mass it loses locally, or 75 µg. A therefore sends $675+75=750$ µg.

</details>

<a id="theory-19.3.2-p15"></a>
Suppose independent measurements put the most A could deliver on balance at 500 µg. That would cover all 450 µg found in B. It would still fall 175 µg short once we include B’s losses. Allow for measurement uncertainty on both sides. If the largest plausible delivery falls below the smallest required supply, this path alone fails.

Even if A has enough dust, can it deliver the right amount at the right times? Compare net delivery in each interval with B’s mass gain plus its local losses. For a shared duct, integrate the [supply minus pickup](#theory-19.3.1-p6) using excess concentrations.

### Could a source in B give the same curve?

Shut the opening at the start and keep both initial excess concentrations and local loss coefficients unchanged. Give B a local emission that matches the original net inflow at every instant, $1{,}800\exp(-2t)$ µg/h with $t$ in hours. It starts at 1,800 µg/h and falls to 450 µg/h by the original peak. B receives the same input and loses dust at the same rate for any given concentration. Its **entire curve** stays the same.

Now check A at 41.59 minutes. With the opening shut, A loses dust only locally, so its excess falls by half to **45 µg/m³**. With air moving both ways, A also exports dust and falls to **30 µg/m³**. A synchronized reading in A can distinguish these two explanations if its uncertainty is small enough.

### What moves the peak?

<a id="theory-19.3.2-p16"></a>
Return to the open passage with no further emissions. Seal the gaps around both filters at fixed flow and media efficiency. B loses a larger fraction of its excess dust per hour. At the same elapsed time after shutoff, A has less excess dust left to send. Predict how soon the two rates will balance. The code uses volumes in m³, flow through the opening in m³/h and rates in h⁻¹. The recirculation rate is $R/V$ for each room. Python prints the bypass fraction, minutes to B’s peak and peak excess in µg/m³, starting with the original rooms.

```python
from math import exp, expm1, log1p

volume_a, volume_b = 30, 60
flow_each_way = 20
initial_excess_a = 90
outdoor_exchange, recirculation_rate, other_loss = 0.3, 1, 0.1
filter_efficiency = 0.75
mixing_rate = flow_each_way * (1 / volume_a + 1 / volume_b)
initial_mean = initial_excess_a * volume_a / (volume_a + volume_b)

for bypass_fraction in (0.2, 0, 1):
    capture_rate = recirculation_rate * (1 - bypass_fraction) * filter_efficiency
    loss_rate = outdoor_exchange + capture_rate + other_loss
    peak_hours = log1p(mixing_rate / loss_rate) / mixing_rate
    mean_at_peak = initial_mean * exp(-loss_rate * peak_hours)
    peak_b = mean_at_peak * -expm1(-mixing_rate * peak_hours)
    print(f"{bypass_fraction:.1f} {60 * peak_hours:.6f} {peak_b:.6f}")
```

```text
0.2 41.588831 7.500000
0.0 37.542354 6.794869
1.0 75.165778 12.982729
```

<a id="theory-19.3.2-p17"></a>
Sealing both gaps brings the peak forward to 37.54 minutes and lowers it to 6.79 µg/m³. Now $k=1.15$ h⁻¹ while $g$ stays at 1 h⁻¹. Use the new peak time in hours ($t\approx0.625706$) and the new $k$ throughout [the loss integral in the derivation “Count the dust removed during the rise”](#theory-19.3.2-eq6), including both exponentials and the factor $k/(k+g)=1.15/2.15$.

The area under B’s curve up to that peak is now 3.06448 µg h/m³. B loses $1.15\times60\times3.06448\approx211.45$ µg locally. Add the 407.69 µg still airborne there to get 619.14 µg delivered on balance.

With full bypass, exhaust and other losses still give a peak. Remove those losses too and B climbs toward 30 µg/m³ without ever turning down. Close the opening with no local emission and B stays at background. If only one filter changes, use [both room balances](#theory-19.3.2-eq1) because the loss coefficients can differ.

### Which time did the monitor record?

<a id="theory-19.3.2-p18"></a>
Return to 20% bypass in both rooms. Set a monitor to flag 5.625 µg/m³ above B’s background, three quarters of its peak excess. With $k=g$, substitute the dimensionless decay factor $y=\exp(-kt)$ in [Equation 19.3.2.3](#theory-19.3.2-eq3). Then $30y(1-y)=5.625$ gives $y=3/4$ or $1/4$. Since $y$ decreases, $t=-\ln(y)/k$ gives the rising crossing first.

| B at the threshold | Minutes since shutoff | A excess (µg/m³) | Net supply to B (µg/h) | B loss (µg/h) |
| --- | ---: | ---: | ---: | ---: |
| Rising | 17.26 | 56.25 | 1,012.5 | 337.5 |
| Falling | 83.18 | 11.25 | 112.5 | 337.5 |

At the same reading B loses dust at the same rate. Net supply exceeds that loss on the rise and falls short on the way down. At shutoff, A supplies B with 1,800 µg/h of excess dust. The alarm sounds at 17.26 minutes and B peaks at 41.59 minutes. Neither measures particle travel time.

Sealing both filters leaves less dust in B at every positive time. Even though the peak comes earlier, B first reaches the same threshold **later**, at 18.78 minutes. Doubling the flow through the opening instead, with the original filters, advances that crossing to 7.11 minutes. Halve the original flow to 10 m³/h each way and B still rises, but its peak of 4.44 µg/m³ leaves the alarm silent.

<a id="theory-19.3.2-p19"></a>
Our clock starts at **shutoff**. In an apartment in Gandhinagar, India, Thakur and Patel started theirs at **ignition**, when they lit three incense sticks in the kitchen. Across three runs per condition, the mean time for bedroom 2 to reach twice its own background was 14.0 ± 0.8 minutes with the air conditioners off and 6.0 ± 0.8 minutes with all three split-unit blowers on high [[3]](#incense "Thakur and Patel (2024) · §2.1, p. 1027, Table 1, p. 1029 and Fig. 3a, p. 1032 · Kitchen ignition to bedroom doubling."). The authors do not specify the statistic behind ± in this comparison.

The three units recirculated air independently, with no added filter sheets or portable cleaner. The balcony doors were closed and internal doors were open except those to the washrooms and pantry. Changing blower speed could change mixing while the kitchen was still emitting. Our sealed-filter calculation changes capture at fixed flow after emissions end.

<a id="theory-19.3.2-p20"></a>
The researchers averaged optical PM₂.₅ readings over one minute. They lacked an absolute mass calibration for this aerosol, so relative changes are easier to interpret. They timed the peak separately in Fig. 3d [[3]](#incense "Thakur and Patel (2024) · §§2.3–2.4, 3.2–3.3 and Fig. 3d · Sensor response and time to peak."). Even at fixed airflow, a larger release or lower bedroom background could advance doubling. The eight-minute difference alone cannot identify the cause, measure travel time or establish a flow ratio.

<a id="theory-19.3.2-p21"></a>
The optical signal leaves a separate question open. What fraction of the air entering a room comes from elsewhere in the home? In Detroit homes, Du and colleagues used two tracer gases to estimate weekly flows between a child’s bedroom and the rest of the house. Across 234 observations, the rest of the house supplied an average 55% of air entering the bedroom. The bedroom supplied 26% of air entering the rest of the house [[2]](#two-zones "Du et al. (2012) · §3.2, pp. 4642–4643, Fig. 1 and Eqs. 2–3 · §4.2, p. 4651, Table 3, all groups and seasons."). Each percentage uses the receiving zone’s own total inflow. They cannot be added, and neither supplies a minute-by-minute flow for the Indian apartment.

<a id="theory-19.3.2-p22"></a>
To test one event, [synchronize the monitors](entry-air-exchange.md#theory-19.1.2-p17) in both rooms and outdoors. Airing can leave B below its usual background. Even without the release, its concentration could then climb. Repeat the airing without the release, matching outdoor conditions, flows and losses. Record both rooms through the airing and recovery. Subtract that record point by point. If that recovery is unknown, the excess rise remains uncertain.

Measure room volumes, release timing, door and fan states, directional flows and size-specific losses together. Check the actual return flows and installed capture. Neither study provides that combination for the same event.

<a id="theory-19.3.2-p23"></a>
> A room can gain dust while the whole home clears. Test whether the neighboring room can supply the mass gained plus the mass lost in each interval of the rise. Even a perfect match in the receiving room can have another explanation.

<a id="theory-19.3.2-p24"></a>
Repeat the balance by size. Here we followed excess mass above background. The sampler calculation in §19.4 starts afresh with total counts per air volume in four size classes. [How much of the resulting mass falls within a sampling convention?](inhalable-fractions-physical-deposition.md#theory-19.4.1-p1)

[Part IV opening and symbols](../parts/part-iv/index.md) · [Index for this part](../parts/part-iv/subject-index.md)

## Sources

<a id="air-cleaning"></a>
[1] National Academies of Sciences, Engineering, and Medicine (2024). [Health Risks of Indoor Exposure to Fine Particulate Matter and Practical Mitigation Solutions](https://doi.org/10.17226/27341). National Academies Press, [Chapter 7, pp. 181 and 199](https://www.nationalacademies.org/read/27341/chapter/9#199).
[Return to the local loop](#theory-19.3.1-p3).

<a id="two-zones"></a>
[2] Liuliu Du et al. (2012). [Air Change Rates and Interzonal Flows in Residences, and the Need for Multi-Zone Models for Exposure and Health Analyses](https://doi.org/10.3390/ijerph9124639). *International Journal of Environmental Research and Public Health* 9, 4639–4661. [§§3.2–3.3, Fig. 1 and Eqs. 1–5, pp. 4642–4644, §4.2, Table 3, p. 4651](https://www.mdpi.com/1660-4601/9/12/4639).
[Return to the particle balance](#theory-19.3.2-p3) and [the tracer estimates](#theory-19.3.2-p21).

<a id="incense"></a>
[3] Alok Kumar Thakur and Sameer Patel (2024). [Characterization of particulate matter in a multizonal residential apartment: transport, exposure, and mitigation](https://doi.org/10.1039/D4EA00080C). *Environmental Science: Atmospheres* 4, 1026–1041. §§2.1–2.4, Fig. 1a and Table 1, pp. 1027–1030, §§3.2–3.3 and [Fig. 3a,d, pp. 1031–1032](https://pubs.rsc.org/en/content/articlepdf/2024/ea/d4ea00080c#page=7).
[Return to the kitchen release](#theory-19.3.2-p19) and [the sensor timing](#theory-19.3.2-p20).

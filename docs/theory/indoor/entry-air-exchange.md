---
theorySection: true
theorySymbols:
  A: local-room-a@theory-19.1-p1
  B: local-room-b@theory-19.1-p1
  N: number-concentration@theory-19.1.1-p1
  O: local-outdoor-number-concentration@theory-19.1.1-p1
  P: local-penetration-fraction@theory-19.1.1-p1
  V: local-room-volume@theory-19.1.1-p2
  Q: local-outdoor-flow@theory-19.1.1-p2
  λ: local-air-exchange-rate@theory-19.1.1-p2
  β: local-other-loss-rate@theory-19.1.1-p3
  s: local-indoor-generation-rate@theory-19.1.1-p3
  t: local-time-since-start@theory-19.1.1-p16
  k: local-total-loss-rate@theory-19.1.1-p3
  F: local-infiltration-factor@theory-19.1.1-p12
description: Predict which of two rooms gains particles when air exchange doubles, then see how an outdoor pulse and an indoor source can leave the same record.
---

# 19.1 Entry and air exchange

<a id="theory-19.1"></a>
<a id="theory-19.1-fig1"></a>
![Both rooms start at 10 particles per cubic centimetre. When air exchange doubles, A rises toward 12 and B falls toward 7.2. B keeps emitting particles indoors throughout the change.](../../images/entry-air-exchange/toc.svg)

<a id="theory-19.1-p1"></a>
**Exchange step.** Two model rooms hold steady at 10 particles per cubic centimetre in the same size range. Each room initially exchanges one room volume of air per hour. Each hour, exhaust and deposition remove 15 particles per cubic centimetre of room volume. Outdoor air replaces all 15 in A. In B it replaces only 3, and an indoor source supplies the other 12. B keeps emitting at the same rate. If we double only the outdoor air flow, which room gains particles?

<a id="theory-19.1-p2"></a>
Each cubic centimetre of entering air delivers 15 particles in A and 3 in B. The numbers match the hourly supplies from outdoors because exchange starts at one room volume per hour. Each extra cubic centimetre displaces room air carrying 10 particles on average. A gains five and B loses seven. Can we tell the two supply routes apart from an indoor record alone?

## Knowledge graph

<a id="theory-19.1-fig2"></a>
<img src="../../images/entry-air-exchange/graph.svg" width="440" alt="Two rooms start empty. Equal one-hour supplies from outdoor entry in A and indoor generation in B give the same rise and fall at equal loss rates. Outdoor counts and activity logs help distinguish the routes. Air exchange drives both entry and exhaust. Inert tracer decay tests exchange alone. Once both inputs stop, particle decay from a positive count tests total loss.">

<a id="theory-19.1-p3"></a>
**Pulse experiment.** Reset both rooms to zero particles in this size range and hold air exchange fixed. For one hour, A receives particles only from outside and B only from an indoor source. Then both supplies stop. With equal supplies and equal losses, the indoor records coincide. Follow air exchange up the left side of the map. The same flow that carries particles out also brings outdoor air in. Outdoor counts and activity logs help distinguish the sources.

<a id="theory-19.1.1"></a>
## 19.1.1 Penetration and infiltration

<a id="theory-19.1.1-p1"></a>
Return to the **exchange step** at 10 cm⁻³. The **penetration fraction** $P$ tells us what share of incoming particles cross the building boundary [[1]](#infiltration "National Academies (2024) · Ch. 4, p. 89 · Penetration through the building envelope."). If three in four get through, an outdoor concentration $O$ of 20 cm⁻³ at the intake delivers $PO=15$ cm⁻³. Compare this with the indoor concentration $N$ on the [same air-volume basis](../measurements/inlet-sampling.md#theory-10.1.3-eq2). The building and the measurement inlet each transmit a fraction of the particles. Here $P$ describes the building alone. Both experiments count particles in one fixed interval of dry geometric diameter, including the lower edge and excluding the upper. Each interval can have its own $P$ between zero and one.

<a id="theory-19.1.1-p2"></a>
As in the [flushed chamber in §9.6](../climate/chamber-budgets.md#theory-9.6.1-eq1), outdoor air enters and mixed air leaves at the same flow $Q$ in m³ h⁻¹. Dividing by the fixed room volume $V$ in m³ gives the air exchange rate $\lambda=Q/V$ in h⁻¹. Recirculating room air adds nothing to $Q$, though a filter in that loop can remove particles, as in the [cleanroom example](../industry/cleanrooms-and-surface-contamination.md#theory-18.5.2-p10).

<a id="theory-19.1.1-p3"></a>
Here $s$ measures indoor generation in cm⁻³ h⁻¹. In [§9.6.2](../climate/chamber-budgets.md#theory-9.6.2-p10) the same letter denotes a wall uptake rate in h⁻¹. Let $\beta$ cover all first-order losses apart from exhaust, including deposition and removal by a recirculating filter. Adding exhaust gives the total loss rate $k=\lambda+\beta$. Both rates are in h⁻¹.

<a id="theory-19.1.1-p16"></a>
Assume rapid mixing, no return from surfaces, no coagulation and no transfer between sizes. With time $t$ in hours, we can count particles as Ilacqua and colleagues account for mass [[2]](#residential-pm "Ilacqua et al. (2022) · §2.3.3, Eq. 1 · Entry, generation and removal.").

<a id="theory-19.1.1-eq1"></a>
[Equation 19.1.1.1](#theory-19.1.1-eq1) · Change in indoor number concentration

$$
\frac{dN}{dt}=\lambda(PO-N)+s-\beta N.
$$

<a id="theory-19.1.1-p4"></a>
**Compare incoming air after penetration with outgoing room air.** At the instant exchange increases, $N$ has yet to change. If $P$, $O$, $s$ and $\beta$ stay fixed, the slope changes by $\Delta\lambda(PO-N)$. When $PO=N$, extra flow leaves the slope unchanged even if the concentration is rising.

<details class="theory-proof">
<summary>Show full derivation · Count particles crossing the boundary</summary>

<a id="theory-19.1.1-p5"></a>
For the inventory calculation convert $N$ and $O$ to m⁻³ and $s$ to m⁻³ h⁻¹ by multiplying each numerical value by $10^6$. The room holds $VN$ particles. Of the $QO$ approaching per hour, $Q(1-P)O$ fail to enter. Well-mixed exhaust carries $QN$ away per hour. Each remaining term acts throughout the volume.

<a id="theory-19.1.1-eq2" tabindex="-1"></a>
[Equation 19.1.1.2](#theory-19.1.1-eq2) · Inventory and concentration

$$
\begin{aligned}
\frac{d(VN)}{dt} &= QPO+Vs-QN-V\beta N,\\
\frac{dN}{dt} &= \frac{Q}{V}PO+s-\left(\frac{Q}{V}+\beta\right)N .
\end{aligned}
$$

<a id="theory-19.1.1-p6"></a>
The second line uses constant $V$. Substitute $Q/V=\lambda$ and divide all concentration terms by the same conversion factor to recover [Equation 19.1.1.1](#theory-19.1.1-eq1). In the mass formulation [[2]](#residential-pm "Ilacqua et al. (2022) · §2.3.3, Eq. 1 · Mapping the loss coefficients."), $a$ corresponds to our $\lambda$, their $k$ to our $\beta$ and their $S/V$ to a mass source per volume. Here we count particles directly.

<a id="theory-19.1.1-p7"></a>
With $O$, $s$, $\beta$ and the instantaneous $N$ fixed, subtract the old balance (subscript 0) from the new one (subscript 1). The change in slope is $(\lambda_1P_1-\lambda_0P_0)O-(\lambda_1-\lambda_0)N$. For unchanged penetration this reduces to $\Delta\lambda(PO-N)$. Even at $P=0$, exhaust still removes particles at rate $\lambda N$.

</details>

### Exchange step from 10 cm⁻³ · How far does each reading move?

<a id="theory-19.1.1-p8"></a>
Hold the inputs and rates constant for an interval of length $\Delta t$ hours. For $k>0$ the equilibrium $N_*$ balances supply against removal. The gap between the reading and this target shrinks by the factor $\exp(-k\Delta t)$.

<a id="theory-19.1.1-eq3"></a>
[Equation 19.1.1.3](#theory-19.1.1-eq3) · Target and reading at the end of the interval

$$
\begin{aligned}
N_* &= \frac{\lambda PO+s}{k},\\
N(t+\Delta t) &= N_*+[N(t)-N_*]\exp(-k\Delta t).
\end{aligned}
$$

<a id="theory-19.1.1-p9"></a>
Carry the ending concentration into the next interval whenever the flow or source changes. If both loss rates vanish, exchange also vanishes and the concentration increases by $s\Delta t$.

<details class="theory-proof">
<summary>Show full derivation · Follow the departure from equilibrium</summary>

<a id="theory-19.1.1-p10"></a>
Set the derivative in [Equation 19.1.1.1](#theory-19.1.1-eq1) to zero. This gives $kN_*=\lambda PO+s$. Subtract that balance from the evolving one. Let a prime denote differentiation with respect to time. The target stays fixed within the interval. Multiply the departure by $\exp(kt)$ and apply the product rule to get

<a id="theory-19.1.1-eq4" tabindex="-1"></a>
[Equation 19.1.1.4](#theory-19.1.1-eq4)

$$
\begin{aligned}
(N-N_*)'&=-k(N-N_*),\\
\left[\exp(kt)(N-N_*)\right]'&=0.
\end{aligned}
$$

<a id="theory-19.1.1-p11"></a>
Equate the bracket at $t$ and $t+\Delta t$, divide by $\exp(k(t+\Delta t))$ and add $N_*$ to obtain [Equation 19.1.1.3](#theory-19.1.1-eq3). Zero elapsed time returns the starting value. With clean inflow and no generation, the target is zero and we recover the chamber decay.

</details>

<a id="theory-19.1.1-p12"></a>
In A, three quarters of the incoming particles cross the boundary. Does the room settle at three quarters of the outdoor concentration? For $k>0$, define the **infiltration factor** $F=\lambda P/k$. Set $s=0$ in [Equation 19.1.1.3](#theory-19.1.1-eq3). With steady inputs and $O>0$, dividing the equilibrium concentration by the outdoor concentration gives $N_*/O=F$ [[1]](#infiltration "National Academies (2024) · Ch. 4, pp. 88–89 · Penetration and airborne persistence."). The factor $F$ cannot exceed $P$. In A, $\lambda=1$ h⁻¹, $\beta=0.5$ h⁻¹ and $P=0.75$ give $F=0.50$. Three quarters cross the boundary, yet the steady indoor concentration is only half the outdoor value. With exchange alone as the loss, $F=P$.

<a id="theory-19.1.1-p13"></a>
In the exchange step each synthetic room holds 100 m³. At one air change per hour, A gets $\lambda PO=1\times0.75\times20=15$ cm⁻³ h⁻¹ from outdoors, while B gets $1\times0.75\times4=3$ from outdoors and 12 more indoors. Both supplies balance the same loss of $1.5\times10=15$ cm⁻³ h⁻¹.

<a id="theory-19.1.1-p14"></a>
Double the flow from 100 to 200 m³ h⁻¹. Both slopes start at zero. A’s slope becomes $15-10=+5$ cm⁻³ h⁻¹ and B’s becomes $3-10=-7$ cm⁻³ h⁻¹. With total loss rate 2.5 h⁻¹, A approaches $30/2.5=12$ cm⁻³ and B approaches $(6+12)/2.5=7.2$ cm⁻³. After half an hour in the [upper plot of Figure 19.1.2.1](#theory-19.1.2-fig1), A reaches $12-2\exp(-1.25)=11.43$ cm⁻³ and B reaches $7.2+2.8\exp(-1.25)=8.00$ cm⁻³.

### What can the direction of change tell us?

<a id="theory-19.1.1-p18"></a>
Does a fall imply a mostly indoor supply? Start a third room steady at 10 cm⁻³. Keep $P=0.75$ and $\beta=0.5$ h⁻¹, with $O=12$ cm⁻³ and $s=6$ cm⁻³ h⁻¹. Outdoor air supplies $9/15$ of the initial input. Yet each extra cubic centimetre brings in only 9 particles and carries out 10. Doubling exchange from 1 to 2 h⁻¹ gives a slope of $-1$ cm⁻³ h⁻¹ and a target of $(18+6)/2.5=9.6$ cm⁻³. With all other inputs fixed, the change in slope compares $PO$ with $N$.

<a id="theory-19.1.1-p15"></a>
Would A still rise if it started at 14 cm⁻³? Its old slope was $15-1.5\times14=-6$ cm⁻³ h⁻¹. Extra flow raises that slope by $15-14=1$ cm⁻³ h⁻¹. The new slope is still negative at $-5$ cm⁻³ h⁻¹. The room clears more slowly.

<a id="theory-19.1.1-p17"></a>
Start A at 10 cm⁻³ again. What if the new intake path lowers $P$ from 0.75 to 0.50 as exchange doubles? Recount **all** the incoming particles. Entry rises from 15 to $2\times0.50\times20=20$ cm⁻³ h⁻¹, a gain of only 5. Exhaust increases by 10 cm⁻³ h⁻¹. The new slope is $20-2.5\times10=-5$ cm⁻³ h⁻¹. A now falls toward 8 cm⁻³ even though more particles enter each hour.

<a id="theory-19.1.2"></a>
## 19.1.2 Transient indoor-to-outdoor ratios

### Pulse experiment in empty rooms · Can two supply routes leave the same trace?

<a id="theory-19.1.2-p1"></a>
Begin the **pulse experiment** with both rooms at zero concentration. Hold exchange at 1 h⁻¹ and total loss at 1.5 h⁻¹ throughout. For the first hour A has 20 cm⁻³ outdoors and no indoor source. B has clean outdoor air and generates 15 cm⁻³ h⁻¹ indoors. Each receives 15 cm⁻³ h⁻¹ until both supplies stop at 60 minutes. Compare the split in the upper plot with the overlap in the lower one. What happens to the indoor-to-outdoor ratio when the outdoor pulse ends?

<a id="theory-19.1.2-fig1"></a>
<img src="../../images/entry-air-exchange/charts.svg" width="350" alt="After 30 minutes the exchange step gives 11.43 in A and 8.00 in B. In the independent pulse trial both rooms rise from zero to 7.77 at 60 minutes and fall to 3.67 at 90 minutes and 1.73 at 120 minutes, in particles per cubic centimetre.">

**Figure 19.1.2.1.** Indoor number concentration in one dry diameter interval. Circles and a solid line mark A, squares and dashes mark B. The upper plot starts at equilibrium and changes only exchange. The lower plot starts empty and changes the route of supply between rooms. Its two curves coincide through shutoff and decay. The vertical scales differ. Both calculations use $P=0.75$ and $\beta=0.5$ h⁻¹.

<a id="theory-19.1.2-p2"></a>
During the pulse both rooms approach 10 cm⁻³. They reach only $10[1-\exp(-1.5)]=7.77$ cm⁻³ before supply stops. Half an hour later both still hold 3.67 cm⁻³. Outside A the concentration has dropped to zero, so its indoor-to-outdoor ratio is undefined. Even a perfect indoor record misses the difference between these sources.

<details class="theory-proof">
<summary>Show full derivation · Why the entire pulse histories agree</summary>

<a id="theory-19.1.2-p3"></a>
Subtract [Equation 19.1.1.1](#theory-19.1.1-eq1) for B from the same balance for A. The supply difference $\lambda P(O_{\mathrm{A}}-O_{\mathrm{B}})+s_{\mathrm{A}}-s_{\mathrm{B}}$ is $15-15=0$ during the pulse and zero afterward. At common $k$ this leaves

<a id="theory-19.1.2-eq1" tabindex="-1"></a>
[Equation 19.1.2.1](#theory-19.1.2-eq1)

$$
\frac{d(N_{\mathrm{A}}-N_{\mathrm{B}})}{dt}=-k(N_{\mathrm{A}}-N_{\mathrm{B}}).
$$

<a id="theory-19.1.2-p4"></a>
The initial difference is zero. By [the exponential decay calculation](#theory-19.1.1-eq4) it stays zero. A finite step in supply adds no instantaneous inventory, so both rooms start the decay at the same concentration. Multiply the common peak by $\exp(-1.5\times0.5)$ to check the half-hour decay. A difference in loss rates would prevent the loss terms from combining this way.

</details>

### Can the indoor-to-outdoor ratio exceed one without an indoor source?

<a id="theory-19.1.2-p9"></a>
Just before shutoff in A, $N/O\approx0.39$. At shutoff the denominator vanishes while the room still holds particles. The ratio is undefined from then on in A and throughout the pulse trial in B, including when both concentrations are zero. Even during the pulse, $F$ describes the source-free equilibrium at the current rates. For positive $O$ and $k$, the balance gives

<a id="theory-19.1.2-eq2"></a>
[Equation 19.1.2.2](#theory-19.1.2-eq2)

$$
\frac{N}{O}=F+\frac{s}{kO}-\frac{1}{kO}\frac{dN}{dt}.
$$

<details class="theory-proof">
<summary>Show full derivation · Account for particles still in the room</summary>

<a id="theory-19.1.2-p10"></a>
Collect the two losses in [Equation 19.1.1.1](#theory-19.1.1-eq1). Add $kN$ to each side and subtract the rate of accumulation from each side.

<a id="theory-19.1.2-eq3" tabindex="-1"></a>
[Equation 19.1.2.3](#theory-19.1.2-eq3) · Loss equals supply less accumulation

$$
kN=\lambda PO+s-\frac{dN}{dt}.
$$

<a id="theory-19.1.2-p11"></a>
Divide by $kO$ and substitute $F=\lambda P/k$ to get [Equation 19.1.2.2](#theory-19.1.2-eq2). Each term is dimensionless. At the start of A’s pulse the room is empty and gaining 15 cm⁻³ h⁻¹. The subtraction gives $0.5-15/(1.5\times20)=0$, as required.

</details>

<a id="theory-19.1.2-p12"></a>
Repeat A’s pulse from an empty room with a persistent outdoor background of 2 cm⁻³ beginning at time zero. The outdoor concentration drops from 22 to 2 cm⁻³ after one hour. The indoor concentration cannot jump. It is still $11[1-\exp(-1.5)]\approx8.546$ cm⁻³. The ratio jumps from 0.39 to **4.27** without a single particle generated indoors. The room retains part of the earlier pulse. During decay the negative slope makes the last term in [Equation 19.1.2.2](#theory-19.1.2-eq2) positive. When the outdoor reading is too small to resolve, report the two concentrations and their measurement limits separately.

### Reproduce the two experiments

<a id="theory-19.1.2-p5"></a>
Return to the two experiments in the figure, with no outdoor background after shutoff. Use hours for time (30 minutes = 0.5 h), cm⁻³ for concentrations, cm⁻³ h⁻¹ for generation and h⁻¹ for exchange and `other_loss` ($\beta$). Each call advances one constant interval using [Equation 19.1.1.3](#theory-19.1.1-eq3) or adds the supply directly if losses vanish.

```python
from math import expm1


def advance(
    initial, hours, exchange, outdoor, generation, penetration=0.75, other_loss=0.5
):
    supply = exchange * penetration * outdoor + generation
    removal = exchange + other_loss
    if removal == 0:
        return initial + supply * hours
    return initial + (supply / removal - initial) * -expm1(-removal * hours)


for outdoor, generation in [(20, 0), (4, 12)]:
    print(f"{advance(10, 0.5, 2, outdoor, generation):.6f}")

for outdoor, generation in [(20, 0), (0, 15)]:
    peak = advance(0, 1, 1, outdoor, generation)
    later = advance(peak, 0.5, 1, 0, 0)
    print(f"{peak:.6f} {later:.6f}")
```

<a id="theory-19.1.2-p6"></a>
The first two lines give the half-hour readings for A and B. The next two give the peak and the reading 30 minutes after shutoff for each room, all in cm⁻³.

```text
11.426990
8.002213
7.768698 3.669673
7.768698 3.669673
```

<a id="theory-19.1.2-p23"></a>
What if B loses particles faster? Try `advance(0, 1, 1, 0, 15, other_loss=1)`. Both rooms still start by gaining 15 cm⁻³ h⁻¹, since neither has particles to lose. But B now peaks at 6.48 cm⁻³ while A reaches 7.77 cm⁻³.

<a id="theory-19.1.2-p8"></a>
Restore the original losses and try a second size interval. Would the pulse curves still coincide if only penetration fell to 0.25? Pass `penetration=0.25` to the peak calculation. A now receives just 5 cm⁻³ h⁻¹ and peaks at 2.59 cm⁻³. B still peaks at 7.77 cm⁻³. Reducing B’s generation to 5 cm⁻³ h⁻¹ restores the match. We chose these inputs to isolate penetration. A real size spectrum needs its own measurements.

<a id="theory-19.1.2-p7"></a>
[Particula’s dilution process](../../guide/processes/dilution.md) supplies the clean-air loss $-\lambda N$. Use physical room volume for $Q/V$ and convert h⁻¹ to s⁻¹ by dividing by 3600 for a step in seconds. The calculation above adds penetrating inflow, continuous indoor generation and the specified extra loss analytically. Dilution alone would leave both initially empty rooms empty.

### What can observations in homes settle?

<a id="theory-19.1.2-p13"></a>
Our model counts particles in one dry diameter interval. The home studies use an optical size channel or measure mass across a range of sizes. Could one mixed volume describe a townhouse during a basement candle event? With the central fan off, the early readings rule out uniform mixing. Near hour 35.25, optical counters showed roughly 100 particles cm⁻³ in the basement, 30 in the kitchen and 6 in the office. Outside stayed near 1. These visual estimates from a logarithmic plot cover the 0.5–1.0 µm optical channel [[3]](#townhouse "Howard-Reed et al. (2003) · Fig. 2, p. 6 · Simultaneous room and outdoor records."). The activity log and outdoor record favor an indoor release.

<a id="theory-19.1.2-p14"></a>
Can we assign an exchange rate to that peak? The investigators estimated exchange from sulfur hexafluoride decay over hour-long windows. Particle counters sampled for one minute every five minutes. The undated plot gives no way to match the peak to a specific tracer estimate in Table 2 [[3]](#townhouse "Howard-Reed et al. (2003) · §2, pp. 2–3, Fig. 2 and Table 2 · Sampling windows and event identification.").

<a id="theory-19.1.2-p15"></a>
How well do outdoor averages predict indoor **PM₂.₅ mass concentrations** across studies? Ilacqua and colleagues pooled PM₂.₅ measurements with those covering 0.25–2.5 µm. They selected 150 pairs of indoor and on-site outdoor means from 59 studies for a fit excluding environmental tobacco smoke. Weighting by total sampling time across homes, they found a slope of $0.75\pm0.08$ (standard error) for indoor versus outdoor means. The fit had a pseudo-$R^2$ of 0.55 [[2]](#residential-pm "Ilacqua et al. (2022) · Author manuscript, Table 12, p. 50 and §§2.3.2–2.3.3, pp. 6–8 · Between-study fit."). The pooled mass slope measures neither our single-interval $F$ nor $P$, despite the numerical match to $P=0.75$.

<a id="theory-19.1.2-p21"></a>
Does that fit carry over to individual sites? Within one study, RIOPA, the same survey reports $R^2$ values ranging from 0.06 to 0.44 across sites [[2]](#residential-pm "Ilacqua et al. (2022) · §3.4.1, p. 15 · Survey summary of within-study variation in RIOPA."). The two comparisons use different measures of fit. Even in one size interval at equilibrium without indoor generation, removal affects $F$. Across homes, size mixtures, sources and losses can all vary.

<a id="theory-19.1.2-p16"></a>
Can a comparison in one house isolate the effect of exchange? During wildfire periods in Pullman, Washington, Kirk and colleagues reported mean ratios of indoor to on-site outdoor PM₂.₅ mass concentration of $0.26\pm0.24$ when house H2 was occupied and $0.11\pm0.04$ when unoccupied. The corresponding medians were 0.14 and 0.10. H3 averaged $0.15\pm0.09$ at a mean exchange rate of 0.4 h⁻¹. The spreads around the means are standard deviations of the ratios. The researchers estimated exchange from carbon dioxide injection and decay, accounting for respiration. In H2, exchange averaged 1.8 h⁻¹ when occupied and 0.3 h⁻¹ when unoccupied [[4]](#pullman "Kirk et al. (2018) · Online version, Eq. 1, p. 5 and Table 3, p. 9, fire rows · Mean ratios, spread and air exchange."). Occupancy changed along with exchange, so the higher ratio in occupied H2 cannot be attributed to exchange alone.

### What would distinguish the two rooms?

<a id="theory-19.1.2-p17"></a>
Start with a simultaneous outdoor record at the intake. It separates the original pulses in A and B immediately. In a building, match size definitions, humidity treatment, air-volume basis, clocks and averaging windows. Check [inlet aspiration, sampling-line transmission and detector response in §10.1](../measurements/inlet-sampling.md#theory-10.1.1-eq1) separately from building penetration. Compare multiple indoor locations and log activities, openings and fan operation.

<a id="theory-19.1.2-p24"></a>
What if two explanations fit **both** records? In a separate trial in the original size interval, start empty with $\lambda=1$ h⁻¹ and $\beta=0.5$ h⁻¹. The outdoor concentration stays at 20 cm⁻³ for one hour and then drops to zero. One explanation has $P=0.75$ and no indoor source. The other has $P=0.25$ and an indoor source of 10 cm⁻³ h⁻¹ during that hour only. Both supply 15 cm⁻³ h⁻¹ ($5+10$ in the second case), then zero. The indoor traces coincide through decay.

<a id="theory-19.1.2-p25"></a>
Repeat from empty at $\lambda=2$ h⁻¹ with the same outdoor pulse. Keep each entry path, penetration fraction, generation schedule and $\beta$ fixed across runs. Outdoor entry doubles while indoor generation stays the same. The two supplies become 30 and $10+10=20$ cm⁻³ h⁻¹. With $k=2.5$ h⁻¹, [Equation 19.1.1.3](#theory-19.1.1-eq3) predicts one-hour peaks of 11.01 and 7.34 cm⁻³, respectively. The second flow distinguishes the predictions if the measurements can resolve that gap. But suppose the outdoor-only path now admits half the particles, as in the [changed intake](#theory-19.1.1-p17). Its supply drops to $2\times0.50\times20=20$ cm⁻³ h⁻¹. The two indoor traces coincide again, even at the higher flow.

<a id="theory-19.1.2-p18"></a>
To check the assumed rates, measure exchange with a well-mixed inert tracer. Stop injection and track the excess above a known, constant outdoor background. If exchange alone removes the tracer and no source remains, the excess decays at rate $\lambda$.

<a id="theory-19.1.2-p22"></a>
Once indoor generation stops, hold $O$, $P$, $\lambda$ and $\beta$ constant. With particle-free inflow, fit the decay of positive $N$ to estimate $k$. With a steady outdoor background, establish the equilibrium $FO$ independently and fit the positive excess $N-FO$. In the [background example](#theory-19.1.2-p12), subtract $0.5\times2=1$ cm⁻³ from each reading after the pulse. Estimate $\beta=k-\lambda$ only for matched, constant conditions after checking that exchange alone removes the tracer.

<a id="theory-19.1.2-p26"></a>
For a single accessible entry path, take matched samples just upstream and downstream, before the incoming air mixes with room air. Divide the downstream concentration by the upstream concentration when the upstream signal is well resolved. In room A before the exchange step, $15/20$ gives $P$, while the steady room reading gives $10/20=F$.

<a id="theory-19.1.2-p19"></a>
> In the exchange step, both rooms started at 10 particles per cubic centimetre. At first, the extra air delivered 15 in A and only 3 in B for every 10 carried out. A rose and B fell. A falling count alone cannot tell us which source supplied more particles. In the pulse experiment, both rooms started empty. At fixed flow, either source could produce the same indoor record.

<a id="theory-19.1.2-p20"></a>
We counted particles reaching surfaces as lost. If the airborne concentration rebounds after the outdoor pulse ends, what surface measurements would show whether some material returned? [§19.2 starts with vapor returning after a flush](indoor-chemistry-surface-reservoirs.md#theory-19.2-p1), then asks [how to trace individual dust grains](indoor-chemistry-surface-reservoirs.md#theory-19.2.1-p27).

[Part VI opening and symbols](../parts/part-iv/index.md) · [Index for this part](../parts/part-iv/subject-index.md)

## Sources

<a id="infiltration"></a>
[1] National Academies of Sciences, Engineering, and Medicine (2024). [Health Risks of Indoor Exposure to Fine Particulate Matter and Practical Mitigation Solutions](https://www.nationalacademies.org/read/27341/chapter/6). Chapter 4, pp. 88–89, Measuring Indoor PM Sources.
[Return to penetration](#theory-19.1.1-p1) and [the infiltration factor](#theory-19.1.1-p12).

<a id="residential-pm"></a>
[2] Ilacqua et al. (2022). [Survey of residential indoor particulate matter measurements 1990–2019](https://doi.org/10.1111/ina.13057). *Indoor Air* 32, e13057. [Author manuscript](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499005/), §2.3.3, Eq. 1, §3.4.1 and Table 12.
[Return to the balance](#theory-19.1.1-p16), [coefficient definitions](#theory-19.1.1-p6), [between-study fit](#theory-19.1.2-p15) and [within-study comparison](#theory-19.1.2-p21).

<a id="townhouse"></a>
[3] Howard-Reed, Wallace and Emmerich (2003). [NISTIR 7068](https://doi.org/10.6028/NIST.IR.7068). §2, pp. 2–3, [Fig. 2, p. 6](https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nistir7068.pdf#page=12) and Table 2, pp. 9–10.
[Return to the room comparison](#theory-19.1.2-p13) and [tracer timing](#theory-19.1.2-p14).

<a id="pullman"></a>
[4] Kirk et al. (2018). [Indoor air quality and wildfire smoke impacts in the Pacific Northwest](https://doi.org/10.1080/23744731.2017.1393256). *Science and Technology for the Built Environment* 24, 149–159. [2017 online version under an earlier title, Table 3](https://wpcdn.web.wsu.edu/wp-labs/uploads/sites/995/2020/02/2018_Kirk_Wildfires_IAQ_BuiltEnv.pdf#page=10), p. 9, fire rows and Eq. 1, p. 5.
[Return to the wildfire comparison](#theory-19.1.2-p16).

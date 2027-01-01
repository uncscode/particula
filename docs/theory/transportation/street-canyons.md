---
theorySection: true
theorySymbols:
  V: local-street-volume@theory-20.3.2-p2
  Q: local-exchange-flow@theory-20.3.2-p2
  C: local-street-concentration@theory-20.3.2-p3
  J: local-street-source@theory-20.3.2-p3
  t: local-elapsed-time@theory-20.3.2-p3
description: Test whether a rooftop particle count represents the sidewalk when the wind turns. See why two gas measurements still leave a question about the incoming air.
---

# 20.3 Street canyons and urban source mixtures

<a id="theory-20.3"></a>
<a id="theory-20.3-fig1"></a>
![A pedestrian passes a sampler beside a van. Wind blows across a second sampler on the roof. Short arrows trace air moving between the buildings and across the roof opening.](../../images/street-canyons/toc.svg)

<a id="theory-20.3-p1"></a>
The wind turns while you wait for a bus. On the roof above you, a monitor still counts the same number of particles per cubic meter. Has the air at the bus stop stayed the same?

A gust can sweep a plume across the road from one sidewalk to the other before much of it reaches the roof. Even if the two monitors catch the same plume, they may catch it at different times. The roof count alone cannot tell you. To use it for your wait, you need to know how closely the two readings agree **over those minutes, in both wind directions**.

If you see a plume linger, how can you tell whether more material entered the street or less escaped? Particles can grow or stick to walls. To isolate the effect of air movement, imagine two gases that do neither. One comes from traffic and one from everyday products. We’ll use each gas as a **marker** to track what happens to air in the street.

## Knowledge graph

<a id="theory-20.3-fig2"></a>
<img src="../../images/street-canyons/map.svg" width="340" alt="Air can move inside the street or cross its open top. In a worked example, halving exchange and doubling local vapor emissions both raise a product marker from 3 to 5 µg/m³. A traffic marker separates those cases. Incoming air can also carry the vapor, so sample the inflow too.">

<a id="theory-20.3-p2"></a>
Imagine the air between the buildings mixes evenly. Wait for the readings to settle after each change. We now measure the mass of each gas per cubic meter of air.

Double the vapor released by products such as cleaning sprays. The product marker rises from 3 to 5 µg/m³. Why only 5? Incoming air already carries 1 µg/m³. Only the part added in the street doubles, from 2 to 4. The traffic marker stays at 6 µg/m³.

Instead, keep both sources steady and halve the flow of air through the open top. The product marker again reaches 5 µg/m³. This time the traffic marker rises from 6 to 10 µg/m³. It arrives at 2 and the street adds 8 instead of 4.

What if more product vapor blows in from outside? We need a sample of the air coming in. A rooftop instrument could be catching air on its way out.

<a id="theory-20.3.1"></a>
## 20.3.1 Recirculation and roof exchange

### Where does a particle go after it crosses the street?

<a id="theory-20.3.1-p1"></a>
Between two rows of buildings, the road and walls form a **street canyon**. Start with a particle from [exhaust](exhaust-particles.md#theory-20.1.1) or a grain [lifted off the road](road-dust.md#theory-20.2.1). Picture the air carrying it up one wall, across the street below the roofs and down the opposite wall. This return flow is **recirculation**. At street level the air can even move against the wind above the roofs [[1]](#wh "Wallace & Hobbs (2006) · p. 411, §9.5.4 · Flow behind a building can reverse near street level."). The particle has passed two sidewalks and stayed in the canyon.

<a id="theory-20.3.1-p2"></a>
Now draw an imaginary lid between the roofs. Air crossing the lid carries particles out in some places and brings others in elsewhere. Even when equal volumes cross each way, the street loses particles if the outgoing air carries more particles per cubic meter than the incoming air. A counter at one corner of the lid measures neither the volume crossing it nor the average count in all the air coming in.

<a id="theory-20.3.1-p3"></a>
Real streets have open ends, intersections and gaps between buildings. Wind along the road can carry a plume past the bus stop and out at the next junction. A wind shift can change which wall the plume follows without changing how fast the street as a whole clears. Compare the [tower downwind of a forest](../dynamics/surface-contrasts.md#theory-7.5.2-p15). A wind shift changes which ground contributes to its measured flux. Here we ask which plume reaches a counter measuring concentration.

### Did the two instruments see the same event?

<a id="theory-20.3.1-p4"></a>
DePaul and Sheih recorded particles at street and roof level simultaneously. They slid one record in time until its fluctuations lined up best with the other in matching size channels below 1 µm. The inferred delays were 12–24 seconds at wind speeds of 1–4 m/s [[2]](#lag "DePaul and Sheih (1984) · pp. 16–17, Fig. 2 · Timing of paired fluctuations."). A delay tells us how the signals line up. It cannot tell us how much air crossed the lid.

<a id="theory-20.3.1-p5"></a>
In Cambridge, Kumar and colleagues compared the street on 16 June 2006 with a roof about 20 m high on 22 June. They selected similar traffic and wind conditions [[3]](#cambridge "Kumar et al. (2009) · §2.3 and Table 1 · Dates and sampling heights."). The street count averaged about 6.5 times the roof count over 5–1000 nm and 12.8 times over 30–300 nm [[3]](#cambridge "Kumar et al. (2009) · §3.3, Fig. 5 and following paragraph · Size dependence."). The choice of sizes nearly doubled the multiplier. With six days between samples, we cannot time a single plume or separate a change of height from a change in the air arriving from elsewhere.

### Which way did the counts change?

<a id="theory-20.3.1-p7"></a>
In Leipzig, two instruments counted particles from 3 to 800 nm over the same period. One sampled about 5 m above the pavement on the north side of a street. The other sampled urban background air about 2 km away, where nearby traffic also contributed particles. Here are weekday means for October through December 2003, grouped by the direction the wind came from [[4]](#leipzig "Voigtländer et al. (2006) · pp. 4277 and 4280, Table 2 · Inlets and weekday sector means.").

| Wind sector | Hours | Street (cm⁻³) | Background (cm⁻³) |
| --- | ---: | ---: | ---: |
| 330° through north to 60° | 170 | 26,135 | 8,793 |
| 150° through south to 240° | 470 | 14,543 | 11,312 |

<a id="theory-20.3.1-p8"></a>
The same inlet sat on the sheltered (leeward) face of the north row of buildings in northerly winds and on the exposed (windward) face in southerly winds. Street counts exceed background counts in both rows of the table. With southerly winds the background count is higher than with northerly winds, yet the street count is **lower**. A fixed positive multiplier applied to the background would get even the direction of the difference wrong. The rows group different hours. Traffic and incoming air could differ too. These averages cannot show what happened in the minutes around a single turn of the wind.

<a id="theory-20.3.1-p6"></a>
Moving a plume from one wall to the other can change a reading even if the average across the street stays the same. Now imagine that the average rises too. To find out why, return to the two gases and follow the mass that crosses the roof opening.

<a id="theory-20.3.2"></a>
## 20.3.2 Traffic, products and urban background

### Did local emissions rise or did ventilation weaken?

<a id="theory-20.3.2-p1"></a>
The concentration of a vapor released by products climbs from 3 to nearly 5 µg/m³ in a street. Perhaps people are using more of these products. Perhaps the street is holding on to its air for longer. A second gas, released by traffic, can help us choose.

<a id="theory-20.3.2-p2"></a>
Adapt a city air balance to a single street [[5]](#box "Seinfeld and Pandis (2016) · §25.2.1, Eqs. 25.4–25.9 · Well-mixed volume."). Take an invented stretch of street 100 m long, 20 m wide and 20 m high. Its air volume is $V=40\,000$ m³. Air enters and leaves only through the open top, at the same rate $Q$ in m³/s. We assume the air inside is well mixed and that neither gas reacts or sticks to surfaces. A **tracer**, or marker, is a gas we follow to learn where air came from or how fast it is replaced. Our two are a traffic marker T and a product marker P.

<a id="theory-20.3.2-p3"></a>
For either gas, let $C$ be the average concentration in the street and $C_0$ the concentration in the incoming air, both in µg/m³. Sources in the street add $J$ in µg/s. At time $t$ in seconds, the mass in the street changes by what enters minus what leaves.

<a id="theory-20.3.2-eq1"></a>
[Equation 20.3.2.1](#theory-20.3.2-eq1)

$$
V\frac{dC}{dt}=Q(C_0-C)+J.
$$

<a id="theory-20.3.2-p4"></a>
Start with $Q=200$ m³/s. Incoming air carries 2 µg/m³ of T and 1 µg/m³ of P. Traffic adds 800 µg/s of T and products add 400 µg/s of P. Each steady concentration is the incoming value plus $J/Q$, as on the [railway platform](road-dust.md#theory-20.2.2-eq1). That gives 6 µg/m³ of T and 3 µg/m³ of P.

### Watch both gases respond

<a id="theory-20.3.2-p5"></a>
Now make one change at time zero and hold it. In case A the exchange flow halves to 100 m³/s. In case B the product source doubles to 800 µg/s. P ends at 5 µg/m³ in both. Before looking at the figure, predict which case gets close to 5 sooner.

<a id="theory-20.3.2-fig1"></a>
<img src="../../images/street-canyons/tracers.svg" width="340" alt="Calculated concentrations over 2000 seconds. Product marker P rises from 3 toward 5 µg/m³ in both cases. At 400 seconds it is 4.26 in case A and 4.73 in case B. Traffic marker T rises from 6 toward 10 in case A, reaching 8.53 at 400 seconds. It stays at 6 in case B.">

**Figure 20.3.2.1.** Compare the two panels at 400 s. The product marker rises in both cases. With traffic emissions fixed, the traffic marker rises in A and stays flat in B. These curves are calculated for the invented street. Both vertical axes start above zero.

<a id="theory-20.3.2-p6"></a>
Weaker exchange holds back both gases. A stronger product source leaves T alone. The final value of P is 5 µg/m³ either way, so a single late reading of P cannot tell the cases apart.

<a id="theory-20.3.2-p7"></a>
Case B gets close to 5 sooner because it exchanges air twice as fast as A. The time $V/Q$ is 400 s in case A and 200 s in case B. After 400 s, P has covered 63% of its climb in A and 86% in B. Both percentages come from the solution for a flow, source and incoming concentration that stay constant after the change,

<a id="theory-20.3.2-eq2"></a>
[Equation 20.3.2.2](#theory-20.3.2-eq2)

$$
\begin{aligned}
C(t)&=C_\infty+\left[C(0)-C_\infty\right]e^{-Qt/V},\\
C_\infty&=C_0+\frac{J}{Q}.
\end{aligned}
$$

<a id="theory-20.3.2-p8"></a>
Here $C(0)$ is the starting concentration and $C_\infty$ is the value approached after a long time.

<details class="theory-proof">
<summary>Show full derivation · Why does the gap close exponentially?</summary>

<a id="theory-20.3.2-p9"></a>
Hold $Q>0$, $J$ and $C_0$ constant after the change. Setting the left side of [Equation 20.3.2.1](#theory-20.3.2-eq1) to zero gives $C_\infty=C_0+J/Q$. Replace $QC_0+J$ with $QC_\infty$ and divide by $V$. Because $C_\infty$ is constant, the gap $C-C_\infty$ obeys

<a id="theory-20.3.2-eq3" tabindex="-1"></a>
[Equation 20.3.2.3](#theory-20.3.2-eq3)

$$
\frac{d}{dt}(C-C_\infty)=-\frac{Q}{V}(C-C_\infty).
$$

<a id="theory-20.3.2-p10"></a>
A quantity that shrinks at a rate proportional to itself decays exponentially. The gap starts at $C(0)-C_\infty$, which gives [Equation 20.3.2.2](#theory-20.3.2-eq2). At time zero the exponential is 1 and we recover $C(0)$. After a long time it vanishes and we recover $C_\infty$.

For T in case A, $C_\infty=2+800/100=10$ µg/m³ and $Qt/V=1$ at 400 s. The concentration is then $10-4e^{-1}=8.53$ µg/m³.

Only three things shape the curve. They are the starting value, the final value and $Q/V$. Two cases that share all three give the same concentration at every time, whatever their sources. With no exchange at all, the concentration grows steadily at $J/V$ and this solution no longer applies.

</details>

<a id="theory-20.3.2-p11"></a>
The code below repeats cases A and B at 400 s. Particula supplies the exchange rate $Q/V$ through [`get_volume_dilution_coefficient`](https://github.com/uncscode/particula/blob/main/particula/dynamics/dilution.py), which has [its own tests](https://github.com/uncscode/particula/blob/main/particula/dynamics/tests/dilution_test.py). The example adds the incoming air and the sources.

```python
import math

from particula.dynamics import get_volume_dilution_coefficient

street_volume = 40_000.0  # m³
elapsed_time = 400.0  # s


def street_concentration(initial, incoming, source, exchange_flow):
    """Return the box average in µg/m³ after the step change."""
    exchange_rate = get_volume_dilution_coefficient(
        street_volume, exchange_flow
    )  # 1/s
    final = incoming + source / exchange_flow  # µg/m³, needs flow > 0
    return final + (initial - final) * math.exp(-exchange_rate * elapsed_time)


# Exchange flow in m³/s, then traffic and product sources in µg/s
cases = {
    "A, weaker exchange": (100.0, 800.0, 400.0),
    "B, doubled product": (200.0, 800.0, 800.0),
}
for name, (exchange_flow, traffic_source, product_source) in cases.items():
    traffic = street_concentration(6.0, 2.0, traffic_source, exchange_flow)
    product = street_concentration(3.0, 1.0, product_source, exchange_flow)
    print(f"{name}: traffic {traffic:.2f}, product {product:.2f} µg/m³")
```

```text
A, weaker exchange: traffic 8.53, product 4.26 µg/m³
B, doubled product: traffic 6.00, product 4.73 µg/m³
```

### What if the incoming air changed?

<a id="theory-20.3.2-p12"></a>
Try a third case. Keep the flow at 200 m³/s and leave both street sources alone. At time zero, let only P in the incoming air rise from 1 to 3 µg/m³. What will the street monitor show?

<a id="theory-20.3.2-p13"></a>
The new final value is 3 + 400/200 = 5 µg/m³, the same as in case B. The starting value and the flow match too. Case C therefore follows case B at every moment, for both gases. All values in the table are in µg/m³.

| Case | Change at time zero | T at 400 s | P at 400 s | Final T | Final P |
| --- | --- | ---: | ---: | ---: | ---: |
| A | Exchange flow halves | 8.53 | 4.26 | 10 | 5 |
| B | Product source doubles | 6.00 | 4.73 | 6 | 5 |
| C | Incoming P rises from 1 to 3 | 6.00 | 4.73 | 6 | 5 |

<a id="theory-20.3.2-p14"></a>
Even a perfect record of both gases in the street cannot separate B from C. A measurement of P in the incoming air can. It would read 1 µg/m³ in B and 3 µg/m³ in C. A rooftop monitor supplies that number only if it samples the air on its way in. Street air rising past the same monitor would mix the answer with the question.

<a id="theory-20.3.2-p15"></a>
Could both markers rise with no change in ventilation? Double both sources at the original flow. T approaches 10 µg/m³ and P approaches 5, just as in A. Yet at 400 s T has already reached **9.46** instead of **8.53**. To reproduce this case, change the traffic source in B from 800 to 1600 µg/s and leave the product source at 800 µg/s.

<a id="theory-20.3.2-p21"></a>
The two scenarios approach the same concentrations at different speeds. With a known start and a sudden change to constant conditions, the time to close 63% of the gap gives an estimate of $V/Q$. A pair of steady readings loses that timing information. To infer exchange from steady T alone, we need its incoming concentration and the traffic emission rate. Counting vehicles helps, but emissions per vehicle can change.

### Which part did the street add?

<a id="theory-20.3.2-p16"></a>
Let the street reach steady conditions. For each gas, subtract its own incoming concentration from the street reading. This **excess** is the local source rate divided by the exchange flow. Divide the product excess by the traffic excess. Both gases share the same flow, so it cancels if the traffic excess is nonzero.

| Case | Product excess (µg/m³) | Traffic excess (µg/m³) | Ratio |
| --- | ---: | ---: | ---: |
| A | 5 − 1 = 4 | 10 − 2 = 8 | ½ |
| B | 5 − 1 = 4 | 6 − 2 = 4 | 1 |
| C | 5 − 3 = 2 | 6 − 2 = 4 | ½ |

<a id="theory-20.3.2-p17"></a>
B and C have identical street readings. Using the original incoming value of 1 in C would double the inferred product contribution relative to traffic. If the roof samples air leaving the street and you have no independent inflow sample, leave B and C unresolved.

<a id="theory-20.3.2-p20"></a>
Coggon and colleagues tracked D5, a siloxane used in personal care products, alongside benzene as a marker of gasoline emissions [[6]](#products "Coggon et al. (2021) · p. 2 and Fig. 1B · Gas markers and mixing ratios."). They measured how many molecules of each gas occur per billion air molecules, a **mixing ratio**. Our table uses gas mass per volume instead. Since the two gases have different molecular masses, the two ways of forming a ratio give different numbers.

<a id="theory-20.3.2-p22"></a>
For each gas they subtracted the upwind median outside the city from the median inside it. They then divided the D5 excess by the benzene excess. In the cities, the ratio tended to be larger in denser areas, with New York strongly influencing the trend [[6]](#products "Coggon et al. (2021) · Fig. 1B and Eq. 1 · Morning urban enhancements."). That city comparison gives us a reason to measure both gases and their backgrounds. It gives no fraction of the particles at our bus stop.

### What would you sample at the bus stop?

<a id="theory-20.3.2-p18"></a>
A gas concentration cannot give the particle count at your stop. The calculation also averages over the whole street, while you stand beside one wall. Put synchronized particle counters at the stop and on the roof. Match their size ranges and averaging times. Record wind and traffic. A second sidewalk counter can help you follow a plume across the road.

<a id="theory-20.3.2-p19"></a>
Suppose you want the average particle count per cubic meter at the bus stop over a ten-minute wait. Set an acceptable error for that average. Use some paired waits to estimate the bus-stop average from the roof, perhaps with a separate multiplier for each wind direction. Test that rule on waits you held back, including waits when the wind turns. Compare each prediction with the ten-minute average measured beside the bus stop. Even a good estimate of that average can miss a one-minute peak.

<a id="theory-20.3.2-p23"></a>
Explaining why a gas reading rose takes a different test. Measure both gases in the street and in verified incoming air. Without that last sample you could mistake vapor carried into the street for vapor released there, even if the roof predicts the particle count perfectly.

At the coast, the background matters even when we know a ship passed. [For how much of the hour did its plume reach the station?](ship-plumes.md#theory-20.4.2-p1)

[Part VI opening and symbols](../parts/part-iv/index.md) · [Index for this part](../parts/part-iv/subject-index.md)

## Sources

<a id="wh"></a>
[1] John M. Wallace and Peter V. Hobbs (2006). *Atmospheric Science: An Introductory Survey*, 2nd ed. Academic Press. [ISBN 9780127329512](https://books.google.com/books?vid=ISBN9780127329512). P. 411, §9.5.4. Return to [street-level flow](#theory-20.3.1-p1).

<a id="lag"></a>
[2] DePaul and Sheih (1984). [Experimental studies of aerosol size distribution in a street canyon](https://doi.org/10.2172/6828150). In *Radiological and Environmental Research Division annual report, January–December 1982. Atmospheric physics. Part 4*, Argonne National Laboratory, ANL-82-65, 16–17.
[Return to the timing comparison](#theory-20.3.1-p4).

<a id="cambridge"></a>
[3] Kumar et al. (2009). [Street Versus Rooftop Level Concentrations of Fine Particles in a Cambridge Street Canyon](https://doi.org/10.1007/s10546-008-9300-3). *Boundary-Layer Meteorology* 131, 3–18.
[Return to the dates and sizes](#theory-20.3.1-p5).

<a id="leipzig"></a>
[4] Voigtländer et al. (2006). [Correlation between traffic density and particle size distribution in a street canyon and the dependence on wind direction](https://doi.org/10.5194/acp-6-4275-2006). *Atmospheric Chemistry and Physics* 6, 4275–4286.
[Return to the wind sectors](#theory-20.3.1-p7).

<a id="box"></a>
[5] Seinfeld and Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed., Wiley, §25.2.1, 1015–1016.
[Return to the street volume](#theory-20.3.2-p2).

<a id="products"></a>
[6] Coggon et al. (2021). [Volatile chemical product emissions enhance ozone and modulate urban chemistry](https://doi.org/10.1073/pnas.2026653118). *PNAS* 118, e2026653118.
[Return to the two gases](#theory-20.3.2-p20) and [the city comparison](#theory-20.3.2-p22).

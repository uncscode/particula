---
theorySection: true
theorySymbols:
  H: local-layer-depth@theory-14.4.1-p5
  C: local-dry-salt-concentration@theory-14.4.1-p5
  t: local-elapsed-time@theory-14.4.1-p5
  u: local-upwind@theory-14.4.1-p6
  a: local-horizontal-replacement-rate@theory-14.4.1-p6
  F: local-snow-salt-input@theory-14.4.1-p6
  S: local-snow@theory-14.4.1-p6
  λ: local-wet-removal-rate@theory-14.4.1-p7
  w: local-top-exchange-speed@theory-14.4.1-p7
  v: local-deposition-speed@theory-14.4.1-p7
  J: local-volume-supply-rate@theory-14.4.1-p8
  K: local-total-loss-rate@theory-14.4.1-p8
  B: local-salt-per-area@theory-14.4.1-p10
  D: local-grain-diameter@theory-14.4.2-p5
  d: local-residue-diameter@theory-14.4.2-p6
  s: local-salinity@theory-14.4.2-p5
  ρ: local-material-density@theory-14.4.2-p5
  i: local-ice@theory-14.4.2-p5
  N: local-residue-count@theory-14.4.2-p6
  p: local-particles@theory-14.4.2-p6
  π: local-circle-constant@theory-14.4.2-p8
description: Wind can lift salty snow and drive spray from open water. Where could a second sampler distinguish the two?
---

# 14.4 Arctic haze, blowing snow and sea salt

<a id="theory-14.4"></a>
<a id="theory-14.4-fig1"></a>
![Wind crosses open water and snow-covered sea ice on the way to a coastal sampler. Spray and blowing snow can both carry salt.](../../images/arctic-haze/toc.svg)

<a id="theory-14.4-p1"></a>
Near Utqiaġvik, Alaska, Chen and colleagues found about six times as many tiny particles in the air during blowing snow as during low winds, averaged across six size bins from 10 to 60 nm. The wind could also drive spray from a *lead*, an opening in the sea ice. Even finding sea salt in the air would leave a question. Spray can settle on snow and the wind can lift that snow later. **Where did the salt last enter the air?** [[1]](#chen "Chen et al. (2022) · §3.2, p. 15270, Fig. 3 and §4 · small particles and recycled spray")

## Knowledge graph

<a id="theory-14.4-p2"></a>
Follow an imagined air path from the lead across snow-covered ice to the coast. Where would you put a second sampler? Measure **dry salt concentration** at both sites. That means the mass of salt per cubic metre of air, excluding water on the particles. Counting particles alone cannot give us that mass. Before the lead, the second sampler would measure the background salt already in the air. Comparing that sample with the coast would combine additions from both stretches. **Between the lead and the snow**, it could tell us how much salt the air already carried onto the snow.

<a id="theory-14.4-fig2"></a>
<img src="../../images/arctic-haze/graph.svg" width="440" alt="A second inlet between the lead and blowing snow samples incoming dry salt. The model predicts the highest reading there when spray supplies all the extra salt. All three cases fit the same coastal record. Squares mark salt in spray, in snow and after ice loss. Check mixing from aloft and removal." />

<a id="theory-14.4-p3"></a>
In [the thunderstorm](storm-electricity.md#theory-14.3.2-p29), we asked what the ice carried into an updraft. Here we also need to know **which air reached each inlet**. What did the wind bring from afar? How much survived the journey? Did it reach the inlet’s height? Arctic haze shows why all three questions matter. We’ll use other Arctic sites to see how each process works, then compare [three histories that agree at the coast](#theory-14.4.2-p10).

<a id="theory-14.4.1"></a>
## 14.4.1 Seasonal transport and removal

### What reaches the Arctic in winter?

<a id="theory-14.4.1-p1"></a>
*Arctic haze* is the recurring buildup of transported pollution particles during the cold season. At Zeppelin Observatory in Svalbard, 472 m above sea level, 50-day backward calculations for a black carbon tracer in 2014–2018 showed a long reach into northern Eurasia in December–March. In June–August the station was sensitive mainly to emissions over the ocean. In winter during 2014–2017, low light absorption by particles often went with a route over the North Atlantic. Those calculations include losses along the way. Low sensitivity to distant emissions could mean that little air came that way or that few particles survived. [[2]](#platt "Platt et al. (2022) · §3.2, Figs. 4–5 · seasonal and within-winter sensitivity")

<a id="theory-14.4.1-p2"></a>
When did particle numbers peak? In a separate 2000–2010 record at Zeppelin, the larger, long-lived particles known as the accumulation mode peaked in March–May, followed by a rapid shift toward smaller particles. To explain a spring sample, follow [the arriving air](air-mass-histories.md#theory-7.4.1-p12) through the clouds it crossed. Cloud drops can collect particles. Evaporating drops can return particulate material to the air. Precipitation that carries the material to the surface removes it. A dry day at the inlet tells us little about that earlier loss. [[2]](#platt "Platt et al. (2022) · §5.2, Fig. 8 · seasonal size spectra") [[3]](#seinfeld "Seinfeld and Pandis (2016) · ch. 20 opening and §20.1 · capture, return and deposition")

<a id="theory-14.4.1-p3"></a>
How much can removal matter with the same winds? Browse and colleagues kept meteorology and emissions fixed and changed how clouds removed particles in a model. At Alert, Canada, suppressing scavenging of soluble aerosol in frontal and convective clouds below −15 °C raised the correlation between modeled and observed seasonal sulfate from −0.39 to 0.72. Adding low-cloud drizzle and extending the cold cutoff to low clouds gave almost the same correlation, 0.71, yet the mean bias worsened from −18% to −52%. The final run underestimated mean surface sulfate, expressed as sulfur, by about half. [[4]](#browse "Browse et al. (2012) · §6, Tables 1–4 and Fig. 7b · Alert sulfate as sulfur, 2000–2002")

### Which layer reaches the inlet?

<a id="theory-14.4.1-p4"></a>
Aircraft near Alert in April 2015 found a mean of 31.5 ng of refractory black carbon per standard cubic metre at pressures above 920 hPa, low in the atmosphere. Higher up, at 730 hPa, the mean reached 69 in the same units, with a wide middle half of the measurements (4–157). These profiles show how a low inlet can miss a maximum aloft. They give no salt concentration for Alaska. Here standard air volume refers to 273.15 K and 1013.25 hPa. The instrument measured heat-resistant carbon cores 85–704 nm in mass-equivalent diameter. A stable layer resists vertical displacement. If mixing resumes, richer air above can raise the surface reading and cleaner air can lower it. [[5]](#schulz "Schulz et al. (2019) · §§2.1–2.2.1 and 3.2, Fig. 4a · airborne carbon profiles")

<a id="theory-14.4.1-p5"></a>
Back at the coast, the route sets what arrives, removal changes what survives and mixing determines what reaches the sampler. Could spray arriving from the lead and salt released over snow give the same reading at the coast? Apply [conservation of mass in a fixed box](air-mass-histories.md#theory-7.4.1-p9) to dry salt. The symbols below refer to this layer. Put a fixed boundary just downwind of the lead. From there to the coast, treat the air over snow as one well-mixed layer of fixed depth $H$ in metres. Let $C$ be dry salt mass in a chosen particle size range per **actual** volume of air in µg/m³ and $t$ elapsed time in hours. Hold air density constant. Keep salt in suspended droplets in the inventory and assume no chemical changes or transfers across the dry size limits.

<a id="theory-14.4.1-p6"></a>
**Two inputs supply salt.** Wind replaces air horizontally at a fractional rate $a$ in h⁻¹. Incoming air carries $C_u$ µg/m³, where $u$ means upwind. The lead contributes only through that air. There is no open water inside the layer’s footprint. Snow supplies dry salt in the chosen range at an effective rate $F_S$ per unit ground area in µg/(m² h), with $S$ for snow. This hourly mass input includes release by grains already aloft at any height in the layer. It differs from the number crossing a plane at 10 m in §11.3. As in [the spray budget](../marine/spray-flux.md#theory-11.3.2-p4), keep production separate from later deposition.

<a id="theory-14.4.1-p7"></a>
**Four paths remove salt.** Mixed air leaves as incoming air replaces it. Across the top, $w$ is the thickness of air exchanged in each direction per hour. It describes two-way exchange here, unlike the mean vertical wind in §7.4. At the surface, $v_d$ is the dry deposition speed referenced to the layer mean. Both speeds are in m/h. Here $d$ on a speed means deposition. Take the air above to be free of this salt. Let $\lambda$ be the fractional rate of wet removal in h⁻¹. Treat all rates and the incoming concentration as constant.

<a id="theory-14.4.1-p8"></a>
Spread the snow input through the layer depth to compare it with the incoming salt per cubic metre. Our layer gains salt at rate $J$ in µg/(m³ h) and loses a fraction per unit time $K$ in h⁻¹. For positive $K$, the steady concentration $C_*$, with a star for steady state, is the supply divided by the loss rate.

<a id="theory-14.4.1-eq1" tabindex="-1"></a>
[Equation 14.4.1.1](#theory-14.4.1-eq1) · Salt in a fixed layer

$$
\begin{aligned}
J &= aC_u+F_S/H,\\
K &= a+\lambda+(w+v_d)/H,\\
\frac{\mathrm d C}{\mathrm d t} &= J-KC,\\
C_* &= J/K.
\end{aligned}
$$

<a id="theory-14.4.1-p9"></a>
The same retained mass per square metre gives twice the concentration increment in half the depth. At steady state there is a catch. A shallower layer also loses a larger fraction each hour through its top and bottom. If dry deposition alone balances snow release, depth cancels and the concentration is $F_S/v_d$. With several losses, [the depth test](#theory-14.4.2-fig1) depends on how salt enters.

<details class="theory-proof">
<summary>Show full derivation · How quickly does the layer forget its starting concentration?</summary>

<a id="theory-14.4.1-p10"></a>
Above each square metre the inventory is $B=HC$ in µg/m². During a short time $\mathrm d t$, horizontal replacement brings in a thickness $aH\,\mathrm d t$ of air and pushes out as much mixed air. Top exchange replaces thickness $w\,\mathrm d t$ with clean air. Multiply each thickness by the concentration it carries, add snow production and subtract wet and dry losses. Divide by the time interval and take its limit to zero.

<a id="theory-14.4.1-eq2" tabindex="-1"></a>
[Equation 14.4.1.2](#theory-14.4.1-eq2) · Mass change per unit area

$$
\begin{aligned}
\frac{\mathrm d B}{\mathrm d t}
&= aHC_u+F_S-aHC\\
&\quad -wC-\lambda HC-v_d C.
\end{aligned}
$$

<a id="theory-14.4.1-p11"></a>
Each term has units of µg/(m² h). Divide by the constant depth and collect the terms multiplying concentration to recover [the layer equation](#theory-14.4.1-eq1). Set the derivative to zero for steady state. Subtract that balance from the time-dependent one. The difference from steady state decays at fractional rate $K$. Multiplying by the exponential $e^{Kt}$ makes the product constant. Write $C_0$ for the concentration at time zero.

<a id="theory-14.4.1-eq3" tabindex="-1"></a>
[Equation 14.4.1.3](#theory-14.4.1-eq3) · Approach to balance

$$
\begin{aligned}
\frac{\mathrm d}{\mathrm d t}\big[(C-C_*)e^{Kt}\big]&=0,\\
C(t)&=C_*+(C_0-C_*)e^{-Kt}.
\end{aligned}
$$

<a id="theory-14.4.1-p12"></a>
At zero time we recover the starting value. After several intervals of length $1/K$, little of the initial difference remains. If $K=0$, the balance instead gives $C(t)=C_0+Jt$. With salt above, replace the top loss in [the area budget](#theory-14.4.1-eq2) by the exchange speed times the concentration above minus the same speed times the layer concentration. Equal concentrations then give zero net exchange.

</details>

<a id="theory-14.4.2"></a>
## 14.4.2 Snow sublimation and marine alternatives

### What changed when observers saw blowing snow?

<a id="theory-14.4.2-p1"></a>
What evidence would justify including a snow source in the balance? Return to the snow-covered tundra about 5 km inland near Utqiaġvik, 3 April–7 May 2016. Wind drives both spray and blowing snow. Compare windy periods with and without detected snow motion. Chen’s team used wind at 9.7 m and temperature at 1.3 m to predict when snow would blow. At stations about 5–6 km from the inlet, airport reports and laser measurements of light scattered back from the air together identified blowing snow during **57% of the predicted time**. The authors called the remaining predicted time “falsely predicted.” The laser test also used wind speed. Shallow drift could escape the beam, and falling snow could mask blowing snow in an airport report. Neither station measured snow motion at the inlet. [[1]](#chen "Chen et al. (2022) · §§2.1 and 3.1, Tables 1–2 and Figs. 1–2 · site and detection")

<a id="theory-14.4.2-p2"></a>
The [sixfold comparison](#theory-14.4-p1) used low winds below 4 m/s. Compare instead with periods above the predicted threshold without detection. Mean particle number concentrations during detected blowing snow were still **37–126% higher** across the six 10–60 nm bins. The range describes differences among bins. At 100–300 nm the authors found no statistically significant difference. Even the windy groups differed in mean speed, 11 m/s with detection and 10 m/s without. The instrument sorted particles by how they moved in an electric field, starting 4 April. It could count those extra particles without identifying their salt content. [[1]](#chen "Chen et al. (2022) · §2.2, Table 2, §3.2, p. 15270 and Fig. 3 · mobility sizes and windy comparison")

<a id="theory-14.4.2-p3"></a>
At a separate observatory, daily filters collected particles below 1.1 µm in aerodynamic diameter, a size based on settling behavior. With blowing snow detected, sodium averaged 0.5 ± 0.3 µg/m³. The other means were 0.3 ± 0.1 µg/m³ for false predictions and 0.1 ± 0.2 µg/m³ in low winds. Each spread is one standard deviation. We quote the sodium values as published. We have not converted them to a different air volume basis. The layer budget tracks all the dry salt, including the ions that accompany sodium. Those daily samples pooled many sizes. They cannot tell us what was in the extra 10–60 nm particles. [[1]](#chen "Chen et al. (2022) · §§2.2 and 3.3.3, Fig. 4 · daily sodium samples")

<a id="theory-14.4.2-p25"></a>
The nearest lead lay about 7 km upwind. At 10 m/s the trip would take about 12 minutes in a straight line. That puts spray within reach in both windy groups, although no one tracked these particles from the lead. The ion measurements fit spray from open water. They also allow spray deposited earlier on snow and released again. [[1]](#chen "Chen et al. (2022) · §3.2, p. 15272, §3.3.4 and §4 · lead distance and spray")

### When could the ice disappear?

<a id="theory-14.4.2-p4"></a>
Over open water, [bursting bubbles eject drops](../marine/spray-drops.md#theory-11.2.1) that can dry to salt particles. Over snow, airborne ice can *sublimate*, passing directly to water vapor and leaving salt behind. Look for a delay between lifting the snow and losing the ice. On the central Arctic pack ice during the MOSAiC expedition, snow was already aloft on 26 March 2020 when relative humidity with respect to ice exceeded 100%. The stronger aerosol signal followed as the air dried below ice saturation around 27–28 March. The optical particle counter at 2 m measured ambient particles 0.5–20 µm across. The March series lacks matching salt chemistry. A delay also occurred in December below saturation. Humidity alone cannot time every release. [[6]](#ranjith "Ranjithkumar et al. (2025) · Table 1 and §3.1, Figs. 5–6 · ambient size spectra and humidity")

<a id="theory-14.4.2-p15"></a>
A different comparison on the same expedition strengthens the case for snow. On 2–6 December 2019, Gong and colleagues identified an event using wind and airborne snow independently of aerosol counts. Dried 10–300 nm counts rose while black carbon stayed low. Even assigning all measured sulfate to those sizes could explain at most 64% of their estimated particle mass during the event. Other material could share the remainder. Across the wider record, the team reported no correlation between 10–300 nm number concentrations and estimated spray flux from leads along the incoming air paths. The authors favored snow, with room for spray. That winter evidence leaves the Alaskan spring source split open. [[7]](#gong "Gong et al. (2023) · event 2, Figs. 1–2, p. 772 and Methods · selection, sulfate and lead predictions")

### How does splitting the salt change particle size?

<a id="theory-14.4.2-p5"></a>
Even if a grain loses all its ice, the number of particles it leaves tells us little about the mass of salt without their sizes. Use the compact-grain model of Yang and colleagues as presented by Chen and colleagues. Let $D$ be the diameter of an ice sphere representing the grain’s mass and $s$ the numerical salinity in grams of salt per kilogram of grain. The salt mass fraction is $s/1000$. Use material densities $\rho_i=917$ kg/m³ for ice and $\rho_s=2160$ kg/m³ for salt represented by sodium chloride. The subscripts $i$ and $s$ on density mean ice and salt. [[1]](#chen "Chen et al. (2022) · §1, Eq. 2 · densities and salinity convention") [[8]](#yang "Yang et al. (2019) · §3.2.1 · single residue and material densities")

<a id="theory-14.4.2-p6"></a>
Suppose all ice disappears and all the salt forms $N_p$ identical compact dry spheres, with $p$ for particles. This count is a positive integer and salinity is positive. Assume no other solids. Each sphere has diameter $d$ in the same length units as the grain. Conserving salt gives the diameter of each residue. [[1]](#chen "Chen et al. (2022) · Eq. 2 and §4 · conditional residue size and uncertain yield") [[8]](#yang "Yang et al. (2019) · Eq. 11 · equal residues")

<a id="theory-14.4.2-eq1" tabindex="-1"></a>
[Equation 14.4.2.1](#theory-14.4.2-eq1) · Dry diameter per residue

$$
d=D\left(\frac{s\rho_i}{1000N_p\rho_s}\right)^{1/3}.
$$

<a id="theory-14.4.2-p7"></a>
Try a hypothetical 20 µm grain with 0.010 g/kg of salt. One residue measures 0.324 µm. Split the same salt eight ways and each measures 0.162 µm. **Eight times the number, half the diameter, the same total salt mass.** Both diameters exceed 60 nm. Neither explains the extra small particles in Alaska. A size-selective inlet could miss one set entirely. The calculation cannot tell us how many particles actually detach or how much ice disappears before the inlet.

<details class="theory-proof">
<summary>Show full derivation · Which quantity survives the split?</summary>

<a id="theory-14.4.2-p8"></a>
A sphere’s volume is the circle constant $\pi$ times its diameter cubed divided by six. Multiply by density for mass. Sum the dry masses and equate them to the salt fraction of the grain mass. Use metres for diameters with densities in kg/m³.

<a id="theory-14.4.2-eq2" tabindex="-1"></a>
[Equation 14.4.2.2](#theory-14.4.2-eq2) · Salt conserved in one grain

$$
\begin{aligned}
N_p\rho_s\frac{\pi d^3}{6}
&=\frac{s}{1000}\rho_i\frac{\pi D^3}{6},\\
\frac{d^3}{D^3}&=\frac{s\rho_i}{1000N_p\rho_s}.
\end{aligned}
$$

<a id="theory-14.4.2-p9"></a>
The density ratio and mass fraction are dimensionless. Take the positive cube root to get [the dry diameter](#theory-14.4.2-eq1). Eight spheres of half the diameter have eight times one eighth of the original volume. Here each grain supplies 3.84 × 10⁻⁸ µg of salt. The snow input of 80 µg/(m² h) in the example below would require about 579,000 such grains per square metre every second, dividing by the mass per grain and by 3,600 seconds per hour. This is a supply requirement we could test. With zero salinity there would be no salt residues to count.

</details>

### How can three histories give the same coastal record?

<a id="theory-14.4.2-p10"></a>
Suppose we could measure dry salt mass continuously at the coast. Construct three histories in a 100 m layer. Give each the same background of 0.40 µg/m³ in incoming air. Supply the extra salt by spray upstream, by snow inside the layer or by both. Choose a horizontal replacement rate of 0.5 h⁻¹, wet removal of 0.2 h⁻¹, top exchange of 20 m/h and dry deposition speed of 10 m/h. These choices illustrate [the layer balance](#theory-14.4.1-eq1) independently of either campaign.

<a id="theory-14.4.2-p11"></a>
Each hour the layer imports the salt in 50 m of air. Multiply the incoming concentration by that thickness and add the local production over the same hour.

| Extra salt from | Incoming (µg/m³) | Import (µg/m² per hour) | Snow (µg/m² per hour) |
| --- | ---: | ---: | ---: |
| Upstream spray | 2.00 | 100 | 0 |
| Local snow | 0.40 | 20 | 80 |
| Both | 1.20 | 60 | 40 |

<a id="theory-14.4.2-p12"></a>
Every row supplies 100 µg/m² per hour. Spread through 100 m, that gives $J=1$ µg/(m³ h). The common loss rate is $K=1$ h⁻¹. At 1 µg/m³, horizontal outflow, wet removal, top exchange and deposition remove 50, 20, 20 and 10 µg/m² per hour respectively. Now start all three layers at 0.20 µg/m³. At any given concentration they gain and lose salt at identical rates, so they stay together. The gap to steady state shrinks exponentially. After each interval of $1/K$, here one hour, about 37% of the previous gap remains. [The same curve](#theory-14.4.1-eq3) reaches 0.706 after one hour and 0.960 µg/m³ after three. **Even a continuous record agrees at every instant.**

<a id="theory-14.4.2-p13"></a>
Would counting particles help? The [20 µm grain](#theory-14.4.2-p7) contains 3.84 × 10⁻⁸ µg of salt. Give each particle one eighth of that mass, or 4.80 × 10⁻⁹ µg. Assume equal sampling efficiency, no collisions and no other particles. Dividing 1 µg/m³ by that mass gives about 208 million particles per cubic metre. One cubic metre contains a million cubic centimetres. All three histories give about 208 particles/cm³. Different particle masses could break this tie.

### What changes in a shallower layer?

<a id="theory-14.4.2-p14"></a>
Predict the order at 50 m before following the curves away from their crossing. Keep the incoming concentrations and the snow inputs in the table fixed. Half as much air now enters per square metre each hour. The local snow still supplies the same mass per square metre.

<a id="theory-14.4.2-fig1"></a>
![At 50 m, steady dry salt concentrations in µg/m³ are 1.385 for local snow, 1.077 for both sources and 0.769 for upstream spray. The curves meet at 100 m and 1.000 µg/m³, then reverse order.](../../images/arctic-haze/charts.svg)

**Figure 14.4.2.1.** Each depth represents a separate steady layer with clean air above. Below 100 m the local snow case gives the highest concentration. Above 100 m the larger volume of incoming air favors upstream spray. All cases include background salt and use the same exchange and removal coefficients.

<a id="theory-14.4.2-p16"></a>
Reproduce the crossing and the shallow comparison with Python. The code uses hours, metres and micrograms, written as `ug` in the output. Divide the supply per unit volume by the fractional loss rate for each steady layer.

```python
"""Separate steady layers with clean air above."""

replacement = 0.5  # per hour
wet_removal = 0.2  # per hour
deposition = 10  # m/h
top_exchange = 20  # m/h

# History, incoming dry salt (ug/m^3), snow flux (ug/m^2/h)
histories = [
    ("Upstream spray", 2.00, 0),
    ("Local snow", 0.40, 80),
    ("Both", 1.20, 40),
]

print("Depth   History         Dry salt (ug/m^3)")
for depth in (100, 50):  # m
    boundary_loss = (deposition + top_exchange) / depth
    loss_rate = replacement + wet_removal + boundary_loss
    for history, incoming, snow_flux in histories:
        supply_rate = replacement * incoming + snow_flux / depth
        concentration = supply_rate / loss_rate
        print(f"{depth:3} m   {history:16}{concentration:.3f}")
```

```text
Depth   History         Dry salt (ug/m^3)
100 m   Upstream spray  1.000
100 m   Local snow      1.000
100 m   Both            1.000
 50 m   Upstream spray  0.769
 50 m   Local snow      1.385
 50 m   Both            1.077
```

<a id="theory-14.4.2-p17"></a>
At 50 m, the pure cases differ by about 0.615 µg/m³ using unrounded values. Now double the replacement rate to 1 h⁻¹ at that depth. Each hour 50 m of air enters again and all three inputs return to 100 µg/m² per hour. The common steady value becomes 1.111 µg/m³. We need the airflow as well as the depth. Following a layer as it grows would also require accounting for the salt in the air it takes in.

### Where would the second inlet help?

<a id="theory-14.4.2-p18"></a>
Return to the 100 m layer with clean air above and a steady coastal reading of 1 µg/m³. To infer the snow input, subtract horizontal import from total loss per unit area. Rearranging [the steady balance](#theory-14.4.1-eq1) gives $F_S=H(K C_*-a C_u)$. Here the losses total 100 µg/(m² h).

<a id="theory-14.4.2-p23"></a>
Sample just after the lead and before the snow. Suppose the incoming air carries 1.20 ± 0.30 µg/m³, with the uncertainty a hard bound. The interval excludes both pure cases in the table. Import supplies 60 ± 15 µg/m² per hour. Subtract that from the required 100 and snow supplies **40 ± 15 µg/m² per hour**, provided all other terms are exact. At this coastal concentration, a dry deposition speed of 10 ± 5 m/h adds up to 5 µg/(m² h) of uncertainty in the loss. If both errors can reach their extremes together, the snow estimate becomes 40 ± 20 µg/(m² h). Now hold deposition fixed again. Widen the incoming concentration bound to ±0.80 µg/m³ and both pure cases just fit. They sit at the endpoints, 0.40 and 2.00 µg/m³.

<a id="theory-14.4.2-p21"></a>
What if [salt mixes down from above](#theory-14.4.1-p12)? At the same exchange speed of 20 m/h, each 1 µg/m³ aloft reduces the required snow input by 20 µg/(m² h). Air carrying 2 µg/m³ supplies 40 µg/m² per hour. At the steady coastal reading of 1 µg/m³, the layer still exports 20 µg/(m² h) through the top, as in [the original budget](#theory-14.4.1-eq2). With 1.20 µg/m³ coming in horizontally, the two air currents supply all 100 µg/m² per hour. **The same two inlet records now fit zero release from snow.** This substitution works at every depth in the plot. Both the input from above and the snow input are rates per unit area. Dividing either by the same depth gives the same supply per cubic metre when the two rates match.

<a id="theory-14.4.2-p19"></a>
**Match the air first.** Sample the same dry sizes across the incoming layer, weighting by airflow. Match the path, travel time and preceding hours of inflow to the coastal record. Use vertical profiles to locate the layer top and measure salt above it. Use the wind and travel distance to estimate how quickly air crosses the snow. Before applying the steady balance, check that the coastal reading has settled and bound the layer depth, air replacement rate, exchange across the top, wet removal rate and dry deposition speed.

<a id="theory-14.4.2-p22"></a>
**Then test each source.** Did the lead itself add salt? Compare the new inlet with a sample taken before the lead.

<a id="theory-14.4.2-p24"></a>
Repeat the comparison with detected snow, predicted but undetected snow and low winds. Measure grain motion, salinity and humidity over snow, and look for upward salt flux above the region where grains lose ice. A measurement below that region could miss the release. Even above it, downward transport of older particles can outweigh upward transport of new ones. A downward net flux alone cannot rule out a source.

<a id="theory-14.4.2-p20"></a>
Even if the concentration falls toward the coast, snow could have supplied salt along the way. After accounting for transport and losses, does the budget still require a local input? An upward salt flux and enough sublimating salty grains would strengthen the case for release over snow. That salt could still have arrived on the snow as spray. In [§14.5](snow-impurities.md#theory-14.5-p1) we turn to what stays behind. When a snowpack darkens, how can we distinguish the arrival of light-absorbing particles from changes in the snow grains themselves?

[Part III opening and symbols](../parts/part-iii/index.md) · [Index for Part III](../parts/part-iii/subject-index.md)

## Sources

<a id="chen"></a>
[1] Q. Chen and others (2022). [Atmospheric particle abundance and sea salt aerosol observations in the springtime Arctic: a focus on blowing snow and leads](https://doi.org/10.5194/acp-22-15263-2022). *Atmospheric Chemistry and Physics* 22, 15263–15285. [§1, Eq. 2, p. 15265](https://acp.copernicus.org/articles/22/15263/2022/acp-22-15263-2022.pdf#page=3) (PDF 3), [§§2.1–3.2, pp. 15266–15272](https://acp.copernicus.org/articles/22/15263/2022/acp-22-15263-2022.pdf#page=4) (PDF 4–10), Tables 1–2 and Figs. 1–3, [§§3.3–4, pp. 15272–15279](https://acp.copernicus.org/articles/22/15263/2022/acp-22-15263-2022.pdf#page=10) (PDF 10–17), Figs. 4–5, especially §3.3.3, pp. 15274 and 15276 (PDF 12 and 14) for sodium. Return to [the coastal question](#theory-14.4-p1), [snow detection](#theory-14.4.2-p1), [particle counts](#theory-14.4.2-p2), [sodium](#theory-14.4.2-p3), [lead distance](#theory-14.4.2-p25), [the grain](#theory-14.4.2-p5) or [residue size](#theory-14.4.2-p6).

<a id="platt"></a>
[2] S. M. Platt and others (2022). [Atmospheric composition in the European Arctic and 30 years of the Zeppelin Observatory, Ny-Ålesund](https://doi.org/10.5194/acp-22-3321-2022). *Atmospheric Chemistry and Physics* 22. [Altitude, p. 3321](https://acp.copernicus.org/articles/22/3321/2022/acp-22-3321-2022.pdf#page=1) (PDF 1), [siting and §3.2, pp. 3327–3329](https://acp.copernicus.org/articles/22/3321/2022/acp-22-3321-2022.pdf#page=7) (PDF 7–9), Figs. 4–5, and [§5.2, pp. 3340–3341](https://acp.copernicus.org/articles/22/3321/2022/acp-22-3321-2022.pdf#page=20) (PDF 20–21), Fig. 8 (data from Tunved and colleagues, 2013). Return to [the winter routes](#theory-14.4.1-p1) or [the spring maximum](#theory-14.4.1-p2).

<a id="seinfeld"></a>
[3] J. H. Seinfeld and S. N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. Wiley, ISBN 9781118947401. Chapter 20 opening and §20.1, pp. 856–857 (PDF 884–885), Fig. 20.1, paths 2 and 3. Return to [capture and removal](#theory-14.4.1-p2).

<a id="browse"></a>
[4] J. Browse and others (2012). [The scavenging processes controlling the seasonal cycle in Arctic sulphate and black carbon aerosol](https://doi.org/10.5194/acp-12-6775-2012). *Atmospheric Chemistry and Physics* 12. [§2, p. 6777](https://acp.copernicus.org/articles/12/6775/2012/acp-12-6775-2012.pdf#page=3) (PDF 3), [§6, pp. 6783–6784](https://acp.copernicus.org/articles/12/6775/2012/acp-12-6775-2012.pdf#page=9) (PDF 9–10), Tables 1–2, [Fig. 7b, p. 6786](https://acp.copernicus.org/articles/12/6775/2012/acp-12-6775-2012.pdf#page=12) (PDF 12) and [Tables 3–4, p. 6788](https://acp.copernicus.org/articles/12/6775/2012/acp-12-6775-2012.pdf#page=14) (PDF 14). Return to [the fixed-weather comparison](#theory-14.4.1-p3).

<a id="schulz"></a>
[5] H. Schulz and others (2019). [High Arctic aircraft measurements characterising black carbon vertical variability in spring and summer](https://doi.org/10.5194/acp-19-2361-2019). *Atmospheric Chemistry and Physics* 19. [§§2.1–2.2.1, pp. 2363–2365](https://acp.copernicus.org/articles/19/2361/2019/acp-19-2361-2019.pdf#page=3) (PDF 3–5), Table 1, and [§§3.1–3.2, pp. 2367–2369](https://acp.copernicus.org/articles/19/2361/2019/acp-19-2361-2019.pdf#page=7) (PDF 7–9), Fig. 4a. Return to [the elevated maximum](#theory-14.4.1-p4).

<a id="ranjith"></a>
[6] A. Ranjithkumar and others (2025). [Direct observation of Arctic Sea salt aerosol production from blowing snow and modeling over a changing sea ice environment](https://doi.org/10.1525/elementa.2024.00006). *Elementa* 13, 00006. [§2, Table 1, pp. 4–6](https://nora.nerc.ac.uk/id/eprint/538868/1/elementa.2024.00006.pdf#page=4) (PDF 4–6) and [§3.1, pp. 9–12](https://nora.nerc.ac.uk/id/eprint/538868/1/elementa.2024.00006.pdf#page=9) (PDF 9–12), Figs. 5–6. Return to [the March delay](#theory-14.4.2-p4).

<a id="gong"></a>
[7] X. Gong and others (2023). [Arctic warming by abundant fine sea salt aerosols from blowing snow](https://doi.org/10.1038/s41561-023-01254-8). *Nature Geoscience* 16, 768–774. [Figs. 1–2, pp. 769–771](https://repository.library.noaa.gov/view/noaa/58521/noaa_58521_DS1.pdf#page=2) (PDF 2–4), [lead comparison, p. 772](https://repository.library.noaa.gov/view/noaa/58521/noaa_58521_DS1.pdf#page=5) (PDF 5) and [Methods, event identification and Arctic open leads](https://repository.library.noaa.gov/view/noaa/58521/noaa_58521_DS1.pdf#page=8) (unnumbered, PDF 8). Return to [the December event](#theory-14.4.2-p15).

<a id="yang"></a>
[8] X. Yang and others (2019). [Sea salt aerosol production via sublimating wind-blown saline snow particles over sea ice: parameterizations and relevant microphysical mechanisms](https://doi.org/10.5194/acp-19-8407-2019). *Atmospheric Chemistry and Physics* 19, 8407–8424. [§3.2.1, p. 8411](https://acp.copernicus.org/articles/19/8407/2019/acp-19-8407-2019.pdf#page=5) (PDF 5), especially Eq. 11. Return to [the grain model](#theory-14.4.2-p5) or [splitting the salt](#theory-14.4.2-p6).

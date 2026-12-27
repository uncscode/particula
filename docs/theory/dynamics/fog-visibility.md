---
theorySection: true
theorySymbols:
  S: local-saturation-ratio@theory-14.1.1-p1
  e: local-vapour-pressure@theory-14.1.1-p1
  T: local-absolute-temperature@theory-14.1.1-p1
  W: local-liquid-water-per-air-volume@theory-14.1.1-p4
  w: local-vapour-per-dry-mass@theory-14.1.1-p4
  ρ: local-density@theory-14.1.1-p4
  p: local-total-pressure@theory-14.1.1-p7
  R: local-specific-gas-constant@theory-14.1.1-p7
  L: local-latent-heat@theory-14.1.1-p8
  c: local-specific-heat@theory-14.1.1-p8
  C: local-gas-heat-capacity-per-dry-mass@theory-14.1.1-p10
  l: local-liquid-per-dry-mass@theory-14.1.1-p10
  h: local-enthalpy-per-dry-mass@theory-14.1.1-p10
  f: local-cold-dry-mass-fraction@theory-14.1.1-p14
  χ: local-vapour-diffusivity@theory-14.1.1-p19
  D: diameter@theory-14.1.1-p18
  r: radius@theory-14.1.1-p18
  κ: local-hygroscopicity-parameter@theory-14.1.1-p18
  A: local-kelvin-length@theory-14.1.1-p18
  σ: local-surface-tension@theory-14.1.1-p18
  G: local-growth-coefficient@theory-14.1.1-p19
  k: local-thermal-conductivity@theory-14.1.1-p19
  t: local-time@theory-14.1.1-p19
  β: local-extinction-coefficient@theory-14.1.2-p2
  V: local-optical-range@theory-14.1.2-p2
  I: local-direct-flux@theory-14.1.2-p3
  s: local-path-distance@theory-14.1.2-p3
  π: local-circle-constant@theory-14.1.1-p19
  N: number-concentration@theory-14.1.2-p4
  Q: local-extinction-efficiency@theory-14.1.2-p4
  i: bin-index@theory-14.1.2-p6
  M: local-diameter-moment@theory-14.1.2-p6
  j: local-moment-order@theory-14.1.2-p6
  H: local-layer-depth@theory-14.1.2-p13
  F: local-net-heating@theory-14.1.2-p13
  v: local-fall-speed@theory-14.1.2-p27
  μ: local-dynamic-viscosity@theory-14.1.2-p27
  g: local-gravity@theory-14.1.2-p27
description: On a Finnish hill the humidity read 100% twice. Follow the water into drops to see why the optical range could be 119 m one morning and 370 m another.
---

# 14.1 Fog onset, visibility and clearing

<a id="theory-14.1"></a>
<a id="theory-14.1-fig1"></a>
![Two different mornings on the same Finnish hilltop, both at a reported 100% relative humidity. The same trees and post stand out nearby. Fog nearly hides the station in one view. These drawings illustrate the contrast without a distance scale.](../../images/fog-visibility/toc.svg)

<a id="theory-14.1-p1"></a>
On two September mornings at Sammaltunturi in Finland, the humidity sensor read 100%. The temperatures differed by just 0.15 °C. From ten minutes of weather sensor readings on each morning we calculated an optical range of **119 m** one day and **370 m** the other. That range estimates how far a beam travels before only 5% of its light remains. We chose these mornings for their striking difference. What did the humidity reading miss? It tells us how close the vapour is to saturation. It leaves out how much liquid hangs in the air and how the drops share it. [[1]](#pace "Doulgeris et al. · PaCE 2022 v3 · our ten-minute comparisons") [[2]](#station "Doulgeris et al. (2025) · pp. 6498–6502 · hilltop instruments and cloud selection")

## Knowledge graph

<a id="theory-14.1-fig2"></a>
<img src="../../images/fog-visibility/graph.svg" width="440" alt="Cooling or mixing can supply liquid. Particles compete for vapour and some grow into drops. In equal air volumes with one drop size each, eight times the water at fixed count gives four times the projected area. Eight times the drops at fixed water doubles the area. At equal extinction efficiency and unchanged background, more area shortens the range. Drops can settle out or shrink. Wet haze can dim the view as fog forms and after it clears." />

<a id="theory-14.1-p2"></a>
As saturated air cools, some vapour can condense. Which particles take it up, and how much area do the drops show to the light? Compare equal volumes of air. On the hill both the water and the drop count changed. Here we change one at a time. Hold the count fixed, as on the left. Eight times the water doubles each radius and gives four times the area. Now hold the water fixed, as on the right. Eight small drops hold as much water as one large drop. Each has half its radius and a quarter of its area. Eight quarters make twice the area facing the light. Even particles too small to count as fog drops can dim the view.

<a id="theory-14.1-p3"></a>
[§14.1.1](#theory-14.1.1) follows the air as it cools. [§14.1.2](#theory-14.1.2) works out the range, tests it on the hill and asks how the fog clears. We made up the examples of cooling, growth and clearing. The hilltop records come from cloud touching the ground during the Pallas Cloud Experiment (PaCE). They cannot tell us how that cloud formed.

<a id="theory-14.1.1"></a>
## 14.1.1 Thermal history and activation

### How can the air keep cooling at 100%?

<a id="theory-14.1.1-p1"></a>
Relative humidity tells us about vapour. Divide its pressure $e$ by the [saturation pressure](../thermodynamics/vapor-pressure.md) over flat liquid water at the same temperature $T$ in kelvin. The result is the saturation ratio $S=e/e_{\text{s}}(T)$. Multiply by 100 to get relative humidity in percent. There is no term for liquid water in that reading.

<a id="theory-14.1.1-p2"></a>
On a clear night the ground can radiate more heat than it receives. In a light wind the air next to it cools. This is one way to make *radiation fog*. Once the fog thickens, much of the cooling can take place at its top. That can stir the layer and carry cool air down. [How deep the stirring goes](boundary-layer.md) matters for the amount of water in each cubic metre. [[3]](#stull "Stull (2017) · pp. 175–177 · cooling at the ground and fog top")

<a id="theory-14.1.1-p3"></a>
Wind can also carry warm, damp air over a [colder surface](surface-contrasts.md). Give the air enough time to cool on the way and *advection fog* can form. Or the wind can bring in fog that formed elsewhere. At a fixed station these two histories can end with the same reading. [[4]](#clouds "Lohmann and Mahrt (2026) · pp. 19–21 · routes to fog")

<a id="theory-14.1.1-p4"></a>
Follow a parcel of air instead. Start at 8 °C and 1,000 hPa with 8.27 g of water vapour per cubic metre, just saturated. Cool it at constant pressure. Let drops take up all the vapour in excess of saturation and keep every drop. Count vapour by its mass $w$ per kilogram of dry air. The dry air stays with us even as the parcel shrinks. Multiply the loss in $w$ by the final dry air density $\rho_{\text{d,f}}$ to get the liquid water content $W$ in kg/m³. Here $w_{\text{s}}$ is the mass of vapour at saturation in kilograms per kilogram of dry air. The subscripts $\text{i}$ and $\text{f}$ mark the start and finish.

<a id="theory-14.1.1-eq1" tabindex="-1"></a>
[Equation 14.1.1.1](#theory-14.1.1-eq1) · Water that has condensed

$$
W=\rho_{\text{d,f}}\,[w_{\text{s}}(T_{\text{i}})-w_{\text{s}}(T_{\text{f}})].
$$

<a id="theory-14.1.1-p5"></a>
A fall of just **0.177 °C** puts 0.10 g/m³ into drops. Both ends of the calculation have 100% relative humidity. Condensation releases heat. Without it, the same heat loss would have cooled the gas by **0.376 °C**. The *equivalent cooling* of 0.376 °C measures the heat removed. A thermometer records the fall of 0.177 °C.

<a id="theory-14.1.1-p6"></a>
Suppose we remove heat at one equivalent degree per hour. It takes about 23 minutes to make that much liquid. If the thermometer itself falls one degree per hour, it takes about 11 minutes. The thermometer already records the effect of the heat released by condensation. Correcting that reading again would turn 11 minutes into about 23.

<details class="theory-proof">
<summary>Show full derivation · How much liquid a degree of cooling makes</summary>

<a id="theory-14.1.1-p7"></a>
Write $p=100000$ Pa for total pressure. Dry air and vapour have specific gas constants $R_{\text{d}}=287.05$ and $R_{\text{v}}=461.5$ J kg⁻¹ K⁻¹. Their partial pressures divided by their respective gas constants and temperature give their densities. Divide vapour density by dry air density to obtain

<a id="theory-14.1.1-eq2" tabindex="-1"></a>
[Equation 14.1.1.2](#theory-14.1.1-eq2)

$$
\begin{aligned}
\rho_{\text{d}}&=\frac{p-e}{R_{\text{d}}T},\\
w&=\frac{R_{\text{d}}}{R_{\text{v}}}\frac{e}{p-e}.
\end{aligned}
$$

<a id="theory-14.1.1-p8"></a>
Use the [Clausius–Clapeyron relation](../thermodynamics/vapor-pressure.md) with ideal vapour and negligible liquid volume. Take $T_0=273.15$ K and latent heat $L_0=2501000$ J/kg there. Our constant specific heats $c_{\text{d}},c_{\text{v}},c_{\text{l}}$ for dry air, vapour and liquid are 1005, 1850 and 4180 J kg⁻¹ K⁻¹. Thus the latent heat $L$ falls by 2330 J/kg per kelvin. Integrate from 611.2 Pa at freezing, using natural logarithms. [[4]](#clouds "Lohmann and Mahrt (2026) · pp. 90–95 · saturation law")

<a id="theory-14.1.1-eq3" tabindex="-1"></a>
[Equation 14.1.1.3](#theory-14.1.1-eq3) · Saturation pressure

$$
\begin{aligned}
L(T)&=L_0-2330(T-T_0),\\
\frac{\mathrm d\ln e_{\text{s}}}{\mathrm dT}&=\frac{L(T)}{R_{\text{v}}T^2},\\
R_{\text{v}}\ln\frac{e_{\text{s}}(T)}{e_{\text{s}}(T_0)}
&=\left(\frac{L_0}{T_0}+2330\right)\left(1-\frac{T_0}{T}\right)\\
&\quad-2330\ln\frac{T}{T_0}.
\end{aligned}
$$

<a id="theory-14.1.1-p9"></a>
Put the saturation pressures at the start and finish into [Equation 14.1.1.2](#theory-14.1.1-eq2). Subtract the ratios as in [Equation 14.1.1.1](#theory-14.1.1-eq1). The final dry pressure cancels one denominator. This is the expression used in the [program](#theory-14.1.2-p16).

<a id="theory-14.1.1-eq4" tabindex="-1"></a>
[Equation 14.1.1.4](#theory-14.1.1-eq4)

$$
W=\frac{p\,[e_{\text{s}}(T_{\text{i}})-e_{\text{s}}(T_{\text{f}})]}
{R_{\text{v}}T_{\text{f}}[p-e_{\text{s}}(T_{\text{i}})]} .
$$

<a id="theory-14.1.1-p10"></a>
Take liquid mass $\ell$ and enthalpy $h$ per kilogram of dry air. Let $C(w)=c_{\text{d}}+wc_{\text{v}}$ be the heat capacity of the gas on that basis. The first line below chooses liquid at freezing as the water reference. Subtract the final enthalpy from the initial one, using $w_{\text{i}}=w_{\text{f}}+\ell_{\text{f}}$ and no initial liquid. Divide the heat removed by the initial gas heat capacity to get the equivalent fall.

<a id="theory-14.1.1-eq5" tabindex="-1"></a>
[Equation 14.1.1.5](#theory-14.1.1-eq5) · Heat removed per kilogram of dry air

$$
\begin{aligned}
h&=[C(w)+\ell c_{\text{l}}]\,(T-T_0)+wL_0,\\
h_{\text{i}}-h_{\text{f}}&=C(w_{\text{i}})(T_{\text{i}}-T_{\text{f}})+L(T_{\text{f}})\ell_{\text{f}}.
\end{aligned}
$$

<a id="theory-14.1.1-p11"></a>
For a small fall the liquid gained per kelvin is the slope of the saturation mixing ratio times dry density. Differentiate [Equation 14.1.1.2](#theory-14.1.1-eq2) and use [Equation 14.1.1.5](#theory-14.1.1-eq5) to change from actual to equivalent cooling. A prime means differentiation with respect to temperature at fixed pressure.

<a id="theory-14.1.1-eq6" tabindex="-1"></a>
[Equation 14.1.1.6](#theory-14.1.1-eq6) · Liquid per kelvin, in kg m⁻³ K⁻¹

$$
\begin{aligned}
w_{\text{s}}'&=\frac{R_{\text{d}}}{R_{\text{v}}}\frac{p\,e_{\text{s}}'}{(p-e_{\text{s}})^2},\\
\text{actual}&=\rho_{\text{d}}w_{\text{s}}',\\
\text{equivalent}&=\frac{\rho_{\text{d}}w_{\text{s}}'}{1+Lw_{\text{s}}'/C(w_{\text{s}})}.
\end{aligned}
$$

<a id="theory-14.1.1-p23"></a>
At 8 °C the two slopes are 0.569 and 0.267 g m⁻³ K⁻¹. The equivalent slope is 0.210 at 0 °C and 0.311 at 15 °C. Wærsted and colleagues show the same heat feedback for local radiative cooling. They differentiate saturation vapour density. Here the parcel changes volume, so we differentiate water per dry mass. [[5]](#radiation "Wærsted et al. (2017) · p. 10815, Eqs. 1–5 · heat released on condensation")

</details>

### Can two unsaturated streams make fog?

<a id="theory-14.1.1-p12"></a>
Can drops form even when the air loses no heat to its surroundings? Mix air at 0 °C with air at 16 °C. Both have 95% relative humidity. Take equal masses of dry air from the two streams. At the temperature of the mixture, saturation requires less vapour than the two streams bring together. How much? We must mix the water and the heat separately. Averaging the two humidity readings would give 95% again. [[4]](#clouds "Lohmann and Mahrt (2026) · pp. 144–147, Fig. 5.1 · mixing and subsequent warming")

<a id="theory-14.1.1-p13"></a>
If condensation could wait, the mixture would be at 8.05 °C and 107.5% relative humidity. That is a step on paper. Of the initial surplus of about 0.63 g/m³, only about 0.29 g/m³ ends up liquid. The heat released raises the temperature to 8.63 °C and lets more water stay as vapour.

<details class="theory-proof">
<summary>Show full derivation · Mix first, then share the water between vapour and drops</summary>

<a id="theory-14.1.1-p14"></a>
Let $f$ be the fraction of dry air from the cold stream. For each stream put $e=0.95e_{\text{s}}$ into [Equation 14.1.1.2](#theory-14.1.1-eq2). Use subscripts 1 and 2 for cold and warm. Conserve dry mass, total water and the [enthalpy](#theory-14.1.1-eq5) of the two streams. Before condensation the latent terms cancel, leaving a heat-capacity-weighted temperature $T_*$.

<a id="theory-14.1.1-eq7" tabindex="-1"></a>
[Equation 14.1.1.7](#theory-14.1.1-eq7) · Mixing at equal pressure

$$
\begin{aligned}
w_*&=fw_1+(1-f)w_2,\\
T_*&=\frac{fC(w_1)T_1+(1-f)C(w_2)T_2}{C(w_*)},\\
e_*&=\frac{p w_*}{R_{\text{d}}/R_{\text{v}}+w_*}.
\end{aligned}
$$

<a id="theory-14.1.1-p26"></a>
If $w_*\le w_{\text{s}}(T_*)$, stop. Otherwise the liquid left at temperature $T$ is $w_*-w_{\text{s}}(T)$ per dry mass. Equate the heat of condensation to the warming and solve between $T_*$ and the dew point of the mixture, where the right side reaches zero.

<a id="theory-14.1.1-eq8" tabindex="-1"></a>
[Equation 14.1.1.8](#theory-14.1.1-eq8)

$$
C(w_*)(T-T_*)=L(T)[w_*-w_{\text{s}}(T)].
$$

<a id="theory-14.1.1-p27"></a>
Multiply the surplus at each step by the dry density at that step. Changing the cold share to one quarter gives 0.116 g/m³ of liquid. Three quarters gives 0.223 g/m³.

</details>

<a id="theory-14.1.1-p29"></a>
Try equal shares of 8 and 12 °C air, both at 98%. The mixture reaches only 98.77%, so no liquid forms in this calculation. The temperature gap, both humidities and the shares all matter.

### Which particles take the water?

<a id="theory-14.1.1-p15"></a>
Return to the cooling parcel. We let drops take up the excess vapour at once. How fast can they really grow? A damp particle can swell and then stop growing. Each wet size has an equilibrium humidity at which the particle neither grows nor shrinks. The highest humidity on that curve is the particle’s activation barrier. A particle that grows past the [wet diameter at the barrier](../clouds/kohler-activation.md#theory-6.1.2-p1) has *activated*. The linked derivation gives the radius at that same peak. Beyond it the equilibrium humidity falls as the drop grows. Even if the air’s humidity starts to fall, the drop keeps growing as long as the air remains more humid than equilibrium at its current size. The [critical size](../thermodynamics/kappa-kohler-activation.md) depends on the dry particle and on how readily it takes up water. Growth takes time. A brief peak in humidity can pass before the drop gets there.

<a id="theory-14.1.1-p16"></a>
Try two parcels, each just saturated at 8 °C. Start the first with 100 seeds per cm³ and the second with 1,000. Give them the same mix of sizes and composition. Remove heat at one equivalent degree per hour. More particles take up vapour together, so the humidity peaks **lower** in the second parcel. Yet more drops grow past their critical sizes. We count only drops at or above their critical wet diameter at that instant. A shrinking drop can leave the count again.

| Seeds per cm³ at the start | Peak above saturation | Seconds to peak | Drops per cm³ at peak | Drops per cm³ after an hour | Drop water after an hour (g/m³) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0.146% | 102 | 36 | 36 | 0.264 |
| 1,000 | 0.088% | 81 | 112 | 86 | 0.265 |

<a id="theory-14.1.1-p17"></a>
Growth takes time. In the parcel with 1,000 seeds per cm³, the air reached its peak humidity of 100.088% after about 81 s. At that instant 143 seeds per cm³ had a barrier low enough to cross, but only 112 were across.

<a id="theory-14.1.1-p30"></a>
Even a little water on the smaller particles can dim the view. At the peak, read the water amounts in **milligrams** per cubic metre. The table uses grams, each worth 1,000 milligrams. In the parcel with 1,000 seeds per cm³, particles below their critical size held 0.69 mg/m³ of water, against 2.43 mg/m³ in drops. In this calculation the wet *haze* accounted for about 35% of the light removed per unit path from a beam at 550 nm. An hour from the start, the drops had grown enough to bring the haze share below 2%. Both estimates depend on how we treat the smallest particles.

<details class="theory-proof">
<summary>Show full derivation · Follow the wet size through the peak</summary>

<a id="theory-14.1.1-p18"></a>
Let $D$ be wet diameter, $r=D/2$ the radius and $D_{\text{d}}$ dry diameter, all in metres. In the [κ-Köhler model](../thermodynamics/kappa-kohler-activation.md) take the hygroscopicity parameter $\kappa=0.3$, surface tension $\sigma=0.074$ N/m and liquid density $\rho_{\text{w}}=1000$ kg/m³. The Kelvin length $A$ sets the cost of curvature. Dissolved material lowers the equilibrium saturation ratio while curvature raises it. [[6]](#pk "Petters and Kreidenweis (2007) · p. 1962, Eq. 6 · κ-Köhler equilibrium")

<a id="theory-14.1.1-eq9" tabindex="-1"></a>
[Equation 14.1.1.9](#theory-14.1.1-eq9) · Equilibrium at the surface

$$
\begin{aligned}
A&=\frac{4\sigma}{\rho_{\text{w}}R_{\text{v}}T},\\
S_{\text{eq}}&=\frac{D^3-D_{\text{d}}^3}{D^3-D_{\text{d}}^3+\kappa D_{\text{d}}^3}\exp(A/D).
\end{aligned}
$$

<a id="theory-14.1.1-p25"></a>
Differentiate the logarithm. The two volume terms give the difference of their reciprocals times $3D^2$. The curvature term gives $-A/D^2$. Set the sum to zero and clear the denominators to find the critical diameter.

<a id="theory-14.1.1-eq10" tabindex="-1"></a>
[Equation 14.1.1.10](#theory-14.1.1-eq10)

$$
3\kappa D^4D_{\text{d}}^3=A(D^3-D_{\text{d}}^3)(D^3-D_{\text{d}}^3+\kappa D_{\text{d}}^3).
$$

<a id="theory-14.1.1-p24"></a>
At 8 °C and $S=1.001$, Particula’s `get_kappa_kohler_critical_dry_diameter` gives 180.29 nm dry. Using the unrounded dry diameter to maximize the curve independently puts that seed’s peak at 1.523 µm wet and the same saturation ratio to within $10^{-10}$. [[7]](#software "Particula 0.5.0 · critical diameter")

<a id="theory-14.1.1-p19"></a>
For the [rate of growth](../thermodynamics/condensation-kinetics.md), take vapour diffusivity $\chi=2.25\times10^{-5}$ m²/s and air thermal conductivity $k=0.025$ W m⁻¹ K⁻¹. Here $\chi$ describes vapour transport. In dust calculations the same letter denotes a shape factor. Write $t$ for seconds. With $\pi$ the circle constant, diffusion supplies mass at $4\pi r\chi$ times the vapour density difference. Divide by the area $4\pi r^2$ and liquid density to get the speed of the surface. Heat conduction carries away the latent heat at $4\pi r k$ times the surface warming. [[4]](#clouds "Lohmann and Mahrt (2026) · pp. 247–249 · diffusion and heat conduction")

<a id="theory-14.1.1-eq11" tabindex="-1"></a>
[Equation 14.1.1.11](#theory-14.1.1-eq11) · Growth coefficient $G$ in m²/s

$$
\begin{aligned}
\frac{\mathrm d r^2}{\mathrm dt}&=2G(S-S_{\text{eq}}),\\
\frac{1}{G}&=\rho_{\text{w}}\left[\frac{R_{\text{v}}T}{\chi e_{\text{s}}}
+\frac{L}{kT}\left(\frac{L}{R_{\text{v}}T}-1\right)\right].
\end{aligned}
$$

<a id="theory-14.1.1-p28"></a>
The first resistance comes from writing vapour density as $e/(R_{\text{v}}T)$. For the second, the surface warming is $L\rho_{\text{w}}r(\mathrm dr/\mathrm dt)/k$. Multiply it by the slope of saturation vapour density, $[e_{\text{s}}/(R_{\text{v}}T^2)][L/(R_{\text{v}}T)-1]$, and subtract that increase from the available density difference. Collect the terms in the growth rate. This linear approximation takes the equilibrium factor as unity in the heat correction.

<a id="theory-14.1.1-p20"></a>
Use a lognormal number distribution with median dry diameter 120 nm and geometric standard deviation 1.6. Divide four standard deviations on either side of the mean log diameter into 240 equal intervals in log diameter. Weight their centres by the normal density and normalize to the seed count. Start on the smaller equilibrium root at saturation.

<a id="theory-14.1.1-p31"></a>
At each step sum the wet volume less dry volume times water density per kilogram of dry air. Subtract that liquid from total water to get vapour. Subtract the imposed heat loss from initial enthalpy and solve [Equation 14.1.1.5](#theory-14.1.1-eq5) for temperature. The imposed rate uses the initial heat capacity including the wet seeds.

<a id="theory-14.1.1-p21"></a>
We integrated [Equation 14.1.1.11](#theory-14.1.1-eq11) with an implicit backward differentiation method, limiting steps to 10 s. The relative tolerance was 2 × 10⁻⁸ and the absolute tolerance for squared radius was 2 × 10⁻¹² µm². With 120 intervals, a 20 s limit and both tolerances ten times larger, the peak changed by less than 0.00001 percentage point but some counts changed by about 7%. At 1,000 seeds per cm³, halving the cooling rate gave 48 drops per cm³ after an hour. Tripling it gave 223.

<a id="theory-14.1.1-p22"></a>
For the haze share, use [the area sum](#theory-14.1.2-eq4) with [efficiencies that vary with size](#theory-14.1.2-p36). For the parcel with 1,000 seeds per cm³, we used the unrounded time of peak humidity (about 81.45 s). At that instant the extinction coefficients for haze and drops were 1.179 and 2.212 km⁻¹ respectively. Haze contributes 1.179/(1.179 + 2.212), or 35%, while holding only 22% of the liquid. At one hour the coefficients are 0.746 and 45.457 km⁻¹, so the share is 1.6%.

<a id="theory-14.1.1-p32"></a>
These are independent calculations at fixed pressure. Particula’s [moving parcel](../thermodynamics/parcel-dynamics.md) couples growth and latent heat to ascent. Setting its updraft to zero does not impose this heat loss. We leave out mixing, collisions, fallout and ice. We treat even the smallest wet particles as water spheres for light and use continuum diffusion throughout. The haze estimate is particularly sensitive to these choices. [[7]](#software "Particula 0.5.0 · parcel forcing")

</details>

<a id="theory-14.1.2"></a>
## 14.1.2 Extinction and clearing

### How far does the light go?

<a id="theory-14.1.2-p1"></a>
Fog at the ground means suspended drops have reduced horizontal visibility to less than 1 km. Haze or [smoke](smoke-visibility.md#theory-13.4.2) alone can hide the same hill. And a lamp at night and a dark tree by day can disappear at quite different distances. We need one way to compare the air on both mornings. [[8]](#fog "WMO (2017) · Fog compared with Mist · surface visibility threshold")

<a id="theory-14.1.2-p2"></a>
Use *meteorological optical range* (MOR), the distance $V$ in metres over which 5% of a standard beam’s original luminous flux remains in the direct beam. The loss per unit distance as a fraction of the beam still going is the *extinction coefficient* $\beta$, in m⁻¹. [[9]](#mor "WMO OSCAR · Definition · transmission and light source") For uniform air and one effective coefficient we get

<a id="theory-14.1.2-eq1" tabindex="-1"></a>
[Equation 14.1.2.1](#theory-14.1.2-eq1)

$$
V=\frac{\ln 20}{\beta}.
$$

<details class="theory-proof">
<summary>Show full derivation · From a beam to a range</summary>

<a id="theory-14.1.2-p3"></a>
Over a short path $\mathrm ds$ the direct flux $I$ loses a fraction $\beta\,\mathrm ds$. Divide the loss by $I$ and integrate as in [the beam integral](../optics/population-extinction.md#theory-8.3.3-eq2).

<a id="theory-14.1.2-eq2" tabindex="-1"></a>
[Equation 14.1.2.2](#theory-14.1.2-eq2)

$$
\begin{aligned}
\frac{\mathrm d I}{I}&=-\beta(s)\,\mathrm ds,\\
\ln\frac{I(0)}{I(V)}&=\int_0^V\beta(s)\,\mathrm ds=\ln 20.
\end{aligned}
$$

<a id="theory-14.1.2-p30"></a>
Only a constant coefficient lets us replace the integral by the local reading times distance. The standard weights light from a 2700 K source by the eye’s daylight response. A calculation at 550 nm approximates that measurement. The **2%** direct transmission convention would give $\ln(50)/\beta$, about 31% farther. We use the 5% distance throughout. A [target’s contrast](../optics/population-extinction.md#theory-8.3.4) also needs a model for the light scattered into the line of sight. [[3]](#stull "Stull (2017) · p. 43, Eqs. 2.31–2.32 · direct transmission convention")

</details>

<a id="theory-14.1.2-p4"></a>
What sets $\beta$ for the drops we counted? Imagine looking straight at one spherical drop. Its outline is a disc. A drop large compared with the wavelength also bends light out of the direct beam. We take its effective area for extinction to be twice the area of the disc. That factor is the extinction efficiency $Q$, here fixed at 2. For $N$ equal drops per cubic metre of air, each of radius $r$ in metres, add up volumes for water and areas for light. Use liquid water density $\rho_{\text{w}}=1000$ kg/m³.

<a id="theory-14.1.2-eq3" tabindex="-1"></a>
[Equation 14.1.2.3](#theory-14.1.2-eq3) · One size of drop

$$
\begin{aligned}
W&=\tfrac43\pi\rho_{\text{w}}Nr^3,\\
\beta&=Q\pi Nr^2=2\pi Nr^2.
\end{aligned}
$$

<a id="theory-14.1.2-p5"></a>
Put 0.10 g of liquid into each cubic metre of air. Share it among 50 drops per cm³, or 50 million per m³. Their radius is 7.82 µm and the range is **156 m**. Share it among 300 instead. The radius falls to 4.30 µm and the range to **86 m**. Smaller drops make the thicker fog here because there are so many more of them.

<details class="theory-proof">
<summary>Show full derivation · What a spread of sizes changes</summary>

<a id="theory-14.1.2-p6"></a>
Write $N_i$ for the number per cubic metre in size interval $i$, and $D_i$ for a representative wet diameter in metres. The diameter moment $M_j$ sums the counts weighted by diameter to power $j$. A spectrum quoted per decade needs multiplication by the [width in decades](../optics/population-extinction.md#theory-8.3.2) first. For each sphere use its volume and its disc area times its own efficiency. [[10]](#bh "Bohren and Huffman · pp. 79–80 · extinction by a mixture")

<a id="theory-14.1.2-eq4" tabindex="-1"></a>
[Equation 14.1.2.4](#theory-14.1.2-eq4)

$$
\begin{aligned}
M_j&=\sum_i N_iD_i^j,\\
W&=\frac{\pi\rho_{\text{w}}}{6}M_3,\\
\beta&=\frac{\pi}{4}\sum_i Q_i N_iD_i^2.
\end{aligned}
$$

<a id="theory-14.1.2-p7"></a>
With $Q_i=2$ the last line gives $\pi M_2/2$. Divide the water equation by that result. The ratio $M_3/M_2$ is the [effective diameter](../optics/population-extinction.md#theory-8.3.5), an average in which each drop counts in proportion to its area.

<a id="theory-14.1.2-eq5" tabindex="-1"></a>
[Equation 14.1.2.5](#theory-14.1.2-eq5) · From a measured distribution to extinction

$$
\begin{aligned}
D_{\text{eff}}&=\frac{M_3}{M_2},\\
\beta&=\frac{3W}{\rho_{\text{w}}D_{\text{eff}}}.
\end{aligned}
$$

<a id="theory-14.1.2-p34"></a>
Use kg/m³ and metres here. With liquid density 1,000 kg/m³, inserting water in g/m³ and diameter in µm gives the numerical shortcut $3W/D_{\text{eff}}$ in m⁻¹.

<a id="theory-14.1.2-p8"></a>
For just one size solve [Equation 14.1.2.3](#theory-14.1.2-eq3) for the radius and put it back into the area. At fixed liquid density,

<a id="theory-14.1.2-eq6" tabindex="-1"></a>
[Equation 14.1.2.6](#theory-14.1.2-eq6)

$$
\begin{aligned}
r&=\left(\frac{3W}{4\pi\rho_{\text{w}}N}\right)^{1/3},\\
\beta&=2\pi\left(\frac{3W}{4\pi\rho_{\text{w}}}\right)^{2/3}N^{1/3}.
\end{aligned}
$$

<a id="theory-14.1.2-p35"></a>
At fixed water and number, equal volumes give the largest total area. To see why, transfer a little volume from a large sphere to a small one. Area grows as volume to the power $2/3$, so the small sphere gains more area than the large one loses. Continue until they are equal. Geometry alone sets this limit on area. It also sets a limit on extinction when every size has the same efficiency. If efficiency varies, weight each area by its own efficiency before comparing the totals.

<a id="theory-14.1.2-p9"></a>
For a [lognormal distribution](../properties/size-distributions.md), let $D_{\text{g}}$ be median diameter and $\sigma_{\text{g}}$ the geometric standard deviation. Completing the square in the normal density of log diameter gives the first line below. Hold $M_3$ and $N$ fixed. Match the third moment to that of identical drops of diameter $D_{\text{one}}$, then substitute into the second moment.

<a id="theory-14.1.2-eq7" tabindex="-1"></a>
[Equation 14.1.2.7](#theory-14.1.2-eq7)

$$
\begin{aligned}
M_j&=ND_{\text{g}}^j\exp\left(\tfrac12 j^2\ln^2\sigma_{\text{g}}\right),\\
D_{\text{g}}&=D_{\text{one}}\exp\left(-\tfrac32\ln^2\sigma_{\text{g}}\right),\\
\frac{M_2}{ND_{\text{one}}^2}&=\exp(-\ln^2\sigma_{\text{g}}).
\end{aligned}
$$

<a id="theory-14.1.2-p36"></a>
For a width of 1.35, area falls by about 9%. Now let efficiency vary with size. We used [sphere optics](../optics/sphere-limits.md) at 550 nm, with water refractive index 1.333 in air of index 1. For 0.10 g/m³ and 50 drops per cm³, we get 152 m for equal drops, 163 m at width 1.35 and 175 m at 1.5. These are chosen widths. For this nonabsorbing sphere, Particula uses the scattering efficiency for extinction. An independent sum of the extinction series agreed with that result to within $3\times10^{-14}$ on the test sizes from 0.04 to 65 µm. [[7]](#software "Particula 0.5.0 · sphere efficiencies") [[10]](#bh "Bohren and Huffman · pp. 101–103 · scattering and extinction series")

</details>

### What did the drop counter see on the hill?

<a id="theory-14.1.2-p10"></a>
On the second morning the probe found about a sixth as much liquid in about a third as many drops. The drops came in many sizes. A separate weather sensor estimated range from light scattered nearby.

<a id="theory-14.1.2-p41"></a>
For the hill we again take the extinction efficiency to be 2. Each minute the probe reports an [effective diameter](#theory-14.1.2-eq5), a mean that weights each drop by its projected area. We used that diameter and the liquid water each minute, then averaged extinction over ten minutes before converting it to range. The table gives the single effective diameter that reproduces this range with the ten-minute mean water content. [[11]](#diameter "Doulgeris et al. (2020) · pp. 5133–5134, Eqs. 3–5 and 7 · droplet moments") [[12]](#sensor "Vaisala · FD12P guide, pp. 21, 26, 105–106 · local scattering and range")

| Ten minutes from (UTC, 2022) | °C | RH | Water (g/m³) | Drops per cm³ | 10-min effective diameter (µm) | Predicted MOR (m) | Sensor MOR (m) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 14 Sep 08:40 | 5.26 | 100% | 0.076737 | 173.562 | 18.479 | 240 | 119 |
| 18 Sep 01:10 | 5.11 | 100% | 0.012588 | 54.871 | 13.049 | 1,035 | 370 |

<a id="theory-14.1.2-p31"></a>
Our calculations from the four PaCE 2022 FSSP files, version 3, filtered and averaged as described in the expanded derivation below. [[1]](#pace "Doulgeris et al. · PaCE v3 · derived ten-minute means and optical ranges")

<a id="theory-14.1.2-p11"></a>
The ten-minute effective diameter is three times the mean water content divided by the mean predicted extinction, using g/m³ and m⁻¹. It preserves the ten-minute prediction. Simply averaging the reported diameters would not. To recover the first range in metres, calculate $\ln(20)\times18.479/(3\times0.076737)$. The extra digits let you repeat the arithmetic. They do not indicate instrument precision.

<a id="theory-14.1.2-p42"></a>
What if the drops were all the same size? With the listed water and counts, equal drops would give about 123 and 603 m. These are the shortest ranges those drops alone can give at the assumed efficiency. The sensor gave 119 and 370 m, just below the first equal-drop limit and well below the second. Other particles can remove light too. With equal drops, reducing the water alone from the first morning’s value to the second’s multiplies range by 3.34. Reducing the count alone multiplies it by 1.47.

<a id="theory-14.1.2-p43"></a>
We deliberately chose a large difference. Among pairs close in temperature and humidity, about one pair in ten had a still larger ratio. The middle pair differed by a factor of 1.43.

<a id="theory-14.1.2-p40"></a>
We tested **all 1,807 ten-minute intervals** selected in cloud. Before comparing records we allowed shifts of 16% in count, 20% in diameter and 10% in sensor range. [Combining those shifts](#theory-14.1.2-eq9) gives a broad tolerance. A prediction counted as close if it was about 0.54 to 2.07 times the sensor range. The first morning falls just inside at 240/119 ≈ 2.02. The second falls outside at 1,035/370 ≈ 2.80. We required at least 80% close for agreement. Only 1,293 intervals (71.6%) qualified. For disagreement we required at least half the predictions to miss on the same side. Just 215 fell below the band and 299 above it. The test was **undecided**.

<a id="theory-14.1.2-p12"></a>
We also added up the areas in the probe’s size intervals, treating the listed sizes as upper edges. That gave **45 and 207 m** on the same mornings. Both fall below even the equal-drop limits of 123 and 603 m. At the same efficiency the reconstructed distribution cannot preserve both the water and the count in the table. Adding haze would shorten the ranges further.

<a id="theory-14.1.2-p46"></a>
We then checked the probe’s own summaries without using the size intervals or the weather sensor. In **473 of 1,807 intervals**, the water and effective diameter gave more extinction than the water and count allow at that efficiency. We could not trace the discrepancy to a particular processing step. We kept the original prediction for the comparison.

<details class="theory-proof">
<summary>Show full derivation · How we paired the records and judged the prediction</summary>

<a id="theory-14.1.2-p18"></a>
The PaCE team selected times in cloud, using droplet records and checks that included humidity near saturation and visibility usually below 1 km. We knew published summaries when we set our rules, before comparing the readings. This sample cannot tell us how often a reading of 100% means fog. [[2]](#station "Doulgeris et al. (2025) · p. 6500, §3 · selection and measurement uncertainty")

<a id="theory-14.1.2-p19"></a>
Use the wind-following FSSP-100 probe and FD12P weather sensor. Exclude duplicate times, missing or nonfinite values and the missing code −9999.9. Require positive number, water and effective diameter, relative humidity above zero and at most 105%, range from 10 to 10,000 m and temperature above 1 °C. The last cut reduces the chance of ice without ruling it out. Keep nonoverlapping ten-minute UTC intervals with at least eight valid minutes and at least three such intervals in succession. This leaves 18,054 minutes in 30 runs starting on 20 UTC dates. A gap can split one event into two runs.

<a id="theory-14.1.2-p20"></a>
For the prediction use [Equation 14.1.2.5](#theory-14.1.2-eq5). For the weather sensor invert [Equation 14.1.2.1](#theory-14.1.2-eq1). Average the two sets of minute extinctions separately, then convert back to ranges. Long clear stretches would get too much weight if we averaged metres directly. For temperature, humidity, number and water take ordinary means.

<a id="theory-14.1.2-eq8" tabindex="-1"></a>
[Equation 14.1.2.8](#theory-14.1.2-eq8) · Ratio of the two ranges

$$
\frac{V_{\text{predicted}}}{V_{\text{sensor}}}
=\frac{\overline{\beta}_{\text{sensor}}}{\overline{\beta}_{\text{predicted}}} .
$$

<a id="theory-14.1.2-p21"></a>
Test what would happen if the count scale shifted by 16%, diameter by 20% and sensor range by 10%, each in either direction. Area goes as diameter squared. Start with a predicted range equal to the sensor range. Apply the same scale factors across all intervals. Dividing that starting ratio of one by the count factor, the squared diameter factor and the sensor factor gives these extremes, assuming consistent moments.

<a id="theory-14.1.2-eq9" tabindex="-1"></a>
[Equation 14.1.2.9](#theory-14.1.2-eq9)

$$
\begin{aligned}
\text{low}&=\frac{1}{1.16(1.20)^2(1.10)}\approx0.544,\\
\text{high}&=\frac{1}{0.84(0.80)^2(0.90)}\approx2.067 .
\end{aligned}
$$

<a id="theory-14.1.2-p37"></a>
These are chosen tolerances, without a probability attached. We could not verify the station’s calibration or filtering settings. A separate water uncertainty would reuse some of the same errors. We required at least 30 intervals in three runs starting on at least three dates. Of the 1,807 ratios, 215 fell below the band, 1,293 inside and 299 above. The 10th, 50th and 90th percentiles were 0.496, 1.280 and 2.986. Disagreement required at least half beyond the same end. Neither decision rule passed.

<a id="theory-14.1.2-p22"></a>
For the humidity comparison pair every two intervals at or above 97% that differ by at most one percentage point and 0.5 °C. These are matching choices. Of 276,370 pairs, 71,455 (25.9%) differed at least twofold in range. We chose the pair nearest the 90th percentile of longer divided by shorter range, 3.11. Matching humidity to the same hundredth of a percentage point gave 3.10 instead. Many pairs share an interval. The humidity record was exactly 100% in 1,803 intervals. We cannot resolve slight supersaturation from such readings.

<a id="theory-14.1.2-p23"></a>
For the size check we treated the 30 listed sizes as upper edges, starting the first interval at 2 µm and ending the last at 47 µm. Multiply each density per decade by the base-ten logarithm of the upper to lower diameter ratio. Use arithmetic midpoints in [Equation 14.1.2.4](#theory-14.1.2-eq4) with $Q=2$. The median ratio of reconstructed to reported count was 1.24. For extinction relative to the original prediction it was 2.42.

<a id="theory-14.1.2-p47"></a>
On 14 September the bins give 134.485 drops per cm³ and extinction of 0.06599 m⁻¹. How little water could give that much area? Equal drops give the most area for a fixed volume and count, so they need the least water for a fixed area and count. With $N$ in m⁻³ and $Q=2$, solve $\beta=2\pi Nr^2$ for $r$ and put it into $W=4\pi\rho_{\text{w}}Nr^3/3$. Even this minimum is about 0.389 g/m³, five times the reported 0.077 g/m³.

<a id="theory-14.1.2-p24"></a>
After seeing the results we checked the equal-size bound. Imagine pooling equal volumes of air from each minute. For consistent size records the pooled water, count and extinction are the three time means. The same area bound therefore applies to those means. In 473 intervals the original prediction from water and effective diameter exceeded that bound on extinction. This check uses the drop probe alone. Forming a ratio after averaging its inputs can differ from averaging the ratios. We could not tell how much the probe’s processing contributed.

<a id="theory-14.1.2-p44"></a>
Comparing the probe with the weather sensor raises a separate question. The instruments can also sample different patches of cloud. Haze below the probe’s size range and drizzle above it can shorten the measured range. Adding either to our calculation could never repair a prediction that was already too short.

</details>

### How fast could this fog clear?

<a id="theory-14.1.2-p13"></a>
The Finnish records we selected show the hill in cloud. To follow a fog as it disappears, return to the invented fog with 50 drops per cm³ and 0.10 g/m³ of water. Give the layer a depth $H$ of 100 m. Above each square metre lie 10 g of liquid. To undo the cooling we need 24.8 kJ to evaporate the water and another 22.1 kJ to warm the air. At a steady net heat input $F$ of 75 W/m² that takes **10.4 minutes**.

<a id="theory-14.1.2-fig1"></a>
![For equal drops alone with extinction efficiency 2, range ends at 5% direct transmission. At 0.10 g/m³, raising the count from 50 to 300 drops per cm³ cuts range from 156 to 86 m. Heating the 100 m layer starting at 50 drops per cm³ at a net 75 W/m² gives 248 m after 5.22 minutes with half the liquid left. The curve stops at 1,151 m after 9.90 minutes with 5% of the liquid left.](../../images/fog-visibility/charts.svg)

<a id="theory-14.1.2-p32"></a>
**Figure 14.1.2.1.** Start both panels at the dot marked 156 m. Above, divide the same water among more drops. Below, keep the drops and evaporate their water. The vertical scales differ. Both curves assume one drop size at a time and no other source of extinction. The second curve stops with 5% of the liquid left.

<a id="theory-14.1.2-p45"></a>
Follow the lower curve. About halfway through heating, the range has grown from 156 to only 248 m. In the next five minutes it passes a kilometre.

<a id="theory-14.1.2-p14"></a>
Start again with the same 7.82 µm radius drops and no heating. Let them fall without changing size. They take 3.68 hours to cross the 100 m layer. Compare two other radii. A drop of radius 10 µm falls at 1.24 cm/s. It takes 2.25 hours to cross 100 m. A drop of half that radius takes about nine hours. In a stirred layer some drops start near the ground and others keep getting carried back up. After one crossing time about 37% remain if the ground catches every drop that reaches it.

<details class="theory-proof">
<summary>Show full derivation · Heating a layer and losing drops to the ground</summary>

<a id="theory-14.1.2-p25"></a>
The symbols change from [§7.2](boundary-layer.md), where $h$ denotes depth, $H$ sensible heat flux and $F$ kinematic heat flux. Here $H$ is the initial layer depth and $F$ is net heat input per unit area. We measure enthalpy $h$ and vapour mass $w$ per kilogram of dry air. Reverse [Equation 14.1.1.5](#theory-14.1.1-eq5). Use subscripts “fog” for the cool end and “clear” for the saturated end at 8 °C. Multiply by dry mass per square metre, $\rho_{\text{d,fog}}H$. The liquid column is $HW_{\text{fog}}$. With constant positive heating the time to remove all the liquid is

<a id="theory-14.1.2-eq10" tabindex="-1"></a>
[Equation 14.1.2.10](#theory-14.1.2-eq10)

$$
t=\frac{H}{F}\left[
\rho_{\text{d,fog}} C(w_{\text{clear}})(T_{\text{clear}}-T_{\text{fog}})
+L(T_{\text{fog}})W_{\text{fog}}\right].
$$

<a id="theory-14.1.2-p38"></a>
For 0.10 g/m³ the initial temperature is 7.823 °C. Suppose 300 W/m² of sunlight arrives, half reflects away and half the rest goes into heating the air and water after other losses. That gives our 75 W/m². Change the reflected share to 80% and the time grows to 26 minutes. At the original 75 W/m² a layer starting with 0.30 g/m³ takes 31 minutes. These fractions are choices. Sunlight reaching the ground need not heat the fog. With no net heat gain this route cannot clear it.

<a id="theory-14.1.2-p26"></a>
For an intermediate point, pick a remaining fraction of the initial liquid per dry mass. Subtract that liquid from total water. Find the temperature at which the remaining vapour saturates the air. Use the change in enthalpy since heating began times dry mass per area divided by $F$ for elapsed time. Multiply both liquid and count per dry mass by the new dry density. This allows a little expansion. At nearly constant volume [Equation 14.1.2.6](#theory-14.1.2-eq6) gives $V\propto W^{-2/3}$ at fixed count. Late in the process the same gram removed is a much larger fraction of what remains.

<a id="theory-14.1.2-p27"></a>
For [slow settling](../properties/drag-inertia-settling.md), balance weight less buoyancy against viscous drag $6\pi\mu r v$. Use gravity $g=9.81$ m/s², air density $\rho_{\text{air}}=1.24$ kg/m³ and dynamic viscosity $\mu=1.76\times10^{-5}$ Pa s. Neglect slip. Dividing the net weight by drag per unit speed gives the fall speed $v$. In a well-mixed layer the number reaching unit area each second is $vN$. Divide by layer depth and integrate for fixed size. [[4]](#clouds "Lohmann and Mahrt (2026) · pp. 259–260 · viscous drag")

<a id="theory-14.1.2-eq11" tabindex="-1"></a>
[Equation 14.1.2.11](#theory-14.1.2-eq11)

$$
\begin{aligned}
v&=\frac{2(\rho_{\text{w}}-\rho_{\text{air}})gr^2}{9\mu},\\
H\frac{\mathrm d N}{\mathrm dt}&=-vN,\\
N(t)&=N(0)\exp(-vt/H).
\end{aligned}
$$

<a id="theory-14.1.2-p39"></a>
Particula’s settling calculation with slip factor one gives the same speeds, 0.309 and 1.237 cm/s for radii 5 and 10 µm. Each size has its own loss time. If drops shrink as they fall, the speed changes too. [[7]](#software "Particula 0.5.0 · fall speed")

</details>

<a id="theory-14.1.2-p15"></a>
Neither the heating time nor the fall time tells us when a real hill will come back into view. As drops shrink, their efficiency changes and wet seeds can remain. Add extinction from any haze outside the drop count **before** converting to range. Even after the drops are gone, the haze gives a finite range. And the ground can clear while fog still hangs overhead. At SIRTA in France on 27 October 2014 the fog ended at 4 m at 08:50 UTC, almost an hour before it ended at 20 m. [[5]](#radiation "Wærsted et al. (2017) · pp. 10818–10819, Fig. 3 · fog at two heights")

### Try a different morning

<a id="theory-14.1.2-p16"></a>
Start at saturation. Give the program the **actual** fall in temperature and the final count per cm³. It uses [the water balance](#theory-14.1.1-eq4), [equal drops](#theory-14.1.2-eq3), [5% range](#theory-14.1.2-eq1) and [settling](#theory-14.1.2-eq11). The last column gives the hours for a stirred layer to retain 37% of its drops if they keep that size. Compare each change with the first row. Which columns will change if you double the depth while keeping the count per cubic centimetre fixed?

```python
"""Saturated air at 1000 hPa. Cooling is the actual temperature fall."""
from math import exp, inf, log, pi


def saturation_pa(celsius):
    # Integrated Clausius–Clapeyron with L = 2501000 - 2330 T_C.
    ratio = (273.15 + celsius) / 273.15
    return 611.2 * exp(((2501000 / 273.15 + 2330) * (1 - 1 / ratio)
                        - 2330 * log(ratio)) / 461.5)


def fog(temperature_c=8, actual_cooling_k=0.18, drops_cm3=50, depth_m=100):
    """Return water (g/m³), radius (µm), 5% MOR (m), settling time (h)."""
    if actual_cooling_k < 0 or min(drops_cm3, depth_m) <= 0:
        raise ValueError("Use nonnegative cooling and positive count and depth")
    if actual_cooling_k == 0:
        return 0, 0, inf, inf  # No fog extinction or fallout.
    final_c = temperature_c - actual_cooling_k
    start_pa = saturation_pa(temperature_c)
    end_pa = saturation_pa(final_c)
    water = (start_pa - end_pa) * 100000 / (100000 - start_pa)
    water /= 461.5 * (273.15 + final_c)  # kg per final cubic metre
    number = drops_cm3 * 1e6
    radius = (3 * water / (4 * pi * 1000 * number)) ** (1 / 3)
    extinction = 2 * pi * radius**2 * number
    speed = 2 * (1000 - 1.24) * 9.81 * radius**2 / (9 * 1.76e-5)
    return (1000 * water, 1e6 * radius, log(20) / extinction,
            depth_m / speed / 3600)


print("g/m³  radius µm  MOR m  fall hours")
for case in (fog(), fog(drops_cm3=300), fog(depth_m=200)):
    water, radius, optical_range, hours = case
    print(f"{water:.5f}  {radius:.2f}  {optical_range:.2f}  {hours:.2f}")
```

<a id="theory-14.1.2-p33"></a>
The rows show the starting case, six times as many drops and twice the depth, in that order.

```text
g/m³  radius µm  MOR m  fall hours
0.10187  7.86  154.18  3.63
0.10187  4.33  84.85  11.99
0.10187  7.86  154.18  7.26
```

<a id="theory-14.1.2-p17"></a>
The first line gives a little more water than the figure because we rounded the cooling to 0.18 °C. More drops shorten the range but take longer to fall out. A deeper layer changes only the fall time here. At a warmer start, would the same temperature fall leave more or less liquid? Add `fog(temperature_c=15)` as the fourth case inside the parentheses after `for case in`. The fourth row reads `0.15040  8.95  118.91  2.80`. The saturation mixing ratio falls farther for the same cooling, so 0.150 g/m³ condenses and the range falls to 119 m. Its resemblance to the first Finnish reading is a coincidence. We supplied the count and chose the cooling.

### What can we tell from 100%?

<a id="theory-14.1.2-p28"></a>
On the Finnish hill, two readings of 100% humidity went with optical ranges of **119 and 370 m**. Both estimates from the drops picked the clearer morning. The water and effective diameter gave 240 and 1,035 m, both too long. Summing the size intervals gave 45 and 207 m, both too short. We chose this pair for its large contrast. Getting these two mornings in order tells us little about closer calls. Both samples were in cloud. Neither shows the fog clearing.

<a id="theory-14.1.2-p29"></a>
To follow a clearing, measure sizes and range together until clear air returns. Look above the station as well as along the ground, and follow the wind. Did the drops evaporate, fall out or go by? A [fixed station and a parcel moving with the wind](air-mass-histories.md#theory-7.4.1-p1) can give different answers. The same question follows a shower in [§14.2](precipitation-attribution.md#theory-14.2-p1). Did rain remove the particles, or did different air arrive?

[Part III opening and symbols](../parts/part-iii/index.md) · [Index for Part III](../parts/part-iii/subject-index.md)

## Sources

<a id="pace"></a>
[1] K. Doulgeris, V. Kaikkonen, H. Juttula, E. Molkoselkä, A. Mäkynen, V. Le and D. Brus (2026). *Dataset of in situ cloud surface measurements from cloud spectrometers during Pallas Cloud Experiment 2022 (PaCE2022)*. [Zenodo, version 3](https://doi.org/10.5281/zenodo.19220993), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We filtered and aggregated the FSSP-100 files and calculated the predictions, pairs and tests. Return to [the opening](#theory-14.1-p1) or [the two mornings](#theory-14.1.2-p31).

<a id="station"></a>
[2] K. M. Doulgeris and others (2025). [In situ surface cloud measurement dataset from four cloud spectrometers during the Pallas Cloud Experiment (PaCE) 2022](https://doi.org/10.5194/essd-17-6497-2025). *Earth System Science Data* 17, 6497–6506. Pp. 6498–6502, Table 1, Fig. 1 and §3. Return to [the hill](#theory-14.1-p1) or [the sample](#theory-14.1.2-p18).

<a id="stull"></a>
[3] Roland Stull (2017). [*Practical Meteorology*](https://www.eoas.ubc.ca/books/Practical_Meteorology/), version 1.02b. University of British Columbia. P. 43, Fig. 2.12 and Eqs. 2.31–2.32, pp. 175–177, Figs. 6.13–6.15. Return to [cooling](#theory-14.1.1-p2) or [transmission](#theory-14.1.2-p30).

<a id="clouds"></a>
[4] Ulrike Lohmann and Fabian Mahrt (2026). [*An Introduction to Clouds*](https://doi.org/10.1017/9781009485654), 2nd edition. Cambridge University Press. Pp. 19–21, Figs. 1.12–1.13, pp. 144–147, Fig. 5.1 and Eqs. 5.1–5.8. Our mixing calculation uses dry masses and retains vapour heat capacity. See also pp. 90–95, Eqs. 3.66, 3.70 and 3.75–3.77, pp. 247–249, Eqs. 8.22–8.24, 8.26 and 8.29–8.30, and pp. 259–260, Eqs. 8.39–8.42. Return to [transport](#theory-14.1.1-p3), [mixing](#theory-14.1.1-p12), [saturation pressure](#theory-14.1.1-p8), [drop growth](#theory-14.1.1-p19) or [settling](#theory-14.1.2-p27).

<a id="radiation"></a>
[5] E. G. Wærsted and others (2017). [Radiation in fog: quantification of the impact on fog liquid water based on ground-based remote sensing](https://doi.org/10.5194/acp-17-10811-2017). *Atmospheric Chemistry and Physics* 17, 10811–10835. Pp. 10815 and 10818–10819, Eqs. 1–5 and Fig. 3. Return to [heat feedback](#theory-14.1.1-p23) or [the two heights](#theory-14.1.2-p15).

<a id="pk"></a>
[6] M. D. Petters and S. M. Kreidenweis (2007). [A single parameter representation of hygroscopic growth and cloud condensation nucleus activity](https://doi.org/10.5194/acp-7-1961-2007). *Atmospheric Chemistry and Physics* 7, 1961–1971. P. 1962, Eq. 6. Return to [the equilibrium curve](#theory-14.1.1-p18).

<a id="software"></a>
[7] Particula Developers. [Particula](https://doi.org/10.5281/zenodo.6634653). Software. We used [version 0.5.0 at this revision](https://github.com/uncscode/particula/tree/027b7291488c4bac8e83ad93c8b2da638c3c8bea) for the four comparisons. Return to [critical diameter](#theory-14.1.1-p24), [parcel forcing](#theory-14.1.1-p32), [sphere efficiencies](#theory-14.1.2-p36) or [fall speed](#theory-14.1.2-p39).

<a id="fog"></a>
[8] World Meteorological Organization (2017). [Fog compared with Mist](https://cloudatlas.wmo.int/en/fog-compared-with-mist.html). *International Cloud Atlas*, paragraphs 1–2. Return to [fog](#theory-14.1.2-p1).

<a id="mor"></a>
[9] World Meteorological Organization. [Meteorological optical range (surface)](https://space.oscar.wmo.int/variables/view/meteorological_optical_range_mor_surface). OSCAR, Definition and Unit. Return to [the 5% range](#theory-14.1.2-p2).

<a id="bh"></a>
[10] C. F. Bohren and D. R. Huffman (1983). [*Absorption and Scattering of Light by Small Particles*](https://doi.org/10.1002/9783527618156). Wiley, 1998 paperback. Pp. 79–80, Eqs. 3.46–3.47 and the mixture sum. Pp. 101–103, Eqs. 4.56–4.57 and 4.61–4.62. Return to [the size sum](#theory-14.1.2-p6) or [the sphere calculation](#theory-14.1.2-p36).

<a id="diameter"></a>
[11] K. M. Doulgeris and others (2020). [In situ cloud ground-based measurements in the Finnish sub-Arctic: intercomparison of three cloud spectrometer setups](https://doi.org/10.5194/amt-13-5129-2020). *Atmospheric Measurement Techniques* 13, 5129–5147. Pp. 5133–5134, Eqs. 3–5 and 7. Return to [the probe](#theory-14.1.2-p41).

<a id="sensor"></a>
[12] Vaisala. [*FD12P User’s Guide*](https://brj.dk/wp-content/uploads/2013/09/FD12P-User-Guide-in-English1.pdf), M210296en-A. Pp. 21 and 26, Fig. 3 and specifications, pp. 105–106, one-minute filtering. Return to [the sensor](#theory-14.1.2-p41).

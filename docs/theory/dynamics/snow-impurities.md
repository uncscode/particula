---
theorySection: true
theorySymbols:
  i: local-layer-index@theory-14.5.1-p2
  n: local-layer-count@theory-14.5.1-p2
  c: local-carbon-mass-fraction@theory-14.5.1-p2
  s: local-snow-mass-per-area@theory-14.5.1-p2
  M: local-carbon-inventory@theory-14.5.1-p2
  ρ: local-bulk-snow-density@theory-14.5.1-p3
  h: local-layer-thickness@theory-14.5.1-p3
  D: local-deposited-carbon@theory-14.5.1-p8
  I: local-other-carbon-input@theory-14.5.1-p8
  L: local-carbon-loss@theory-14.5.1-p8
  λ: local-solar-wavelength@theory-14.5.2-p2
  E: local-spectral-irradiance@theory-14.5.2-p2
  a: local-albedo@theory-14.5.2-p2
  b: local-band-index@theory-14.5.2-p4
  F: local-band-irradiance@theory-14.5.2-p4
  q: local-visible-share@theory-14.5.2-p9
  v: local-visible-band@theory-14.5.2-p9
  r: local-near-infrared-band@theory-14.5.2-p9
description: Two snowpacks reflect the same fraction of sunlight. Separate the bands, sample the layers and ask how much carbon arrived since the last visit.
---

# 14.5 Light-absorbing impurities in snow and ice

<a id="theory-14.5"></a>
<a id="theory-14.5-fig1"></a>
![In a constructed example, coarser clean snow and finer snow with dark particles each reflect 80% of the sunlight that reaches them.](../../images/snow-impurities/toc.svg)

<a id="theory-14.5-p1"></a>
At Col du Lautaret in the French Alps, researchers measured the sunlight reflected by undisturbed snow. Then they dug into the patch they had just measured. **Can a darker snowpack identify the deposited mass?** Even a perfect reading of the total reflected fraction leaves room for different grain sizes and different amounts of absorbing material. A snow pit can tell us how much material remains. To learn how much arrived during a storm, we need a record that starts before the storm. [[1]](#lautaret "Tuzet et al. (2020) · §§2.2.1–2.2.2, pp. 4556–4558 · measurements before digging")

## Knowledge graph

<a id="theory-14.5-p2"></a>
**Albedo** is the fraction of incident sunlight reflected into the hemisphere above the snow. Spectral albedo gives that fraction at one wavelength. Broadband albedo gives it across a chosen range. Follow the two paths from grain size on the map. Larger grains can darken clean snow and change how much further black carbon darkens it. [[2]](#whicker "Whicker et al. (2022) · §§3.1–3.2, Figs. 3 and 8, pp. 1205 and 1209 · grain size and sensitivity to black carbon")

<a id="theory-14.5-p4"></a>
Separating visible from near-infrared light breaks a broadband tie in our example. Layer samples tell us how much carbon the snow **retains**. A budget between visits tells us how much the atmosphere **deposited** if we can account for the other gains and losses.

<a id="theory-14.5-fig2"></a>
<img src="../../images/snow-impurities/graph.svg" width="440" alt="Larger grains and black carbon can both lower snow albedo. Grain size changes how strongly carbon darkens snow. In a synthetic example, coarser clean and finer impure snow each reflect 80% of incident sunlight. Their spectral albedos differ. Broadband albedo alone cannot give the mass of retained carbon. Measure grains independently and test any spectral model estimate against withheld layer assays. Even an exact final carbon inventory cannot determine storm deposition without the pre-storm inventory and other carbon gains and losses." />

<a id="theory-14.5-p3"></a>
[At the Arctic coast](arctic-haze.md#theory-14.4.2-p20) we followed salt back into the air. Here we switch to an absorber, refractory black carbon, and follow what stays behind. Start with [the distinction between arrival and retention](dust-deposition.md#theory-12.4.3-p1). Then use [the light crossing a surface](../optics/radiative-transfer.md#theory-8.5.1-p2) to see what a radiometer misses when it adds all wavelengths together.

<a id="theory-14.5.1"></a>
## 14.5.1 Impurity loading and snow evolution

### How much carbon is still there?

<a id="theory-14.5.1-p1"></a>
The Lautaret team sampled dust and refractory black carbon every 3 cm and measured snow density every 6 cm. In the laboratory they melted the samples and measured refractory black carbon with a single-particle soot photometer. That assay defines the carbon we count here. How much of the snow in each 6 cm interval belonged to the upper sample? [[1]](#lautaret "Tuzet et al. (2020) · §2.2.1, pp. 4556–4557 · sampling intervals and carbon assay")

<a id="theory-14.5.1-p2"></a>
Picture a column above one square metre of level ground. Number the layers from the surface down, with $i$ running from 1 to $n$, the number sampled. In layer $i$, the concentration $c_i$ is a mass fraction in kg of refractory black carbon per kg of bulk snow. Multiply it by the mass of that same snow per horizontal area, $s_i$ in kg/m². Summing over the sampled depth gives the **inventory** $M$ in kg of carbon per square metre.

<a id="theory-14.5.1-eq1" tabindex="-1"></a>
[Equation 14.5.1.1](#theory-14.5.1-eq1) · Carbon retained in the sampled column

$$
M=\sum_{i=1}^{n} c_i s_i.
$$

<a id="theory-14.5.1-p3"></a>
Multiply layer thickness $h_i$ in metres by mean bulk snow density $\rho_i$ in kg/m³ to get $s_i$. Here $i$ labels a layer and its volume includes the pores. In [§14.4](arctic-haze.md#theory-14.4.2-p5), $\rho_i$ meant the density of solid ice. A thick, dense layer can hold more carbon than a thin layer with a higher mass fraction. Keep the profile too. The sum loses the location of the carbon.

<a id="theory-14.5.1-p12"></a>
**Matching depths.** Suppose the upper and lower 3 cm contain 200 and 20 µg/kg, respectively. A mean density of 300 kg/m³ over 0.06 m gives 18 kg/m² of snow. Split the mass equally and multiply µg/kg by kg/m². The two layers give $9\times200+9\times20=1{,}980$ µg/m², or **1.98 mg/m²**. Divide µg/m² by a thousand for mg/m² or by a billion for kg/m².

<a id="theory-14.5.1-p13"></a>
What if the upper half holds only a quarter of the snow mass? With the same mean density, the two layers now give $4.5\times200+13.5\times20=1{,}170$ µg/m², or **1.17 mg/m²**. These splits illustrate the sensitivity without bounding it. Measure density at the assay spacing or weigh each layer from a known area. When combining samples, weight each mass fraction by its share of the snow mass.

<details class="theory-proof">
<summary>Show full derivation · From a snow sample to a square metre</summary>

<a id="theory-14.5.1-p4"></a>
Take each of the $n$ layers in turn. Over one square metre, layer $i$ occupies $h_i$ cubic metres when its thickness is $h_i$ metres. Multiply by its mean bulk density $\rho_i$ in kg/m³ to get snow mass per area $s_i$ in kg/m². The assay $c_i$ in kg/kg must represent the whole layer by mass. The layer contributes $c_i s_i$ kilograms of carbon per square metre.

<a id="theory-14.5.1-eq2" tabindex="-1"></a>
[Equation 14.5.1.2](#theory-14.5.1-eq2) · From density to layer inventory

$$
\begin{aligned}
s_i &= \rho_i h_i,\\
c_i s_i &= c_i\rho_i h_i.
\end{aligned}
$$

<a id="theory-14.5.1-p5"></a>
Add the inventories of adjacent layers with no gaps or overlaps to get [the column sum](#theory-14.5.1-eq1). Split a uniform layer in two to check it. Both halves have the original mass fraction and their snow masses add to the original snow mass, so the inventory stays the same.

</details>

<a id="theory-14.5.1-p6"></a>
**Constructed example.** Give snowpack B two layers in a new pit. The top holds 10 kg of snow per square metre at 100 µg of refractory black carbon per kilogram. That gives 1,000 µg/m², or 1.0 mg/m². The lower layer holds 30 kg/m² at 20 µg/kg, another 0.6 mg/m². Together they hold **1.6 mg/m²**. For comparison, stipulate that coarser, clean snowpack A contains zero refractory black carbon.

<a id="theory-14.5.1-p7"></a>
Now let half the snow mass in the top layer pass directly from ice to vapour by sublimation. Suppose all its carbon stays there and the lower layer stays intact. Divide the same 1,000 µg/m² by the remaining 5 kg/m². The surface mass fraction **doubles to 200 µg/kg** with no new carbon at all. The column still holds 1.6 mg/m². We have made no assumption about how much light the changed snow reflects.

### How much arrived between visits?

<a id="theory-14.5.1-p8"></a>
Follow one patch from the moving surface down to a fixed base. Let $M_0$ and $M_1$ be its carbon inventories before and after a storm. Count wet and dry atmospheric deposition as $D$, other imports such as drifting snow as $I$, and exports such as wind loss and carbon in escaping meltwater as $L$.

<a id="theory-14.5.1-p17"></a>
Digging destroys the sampled column, so use replicate pits in comparable parts of the patch at each visit. Variation among pits makes the change in inventory uncertain. If you always sample the top 10 cm, fresh snow can push the lower cut upward past a carbon-rich layer. Include newly excluded carbon in $L$ even if it stays in the snowpack. If the cut descends, include newly sampled carbon in $I$.

<a id="theory-14.5.1-p14"></a>
Express each term in kg of carbon per square metre. Count each crossing once, with transfers positive or zero. If the measured carbon is neither produced nor destroyed inside the patch, [conservation of mass](air-mass-histories.md#theory-7.4.1-p9) gives the deposition.

<a id="theory-14.5.1-eq3" tabindex="-1"></a>
[Equation 14.5.1.3](#theory-14.5.1-eq3) · Deposition required by the two inventories

$$
D = M_1-M_0-I+L.
$$

<a id="theory-14.5.1-p9"></a>
**A storm with no change in inventory.** In a separate trial, suppose B holds 1.6 mg/m² at both visits. Drifting snow brings in 0.2 mg/m² of carbon and total exports reach 0.5 mg/m². How much must the atmosphere replace? Subtract the import from the loss to get $D=1.6-1.6-0.2+0.5=0.3$ mg/m².

<a id="theory-14.5.1-p15"></a>
If only exports vary from 0.4 to 0.6 mg/m², deposition ranges from **0.2 to 0.4 mg/m²**. Without a ceiling on exports, the inventories alone give no upper bound on deposition.

<a id="theory-14.5.1-p18"></a>
**Does the storm still have to deliver carbon?** Suppose the earlier pits place $M_0$ between 1.4 and 1.8 mg/m². Allow any combination of that range and the export range. Keep $M_1$ at 1.6 and $I$ at 0.2 mg/m². Which starting inventory leaves the least for the atmosphere to supply?

<a id="theory-14.5.1-p19"></a>
The largest starting inventory and smallest loss give $1.6-1.8-0.2+0.4=0$. The opposite extremes give $1.6-1.4-0.2+0.6=0.6$ mg/m². The range **0 to 0.6 mg/m²** now admits a storm with no deposition of refractory black carbon.

<a id="theory-14.5.1-p20"></a>
A negative answer means something different. With equal inventories, an import of 0.7 and a loss of 0.5 mg/m² give a residual of −0.2 mg/m². Gross deposition cannot be negative. Those inputs cannot all hold under this budget. Recheck the pit estimates, the boundaries and any missing exports before reporting a deposit.

<a id="theory-14.5.1-p16"></a>
The inventory change equals deposition only when other imports balance exports. Recall [the falling drop](precipitation-attribution.md#theory-14.2.1-p27). If it evaporates and returns a particle to the air, capture in the cloud alone contributes nothing to wet deposition on this patch.

<details class="theory-proof">
<summary>Show full derivation · Which boundary crossings count?</summary>

<a id="theory-14.5.1-p10"></a>
Start with the first inventory $M_0$. Add all carbon delivered by precipitation and dry settling or transfer, $D$, plus other imports $I$. Count each export toward $L$ when it crosses the boundary. If that carbon returns, count the return as a new input. The stock left at the second visit is $M_1$. All five terms refer to the same area in kg of carbon per square metre. Internal movement between layers cancels because each transfer leaves one layer and enters another.

<a id="theory-14.5.1-eq4" tabindex="-1"></a>
[Equation 14.5.1.4](#theory-14.5.1-eq4) · Account for the initial stock and every input

$$
M_0+D+I=M_1+L.
$$

<a id="theory-14.5.1-p11"></a>
Subtract the initial inventory and the other imports from both sides to obtain [the deposition budget](#theory-14.5.1-eq3). An extra unit exported requires one extra unit delivered for the same final stock.

</details>

<a id="theory-14.5.2"></a>
## 14.5.2 Spectral albedo and glacier ice

### What disappears when we add the wavelengths?

<a id="theory-14.5.2-p1"></a>
Could reflected light tell us how much carbon remains? Cover B with clean snow. The column down to the same base still holds 1.6 mg/m². As the cover thickens, more light can return to the sky without reaching the buried particles. If hardly any light reaches them, their effect on surface reflection can be tiny. [[2]](#whicker "Whicker et al. (2022) · §§2.1–2.2, pp. 1200–1201 · layer reflection and transmission")

<a id="theory-14.5.2-p24"></a>
Consider exposed grains in deep, uniform dry snow. At fixed ice volume fraction, light encounters more grains per metre in finer snow and can escape after a shorter path through ice. This model assumes grains large compared with the wavelength, weak absorption at each scattering event and separate impurity particles that scatter negligibly. It neglects close packing. [[3]](#snow "Kokhanovsky et al. (2018) · abstract and §1, p. 2371, §2.1, pp. 2372–2373, Eqs. 6 and 9–18 · paths and absorption in deep snow")

<a id="theory-14.5.2-p25"></a>
Now add absorbing particles to the finer snow. In parts of the near infrared the shorter ice path can save more light than the particles absorb. In the visible, ice absorbs so little that the particles can dominate. Combining these effects, we expect finer, impure snow to reflect more near-infrared light and less visible light than coarser, clean snow when those conditions hold. [[2]](#whicker "Whicker et al. (2022) · §§3.1–3.2, Figs. 3 and 7–8, pp. 1205 and 1208–1209 · grain size and impurity response") [[3]](#snow "Kokhanovsky et al. (2018) · §2.1, Eqs. 9–18, pp. 2372–2373 · combining path length and absorption")

<a id="theory-14.5.2-p2"></a>
Just above level snow, measure sunlight crossing a square metre from the whole sky and reflected sunlight returning from the whole lower hemisphere. At wavelength $\lambda$ in nm, write the incident and reflected spectral irradiances, respectively, as $E_\lambda^\downarrow$ and $E_\lambda^\uparrow$ in W m⁻² nm⁻¹. Include the projected direct beam and [diffuse skylight](../optics/radiative-transfer.md#theory-8.5.1-p4) once each. Their sum supplies the incident light. **Spectral albedo** $a_\lambda$ is the reflected fraction where incident light is positive. Broadband albedo $a$ is the fraction over the full chosen wavelength interval, with positive total incident power. Both are dimensionless. [[2]](#whicker "Whicker et al. (2022) · p. 1203, end of §2 · incident spectrum weighting")

<a id="theory-14.5.2-eq1" tabindex="-1"></a>
[Equation 14.5.2.1](#theory-14.5.2-eq1) · Weight each wavelength by the light reaching the snow

$$
\begin{aligned}
a_\lambda &= E_\lambda^\uparrow/E_\lambda^\downarrow,\\
a &= \frac{\int a_\lambda E_\lambda^\downarrow\,\mathrm d\lambda}
{\int E_\lambda^\downarrow\,\mathrm d\lambda}.
\end{aligned}
$$

<a id="theory-14.5.2-p3"></a>
Both integrals cover the same illuminated wavelengths. An aircraft looking in one direction samples only part of the reflected field. Converting [directional reflectance](../optics/surface-and-sensor.md#flux-and-directional-reflectance) to albedo requires information about the other directions. And for a thin layer, light missing from the upward flux can also escape through the bottom. [[3]](#snow "Kokhanovsky et al. (2018) · Eqs. 16–18, p. 2373 · viewing and illumination angles") [[2]](#whicker "Whicker et al. (2022) · §§2.1–2.2, pp. 1200–1201 · reflection and transmission")

<details class="theory-proof">
<summary>Show full derivation · From spectral irradiance to band totals</summary>

<a id="theory-14.5.2-p4"></a>
Partition the interval into nonoverlapping bands indexed by $b$. For either arrow, down for incident and up for reflected, integrate spectral irradiance $E_\lambda$ in W m⁻² nm⁻¹ over wavelength $\lambda$ in nm within band $b$. This gives band irradiance $F_b$ in W m⁻². Divide reflected by incident power in each illuminated band to define its dimensionless albedo $a_b$.

<a id="theory-14.5.2-eq2" tabindex="-1"></a>
[Equation 14.5.2.2](#theory-14.5.2-eq2) · The two integrals in one band

$$
\begin{aligned}
F_b^\downarrow &= \int_b E_\lambda^\downarrow\,\mathrm d\lambda,\\
F_b^\uparrow &= \int_b E_\lambda^\uparrow\,\mathrm d\lambda
= a_b F_b^\downarrow.
\end{aligned}
$$

<a id="theory-14.5.2-p5"></a>
Add reflected irradiances over all illuminated bands $b$ and divide by the sum of their incident irradiances. Substitute the band albedo $a_b$ times downward irradiance $F_b^\downarrow$ for each upward irradiance $F_b^\uparrow$. The units W m⁻² cancel in the broadband ratio $a$.

<a id="theory-14.5.2-eq3" tabindex="-1"></a>
[Equation 14.5.2.3](#theory-14.5.2-eq3) · Add powers before dividing

$$
a=\frac{\sum_b F_b^\uparrow}{\sum_b F_b^\downarrow}
=\frac{\sum_b a_b F_b^\downarrow}{\sum_b F_b^\downarrow}.
$$

<a id="theory-14.5.2-p6"></a>
Join the band integrals and replace the reflected spectrum by spectral albedo times the incident spectrum. This gives [the continuous weighting](#theory-14.5.2-eq1). For sampled spectral densities include each wavelength width once. For powers already integrated over a band, the width is already included. If only one band receives light, its albedo is the broadband result. In darkness the ratio is undefined.

</details>

### Two snowpacks return the same power

<a id="theory-14.5.2-p7"></a>
Reuse A and B as labels for coarser clean and finer impure snow. Both surfaces are optically thick under the same illumination and geometry. We prescribe their albedos independently of [B’s pit profile](#theory-14.5.1-p6). Two bands supply all the light in this example, 300 W/m² in the visible and 200 W/m² in the near infrared. Give A band albedos of 0.96 and 0.56, respectively. If B reflects 0.88 of the visible light, what near-infrared albedo would make the totals equal?

<a id="theory-14.5.2-p8"></a>
A reflects 288 + 112 = 400 W/m². B returns only 264 W/m² in the visible, so it needs 136 W/m² from the remaining 200. That requires **0.68** in the near infrared. If the deficit demanded more than the available 200 W/m², a passive surface could never tie. Compare the tops of the bars, then the two differences marked between them. The [derivation](#theory-14.5.2-eq4) shows when those differences cancel.

<a id="theory-14.5.2-fig1"></a>
![Both snowpacks reflect 400 W/m². From A to B, visible reflection falls from 288 to 264 W/m² and near-infrared reflection rises from 112 to 136 W/m².](../../images/snow-impurities/charts.svg)

**Figure 14.5.2.1. Constructed example.** Each segment’s height gives the power reflected per square metre in one band. B loses 24 W/m² in the visible compared with A and gains exactly that much in the near infrared. Both reflect 400 of the incident 500 W/m² for a broadband albedo of **0.80**.

<details class="theory-proof">
<summary>Show full derivation · When do the two differences cancel?</summary>

<a id="theory-14.5.2-p9"></a>
Let $q$ be the visible share of incident power, strictly between zero and one. The near infrared supplies the remaining share $1-q$. Use $v$ for visible and $r$ for near infrared. Write $\Delta a$ for B’s broadband albedo minus A’s and $\Delta a_v$ and $\Delta a_r$ for the corresponding band differences. All are dimensionless. Subtract [the two weighted means](#theory-14.5.2-eq3) under the same light. For a tie, set the difference to zero and move the visible term to the other side.

<a id="theory-14.5.2-eq4" tabindex="-1"></a>
[Equation 14.5.2.4](#theory-14.5.2-eq4) · Compensation at equal broadband albedo

$$
\begin{aligned}
\Delta a &= q\Delta a_v+(1-q)\Delta a_r,\\
0 &= q\Delta a_v+(1-q)\Delta a_r,\\
\Delta a_r &= -\frac{q}{1-q}\Delta a_v.
\end{aligned}
$$

<a id="theory-14.5.2-p10"></a>
The visible share is 300/500, or 0.60. The visible difference is −0.08, so the required near-infrared difference is positive and 1.5 times as large, or +0.12. Adding 0.12 to 0.56 recovers 0.68. If the required albedo exceeded one, a passive reflector could never make up the deficit in that band.

</details>

<a id="theory-14.5.2-p11"></a>
Move 50 W/m² of incident light from the visible into the near infrared. Keep the band albedos fixed, as if we had scaled the light within each band without changing its spectral shape or angular distribution. Which snowpack now reflects more? A returns 380 W/m² and B returns 390 W/m². Their broadband albedos are **0.76 and 0.78**. Even A alone has darkened from 0.80 to 0.76 with no change to the snow.

<a id="theory-14.5.2-p13"></a>
**Try a third sky.** Keep 500 W/m² in total but put 350 in the visible. Predict the sign of the change from A to B. Could a broadband reading of 0.83 distinguish them if the only error were a hard measurement bound of ±0.01?

<a id="theory-14.5.2-p14"></a>
**Check.** The extra visible weight favours A. Its bands return 336 + 84 = 420 W/m², giving 0.84. B returns 308 + 102 = 410 W/m², giving 0.82. Both fit at the ends of the allowed interval. A visible albedo of 0.88 with the same bound would exclude A’s 0.96. That picks B from this pair. It still cannot identify the absorber or weigh it.

<a id="theory-14.5.2-p12"></a>
The Python example checks the first two skies using prescribed albedos. It then follows the carbon through [sublimation](#theory-14.5.1-p7) using only snow masses and mass fractions. Neither calculation supplies an input to the other.

```python
"""Compare synthetic snow albedos and track retained carbon separately."""

# Synthetic snow. Visible band first, near infrared second.
for visible, infrared in [(300, 200), (250, 250)]:
    print(f"Incident {visible} + {infrared} W/m²")
    for snow, visible_albedo, infrared_albedo in [
        ("A", 0.96, 0.56),
        ("B", 0.88, 0.68),
    ]:
        visible_up = visible * visible_albedo
        infrared_up = infrared * infrared_albedo
        reflected = visible_up + infrared_up
        albedo = reflected / (visible + infrared)
        print(
            f"{snow}  {visible_up:g} + {infrared_up:g} = "
            f"{reflected:g} W/m²  albedo {albedo:.2f}"
        )

# Separate mass balance for B. Retain all refractory black carbon.
top_snow, lower_snow = 10, 30  # kg/m²
top_mass_fraction, lower_mass_fraction = 100, 20  # µg/kg
top_carbon = top_snow * top_mass_fraction  # µg/m²
lower_carbon = lower_snow * lower_mass_fraction
for remaining in [top_snow, top_snow / 2]:
    mass_fraction = top_carbon / remaining
    inventory = (remaining * mass_fraction + lower_carbon) / 1000
    print(
        f"Top {remaining:g} kg/m², {mass_fraction:g} µg/kg, "
        f"column {inventory:.1f} mg/m²"
    )
```

```text
Incident 300 + 200 W/m²
A  288 + 112 = 400 W/m²  albedo 0.80
B  264 + 136 = 400 W/m²  albedo 0.80
Incident 250 + 250 W/m²
A  240 + 140 = 380 W/m²  albedo 0.76
B  220 + 170 = 390 W/m²  albedo 0.78
Top 10 kg/m², 100 µg/kg, column 1.6 mg/m²
Top 5 kg/m², 200 µg/kg, column 1.6 mg/m²
```

### What did the pit tell the optical team?

<a id="theory-14.5.2-p15"></a>
At Lautaret, the researchers asked how well the spectrum could recover both grain structure and impurity absorption. They fitted surface albedo from 400 to 1050 nm, allowing dust and black carbon to absorb differently across wavelengths. Agreement with the spectra helped guide the choice of dust optics. For an independent check on grain structure, pit instruments measured **specific surface area**, the ice surface area per kilogram of snow, with an estimated uncertainty of 10%. Larger grains of similar shape expose less area per kilogram. [[1]](#lautaret "Tuzet et al. (2020) · §§2.1–2.2.3, pp. 4556–4559, Eqs. 3–7 · joint fit, pit instruments and dust choice")

<a id="theory-14.5.2-p16"></a>
Dust complicates the carbon comparison. The team expressed both the fit and the pit results as **equivalent black carbon**. How much black carbon would match the dust’s integrated radiative effect over 350–900 nm? They added that amount to the black carbon concentration. Changing from ng/g to µg/kg leaves the numerical value unchanged. Adding the dust equivalent changes what we count. [[1]](#lautaret "Tuzet et al. (2020) · §2.4, Eq. 10, pp. 4560–4561 · equivalent black carbon")

<a id="theory-14.5.2-p26"></a>
Three days in the first winter stand out. Handheld spectra implied more than 100 ng/g of equivalent black carbon while the pit estimates fell below 50 ng/g. Across all 21 paired days the squared correlation was 0.44. Excluding those three days raises it to 0.88 but leaves the discrepancy unexplained. [[1]](#lautaret "Tuzet et al. (2020) · §2.4, Eq. 10, Table 1 and Fig. 3a–c, pp. 4560–4563 · conversion and surface comparison")

<a id="theory-14.5.2-p17"></a>
In a separate study of light **inside** the snow, the optical and pit estimates of grain surface area nearly agreed in one layer. On 13 February 2018 the team fitted how fast light weakened with depth, 11–14 cm below the surface. The fitted curve follows most of the smoothed measurements but dips below them near 880 nm. The fit gave a specific surface area of 22.8 m²/kg, close to the measured 23.4 m²/kg. [[4]](#profile "Tuzet et al. (2019) · Figs. 5–6, p. 2177 · profile 002, irradiance within snow and the 11–14 cm layer")

<a id="theory-14.5.2-p28"></a>
The carbon estimates diverged. The fit used 28.0 ng/g of black carbon where the assay found 4.6 ng/g of refractory black carbon. The model and instrument define carbon differently. Even a close match in surface area cannot resolve that difference. To weigh the retained refractory carbon per square metre, multiply 4.6 µg/kg by the layer’s snow mass per square metre. [[4]](#profile "Tuzet et al. (2019) · Fig. 5, p. 2177 · fitted black carbon and measured refractory black carbon")

<a id="theory-14.5.2-p29"></a>
The wider study compared **equivalent** concentrations. Its reported bias therefore measures a different discrepancy. The authors excluded measured equivalent refractory black carbon below 5 ng/g. Over 5–60 ng/g the squared correlation was 0.81. The authors reported that optical estimates ran high relative to chemical estimates by 14.6 ng/g of equivalent black carbon. [[4]](#profile "Tuzet et al. (2019) · §4.1, p. 2176 · sensitivity threshold and bias on the equivalent basis")

### How would you test a storm estimate?

<a id="theory-14.5.2-p18"></a>
Use the pit samples both to test the optical estimate and to supply the [inventory budget](#theory-14.5.1-eq3).

1. **Before the storm**, mark comparable plots. Measure snow mass and carbon by layer in replicate pits to a fixed base and reserve undisturbed plots for the return visit.
2. **Between visits**, track drift, wind loss and carbon carried away in meltwater.
3. **Before digging on return**, record incident and reflected spectra, solar angle, direct and diffuse light, slope and the area in view.
4. **Then dig** replicate pits within that area to the same base. Measure grain structure, snow mass and carbon by layer.
5. **Before seeing the carbon assays**, fix the optical assumptions and use the measured grain structure and layer boundaries to estimate carbon from the spectrum.

<a id="theory-14.5.2-p27"></a>
Now reveal the assays. Compare masses of the same constituent by layer and for the column. Report the range consistent with measurement error, variation among pits and uncertainty in absorption per unit mass. Supplying the carbon profile up front would test a prediction of reflected light. To estimate deposition, carry the pit variation and the uncertainty in other transfers through the budget.

<a id="theory-14.5.2-p19"></a>
[Particula’s solar flux calculation](../../guide/optics/solar-flux.md#calculate-reflected-flux-over-two-surfaces) takes surface albedo as an input. Predicting it from a pit requires a separate model of light transport in snow. The guide compares reflected fluxes at the top of the atmosphere. For snow albedo, divide the upward reflected flux at the surface by the sum of direct and diffuse downward fluxes there over the same wavelengths.

### What changes when the last snow melts?

<a id="theory-14.5.2-p20"></a>
In the snow calculation of Whicker and colleagues, ice grains scatter light in air. In their compact glacier ice calculation, air bubbles scatter light in continuous ice. Light also reflects and refracts at the ice boundary. The radius in one calculation belongs to a grain and in the other to a bubble. Making snow grains larger cannot make that switch. At fixed black carbon mass fraction the modelled darkening varies with the available ice–air interface. In the limiting case of nearly bubble-free, dark ice, scattering by added particles can even brighten the model surface. [[2]](#whicker "Whicker et al. (2022) · Figs. 1, 3 and 7–8, §§3.1–3.2 · host structure and limiting simulations")

<a id="theory-14.5.2-p21"></a>
Brighter, drained ice replaced wet, polished surfaces at site S6 in western Greenland from 20 to 21 July 2017. Aircraft mapped a widespread increase in [directional reflectance](#theory-14.5.2-p3) at 820–860 nm. That band alone leaves broadband albedo undetermined. Tedstone and colleagues saw evidence of drainage and the return of a porous surface layer, the **weathering crust**. They could not uniquely separate changes in the crust from changes in algae. Before attributing brightening to particle loss, map snow, ice and water separately and revisit the same ice to measure the crust, bubbles and absorbers. Algae can grow in place, so [the carbon budget above](#theory-14.5.1-p14) would need a growth term to describe algal biomass. [[5]](#greenland "Tedstone et al. (2020) · §3.1, p. 523, §§4.3–4.4 and Fig. 4a–h, pp. 526–529 · near-infrared change and competing explanations")

### What would you take back from the field?

<a id="theory-14.5.2-p22"></a>
[On the two foggy mornings at Sammaltunturi](fog-visibility.md#theory-14.1-p1), the same humidity reading left us asking how much liquid hung in the air and how the drops shared it. Here the same reflected fraction leaves us asking how the grains scatter light and what absorbs it. Take the spectrum before disturbing the snow. Then take the layer samples. To say how much fell during the storm, bring the earlier inventory and a record of what crossed the patch’s boundaries.

<a id="theory-14.5.2-p23"></a>
Suppose we catch a particle as it lands. Can we tell how it travelled? [The next chapter opens with a 30 µm grain of volcanic ash in a yard](ash-fallout.md#theory-15.1-p1).

[Part III opening and symbols](../parts/part-iii/index.md) · [Index for Part III](../parts/part-iii/subject-index.md)

## Sources

<a id="lautaret"></a>
[1] F. Tuzet and others (2020). [Quantification of the radiative impact of light-absorbing particles during two contrasted snow seasons at Col du Lautaret (2058 m a.s.l., French Alps)](https://doi.org/10.5194/tc-14-4553-2020). *The Cryosphere* 14, 4553–4579. [§§2.1–2.2.3, pp. 4556–4559](https://tc.copernicus.org/articles/14/4553/2020/tc-14-4553-2020.pdf#page=4) (PDF 4–7), Eqs. 3–7, [§2.4, Eq. 10, pp. 4560–4561](https://tc.copernicus.org/articles/14/4553/2020/tc-14-4553-2020.pdf#page=8) (PDF 8–9), [Table 1, p. 4562](https://tc.copernicus.org/articles/14/4553/2020/tc-14-4553-2020.pdf#page=10) (PDF 10) and [Fig. 3a–c, p. 4563](https://tc.copernicus.org/articles/14/4553/2020/tc-14-4553-2020.pdf#page=11) (PDF 11). Return to [the undisturbed patch](#theory-14.5-p1), [sampling depths](#theory-14.5.1-p1), [the joint fit](#theory-14.5.2-p15), [the conversion](#theory-14.5.2-p16) or [the three days](#theory-14.5.2-p26).

<a id="whicker"></a>
[2] C. A. Whicker and others (2022). [SNICAR-ADv4: a physically based radiative transfer model to represent the spectral albedo of glacier ice](https://doi.org/10.5194/tc-16-1197-2022). *The Cryosphere* 16, 1197–1220. [§§2.1–2.2, pp. 1200–1201](https://tc.copernicus.org/articles/16/1197/2022/tc-16-1197-2022.pdf#page=4) (PDF 4–5), Eqs. 1–6, [Fig. 1, p. 1201](https://tc.copernicus.org/articles/16/1197/2022/tc-16-1197-2022.pdf#page=5) (PDF 5), [end of §2, p. 1203](https://tc.copernicus.org/articles/16/1197/2022/tc-16-1197-2022.pdf#page=7) (PDF 7), [§§3.1–3.2, pp. 1204–1209](https://tc.copernicus.org/articles/16/1197/2022/tc-16-1197-2022.pdf#page=8) (PDF 8–13), [Fig. 3, p. 1205](https://tc.copernicus.org/articles/16/1197/2022/tc-16-1197-2022.pdf#page=9) (PDF 9), [Fig. 7, p. 1208](https://tc.copernicus.org/articles/16/1197/2022/tc-16-1197-2022.pdf#page=12) (PDF 12) and [Fig. 8, p. 1209](https://tc.copernicus.org/articles/16/1197/2022/tc-16-1197-2022.pdf#page=13) (PDF 13). Return to [the grain-size paths](#theory-14.5-p2), [spectral weighting](#theory-14.5.2-p2), [burial](#theory-14.5.2-p1), [competing effects](#theory-14.5.2-p25), [transmission](#theory-14.5.2-p3) or [air bubbles in ice](#theory-14.5.2-p20).

<a id="snow"></a>
[3] A. Kokhanovsky and others (2018). [On the reflectance spectroscopy of snow](https://doi.org/10.5194/tc-12-2371-2018). *The Cryosphere* 12, 2371–2382. [Abstract and §1, p. 2371](https://tc.copernicus.org/articles/12/2371/2018/tc-12-2371-2018.pdf#page=1) (PDF 1) and [§2.1, pp. 2372–2373](https://tc.copernicus.org/articles/12/2371/2018/tc-12-2371-2018.pdf#page=2) (PDF 2–3), Eqs. 6 and 9–18. Return to [light paths](#theory-14.5.2-p24), [the combined effects](#theory-14.5.2-p25) or [viewing direction](#theory-14.5.2-p3).

<a id="profile"></a>
[4] F. Tuzet and others (2019). [Influence of light-absorbing particles on snow spectral irradiance profiles](https://doi.org/10.5194/tc-13-2169-2019). *The Cryosphere* 13, 2169–2187. [§§3.4.2–4.1, pp. 2176–2177](https://tc.copernicus.org/articles/13/2169/2019/tc-13-2169-2019.pdf#page=8) (PDF 8–9), especially [Figs. 5–6, profile 002, p. 2177](https://tc.copernicus.org/articles/13/2169/2019/tc-13-2169-2019.pdf#page=9) (PDF 9). Return to [the grain comparison](#theory-14.5.2-p17), [the carbon comparison](#theory-14.5.2-p28) or [the wider sample](#theory-14.5.2-p29).

<a id="greenland"></a>
[5] A. J. Tedstone and others (2020). [Algal growth and weathering crust state drive variability in western Greenland Ice Sheet ice albedo](https://doi.org/10.5194/tc-14-521-2020). *The Cryosphere* 14, 521–538. [§3.1, p. 523](https://tc.copernicus.org/articles/14/521/2020/tc-14-521-2020.pdf#page=3) (PDF 3), [§§4.3–4.4, pp. 526–528](https://tc.copernicus.org/articles/14/521/2020/tc-14-521-2020.pdf#page=6) (PDF 6–8) and [Fig. 4a–h, p. 529](https://tc.copernicus.org/articles/14/521/2020/tc-14-521-2020.pdf#page=9) (PDF 9). Return to [the drained ice](#theory-14.5.2-p21).

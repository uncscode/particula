---
theorySection: true
theorySymbols:
  m: local-drop-mass@theory-4.4.1-p2
  t: local-elapsed-time@theory-4.4.1-p2
  D: diameter@theory-4.4.1-p2
  C: local-mass-concentration@theory-4.4.1-p2
  κ: local-diffusivity@theory-4.4.1-p2
  K: local-flow-per-unit-gap@theory-4.4.1-p3
  β: local-transfer-factor@theory-4.4.1-p3
  π: local-circle-constant@theory-4.4.1-p3
  ρ: local-liquid-density@theory-4.4.1-p4
  α: local-mass-accommodation-coefficient@theory-4.4.1-p8
  c: local-mean-molecular-speed@theory-4.4.1-p9
  r: local-distance-from-drop-center@theory-4.4.1-p15
  H: local-heat-resistance-ratio@theory-4.4.2-p3
  L: local-latent-heat@theory-4.4.2-p3
  k: local-thermal-conductivity-of-air@theory-4.4.2-p3
  T: local-temperature@theory-4.4.2-p3
  W: local-molar-mass@theory-4.4.2-p3
  R: local-molar-gas-constant@theory-4.4.2-p3
  N: number-concentration@theory-4.4.3-p1
  M: local-absorbing-liquid-mass@theory-4.4.3-p2
  B: local-absorbing-seed-mass@theory-4.4.3-p2
  τ: local-closing-or-mixing-time@theory-4.4.3-p7
  y: local-weighted-departure@theory-4.4.4-p11
description: Find out why a cloud-sized water drop can vanish in seconds while a haze drop a millionth of its volume takes many minutes, then calculate how fast a haze reaches its new balance.
---

# 4.4 Condensation and evaporation kinetics

<a id="theory-4.4"></a>
<a id="theory-4.4-fig1"></a>
![Two drops, each with a clock. A water drop 20 µm across, alone in air held at 90% humidity, is gone in about 5.5 seconds. A haze drop 200 nm across has shrunk a little after 10 minutes and is near a balance, so it does not vanish. Under each, a bar for the vapor its surface needs at the start stands taller than a bar for the vapor in the air. The gap is 0.94 g/m³ for water and only 1.5 µg/m³ for the haze, about 630,000 times smaller. The drops and bar pairs are not to one scale.](../../images/condensation-kinetics/toc.svg)

<a id="theory-4.4-p1"></a>
A drop of pure water 20 µm in diameter hangs alone in air held at 283.15 K, 1 atm and 90% relative humidity. It is gone in 5.5 s. A haze drop 200 nm in diameter has a millionth of the volume. It sits in the diluted haze of [Section 4.3](organic-partitioning.md#theory-4.3-p1), at 298.15 K. It will not vanish. It has to lose only 28% of its liquid to reach balance, where as many molecules return as leave. After 10 minutes it has lost 26% and is still shrinking. Why does the drop with a million times more liquid finish first? Make a guess before you read on.

<a id="theory-4.4-p2"></a>
Compare the vapor. A drop evaporates when its surface needs more vapor than the air holds, and we call the difference the *gap*. The rate of loss is the gap times how easily vapor crosses it. For the water drop the gap starts at 0.94 g per cubic meter of air. For the haze drop it starts at 1.50 µg per cubic meter, about 630,000 times smaller.

<a id="theory-4.4-p3"></a>
The water drop is alone, because a crowd would fill the air with vapor. In sealed air at the same fixed temperature, about 225 such drops per cubic centimeter hold enough water to bring the air from 90% humidity to saturation. Times and rates on this page are calculated unless we cite a measurement.

## Knowledge graph

<a id="theory-4.4-fig2"></a>
<img src="../../images/condensation-kinetics/graph.svg" width="360" alt="Concept map of what sets the pace of evaporation. The center compares two columns on one vapor scale, in micrograms per cubic meter of air, for a haze just after mixing with clean air. The air holds 1.5 and the surface of a drop needs 3.0. The gap between them drives the loss, and in a closed parcel the two levels meet at 2.21. Above, two hindrances stand side by side. Molecules take a winding walk along the air path, and the surface turns some back. Arrows from both lead to a barrier that stands across the gap. They slow the crossing and leave the two columns as they are. Below, loss equals the gap times the ease of crossing. Loss has three effects, and each one shrinks the gap. It fills the air, from 1.5 to 2.21. It dilutes the compound in the liquid, from 60 to 44 percent, so the surface needs less vapor. It cools the drop, which also lowers the vapor needed. Dashed arrows mark this effect because it is strong for water and negligible for the haze. More drops share one parcel of air, so they fill it sooner. The interior of a drop resupplies the skin. If mixing inside is slow, loss dilutes the skin first and the vapor needed falls early. Values are calculated, and symbols are illustrative.">

<a id="theory-4.4-p4"></a>
Start with the two columns, drawn for the haze just after mixing. The air holds 1.5 µg/m³ of vapor and the surface needs 3.0. The gap between them drives the loss. Two things above the columns make the gap harder to cross. Molecules must wander off through the air, and the surface can turn some of them back.

<a id="theory-4.4-p5"></a>
The loss also shrinks its own gap, in three ways. It fills the air, which raises the left column. It dilutes the compound in the liquid and it cools the drop, and both lower the right column. Two boxes at the bottom change how soon this happens. More drops in the same air fill it sooner. A drop that mixes slowly inside runs short of the compound at its skin. We take the hindrances first, for one drop in air that never changes.

<a id="theory-4.4.1"></a>
## 4.4.1 Vapor diffusion and interfacial resistance

### How fast can vapor leave one drop?

<a id="theory-4.4.1-p1"></a>
Molecules that have just left the drop collide with air molecules and drift away by diffusion. Until they do, they crowd the surface, and some of them return.

<a id="theory-4.4.1-p2"></a>
Let $m$ be the mass of the drop, $D$ its diameter and $t$ the time. Let $C_\text{g}$ be the vapor in the air far from the drop (g for gas) and $C_\text{eq}$ the vapor that its surface needs for balance, both as mass per volume of air. Let $\kappa_\text{g}$ be the vapor’s diffusivity in air, in m² s⁻¹, with the same meaning as $\kappa$ in [§3.5](../properties/brownian-motion.md#theory-3.5.1-p3). **Many books write $D$ for diffusivity. Here $D$ is always the drop’s diameter.** The drop’s mass changes at the rate [[1]](#sp "Seinfeld & Pandis (2016) · p. 494, Eqs. 12.9–12.12, and p. 502, Eq. 12.43 · Steady diffusion to a sphere and its correction for small particles. We write it with diameter and mass concentration.")

<a id="theory-4.4.1-eq1"></a>
[Equation 4.4.1.1](#theory-4.4.1-eq1)

$$
\begin{aligned}
\frac{dm}{dt}&=K\,(C_\text{g}-C_\text{eq}), \\[4pt]
K&=2\pi D\,\kappa_\text{g}\,\beta .
\end{aligned}
$$

<a id="theory-4.4.1-p3"></a>
A negative rate means evaporation. The *transfer coefficient* $K$ is the flow of vapor to one drop per unit of gap, in m³ s⁻¹. The *transfer factor* $\beta$ lies between 0 and 1. It is 1 when diffusion through the air is the only hindrance. Then the flow grows only as the diameter, although the area grows as its square, because vapor spreads away more steeply from a smaller sphere.

<a id="theory-4.4.1-p4"></a>
The mass of a drop grows as $D^3$ but its loss only as $D$. So if the gap and $\beta$ stay constant, the *square* of the diameter shrinks steadily. Wallace and Hobbs write the diffusion limit for an isolated cloud drop in terms of radius [[2]](#wh "Wallace & Hobbs (2006) · pp. 221–222, Eq. 6.21 and note 18 · Diffusion alone sets the rate in this limit, with drop and air at the same temperature."). Since diameter is twice radius, its square changes four times as fast as the square of the radius. For a liquid of density $\rho$ that starts at diameter $D_0$ [[1]](#sp "Seinfeld & Pandis (2016) · p. 495, Eq. 12.15 · The same law for the square of the radius."),

<a id="theory-4.4.1-eq2"></a>
[Equation 4.4.1.2](#theory-4.4.1-eq2)

$$
D^2=D_0^2-\frac{8\,\kappa_\text{g}\,\beta\,(C_\text{eq}-C_\text{g})}{\rho}\,t .
$$

<a id="theory-4.4.1-p5"></a>
Try both drops with $\beta=1$, the starting gap and a density of about 1,000 kg/m³. For water at 283.15 K and 1 atm, $\kappa_\text{g}$ is $2.26\times10^{-5}$ m² s⁻¹ [[3]](#lohmann "Lohmann & Mahrt (2026) · p. 248, Eq. 8.28 · Fit for the diffusivity of water vapor in air."). For the haze compound at 298.15 K we assume $5\times10^{-6}$, typical of a vapor of 200 g/mol [[4]](#tb "Topping & Bane, eds. (2022) · p. 45, Eq. 2.22 · An estimate of diffusivity from molar mass, which gives 5.6 × 10⁻⁶ m²/s at 200 g/mol."). The water drop would be gone in 2.4 s. The haze drop would need 667 s to lose all its liquid, including its seed, the part that in truth never evaporates. Its $D^2$ is 10,000 times smaller, but its gap is 630,000 times smaller and its vapor diffuses 4.5 times more slowly.

<a id="theory-4.4.1-p6"></a>
So the gap is the largest part of the answer. Before any cooling, and with [curvature](vapor-pressure.md#theory-4.1.3) neglected, it belongs to the liquid and its air, not to the size of the drop. With the corrections of the next two parts, but still without curvature, a water drop of only 200 nm would be gone from the same humid air in about 2 ms (milliseconds). A 20 µm drop of the haze compound alone would last 78 days if its gap stayed at 1.50 µg/m³.

<a id="theory-4.4.1-p7"></a>
Two things are still missing. The water drop [cools](#theory-4.4.2) as it evaporates, which stretches 2.4 s to the 5.5 s of the opening, still with $\beta=1$. The haze drop hardly cools. Yet it starts at only 54% of the rate that diffusion alone would give. What slows it?

### Which drop notices a reluctant surface?

<a id="theory-4.4.1-p8"></a>
So far we have ignored the surface. A molecule must strike the liquid to enter it, and it may still be turned back. The *mass accommodation coefficient* $\alpha$ is the probability that it enters [[4]](#tb "Topping & Bane, eds. (2022) · p. 44 · Definition of the accommodation coefficient as a probability.") [[1]](#sp "Seinfeld & Pandis (2016) · p. 497, Eq. 12.25, and p. 500 · Collision-limited flow with accommodation, and its definition as a sticking probability."). At a given temperature and composition, the same $\alpha$ limits escape. If it did not, the two flows could not match at balance.

<a id="theory-4.4.1-p9"></a>
We also treated the air as smooth. But a molecule moves in straight steps between changes of direction. Their effective length, the *mean free path*, is $\lambda=3\kappa_\text{g}/\bar c$, where $\bar c$ is the mean molecular speed. For the haze vapor $\bar c$ is 178 m s⁻¹ and $\lambda$ is 84 nm, almost the 100 nm radius of the drop. It belongs to this vapor and is not the [66 nm of air](../properties/drag-inertia-settling.md#theory-3.3.1-p1). The *Knudsen number* $\mathrm{Kn}=2\lambda/D$ is this path divided by the radius of the drop. Where it is small, the air acts as if it were smooth. It is 0.84 for the haze drop and only 0.012 for the water drop, whose vapor has a path of 118 nm.

<a id="theory-4.4.1-p10"></a>
The widely used Fuchs–Sutugin factor joins both effects [[1]](#sp "Seinfeld & Pandis (2016) · pp. 499–502, Table 12.1 and Eq. 12.43 · Fuchs–Sutugin factor with accommodation, and the mean free path that belongs with it. The split into two terms is our algebra.") [[4]](#tb "Topping & Bane, eds. (2022) · p. 44, Eqs. 2.18–2.21 · Knudsen number, factor and mean free path of the vapor, written with diameter."). Turned upside down, it splits into two resistances that add.

<a id="theory-4.4.1-eq3"></a>
[Equation 4.4.1.3](#theory-4.4.1-eq3)

$$
\frac1\beta=
\underbrace{\frac{1+0.377\,\mathrm{Kn}}{1+\mathrm{Kn}}}_{\text{air path}}
+\underbrace{\frac{4\,\mathrm{Kn}}{3\alpha}}_{\text{surface}} .
$$

<a id="theory-4.4.1-p11"></a>
For the haze drop at $\alpha=1$ the terms are 0.71 and 1.13. They add up to 1.84, so $\beta=0.54$. Even when every strike succeeds, the surface makes 61% of the resistance, because molecules strike such a small drop rarely compared with how easily they diffuse to it. Now make $\alpha$ ten times smaller. Which drop notices?

| Transfer factor $\beta$ | $\alpha=1$ | $\alpha=0.1$ | $\alpha=0.01$ |
| --- | ---: | ---: | ---: |
| Haze, 200 nm | 0.54 | 0.084 | 0.0088 |
| Water, 20 µm | 0.99 | 0.87 | 0.39 |

<a id="theory-4.4.1-p12"></a>
The haze drop does. At the same gap its loss becomes 6.5 times slower, while the water drop’s $\beta$ falls by only 12%. A molecule turned back by a large drop usually strikes it again before it can wander off, so it gets many chances.

<a id="theory-4.4.1-p13"></a>
One experiment let a single drop show both limits. Once a levitated drop of water and ethanol had lost its ethanol, its *squared* radius fell steadily, as diffusion predicts. Then a film of hexadecanol closed over it, and the *radius* itself fell steadily, as expected when every unit of area loses mass at a steady rate. For water crossing the film, $\alpha$ was $(2.85\pm0.20)\times10^{-5}$ [[5]](#davies "Davies et al. (2013) · Evaporation results and Table 1 · Drops of 22.5 to 25.5 µm initial radius at 293 K and about 80% humidity. Steady loss of squared radius, then of radius, under a hexadecanol film. The paper reports α as an evaporation coefficient and treats the two as equal."). The film was a compact layer made on purpose, so it is no model of haze.

<a id="theory-4.4.1-p14"></a>
For organic vapors in a closed chamber, another study found $\alpha=0.88\pm0.33$, averaged over several kinds of particle and vapor [[6]](#liu "Liu et al. (2019) · Abstract, p. 1, and p. 3 · Average accommodation coefficient over all seeds and vapors at 25 °C, with averages by seed from 0.8 to 1.0."). We therefore use $\alpha=1$ for the haze, as in the opening. We also try 0.1, which [other experiments](#theory-4.4.4-p8) suggest, and 0.01 to see how much it matters.

<details class="theory-proof">
<summary>Show full derivation · From spreading vapor to two resistances</summary>

<a id="theory-4.4.1-p15"></a>
Let $r$ be the distance from the center of the drop and $C(r)$ the vapor there. In still air and a steady state, the same flow crosses every sphere around the drop. Take it as positive toward the drop.

<a id="theory-4.4.1-eq4" tabindex="-1"></a>
[Equation 4.4.1.4](#theory-4.4.1-eq4) · Diffusion alone

$$
\begin{aligned}
\frac{dm}{dt}&=4\pi r^2\kappa_\text{g}\frac{dC}{dr}, \\[4pt]
C(r)&=C_\text{g}-(C_\text{g}-C_\text{eq})\frac{D}{2r}, \\[4pt]
\frac{dm}{dt}&=2\pi D\kappa_\text{g}\,(C_\text{g}-C_\text{eq}) .
\end{aligned}
$$

<a id="theory-4.4.1-p16"></a>
The second line has $C=C_\text{eq}$ at $r=D/2$ and $C=C_\text{g}$ far away. Its slope gives the third. The profile forms quickly. For a 200 nm drop the flow is within 1% of its steady value after about 6 µs, against minutes for the drop to change. This estimate treats the air as smooth, which is rough at this size.

<a id="theory-4.4.1-p17"></a>
Now suppose that only collisions matter. Molecules bring the mass $\bar cC_\text{g}/4$ to each unit of area per second, and a fraction $\alpha$ of it enters. At balance as much leaves, so the surface gives off $\alpha\bar cC_\text{eq}/4$. Multiply the difference by the area $\pi D^2$.

<a id="theory-4.4.1-eq5" tabindex="-1"></a>
[Equation 4.4.1.5](#theory-4.4.1-eq5) · Collisions alone

$$
\frac{dm}{dt}=\frac{\pi D^2\alpha\bar c}{4}\,(C_\text{g}-C_\text{eq}) .
$$

<a id="theory-4.4.1-p18"></a>
The factor between these limits is a fit, made for vapors much lighter than air. Ours is 6.9 times heavier than air, but the rate depends only weakly on that ratio [[1]](#sp "Seinfeld & Pandis (2016) · pp. 498–502, Eqs. 12.34 and 12.43 and Table 12.1 · Fuchs–Sutugin factor, fitted for light vapors, the comparison of formulas, and the weak effect of the molar-mass ratio (p. 500).").

<a id="theory-4.4.1-eq6" tabindex="-1"></a>
[Equation 4.4.1.6](#theory-4.4.1-eq6) · Fuchs–Sutugin factor

$$
\beta=\frac{0.75\,\alpha\,(1+\mathrm{Kn})}
{\mathrm{Kn}^2+\mathrm{Kn}+0.283\,\alpha\,\mathrm{Kn}+0.75\,\alpha} .
$$

<a id="theory-4.4.1-p19"></a>
Invert it and divide each term by $0.75\,\alpha\,(1+\mathrm{Kn})$ to get [Equation 4.4.1.3](#theory-4.4.1-eq3), where 0.377 is 0.283/0.75, rounded. For a large drop $\beta$ tends to 1. For a very small one it tends to $3\alpha/(4\,\mathrm{Kn})$, which returns [Equation 4.4.1.5](#theory-4.4.1-eq5) only if $\lambda=3\kappa_\text{g}/\bar c$. Keep that path with this formula. With the 66 nm of air, $\beta$ would come out about 13% too high for the haze drop at $\alpha=1$. Another formula with its own path, by Dahneke, gives 4% more at $\alpha=1$, so the last digits of our times have no physical meaning.

<a id="theory-4.4.1-p20"></a>
**Why the square of the diameter?** Put $m=\pi\rho D^3/6$ into [Equation 4.4.1.1](#theory-4.4.1-eq1).

<a id="theory-4.4.1-eq7" tabindex="-1"></a>
[Equation 4.4.1.7](#theory-4.4.1-eq7) · Shrinking drop

$$
\begin{aligned}
\frac{\pi\rho D^2}{2}\frac{dD}{dt}&=2\pi D\kappa_\text{g}\beta\,(C_\text{g}-C_\text{eq}), \\[4pt]
\frac{d(D^2)}{dt}&=\frac{8\kappa_\text{g}\beta}{\rho}\,(C_\text{g}-C_\text{eq}) .
\end{aligned}
$$

<a id="theory-4.4.1-p21"></a>
With a constant right side this gives [Equation 4.4.1.2](#theory-4.4.1-eq2). When the surface dominates, $\beta$ grows in proportion to $D$. Then $D$ itself falls steadily if the gap, $\alpha$ and $\bar c$ stay constant, as under the closed hexadecanol film.

</details>

<a id="theory-4.4.2"></a>
## 4.4.2 Heat transfer and droplet temperature

<a id="theory-4.4.2-p1"></a>
Evaporation takes heat from the drop. Does the cooling speed up the loss or slow it down?

<a id="theory-4.4.2-p2"></a>
It slows the loss, because a colder surface needs less vapor. At 283.15 K the water drop’s surface needs 9.40 g/m³, and air at 90% humidity holds 8.46. That is the starting gap of 0.94. The drop then cools until the heat flowing in from the air pays for the evaporation, which happens when it is only 0.92 K colder than the air. Its surface now needs 8.86 g/m³. The gap has shrunk to 0.40, and the drop lasts 5.5 s instead of 2.4. Condensation does the reverse. It warms the drop, which then needs more vapor, and the gap shrinks again.

<a id="theory-4.4.2-p3"></a>
Let $T$ be the temperature of the air, $k_\text{a}$ its thermal conductivity and $L$ the [latent heat](hydrostatic-balance.md#theory-1.4.3-p9), the heat taken up per kilogram evaporated. Let $W$ be the molar mass, $R$ the molar gas constant and $C^\circ$ the vapor needed over the pure, flat liquid at $T$. Take a drop of pure liquid that is much larger than the mean free path and only slightly colder than the air. Cooling divides its gap by the factor $1+H$, which is why 0.94 became 0.40 [[3]](#lohmann "Lohmann & Mahrt (2026) · pp. 247–249, Eqs. 8.23–8.29 · Vapor and heat resistances for a drop of a few micrometers or more. H is our name for their ratio.") [[1]](#sp "Seinfeld & Pandis (2016) · p. 725, Eq. 17.53 · The same two resistances written with diameter.").

<a id="theory-4.4.2-eq1"></a>
[Equation 4.4.2.1](#theory-4.4.2-eq1)

$$
\begin{aligned}
C_\text{eq}-C_\text{g}&=\frac{C^\circ-C_\text{g}}{1+H}, \\[4pt]
H&=\frac{\kappa_\text{g}LC^\circ}{k_\text{a}T}\left(\frac{LW}{RT}-1\right) .
\end{aligned}
$$

<a id="theory-4.4.2-p4"></a>
The size of the drop is absent, because vapor and heat spread from a large sphere in the same way. Near the mean free path their transfer factors differ, and size matters again. For water at 283.15 K and 1 atm, $1+H$ is 2.36, which would give a lifetime of 5.6 s. The formula treats the vapor needed as a straight line in temperature. The full balance divides the gap by 2.33 and gives the 5.5 s. At 273.15 K $1+H$ is 1.74 and at 293.15 K it is 3.38, since $C^\circ$ rises steeply with temperature.

<a id="theory-4.4.2-p5"></a>
The haze compound needs only micrograms of vapor where water needs grams. For $C^\circ$ take the 5 µg/m³ that §4.3 calls $C^*$, and assume a latent heat of 100 kJ/mol. Then $H$ is about $6\times10^{-8}$, and the drop is about $1.5\times10^{-7}$ K colder than the air. A 200 nm drop is too small for the formula to be exact, but $H$ is so tiny that we can forget heat for the haze [[4]](#tb "Topping & Bane, eds. (2022) · p. 48 · Drops the heat term for vapors other than water."). For the calculation in Particula, see [how the latent heat correction changes the isothermal rate](../dynamics/condensation-equations.md#condensation-with-latent-heat).

### Do growing drops show this heat?

<a id="theory-4.4.2-p6"></a>
The evidence favors it. In an expansion chamber, water condensed on 9 nm silver particles at 268 K, in vapor that started 37.5% above saturation [[7]](#shiraiwa "Shiraiwa et al. (2012) · p. 2780 and Fig. 2 · Conditions and measured radius, replotted from Winkler et al. (2006). The fall in supersaturation is modeled."). We calculated the growth with heat and the other effects [listed with the source](#shiraiwa), and fitted no rate. With $\alpha=1$ our radii differ by 3 to 4% (root mean square) from the measured ones, which we read from the graph up to 0.08 s. After 0.1 s the calculated radius is 1.7 µm. With the same $\alpha$ but without the released heat it would be 2.1 to 2.2 µm, which is too large. A smaller $\alpha$ would also slow the growth, so this curve alone does not prove that heat is the cause.

<a id="theory-4.4.2-p7"></a>
The same data say less about $\alpha$. A value of 0.1 fails, since the radius would be only 1.1 µm. But an analysis of such experiments concludes that $\alpha$ for water exceeds 0.5, not that it is exactly 1 [[8]](#miles "Miles et al. (2012) · §IV.a and conclusions · With experimental uncertainty, expansion-chamber growth supports an accommodation coefficient above 0.5.").

<a id="theory-4.4.2-p8"></a>
The chamber held 4,381 drops in each cubic centimeter, enough to use up part of the vapor. What happens when many drops share their air?

<details class="theory-proof">
<summary>Show full derivation · A drop that cools until the heat balances</summary>

<a id="theory-4.4.2-p9"></a>
Let the drop be at $T_\text{s}$ (s for surface). Take a drop of pure liquid much larger than the mean free path, so $\beta=1$ for vapor and for heat. Heat flows in by the same law as vapor flows out, with $k_\text{a}$ in place of $\kappa_\text{g}$. In a steady state it supplies the latent heat, and $2\pi D$ cancels.

<a id="theory-4.4.2-eq2" tabindex="-1"></a>
[Equation 4.4.2.2](#theory-4.4.2-eq2) · Heat in equals heat used

$$
k_\text{a}(T-T_\text{s})=L\,\kappa_\text{g}\,(C_\text{eq}-C_\text{g}) .
$$

<a id="theory-4.4.2-p10"></a>
For a small temperature difference, the Clausius–Clapeyron relation and the ideal gas law give the vapor needed. The $-1$ appears because $C_\text{eq}$ is a concentration and not a pressure.

<a id="theory-4.4.2-eq3" tabindex="-1"></a>
[Equation 4.4.2.3](#theory-4.4.2-eq3) · A colder surface needs less

$$
C_\text{eq}\approx C^\circ\left[1-\left(\frac{LW}{RT}-1\right)\frac{T-T_\text{s}}{T}\right] .
$$

<a id="theory-4.4.2-p11"></a>
Insert $T-T_\text{s}$ from the first equation, subtract $C_\text{g}$ and solve for the gap. The last line is [Equation 4.4.2.1](#theory-4.4.2-eq1).

<a id="theory-4.4.2-eq4" tabindex="-1"></a>
[Equation 4.4.2.4](#theory-4.4.2-eq4) · The smaller gap

$$
\begin{aligned}
C_\text{eq}-C_\text{g}&=C^\circ-C_\text{g}-H\,(C_\text{eq}-C_\text{g}), \\[4pt]
C_\text{eq}-C_\text{g}&=\frac{C^\circ-C_\text{g}}{1+H} .
\end{aligned}
$$

<a id="theory-4.4.2-p12"></a>
At 283.15 K we use $L=2.476\times10^6$ J kg⁻¹, $k_\text{a}=0.0245$ W m⁻¹ K⁻¹ and $C^\circ=9.40$ g/m³ [[3]](#lohmann "Lohmann & Mahrt (2026) · p. 95, Eq. 3.79, p. 96, Eq. 3.80, and p. 248, Eqs. 8.25 and 8.28 · Latent heat, saturation vapor pressure, conductivity and diffusivity."). Without the straight-line step, the gap at 90% humidity is divided by 2.33 instead of 2.36. The approximation gets worse in drier air and gives a rate 14% too low in air with no vapor. With transfer factors for vapor and heat at $\alpha=1$, the drop would last 0.1 to 0.2 s longer, depending on the formula used. These figures leave out dissolved salt and curvature. With salt inside, the drop would stop shrinking at a small size instead of vanishing.

</details>

<a id="theory-4.4.3"></a>
## 4.4.3 Growth in a finite vapor reservoir

<a id="theory-4.4.3-p1"></a>
Return to the haze, now with all its drops. Let $N$ be the number of drops per volume of air. Section 4.3 gave no size, so we make every drop 200 nm in diameter just after mixing. The 2.50 µg/m³ of liquid is then 597 drops in each cubic centimeter. No vapor enters or leaves this parcel of air, and we assume that it is stirred at once. Does sharing the air make each drop lose mass faster or slower?

<a id="theory-4.4.3-p2"></a>
As in §4.3, let $C_\text{p}$ be the condensed compound, $B$ the seed that never evaporates, here 1.00 µg/m³, and $M=B+C_\text{p}$ the liquid. The $C_\text{eq}$ of [Equation 4.4.1.1](#theory-4.4.1-eq1) is now $C^*C_\text{p}/M$, where $C^*$ is 5 µg/m³, the value we took for $C^\circ$ above. It stays constant only because this liquid is ideal and its molar masses are equal. Otherwise recalculate it as the drops shrink, and do not use the closing time below. Whatever leaves the drops stays in the air, so $C_\text{g}=C-C_\text{p}$, where the total $C$ stays at 3.00 µg/m³. Then [[4]](#tb "Topping & Bane, eds. (2022) · pp. 48–49, Eqs. 2.44–2.45, and p. 51, Eq. 2.49 · Gas and particles exchanging one vapor, with the surface value set by the composition.")

<a id="theory-4.4.3-eq1"></a>
[Equation 4.4.3.1](#theory-4.4.3-eq1)

$$
\frac{dC_\text{p}}{dt}=-NK\left(\frac{C^*C_\text{p}}{M}-C_\text{g}\right) .
$$

<a id="theory-4.4.3-p3"></a>
Sharing slows each drop. At the start the rate is the same as for a drop alone. Then vapor from the other drops fills the air and narrows the gap, so at the same remaining mass each drop loses more slowly. The air rises from 1.50 to 2.21 µg/m³ while the need falls from 3.00 to 2.21. The gap closes from both sides.

### What sets when, and what sets where?

<a id="theory-4.4.3-p4"></a>
Now suppose that fresh air kept the vapor at 1.50, still with $\alpha=1$. Would the condensed compound reach 0.80 µg/m³ sooner or later than in the closed parcel? Would it stop there?

| Vapor in the air, µg/m³ | Reaches 0.80 | Ends at | 95% of the way to its end |
| --- | ---: | ---: | ---: |
| Closed, 1.50 rising to 2.21 | 1,008 s | 0.79 | 688 s |
| Held at 1.50 | 340 s | 0.43 | 886 s |

<a id="theory-4.4.3-p5"></a>
In held air the compound reaches 0.80 in a third of the time, because no vapor builds up. Then it keeps going to 0.43, where the liquid is mostly seed and needs only 1.50. The closed parcel comes close to its own end sooner, but that end is nearer.

<a id="theory-4.4.3-fig1"></a>
<img src="../../images/condensation-kinetics/plot.svg" width="415" alt="Line plot of condensed compound, in micrograms per cubic meter of air, against time after mixing on a logarithmic axis from 10 seconds to 1 day. All four curves start at 1.50 and only fall. Three curves are for a closed parcel, with α of 1 (solid), 0.1 (dashed) and 0.01 (dotted). They have nearly the same shape, each shifted later than the one before, and all approach the same end value, 0.79. They complete 95% of that loss after about 11 minutes, 77 minutes and 12 hours. The fourth curve, dash-dotted, is for vapor held at 1.5 with α of 1. It starts along the solid curve, then falls below it and ends at 0.43. One arrow notes that a smaller α means later with the same end. Another notes that other air means another end.">

[**Figure 4.4.3.1.**](#theory-4.4.3-fig1) Compound left in the drops after mixing. In the closed parcel, making $\alpha$ ten or a hundred times smaller delays the loss but does not move its end, 0.79 µg/m³. Holding the vapor at 1.5 µg/m³ moves the end to 0.43. The curves are calculated for equal drops, 200 nm in diameter at the start.

<a id="theory-4.4.3-p6"></a>
**The accommodation coefficient changes when, and the air changes where.** In [Equation 4.4.3.1](#theory-4.4.3-eq1) both $\alpha$ and $N$ sit in $NK$, which multiplies the gap. For the same masses of seed and compound, they cannot change where the gap is zero. That assumes no [curvature](vapor-pressure.md#theory-4.1.3), an $\alpha$ above zero and a balance to reach. If something keeps removing the vapor, $\alpha$ also affects how much is left at a given time.

<a id="theory-4.4.3-p7"></a>
Near the end the gap closes exponentially. The *closing time* $\tau$, in which it shrinks to 37% (1/e) of its value, follows from

<a id="theory-4.4.3-eq2"></a>
[Equation 4.4.3.2](#theory-4.4.3-eq2)

$$
\frac1\tau=NK\left(1+\frac{C^*B}{M^2}\right) .
$$

<a id="theory-4.4.3-p8"></a>
The 1 stands for the filling air and the second term for the falling need. At the end the second term is 1.56, so dilution of the compound now does more than the filling air. There $1/(NK)$ is 583 s, for drops that have shrunk to 179 nm, and $\tau$ is 228 s. The script follows the whole loss with Particula’s functions for $\bar c$, $\mathrm{Kn}$, $\beta$ and $K$.

```python
import numpy as np
import particula as par
from scipy.integrate import solve_ivp

temperature, molar_mass, density = 298.15, 0.200, 1000.0  # K, kg/mol, kg/m³
vapor_diffusivity = 5e-6  # m²/s, assumed
seed, total, saturation = 1.0e-9, 3.0e-9, 5.0e-9  # kg per m³ of air
condensed_start = 1.5e-9  # kg/m³, just after mixing
start_diameter = 200e-9  # m
number = (seed + condensed_start) / (density * np.pi / 6 * start_diameter**3)

# The path that belongs with this transfer factor, not the path of air.
mean_speed = par.particles.get_mean_thermal_speed(
    molar_mass / 6.02214076e23, temperature
)
mean_free_path = 3 * vapor_diffusivity / mean_speed


def condensed_rate(time, condensed, accommodation):
    """Return the change of condensed mass, kg/m³ per second."""
    liquid = seed + condensed
    radius = np.cbrt(3 * liquid / (4 * np.pi * density * number))
    knudsen = par.particles.get_knudsen_number(mean_free_path, radius)
    factor = par.particles.get_vapor_transition_correction(
        knudsen, accommodation
    )
    transport = par.dynamics.get_first_order_mass_transport_k(
        radius, factor, vapor_diffusivity
    )  # K, m³/s per drop
    vapor = total - condensed  # closed parcel
    return number * transport * (vapor - saturation * condensed / liquid)


times = np.geomspace(1, 1e6, 100001)  # s
for accommodation in (1.0, 0.1, 0.01):
    condensed = solve_ivp(
        condensed_rate,
        (0, times[-1]),
        [condensed_start],
        t_eval=times,
        args=(accommodation,),
        method="LSODA",
        rtol=1e-9,
        atol=1e-18,
    ).y[0]
    end = condensed[-1]
    left = (condensed - end) / (condensed_start - end)
    minutes = times[np.argmax(left < 0.05)] / 60
    print(
        f"alpha {accommodation}: compound {end * 1e9:.2f} µg/m³, "
        f"95% of the loss in {minutes:.0f} min"
    )
```

```text
alpha 1.0: compound 0.79 µg/m³, 95% of the loss in 11 min
alpha 0.1: compound 0.79 µg/m³, 95% of the loss in 77 min
alpha 0.01: compound 0.79 µg/m³, 95% of the loss in 729 min
```

<a id="theory-4.4.3-p9"></a>
The liquid is this compound plus 1.00 µg/m³ of seed. Three changes answer other questions.

- **When does the compound reach 0.80 µg/m³?** Add `print(times[np.argmax(condensed <= 0.8e-9)])` just above `end = condensed[-1]`, with the same indentation. The first result is 1,008 s, for the closed parcel.
- **What if the air is held at 1.50 µg/m³?** Keep that line and replace `total - condensed` by `1.5e-9`. The first result is now 340 s.
- **When is 63% of the loss done?** Start again from the original script and replace `0.05` by `np.exp(-1)`. The printed label still says 95%, so change it too.

<a id="theory-4.4.3-p10"></a>
The script and Particula’s default [condensation strategies](../dynamics/condensation-equations.md) both use the haze vapor’s 84 nm diffusion path. Earlier versions used a 25 nm path from air viscosity. That gave an initial evaporation rate about 1.5 times as large at $\alpha=1$ and 2.8 times as large at $\alpha=0.1$ ([issue 2208](https://github.com/uncscode/particula/issues/2208)). The equilibrium stays the same.

<a id="theory-4.4.3-p11"></a>
We left out curvature, which would raise the vapor needed by a drop 200 nm in diameter by about 5%, for an assumed surface tension of 0.03 N/m. (The sizes in [§I.4.1](vapor-pressure.md#theory-4.1-p1) are radii.) The haze would then end with 1.75 µg/m³ of liquid instead of 1.79. Real air is also not stirred at once. Mixing sets the time only if it is slow compared with the drops, which finish 63% of their loss in about 4 minutes at $\alpha=1$ and 4 hours at 0.01.

<a id="theory-4.4.3-p12"></a>
The need $C^*C_\text{p}/M$ hides one more assumption, that the skin of the drop has the same composition as the middle. Does it?

<details class="theory-proof">
<summary>Show full derivation · How the gap closes near balance</summary>

<a id="theory-4.4.3-p13"></a>
Move $C_\text{p}$ a little away from its value at balance, and ask how the gap responds. The need depends on $C_\text{p}$ directly and through $M=B+C_\text{p}$, and the vapor is $C-C_\text{p}$.

<a id="theory-4.4.3-eq3" tabindex="-1"></a>
[Equation 4.4.3.3](#theory-4.4.3-eq3) · Change of each side of the gap

$$
\begin{aligned}
\frac{d}{dC_\text{p}}\left(\frac{C^*C_\text{p}}{B+C_\text{p}}\right)&=\frac{C^*B}{M^2}, \\[4pt]
\frac{dC_\text{g}}{dC_\text{p}}&=-1 .
\end{aligned}
$$

<a id="theory-4.4.3-p14"></a>
So a small departure changes the gap by $1+C^*B/M^2$ times itself. The gap is zero at balance, which means that small changes in $K$ do not matter there. The departure then decays at the rate in [Equation 4.4.3.2](#theory-4.4.3-eq2). With $C^*=5$, $B=1$ and $M=1.791$ µg/m³ the second term is 1.56. If the vapor is held fixed, the 1 disappears. With far more liquid than $C^*$, the second term does.

<a id="theory-4.4.3-p15"></a>
Setting the gap to zero gives $C_\text{p}^2+3C_\text{p}-3=0$, so $C_\text{p}=0.791$, the [balance of §4.3](organic-partitioning.md#theory-4.3.2-p11). Neither $N$ nor $K$ appears in it. At $\alpha=1$ the haze completes 63% of its loss in 231 s and 95% in 688 s. At $\alpha=0.1$ these take 1,525 and 4,604 s.

</details>

<a id="theory-4.4.4"></a>
## 4.4.4 Internal mixing times and diffusion-limited uptake

<a id="theory-4.4.4-p1"></a>
If molecules move slowly inside the drop, the skin loses its compound first. A poor skin needs less vapor, so the gap shrinks while the middle is still rich. Let $\kappa_\text{in}$ be the compound’s diffusivity inside the liquid. Suppose that the drop keeps its size, $\kappa_\text{in}$ is constant and the skin is held at a new composition. The rest of the drop then follows with the *mixing time* [[1]](#sp "Seinfeld & Pandis (2016) · p. 511, Eq. 12.75 · Characteristic time of diffusion inside a sphere, written with radius.") [[9]](#evoy "Evoy et al. (2019) · p. 10080, Eq. 4 · Mixing time of a sphere, written with diameter.")

<a id="theory-4.4.4-eq1"></a>
[Equation 4.4.4.1](#theory-4.4.4-eq1)

$$
\tau_\text{in}=\frac{D^2}{4\pi^2\kappa_\text{in}} .
$$

<a id="theory-4.4.4-p2"></a>
This is not the time to finish. After one mixing time, 70% of the difference in composition is still left at the center, and 23% on average over the drop. Once the parts that fade faster are gone, what is left falls to 37% in each further $\tau_\text{in}$.

<a id="theory-4.4.4-p3"></a>
How much does this delay the haze? Well mixed, with $\alpha=1$, it completes 63% of its loss in 231 s, about one closing time, and 95% in 688 s, about three. Particula treats each particle as well mixed, so we calculated the effect of the interior separately.

| $\kappa_\text{in}$, m² s⁻¹ | Mixing time | 63% of the loss |
| --- | ---: | ---: |
| $10^{-15}$ | 1 s | 231 s |
| $4.4\times10^{-18}$ | 230 s | 290 s |
| $10^{-18}$ | 1,010 s | 451 s |
| $10^{-19}$ | 10,100 s | 2,170 s |

<a id="theory-4.4.4-p4"></a>
There is no sharp switch. When the two times are equal, the haze is only 25% slower. The total can be shorter than the mixing time because the skin starts to lose its compound at once.

### Must a stiff drop mix slowly?

<a id="theory-4.4.4-p5"></a>
Diffusion inside particles is hard to measure, so many studies estimate it from the viscosity $\eta$. The Stokes–Einstein relation says that $\kappa_\text{in}$ falls as $1/\eta$. A fit to large organic molecules found that it falls more gently, as $1/\eta^{0.93}$ [[9]](#evoy "Evoy et al. (2019) · p. 10074, Eq. 1, and p. 10079, Eq. 3 and Fig. 4 · Stokes–Einstein and fractional relations, tested up to about 4 × 10⁶ Pa s."). Take a 200 nm drop at $3\times10^5$ Pa s, inside the range of that study. The first rule gives a mixing time of 529 s and the second 135 s. Our haze would then need about 355 s or 267 s for 63% of its loss, against 231 s if well mixed. One viscosity allows a clear delay or a slight one.

<a id="theory-4.4.4-p6"></a>
For small molecules the rule can fail far worse. In water-soluble material made from α-pinene and dried to a [water activity](vapor-pressure.md#theory-4.1.2) below about 0.3, water diffused at least $10^8$ times faster than Stokes–Einstein predicts [[10]](#price "Price et al. (2015) · Fig. 2 and its discussion · Water diffusion measured at 280 K in water-soluble α-pinene material, against predictions from room-temperature viscosities of chamber-made material."). So a stiff drop can mix water quickly and still mix a large organic compound slowly, because such molecules stay much closer to the rule [[9]](#evoy "Evoy et al. (2019) · p. 10078 and Fig. 3 · Large molecules stay much closer to Stokes–Einstein than water does.").

### What has been measured inside?

<a id="theory-4.4.4-p7"></a>
Size offers a test, because a larger particle takes longer to mix. In one chamber study, small and large particles took up vapor from the same air at 32% humidity. A model could match both sizes only if mixing in the large ones, 385 nm in diameter at the start and made from α-pinene, was slow, with $\kappa_\text{in}$ near $2.5\times10^{-19}$ m² s⁻¹ [[11]](#zaveri "Zaveri et al. (2020) · Accepted manuscript, Table 1 and Fig. 4 · Effective diffusivity fitted in aged α-pinene particles in experiment 1, with accommodation prescribed."). In our 200 nm haze at $\alpha=1$, that value would give a mixing time of over an hour and delay 63% of the loss to about 1,030 s.

<a id="theory-4.4.4-p8"></a>
That value is a fit. The authors matched the total condensed volume with $\alpha$ set to 0.1, which they think is nearer the truth than 1 in their experiments [[11]](#zaveri "Zaveri et al. (2020) · Accepted manuscript, pp. 16 and 18–19 · Accommodation set to 0.1, a test with 1, and the match of total condensed volume."). We found no measured closed case that determines surface uptake, internal mixing and vapor loss independently.

<a id="theory-4.4.4-p9"></a>
Now return to the puzzle that closed §4.3. Particles made from α-pinene took about a day to lose three quarters of their volume, although charcoal kept removing the vapor [[12]](#vaden "Vaden et al. (2011) · “Evaporation Kinetics of Pure Laboratory SOA” and Fig. 3 · Evaporation at two sizes in vapor stripped by charcoal."). The curves for particles of 160 and 251 nm in diameter nearly coincide. Should they? Suppose that one step alone sets the time to lose a given fraction, in uniform spheres with the same properties and the same vapor. From the smaller size to the larger, that time should grow about 2.5 times for interior mixing and 1.6 times for the surface alone. For the air path and surface together it should grow 1.9 times (at $\alpha=1$, with our haze’s mean free path).

<a id="theory-4.4.4-p10"></a>
So the curves argue against any one of our steps as a simple explanation. They do not exclude it, because properties that differ with size, vapor removal shared by both sizes, a crust or slow chemical reactions could change the comparison. Nor does the experiment measure $\kappa_\text{in}$ or $\alpha$. **Slow evaporation alone does not tell you which step is slow.**

<details class="theory-proof">
<summary>Show full derivation · The slowest pattern inside a sphere</summary>

<a id="theory-4.4.4-p11"></a>
Keep the size and $\kappa_\text{in}$ constant and hold the skin at its final composition. Let $y$ be the departure from that composition at distance $r$ from the center, multiplied by $r$. With this product, diffusion in a sphere looks like diffusion along a line, and $y$ is zero at the center and at the skin.

<a id="theory-4.4.4-eq2" tabindex="-1"></a>
[Equation 4.4.4.2](#theory-4.4.4-eq2) · Slowest pattern and its decay

$$
\begin{aligned}
\frac{\partial y}{\partial t}&=\kappa_\text{in}\frac{\partial^2y}{\partial r^2}, \\[4pt]
y&\propto\sin\!\left(\frac{2\pi r}{D}\right)e^{-t/\tau_\text{in}}, \\[4pt]
\frac1{\tau_\text{in}}&=\kappa_\text{in}\left(\frac{2\pi}{D}\right)^2 .
\end{aligned}
$$

<a id="theory-4.4.4-p12"></a>
Insert the second line into the first to get the third, which is [Equation 4.4.4.1](#theory-4.4.4-eq1). The next pattern has two half-waves between center and skin and fades four times faster, so in time only the slowest one survives. The shares left after one mixing time, 70% and 23%, come from adding all the patterns for a drop that starts uniform.

<a id="theory-4.4.4-p13"></a>
For the table and for the other times with a slow interior, the skin is not held. We matched the flow out of the skin to the flow through the air, tracked the vapor in the closed parcel and let the drop shrink. The seed cannot leave, seed and compound have the same density, and $\kappa_\text{in}$ is constant. We solved this case numerically with 80 shells.

<a id="theory-4.4.4-p14"></a>
For the viscosity estimates we used 298.15 K and a molecular radius of 0.38 nm, the value in the fit’s source. Then $\kappa_\text{in}$ at $3\times10^5$ Pa s is $1.9\times10^{-18}$ m² s⁻¹ by Stokes–Einstein and $7.5\times10^{-18}$ by the fractional relation [[9]](#evoy "Evoy et al. (2019) · p. 10079, Eq. 3, and p. 10080 · Exponent 0.93 with a reference viscosity of 10⁻³ Pa s, and the molecular radius of 0.38 nm."). These rounded values give the 355 and 267 s. The haze’s own viscosity is unknown.

</details>

### Double the diameter

<a id="theory-4.4.4-p15"></a>
Put the same 2.50 µg/m³ of liquid into drops of 400 nm, still with $\alpha=1$. Which grows more, the mixing time or the time for 95% of the loss in a well-mixed drop? Decide first. Then change `start_diameter` to `400e-9` in the script.

<a id="theory-4.4.4-p16"></a>
The mixing time grows more, exactly 4 times, since it follows $D^2$. The script gives 34 min, about 3 times as long as before. There are now 75 drops per cubic centimeter, an eighth as many, and each passes vapor more easily but not eight times more easily. Restore `200e-9` before you try anything else.

### Back to the two drops

<a id="theory-4.4.4-p17"></a>
Why does the large drop finish first? It has a million times more liquid to lose. But its gap starts 630,000 times larger, the drop is 100 times wider and its vapor diffuses 4.5 times faster. Cooling cuts the water drop’s gap by more than half, while the haze drop loses mass at only 54% of its diffusion rate. With both effects included, the water drop initially loses over 200 million times as much mass per second as the haze drop. It has only a million times more liquid. So for its mass, it starts out losing liquid over 200 times faster. The air is held at 90% and never fills, so the drop vanishes in 5.5 s.

<a id="theory-4.4.4-p18"></a>
The haze drop hardly cools. But its gap is tiny, its surface adds more resistance than the air, and the gap closes from both sides as the parcel fills and the compound is diluted. It is 95% of the way after 11 minutes, if $\alpha=1$ and its interior mixes well.

> Subtract the vapor the air holds from the vapor the surface needs. Multiply by $K$ to get the mass that one drop loses per second. If the result is negative, the drop grows. Then ask what shrinks the gap. For a loss it can be heat, a parcel that fills, a liquid that is diluted or a skin that runs short. In a closed parcel, accommodation, the number of drops and mixing inside them affect only how soon balance comes. The air and the liquid decide where it lies. This assumes fixed masses, no curvature and some exchange.

<a id="theory-4.4.4-p19"></a>
Every calculation here began with a drop. To follow one as it takes up water in rising air, compare its diameter here with the [dry and wet radii in §II.1.1](../clouds/kohler-activation.md#theory-6.1.1-p3). Vapor needs a surface to condense on, and we have simply supplied one. What makes a new drop in air that has none? [Section 5.1](../dynamics/nucleation-survival.md#theory-5.1) takes up that question.

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="sp"></a>
[1] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. Wiley. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). Chapter 12, pp. 494–502, Eqs. 12.9–12.12, 12.15, 12.25, 12.34 and 12.43 and Table 12.1, p. 511, Eq. 12.75, and p. 725, Eq. 17.53. Return to [the flow to one drop](#theory-4.4.1-p2), [the shrinking square](#theory-4.4.1-p4), [accommodation](#theory-4.4.1-p8), [the transfer factor](#theory-4.4.1-p10), [its limits](#theory-4.4.1-p18), [heat](#theory-4.4.2-p3) or [the mixing time](#theory-4.4.4-p1).

<a id="wh"></a>
[2] John M. Wallace and Peter V. Hobbs (2006). *Atmospheric Science: An Introductory Survey*, 2nd ed. Academic Press. [ISBN 9780127329512](https://books.google.com/books?vid=ISBN9780127329512). Pp. 221–222, Eq. 6.21 and note 18. Return to [radius and diameter](#theory-4.4.1-p4).

<a id="lohmann"></a>
[3] Ulrike Lohmann and Fabian Mahrt (2026). *An Introduction to Clouds*, 2nd ed. Cambridge University Press. [doi:10.1017/9781009485654](https://doi.org/10.1017/9781009485654). Pp. 95–96, Eqs. 3.79–3.80, and pp. 247–249, Eqs. 8.23–8.29. Return to [the diffusivity of water vapor](#theory-4.4.1-p5), [heat](#theory-4.4.2-p3) or [the properties](#theory-4.4.2-p12).

<a id="tb"></a>
[4] David Topping and Michael Bane, eds. (2022). *Introduction to Aerosol Modelling: From Theory to Code*. Wiley. [ISBN 9781119625650](https://books.google.com/books?vid=ISBN9781119625650). Chapter 2, pp. 44–45, Eqs. 2.18–2.22, pp. 48–49, Eqs. 2.44–2.45, and p. 51, Eq. 2.49. Return to [the diffusivity](#theory-4.4.1-p5), [accommodation](#theory-4.4.1-p8), [the transfer factor](#theory-4.4.1-p10), [gases other than water](#theory-4.4.2-p5) or [the shared vapor](#theory-4.4.3-p2).

<a id="davies"></a>
[5] James F. Davies, Rachael E. H. Miles, Allen E. Haddrell and Jonathan P. Reid (2013). “Influence of organic films on the evaporation and condensation of water in aerosol.” *Proceedings of the National Academy of Sciences* 110, 8807–8812. [doi:10.1073/pnas.1305277110](https://doi.org/10.1073/pnas.1305277110). Evaporation results and Table 1, read in the [open copy](https://pmc.ncbi.nlm.nih.gov/articles/PMC3670400/) as text, without the figures. [Return to the coated drop](#theory-4.4.1-p13).

<a id="liu"></a>
[6] Xiaoxi Liu, Douglas A. Day, Jordan E. Krechmer, Wyatt Brown, Zhe Peng, Paul J. Ziemann and Jose L. Jimenez (2019). “Direct measurements of semi-volatile organic compound dynamics show near-unity mass accommodation coefficients for diverse aerosols.” *Communications Chemistry* 2, 98. [doi:10.1038/s42004-019-0200-x](https://doi.org/10.1038/s42004-019-0200-x). Pp. 1, 3 and 6. The text we read does not say whether ±0.33 is spread or error. [Return to organic vapors](#theory-4.4.1-p14).

<a id="shiraiwa"></a>
[7] M. Shiraiwa, C. Pfrang, T. Koop and U. Pöschl (2012). “Kinetic multi-layer model of gas-particle interactions in aerosols and clouds (KM-GAP): linking condensation, evaporation and chemical reactions of organics, oxidants and water.” *Atmospheric Chemistry and Physics* 12, 2777–2794. [doi:10.5194/acp-12-2777-2012](https://doi.org/10.5194/acp-12-2777-2012). P. 2780 and Fig. 2. It replots measurements by Winkler et al. (2006), which we have not read. The comparison is ours, from points read by eye. Our calculation starts from wet drops of 20 nm in radius at 737 Torr. It allows for the transfer factors of vapor and heat (the latter with an accommodation coefficient of 1), curvature, vapor used up and warming air. [Return to the growing drops](#theory-4.4.2-p6).

<a id="miles"></a>
[8] Rachael E. H. Miles, Jonathan P. Reid and Ilona Riipinen (2012). “Comparison of approaches for measuring the mass accommodation coefficient for the condensation of water and sensitivities to uncertainties in thermophysical properties.” *Journal of Physical Chemistry A* 116, 10810–10825. [doi:10.1021/jp3083858](https://doi.org/10.1021/jp3083858). §IV.a and conclusions, read in the [open copy](https://pmc.ncbi.nlm.nih.gov/articles/PMC3600786/) as text, without the figures. [Return to the growing drops](#theory-4.4.2-p7).

<a id="evoy"></a>
[9] Erin Evoy, Adrian M. Maclean, Grazia Rovelli, Ying Li, Alexandra P. Tsimpidi, Vlassis A. Karydis, Saeid Kamal, Jos Lelieveld, Manabu Shiraiwa, Jonathan P. Reid and Allan K. Bertram (2019). “Predictions of diffusion rates of large organic molecules in secondary organic aerosols using the Stokes–Einstein and fractional Stokes–Einstein relations.” *Atmospheric Chemistry and Physics* 19, 10073–10085. [doi:10.5194/acp-19-10073-2019](https://doi.org/10.5194/acp-19-10073-2019). P. 10074, Eq. 1, p. 10078 and Fig. 3, p. 10079, Eq. 3 and Fig. 4, and p. 10080, Eq. 4. Return to [the mixing time](#theory-4.4.4-p1), [viscosity](#theory-4.4.4-p5), [large molecules](#theory-4.4.4-p6) or [the two estimates](#theory-4.4.4-p14).

<a id="price"></a>
[10] Hannah C. Price, Johan Mattsson, Yue Zhang, Allan K. Bertram, James F. Davies, James W. Grayson, Scot T. Martin, Daniel O’Sullivan, Jonathan P. Reid, Andrew M. J. Rickards and Benjamin J. Murray (2015). “Water diffusion in atmospherically relevant α-pinene secondary organic material.” *Chemical Science* 6, 4876–4883. [doi:10.1039/c5sc00685f](https://doi.org/10.1039/c5sc00685f). Fig. 2 and its discussion, read in the [open copy](https://pmc.ncbi.nlm.nih.gov/articles/PMC5502394/) without page numbers. [Return to water](#theory-4.4.4-p6).

<a id="zaveri"></a>
[11] Rahul A. Zaveri, John E. Shilling, Alla Zelenyuk, Maria A. Zawadowicz, Kaitlyn Suski, Swarup China, David M. Bell, Daniel Veghte and Alexander Laskin (2020). “Particle-phase diffusion modulates partitioning of semivolatile organic compounds to aged secondary organic aerosol.” *Environmental Science & Technology* 54, 2595–2605. [doi:10.1021/acs.est.9b05514](https://doi.org/10.1021/acs.est.9b05514). Read in the [accepted manuscript](https://www.osti.gov/pages/servlets/purl/1599607), pp. 16 and 18–19, p. 21, Table 1, and p. 25, Fig. 4. Return to [the two sizes](#theory-4.4.4-p7) or [what was assumed](#theory-4.4.4-p8).

<a id="vaden"></a>
[12] Timothy D. Vaden, Dan Imre, Josef Beránek, Manish Shrivastava and Alla Zelenyuk (2011). “Evaporation kinetics and phase of laboratory and ambient secondary organic aerosol.” *Proceedings of the National Academy of Sciences* 108, 2190–2195. [doi:10.1073/pnas.1013391108](https://doi.org/10.1073/pnas.1013391108). “Evaporation Kinetics of Pure Laboratory SOA” and Fig. 3, read in the [open copy](https://pmc.ncbi.nlm.nih.gov/articles/PMC3038757/). The expected ratios are our calculation. [Return to the slow evaporation](#theory-4.4.4-p9).

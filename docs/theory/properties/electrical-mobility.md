---
theorySection: true
theorySymbols:
  D: diameter@theory-3.6.1-p1
  z: local-charge-number@theory-3.6.1-p1
  f: local-charge-state-fraction@theory-3.6.1-p2
  N: local-ion-concentration@theory-3.6.1-p5
  K: local-attachment-coefficient@theory-3.6.1-p5
  J: local-net-upward-step-rate@theory-3.6.1-p6
  t: local-elapsed-time@theory-3.6.2-p2
  E: local-electric-field@theory-3.6.3-p2
  ε: local-vacuum-permittivity@theory-3.6.2-p2
  π: local-circle-constant@theory-3.6.2-p2
  Z: local-electrical-mobility@theory-3.6.3-p2
  y: local-saturation-share@theory-3.6.2-p5
  θ: local-polar-angle@theory-3.6.2-p4
  β: local-repulsion-per-charge@theory-3.6.2-p7
  R: local-ion-arrival-rate@theory-3.6.2-p7
  c: local-mean-ion-speed@theory-3.6.2-p7
  k: local-boltzmann-constant@theory-3.6.2-p7
  T: local-temperature@theory-3.6.2-p7
  B: local-mechanical-mobility@theory-3.6.3-p1
  C: local-slip-correction@theory-3.6.3-p1
  μ: local-air-viscosity@theory-3.6.3-p1
  λ: local-mean-free-path@theory-3.6.3-p1
  v: local-particle-drift@theory-3.6.3-p2
  m: local-particle-mass@theory-3.6.3-p3
  τ: local-response-time@theory-3.6.3-p3
  κ: local-particle-diffusivity@theory-3.6.3-p15
description: Find two spheres of different size that drift at the same speed in one electric field, see how ions give particles whole charges, and learn why neither a mean charge nor a shared drift identifies a particle.
---

# 3.6 Particle charge and electrical mobility

<a id="theory-3.6"></a>
<a id="theory-3.6-fig1"></a>
![Two isolated spheres drift right in the same horizontal electric field. A 100 nm sphere with one positive charge and a 152 nm sphere with two start on one vertical line and reach a second line together, so both move the same mean distance.](../../images/electrical-mobility/toc.svg)

<a id="theory-3.6-p1"></a>
When can two particles of different size drift at the same speed in one electric field? Give a dry sphere 100 nm across one positive elementary charge. In still air and a horizontal field of 10 kV m⁻¹, its mean drift is 271.31 µm s⁻¹. A larger sphere meets more drag, but a second charge doubles the electric force. You might guess that twice the charge carries twice the diameter. A 200 nm sphere with two charges falls 35% short. The sphere that keeps pace is 151.74 nm across. The drawing shows both diameters to scale and the mean travel distance schematically. Random motion spreads the smaller spheres farther, yet both groups share one mean drift. That drift cannot tell us the size until we also know the charge.

## Knowledge graph

<a id="theory-3.6-fig2"></a>
![Ion attachment leaves a mix of charge states at each size. Charge sets electric force, while size sets mechanical mobility and shifts the odds of each charge. In one pair picked from those mixes, a 100 nm sphere with charge +1 and a 151.7 nm sphere with charge +2 drift equally because twice the force meets half the mechanical mobility. The larger sphere’s Brownian spread is 0.71 times as wide because rms width scales as the square root of mechanical mobility.](../../images/electrical-mobility/graph.svg)

<a id="theory-3.6-p2"></a>
Start on the left with the ions. They attach one by one and leave a mix of whole-number charges at each size, including none. Size shifts the odds of each charge. The drawing follows one pair picked from those mixes. In the measuring field, charge sets the electric force. Now start on the right with size. Air drag turns size into [mechanical mobility](drag-inertia-settling.md#theory-3.3.1-p3), the drift speed per unit force. The larger sphere feels twice the force and has half the mechanical mobility, so the two sides meet at one steady drift. Mechanical mobility also sets the [random spread](brownian-motion.md#theory-3.5.1-eq1) of each group. We measure its width by the root-mean-square (rms) distance from the group’s mean position. At the same temperature and time, long after both spheres reach steady drift, that width follows the square root of mechanical mobility. Half the mobility leaves about 0.71 of the width. How does a particle get its charge in the first place?

<a id="theory-3.6.1"></a>
## 3.6.1 Charge states and ion attachment

<a id="theory-3.6.1-p1"></a>
Air near a radioactive source or an electrical discharge contains ions, small charged molecular clusters. When an ion touches an aerosol particle it usually stays and hands over its charge. We assume that each ion carries one elementary charge, $e=1.602176634\times10^{-19}$ C, so each attachment changes the particle’s charge by one step up or down. Early experiments on single particles found changes in small positive or negative whole numbers of $e$ [[1]](#fuks "Fuks (1958 translation) · §15, p. 76, Eq. 15.6 · Observed charge changes are small whole multiples of the elementary charge."). We keep $e$ positive and let the signed integer $z$ count the charges on a sphere of physical diameter $D$. A sphere with $z=0$ is neutral.

<a id="theory-3.6.1-p2"></a>
No single sphere can carry half a charge, yet the average over many can. Let $f_z$ be the fraction of particles, all of one size, that carry charge $z$. The fractions over every state add to one, and the mean charge number weights each state by its fraction.

<a id="theory-3.6.1-eq1"></a>
[Equation 3.6.1.1](#theory-3.6.1-eq1) · Charge states at one size

$$
\begin{aligned}
\sum_z f_z &= 1,\\
\langle z\rangle &= \sum_z z f_z .
\end{aligned}
$$

<a id="theory-3.6.1-p3"></a>
Now compare two invented samples of 100 nm spheres. In the first, every sphere has $z=+1$. In the second, half are neutral and half have $z=+2$. Both have a mean charge of +1. Remove the ions so that every charge stays fixed, then switch on the 10 kV m⁻¹ field. At one size all the spheres have the same mechanical mobility, so doubling the force doubles the steady drift. The first sample drifts at 271 µm s⁻¹. In the second, the neutral half has no electric drift and the other half drifts at 543 µm s⁻¹. Neither group has the sample’s mean drift. To predict where particles go, we need the fractions.

### When do the fractions settle down?

<a id="theory-3.6.1-p4"></a>
Put both signs of ion in the air and each particle can gain and lose charge. A positive particle attracts negative ions and repels positive ones, so high charges tend to be pulled back toward zero. Hold the ion concentrations constant and wait. The fractions stop changing even though single particles still switch state. This is the **bipolar steady state**.

<a id="theory-3.6.1-p5"></a>
How often does a neutral sphere gain a positive charge, and how often does a positive one return to neutral? Let $N_+$ and $N_-$ be the numbers of positive and negative ions per cubic metre. Let $K_+(z)$ and $K_-(z)$ be the [attachment coefficients](../dynamics/ion-particle-encounters.md#dimensional-collision-kernel), in m³ s⁻¹, for a particle that already has charge $z$. Multiply a coefficient by its ion concentration to get the [step rate](../dynamics/ion-particle-encounters.md#from-a-pair-coefficient-to-encounters-in-a-sample) of one such particle. The fraction $f_z$ says how many particles can take that step. At steady state, steps up from $z$ must balance steps down from $z+1$.

<a id="theory-3.6.1-eq2"></a>
[Equation 3.6.1.2](#theory-3.6.1-eq2) · Balance between neighboring states

$$
\begin{aligned}
N_+K_+(z)f_z &= N_-K_-(z+1)f_{z+1}.
\end{aligned}
$$

<details class="theory-proof">
<summary>Show full derivation · Why each pair of neighbors must balance</summary>

<a id="theory-3.6.1-p6"></a>
Hold the ion concentrations constant and let single steps of $+e$ and $-e$ be the only way to change state. Particles neither grow nor get lost. Write $J_z$ for the net rate of steps from $z$ to $z+1$ per particle in the sample, in s⁻¹. A state gains from the step below and loses to the step above as time $t$ passes.

<a id="theory-3.6.1-eq3" tabindex="-1"></a>
[Equation 3.6.1.3](#theory-3.6.1-eq3) · Change of one state

$$
\begin{aligned}
J_z &= N_+K_+(z)f_z\\
&\quad-N_-K_-(z+1)f_{z+1},\\
\frac{df_z}{dt} &= J_{z-1}-J_z .
\end{aligned}
$$

<a id="theory-3.6.1-p7"></a>
Picture the states as rungs of a ladder. Require that the net step rate is zero at both ends, so no particles leave through the extreme positive or negative charges. A small fraction at the end is not enough by itself, because a fast step could still carry particles away. Now add the last line over all states. Every other $J$ appears once with each sign, so the fractions keep their total of one. At steady state $df_z/dt=0$ and $J_{z-1}=J_z$ for every $z$. The net step rate is the same all along the ladder and zero at its ends, so it is zero everywhere. Setting $J_z=0$ gives [Equation 3.6.1.2](#theory-3.6.1-eq2).

<a id="theory-3.6.1-p8"></a>
As a check, make the two kinds of ion identical apart from sign, so $K_+(z)=K_-(-z)$, and also supply them in equal numbers, so $N_+=N_-$. Apply the balance outward from $z=0$ in both directions and $f_z=f_{-z}$. The mean charge is zero, but charged states are still occupied.

</details>

<a id="theory-3.6.1-p9"></a>
Balanced steps still allow more spheres to carry one sign than the other. Real positive and negative ions differ in mass and mobility, so they attach at different rates. Wiedensohler and coauthors give a widely used approximation formula for the resulting fractions, which we call the fit [[2]](#w12 "Wiedensohler et al. (2012) · App. A5, pp. 681–682, Table A7 · Fitted bipolar fractions for charges −2 to +2 and their size ranges."). We use its corrected coefficients, because two values in the original 1988 table were later revised [[2]](#w12 "Wiedensohler et al. (2012) · §3.2, p. 663 · Note on the two corrected coefficients."). Particula’s `get_bipolar_charge_probability` evaluates the same table. Unlike the drag functions later in this section, it takes diameter.

```python
import numpy as np
from particula import particles

particle_diameter = 100e-9  # m
charge_number = np.array([-2, -1, 0, 1, 2])
charge_fraction = particles.get_bipolar_charge_probability(
    particle_diameter, charge_number
)
print("fractions:", np.round(charge_fraction, 4))
print("sum:", round(float(charge_fraction.sum()), 4))
```

| Charge $z$ | −2 | −1 | 0 | +1 | +2 | Sum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fitted fraction at 100 nm | 0.0561 | 0.2793 | 0.4259 | 0.2138 | 0.0317 | 1.0068 |

<a id="theory-3.6.1-p10"></a>
A **neutralizer** exposes particles to ions of both signs to bring their charges toward this steady state. Despite the name, many particles leave it charged. At 100 nm the fit puts only 42.6% in the neutral state. The five values sum to slightly more than one because each has its own formula. Keep the raw values when checking the formulas. Rescaling them would hide the mismatch, and the excess tells us nothing about states beyond ±2. [Sampling a population](../../studies/literature/nacl-scavenging/index.md#what-charge-reached-the-chamber) calls for a separate choice about higher charges and normalization. Does a real neutralizer reach steady state?

### Did the particles meet enough ions?

<a id="theory-3.6.1-p11"></a>
De La Verpilliere and coauthors sent silver particles through a neutralizer with a weak radioactive krypton source. Every particle entered with $z=+1$ [[3]](#verpilliere "de La Verpilliere et al. (2015) · §2.2, p. 58, and Fig. 3a, p. 62 · Measured outlet fractions for silver particles that entered with one positive charge."). The table compares outlet fractions that we read from their graph at 12 nm with the steady-state fit. Size here means mobility diameter, the diameter of a sphere with the same mechanical mobility. The ± values are plotted 95% intervals from 12 repeated measurements. The interval at −1 is partly hidden by its marker, so we give none. At this size the fit covers only these three states. Its ±2 formulas start at 20 nm.

| Charge at 12 nm | Measured at the outlet | Steady-state fit |
| --- | ---: | ---: |
| −1 | 0.05 | 0.06 |
| 0 | 0.66 ± 0.03 | 0.89 |
| +1 | 0.29 ± 0.02 | 0.05 |

<a id="theory-3.6.1-p12"></a>
The +1 fraction at the outlet was nearly six times the prediction. The authors concluded that the particles had left before reaching steady state. A source with ten times the activity gave about 0.13, closer to the fit but still about 2.6 times as large [[3]](#verpilliere "de La Verpilliere et al. (2015) · §3.2, p. 61, and Fig. 3b, p. 62 · Outlet fractions with the stronger source."). Could the fit alone explain the gap? In the same weak device, particles that entered neutral at lower concentrations left with a +1 fraction about 21% below the fit [[3]](#verpilliere "de La Verpilliere et al. (2015) · Fig. 2c, p. 61 · Outlet fractions for initially neutral silver particles."). A single change to the fitted value cannot explain both results. Inlet charge and concentration varied together, so the comparison cannot isolate their effects.

<a id="theory-3.6.1-p13"></a>
What happens at 100 nm? Funato and coauthors passed dry polystyrene latex spheres through a nickel-63 neutralizer at 1.5 L/min. Their reference was the steady-state +1 fraction they calculated from Wiedensohler’s 1988 approximation. The paper does not list the coefficients, so we cannot assume their reference equals our 0.2138. The measured fraction was 1.3% above that reference when all spheres entered with one positive charge and 7.6% below it when another neutralizer had already conditioned them [[4]](#funato "Funato et al. (2025) · §3.3, pp. 255–256, and §4.3, p. 260, Fig. 12 and Eq. 2 · Measured +1 fractions relative to the reference and the neutral fraction by difference."). Both results lie within 8% of their reference. The authors show repeatability with error bars of twice the standard deviation. These offsets alone cannot establish an effect of inlet charge. The authors obtained the neutral fraction by subtraction, so it cannot independently check the sum. Both experiments supplied ions of both signs. What changes if only positive ions arrive?

<a id="theory-3.6.2"></a>
## 3.6.2 Field and diffusion charging

<a id="theory-3.6.2-p1"></a>
Two fields appear in this section. The one here can drive ions onto the particles. The 10 kV m⁻¹ measuring field of our opening question moves them later, once their charges are fixed. The formulas below estimate a mean charge, while each sphere’s drift depends on its own whole charge.

Start with neutral spheres and a constant supply of positive ions, each with charge $+e$. Air with ions of one sign is called unipolar. Each arrival makes the next one harder, because the particle repels ions like those it has collected. Two motions bring ions in. A strong field can drive them along its field lines into the particle, which is **field charging**. Their own thermal motion can also carry them in with no applied field, which is **diffusion charging**. For negative ions, reverse the charge sign and use the properties of those ions. Positive ions alone could never take the silver particles from +1 to −1. Those measurements cannot test these one-sign laws.

First let a steady field alone bring the ions. A conducting sphere gathers nearby field lines, and ions ride those lines to its surface. As charge builds up, the sphere’s own field pushes the lines away until none arrive. The charge then stops growing at a saturation value.

<a id="theory-3.6.2-p2"></a>
How large is that value, and how soon does the sphere approach it? Write $E_\mathrm{ch}$ for the strength of the charging field in V m⁻¹, $\varepsilon_0$ for the permittivity of free space, $8.854\times10^{-12}$ F m⁻¹, and $\pi$ for the circle constant. Let $t$ be the time in seconds since charging began, $N_\mathrm{ion}$ the constant ion concentration in m⁻³, and $Z_\mathrm{ion}$ the ions’ drift speed per unit field in m² V⁻¹ s⁻¹. The smooth charge number $\bar z$ approximates the mean and can take fractional values. The bar separates it from $\langle z\rangle$, the average over whole charge states. For a conducting sphere that is neutral at $t=0$, $\bar z$ reaches half its saturation value $\bar z_\mathrm{sat}$ at time $t_{1/2}$ [[5]](#fs "Flagan & Seinfeld (1988) · §7.4.4, pp. 418–420, Eqs. 7.48–7.51 · Field charging of a sphere, its saturation charge and approach in time.").

<a id="theory-3.6.2-eq1"></a>
[Equation 3.6.2.1](#theory-3.6.2-eq1) · Field charging of a conducting sphere

$$
\begin{aligned}
\bar z_\mathrm{sat} &= \frac{3\pi\varepsilon_0E_\mathrm{ch}D^2}{e},\\
\frac{\bar z}{\bar z_\mathrm{sat}} &= \frac{t}{t+t_{1/2}},\\
t_{1/2} &= \frac{4\varepsilon_0}{eN_\mathrm{ion}Z_\mathrm{ion}} .
\end{aligned}
$$

<a id="theory-3.6.2-p3"></a>
Take a conducting sphere 1 µm across in 500 kV m⁻¹, as an electrostatic precipitator might supply. It saturates at 260 charges, the value printed in the textbook’s example [[5]](#fs "Flagan & Seinfeld (1988) · §7.4.4, p. 420, Example 7.4 · Saturation charge of a 1 µm conductor at 500 kV/m."). Halve the diameter and the limit falls to a quarter. The time depends on the ions. With $10^{13}$ ions per cubic metre and $Z_\mathrm{ion}=1.4\times10^{-4}$ m² V⁻¹ s⁻¹ [[5]](#fs "Flagan & Seinfeld (1988) · §7.4.5, p. 423, Example 7.5 · Ion concentration and ion mobility."), $t_{1/2}$ is 0.16 s.

<details class="theory-proof">
<summary>Show full derivation · When the field lines stop arriving</summary>

<a id="theory-3.6.2-p4"></a>
Assume a uniform field far from an isolated sphere, a constant ion concentration, and ions that follow field lines without random motion. Put the polar angle $\theta$ at zero where the incoming field meets the sphere head-on. An uncharged conductor concentrates the field at its surface to $3E_\mathrm{ch}\cos\theta$, pointing inward on the facing side. A charge of $\bar z$ elementary charges adds an outward field $\bar ze/(\pi\varepsilon_0D^2)$ everywhere on the surface.

<a id="theory-3.6.2-p5"></a>
Even at $\theta=0$ no line enters once the outward field reaches $3E_\mathrm{ch}$. That gives $\bar z_\mathrm{sat}$. Let $y=\bar z/\bar z_\mathrm{sat}$ be the share of saturation. The net inward field is $3E_\mathrm{ch}(\cos\theta-y)$, and ions arrive only where it is positive, from $\cos\theta=y$ to $\cos\theta=1$. Multiply it by $N_\mathrm{ion}Z_\mathrm{ion}$ to get the ion flux. A thin ring of the sphere has area $(\pi D^2/2)\,d(\cos\theta)$ when we integrate upward in $\cos\theta$.

<a id="theory-3.6.2-eq2" tabindex="-1"></a>
[Equation 3.6.2.2](#theory-3.6.2-eq2) · Ion arrivals and growth of the charge

$$
\begin{aligned}
\frac{d\bar z}{dt}
&= \frac{\pi D^2}{2}N_\mathrm{ion}Z_\mathrm{ion}\\
&\quad\times\int_{y}^{1}3E_\mathrm{ch}(\cos\theta-y)\,d(\cos\theta)\\
&= \frac{3\pi D^2}{4}N_\mathrm{ion}Z_\mathrm{ion}E_\mathrm{ch}(1-y)^2,\\
\frac{dy}{dt} &= \frac{(1-y)^2}{t_{1/2}},\\
\frac{1}{1-y} &= 1+\frac{t}{t_{1/2}} .
\end{aligned}
$$

<a id="theory-3.6.2-p6"></a>
Dividing the rate by $\bar z_\mathrm{sat}$ gives $dy/dt$, and both $E_\mathrm{ch}$ and $D$ cancel from the time. The solution starts at $y=0$ and rearranges to [Equation 3.6.2.1](#theory-3.6.2-eq1). For the 1 µm sphere, $3\pi\varepsilon_0E_\mathrm{ch}D^2$ is $4.172\times10^{-17}$ C, and dividing by $e$ gives 260 charges. A sphere that did not distort the field would have a surface maximum of $E_\mathrm{ch}$ instead of $3E_\mathrm{ch}$ and saturate at one third of this, about 87 charges.

</details>

<a id="theory-3.6.2-p7"></a>
Start again with neutral spheres. With the field off, can thermal motion alone bring in ions? Suppose the sphere is much smaller than the distance an ion travels between collisions. Keep the ion concentration constant and ignore the attraction between an ion and the charge it induces on the sphere. Ions then arrive at a neutral sphere at the rate $R_0=\pi D^2\bar cN_\mathrm{ion}/4$ in s⁻¹, where $\bar c$ is their mean thermal speed in m s⁻¹. Each charge already on the sphere multiplies the rate by $\exp(-\beta)$. The dimensionless number $\beta$ compares the electrical energy of one ion at the surface of a singly charged sphere with the thermal energy $k_\mathrm{B}T$, the product of the Boltzmann constant and the absolute temperature [[5]](#fs "Flagan & Seinfeld (1988) · §7.4.5, pp. 420–421, Eqs. 7.52–7.53 · Diffusion charging by thermal ions."). For a sphere with charge $z$, the rate $R_0\exp(-\beta z)$ takes the place of the upward step rate $N_+K_+(z)$ in [Equation 3.6.1.2](#theory-3.6.1-eq2). With no negative ions, $N_-=0$ and no step leads back down. The charge keeps growing instead of settling into a two-way balance.

<a id="theory-3.6.2-eq3"></a>
[Equation 3.6.2.3](#theory-3.6.2-eq3) · Diffusion charging of a small sphere

$$
\begin{aligned}
\bar z &= \frac{1}{\beta}\ln\left(1+\beta R_0t\right),\\
\beta &= \frac{e^2}{2\pi\varepsilon_0Dk_\mathrm{B}T}.
\end{aligned}
$$

<a id="theory-3.6.2-p8"></a>
At first repulsion hardly matters and $\bar z\approx R_0t$, so at a given early time the thermal charge scales as diameter squared, just as the field limit does. Later it grows ever more slowly but has no ceiling in this model. Its scale $1/\beta$ is proportional to diameter, while the logarithm adds a weaker dependence on size. The formula loses accuracy for spheres that are not small beside the ions’ path. Which route supplies more charge depends on the size, the field, the ions and the time, so no single diameter divides them.

<details class="theory-proof">
<summary>Show full derivation · From one smooth charge to whole steps</summary>

<a id="theory-3.6.2-p9"></a>
Treat the charge as one smooth number that starts at zero. Ions strike with a thermal speed distribution, and only those with enough energy overcome the repulsion. That gives the rate in the first line below. Separate the variables and integrate to obtain [Equation 3.6.2.3](#theory-3.6.2-eq3).

<a id="theory-3.6.2-eq4" tabindex="-1"></a>
[Equation 3.6.2.4](#theory-3.6.2-eq4) · Smooth growth

$$
\begin{aligned}
\frac{d\bar z}{dt} &= R_0\exp(-\beta\bar z),\\
R_0t &= \int_0^{\bar z}\exp(\beta z)\,dz\\
&= \frac{\exp(\beta\bar z)-1}{\beta} .
\end{aligned}
$$

<a id="theory-3.6.2-p10"></a>
Ions really arrive one at a time and at random. Use the same rate for each whole step and follow the fractions instead. Setting $N_-=0$ in [Equation 3.6.1.3](#theory-3.6.1-eq3) leaves only the steps up. All particles start neutral.

<a id="theory-3.6.2-eq5" tabindex="-1"></a>
[Equation 3.6.2.5](#theory-3.6.2-eq5) · Growth in whole steps

$$
\begin{aligned}
\frac{df_z}{dt} &= R_0\exp[-\beta(z-1)]\,f_{z-1}\\
&\quad-R_0\exp(-\beta z)\,f_z,\\
f_{-1} &= 0 .
\end{aligned}
$$

<a id="theory-3.6.2-p11"></a>
Multiply by $z$ and add over the states to get $d\langle z\rangle/dt=R_0\langle\exp(-\beta z)\rangle$. The average of an exponential is at least the exponential of the average, so at the same mean charge the stepwise mean grows at least as fast as the smooth one. The two start together, and the stepwise mean then runs slightly ahead.

To calculate the fractions, choose $R_0$, $\beta$ and a time increment much shorter than $1/R_0$. For the [100 nm illustration](#theory-3.6.2-p12) below, take 1,000 increments of 0.1 ms and allow charges from 0 to 12. Start with $f_0=1$. Keep the tiny fraction reaching +12 there. For states 0 through +11, multiply each $f_z$ by $R_0\exp(-\beta z)$ and by 0.0001 s. Move all those shares up one charge together, using the fractions from the start of the increment. After the first one, only the states 0 and +1 are occupied and the fractions still add to one. As a check at any time, the exact neutral share in this model is $\exp(-R_0t)$, because nothing refills that state.

</details>

<a id="theory-3.6.2-p12"></a>
The [field](#theory-3.6.2-eq1) and [diffusion](#theory-3.6.2-eq3) formulas each estimate a mean charge. How many 100 nm spheres still carry no charge? Borrow a textbook’s ions at 293 K, with $N_\mathrm{ion}=10^{13}$ m⁻³ and $\bar c=218$ m s⁻¹ [[5]](#fs "Flagan & Seinfeld (1988) · §7.4.5, p. 423, Example 7.5 · Ion concentration, temperature, mean speed and mean free path."). These ions travel only about 15 nm between collisions, so a 100 nm sphere violates the small-sphere assumption. Use this calculation only to see how whole steps change the answer. Predicting a real charger would require a rate that accounts for those collisions.

After 0.1 s about 18.0% of the spheres remain neutral, although the smooth law returns 0.95 charges. The inputs give $R_0=17.12$ s⁻¹ and $\beta=1.141$, and every sphere starts neutral. In whole steps, 58.5% have one charge, 21.9% have two and 1.5% have three. Less than 0.1% have more. The stepwise mean is 1.07. The exact split depends on the rate law, but a mean charge near one can still leave many spheres with none.

<a id="theory-3.6.2-p13"></a>
Could the measuring field charge the spheres too? Our example removes the ions before measuring drift. Suppose instead that the positive ions were still present. Put 10 kV m⁻¹ and 100 nm into [Equation 3.6.2.1](#theory-3.6.2-eq1) and the saturation value is 0.05 charges. Below one charge the smooth estimate cannot tell us which spheres acquire an ion. Reading 0.05 as a 5% chance of charging would give it a meaning the model lacks. How fast does the field move spheres whose charges are already fixed?

<a id="theory-3.6.3"></a>
## 3.6.3 Mechanical and electrical mobility

<a id="theory-3.6.3-p1"></a>
Return to the still air of [Section 3.5](brownian-motion.md#theory-3.5.1-p1), at 293.15 K with viscosity $\mu=1.81\times10^{-5}$ Pa s and mean free path $\lambda=66$ nm. The spheres are dry, rigid and far apart, with density 1000 kg m⁻³. Their mechanical mobility $B$, in m s⁻¹ N⁻¹, uses the [same slip correction](drag-inertia-settling.md#theory-3.3.1-eq1) $C$, which allows for gas slipping past a small sphere.

<a id="theory-3.6.3-p2"></a>
Choose a horizontal axis and let $E$ be the field along it, positive or negative, in V m⁻¹. The electric force on the sphere is $zeE$. When drag balances it, the sphere has a steady mean velocity $v$ through the air. We call this its drift. The drift per unit field is the **electrical mobility** $Z$, in m² V⁻¹ s⁻¹ [[6]](#sp "Seinfeld & Pandis (2016) · §9.4, p. 376, Eqs. 9.48–9.51 · Steady drift of a charged particle and its electrical mobility.").

<a id="theory-3.6.3-eq1"></a>
[Equation 3.6.3.1](#theory-3.6.3-eq1) · Signed electrical mobility and drift

$$
\begin{aligned}
v &= ZE,\\
Z &= zeB=\frac{zeC}{3\pi\mu D}.
\end{aligned}
$$

<details class="theory-proof">
<summary>Show full derivation · Reaching the steady drift</summary>

<a id="theory-3.6.3-p3"></a>
Let the sphere have mass $m$ and start at rest when the field switches on. Linear drag exerts the force $-v/B$. As in Section 3.3, the [response time](drag-inertia-settling.md#theory-3.3.2-p2) is $\tau=mB$. We follow the mean velocity, so random thermal kicks average to zero.

<a id="theory-3.6.3-eq2" tabindex="-1"></a>
[Equation 3.6.3.2](#theory-3.6.3-eq2) · Approach to steady drift

$$
\begin{aligned}
m\frac{dv}{dt} &= zeE-\frac{v}{B},\\
v(t) &= zeBE\left[1-\exp(-t/\tau)\right].
\end{aligned}
$$

<a id="theory-3.6.3-p4"></a>
At $t\gg\tau$ the exponential vanishes and leaves [Equation 3.6.3.1](#theory-3.6.3-eq1). The response time is 89 ns for the 100 nm sphere and 155 ns for the 151.74 nm sphere, so both are within 0.2% of steady drift by 1 µs. The field does not change $\tau$. For the 100 nm sphere $C=2.889$ and $B=1.6934\times10^{11}$ m s⁻¹ N⁻¹. With one charge, $Z=eB=2.713\times10^{-8}$ m² V⁻¹ s⁻¹.

</details>

<a id="theory-3.6.3-p5"></a>
Our 100 and 151.74 nm spheres reach steady drift within about a microsecond. The sign of $z$ lives in $Z$, while $B$ is always positive. Positive spheres move along the field and negative ones against it. Reverse the field and each turns around but keeps its own speed. Reverse the field and the charge together and the drift is unchanged. A neutral sphere has $Z=0$, so this uniform field does not move it. It still wanders and settles. We chose a horizontal field so that settling, less than 1% of the drift for our matched pair, acts at right angles to it.

### Which size keeps pace?

<a id="theory-3.6.3-p6"></a>
At the end of Section 3.5 we asked whether charge could make a 1 µm and a 10 µm sphere drift together. The small one has 11.47 times the mechanical mobility. If it carries one charge, the large one needs 11.47, and no sphere can have that. Eleven charges leave it 4% slow and twelve make it 5% fast. Larger whole numbers can come closer, such as 2 and 23, within 0.3%. Turn the question around. Fix small whole charges at one and two and let the second diameter vary until the drifts agree.

<a id="theory-3.6.3-p7"></a>
Take $D_1=100$ nm with $z_1=+1$ and a partner with $z_2=+2$. How large can the partner be? In the same air and the same nonzero field, two spheres share a signed drift when their products of charge and mechanical mobility agree. The first line below states that match for any two charges, and the others set $z_2=2z_1$ with $z_1\neq0$. The elementary charge, viscosity and field all cancel. With no field every drift is zero, and two neutral spheres always match, so neither case says anything about size. The limits below hold for any finite mean free path above zero.

<a id="theory-3.6.3-eq3"></a>
[Equation 3.6.3.3](#theory-3.6.3-eq3) · Equal drift with twice the charge

$$
\begin{aligned}
z_1B(D_1) &= z_2B(D_2),\\
\frac{2\,C(D_2)}{D_2} &= \frac{C(D_1)}{D_1},\\
\sqrt2 &< \frac{D_2}{D_1}<2 .
\end{aligned}
$$

<details class="theory-proof">
<summary>Show full derivation · One match between two limits</summary>

<a id="theory-3.6.3-p8"></a>
Two trends set the limits. We need to know how $C$ changes with diameter and, to see how close the partner can come to 100 nm, whether the product $DC$ grows. Use the slip coefficients from Section 3.3.

<a id="theory-3.6.3-eq4" tabindex="-1"></a>
[Equation 3.6.3.4](#theory-3.6.3-eq4) · Two monotonic quantities

$$
\begin{aligned}
C &= 1+\frac{2\lambda}{D}\biggl[1.257\\
&\quad+0.400\exp\left(-\frac{1.10D}{2\lambda}\right)\biggr],\\
\frac{d(DC)}{dD} &= 1-0.44\exp\left(-\frac{1.10D}{2\lambda}\right)\\
&>0 .
\end{aligned}
$$

<a id="theory-3.6.3-p9"></a>
The expression for $C$ falls as $D$ grows, so $C/D$ falls too, from very large values toward zero. Exactly one $D_2$ therefore satisfies the match, and it is larger than $D_1$. Rearranging [Equation 3.6.3.3](#theory-3.6.3-eq3) in two ways gives the limits.

<a id="theory-3.6.3-eq5" tabindex="-1"></a>
[Equation 3.6.3.5](#theory-3.6.3-eq5) · Upper and lower limits

$$
\begin{aligned}
\frac{D_2}{D_1} &= 2\,\frac{C(D_2)}{C(D_1)}<2,\\
\left(\frac{D_2}{D_1}\right)^2 &= 2\,\frac{D_2C(D_2)}{D_1C(D_1)}>2 .
\end{aligned}
$$

<a id="theory-3.6.3-p10"></a>
The first uses the falling $C$ and the second the rising $DC$. With no slip, $C=1$ for both and the ratio is exactly 2. When the mean free path is much longer than both diameters, $DC$ becomes nearly constant and the ratio approaches $\sqrt2$. For 100 nm the match must lie between 141.4 and 200 nm.

</details>

<a id="theory-3.6.3-p11"></a>
Slip explains why 200 nm is a poor guess. Without it, doubling the diameter would exactly offset the second charge. In real air the smaller sphere gains more from slip, so its +2 partner must be smaller than 200 nm. Find the level line in the figure and see where it meets each curve.

<a id="theory-3.6.3-fig1"></a>
![Model curves of steady electric drift against physical diameter at 10 kV/m. Drift falls with diameter for both charges. A horizontal line at 271.31 µm/s meets the solid +1 curve at 100 nm and the dashed +2 curve at 151.74 nm. At 200 nm the +2 curve has fallen to 176.52 µm/s, 35% below the line.](../../images/electrical-mobility/drift.svg)

**Figure 3.6.3.1.** Calculated steady drift through still air at +10 kV m⁻¹ for spheres with one (solid) or two (dashed) positive charges. The line at 271.31 µm s⁻¹ meets the +1 curve at 100 nm (circle) and the +2 curve at 151.74 nm (square). A 200 nm sphere with two charges (open diamond) reaches only 176.52 µm s⁻¹. The figure contains no measurements.

<a id="theory-3.6.3-p12"></a>
The code finds the same crossing. Particula’s drag functions take radius and return mechanical mobility, so we multiply by $ze$ ourselves. The solver works in nanometres to keep its tolerance sensible, and the two limits supply its bracket. Change `starting_diameter` alone to try another size, and the bracket and printed cases follow. The code prints four cases at +10 kV m⁻¹. The neutral row and the reversed-field column in the table follow from $v=zeBE$. The table rounds the partner’s diameter only after computing its drift.

```python
from particula import particles
from particula.util.constants import ELEMENTARY_CHARGE_VALUE
from scipy.optimize import brentq

air_dynamic_viscosity = 1.81e-5  # Pa s
air_mean_free_path = 66e-9  # m
electric_field = 10_000.0  # V/m, positive along the axis


def drift_velocity(diameter_nm, charge_number):
    """Return the signed steady drift in µm/s."""
    particle_radius = diameter_nm * 1e-9 / 2  # m
    knudsen_number = particles.get_knudsen_number(
        air_mean_free_path, particle_radius
    )
    slip_correction = particles.get_cunningham_slip_correction(knudsen_number)
    mechanical_mobility = particles.get_aerodynamic_mobility(
        particle_radius, slip_correction, air_dynamic_viscosity
    )  # m/s per N
    electric_force = charge_number * ELEMENTARY_CHARGE_VALUE * electric_field
    return mechanical_mobility * electric_force * 1e6


starting_diameter = 100.0  # nm
target_drift = drift_velocity(starting_diameter, 1)
matched_diameter = brentq(
    lambda diameter_nm: drift_velocity(diameter_nm, 2) - target_drift,
    starting_diameter * 2**0.5,
    starting_diameter * 2,
)  # nm
print(f"matched diameter: {matched_diameter:.2f} nm")
for diameter_nm, charge_number in [
    (starting_diameter, 1),
    (matched_diameter, 2),
    (2 * starting_diameter, 2),
    (starting_diameter, -1),
]:
    drift = drift_velocity(diameter_nm, charge_number)
    print(f"{diameter_nm:.2f} nm, z = {charge_number:+d}: {drift:+.2f} µm/s")
```

| Diameter (nm) | $z$ | Drift at +10 kV m⁻¹ (µm s⁻¹) | Drift at −10 kV m⁻¹ (µm s⁻¹) |
| ---: | ---: | ---: | ---: |
| 100 | +1 | +271.31 | −271.31 |
| 151.74 | +2 | +271.31 | −271.31 |
| 200 | +2 | +176.52 | −176.52 |
| 100 | −1 | −271.31 | +271.31 |
| 100 | 0 | 0 | 0 |

<a id="theory-3.6.3-p13"></a>
Before you run a new case, predict what thinner air does to the partner. Cut the pressure to one tenth at the same temperature and viscosity, which makes the mean free path 660 nm. Slip now dominates at both sizes and the match moves toward the lower limit, to 142.2 nm. A matching pair belongs to its gas and cannot be carried to another pressure.

<a id="theory-3.6.3-p14"></a>
The decimals in 151.74 nm let you check the calculation. They do not state how well the size is known. Raise the mean free path by 5% and the match moves to 151.20 nm. Lower it by 5% and the match moves to 152.34 nm. Start from 101 nm instead of 100 and it moves to 153.38 nm. These shifts show sensitivity to the inputs and are not a full uncertainty. We round the partner to 152 nm in the opening drawing. The [dry sphere measurements](../../guide/processes/psl-mobility.md) show how a change of slip law shifts the diameter assigned to a measured mobility.

### Which group spreads farther at the same drift?

<a id="theory-3.6.3-p15"></a>
The match forces the larger sphere to have exactly half the mechanical mobility. Its [diffusivity](brownian-motion.md#theory-3.5.1-eq1) $\kappa=k_\mathrm{B}TB$ is therefore half as large too. Replace $B$ with $Z/(ze)$ to write this for any nonzero charge.

<a id="theory-3.6.3-eq6"></a>
[Equation 3.6.3.6](#theory-3.6.3-eq6) · Diffusivity at a given electrical mobility

$$
\kappa=\frac{k_\mathrm{B}TZ}{ze}\qquad(z\neq0).
$$

<a id="theory-3.6.3-p16"></a>
At the same nonzero electrical mobility and temperature, twice the charge means half the diffusivity, whatever the slip law. Over one second of steady drift both groups have a mean displacement of 271 µm. The [rms spread](brownian-motion.md#theory-3.5.2-eq1) about that mean, measured along the field, is 37.0 µm for the 100 nm spheres and 26.2 µm for the 151.74 nm spheres, smaller by a factor of $\sqrt2$. After only a millisecond the mean displacement is 0.27 µm while the spreads are 1.17 and 0.83 µm, so random motion hides the drift. The steady drift velocity stays constant. Well after both response times, the mean displacement grows in proportion to time and the rms spread as its square root. These two lengths become equal after 18.6 ms for the smaller spheres and 9.3 ms for the larger. The shared speed is an average over many spheres, and any one path scatters about it.

### Can a second charging step reveal the larger particles?

<a id="theory-3.6.3-p17"></a>
A mobility classifier passes particles in a narrow range of $Z$. Set for one diameter with a single charge, it also admits larger particles with two. Yao and coauthors set one for ammonium sulfate particles with a mobility diameter of 169 nm at $z=+1$. They sent whatever passed through a second neutralizer and scanned it with a second classifier [[7]](#yao "Yao et al. (2020 accepted manuscript) · §3.6, p. 10, and Fig. 5a, p. 25 · Peaks after a second charging step, with the first classifier set at 169 nm."). A separate peak appeared at a mobility diameter of 265.2 nm. The authors assigned it to particles that passed the first classifier with $z=+2$ and left the second neutralizer with $z=+1$. The classifier assigns these diameters by treating each particle as a sphere with one charge. The paper gives its slip coefficients as 1.142, 0.558 and 0.999 [[7]](#yao "Yao et al. (2020 accepted manuscript) · p. 5, Eq. 6 · Slip correction and its coefficients."). It lists a mean free path of 68.29 nm at 295.61 K and 99.6 kPa among its assumed conditions, without naming this run [[7]](#yao "Yao et al. (2020 accepted manuscript) · p. 13 · Assumed mean free path, temperature and pressure.").

For comparison, we calculated the +2 partner of a 169 nm sphere. We put those three coefficients, in the same order, in place of 1.257, 0.400 and 1.10 in [Equation 3.6.3.4](#theory-3.6.3-eq4) and used the listed mean free path. The calculated partner is 267.3 nm, within 1% of the observed peak. Because the conditions are not tied to the run, treat the agreement as a consistency check. One peak does not test other sizes or charges.

<a id="theory-3.6.3-p18"></a>
If the assignment is right, the peak reveals the larger particles. Its height does not say what fraction of 265 nm particles carried two charges. The height reflects a particle count, which combines how many particles of each size entered, the probability of each charge state, the chance that the classifier transfers a particle of that mobility, losses along the way and the detector’s response [[8]](#mai "Mai (2018) · §3.2, p. 38, Eq. 3.1 · Counts as a product of size distribution, charge probability, transfer, losses and detection."). With two classifiers, both transfers and the charging step between them matter. Equal $Z$ makes the drift equal but leaves the other factors free. Because the two sizes diffuse differently, even their transfer can differ. The [salt aerosol example](../../studies/literature/nacl-scavenging/index.md#what-did-the-size-classifiers-transmit) follows three charge states through one classifier setting.

> In one gas and one nonzero field, two charged spheres share a drift velocity when their charge times mechanical mobility agrees. In our air a 100 nm sphere with one charge keeps pace with a 151.74 nm sphere with two. Over the same second of steady drift, both groups travel the same distance on average. The larger spheres spread only 0.71 times as far about that mean. To turn one sphere’s drift into a size, state the charge you assume. For a sample, carry the charge fractions for each size and ion exposure through the calculation, because a mean charge can hide whole groups.

<a id="theory-3.6.3-p19"></a>
Our result holds for isolated spheres with fixed charge in a uniform field, with drag proportional to speed. Suppose we measured only the drift and assumed one positive charge. We would report 100 nm for both groups. What diameter have we measured? Look back at the [single-charge diameter in §I.3.4](equivalent-diameters.md#theory-3.4.2-p11). [Section III.1.3](../measurements/mobility-scans.md#theory-10.7.1-p9) follows the same two sizes through a classifier, this time with a distribution of charges at each size. For a liquid drop, set the classifier aside. Does its [wet radius](../thermodynamics/vapor-pressure.md#theory-4.1-p1) put it on the growing or the evaporating side of equilibrium?

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="fuks"></a>
[1] N. A. Fuks (1958). *The Mechanics of Aerosols*. Translated by E. Lachowicz from the 1955 original, CWL Special Publication 4-U. [DTIC AD0227876](https://archive.org/download/DTIC_AD0227876/DTIC_AD0227876.pdf). §15, p. 76, Eq. 15.6. Return to [whole charges](#theory-3.6.1-p1).

<a id="w12"></a>
[2] Alfred Wiedensohler et al. (2012). *Mobility particle size spectrometers: harmonization of technical standards and data structure to facilitate high quality long-term observations of atmospheric particle number size distributions*. Atmospheric Measurement Techniques 5, 657–685. [DOI 10.5194/amt-5-657-2012](https://doi.org/10.5194/amt-5-657-2012). §3.2, p. 663, and App. A5, pp. 681–682, Table A7. Return to [the fitted fractions](#theory-3.6.1-p9).

<a id="verpilliere"></a>
[3] Jean L. de La Verpilliere, Jacob J. Swanson and Adam M. Boies (2015). *Unsteady bipolar diffusion charging in aerosol neutralisers: A non-dimensional approach to predict charge distribution equilibrium behaviour*. Journal of Aerosol Science 86, 55–68. [DOI 10.1016/j.jaerosci.2015.03.006](https://doi.org/10.1016/j.jaerosci.2015.03.006). §2.2, p. 58, §3.2 and Fig. 2c, p. 61, and Fig. 3a–b, p. 62. Return to [the measured fractions](#theory-3.6.1-p11) or [the comparisons with different inlets and sources](#theory-3.6.1-p12).

<a id="funato"></a>
[4] Koji Funato, Toshiki Fujii, Kota Kiuchi, Jun Kawase and Yoshiaki Shirai (2025). *Evaluation of the Charge Conditioning Performance of an Aerosol Neutralizer Using Nickel-63*. *Earozoru Kenkyu* 40, 253–261, in Japanese with an English abstract. [DOI 10.11203/jar.40.253](https://doi.org/10.11203/jar.40.253). §3.3, pp. 255–256, and §4.3, p. 260, Fig. 12 and Eq. 2. Return to [the 100 nm measurement](#theory-3.6.1-p13).

<a id="fs"></a>
[5] Richard C. Flagan and John H. Seinfeld (1988). *Fundamentals of Air Pollution Engineering*. Prentice-Hall. ISBN 0133325377. [Caltech record](https://authors.library.caltech.edu/records/ct9b4-4jj24). §§7.4.4–7.4.5, pp. 418–421, Eqs. 7.48–7.53, p. 420, Example 7.4, and p. 423, Example 7.5. Return to [field charging](#theory-3.6.2-p2), [the 1 µm example](#theory-3.6.2-p3), [diffusion charging](#theory-3.6.2-p7) or [the stepwise illustration](#theory-3.6.2-p12).

<a id="sp"></a>
[6] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781119221166](https://books.google.com/books?vid=ISBN9781119221166). §9.4, p. 376, Eqs. 9.48–9.51. Return to [electrical mobility](#theory-3.6.3-p2).

<a id="yao"></a>
[7] Qi Yao, Akua Asa-Awuku, Christopher D. Zangmeister and James G. Radney (2020). *Comparison of three essential sub-micrometer aerosol measurements: mass, size and shape*. Aerosol Science and Technology 54, 1197–1209. [DOI 10.1080/02786826.2020.1763248](https://doi.org/10.1080/02786826.2020.1763248). Pages refer to the [accepted manuscript at NIST](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=929243). P. 5, Eq. 6, §3.6, p. 10, p. 13, and Fig. 5a, p. 25. Return to [the second peak](#theory-3.6.3-p17).

<a id="mai"></a>
[8] Huajun Mai (2018). *Scanning Electrical Mobility Methods for Aerosol Characterization*. PhD thesis, California Institute of Technology. [DOI 10.7907/9D4H-QS44](https://doi.org/10.7907/9D4H-QS44). §3.2, p. 38, Eq. 3.1. Return to [the factors in a count](#theory-3.6.3-p18).

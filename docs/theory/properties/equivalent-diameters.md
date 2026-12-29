---
theorySection: true
theorySymbols:
  D: diameter@theory-3.4.1-p1
  v: local-volume-subscript@theory-3.4.1-p2
  a: local-aerodynamic-subscript@theory-3.4.2-p1
  p: local-particle-subscript@theory-3.4.2-p1
  m: local-mobility-subscript@theory-3.4.2-p10
  V: local-particle-volume@theory-3.4.1-p2
  π: local-circle-constant@theory-3.4.1-p2
  ρ: local-density@theory-3.4.2-p1
  C: local-slip-correction@theory-3.4.2-p1
  w: local-settling-speed@theory-3.4.2-p4
  g: local-gravitational-acceleration@theory-3.4.2-p4
  μ: local-air-viscosity@theory-3.4.2-p1
  B: local-mechanical-mobility@theory-3.4.2-p10
  z: local-charge-number@theory-3.4.2-p11
  q: size-coordinate@theory-3.4.3-p7
  P: local-filter-penetration-ratio@theory-3.4.3-p7
  u: natural-log-size@theory-3.4.3-p10
  Φ: local-standard-normal-cdf@theory-3.4.3-p10
  I: local-inhalable-fraction@theory-3.4.3-p10
  S: local-conditional-penetration@theory-3.4.3-p10
  F: local-respirable-fraction@theory-3.4.3-p10
  H: local-deposition-exponential@theory-3.4.3-p14
  G: local-alveolar-deposition-fraction@theory-3.4.3-p14
  y: local-expected-count@theory-3.4.4-p2
  j: local-channel-index@theory-3.4.4-p2
  Q: local-sample-flow@theory-3.4.4-p2
  t: local-counting-time@theory-3.4.4-p2
  n: number-spectrum@theory-3.4.4-p2
  R: local-size-response@theory-3.4.4-p2
  T: local-inlet-transmission@theory-3.4.4-p3
  f: local-charge-state-fraction@theory-3.4.4-p3
  K: local-classifier-transmission@theory-3.4.4-p3
  η: local-detection-efficiency@theory-3.4.4-p3
  N: number-concentration@theory-3.4.4-p4
  i: bin-index@theory-3.4.4-p4
  A: local-bin-weight@theory-3.4.4-p4
description: Match a dense sphere by volume, settling speed and mobility, then see why one count can fit two size populations and which second measurement tells them apart.
---

# 3.4 Equivalent diameters and size-selective sampling

<a id="theory-3.4"></a>
<a id="theory-3.4-fig1"></a>
![A small, dark 2 µm sphere of density 4000 kg/m³ and a larger, pale 4.08 µm sphere of density 1000 kg/m³ settle side by side. Equal downward arrows show the same settling speed.](../../images/equivalent-diameters/toc.svg)

<a id="theory-3.4-p1"></a>
Which diameter should we use to predict what a sampler collects? A dry, solid sphere 2 µm across with a density of 4000 kg m⁻³ is 2 µm by volume and by mechanical mobility. Yet it falls as fast as a sphere 4.08 µm across at 1000 kg m⁻³. On a sampler curve plotted against aerodynamic diameter, look up this sphere at 4.08 µm. Can we work backward from a count to the sizes in the air? Two different mixtures give the same expected count in one channel. A second channel can recover the split if we know how each channel weights the two sizes and the ratios differ.

## Knowledge graph

<a id="theory-3.4-fig2"></a>
![A dense 2 µm sphere matches a 1000 kg/m³ sphere at 2 µm in mechanical mobility and at 4.08 µm in settling speed. A size mix and a sampler response, expressed on one shared diameter axis, together set the counts. Mix A has 80 small and 20 large particles per cm³. Mix B has 20 and 80. In 10 cm³, ideal channel 1 passes both sizes and counts 1000 for each mix. Ideal channel 2 passes only small particles and counts 800 and 200.](../../images/equivalent-diameters/graph.svg)

<a id="theory-3.4-p2"></a>
Follow the settling match to the cyclone, a sampler that separates particles by spinning the air. Which diameter belongs on its response curve? The lower half shows a separate example with two mixtures of small and large spheres. The first channel counts both sizes. The second counts only the small ones. It can tell A from B on its own, but we need both counts to recover both amounts in an unknown mixture. First, take just the dense sphere. Why does the cyclone put it at 4.08 µm when its volume gives 2 µm?

<a id="theory-3.4.1"></a>
## 3.4.1 Volume-equivalent diameter

<a id="theory-3.4.1-p1"></a>
A diameter fully describes the size of a sphere. For any other shape we choose a property, then ask which sphere shares it. That sphere’s diameter is an **equivalent diameter**. We write $D$ for the physical diameter of a real sphere and add a subscript when a diameter comes from a match.

<a id="theory-3.4.1-p2"></a>
Start with the volume $V$, in m³. The volume-equivalent diameter $D_v$ belongs to the sphere that encloses the same volume, including any internal spaces sealed off from the surrounding gas [[1]](#decarlo "DeCarlo et al. (2004) · p. 1187, Eq. 5 · Volume-equivalent diameter, with isolated internal spaces included in the particle volume."). With $\pi$ the circle constant,

<a id="theory-3.4.1-eq1"></a>
[Equation 3.4.1.1](#theory-3.4.1-eq1)

$$
D_v=\left(\frac{6V}{\pi}\right)^{1/3}.
$$

<a id="theory-3.4.1-p3"></a>
Our 2 µm sphere is compact, with no internal voids. Its volume is 4.19 µm³, so $D_v=2$ µm, the physical diameter. A cube of equal volume has sides about 1.61 µm long. It has the same $D_v$, although the air flows around it differently. Volume alone does not tell us how a particle moves.

### Does equal volume mean equal mass?

<a id="theory-3.4.1-p4"></a>
Only at equal density. Our sphere has a mass of 16.8 pg. A sphere of the same volume at 1000 kg m⁻³ has a mass of 4.19 pg, one quarter as much. To turn $D_v$ into mass, use the particle density, which is mass divided by the same enclosed volume. For a compact sphere it equals the material density. A sealed void would lower the particle density and leave $D_v$ unchanged if the outer surface stayed the same. The denser of two equal spheres also weighs more in air. What size of lighter sphere would fall just as fast?

<a id="theory-3.4.2"></a>
## 3.4.2 Aerodynamic and mobility diameters

<a id="theory-3.4.2-p1"></a>
Return to the still air of [Section 3.3](drag-inertia-settling.md#theory-3.3.1-p9), with viscosity $\mu=1.81\times10^{-5}$ Pa s and mean free path 66 nm. Let $\rho_p$ be the particle density and $\rho_0=1000$ kg m⁻³ a reference density. The **aerodynamic diameter** $D_a$ belongs to a sphere of density $\rho_0$ that settles as fast as the particle in the same gas [[1]](#decarlo "DeCarlo et al. (2004) · p. 1191, Eqs. 26–29 · Equal terminal speed at the reference density, buoyancy neglected and slip evaluated at each diameter."). The usual definition neglects buoyancy. Each sphere has its own [slip correction](drag-inertia-settling.md#theory-3.3.1-eq1) $C$, because slip depends on diameter. Assume isolated rigid spheres in slow flow, with drag proportional to speed. The first line below matches their speeds. The second bounds the answer before we solve for it.

<a id="theory-3.4.2-eq1"></a>
[Equation 3.4.2.1](#theory-3.4.2-eq1) · Equal settling speed

$$
\begin{aligned}
\rho_0D_a^2C(D_a) &= \rho_pD^2C(D),\\
\sqrt{\frac{\rho_p}{\rho_0}} &< \frac{D_a}{D}<\frac{\rho_p}{\rho_0}
\qquad(\rho_p>\rho_0).
\end{aligned}
$$

<a id="theory-3.4.2-p2"></a>
Our sphere is four times as dense as the reference, so its match lies between two and four times its diameter. The answer is 4.080 µm. Both spheres settle at 0.522 mm s⁻¹.

<a id="theory-3.4.2-p3"></a>
For a particle lighter than the reference, reverse both inequalities. At equal density, $D_a=D$.

<details class="theory-proof">
<summary>Show full derivation · Settling speeds, one match and its limits</summary>

<a id="theory-3.4.2-p4"></a>
Begin with the [settling speed from Section 3.3](drag-inertia-settling.md#theory-3.3.3-eq3), call it $w$, and drop the air density. Here $g$ is gravitational acceleration. Write the speed for each sphere and set the two equal.

<a id="theory-3.4.2-eq2" tabindex="-1"></a>
[Equation 3.4.2.2](#theory-3.4.2-eq2) · One speed, two spheres

$$
\begin{aligned}
w &= \frac{\rho_pgD^2C(D)}{18\mu},\\
w &= \frac{\rho_0gD_a^2C(D_a)}{18\mu}.
\end{aligned}
$$

<a id="theory-3.4.2-p5"></a>
The factor $g/(18\mu)$ cancels and leaves the first line of [Equation 3.4.2.1](#theory-3.4.2-eq1). The mean free path stays, inside $C$. [Section 3.6](electrical-mobility.md#theory-3.6.3-eq4) shows that $DC$ rises with diameter while $C$ falls. Then $D^2C$ also rises, so there is exactly one match. For $\rho_p>\rho_0$ it is larger than $D$. Rearrange the match in two ways.

<a id="theory-3.4.2-eq3" tabindex="-1"></a>
[Equation 3.4.2.3](#theory-3.4.2-eq3) · Lower and upper limits

$$
\begin{aligned}
\left(\frac{D_a}{D}\right)^2 &= \frac{\rho_p}{\rho_0}\,\frac{C(D)}{C(D_a)}>\frac{\rho_p}{\rho_0},\\
\frac{D_a}{D} &= \frac{\rho_p}{\rho_0}\,\frac{DC(D)}{D_aC(D_a)}<\frac{\rho_p}{\rho_0}.
\end{aligned}
$$

<a id="theory-3.4.2-p6"></a>
Without slip, $C=1$ and the ratio equals the square root of the density ratio. When the mean free path is much longer than both diameters, $DC$ is nearly constant and the ratio approaches $\rho_p/\rho_0$.

</details>

<a id="theory-3.4.2-p7"></a>
Section 3.3 kept buoyancy. To include it here, replace each density by its excess over the air density, 1.20 kg m⁻³. The match moves from 4080.5 to 4082.4 nm, a change of 0.05%. We keep the usual definition from here on.

### Can we skip the slip correction?

<a id="theory-3.4.2-p8"></a>
Ignoring slip gives a diameter ratio equal to the square root of the density ratio. Try this rule on two sizes. At 2 µm it gives 4 µm, 2.0% below the match. Now shrink the dense sphere to 100 nm. The rule gives 200 nm, but the smaller sphere gains more from slip, so a 200 nm reference sphere settles 35% too slowly. The match is 264.7 nm. Particula’s `get_aerodynamic_length` takes both slip factors as inputs. Here the second factor depends on the unknown diameter, so we recalculate it at each trial size. The code solves for the ratio $D_a/D$. Its bracket extends beyond both limits, so it holds for particles denser or lighter than the reference. The last case has a density of 250 kg m⁻³.

```python
from particula import particles
from scipy.optimize import brentq

reference_density = 1000.0  # kg/m^3
air_dynamic_viscosity = 1.81e-5  # Pa s
air_mean_free_path = 66e-9  # m
gravitational_acceleration = 9.81  # m/s^2


def settling_speed(diameter, density):
    """Return the speed through still air in m/s, neglecting buoyancy."""
    particle_radius = diameter / 2  # m
    knudsen_number = particles.get_knudsen_number(
        air_mean_free_path, particle_radius
    )
    return particles.get_particle_settling_velocity(
        particle_radius=particle_radius,
        particle_density=density,
        slip_correction_factor=particles.get_cunningham_slip_correction(
            knudsen_number
        ),
        dynamic_viscosity=air_dynamic_viscosity,
        gravitational_acceleration=gravitational_acceleration,
    )


def aerodynamic_diameter(physical_diameter, particle_density):
    """Return the diameter in m that settles equally at 1000 kg/m^3."""
    target_speed = settling_speed(physical_diameter, particle_density)
    density_ratio = particle_density / reference_density
    diameter_ratio = brentq(
        lambda ratio: settling_speed(
            ratio * physical_diameter, reference_density
        )
        / target_speed
        - 1,
        0.5 * min(density_ratio, 1),  # always too slow
        2 * max(density_ratio, 1),  # always too fast
    )
    return diameter_ratio * physical_diameter


for physical_diameter, particle_density in [
    (2e-6, 4000.0),
    (100e-9, 4000.0),
    (2e-6, 250.0),
]:
    matched_diameter = aerodynamic_diameter(physical_diameter, particle_density)
    speed = settling_speed(physical_diameter, particle_density)
    print(
        f"{physical_diameter * 1e9:.0f} nm at {particle_density:.0f} kg/m^3: "
        f"{matched_diameter * 1e9:.1f} nm, {speed * 1e6:.2f} µm/s"
    )
```

| Physical diameter (nm) | Density (kg m⁻³) | $D_a$ (nm) | Shared speed (µm s⁻¹) |
| ---: | ---: | ---: | ---: |
| 2000 | 4000 | 4080.5 | 521.74 |
| 100 | 4000 | 264.7 | 3.48 |
| 2000 | 250 | 961.0 | 32.61 |

<a id="theory-3.4.2-p9"></a>
The diameters do not depend on gravitational acceleration. The speeds use 9.81 m s⁻², which makes them 0.03% higher than the value in Section 3.3 would. Pressure does matter. It changes the mean free path and moves the match between its two limits. Aerodynamic diameters measured near vacuum follow the free-molecular limit, so they cannot be exchanged with values measured in ordinary air [[1]](#decarlo "DeCarlo et al. (2004) · p. 1192, Fig. 3 and Eq. 31 · Continuum and free-molecular limits of the aerodynamic diameter."). State the gas conditions with the diameter.

### What if we match drag alone?

<a id="theory-3.4.2-p10"></a>
Set gravity aside and push both spheres with the same nonzero force. Their steady speeds agree when their [mechanical mobilities](drag-inertia-settling.md#theory-3.3.1-p3) $B$, in m s⁻¹ N⁻¹, agree. The **mobility diameter** $D_m$ belongs to the sphere with the particle’s mechanical mobility. In a common nonzero electric field, giving the particle and its reference sphere the same nonzero charge makes the forces equal, and the charge cancels [[1]](#decarlo "DeCarlo et al. (2004) · p. 1190, Eqs. 24–25 · Mobility match for a particle and a sphere carrying the same charge.").

<a id="theory-3.4.2-p11"></a>
A mobility classifier selects a range of signed electrical mobilities. Electrical mobility is [charge times mechanical mobility](electrical-mobility.md#theory-3.6.3-eq1). Suppose we do not know the signed charge number $z$ and assume a single charge of the same sign. We then report a different quantity, the **single-charge diameter** $D_1$. Here the subscript 1 means one assumed charge. In Section 3.6 it labels the first sphere in a pair.

<a id="theory-3.4.2-eq4"></a>
[Equation 3.4.2.4](#theory-3.4.2-eq4) · A matched mobility and an assumed charge

$$
\begin{aligned}
B(D_m) &= B(D),\\
B(D_1) &= |z|\,B(D)\qquad(z\neq0).
\end{aligned}
$$

<a id="theory-3.4.2-p12"></a>
Mobility falls steadily as a sphere grows, so each line has one solution. For a sphere the first gives $D_m=D$ at any density or charge. Our dense sphere has $D_m=2$ µm and $D_a=4.08$ µm because only the settling match uses density. The second line gives $D_1=D$ only when the particle carries one charge. Apply all three definitions to the dry spheres from [Section 3.6](electrical-mobility.md#theory-3.6.3-eq3), both with density 1000 kg m⁻³.

| Physical diameter (nm) | $z$ | $D_m$ (nm) | $D_1$ (nm) | $D_a$ (nm) |
| ---: | ---: | ---: | ---: | ---: |
| 100 | +1 | 100 | 100 | 100 |
| 151.74 | +2 | 151.74 | 100 | 151.74 |

<a id="theory-3.4.2-p13"></a>
Assuming one charge assigns 100 nm to both spheres, yet their mobility diameters differ. Even at known charge, the [choice of slip law](../../guide/processes/psl-mobility.md#a-dry-psl-standard-checks-the-diameter-assigned-by-a-mobility-analyzer) can shift an inferred size. At their common density the spheres settle at different speeds. If the larger sphere instead had a density near 572 kg m⁻³, it would settle as fast as the smaller one. Equal drift and equal settling would then hide the difference in size.

<a id="theory-3.4.2-p14"></a>
These equalities between $D$, $D_v$ and $D_m$ belong to compact spheres. An irregular particle’s drag depends on its shape and orientation, so its volume, mobility and aerodynamic diameters can all differ. When comparing [instrument records](../../guide/data-model/earthdata.md#read-an-individual-aircraft-or-station-instrument), report the property matched, the gas conditions and any assumed density, charge or shape. Next we ask which particles reach the instrument at all.

<a id="theory-3.4.3"></a>
## 3.4.3 Sampling efficiency and deposition

<a id="theory-3.4.3-p1"></a>
Our dense 2 µm sphere belongs at 4.08 µm on an aerodynamic diameter axis. Its 2 µm mobility diameter would put it outside the tested range of the cyclone below. What fraction of a cloud of these spheres would reach a filter behind a cyclone? Inside a cyclone, swirling air carries some particles through to the filter while inertia takes others to the wall. The split depends on size and flow.

<a id="theory-3.4.3-p2"></a>
Lee and colleagues tested two cyclones of the same model in calm air at 2.2 L min⁻¹. They modified one for a physiologic sampling pump. At each size they compared the fluorescein mass on each downstream filter with that on a separate horizontal reference filter exposed alongside both samplers. For the modified sampler they divided the ratio by the fraction of time air flowed through its filter [[2]](#lee-cyclone "Lee et al. (2011) · pp. 531–533, Figs. 5 and 7A · Calm-air experiment, tracer recovery and duty correction.").

<a id="theory-3.4.3-p3"></a>
Two steps can reduce that ratio. Some particles miss the inlet as the air turns into it. Others enter but fail to pass through the sampler. Inertia and settling can select particles even at a simple inlet [[3]](#fuks-inlet "Fuks (1958 translation) · §32, pp. 178–181 · Inertia and settling at an intake."). Since the filter records only the final mass, its ratio cannot separate aspiration at the entrance from transmission after entry.

<a id="theory-3.4.3-p4"></a>
Lee and colleagues fitted a curve to each sampler’s filter ratios. We added parentheses to the printed equations to reproduce the falling curves and the reported 50% cuts of 4.2 µm for the modified sampler and 4.1 µm for the unmodified one [[2]](#lee-cyclone "Lee et al. (2011) · p. 533, Fig. 7A and Eqs. 1–2 · The printed fits require our grouping to recover the stated cuts."). At a cut the downstream filter receives half the reference mass after any duty correction. At 4.08 µm the fits give about 56% and 52% of the reference mass. Applying those ratios to our spheres assumes they behave like the test aerosol at equal aerodynamic diameter.

<a id="theory-3.4.3-p5"></a>
For wind speeds below 4 m s⁻¹, the respirable convention gives samplers a target based on the fraction of ambient particles that can reach the alveolar region deep in the lungs [[4]](#hinds-sampling "Hinds (1999) · pp. 250–251, Table 11.5 · Respirable sampling criterion and its distinction from deposition."). To compare the curves, assume matched sample volumes and tracer recovery, with an unbiased horizontal reference at each size. All three cuts lie near 4 µm. Which curves fall faster?

<a id="theory-3.4.3-fig1"></a>
![Both cyclone fits fall more steeply than the respirable convention. At 3 µm the fits give 87% each and the convention gives 74%. At 5 µm the fits give 20% and 15% and the convention gives 30%.](../../images/equivalent-diameters/response.svg)

**Figure 3.4.3.1.** The modified (solid) and unmodified (dash-dot) cyclone fits give penetration relative to the reference filter. The dashed convention uses ambient particles. Open circles mark 50% cuts. Bars show the larger gap from the convention at each marked size. Paired values give the modified cyclone first. We plot fits between the smallest and largest mean test sizes, 2.12 and 5.89 µm. Near 4 µm, the unmodified sampler’s points that we could distinguish in Lee’s Figure 7A span roughly 28–71%. Overlapping points are omitted. This range is not a confidence interval. The fits alone cannot establish a pump effect.

<a id="theory-3.4.3-p6"></a>
Both fits fall more steeply than the target. At 3 µm they give 87% against 74%. At 4 µm they still run high, at 60% and 56% against 50%. At 5 µm they give just 20% and 15% against 30%. For a cloud with mass concentrated at one size, moving that size from 4 to 5 µm reverses the sign of the fitted error relative to the target. For a mixture, multiply the mass at each size by its own response before adding.

<details class="theory-proof">
<summary>Show full derivation · Check the cyclone fits and the respirable convention</summary>

<a id="theory-3.4.3-p7"></a>
Let $q$ be $D_a$ divided by 1 µm, a dimensionless size coordinate. Lee’s horizontal axis is logarithmic, but the logistic fits take $q$ itself. Divide the published percentages by 100 to get the modified and unmodified penetration ratios $P_1$ and $P_2$ [[2]](#lee-cyclone "Lee et al. (2011) · pp. 531–533, Eqs. 1–2 and Fig. 7A · Selected pair, pooled duty cycles and fitted coefficients.").

<a id="theory-3.4.3-eq1" tabindex="-1"></a>
[Equation 3.4.3.1](#theory-3.4.3-eq1) · Regrouped fits

$$
\begin{aligned}
P_1 &= \frac{0.9444}{1+\exp\left(\frac{q-4.29}{0.53}\right)},\\
P_2 &= \frac{0.9520}{1+\exp\left(\frac{q-4.18}{0.49}\right)}.
\end{aligned}
$$

<a id="theory-3.4.3-p8"></a>
As printed, the first exponent is $-(q-4.29/(-0.53))$. That gives nearly 94% at both 3 and 5 µm. With our grouping, setting $P_1=0.5$ gives $q=4.29+0.53\ln(2\times0.9444-1)$, or 4.23. The same calculation for $P_2$ gives 4.13. The parameters 4.29 and 4.18 mark half the fitted plateaus, about 47% and 48% of the reference.

<a id="theory-3.4.3-p9"></a>
The authors selected two similar units from six. They tested ammonium fluorescein at five mean aerodynamic diameters and pooled eight nonzero duty cycles for the modified sampler. Our values at 3, 4 and 5 µm come from the fits near the tested means of 2.98, 3.98 and 4.96 µm. The paper gives no cut point intervals to tell whether the 0.1 µm difference is significant.

<a id="theory-3.4.3-p10"></a>
For the convention, set $u=\ln q$ and let $\Phi$ be the standard normal cumulative distribution function. For wind speeds below 4 m s⁻¹, multiply the inhalable fraction $I$ by the fraction $S$ of inhaled particles that can reach the alveolar region. Their product $F$ is Hinds’s respirable fraction relative to ambient air [[4]](#hinds-sampling "Hinds (1999) · pp. 246, 250–251, Eqs. 11.7, 11.10–11.11 and Table 11.5 · Inhalable fraction and normal tail.").

<a id="theory-3.4.3-eq2" tabindex="-1"></a>
[Equation 3.4.3.2](#theory-3.4.3-eq2) · Respirable convention

$$
\begin{aligned}
I &= (1+\exp(-0.06q))/2,\\
S &= 1-\Phi(2.466u-3.568),\\
F &= I S.
\end{aligned}
$$

<a id="theory-3.4.3-p11"></a>
At 4 µm the product is $0.893\times0.559\approx0.50$. If we start with inhaled particles alone, $S$ reaches 0.50 at 4.25 µm. The denominator changes the cut point.

</details>

### Does reaching an air sac mean depositing there?

<a id="theory-3.4.3-p12"></a>
A particle can reach an air sac and leave on the next breath out. At 4 µm the convention assigns about 50% of ambient particles to the respirable fraction. A separate model puts alveolar deposition at about 7%. Both percentages start with the particles in a volume of surrounding air equal to the volume breathed in [[4]](#hinds-sampling "Hinds (1999) · pp. 243–246 and 251, Eqs. 11.4 and 11.6 · Alveolar deposition, ambient basis and potential penetration.").

<a id="theory-3.4.3-p13"></a>
For this comparison take one size of sphere at a time, with density 1000 kg m⁻³ at standard conditions. Hinds fitted predictions from the International Commission on Radiological Protection model, averaging adult male and female results for sitting, light exercise and heavy exercise. The fit already includes inhalability. These averages cannot predict deposition for an individual.

| Fraction of ambient particles | 3 µm | 4 µm | 5 µm |
| --- | ---: | ---: | ---: |
| Respirable convention | 74% | 50% | 30% |
| Modeled alveolar deposition | 10% | 7% | 6% |

<details class="theory-proof">
<summary>Show full derivation · Calculate alveolar deposition on the ambient basis</summary>

<a id="theory-3.4.3-p14"></a>
For these spheres physical and aerodynamic diameter coincide. With $q$ again equal to $D_a$ divided by 1 µm and $u=\ln q$, write the two exponential terms of Hinds’s fit as $H_1$ and $H_2$. Their weighted sum gives the alveolar deposition fraction $G$ after scaling by $0.0155/q$ [[4]](#hinds-sampling "Hinds (1999) · pp. 243–245, Table 11.3, Eqs. 11.2 and 11.4 and following text · Model averaging, coefficients, embedded inhalability and fit accuracy.").

<a id="theory-3.4.3-eq3" tabindex="-1"></a>
[Equation 3.4.3.3](#theory-3.4.3-eq3) · Alveolar deposition

$$
\begin{aligned}
H_1 &= \exp[-0.416(u+2.84)^2],\\
H_2 &= \exp[-0.482(u-1.362)^2],\\
G &= \frac{0.0155}{q}(H_1+19.11H_2).
\end{aligned}
$$

<a id="theory-3.4.3-p15"></a>
At 4 µm, $u=\ln 4$ gives $G=0.074$. The model’s own inhalable fraction is $0.5+0.5/(1+0.00076q^{2.8})$, or 0.982 here. Among particles entering the nose or mouth the fraction deposited is therefore $0.074/0.982\approx0.075$. Multiplying by the convention’s inhalable fraction would count entry twice and mix two intake models. Hinds reports agreement within 0.03 in absolute fraction over 0.001–100 µm between the fit and the model it approximates. This checks the approximation alone.

</details>

<a id="theory-3.4.3-p16"></a>
A filter and an air sac retain different fractions. A counter has a third response, the chance of recording a particle. The cyclone fits stop far above our 100 and 151.74 nm spheres. To predict a count for that pair, what weight should we give each size?

<a id="theory-3.4.4"></a>
## 3.4.4 Instrument response and size inversion

<a id="theory-3.4.4-p1"></a>
Return to the mobility classifier and put a counter at its outlet. A larger particle with more charges can share a single-charge diameter with a smaller one, so that diameter is ambiguous for a mobility channel [[5]](#petters "Petters (2021) · §2.3, p. 7913 · Apparent +1 mobility diameter shared by particles of different size and charge."). To see what a count can tell us, run the measurement forward. Start with a population and predict the count.

<a id="theory-3.4.4-p2"></a>
Let $n(D)$ be the [number concentration per unit physical diameter](size-distributions.md#theory-3.1.1-p1), in m⁻⁴. Channel $j$ samples air at flow $Q$, in m³ s⁻¹, for a time $t$, in s. Its response $R_j(D)$ is the average probability that a particle of diameter $D$ in the sampled air is counted. The expected count $y_j$ adds the contributions from every size. Petters writes the response of a mobility classifier as such an integral, summed over charge states [[5]](#petters "Petters (2021) · §2.3, p. 7913, and Eq. 10, p. 7914 · Response integral over size, with transfer, charge fraction and penetration for each charge.").

<a id="theory-3.4.4-eq1"></a>
[Equation 3.4.4.1](#theory-3.4.4-eq1) · From a population to an expected count

$$
\begin{aligned}
y_j &= Qt\int_0^\infty R_j(D)\,n(D)\,dD,\\
R_j(D) &= T(D)\,\eta(D)\sum_z f_z(D)\,K_j(D,z).
\end{aligned}
$$

<a id="theory-3.4.4-p3"></a>
Four dimensionless factors make up the response. The inlet transmits a fraction $T$. A fraction $f_z$ of the particles at each size carries charge $z$, the classifier passes a fraction $K_j$ of them after its internal losses, and the detector counts a fraction $\eta$ of those that arrive. We add the separate inlet and detector factors to the classifier model. Assume a steady dry population and flow, a representative sample with losses only, and no two particles counted as one. Sizes stay fixed. Inlet and detector efficiencies depend only on size. At each size the charge fractions sum to one, including neutral particles. [Deposition in the airways](#theory-3.4.3) happens to inhaled particles and does not belong in this product.

### What does a bin average hide?

<a id="theory-3.4.4-p4"></a>
Divide the diameters into [bins](modes-moments.md#theory-3.2). Bin $i$ holds a number concentration $N_i$, in m⁻³. Its weight $A_{ji}$ is the average response of the particles in it, so the denominator is $N_i$.

<a id="theory-3.4.4-eq2"></a>
[Equation 3.4.4.2](#theory-3.4.4-eq2) · Counts from finite bins

$$
\begin{aligned}
y_j &= Qt\sum_i A_{ji}N_i,\\
A_{ji} &= \frac{1}{N_i}\int_{\mathrm{bin}\ i}R_j(D)\,n(D)\,dD
\qquad(N_i>0).
\end{aligned}
$$

<a id="theory-3.4.4-p5"></a>
The weight belongs to the channel alone only if its response is constant across the bin. Otherwise it also depends on how the particles are spread within the bin. Let a response rise linearly from 0 at the lower edge to 1 at the upper edge. A flat spectrum gives a weight of 1/2. A spectrum that falls linearly to zero at the upper edge gives 1/3. The same number of particles produces two different counts. Use narrow bins or state the assumed spectrum inside them.

<details class="theory-proof">
<summary>Show full derivation · Splitting the integral and averaging a ramp</summary>

<a id="theory-3.4.4-p6"></a>
Let the bins cover every size that the channel can count, without overlap. The integral is then a sum over bins. Omit empty bins. Multiply and divide each remaining term by $N_i=\int_{\mathrm{bin}\ i}n\,dD$.

<a id="theory-3.4.4-eq3" tabindex="-1"></a>
[Equation 3.4.4.3](#theory-3.4.4-eq3) · One term for each bin

$$
\begin{aligned}
y_j &= Qt\sum_i\int_{\mathrm{bin}\ i}R_j\,n\,dD\\
&= Qt\sum_i\left(\frac{1}{N_i}\int_{\mathrm{bin}\ i}R_j\,n\,dD\right)N_i .
\end{aligned}
$$

<a id="theory-3.4.4-p7"></a>
The bracket is $A_{ji}$. An empty bin contributes nothing and has no measured average, so its weight can be left unspecified in the forward calculation. If $R_j$ is constant in the bin, it leaves the integral and equals $A_{ji}$ for every spectrum. For the ramp, let $s$ run from 0 to 1 across the bin, so the response is $s$. The flat spectrum gives $\int_0^1s\,ds=1/2$. The falling one, normalized to one, is $2(1-s)$ and gives $\int_0^12s(1-s)\,ds=1/3$.

</details>

### Can two populations give one count?

<a id="theory-3.4.4-p8"></a>
Return to the 100 and 151.74 nm pair and choose channels with constant response inside each bin. Bin 1 runs from 95 to 105 nm and every particle in it carries +1. Bin 2 runs from 143.6 to 159.9 nm and every particle carries +2. We calculate with the exact +2 partners of 95 and 105 nm and round the edges here. Both bins fill the same range of single-charge diameters. Both have density 1000 kg m⁻³. These populations and charges are invented. Real samples carry a [mix of charge states](electrical-mobility.md#theory-3.6.1-p2) at each size.

<a id="theory-3.4.4-p9"></a>
Channel 1 passes that whole range with unit probability. Its weights are (1, 1). In 10 cm³ of air, concentrations of (2, 0) and (0, 2) cm⁻³ both give 20 expected counts. Now try the mixtures in the graph. A has 80 small and 20 large spheres per cm³. B has 20 small and 80 large. Each gives 1000 counts. Counting for longer sharpens the total and leaves the split unknown.

<a id="theory-3.4.4-p10"></a>
Channel 2 must treat the bins differently. Suppose it samples an equal volume of the same air and passes only particles that settle more slowly than 1.2 µm s⁻¹. Bin 1 settles at 0.81 to 0.93 µm s⁻¹ and bin 2 at 1.41 to 1.64 µm s⁻¹, so the weights are (1, 0). Now the two counts determine both bins.

<a id="theory-3.4.4-eq4"></a>
[Equation 3.4.4.4](#theory-3.4.4-eq4) · Two channels, two bins

$$
\begin{aligned}
y_1 &= Qt\,(N_1+N_2),\\
y_2 &= Qt\,N_1,\\
N_1 &= \frac{y_2}{Qt},\qquad N_2=\frac{y_1-y_2}{Qt}.
\end{aligned}
$$

| Mix $(N_1,N_2)$ (cm⁻³) | Expected count 1 | Expected count 2 |
| --- | ---: | ---: |
| A (80, 20) | 1000 | 800 |
| B (20, 80) | 1000 | 200 |

<a id="theory-3.4.4-p11"></a>
This settling channel is a thought experiment. Over one second a 100 nm sphere settles 0.87 µm, while [Brownian motion](brownian-motion.md#theory-3.5.2-eq1) gives a [root mean square spread of 37 µm](electrical-mobility.md#theory-3.6.3-p16) along the same axis at 293.15 K. Section 3.6 describes [recharging and measuring mobility again](electrical-mobility.md#theory-3.6.3-p17) for a different pair, 169 and 265.2 nm. To separate our bins that way, the new charge fractions and classifier settings would have to give the bins different weights.

### What if both channels weight the bins in the same ratio?

<a id="theory-3.4.4-p12"></a>
Return to the ideal mobility and settling channels. Change only the density in bin 2 to 572 kg m⁻³. They now settle at 0.81 to 0.94 µm s⁻¹ and pass the second channel too. Its weights become (1, 1), and A and B each give 1000 counts in both channels. Two measurements have become one measurement made twice. A weaker channel with weights (0.5, 0.5) fails in the same way, because it halves both bins. The second channel must change the **ratio** of the weights.

<details class="theory-proof">
<summary>Show full derivation · When two counts determine two bins</summary>

<a id="theory-3.4.4-p13"></a>
Write [Equation 3.4.4.2](#theory-3.4.4-eq2) for two channels that sample equal volumes. Subtract $A_{21}y_1$ from $A_{11}y_2$ to eliminate $N_1$.

<a id="theory-3.4.4-eq5" tabindex="-1"></a>
[Equation 3.4.4.5](#theory-3.4.4-eq5) · The condition for one answer

$$
\begin{aligned}
A_{11}y_2-A_{21}y_1 &= Qt\,(A_{11}A_{22}-A_{12}A_{21})\,N_2,\\
A_{11}A_{22} &\neq A_{12}A_{21}.
\end{aligned}
$$

<a id="theory-3.4.4-p14"></a>
If the products are equal, the weights are proportional and $N_2$ drops out. For (1, 1) and (1, 0) the bracket is −1 and we recover [Equation 3.4.4.4](#theory-3.4.4-eq4). For weights (1, 1) and (1, 0.99) it is only −0.01. One extra count in channel 2 then shifts $N_2$ down by 10 cm⁻³, compared with 0.1 cm⁻³ for (1, 0). An answer can exist and still be too sensitive to use.

</details>

<a id="theory-3.4.4-p15"></a>
Two independent responses with known weights recover two bin totals in the absence of noise. Nearly proportional responses amplify counting errors. Even ideal counts do not recover the shape of $n(D)$ inside a bin or a spectrum with many bins. Finding a size distribution from counts, called inversion, requires enough independent responses or additional assumptions. For electrical mobility measurements, the weights also depend on the charge fractions [[5]](#petters "Petters (2021) · Eqs. 11–12, p. 7915 · Response as a matrix acting on the size distribution, summed over charge.").

> Name the property before the diameter. Our dense sphere is 2 µm by volume and mobility and 4.08 µm by settling in ordinary air. One count fixes a weighted sum of the bins. A second channel helps only if it weights the bins in a different ratio, and that depends on what we know about density and charge.

<a id="theory-3.4.4-p16"></a>
[Section 3.6](electrical-mobility.md#theory-3.6.3-p19) asks what diameter we measure when two groups drift together and we report 100 nm for both. It is a single-charge diameter. It equals the mobility diameter for the first group and misses it for the second. In our example, the charges are known. To find both amounts we still need a second, independent response. How do real classifiers combine many channels into a size distribution? [Section III.1.3](../measurements/mobility-scans.md#theory-10.7.2-p2) starts with two counts and asks which sizes each can resolve. First return to the settling channel. Even identical spheres spread out as they fall. [Section 3.5](brownian-motion.md#theory-3.5-p1) asks how wide that spread becomes.

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="decarlo"></a>
[1] Peter F. DeCarlo, Jay G. Slowik, Douglas R. Worsnop, Paul Davidovits and Jose L. Jimenez (2004). *Particle Morphology and Density Characterization by Combined Mobility and Aerodynamic Diameter Measurements. Part 1: Theory*. Aerosol Science and Technology 38, 1185–1205. [DOI 10.1080/027868290903907](https://doi.org/10.1080/027868290903907). [Author copy](https://cires1.colorado.edu/jimenez/Papers/DeCarlo_AST_2004_Published.pdf). P. 1187, Eq. 5, p. 1190, Eqs. 24–25, p. 1191, Eqs. 26–29, and p. 1192, Fig. 3 and Eq. 31. Return to [equal volume](#theory-3.4.1-p2), [equal settling speed](#theory-3.4.2-p1), [the limits at low pressure](#theory-3.4.2-p9) or [equal mobility](#theory-3.4.2-p10).

<a id="lee-cyclone"></a>
[2] Larry A. Lee, Eun Gyung Lee, Taekhee Lee, Seung Won Kim, James E. Slaven and Martin Harper (2011). *Size-selective sampling of particulates using a physiologic sampling pump*. Journal of Environmental Monitoring 13, 527–535. [DOI 10.1039/C0EM00445F](https://doi.org/10.1039/C0EM00445F). Pp. 531–533, Figs. 5 and 7A, Eqs. 1–2. Return to [the chamber experiment](#theory-3.4.3-p2), [the corrected grouping](#theory-3.4.3-p4) or [the fitted curves](#theory-3.4.3-p7).

<a id="fuks-inlet"></a>
[3] N. A. Fuks (1958). *The Mechanics of Aerosols*. Translated by E. Lachowicz from the 1955 original, CWL Special Publication 4-U. [DTIC AD0227876](https://archive.org/download/DTIC_AD0227876/DTIC_AD0227876.pdf). §32, pp. 178–181. Return to [selection at the inlet](#theory-3.4.3-p3).

<a id="hinds-sampling"></a>
[4] William C. Hinds (1999). *Aerosol Technology: Properties, Behavior, and Measurement of Airborne Particles*. 2nd ed., Wiley. [Chapter 11](https://ftp.cdc.gov/pub/Documents/OEL/02.%20Kuempel/References/Hinds_1999-Aerosol%20technology.pdf). Pp. 243–246 and 250–251, Tables 11.3 and 11.5, Eqs. 11.2, 11.4, 11.6–11.7 and 11.10–11.11. Return to [the sampling target](#theory-3.4.3-p5), [its two factors](#theory-3.4.3-p10), [the ambient comparison](#theory-3.4.3-p12) or [the deposition fit](#theory-3.4.3-p14).

<a id="petters"></a>
[5] Markus D. Petters (2021). *Revisiting matrix-based inversion of scanning mobility particle sizer (SMPS) and humidified tandem differential mobility analyzer (HTDMA) data*. Atmospheric Measurement Techniques 14, 7909–7928. [DOI 10.5194/amt-14-7909-2021](https://doi.org/10.5194/amt-14-7909-2021). §2.3, p. 7913, Eq. 10, p. 7914, and Eqs. 11–12, p. 7915. Return to [the shared diameter](#theory-3.4.4-p1), [the response integral](#theory-3.4.4-p2) or [the matrix](#theory-3.4.4-p15).

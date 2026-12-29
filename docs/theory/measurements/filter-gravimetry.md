---
theorySection: true
theorySymbols:
  D: diameter@theory-10.12.1-p1
  a: local-aerodynamic-subscript@theory-10.12.1-p1
  P: local-separator-penetration@theory-10.12.1-p2
  M: local-cumulative-mass-concentration@theory-10.12.1-p2
  c: local-mass-concentration@theory-10.12.1-p2
  j: local-mode-index@theory-10.12.1-p5
  G: local-geometric-standard-deviation@theory-10.12.1-p5
  Φ: local-standard-normal-cdf@theory-10.12.1-p5
  m: local-filter-mass@theory-10.12.1-p9
  V: local-sampled-air-volume@theory-10.12.1-p9
  Q: local-sampler-flow@theory-10.12.1-p9
  t: local-sampling-time@theory-10.12.1-p9
  p: local-air-pressure@theory-10.12.1-p11
  T: local-temperature@theory-10.12.1-p11
  κ: local-hygroscopicity-parameter@theory-10.12.2-p6
  ρ: local-density@theory-10.12.2-p9
  h: local-relative-humidity-fraction@theory-10.12.2-p5
  s: local-salt-percentage-of-solution-mass@theory-10.12.2-p5
  K: local-dissociation-pressure-product@theory-10.12.2-p16
  W: local-ammonium-nitrate-molar-mass@theory-10.12.2-p16
  R: local-molar-gas-constant@theory-10.12.2-p16
  σ: local-standard-uncertainty@theory-10.12.2-p27
description: Follow one day of fine particles from the air to the balance, then calculate how the size cut, the air volume, retained water and evaporated nitrate change the reported mass.
---

# 10.12 Filter gravimetry and reference particulate mass

<a id="theory-10.12"></a>
<a id="theory-10.12-fig1"></a>
![Two identical loaded filters stand on scales. The one that was never dried weighs more than the one dried first because it still holds water. A thin dotted layer of adsorbed vapour is the same on both. Dashed outlines above both mark material that evaporated before weighing.](../../images/filter-gravimetry/toc.svg)

<a id="theory-10.12-p1"></a>
What contributes to the mass on a conditioned filter, one that has rested in a room of controlled humidity before weighing? Gravimetry means measuring by weighing. Here we weigh a filter before and after air has been drawn through it. Take a calculated example. In one day 392 µg of fine particles reach the filter, made up of 120 µg of ammonium sulfate, 92 µg of ammonium nitrate and 180 µg of other dry material. Ammonium nitrate can evaporate from a filter. If all of it does, 300 µg of dry particles remain. At 40% relative humidity (RH) that remaining deposit weighs 300 µg if the sulfate has crystallized. It weighs about 335 µg if all the sulfate is still a concentrated solution, which holds 35 µg of water. Neither reading shows the 92 µg of nitrate that arrived and left. A reference mass is therefore the result of an agreed procedure, not the true mass in the air. The inlet, the entry that admits the air and removes particles above the size cut, decides which particles count, the flow meter decides how much air they came from, and the weighing room sets the humidity at which they are weighed. If you start with a size distribution instead, see [how a diameter error carries into volume](electrical-and-optical-sizing.md#theory-10.2.4-p15).

## Knowledge graph

<a id="theory-10.12-fig2"></a>
<img src="../../images/filter-gravimetry/graph.svg" width="510" alt="Map titled What does a filter’s mass include? The sampler defines what arrives. Airflow at 16.7 L per minute sets the cut of a size-selective inlet, 50% at 2.5 µm aerodynamic diameter, and gives the volume for the reported concentration. One filter reads 16.3 µg per cubic metre on actual volume at 83 kPa and 283 K, and 18.9 on reference volume at 101.3 kPa and 25 °C. The inlet selects which particles reach the filter. There, nonvolatile matter stays, nitrate and organics can evaporate, more when warm, water is kept or lost by humidity history, and vapour adsorbs on the medium. The bar of what the balance weighs leaves out the lost part and takes in the water and the vapour, so the mass weighed differs from the mass in air. The weighing room fixes the humidity. Conditioning at 30–40% RH and 20–23 °C for 24 hours or longer fixes the humidity for the water and cannot restore losses. A field blank checks some gains of vapour, cannot see losses and is not subtracted in the US reference method." />

<a id="theory-10.12-p2"></a>
Start with *Airflow*, because it acts twice. It sets which particles pass the inlet, and it gives the air volume that we divide by. The *Reported concentration* box shows the second effect. One filter at a mountain site reads 16.3 µg m⁻³ on the air volume measured there, and 18.9 on the volume the same air would fill at 25 °C and 101.3 kPa. Both hold only if nothing is lost and no water is weighed. The central box says why that is a large *if*: *Mass weighed ≠ mass in air*. Some nitrate and organics evaporate, while water and vapour add to what the balance weighs. *Conditioning* fixes the humidity of the weighing, but whether the particles still hold water depends on how dry or damp they were before. It cannot bring back what evaporated. A *Field blank* is a filter that makes the trip with no air drawn through it. It picks up some of the vapour that sticks to the filter itself, and it is blind to the losses. Which particles reached the filter in the first place?

<a id="theory-10.12.1"></a>
## 10.12.1 PM fractions and sampled volume

<a id="theory-10.12.1-p1"></a>
**Particulate matter** (PM) is reported as particle mass per volume of air. PM₂.₅ is often described as the part from particles smaller than 2.5 µm. A real inlet does not cut that sharply. The part of it that sorts by size, the separator, passes nearly all the small particles, few of the large ones and a changing share in between. The size that matters is the **aerodynamic diameter** $D_a$, in m. It is the diameter of a sphere of density 1000 kg m⁻³ that settles as fast as the particle does in the same air. [Section 3.4](../properties/equivalent-diameters.md#theory-3.4.2-p1) shows how to calculate it. The subscript $a$ stands for aerodynamic.

<a id="theory-10.12.1-p2"></a>
The **penetration** $P(D_a)$ is the fraction of particles of that size that the separator lets through to the filter. The cut diameter $D_{50}$ is the size at which $P=0.5$. Let $M(D_a)$ be the mass of particles per volume of air, in kg m⁻³, with aerodynamic diameters up to $D_a$. Its slope $dM/d\ln D_a$ tells us how much mass lies in each small step of $\ln D_a$. Multiply each step's mass by its penetration and add. The result is the mass concentration $c_{\mathrm{PM}}$ that the separator selects, in kg m⁻³. Here penetration describes the separator. The [penetration of a filter](../clouds/particle-capture-filtration.md#theory-6.7.2-p2) describes what gets through the material downstream.

<a id="theory-10.12.1-eq1"></a>
[Equation 10.12.1.1](#theory-10.12.1-eq1)

$$
c_{\mathrm{PM}}=\int_0^\infty P(D_a)\,\frac{dM}{d\ln D_a}\,d\ln D_a .
$$

<a id="theory-10.12.1-p3"></a>
This assumes that the separator is the only place where particles are lost, that size alone decides whether a particle passes at the set flow, and that nothing bounces or evaporates. Now give the equation some air. Our invented aerosol holds 25 µg m⁻³ in two [lognormal modes](../properties/modes-moments.md#theory-3.2.2), bell-shaped peaks on a logarithmic size axis. The fine mode has 15 µg m⁻³ with a median diameter of 0.4 µm. The coarse mode has 10 µg m⁻³ with a median of 6 µm. In the figure, look at the two sides of the cut.

<a id="theory-10.12.1-fig1"></a>
![Mass per decade of aerodynamic diameter has a tall fine mode near 0.4 µm and a lower coarse mode near 6 µm. A penetration curve falls smoothly from 1 to 0 and crosses 0.5 at 2.5 µm, beside a dashed ideal step at the same size. The shaded area collected behind the smooth curve is 16.3 µg per cubic metre. The grey cross-hatched rejected area is 8.7.](../../images/filter-gravimetry/cut.svg)

**Figure 10.12.1.1.** The filter receives 16.3 of the 25 µg m⁻³, and the inlet rejects the grey cross-hatched rest. The left axis is mass per decade of aerodynamic diameter ($\log_{10}$). Equation 10.12.1.1 is written per unit of natural logarithm, so its slope is 2.3 times smaller, but the area is the same. The right axis is penetration. The fine and coarse modes have geometric standard deviations (GSD) of 2.0 and 2.2, the factors in diameter that span one standard deviation of $\ln D_a$. The smooth curve has $D_{50}=2.5$ µm. Its width $G_{\mathrm{cut}}$, the geometric standard deviation of the cut curve, is 1.2. It is an illustration and does not represent a particular certified sampler.

<a id="theory-10.12.1-p4"></a>
The answer is not 15 µg m⁻³. About 1.4 µg m⁻³ of the collected mass comes from the coarse mode, whose small end lies below the cut. An ideal step at 2.5 µm would collect 16.27 µg m⁻³ and the smooth curve collects 16.32. They nearly agree here because two errors cancel. The smooth curve lets in 0.24 µg m⁻³ from above the cut and turns away 0.20 from below it. With more coarse dust, the two would no longer balance.

<details class="theory-proof">
<summary>Show full derivation · A closed form for the collected mass</summary>

<a id="theory-10.12.1-p5"></a>
Start from [Equation 10.12.1.1](#theory-10.12.1-eq1) and give both the aerosol and the separator a lognormal shape. Label the modes with an index $j$. Mode $j$ holds mass concentration $c_j$ with median aerodynamic diameter $D_j$. Its geometric standard deviation $G_j$ is the factor in diameter that spans one standard deviation of $\ln D_a$. Let $\Phi$ be the standard normal cumulative distribution function. Describe the separator by a lognormal curve of width $G_{\mathrm{cut}}$.

<a id="theory-10.12.1-eq2" tabindex="-1"></a>
[Equation 10.12.1.2](#theory-10.12.1-eq2) · Lognormal modes behind a lognormal cut

$$
\begin{aligned}
P(D_a) &= \Phi\!\left[\frac{\ln(D_{50}/D_a)}{\ln G_{\mathrm{cut}}}\right],\\
c_{\mathrm{PM}} &= \sum_j c_j\,\Phi\!\left[\frac{\ln(D_{50}/D_j)}{\sqrt{\ln^2G_j+\ln^2G_{\mathrm{cut}}}}\right].
\end{aligned}
$$

<a id="theory-10.12.1-p6"></a>
To get the second line, draw $\ln D_a$ at random from the normal distribution of mode $j$. Draw a second, independent normal number for the size at which the separator turns the particle away, with mean $\ln D_{50}$ and standard deviation $\ln G_{\mathrm{cut}}$. The particle passes if the first number is below the second. Their difference is also normal, and its variance is the sum of the two variances. The probability that it is negative is the $\Phi$ in the sum. With $G_{\mathrm{cut}}=1.2$ the fine mode gives 14.92 and the coarse mode 1.40 µg m⁻³, a total of 16.32. As $G_{\mathrm{cut}}$ approaches 1 the cut becomes a step, and the total becomes 16.27.

</details>

### Is the cut exactly 2.5 µm?

<a id="theory-10.12.1-p7"></a>
Almost. The United States performance tests define an ideal PM₂.₅ sampler by a table of penetrations. The table gives 0.854 at 2.0 µm, 0.480 at 2.5 µm and 0.067 at 3.0 µm [[1]](#cfr53 "40 CFR Part 53, Subpart F, Table F-4 · Ideal sampler column · Fractional effectiveness at 2.0, 2.5 and 3.0 µm."). An empirical curve that Hinds gives for this convention falls to one half at 2.48 µm, and from its 16% and 84% points we calculate a width of 1.18 [[2]](#hinds "Hinds (1999) · p. 255, Eq. 11.20 · Fitted PM2.5 penetration curve. We solved it for the 50%, 16% and 84% points."). The width is the square root of the ratio of those two diameters. Our illustrative 1.2 is close to it.

### What does the flow control?

<a id="theory-10.12.1-p8"></a>
The cut belongs to a separator running at its design flow. The reference samplers draw 16.67 L min⁻¹, or 1 m³ h⁻¹, and must hold it within 5% over five-minute averages [[3]](#cfr50 "40 CFR Part 50, Appendix L · §§7.4.1 and 7.4.3 · Design flow and its allowed variation."). Suppose the flow runs 5% low. The cut shifts from 2.50 to 2.56 µm, which lets our aerosol deliver 0.5% more mass per volume of air, and the sampler draws 5% less air, which brings 5% less mass. If we still divide by the design volume, the two together make the reported concentration 4.5% low.

### Why does the cut move?

<a id="theory-10.12.1-p16"></a>
In a simple impactor, a jet turns sharply and particles with too much inertia fail to follow. The Stokes number measures that inertia and grows as flow times diameter squared. If the cut falls at a fixed Stokes number, with the geometry and the slip correction (for the reduced drag on small particles) held fixed, the cut diameter varies as the inverse square root of the flow. A [cyclone](impactors-cyclones-and-electrical-collection-stages.md#theory-10.9.1-p5), which spins the air to throw particles outward, follows its own measured law.

### How do we turn a mass into a concentration?

<a id="theory-10.12.1-p9"></a>
Weigh the filter before and after sampling. The gain in mass is $\Delta m=m_{\mathrm{post}}-m_{\mathrm{pre}}$, in kg. The sampled volume $V_{\mathrm{act}}$, in m³, is the flow $Q$, in m³ s⁻¹, added up over the sampling time $t$, in s. The label *act* means **actual**, measured at the temperature and pressure of the outside air. The procedure of the United States Environmental Protection Agency (EPA) divides one by the other [[4]](#epa-qa "U.S. EPA (2016) · §12.1, Table 12-1, Eqs. 12-1 to 12-3 · Sampled volume, net mass and concentration."),

<a id="theory-10.12.1-eq3"></a>
[Equation 10.12.1.3](#theory-10.12.1-eq3)

$$
c=\frac{\Delta m}{V_{\mathrm{act}}},\qquad
V_{\mathrm{act}}=\int Q\,dt .
$$

<a id="theory-10.12.1-p10"></a>
The procedure divides 434 µg by 23.5 m³ to get 18.5 µg m⁻³ [[4]](#epa-qa "U.S. EPA (2016) · §12.2, PDF p. 140 · Worked concentration."). In our example, 24 hours at 16.67 L min⁻¹ draws 24.0 m³. The air holds 16.32 µg m⁻³ behind the cut, so 392 µg reaches the filter. That is the mass that arrived, not a weighing. $\Delta m$ is always the weighed gain, and it equals 392 µg only if nothing is lost and no water, vapour or handling error is weighed. We choose what this deposit is made of and follow it for the rest of the section.

| Material reaching the filter | Mass (µg) | Share |
| --- | ---: | ---: |
| Ammonium sulfate | 120 | 31% |
| Ammonium nitrate | 92 | 23% |
| Everything else, assumed dry and nonvolatile | 180 | 46% |
| Total | 392 | 100% |

### Which cubic metre?

<a id="theory-10.12.1-p11"></a>
Air expands when it is warmed or when the pressure drops, so a cubic metre at a mountain site holds fewer molecules than one at sea level. Let $p$ be the pressure in Pa and $T$ the temperature in K of the outside air. The same molecules at a reference state $(p_{\mathrm{ref}},T_{\mathrm{ref}})$ would fill a volume $V_{\mathrm{ref}}$. For an ideal gas $pV/T$ stays fixed. The mass on the filter does not depend on how we count the air, so the concentrations $c_{\mathrm{act}}$ and $c_{\mathrm{ref}}$ on the two volumes vary inversely with them.

<a id="theory-10.12.1-eq4"></a>
[Equation 10.12.1.4](#theory-10.12.1-eq4)

$$
\frac{V_{\mathrm{ref}}}{V_{\mathrm{act}}}=\frac{p}{p_{\mathrm{ref}}}\,\frac{T_{\mathrm{ref}}}{T},
\qquad
\frac{c_{\mathrm{ref}}}{c_{\mathrm{act}}}=\frac{V_{\mathrm{act}}}{V_{\mathrm{ref}}} .
$$

<a id="theory-10.12.1-p12"></a>
Take our sampler to a site at 83 kPa and 283 K and let it draw the same 24.0 m³ of the same 16.32 µg m⁻³. The program below repeats the size cut, fills the filter and converts the volume. The conversion is [Equation 10.12.1.4](#theory-10.12.1-eq4), written as it stands.

```python
import numpy as np
import particula as par
from scipy.stats import norm

# Two mass modes: median aerodynamic diameter (m), GSD, mass (kg/m^3)
median_diameter = np.array([0.4e-6, 6.0e-6])
geometric_standard_deviation = np.array([2.0, 2.2])
mode_mass = np.array([15e-9, 10e-9])

# Illustrative separator: 50% cut (m) and curve width
cut_diameter = 2.5e-6
cut_width = 1.2

diameter = np.geomspace(1e-9, 1e-3, 4001)  # aerodynamic, m
# Pass mode masses as the amounts to get mass per unit diameter.
mass_per_diameter = par.particles.get_lognormal_pdf_distribution(
    x_values=diameter,
    mode=median_diameter,
    geometric_standard_deviation=geometric_standard_deviation,
    number_of_particles=mode_mass,
)
penetration = norm.cdf(np.log(cut_diameter / diameter) / np.log(cut_width))
fraction_mass = np.trapezoid(penetration * mass_per_diameter, diameter)

sampled_volume = 16.67e-3 * 1440  # m^3, at the temperature and pressure outside
deposit = fraction_mass * sampled_volume  # kg

# Pressure (Pa) and temperature (K) of the outside air and the reference
site_pressure, site_temperature = 83000.0, 283.0
reference_pressure, reference_temperature = 101325.0, 298.15
reference_volume = (
    sampled_volume
    * (site_pressure / reference_pressure)
    * (reference_temperature / site_temperature)
)

print(f"PM2.5 in the air: {fraction_mass * 1e9:.2f} µg/m^3")
print(f"reaching the filter: {deposit * 1e9:.1f} µg")
print(f"actual volume: {sampled_volume:.2f} m^3")
print(f"reference volume: {reference_volume:.2f} m^3")
print(f"on reference volume: {deposit / reference_volume * 1e9:.2f} µg/m^3")
```

<a id="theory-10.12.1-p13"></a>
It prints 16.32 µg m⁻³, 391.7 µg, 24.00 m³, 20.72 m³ and 18.91 µg m⁻³. Keep the size grid far wider than both modes. The function scales each mode to its full amount on whatever grid it receives, so a grid that stopped at 2.5 µm would squeeze all 10 µg m⁻³ of the coarse mode below the cut.

| Volume used | $T$, $p$ | Volume (m³) | 392 µg ÷ volume (µg m⁻³) |
| --- | --- | ---: | ---: |
| Actual | 283 K, 83 kPa | 24.0 | 16.3 |
| Reference at 25 °C | 298.15 K, 101.325 kPa | 20.7 | 18.9 |
| Reference at 0 °C | 273.15 K, 101.325 kPa | 19.0 | 20.6 |

<a id="theory-10.12.1-p14"></a>
One filter and one parcel of air give 16.3, 18.9 or 20.6 µg m⁻³. These are the values reported if nothing is lost and no water is weighed. United States rules report PM₂.₅ on the actual volume when comparing it with the air-quality limit, while many other pollutants are corrected to 25 °C and 760 mmHg [[3]](#cfr50 "40 CFR §50.3 and Part 50, Appendix L, §§2.2 and 12.1 · Reference conditions and the PM2.5 exception."). A reference state is often called *standard conditions*. That name does not settle the matter, because the two reference states in the table give volumes that differ by 9%. Print $T$ and $p$ beside the number.

<a id="theory-10.12.1-p15"></a>
We now know what reached the filter and how much air carried it. The balance never sees the 392 µg directly. It sees whatever is on the filter on weighing day. What has changed by then?

<a id="theory-10.12.2"></a>
## 10.12.2 Conditioning, blanks and volatility

<a id="theory-10.12.2-p1"></a>
Before each weighing, the filter rests in a controlled room until it settles into equilibrium with the air there. This is **conditioning**. The United States reference method, the procedure that defines PM₂.₅ mass for regulation, sets a mean of 20–23 °C and 30–40% RH, with an exception for very dry sites, for at least 24 hours [[3]](#cfr50 "40 CFR Part 50, Appendix L · §8.2 · Conditioning temperature, humidity and time."). What does the second weighing include that the first did not? Add up everything that can change the filter between them, with every mass in kg.

<a id="theory-10.12.2-eq1"></a>
[Equation 10.12.2.1](#theory-10.12.2-eq1)

$$
\begin{aligned}
\Delta m &= m_{\mathrm{fixed}}+(m_{\mathrm{semi}}-m_{\mathrm{lost}})\\
&\quad+m_{\mathrm{water}}+m_{\mathrm{vapour}}+m_{\mathrm{hand}} .
\end{aligned}
$$

<a id="theory-10.12.2-p2"></a>
The first term is the dry particle mass that does not evaporate. Next comes the **[semivolatile](../thermodynamics/organic-partitioning.md#theory-4.3.2-p1)** material that arrived, which can evaporate at ordinary temperatures, less the part that did. For our filter $m_{\mathrm{fixed}}+m_{\mathrm{semi}}=392$ µg, everything that arrived. Ammonium nitrate and some organics belong here. Then come the water held by the particles, the vapour taken up by the filter itself and the handling term $m_{\mathrm{hand}}$. That last term is the net effect of contamination, of particles that fall off, and of any drift of the filter or balance between the two weighings, so it can be negative. The balance gives only the sum.

| Term | Our filter | What controls it |
| --- | ---: | --- |
| $m_{\mathrm{fixed}}$ | 120 + 180 = 300 µg | Air, inlet and flow |
| $m_{\mathrm{semi}}$ | 92 µg | Air, inlet and flow |
| $m_{\mathrm{lost}}$ | 0 to 92 µg | Temperature and vapours at the filter during sampling, then in transport and conditioning |
| $m_{\mathrm{water}}$ | 0 or about 35 µg at 40% RH, calculated below | Weighing humidity and the humidity before it |
| $m_{\mathrm{vapour}}$ | Not calculated | Filter material and the gases drawn through it |
| $m_{\mathrm{hand}}$ | Tested with blanks | Contamination, fall-off, and drift of the filter or balance |

<a id="theory-10.12.2-p3"></a>
A gas that sticks to the filter adds mass that was never in particles. That is a **positive artifact**. Particle material that evaporates is a **negative artifact**. EPA’s guidance for this method describes both kinds. It lists losses of ammonium nitrate and semivolatile organics, a small gain from nitric acid vapour, and an effect of humidity on the particles’ water [[4]](#epa-qa "U.S. EPA (2016) · §1.6, PDF pp. 17–18 · Known limitations of the PM2.5 reference method."). We follow water and nitrate, whose effects we can estimate.

### Does conditioning remove the water?

<a id="theory-10.12.2-p4"></a>
Dry ammonium sulfate is a crystal. Raise the humidity and it stays dry until about 80% RH at 298 K, then dissolves into a droplet. That threshold is its **deliquescence** humidity. Lower the humidity again and the droplet does not crystallize at 80%. It shrinks but stays liquid. This solution is **metastable**. A crystal would be more stable, but none has started to form. Pure ammonium sulfate finally crystallizes, or **effloresces**, at 35 ± 2% RH [[5]](#sp16 "Seinfeld & Pandis (2016) · §10.2.4 and Tables 10.1 and 10.5 · Deliquescence at 79.9 ± 0.5% and efflorescence at 35 ± 2% RH, 298 K."). Two answers are therefore possible between 35 and 80% RH, and past humidity picks one. Find the weighing window in the upper panel.

<a id="theory-10.12.2-fig1"></a>
<img src="../../images/filter-gravimetry/conditioning.svg" width="510" alt="Upper panel, water per gram of dry ammonium sulfate against relative humidity. A drying solution falls smoothly from 90% to 35% RH, where it drops to zero. An inset enlarges the shaded 30–40% weighing window, where the solution holds 0.29 g per g at 40% RH. A crystal being wetted holds none until 80%. A band for constant kappa of 0.53 to 0.61 runs below the drying curve in the window. Lower panel, saturated ammonium nitrate on a logarithmic axis rises with filter temperature from 3.0 µg per cubic metre at 283 K to 11.2 at 293 K, 20.8 at 298 K and 68 at 308 K. The last point lies in a dotted region above 305 K marked extrapolated. A second axis gives the most that 24 cubic metres can strip." />

**Figure 10.12.2.1.** The weighing window straddles the humidity at which pure ammonium sulfate crystallizes. Upper panel, also for the pure salt, the solid curve is a drying solution at 298 K and the dashed line a crystal being wetted. The inset enlarges the weighing window. The band is the constant-$\kappa$ estimate discussed below. Lower panel, on a logarithmic scale, the curve is solid ammonium nitrate in equilibrium with equal amounts of its two vapours. The right axis multiplies by 24 m³ and is an upper bound on the loss of solid nitrate to the sampled air. The dotted region lies above 32 °C (305 K), where the stated range of the fit ends.

<a id="theory-10.12.2-p5"></a>
At 40% RH the solution holds about 0.29 g of water per gram of dry salt, and the crystal holds none. Our 120 µg of sulfate then carries 35 µg of water or nothing. The 0.29 comes from **water activity**, the ratio of the water vapour pressure over the solution to that over pure water. On a deposit in equilibrium with the room, with curvature neglected, it equals $h$, the RH as a fraction. Rose and colleagues give the water activity of ammonium sulfate solutions at 298 K as a polynomial in $s$, the salt's share of the solution mass in percent [[6]](#rose08 "Rose et al. (2008) · Eq. A7 and Table A2, p. 1172 · Water activity polynomial for ammonium sulfate at 298 K."). Find the $s$ whose activity equals the room's $h$. The rest of the solution is water.

<a id="theory-10.12.2-eq2"></a>
[Equation 10.12.2.2](#theory-10.12.2-eq2)

$$
\frac{m_{\mathrm{water}}}{m_{\mathrm{salt}}}=\frac{100}{s(h)}-1
\qquad\text{(liquid)},\qquad
\frac{m_{\mathrm{water}}}{m_{\mathrm{salt}}}=0\qquad\text{(crystal)}.
$$

<a id="theory-10.12.2-p6"></a>
At $h=0.40$ the solution is 77.4% salt. The [hygroscopicity parameter](../thermodynamics/kappa-kohler-activation.md) $\kappa$ gives a quicker estimate, but at this humidity it is too low. The dimensionless $\kappa$ says how much water a volume of dry material attracts. Published values for ammonium sulfate are 0.53 from particle growth and 0.61 from cloud activation [[7]](#pk07 "Petters & Kreidenweis (2007) · Table 1 · Ammonium sulfate κ from growth factors and from CCN measurements."). Both describe solutions far more dilute than this one. Compare the two routes for our sulfate.

```python
import numpy as np
import particula as par
from scipy.optimize import brentq

salt_mass = 120e-9  # kg of dry ammonium sulfate
salt_density = 1770.0  # kg/m^3
water_density = 1000.0  # kg/m^3


def solution_activity(salt_percent):
    """Return water activity from the salt share of solution mass in %."""
    coefficients = [1.412e-8, -2.336e-6, 3.113e-5, -2.715e-3, 1.0]
    return np.polyval(coefficients, salt_percent)


for humidity in (0.35, 0.40):
    kappa_water = water_density * par.particles.get_water_volume_from_kappa(
        volume_solute=salt_mass / salt_density,
        kappa=0.53,
        water_activity=humidity,
    )
    salt_percent = brentq(
        lambda percent: solution_activity(percent) - humidity, 50, 90
    )
    fitted_water = salt_mass * (100 / salt_percent - 1)
    print(
        f"{humidity:.0%} RH: constant kappa {kappa_water * 1e9:.1f} µg, "
        f"solution fit {fitted_water * 1e9:.1f} µg"
    )
```

<a id="theory-10.12.2-p7"></a>
At 35% RH it prints 19.3 µg for constant $\kappa$ and 28.1 µg for the solution fit. At 40% RH it prints 24.0 and 35.0 µg. With $\kappa=0.53$ the estimate is about a third too low, and 0.61 is still about a fifth too low. Matching the fit at 40% RH would take a $\kappa$ near 0.78. Neither calculation chooses between liquid and crystal. We have to supply that from the filter’s history.

<details class="theory-proof">
<summary>Show full derivation · Water from the activity of the solution</summary>

<a id="theory-10.12.2-p8"></a>
Write the measured water activity as a polynomial in the salt share $s$, with the coefficients that Rose and colleagues tabulate [[6]](#rose08 "Rose et al. (2008) · Eq. A7 and Table A2, p. 1172 · Polynomial form and ammonium sulfate coefficients."). At equilibrium on a flat deposit it equals $h$. In 100 g of solution, $s$ grams are salt and $100-s$ grams are water, which gives the ratio.

<a id="theory-10.12.2-eq3" tabindex="-1"></a>
[Equation 10.12.2.3](#theory-10.12.2-eq3) · Solution fit at 298 K

$$
\begin{aligned}
h &= 1-2.715\times10^{-3}s+3.113\times10^{-5}s^2\\
&\quad-2.336\times10^{-6}s^3+1.412\times10^{-8}s^4,\\
\frac{m_{\mathrm{water}}}{m_{\mathrm{salt}}} &= \frac{100-s}{s}=\frac{100}{s}-1 .
\end{aligned}
$$

<a id="theory-10.12.2-p9"></a>
At $h=0.40$ the solution is 77.4% salt and the ratio is 0.292, so 120 µg of sulfate holds 35.0 µg of water. At $h=0.35$ it is 81.1% salt and the ratio is 0.234. For the quicker estimate, assume instead that the volumes of salt and water add, with volumes $V_{\mathrm{salt}}$ and $V_{\mathrm{water}}$ and densities $\rho$ in kg m⁻³. The definition of $\kappa$ links the volumes to the water activity. Solve for the water and convert each volume to mass.

<a id="theory-10.12.2-eq4" tabindex="-1"></a>
[Equation 10.12.2.4](#theory-10.12.2-eq4) · Constant $\kappa$

$$
\begin{aligned}
\frac1h &= 1+\kappa\,\frac{V_{\mathrm{salt}}}{V_{\mathrm{water}}},\\
\frac{V_{\mathrm{water}}}{V_{\mathrm{salt}}} &= \kappa\,\frac{h}{1-h},\\
\frac{m_{\mathrm{water}}}{m_{\mathrm{salt}}} &= \kappa\,\frac{\rho_{\mathrm{water}}}{\rho_{\mathrm{salt}}}\,\frac{h}{1-h} .
\end{aligned}
$$

<a id="theory-10.12.2-p10"></a>
With $\kappa=0.53$ and $h=0.40$ this ratio is 0.20, against 0.292 from the fit. The table of coefficients does not state the range of concentrations behind the fit. We use the 40% RH value and treat the one at 35% RH, for a still more concentrated solution, as less certain. For a flat surface we also left out curvature. On a 0.4 µm droplet it changes the activity by about 0.5%.

</details>

### Two histories, one humidity

<a id="theory-10.12.2-p11"></a>
Send two copies of our filter to the same room at 40% RH. The first sat in much drier air beforehand, and we assume that all its sulfate crystallized. The second was collected in humid air and never fell below 40% RH, and we assume that its sulfate stayed liquid. Both spend 24 hours at the required humidity. The first carries no sulfate water and the second carries 35 µg. The regulation controls the humidity at weighing. We found no requirement in it to dry the filter past the crystallization point first.

<a id="theory-10.12.2-p12"></a>
Treat 0 and 35 µg as limits for the sulfate. Pure ammonium sulfate is not certain to stay liquid at this humidity, and mineral inclusions can start crystallization as high as 49% RH. Nitrate works the other way. A particle with about equal moles of ammonium sulfate and ammonium nitrate, close to our filter's proportions, crystallizes only near 20% RH if the two are mixed. Pure ammonium nitrate and ammonium bisulfate have not been observed to crystallize in the same compilation [[5]](#sp16 "Seinfeld & Pandis (2016) · §10.2.4 and Table 10.5 · Mineral inclusions raise efflorescence. Mixing with nitrate lowers it. None is observed for ammonium bisulfate or ammonium nitrate."). Such a deposit may stay wet through the whole weighing window. We count water on the sulfate alone. Nitrate, organics or sea salt could add more, so 35 µg does not cap the water on every filter.

### What do weighed filters show?

<a id="theory-10.12.2-p13"></a>
Is 35 µg typical? Weighed filters hold much less water than a fully liquid deposit would. Take the salt first, with water as a share of the salt plus its water. Our sulfate, if fully liquid, is 23% water at 40% RH (35 of 155 µg). At that humidity McInnes and colleagues measured a mean of 3.8% for ammonium sulfate on Teflon (PTFE) filters, with a range of 0–8.1%, as reported in the supplement of Oxford and colleagues [[8]](#oxford26 "Oxford et al. (2026) · Supplement, Table S4, printed p. 17 (PDF p. 18) · Second-hand value from McInnes et al. (1996), which we have not read."). Oxford's own team weighed air-sampling filters as humidity rose and fell, with at least 24 hours at each setting. From fits to three sites they assigned 3.9% water at 35% RH to the group containing ammonium, nitrate, sulfate and potassium, where our liquid sulfate has 19% (28 of 148 µg). Now take water as a share of the whole deposit, water included. Applied to 2,442 filters from 24 sites, their model gives a mean of 2.06% at 35% RH [[8]](#oxford26 "Oxford et al. (2026) · Abstract, Eq. 4 and Table 4 · Water fractions by chemical group and across the network."). On the same basis our filter, with all its sulfate liquid, would hold 28.1 of 420 µg, or 6.7%, if it kept its nitrate, and 28.1 of 328 µg, or 8.6%, if it lost it. That is three to four times the network mean. The network's filters differ in composition, so this gives the scale and does not test our filter.

<a id="theory-10.12.2-p14"></a>
[Our study of their Abu Dhabi filters](../../studies/literature/oxford-filter-water/index.md) shows how far a liquid assumption can miss. As the filters dried from 45 to 19% RH, the measured water loss was less than half of what the model predicts with all the inferred ammonium bisulfate liquid, 92 against 201 µg. Both are totals over a filter set: the weighings cover twelve deposits, and the model sum covers the eight archived filters whose ions fit that salt. The bisulfate was inferred from the measured ions, not observed. Placing more of the sulfate in salts that stay solid brings the model close to the weighings, but more than one such assignment does so. The weighings limit how much sulfate exchanged water and leave open which salts were solid.

<a id="theory-10.12.2-p34"></a>
Those filters do not test our two limits. The highest setting, 54% RH, lies below the deliquescence of ammonium sulfate, so a crystal would never have dissolved [[8]](#oxford26 "Oxford et al. (2026) · Fig. 2 · Humidity settings, with the highest at 54% RH."). We have not found a study that takes paired ambient filters through both transitions with blanks and duplicates.

### Sampled air strips nitrate, faster when warm

<a id="theory-10.12.2-p15"></a>
Return to the calculated filter and its 92 µg of ammonium nitrate. Assume for now that the nitrate is solid. The solid is in equilibrium with two gases, NH₄NO₃ ⇌ NH₃ + HNO₃. If the air passing through the deposit holds too little of the two gases for equilibrium, solid evaporates to supply more. How much could a day of sampled air carry off? Let $m_{\mathrm{nitrate}}$ be the ammonium nitrate collected, which is all of $m_{\mathrm{semi}}$ on our filter, and $m_{\mathrm{lost,air}}$ the part of it that leaves in the sampled air while the sampler runs. Let $V_{\mathrm{filter}}$ be the volume of that air counted at the filter's temperature and at the pressure just behind it. The loss cannot exceed what that air can hold, or the nitrate that was there.

<a id="theory-10.12.2-eq5"></a>
[Equation 10.12.2.5](#theory-10.12.2-eq5) · Upper bound on solid ammonium nitrate lost to the sampled air

$$
m_{\mathrm{lost,air}}\le\min\!\left(m_{\mathrm{nitrate}},\;V_{\mathrm{filter}}\,\frac{W\sqrt{K(T)}}{RT}\right).
$$

<a id="theory-10.12.2-p16"></a>
Here $K$ is the product of the two equilibrium partial pressures, in Pa². $W=0.08004$ kg mol⁻¹ is the molar mass of ammonium nitrate, $R=8.314$ J mol⁻¹ K⁻¹ is the gas constant and $T$ is now the filter temperature. The Speciated Modeled Attainment Test (SMAT), an EPA procedure for projecting future PM₂.₅, gives a fit for $K$ below 61% RH [[9]](#smat "U.S. EPA, revised SMAT procedures · printed p. 9 (PDF p. 10), Eq. 4 · Dissociation constant of solid ammonium nitrate, partial pressures in nanobars."), which it takes from Mozurkewich [[10]](#mozurkewich93 "Mozurkewich (1993) · Abstract · Evaluated dissociation constant of solid ammonium nitrate, in nanobars squared."). The fit returns $K_{\mathrm{nbar}}$, the same product in nanobars squared (nbar²). Multiply it by $10^{-8}$ to get $K$ in Pa². The fraction in [Equation 10.12.2.5](#theory-10.12.2-eq5) is then the ammonium nitrate that each cubic metre of saturated air holds as vapour.

<a id="theory-10.12.2-eq6"></a>
[Equation 10.12.2.6](#theory-10.12.2-eq6) · Fit for the solid, with $T$ in K

$$
\ln K_{\mathrm{nbar}}=118.87-\frac{24084}{T}-6.025\ln T .
$$

<a id="theory-10.12.2-p36"></a>
The bound assumes solid nitrate, incoming air free of both vapours, air that leaves saturated, and a constant filter temperature. If the temperature varies, add up the capacity hour by hour. It curves upward with temperature, so the mean temperature gives too little. Twelve hours at 273 K and twelve at 293 K average 283 K, yet the air can hold 9 + 134 = 143 µg instead of 72. In the table, the 283 K row is the filter we follow, kept at the outside temperature. The other rows are changed cases. Every row takes $V_{\mathrm{filter}}$ as 24 m³, which neglects the pressure drop and any warming between the outside air and the filter. At our 83 kPa site, a 10 kPa drop would raise the 283 K bound from 72 to 82 µg. Organics need their own vapour pressures.

| Filter temperature (K) | Saturated air (µg m⁻³) | 24 m³ can hold (µg) | Bound for our 92 µg, if solid |
| ---: | ---: | ---: | ---: |
| 283 | 3.0 | 72 | 72 |
| 293 | 11.2 | 268 | 92 |
| 298 | 20.8 | 500 | 92 |
| 308 (extrapolated) | 68 | 1,625 | 92 |

<a id="theory-10.12.2-p17"></a>
Loss is possible on a cold day too. At 283 K the sampled air can carry off as much as 72 of our 92 µg. Warming to 293 K multiplies the holding capacity by 3.7, and going from 293 to 303 K by another 3.4. Is any nitrate safe? With the pressure drop neglected, at least 20 µg survives sampling, but only if the filter stays at 283 K. The reference method lets it run up to 5 °C warmer than the outside air [[3]](#cfr50 "40 CFR Part 50, Appendix L · §7.4.10 · Filter temperature control during and after sampling."). At 288 K the capacity is 141 µg, more than the 92 µg collected, so no survival is guaranteed. The bound reaches 92 µg at about 285 K. From there on all of the nitrate *could* go during sampling. The bound never says that it *does*. Nitrate can also evaporate after the run, while the filter waits in the sampler, travels, or rests in the warmer weighing room. The equation does not bound those losses.

<a id="theory-10.12.2-p23"></a>
What if the nitrate is not solid? Then the table is not a ceiling, even at 283 K. Above the deliquescence humidity of ammonium nitrate, about 62% RH at 298 K [[5]](#sp16 "Seinfeld & Pandis (2016) · Table 10.1 · Ammonium nitrate deliquescence at 61.8% RH, 298 K."), the salt dissolves. Nitrate that arrived as droplets may stay liquid at lower humidity too, alone or mixed with sulfate, because it does not readily crystallize. The vapours then depend on the solution. SMAT warns that such a liquid can lose more than the equation for the solid predicts [[9]](#smat "U.S. EPA, revised SMAT procedures · printed p. 9 (PDF p. 10) · Loss may be underestimated where no solid forms.").

<details class="theory-proof">
<summary>Show full derivation · From dissociation to a mass per volume</summary>

<a id="theory-10.12.2-p18"></a>
Take pure solid ammonium nitrate, so its activity is 1 and the two partial pressures multiply to $K$. Vapour that comes only from the solid has equal amounts of the two gases, so $p_{\mathrm{ammonia}}$ and $p_{\mathrm{nitric}}$ are both $\sqrt K$. The ideal gas law turns that into moles per volume. One mole of each gas removes one mole of solid, so multiply by $W$ to get the saturated concentration $c_{\mathrm{sat}}$, in kg m⁻³.

<a id="theory-10.12.2-eq7" tabindex="-1"></a>
[Equation 10.12.2.7](#theory-10.12.2-eq7) · Equal vapours over the solid

$$
p_{\mathrm{ammonia}}=p_{\mathrm{nitric}}=\sqrt K,\qquad
c_{\mathrm{sat}}=\frac{W\sqrt K}{RT} .
$$

<a id="theory-10.12.2-p19"></a>
At 298 K, the fit gives 41.5 nbar². Each gas has a partial pressure of 6.44 nbar, and 1 nbar is $10^{-4}$ Pa, so this is $6.44\times10^{-4}$ Pa. The mass concentration is $0.08004\times6.44\times10^{-4}/(8.314\times298)=2.08\times10^{-8}$ kg m⁻³, or 20.8 µg m⁻³. As $K$ appears under a square root, its fifteenfold rise from 283 to 293 K gives a factor of 3.7 in mass. Multiply by $V_{\mathrm{filter}}$ and stop at the nitrate collected to recover [Equation 10.12.2.5](#theory-10.12.2-eq5). The fit is given for −17 to 32 °C, where one crystal form of the salt is stable, and is stated to hold $K$ to within 12% there [[10]](#mozurkewich93 "Mozurkewich (1993) · Abstract · Temperature range and accuracy of the dissociation fit."). Our 308 K value, at 35 °C, is an extrapolation.

<a id="theory-10.12.2-p20"></a>
Incoming vapour lowers the bound. With 5 nbar more ammonia than nitric acid in otherwise clean air, the 293 K bound halves from 268 to 136 µg. Air that is already saturated strips nothing by this mechanism unless something warms it or lowers the pressure. If saturated air warms from 293 to 298 K at the filter, 24 m³ of the original air can take up at most 240 µg.

</details>

<a id="theory-10.12.2-p21"></a>
Field measurements show that the loss is real. Across two studies in southern California, Teflon (PTFE) filters, the inert kind used for this weighing, held 28% less nitrate on average than the reference [[11]](#hering99 "Hering & Cass (1999) · Abstract · Mean nitrate deficit on Teflon relative to denuded nylon filters."). The reference was a nylon filter, which retains nitric acid vapour, behind a denuder, a coated passage that removes that vapour from the incoming air. A later study in California’s San Joaquin Valley reported nitrate losses below 10% in cold months and above 80% in warm ones [[12]](#fresno "Watson et al. (2005) · PDF p. 22 · Seasonal nitrate loss from quartz-fiber filters."). Those filters were quartz fiber, a mat of glassy fibers used for carbon and ion analysis, behind nitric acid denuders. The percentages therefore do not transfer to Teflon. The seasonal direction agrees with our calculation.

<a id="theory-10.12.2-p22"></a>
The reference method limits the damage by keeping the filter no more than that 5 °C above the outside air [[3]](#cfr50 "40 CFR Part 50, Appendix L · §7.4.10 · Filter temperature control during and after sampling."). That limits the warming without preventing loss. The balance gives no warning, because a filter that lost nitrate looks like one that never had any.

### What can a blank tell us?

<a id="theory-10.12.2-p24"></a>
A **field blank** is a weighed filter that travels to the sampler and is installed with no air drawn through it, then comes back to be weighed again [[4]](#epa-qa "U.S. EPA (2016) · §10.5, PDF p. 109 · Definition and purpose of a field blank."). It senses contamination, the passive uptake of gas, and any drift of the filter or balance. It has no particles, so it has no particle water and no nitrate to lose. With no flow, it also misses vapour that the sampled air would have delivered.

| Contribution | Does a field blank see it? |
| --- | --- |
| Contamination, and drift of the filter or balance | Yes |
| Vapour adsorbed from air at rest | Yes |
| Vapour adsorbed from sampled air | Only in part |
| Water held by particles | No |
| Evaporated nitrate or organics | No |
| Particles that fall off | No |

<a id="theory-10.12.2-p25"></a>
It is tempting to subtract the mean blank from every sample. Neither of the two PM₂.₅ mass procedures we checked does so. EPA uses blanks to accept or question the data. A field blank that changes by more than 30 µg is reweighed and, if the change persists, investigated. Sample masses are not corrected [[4]](#epa-qa "U.S. EPA (2016) · §10.5, PDF p. 109, and §§10.8–10.9, PDF p. 121 · Field-blank limit, and no blank correction of sampled filters."). IMPROVE, a United States network that monitors particles and visibility, computes mass from each filter’s own two weights. It corrects ions, carbon and elements for artifacts, but leaves volatilization and fall-off uncorrected [[13]](#improve "UC Davis (2021) · SOP 351 v5.1, §9.2.2, PDF pp. 17–18, and Eqs. 351-3 and 351-7, PDF pp. 20–21 · Artifact corrections by species, and gravimetric mass."). Subtract a blank only where the method defines the subtraction, and then say so.

<a id="theory-10.12.2-p26"></a>
The blank mass therefore stays in the reported PM₂.₅. SMAT puts it at 0.3–0.5 µg m⁻³ for reference-method filters [[9]](#smat "U.S. EPA, revised SMAT procedures · printed p. 13 (PDF p. 14), §B.6 · Passively collected blank mass."). In 24 m³ that is 7–12 µg. Read the 30 µg limit as a trigger for investigation. It is not a standard uncertainty.

### How small a mass can we trust?

<a id="theory-10.12.2-p27"></a>
Write $\sigma$ for a standard uncertainty, with a subscript for the concentration $c$, the mass gain $m$, the volume $V$ or the scatter of the blanks. Let $c_{\mathrm{min}}$ be the smallest concentration we would call detected. If the random errors in the mass gain and in the volume are independent, their relative variances add. A common rule of thumb sets this detection limit at three standard deviations of the blanks. That is scatter about the mean blank, so the rule presumes that the mean is subtracted or negligible. The PM₂.₅ procedures we read do not define it this way.

<a id="theory-10.12.2-eq8"></a>
[Equation 10.12.2.8](#theory-10.12.2-eq8)

$$
\left(\frac{\sigma_c}{c}\right)^2=\left(\frac{\sigma_m}{\Delta m}\right)^2+\left(\frac{\sigma_V}{V_{\mathrm{act}}}\right)^2,
\qquad
c_{\mathrm{min}}\approx\frac{3\,\sigma_{\mathrm{blank}}}{V_{\mathrm{act}}} .
$$

<a id="theory-10.12.2-p28"></a>
Suppose the field blanks scatter by 5 µg and the volume is known to 2%. A blank is weighed twice, so its scatter already includes the weighing error, and we take $\sigma_m=\sigma_{\mathrm{blank}}$. Take the case in which nothing is lost and no water or vapour is weighed, so that $\Delta m=392$ µg. The detection limit comes out at about 0.6 µg m⁻³. In the uncertainty, the mass term is 1.3% and the volume term 2%, which together give 2.4%, or 0.39 µg m⁻³. That covers random error only. Where the method leaves the blank in, its 7–12 µg is a bias of 0.3–0.5 µg m⁻³, about the size of the 0.39 and not included in it.

<a id="theory-10.12.2-p35"></a>
Check which formula a data set used. The reference method estimates its lower limit, from field-blank changes, at about 2 µg m⁻³ [[3]](#cfr50 "40 CFR Part 50, Appendix L · §3.1 · Estimated lower concentration limit for a 24 h sample."). The IMPROVE procedure gives two additive terms for mass, 5 µg and at least 6.1 µg, without reconciling them [[13]](#improve "UC Davis (2021) · SOP 351 v5.1, PDF pp. 21–22, §9.2.4.1 and Eq. 351-8 · Two statements of the additive mass uncertainty.").

### Four masses from one deposit

<a id="theory-10.12.2-p30"></a>
How does the random error of 0.39 µg m⁻³ compare with the effects of water and nitrate? The same 392 µg arrived in every row, from the same 24.0 m³. Each row takes one extreme for the nitrate, all kept or all lost by weighing day, whether during sampling or after it. It takes another for the sulfate, all liquid or all crystal. The rows treat sulfate and nitrate as separate particles. If the two share a liquid, the choices are not independent: nitrate that stays tends to keep the sulfate liquid and adds water of its own. The second row is then hard to reach, and 427 µg is not an upper limit. We leave out adsorbed vapour and handling.

| Nitrate | Sulfate at 40% RH | Mass gain (µg) | Reported (µg m⁻³) |
| --- | --- | ---: | ---: |
| All kept | Liquid | 427 | 17.8 |
| All kept | Crystal | 392 | 16.3 |
| All lost | Liquid | 335 | 14.0 |
| All lost | Crystal | 300 | 12.5 |

<a id="theory-10.12.2-p31"></a>
Every row used the right size cut and the right volume, and every filter was weighed at an allowed humidity. The results span 5.3 µg m⁻³ from end to end, more than ten times the standard uncertainty of 0.39 µg m⁻³ that we found for the 392 µg row. Weighing the filter again would make the average more precise and leave this spread alone. Errors can also hide each other. In the third row, 35 µg of water replaces part of the 92 µg of missing nitrate, so the total looks closer to the 392 µg that arrived than the fourth row does. A plausible total does not show that each term is right.

### Check your understanding

<a id="theory-10.12.2-p32"></a>
Try each one before opening the answer.

1. A filter gains 312 µg in 23.5 m³. The mean field blank gained 12 µg. What concentration do you report if the method subtracts no blank, and what if it defines a subtraction?
2. A site at 70 kPa and 273 K reports 12.0 µg m⁻³ on actual volume. What is that at 101.325 kPa and 298.15 K, and how did the filter mass change?
3. A dry deposit of 250 µg is half ammonium sulfate. The other half is nonvolatile and takes up no water. One copy was dried until all the sulfate crystallized and the other stayed liquid. Both are weighed at 40% RH. How far apart are they, and would a field blank reveal the difference?

<details>
<summary>Show the answers</summary>

1. Without subtraction, 312/23.5 = 13.3 µg m⁻³. With it, 300/23.5 = 12.8 µg m⁻³. State which one you used.
2. Multiply by (101.325/70)(273/298.15) = 1.325 to get 15.9 µg m⁻³. The filter mass did not change.
3. The liquid holds 0.292 g of water per gram of dry salt, so 125 µg of sulfate holds 37 µg. The copies weigh 250 and 287 µg. The blank has no particles, so it cannot show this.

</details>

### So what did the balance weigh?

> The mass on a conditioned filter is what the inlet passed, minus what evaporated, plus the water the particles kept, the vapour the filter took up and the traces of handling and drift. Conditioning fixes the humidity and temperature of the weighing. Humidity history decides whether the salts are liquid or crystal there. Conditioning does not guarantee a dry deposit, and it cannot bring back what was lost.

<a id="theory-10.12.2-p33"></a>
The gravimetric mass can still serve as a reference, because its size cut, volume basis and weighing conditions are written down and others can follow the same procedure. Its limit is that one number cannot say which terms it contains. A sum of measured components has to account for the water as well as the particles, and it can match the balance while both miss nitrate that evaporated. To compare the filter with another measurement, match the size cut, volume basis and weighing conditions first, then ask about humidity history and temperature.

<a id="theory-10.12.2-p37"></a>
With every filter mass, record the size cut and flow, the air volume with its $T$ and $p$, the weighing RH and temperature, whether the filter was dried first, the filter temperature during and after sampling, and how blanks were treated. Even a well-documented filter gives one number for a whole day. Could an instrument weigh the particles as they arrive, and what would it do to their water and nitrate? [Continuous mass monitors](continuous-mass-monitors.md#theory-10.13-p1) take up that question.

[Part III opening and symbols](../parts/part-ii/index.md) · [Index for Part III](../parts/part-ii/subject-index.md)

## Sources

<a id="cfr53"></a>
[1] Code of Federal Regulations, Title 40, Part 53, Subpart F, Table F-4. *Estimated Mass Concentration Measurement of PM2.5 for Idealized Coarse Aerosol Size Distribution*. [Legal Information Institute](https://www.law.cornell.edu/cfr/text/40/appendix-Table_F-4_to_subpart_F_of_part_53). Ideal sampler column. Return to [the ideal cut](#theory-10.12.1-p7).

<a id="hinds"></a>
[2] William C. Hinds (1999). *Aerosol Technology: Properties, Behavior, and Measurement of Airborne Particles*. 2nd ed., Wiley. P. 255, Eq. 11.20. Return to [the fitted cut](#theory-10.12.1-p7).

<a id="cfr50"></a>
[3] Code of Federal Regulations, Title 40, Part 50. §50.3, *Reference conditions*, and Appendix L, *Reference Method for the Determination of Fine Particulate Matter as PM2.5 in the Atmosphere*. [eCFR](https://www.ecfr.gov/current/title-40/part-50). Appendix L, §§2.2, 3.1, 7.4, 8.2 and 12.1. Return to [the design flow](#theory-10.12.1-p8), [the volume basis](#theory-10.12.1-p14), [conditioning](#theory-10.12.2-p1), [the warming it allows](#theory-10.12.2-p17), [filter temperature](#theory-10.12.2-p22) or [the lower limit](#theory-10.12.2-p35).

<a id="epa-qa"></a>
[4] U.S. Environmental Protection Agency (2016). *Quality Assurance Guidance Document 2.12: Monitoring PM2.5 in Ambient Air Using Designated Reference or Class I Equivalent Methods*. [PDF](https://www.epa.gov/sites/default/files/2021-03/documents/p100oi8x.pdf). §1.6, PDF pp. 17–18, §10.5, PDF p. 109, §§10.8–10.9, PDF p. 121, and §12, PDF pp. 139–140. Return to [the concentration](#theory-10.12.1-p9), [its worked example](#theory-10.12.1-p10), [known limitations](#theory-10.12.2-p3), [the field blank](#theory-10.12.2-p24) or [blank handling](#theory-10.12.2-p25).

<a id="sp16"></a>
[5] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics: From Air Pollution to Climate Change*. 3rd ed., Wiley. §10.2.4 and Tables 10.1 and 10.5. Return to [the two thresholds](#theory-10.12.2-p4), [their exceptions](#theory-10.12.2-p12) or [ammonium nitrate](#theory-10.12.2-p23).

<a id="rose08"></a>
[6] D. Rose and colleagues (2008). *Calibration and measurement uncertainties of a continuous-flow cloud condensation nuclei counter (DMT-CCNC): CCN activation of ammonium sulfate and sodium chloride aerosol particles in theory and experiment*. Atmospheric Chemistry and Physics 8, 1153–1179. [DOI 10.5194/acp-8-1153-2008](https://doi.org/10.5194/acp-8-1153-2008). P. 1172, Eq. A7 and Table A2. Return to [the solution fit](#theory-10.12.2-p5) or [its coefficients](#theory-10.12.2-p8).

<a id="pk07"></a>
[7] M. D. Petters and S. M. Kreidenweis (2007). *A single parameter representation of hygroscopic growth and cloud condensation nucleus activity*. Atmospheric Chemistry and Physics 7, 1961–1971. [DOI 10.5194/acp-7-1961-2007](https://doi.org/10.5194/acp-7-1961-2007). Table 1. Return to [the two values of κ](#theory-10.12.2-p6).

<a id="oxford26"></a>
[8] Christopher R. Oxford and colleagues (2026). *Gravimetrically measured water content of filter sampled fine particulate matter at low relative humidity: insight from the surface particulate matter network (SPARTAN)*. Atmospheric Measurement Techniques 19, 7933–7949. [DOI 10.5194/amt-19-7933-2026](https://doi.org/10.5194/amt-19-7933-2026). Abstract, Eq. 4, Fig. 2 and Table 4, and [Supplement](https://doi.org/10.5194/amt-19-7933-2026-supplement), Table S4, which quotes L. M. McInnes and colleagues (1996), Atmospheric Environment 30, 869–884. See also [our study of the filters](../../studies/literature/oxford-filter-water/index.md). Return to [measured water](#theory-10.12.2-p13) or [the highest humidity](#theory-10.12.2-p34).

<a id="smat"></a>
[9] U.S. Environmental Protection Agency. *Procedures for Estimating Future PM2.5 Values for the CAIR Final Rule by Application of the (Revised) Speciated Modeled Attainment Test (SMAT)*. [PDF](https://archive.epa.gov/airmarkets/programs/cair/web/pdf/revised-smat.pdf). Printed p. 9 (PDF p. 10), Eq. 4, and printed p. 13 (PDF p. 14), §B.6. Return to [the dissociation fit](#theory-10.12.2-p16), [the liquid case](#theory-10.12.2-p23) or [passive blank mass](#theory-10.12.2-p26).

<a id="mozurkewich93"></a>
[10] Michael Mozurkewich (1993). *The dissociation constant of ammonium nitrate and its dependence on temperature, relative humidity and particle size*. Atmospheric Environment. Part A 27, 261–270. [DOI 10.1016/0960-1686(93)90356-4](https://doi.org/10.1016/0960-1686%2893%2990356-4). Abstract, in the [York University repository record](http://hdl.handle.net/10315/4258). Return to [the origin of the fit](#theory-10.12.2-p16) or [its range](#theory-10.12.2-p19).

<a id="hering99"></a>
[11] Susanne Hering and Glen Cass (1999). *The Magnitude of Bias in the Measurement of PM2.5 Arising from Volatilization of Particulate Nitrate from Teflon Filters*. Journal of the Air & Waste Management Association 49, 725–733. [DOI 10.1080/10473289.1999.10463843](https://doi.org/10.1080/10473289.1999.10463843). Abstract. Return to [measured nitrate loss](#theory-10.12.2-p21).

<a id="fresno"></a>
[12] John G. Watson and colleagues (2005). *Fresno Supersite Final Report*. Desert Research Institute for the U.S. Environmental Protection Agency. [PDF](https://www.epa.gov/sites/default/files/2021-03/documents/fresfin.pdf). PDF p. 22. Return to [the seasonal loss](#theory-10.12.2-p21).

<a id="improve"></a>
[13] University of California, Davis (2021). *IMPROVE Standard Operating Procedure 351: Data Processing and Validation*. Version 5.1. [PDF](https://aqrc.ucdavis.edu/sites/g/files/dgvnsk1671/files/inline-files/IMPROVE%20SOP%20351_Data%20Processing%20and%20Validation_2021_final.pdf). PDF pp. 17–22, §§9.2.2 and 9.2.4.1, Eqs. 351-3, 351-7 and 351-8. Return to [blank handling](#theory-10.12.2-p25) or [the mass uncertainty](#theory-10.12.2-p35).

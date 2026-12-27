---
theorySection: true
theorySymbols:
  S: local-initial-sulfur-column@theory-15.2.1-p4
  G: local-sulfur-in-gas@theory-15.2.1-p4
  P: local-sulfur-in-particles@theory-15.2.1-p4
  L: local-sulfur-removed@theory-15.2.1-p4
  t: local-plume-age@theory-15.2.1-p5
  T: local-oxidation-time@theory-15.2.1-p5
  f: local-acid-mass-fraction@theory-15.2.1-p10
  M: local-solution-mass-column@theory-15.2.1-p10
  τ: local-vertical-optical-depth@theory-15.2.2-p1
  π: local-circle-constant@theory-15.2.2-p2
  r: radius@theory-15.2.2-p2
  Q: local-extinction-efficiency@theory-15.2.2-p2
  ρ: local-solution-density@theory-15.2.2-p3
  N: local-droplet-column-count@theory-15.2.2-p4
description: Follow volcanic sulfur from gas into droplets and test whether a stronger haze means more sulfur dioxide has reacted.
---

# 15.2 From volcanic sulfur to sulfate

<a id="theory-15.2"></a>
<a id="theory-15.2-fig1"></a>
![Sulfur dioxide rises from a volcano. Downwind, droplets scatter sunlight over a house where the ash has settled.](../../images/volcanic-sulfate/toc.svg)

<a id="theory-15.2-p1"></a>
Days after the ash stops falling in the [yard](../dynamics/ash-fallout.md#theory-15.1-p1), the sky still looks hazy. The volcano also sent sulfur dioxide into the stratosphere, the dry layer above most weather. As that gas reacts, sulfuric acid forms and collects in tiny droplets of acid and water. These droplets make up the *sulfate aerosol* in our example. They scatter sunlight. If one plume dims the Sun more than another, has more of its sulfur dioxide reacted? We can reverse the answer just by changing the size of the drops.

## Knowledge graph

<a id="theory-15.2-fig2"></a>
![Eight drops of radius 100 nm hold the same sulfur as one of radius 200 nm at the same composition. The eight have twice the projected area but less total extinction cross section in this example. Orange rings mark drop edges. The dark discs show extinction cross sections to scale. They fall inside the rings on the small drops and extend beyond the ring on the large drop. Divide the total dark area by the horizontal area beneath the column to get optical depth. Reacting SO₂ supplies sulfur to the drops. Water can change both oxidation and droplet properties. Optical depth alone cannot reveal how much gas reacted.](../../images/volcanic-sulfate/graph.svg)

<a id="theory-15.2-p2"></a>
Count the orange circles. Double a sphere’s radius and its volume grows eightfold. So the single large drop holds as much solution as all eight small drops together. Now compare their dark discs. Imagine replacing each drop with an opaque disc that removes just as much light from a narrow beam. The dark disc is that equivalent area. It extends beyond the large orange circle because a light wave can interact with a drop beyond its geometric shadow. The real drops in this example scatter light and absorb none. For green light at 550 nm and a refractive index of 1.45 in air, the one large drop scatters more light than the eight small ones combined. At other sizes the result can reverse.

<a id="theory-15.2-p3"></a>
The graph holds the sulfur in the drops fixed. Next we will ask whether size can outweigh a difference in the amount of sulfur that reached the drops. Water enters the picture twice. Extra water vapor can speed up the chemistry that produces sulfuric acid. Water that joins the drops changes how they scatter light. To tell these effects apart, start with something water cannot supply. Count the sulfur atoms.

<a id="theory-15.2.1"></a>
## 15.2.1 Sulfur conversion and new particles

### Where does the sulfur go?

<a id="theory-15.2.1-p1"></a>
In the lower stratosphere, the hydroxyl radical (OH) starts the main gas reaction that removes sulfur dioxide (SO₂). Oxygen and water take part in the [next steps](../chemistry/oxidation-precursors.md#theory-2.4.3-eq1). Each molecule of sulfuric acid (H₂SO₄) that forms this way carries the one sulfur atom that entered as SO₂. The conversion often takes days to weeks [[1]](#kremser "Kremser et al. (2016) · §§2.2–2.3, Fig. 3 · OH pathway and range of SO₂ lifetimes.").

<a id="theory-15.2.1-p2"></a>
The acid has little tendency to stay in the gas. Some molecules join clusters with water. If a cluster survives evaporation and grows, a new particle has formed by [*nucleation*](../dynamics/nucleation-survival.md#theory-5.1.1-p4). Acid vapor can also [condense on a particle already there](../thermodynamics/condensation-kinetics.md#theory-4.4.1-p2). Both paths add particle mass. Only the first creates a particle. When two drops collide and merge, their number falls while their combined sulfur stays the same [[1]](#kremser "Kremser et al. (2016) · §2.3 · Formation, growth and coagulation of stratospheric particles.").

<a id="theory-15.2.1-p3"></a>
What does a tonne of sulfate mean? A mole of SO₂ weighs about 64 g, a mole of sulfate ions about 96 g and a mole of H₂SO₄ about 98 g. Each contains 32 g of sulfur. A drop also contains water. Here we report **mass of sulfur** until we need the mass of the whole drop.

### Conversion and loss

<a id="theory-15.2.1-p4"></a>
Imagine a vertical column of air moving with the plume. Its footprint, the horizontal area beneath it, stays the same size. Start with a mass $S$ of sulfur per square metre, all in SO₂. Call the amount still in that gas $G$, the amount in particles $P$ and the amount lost from the column $L$, all in kg of S per square metre. Assume no new input, no gas escape and rapid uptake of the acid as it forms. Only particles leave. Then

<a id="theory-15.2.1-eq1"></a>
[Equation 15.2.1.1](#theory-15.2.1-eq1)

$$
S = G + P + L .
$$

<a id="theory-15.2.1-p5"></a>
Let $t$ be the age of the plume in days. If a constant fraction of the remaining gas reacts per unit time, the *oxidation time* $T$ is the time in days for the gas to fall to about 37% of its initial amount. The particle sulfur left overhead is

<a id="theory-15.2.1-eq2"></a>
[Equation 15.2.1.2](#theory-15.2.1-eq2)

$$
P = S(1-e^{-t/T})-L .
$$

<a id="theory-15.2.1-p6"></a>
Try 1 mg of sulfur above each square metre. After one oxidation time, 0.632 mg has reacted. If particles carrying 0.100 mg have already left, only 0.532 mg remains in particles. Oxidation sets the pace at which sulfur enters the particles. Particle removal limits how long the haze can last.

<details class="theory-proof">
<summary>Show full derivation · Follow the same sulfur from gas to particles</summary>

<a id="theory-15.2.1-p7"></a>
Oxidation takes sulfur from the gas at the rate $G/T$. Every unit that leaves the gas enters particles in this approximation. The rate of particle loss is the rate at which $L$ increases. With $G(0)=S$ and $P(0)=L(0)=0$,

<a id="theory-15.2.1-eq3" tabindex="-1"></a>
[Equation 15.2.1.3](#theory-15.2.1-eq3) · Transfers per day

$$
\begin{aligned}
\frac{dG}{dt} &= -\frac{G}{T},\\
\frac{dP}{dt} &= \frac{G}{T}-\frac{dL}{dt}.
\end{aligned}
$$

<a id="theory-15.2.1-p8"></a>
Add the equations. The two oxidation terms cancel, so the sum of gas, particles and losses stays at $S$. Divide the first equation by $G$ and integrate from release to age $t$. This gives $\ln(G/S)=-t/T$, or $G=S e^{-t/T}$. Substitution into the balance gives [Equation 15.2.1.2](#theory-15.2.1-eq2). The cumulative loss cannot exceed the amount converted. If acid vapor persists, count its sulfur separately before inferring $P$.

</details>

<a id="theory-15.2.1-p9"></a>
Consider Mount Pinatubo in 1991. An estimated 18–19 teragrams of SO₂ carried 9–9.5 teragrams of sulfur into the stratosphere. A teragram (Tg) is a million tonnes. Estimates of peak sulfur in particles ran from 3.7 to 6.7 Tg. Subtracting the peak from the injection cannot tell us how much SO₂ remained. Particles could already have left, and both estimates carry uncertainty. A typical removal time for stratospheric sulfate aerosol is about a year. That is how long it takes the burden to fall to 37% of its starting value [[1]](#kremser "Kremser et al. (2016) · §3.1.1 · Pinatubo injection and peak sulfur, general sulfate decay time.").

<a id="theory-15.2.1-p10"></a>
Now put the water back. If sulfuric acid makes up a fraction $f$ of the mass of a drop, each kilogram of sulfur in the drop represents 98/32 kilograms of acid. Divide by the acid fraction to find the solution mass $M$ per square metre,

<a id="theory-15.2.1-eq4"></a>
[Equation 15.2.1.4](#theory-15.2.1-eq4)

$$
M = \frac{98}{32}\frac{P}{f} .
$$

<a id="theory-15.2.1-p11"></a>
Return to our column with 1 mg of sulfur per square metre. For the size comparison and its plot, let all the acid stay overhead. At 70% acid by mass, the 0.632 mg of sulfur gives 1.94 mg of acid and 2.77 mg of solution per square metre. The acid fraction can change with temperature and water vapor [[2]](#sp "Seinfeld and Pandis (2016) · §5.7.1, p. 155 · Composition of stratospheric acid droplets."). Even if we know it exactly, we still have to distribute that solution among drops.

<a id="theory-15.2.2"></a>
## 15.2.2 Water perturbation and optical growth

### How much light leaves the beam?

<a id="theory-15.2.2-p1"></a>
Send a narrow beam straight down through the column. The *optical depth* $\tau$ of the droplets tells us what fraction of that direct beam gets through without scattering or absorption. The fraction is $e^{-\tau}$. At an optical depth of 0.01, about 1% leaves the direct beam. Scattered light can still reach the ground from other directions [[3]](#bh "Bohren and Huffman (1983) · p. 80, Eq. 3.47 · Attenuation and the direct beam.").

<a id="theory-15.2.2-p2"></a>
Take identical spherical droplets of radius $r$ in metres, far enough apart to scatter independently. With $\pi$ the circle constant, the orange ring in the [knowledge graph](#theory-15.2-fig2) encloses the projected area $\pi r^2$. The dark disc has area $Q\pi r^2$, the *extinction cross section*. The efficiency $Q$ compares the two areas. A light wave interacts with a drop beyond the limits of its geometric shadow, so $Q$ can exceed one [[3]](#bh "Bohren and Huffman (1983) · pp. 103–104, Eq. 4.62 and §4.4.2 · Extinction cross section and efficiency.").

<a id="theory-15.2.2-p3"></a>
Add the dark areas above one square metre and divide by that square metre. The result is dimensionless. To use the solution mass we just found, divide one drop’s extinction cross section by its mass and multiply by the mass per square metre [[3]](#bh "Bohren and Huffman (1983) · p. 80, Eq. 3.48 and following text · Cross section per volume and per mass."). For a solution density $\rho$ in kg m⁻³, the optical depth is

<a id="theory-15.2.2-eq1"></a>
[Equation 15.2.2.1](#theory-15.2.2-eq1)

$$
\tau = M\,\frac{3Q}{4\rho r} .
$$

<details class="theory-proof">
<summary>Show full derivation · Divide the area of one drop by its mass</summary>

<a id="theory-15.2.2-p4"></a>
Let $N$ count droplets per square metre along the vertical. Multiply that count first by the mass of a sphere and then by its extinction cross section.

<a id="theory-15.2.2-eq2" tabindex="-1"></a>
[Equation 15.2.2.2](#theory-15.2.2-eq2) · The same drops counted twice

$$
\begin{aligned}
M &= N\,\frac{4\pi r^3}{3}\rho,\\
\tau &= N\,Q\pi r^2 .
\end{aligned}
$$

<a id="theory-15.2.2-p5"></a>
Divide the second line by the first. The count and two powers of radius cancel, leaving $3Q/(4\rho r)$ in m² kg⁻¹. Multiply by $M$ to recover [Equation 15.2.2.1](#theory-15.2.2-eq1). For drops of different sizes, add the [contributions of the size classes](../optics/population-extinction.md#theory-8.3.2-p2). A single mean radius need not give the same result.

</details>

<a id="theory-15.2.2-p6"></a>
At fixed solution mass and density, doubling the radius halves the total projected area. But from 100 to 200 nm, $Q$ grows enough to more than make up for that lost area. Could size even hide a difference in how much sulfur has reacted?

### Which column dims the beam more?

<a id="theory-15.2.2-p7"></a>
Water vapor can help produce the OH that attacks SO₂. To isolate the effect on oxidation, use 12 days for a water-rich plume and 30 days for an ordinary, drier stratosphere. These times approximate a contrast inferred after the Hunga eruptions [[4]](#asher "Asher et al. (2023) · pp. 2–3 and Fig. 4 · Water, OH, fitted time and ordinary stratospheric comparison."). Start both columns with 1 mg of sulfur per square metre as SO₂. Compare them at age 12 days with no particle loss. Give every drop the same illustrative properties, 70% acid by mass, density 1,600 kg m⁻³ and refractive index 1.45. We choose the final radius in each column to test its effect.

<a id="theory-15.2.2-p8"></a>
Particula calculates $Q$ from the solution for light scattering by a sphere, called Mie theory [[3]](#bh "Bohren and Huffman (1983) · pp. 101 and 103, Eqs. 4.56–4.57 and 4.62 · Sphere coefficients and extinction."). Use a vacuum wavelength of 550 nm and an air refractive index of one. The imaginary part of the drop index is zero, so all extinction here comes from scattering.

```python
from math import exp

from particula.optics import get_mie_efficiencies

initial_sulfur = 1e-6  # kg of S per square metre, initially in SO2
age_days = 12
fast_loss = 0.0  # kg of S per square metre lost from the faster column
acid_mass_fraction = 0.70
solution_density = 1600  # kg/m³

print(f"Plume age: {age_days} days")
for oxidation_days in (12, 30):
    converted = 1 - exp(-age_days / oxidation_days)
    lost_sulfur = fast_loss if oxidation_days == 12 else 0.0
    particle_sulfur = initial_sulfur * converted - lost_sulfur
    if not 0 <= particle_sulfur <= initial_sulfur * converted:
        raise ValueError("Loss must be between zero and converted sulfur")
    acid_mass = particle_sulfur * (98 / 32)
    solution_mass = acid_mass / acid_mass_fraction
    print(f"Oxidation time: {oxidation_days} days, {converted:.1%} converted")
    for radius_nm in (100, 200):
        radius = radius_nm * 1e-9
        efficiency = get_mie_efficiencies(radius, 550e-9, 1.45 + 0j)
        area_per_mass = 3 / (4 * solution_density * radius)
        optical_depth = solution_mass * area_per_mass * efficiency.extinction
        print(f"  {radius_nm} nm radius, optical depth {optical_depth:.5f}")
```

```text
Plume age: 12 days
Oxidation time: 12 days, 63.2% converted
  100 nm radius, optical depth 0.00355
  200 nm radius, optical depth 0.01189
Oxidation time: 30 days, 33.0% converted
  100 nm radius, optical depth 0.00185
  200 nm radius, optical depth 0.00620
```

<a id="theory-15.2.2-p9"></a>
Compare the two output blocks at the same radius. In these columns with no particle loss, faster oxidation gives greater optical depth. Now compare the 100 nm drops in the faster case with the 200 nm drops in the slower one. The slower reaction converts only 33% of the sulfur against 63%, yet its optical depth is **1.75 times as large**. Between these radii $Q$ rises from 0.274 to 1.835. That more than compensates for the loss of projected area per kilogram.

<a id="theory-15.2.2-fig1"></a>
![Vertical optical depth at 550 nm after 12 days versus radius from 50 to 500 nm. The solid 12-day oxidation curve lies above the dashed 30-day curve. The solid curve rises from 0.0036 at 100 nm to 0.0119 at 200 nm. The dashed curve at 200 nm reaches 0.0062. Both peak near 320 nm and then decline.](../../images/volcanic-sulfate/optics.svg)

<a id="theory-15.2.2-p10"></a>
**Figure 15.2.2.1.** Each column starts with 1 mg of sulfur per square metre as SO₂ and loses no particles. The two filled points repeat the knowledge graph’s comparison at equal particle sulfur. Optical depth increases by a factor of 3.35. Follow the dotted steps instead and conversion falls from 63% to 33%, yet optical depth rises by a factor of 1.75. Both ratios use unrounded values.

<a id="theory-15.2.2-p11"></a>
Try doubling the radius again, this time from 250 to 500 nm. Replace `(100, 200)` with `(250, 500)` in the loop. Either curve now falls to 62% of its earlier value. The little ripples in the figure belong to identical spheres. A spread of radii smooths them by combining peaks and dips at different sizes. Replacing that spread by one mean radius can change the answer.

### What if particles leave?

<a id="theory-15.2.2-p12"></a>
Keep both radii at 100 nm. After 12 days the faster reaction has supplied 0.632 mg of particle sulfur per square metre and the slower one 0.330 mg. At the same size and composition, optical depth scales with the sulfur **still present**. The faster column starts with an advantage of 0.302 mg per square metre. If its extra loss exceeds that amount, it becomes the clearer column.

<a id="theory-15.2.2-p13"></a>
Let particles carry 0.350 mg of sulfur per square metre out of the faster column alone. Restore the original radii and set `fast_loss = 0.350e-6` in the program. This subtracts the lost sulfur in kg per square metre before the program converts the remainder to acid mass. Keep the loss between zero and the amount that has reacted.

<a id="theory-15.2.2-p14"></a>
Compare the two 100 nm results. Optical depth in the faster column drops from 0.00355 to 0.00159, below the slower column’s 0.00185. In that faster column 63% of the original gas reacted. Yet particles hold only 0.282 of the 0.650 mg of sulfur still overhead, or 43%. Which percentage would a sample give us?

### What did Hunga put overhead?

<a id="theory-15.2.2-p15"></a>
Hunga Tonga–Hunga Haʻapai erupted on 13 January 2022 and again, much more violently, on 15 January [[4]](#asher "Asher et al. (2023) · pp. 1–2 · Dates of the two eruptions."). How much sulfur was available? The Aura satellite’s Microwave Limb Sounder gave estimates of 146 ± 5 Tg of water vapor and 0.41 ± 0.02 Tg of SO₂ injected into the stratosphere. The highest SO₂ observations, near 35 km, were outside the instrument’s usual recommended pressure range [[5]](#millan "Millán et al. (2022) · Abstract and pp. 3–4 · Water and SO₂ estimates from microwave measurements."). The gas carried about 0.205 Tg of sulfur. That gives us a sulfur estimate independent of how much visible light the droplets scattered.

<a id="theory-15.2.2-p16"></a>
Over Réunion, balloon instruments measured SO₂ and water vapor and recorded how particles scattered light. Asher and colleagues inferred particle sizes and sulfur content assuming drops of sulfuric acid and water. In a wet part of the plume on 22 January, they estimated that particles held 90% of the sulfur in gas and particles combined. In a drier part two days later the share was 68% [[4]](#asher "Asher et al. (2023) · p. 2 and Fig. 2D · Local sulfur partition inferred from balloon profiles."). The balloons sampled different air. As in the [particle loss example](#theory-15.2.2-p14), the denominator is the sulfur still present in each sample. Neither gives the fraction converted across the plume.

<a id="theory-15.2.2-p17"></a>
What about the whole plume? The team combined balloon data with satellite measurements at 997 nm. On **3 February, 19 days after the main eruption**, they estimated 0.18 Tg of sulfur in particles against a background of less than 0.001 Tg [[4]](#asher "Asher et al. (2023) · pp. 3, 5–6 and Fig. 4A · Inferred burden, uncertainty and satellite scaling."). If only the original SO₂ supplied that sulfur, all the acid entered drops and none left, the central estimates give 0.18/0.205, or **88% converted**. The upper part of the particle estimate’s uncertainty range exceeds the entire assumed supply.

<a id="theory-15.2.2-p18"></a>
**How does that compare with the 12-day curve?** The team fitted the growth of the particle burden across several dates. With 0.205 Tg of starting sulfur they obtained about 12 days. Put that rounded time into [Equation 15.2.1.2](#theory-15.2.1-eq2) with no loss. At day 19 the model gives $1-e^{-19/12}$, or **79.5% converted**. That puts 0.163 Tg of sulfur in particles, within the uncertainty range for 3 February. The curve need not pass through the central estimate for any one day.

<a id="theory-15.2.2-p19"></a>
The fit depends on both the starting supply and what the drops contain. Asher and colleagues tested 0.195–0.215 Tg of starting sulfur and reported oxidation times of 10–14 days. When they assigned 0.09 Tg of the aerosol mass to material other than sulfuric acid, they obtained 15–18 days [[4]](#asher "Asher et al. (2023) · Fig. 4B and Methods, Estimating the SO₂ Lifetime · Starting amounts, regression and alternative composition."). As sulfuric acid, that 0.09 Tg would have held about 0.03 Tg of sulfur. Leaving that sulfur out means less SO₂ had to react in the same time, so the fitted oxidation time grows.

<a id="theory-15.2.2-p20"></a>
How secure is the starting amount? Ultraviolet observations gave 0.43–0.48 Tg of SO₂ for 15 January after subtracting the earlier eruption’s contribution. That range comes from extrapolation. The gas measurements themselves carry about 35% uncertainty [[6]](#carn "Carn et al. (2022) · Methods and p. 11, Fig. 7 · Measurement uncertainty, extrapolation to eruption time and correction for 13 January."). An infrared analysis of the atmospheric column inferred more than 1 Tg [[7]](#sellitto "Sellitto et al. (2024) · Abstract · Infrared estimate of injected SO₂."). The estimates disagree. As a sensitivity test, assign 1 Tg of SO₂ to the same plume. With 0.5 Tg of sulfur available, 0.18 Tg in particles requires only 36% conversion under the same assumptions. That change would require a new fit. How much of the atmospheric column entered the stratosphere remains uncertain.

### Was the haze unusually strong?

<a id="theory-15.2.2-p21"></a>
The answer depends on which eruptions we compare and how much SO₂ we assign to Hunga. Martinsson and colleagues used nighttime satellite laser measurements at 532 nm. They found a peak increase of 0.0087 in mean stratospheric optical depth over nearly the whole globe. Divide by their adopted 0.45 Tg of SO₂ and the result is 0.019 per Tg, about **3.7 times** the mean of 0.0052 per Tg. That mean gives equal weight to each of six other events [[8]](#martinsson "Martinsson et al. (2025) · p. 10682, Table 1 and Fig. 5c · Calbuco exclusion and mean increase of 0.0052 per Tg of SO₂."). The authors left out Calbuco because ash likely raised its optical depth. Include it and the factor falls to 3.2. Keep the six events but use 1 Tg of SO₂ for Hunga and the factor falls to 1.7. Our 550 nm example shows how size can change the ratio. It cannot reproduce a global observation at 532 nm on its own.

<a id="theory-15.2.2-p22"></a>
Could water have swollen the drops? In the fresh plume, Asher and colleagues estimated that water contributed about 30% of extinction [[4]](#asher "Asher et al. (2023) · p. 3, Discussion · Estimated water contribution in the fresh plume."). That percentage refers to light removed from the beam. The 30% water in our example refers to mass. In February, Martinsson and colleagues found an average relative humidity of only 4.2% at the water vapor peaks in selected profiles [[8]](#martinsson "Martinsson et al. (2025) · Fig. 5a–b · February humidity at peak water vapor."). In those profiles the main layer was warmer than the air near the base of the stratosphere. Water vapor there was far from saturation even after the large injection. The February profiles leave little room for swelling then, but tell us less about the first few days.

<a id="theory-15.2.2-p23"></a>
The volcano erupted through seawater. Could salt have supplied some of the early haze? Martinsson and colleagues proposed this possibility from the optical record [[8]](#martinsson "Martinsson et al. (2025) · Fig. 5d and discussion · Hypothesis of an early sea salt contribution."). Sea salt itself contains sulfate. Any sulfur carried in that way would enter our column already in particles, bypassing the SO₂ reaction. In a preprint, Vernier and colleagues report sodium and chloride on a balloon filter over Brazil in August 2022. The ion mass on the filter far exceeded what particle counts suggested, and the authors allow for contamination [[9]](#vernier "Vernier et al. (2026) · Preprint, §§3.2–3.3, Table 5 and §4.1 · Seawater reference, detected ions and unresolved mass discrepancy."). Even a clean sample in August could not tell us how much light salt scattered in January.

### Back in the yard

<a id="theory-15.2.2-p24"></a>
While the ash settles, SO₂ can keep supplying fresh acid for days to weeks. The tiny drops settle much more slowly than the 30 µm grain in the yard, so they can keep scattering sunlight after the ash stops falling. To find the fraction that reacted, start with the gas. If none escaped and oxidation was its only sink, that fraction is $1-G/S$. From the particles we get the same answer, $(P+L)/S$, only if we count losses and all the converted sulfur went into particles. Either way, follow the same air and check for other sources of sulfur.

<a id="theory-15.2.2-p25"></a>
> A plume in which less sulfur dioxide reacted can dim the Sun more. The size of the drops and how many remain overhead can reverse the answer.

<a id="theory-15.2.2-p26"></a>
The supply of fresh acid slows as the gas runs out. [What keeps a layer of particles aloft](../dynamics/stratospheric-layers.md#theory-15.3-p1) for months after that?

[Part III opening and symbols](../parts/part-iii/index.md) · [Index for Part III](../parts/part-iii/subject-index.md)

## Sources

<a id="kremser"></a>
[1] S. Kremser and others (2016). Stratospheric aerosol—Observations, processes, and impact on climate. *Reviews of Geophysics* 54, 278–335. [doi:10.1002/2015RG000511](https://doi.org/10.1002/2015RG000511). §§2.2–2.3, Fig. 3 and §3.1.1. Return to [oxidation](#theory-15.2.1-p1), [particle formation](#theory-15.2.1-p2) or [Pinatubo](#theory-15.2.1-p9).

<a id="sp"></a>
[2] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). §5.7.1, p. 155. Return to [the acid fraction](#theory-15.2.1-p11).

<a id="bh"></a>
[3] Craig F. Bohren and Donald R. Huffman (1983). *Absorption and Scattering of Light by Small Particles*. Wiley. [doi:10.1002/9783527618156](https://doi.org/10.1002/9783527618156). 1998 paperback, pp. 80, 101 and 103–104, Eqs. 3.47–3.48, 4.56–4.57 and 4.62. Return to [the beam](#theory-15.2.2-p1), [the dark disc](#theory-15.2.2-p2), [area per mass](#theory-15.2.2-p3) or [the Mie calculation](#theory-15.2.2-p8).

<a id="asher"></a>
[4] E. Asher and others (2023). Unexpectedly rapid aerosol formation in the Hunga Tonga plume. *Proceedings of the National Academy of Sciences* 120, e2219547120. [doi:10.1073/pnas.2219547120](https://doi.org/10.1073/pnas.2219547120). Pp. 1–3, 5–6, Figs. 2 and 4 and Eq. 2. Return to [the two oxidation times](#theory-15.2.2-p7), [the eruption dates](#theory-15.2.2-p15), [the local samples](#theory-15.2.2-p16), [the plume estimate](#theory-15.2.2-p17), [the fitted times](#theory-15.2.2-p19) or [water in the fresh plume](#theory-15.2.2-p22).

<a id="millan"></a>
[5] L. Millán and others (2022). The Hunga Tonga-Hunga Ha’apai hydration of the stratosphere. *Geophysical Research Letters* 49, e2022GL099381. [doi:10.1029/2022GL099381](https://doi.org/10.1029/2022GL099381). Abstract and pp. 3–4. Return to [the microwave measurements](#theory-15.2.2-p15).

<a id="carn"></a>
[6] S. A. Carn, N. A. Krotkov, B. L. Fisher and C. Li (2022). Out of the blue: Volcanic SO₂ emissions during the 2021–2022 eruptions of Hunga Tonga—Hunga Ha’apai (Tonga). *Frontiers in Earth Science* 10, 976962. [doi:10.3389/feart.2022.976962](https://doi.org/10.3389/feart.2022.976962). Methods and p. 11, Fig. 7. Return to [the ultraviolet estimate](#theory-15.2.2-p20).

<a id="sellitto"></a>
[7] P. Sellitto and others (2024). Observing the SO₂ and sulfate aerosol plumes from the 2022 Hunga eruption with the Infrared Atmospheric Sounding Interferometer (IASI). *Geophysical Research Letters* 51, e2023GL105565. [doi:10.1029/2023GL105565](https://doi.org/10.1029/2023GL105565). Abstract. Return to [the infrared estimate](#theory-15.2.2-p20).

<a id="martinsson"></a>
[8] B. G. Martinsson, J. Friberg and M. K. Sporre (2025). Stratospheric aerosol formed by intense volcanism–sea interaction during the 2022 Hunga Ha’apai eruption. *Atmospheric Chemistry and Physics* 25, 10677–10690. [doi:10.5194/acp-25-10677-2025](https://doi.org/10.5194/acp-25-10677-2025), CC BY 4.0. P. 10682, Table 1 and Fig. 5. Return to [the comparison of eruptions](#theory-15.2.2-p21), [February humidity](#theory-15.2.2-p22) or [sea salt](#theory-15.2.2-p23).

<a id="vernier"></a>
[9] H. Vernier and others (2026). Balloon observations suggesting sea salt injection into the stratosphere from Hunga Tonga-Hunga Ha’apai. *EGUsphere*, preprint. [doi:10.5194/egusphere-2025-6226](https://doi.org/10.5194/egusphere-2025-6226), CC BY 4.0. §§3.2–3.3, Table 5 and §4.1. Return to [the August sample](#theory-15.2.2-p23).

---
theorySection: true
theorySymbols:
  τ: local-vertical-optical-depth@theory-21.3.1-p3
  N: local-particles-per-ground-area@theory-21.3.1-p3
  C: local-extinction-cross-section@theory-21.3.1-p3
  T: local-direct-transmission@theory-21.3.1-p3
  e: local-natural-base@theory-21.3.1-p3
  λ: local-wavelength@theory-21.3.1-p3
  π: local-circle-constant@theory-21.3.1-p4
  r: local-particle-radius@theory-21.3.1-p4
  s: local-geometric-standard-deviation@theory-21.3.1-p4
  u: local-standard-normal-size@theory-21.3.1-p4
  Q: local-extinction-efficiency@theory-21.3.1-p4
  β: local-extinction-per-length@theory-21.3.1-p13
  z: local-height@theory-21.3.1-p13
  x: local-distance-fallen@theory-21.3.2-p8
  F: local-mass-production-rate-per-ground-area@theory-21.3.2-p8
  w: local-net-downward-speed@theory-21.3.2-p8
  a: local-growth-rate@theory-21.3.2-p8
  b: local-removal-rate@theory-21.3.2-p8
  κ: local-extinction-per-mass@theory-21.3.2-p8
  c: local-particle-mass-per-volume@theory-21.3.2-p13
description: Match two layers in two colors of light, then ask what made them. Follow acid through the clouds of Venus and haze down through Titan’s air to see why the height of a layer need not be the height where it formed.
---

# 21.3 Venus clouds and Titan haze

<a id="theory-21.3"></a>
<a id="theory-21.3-fig1"></a>
![Two model layers, acid spheres and haze-analog spheres, sit side by side with bars of transmitted light hanging below. The outer bars match at 37% for 556 nm, and the next pair match at 27% for 449 nm. At the center, the 408 nm bars differ, 23% for acid and 26% for the analog.](../../images/venus-clouds-and-titan-haze/toc.svg)

<a id="theory-21.3-p1"></a>
On Mars we traced [dust lifted from the ground](martian-dust-cycles.md#theory-21.2.1-p2). On Venus and Titan, particles can form in the air itself. Hang two layers in the same sunlight. Straight below each, 37% of the green light and 27% of the blue arrives directly. We count only light that was neither absorbed nor scattered on the way. Are they the same stuff? In our calculation, one layer is made of sulfuric acid, the main ingredient of the clouds of Venus. The other is a laboratory imitation of the haze on Titan, Saturn’s largest moon. A third color, violet, lets 23% through the acid and 26% through the imitation. To use that small gap, we need to know the particle sizes and how each material bends and absorbs light. Even then, it cannot tell us where the particles formed. For that we must follow them as they grow, fall and evaporate.

## Knowledge graph

<a id="theory-21.3-fig2"></a>
<img src="../../images/venus-clouds-and-titan-haze/map.svg" width="400" alt="Sunlight drives chemistry that supplies haze seeds on Titan and acid vapor on Venus. Both feed particle growth by condensing or sticking. Growth alters fall speed and light loss. Motion moves the layer. On Venus, drops also evaporate and the vapor rises to be used again. Titan's local haze peaks at 491 km, below a slant gas clue at 815 km, and haze increases again toward the bottom of the plot. The strongest light loss on one Venus probe descent, near 49 km, lies below the acid production peaks that different models put at 62 and 66 km. Adding local extinction over all heights gives vertical optical depth, which cannot give back the peak height. A thick, weak deck at 56.5 to 70 km and a thin, strong deck at 47.5 to 50.5 km have equal areas.">

<a id="theory-21.3-p2"></a>
Start with the Sun at the top. On both worlds sunlight breaks up gases, and new molecules follow. On Titan they supply haze seeds. On Venus they supply acid vapor, which condenses into droplets. *Photochemical* describes how the material was made. *Condensate* describes how vapor joined a particle. **One droplet can be both.**

<a id="theory-21.3-p3"></a>
Now follow the arrows down. Particles grow by condensing or sticking, which alters how fast they fall and how much light they block. Motion then moves the layer. On Venus, drops that sink into warmer air evaporate, and mixing carries the vapor back up.

<a id="theory-21.3-p4"></a>
The dark panel shows the result. On Venus, a probe found the strongest light loss below both modeled peaks in acid production, at 62 and 66 km. On Titan, haze peaks near 491 km, far below a peak near 815 km in the ratio of two gases. The haze value is *local*, meaning it describes one height. The gas ratio is *slant*, meaning each gas was added up along a tilted line of sight. We use the ratio as a clue to chemistry. Neither Titan curve measures how fast haze forms.

<a id="theory-21.3-p5"></a>
At the bottom, add up the *local extinction* over all heights. Local extinction is the rate at which the beam loses light per meter, as a fraction of the light still in it. The sum is a single number, the optical depth. A thick, weak layer and a thin, strong one can share it, so the crossed arrow warns that the sum cannot give back the height of the peak. What can that number still tell us?

<a id="theory-21.3.1"></a>
## 21.3.1 Venus cloud chemistry and altitude

<a id="theory-21.3.1-p1"></a>
Start with a layer whose main ingredient we know. High in the clouds of Venus, sunlight drives the reactions that make sulfuric acid. Sulfur dioxide picks up an oxygen atom, and the product reacts with water. In a widely used model of this chemistry, acid production peaks at 66 km in a layer only 3 km thick at half its maximum [[1]](#krasnopolsky "Krasnopolsky (2012) · p. 238 and Fig. 2 · Reactions, column rate, peak height and width of modeled acid production."). Earlier models put the peak near 62 km [[2]](#dai "Dai et al. (2022) · Preprint, PDF 12 · Production peaks near 62 km in earlier models and near 66 km in later ones."). These heights are calculated. We found no direct measurement of the production rate.

<a id="theory-21.3.1-p2"></a>
Could we recognize that acid by the light it removes? Before looking at a planet, try the easier problem in which we know everything.

### Match two layers in two colors

<a id="theory-21.3.1-p3"></a>
Send light straight down through a layer. Let $N$ be the number of particles above each square meter of ground, in m⁻², and $\bar C(\lambda)$ their mean extinction cross section in m² at wavelength $\lambda$. This is the average area of beam from which one particle removes light, by scattering or absorption. The product is the *vertical optical depth* $\tau$, which has no units. The fraction of light that arrives without being scattered or absorbed is the [direct transmission](../optics/population-extinction.md#theory-8.3.3-eq1) $T$, with $e$ the base of natural logarithms. A photon scattered down to the ground does not count.

<a id="theory-21.3.1-eq1"></a>
[Equation 21.3.1.1](#theory-21.3.1-eq1)

$$
\tau(\lambda)=N\,\bar C(\lambda),
\qquad
T(\lambda)=e^{-\tau(\lambda)}.
$$

<a id="theory-21.3.1-p4"></a>
The particles are spheres of many sizes. Their radii $r$, in m, follow a lognormal distribution by number, with median $r_\text{med}$ and geometric standard deviation $s$. Write each radius as $r=r_\text{med}s^{u}$, where $u$ follows the standard normal distribution. At $u=1$ the radius is $s$ times the median. A sphere’s cross section is its shadow area times an extinction efficiency $Q$, which depends on radius, wavelength and refractive index. With $\pi$ the circle constant, average over number,

<a id="theory-21.3.1-eq2"></a>
[Equation 21.3.1.2](#theory-21.3.1-eq2)

$$
\bar C(\lambda)=\int_{-\infty}^{\infty}
\pi r^2\,Q(r,\lambda)\,
\frac{e^{-u^2/2}}{\sqrt{2\pi}}\,du.
$$

<a id="theory-21.3.1-p5"></a>
Material enters through $Q$. Size enters through both $Q$ and the shadow area, so changing size can imitate a change of material. For $Q$ we use the exact solution for a homogeneous sphere, called Mie theory. It needs a refractive index $n+ik$, where $i$ is the imaginary unit, $n$ controls how light bends and $k$ how strongly it is absorbed. **In our inputs the haze analog bends light more than the acid does, and it also absorbs, most strongly in the violet.**

| Wavelength (nm) | Acid $n$ | Analog $n$ | Analog $k$ |
| ---: | ---: | ---: | ---: |
| 408.2 | 1.438 | 1.592 | 0.122 |
| 449.4 | 1.432 | 1.570 | 0.094 |
| 555.6 | 1.431 | 1.500 | 0.048 |

<a id="theory-21.3.1-p22"></a>
The acid values were measured on 75% sulfuric acid by weight at 300 K [[3]](#palmer "Palmer & Williams (1975) · p. 211, Table I, 75% columns, rows 24500, 22250 and 18000 cm⁻¹ · Real refractive index."). The table leaves absorption blank at these wavelengths, so we set $k=0$. The analog is a solid film grown at 300 K from a glowing mixture of 99% nitrogen and 1% methane [[4]](#mahjoub "Mahjoub et al. (2012) · NASA table, dataset 1 · Film made at 300 K from nitrogen and methane, n and k every 10 nm."). We interpolated its table to the acid wavelengths, linearly in $n$ and in $\ln k$, and calculated with unrounded values. The surroundings have an index of one, and the sizes extend seven standard deviations either side of the mean in log radius.

<a id="theory-21.3.1-p6"></a>
How did we make the layers in the opening match? Go back a step and give both materials the same sizes, with a median radius of 200 nm and $s=1.3$. For the acid at 555.6 nm, [Equation 21.3.1.2](#theory-21.3.1-eq2) gives $3.21\times10^{-13}$ m². We therefore need $N=3.12\times10^{12}$ m⁻² to reach a green optical depth of 1. The analog has a larger cross section and needs only $2.61\times10^{12}$ m⁻². Green now matches. Blue does not, with depths of 1.322 for the acid and 1.214 for the analog.

<a id="theory-21.3.1-p7"></a>
Can we mend it without touching the material? Take the ratio of the blue depth to the green depth. The number $N$ cancels, so at fixed $s$ only size can change that ratio. Vary the analog’s median radius between 110 and 240 nm until its ratio equals the acid’s, about 1.322. That happens at 180.5 nm. Then set $N=1/\bar C_\text{green}=3.615\times10^{12}$ m⁻² to restore the green depth of 1. **With material and width fixed, choose size for the color ratio, then number for the depth.** To see what gets through, spread each layer evenly over any height and follow the vertical beam.

```python
import numpy as np

from particula.optics import get_column_optics

height = 10_000.0  # m, uniform layer
# Vertical optical depths at 555.6, 449.4 and 408.2 nm
depth = np.array([
    [1.000, 1.322, 1.463],  # acid, 200 nm
    [1.000, 1.214, 1.199],  # analog, 200 nm
    [1.000, 1.322, 1.347],  # analog, 180.5 nm
])
extinction = depth / height  # m⁻¹
column = get_column_optics(extinction[..., None], [height])
for name, beam in zip(("acid", "analog", "matched"), column.transmission):
    print(name, *(f"{value:.3f}" for value in beam))
```

<a id="theory-21.3.1-p23"></a>
It prints the direct transmission in green, blue and violet.

| Layer | 555.6 nm | 449.4 nm | 408.2 nm |
| --- | ---: | ---: | ---: |
| Acid, 200 nm | 0.368 | 0.267 | 0.232 |
| Analog, 200 nm | 0.368 | 0.297 | 0.301 |
| Analog matched at 180.5 nm | 0.368 | 0.267 | 0.260 |

<a id="theory-21.3.1-p8"></a>
We had two adjustable quantities, size and number, and used them to match two colors. The third was free to disagree, and it did.

### Can a third color name the material?

<a id="theory-21.3.1-p9"></a>
No. It can only test a model whose sizes and refractive indices we have already stated. In violet, the matched analog transmits 2.8 percentage points more than the acid. The acid’s $n$ is uncertain by about 1% over most of the measured range [[3]](#palmer "Palmer & Williams (1975) · p. 208, abstract · Fractional uncertainty of 0.01 in n over most of the spectral range."), and we do not know how the errors at different wavelengths vary together. Try all eight ways of shifting the acid index up or down by 1% at each of the three wavelengths. Each time, reset the acid’s green depth to 1 and match the analog’s size and number again, searching the same 110 to 240 nm. All eight cases match, at radii from 162 to 201 nm. The gap of 2.8 points now runs from −0.6 to +6.4. It can even change sign. These are sensitivity tests, not confidence limits.

<a id="theory-21.3.1-p21"></a>
A wider spread in size nearly closes the gap. Return to the original acid layer. Give the analog a median radius of 50 nm, $s=2.06$ and $3.008\times10^{13}$ particles per square meter to restore the green depth of 1. It transmits 0.263 in blue and 0.236 in violet, within half a percentage point of the acid in both. **A third color can separate two fully specified models. Other sizes can bring them back together.**

<a id="theory-21.3.1-p10"></a>
These are laboratory spheres in an imaginary layer. They leave out the unidentified absorber that darkens Venus in ultraviolet and blue light [[5]](#titov "Titov et al. (2018) · PDF 5 · Unidentified ultraviolet and blue absorber in the upper cloud."). We also left out the clusters of grains used to model Titan’s haze later in this section. And nothing in [Equation 21.3.1.1](#theory-21.3.1-eq1) mentions height.

### Put height back

<a id="theory-21.3.1-p13"></a>
Let $z$ be height in m and $\beta(z)$ the local extinction from the map, in m⁻¹. It is a rate relative to the light still in the beam at that point. The beam keeps shrinking, so a value above 1 km⁻¹ never removes more light than there is. Vertical optical depth adds up the extinction from the bottom of a layer to its top.

<a id="theory-21.3.1-eq3"></a>
[Equation 21.3.1.3](#theory-21.3.1-eq3)

$$
\tau=\int_{z_\text{bottom}}^{z_\text{top}}\beta(z)\,dz
=\bar\beta\,(z_\text{top}-z_\text{bottom}).
$$

<a id="theory-21.3.1-p14"></a>
The bar marks the mean over the layer. Now take the clouds of Venus. A standard summary divides them into three decks and lists a range of optical depths for each at 630 nm [[5]](#titov "Titov et al. (2018) · PDF 5, Table 1 · Heights and optical depths of the cloud decks, after Esposito et al. (1983)."). The table does not name the path. We read its values as vertical because it lists them by altitude layer. Compare the top and bottom decks.

| Deck | Height (km) | Optical depth | Mean extinction (km⁻¹) |
| --- | ---: | ---: | ---: |
| Upper cloud | 56.5–70 | 6–8 | 0.44–0.59 |
| Lower cloud | 47.5–50.5 | 6–12 | 2.0–4.0 |

<a id="theory-21.3.1-p15"></a>
We divided each optical depth by the thickness of its deck. The optical depth ranges overlap, so we can try a depth of 8 in both decks. This is a choice for the calculation. The upper deck then removes light at a mean rate of 0.59 km⁻¹ and the lower deck at 2.67 km⁻¹. Through one uniform kilometer, that takes 45% of the direct light in the upper deck and 93% in the lower. The factor of 4.5 between the rates is simply 13.5 km divided by 3 km. **Equal optical depth, similar material, very different layers.** Sulfuric acid is the major constituent of both, although other elements were reported in the lower clouds [[5]](#titov "Titov et al. (2018) · PDF 5 · Sulfuric acid and lower cloud composition."). Did both decks form the same way?

### One material, two routes

<a id="theory-21.3.1-p16"></a>
Follow the acid after sunlight has done its part. A vapor condenses when its partial pressure exceeds the [saturation value](../thermodynamics/vapor-pressure.md#theory-4.1.1-p1) over the droplet, and in cold air that value is tiny. In the model of Dai and colleagues, new acid condenses close to where it forms. The droplets sink into warmer air and evaporate below the cloud base. Mixing carries this vapor back up into the cloud, where it condenses again. That upward flow at the base is seven times the flow of acid sinking from the region where chemistry makes it [[2]](#dai "Dai et al. (2022) · Preprint, PDF 17 · Upward vapor flux at cloud base against downward flux from the upper cloud."). In this model, the lower deck owes far more to recycled acid than to new acid.

<a id="theory-21.3.1-p17"></a>
So does the acid of Venus form a photochemical haze or a condensate cloud? Both words fit. Sunlight drove the chemistry that made the molecules. Condensation made the droplets, perhaps many times over. Temperature helps set the base of the lower deck, because droplets evaporate where the air is warm enough.

### What did a probe find?

<a id="theory-21.3.1-p18"></a>
In 1978 a Pioneer Venus probe carried a particle sizer down through the clouds and began recording at 66 km, about where the later model makes acid fastest. Its team listed the number and size of particles at each level [[6]](#knollenberg "Knollenberg & Hunten (1980) · p. 8041 for the start of measurements and p. 8053, Fig. 19, jagged curve on the bottom axis · Extinction at 600 nm inferred from the particle measurements."). Read from their plot, extinction at 600 nm has a modest peak near 60 km and a much stronger one near 49 km.

<a id="theory-21.3.1-p19"></a>
The strength of the lower peak depends on the largest particles. The probe sampled few of them. Those particles may not even be spheres [[6]](#knollenberg "Knollenberg & Hunten (1980) · p. 8046 for the sampling of large particles, and p. 8049 · Possible nonspherical shape.").

<a id="theory-21.3.1-p20"></a>
The strongest light loss therefore lies about 13 km below the earlier modeled peak and 17 km below the later one. It is tempting to read either gap as a journey, with acid forming high up and falling to 49 km. Yet recycling can supply the lower cloud, and larger particles alone can shift the peak. We have compared a model of an average atmosphere with one descent. **Neither gap can tell us how far a droplet fell.** Can we do better with gas and particles seen in the same beam of light?

<a id="theory-21.3.2"></a>
## 21.3.2 Titan photochemistry and layered haze

<a id="theory-21.3.2-p1"></a>
Titan’s air is mostly nitrogen with some methane. High up, ultraviolet light and energetic particles split both. The fragments build larger molecules such as acetylene (C₂H₂), and some of the products end up in solid haze [[7]](#fan "Fan et al. (2022) · Accepted manuscript, PDF 7 · Methane photolysis and electron impact on nitrogen."). For the light-driven step, the [photolysis frequency](../chemistry/actinic-flux.md#theory-2.2.3-p2) describes how often light splits a molecule by a given route. How much of the resulting material ends up in grains is a separate question. We call it a *photochemical haze* because reactions driven by light supply its material. That name does not say whether the material condensed, stuck or did both. In the early Cassini images a thin band stood apart from the main haze. Did this *detached haze layer* form where we see it?

### Watch a star set

<a id="theory-21.3.2-p2"></a>
On 23 February 2008, Cassini watched the star Epsilon Canis Majoris sink behind Titan’s atmosphere, near 7.5° S. The spectrograph on board covers far-ultraviolet light from 111.5 to 191.2 nm. As the line of sight dropped, gases and haze took their shares of the starlight. Fan and colleagues turned those shares into *slant columns*, the amount of each gas and of haze along the whole line of sight. Each column is labeled by its *tangent altitude*, the lowest height the beam reached [[7]](#fan "Fan et al. (2022) · Accepted manuscript, §2.1 for the wavelength range, PDF 12, Table 1, flyby T41i, and PDF 4 · Date, latitude, star and retrieval of slant columns."). Dividing the acetylene column by the methane column gives the gas ratio. Gas and haze here share one star, one place and one time.

<a id="theory-21.3.2-fig1"></a>
<img src="../../images/venus-clouds-and-titan-haze/profile.svg" width="420" alt="Two panels share a vertical axis of tangent altitude from 400 to 1000 km. On the left, titled Slant haze, the relative haze column reaches one at a local maximum at 487 km, inside a shaded search window from 450 to 550 km. It rises again toward 404 km and is much smaller above 600 km. On the right, titled Slant gas ratio, acetylene divided by methane has a one-point jump to 1.2% at 491 km. It stays below 1.9% up to 700 km, then reaches 4.1% at 815 km, inside a shaded window from 600 to 1000 km.">

**Figure 21.3.2.1.** Both panels use slant columns from the same setting star. Haze peaks at 487 km here and at 491 km in the local profile from the same archive. The gas ratio peaks near 815 km, a clue to chemistry rather than a measured production rate. The ratio also jumps at 491 km. That sample shares its height with the local haze peak, but one low methane value causes the jump, so we do not interpret it. Shading marks our search windows, 450–550 km for haze and 600–1000 km for the ratio. We divided haze by its value at 487 km and held that scale fixed. Bars show one standard deviation either side of values the archive marks as well constrained, its flag 0. To get them we divided the archived width, given in log₁₀ space, by $\sqrt{2}$. For the ratio we combined the two gas errors in quadrature, assuming independence. We then converted the bounds back to linear units. Open triangles are upper limits, and ticks at the right edges mark heights without a value. Data from Fan et al. (2022), [doi:10.5281/zenodo.6466566](https://zenodo.org/records/6466566), flyby T41i, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We converted logarithms to columns, took the ratio and drew this new plot.

<a id="theory-21.3.2-p3"></a>
Compare the two dotted lines, about 330 km apart. The haze rises again toward the lowest sample at 404 km, nearly reaching its value at 487 km. Neighboring points nearly tie with each maximum, so neither height is exact. Samples lie about 4.5 km apart, a spacing rather than a guaranteed resolution. How far apart the haze and the gases formed is still unknown.

<a id="theory-21.3.2-p4"></a>
What does the ratio tell us? Sunlight destroys methane and makes acetylene, so a high ratio points to active chemistry. Fan’s team explains the peak in this way, with the ultraviolet light running out below it [[7]](#fan "Fan et al. (2022) · Accepted manuscript, PDF 7 · Hydrocarbon to methane ratios peak near 800 km because of methane photolysis."). But a ratio counts molecules that are present. It is not the rate at which they are made, still less the rate at which haze is made. Transport and loss shape it too. **We have a clue to the source region, not a map of haze production.**

### A slanted path is not a height

<a id="theory-21.3.2-p5"></a>
The haze axis needs care as well. This star retrieval assumes 12.5 nm spheres with the optical properties of one laboratory haze analog [[7]](#fan "Fan et al. (2022) · Accepted manuscript, PDF 4 and 8 · Assumed sphere size and laboratory optical properties of the haze."). We use only the shape of the curve. Each point is a slant total, because the beam skims through the curved atmosphere and crosses every level above its tangent point. The local profile, worked back from such totals, peaks at 491 km, one sample above the slant peak at 487 km. With nearly tied neighbors, that one step does not measure an effect of geometry. Either way, haze peaks far below the gas ratio.

<a id="theory-21.3.2-p6"></a>
Slant and vertical depths can differ enormously. A second kind of evidence comes from Cassini’s cameras. Seignovert and colleagues used images from 2005 to 2007 to fit the brightness of Titan’s limb south of 10° N, with clusters of grains instead of small spheres. At 338 nm, a longer wavelength than the star measurement used, they found a slant optical depth $\tau_\text{slant}$ of $0.078\pm0.004$. If extinction fades upward by a factor $e$ every 35 km, the vertical depth $\tau$ **above** the tangent point at 500 km is only about 0.003 [[8]](#seignovert17 "Seignovert et al. (2017) · Preprint, PDF 5, Table 2 and Eq. 4 · Slant optical depth and its conversion to a vertical value."). That is more than twenty times smaller, for the same particles. Compare the two worlds only after accounting for the paths through their atmospheres.

### Let the haze fall

<a id="theory-21.3.2-p7"></a>
Could growth and motion alone put a layer hundreds of kilometers below its source? Build the simplest column that can do it. All the numbers below are invented for the test.

<a id="theory-21.3.2-p26"></a>
Young particles form in a thin sheet at 700 km and sink toward the bottom of our column at 300 km. As they sink, they stick together. Sticking moves mass from young particles to grown ones without adding any. Real sticking speeds up where particles are crowded. We simplify it to a constant rate, so the same fraction of the young mass turns into grown mass each second. We also hold the fall speed fixed as particles grow, which deliberately switches off one arrow on the map. Finally, we assume that a kilogram of grown particles blocks more light. Real clusters need not. Meanwhile sideways winds carry mass away. Which effect wins?

<a id="theory-21.3.2-p8"></a>
Three quantities describe the supply and the fall. The sheet supplies a steady mass flux $F$ in kg m⁻² s⁻¹. All of it is young, and nothing else enters from above. Everything sinks at a steady net speed $w$ in m s⁻¹, and $x=z_\text{source}-z$ is the distance fallen in m, with the source at $z_\text{source}=700$ km. We write $\beta(x)$ for the local extinction at that distance. Two more describe the light. Young particles have an extinction per mass $\kappa_1$ and grown ones $\kappa_2$, both in m² kg⁻¹. The last two are competing rates in s⁻¹, both positive. Growth turns a fraction $a\,dt$ of the young mass into grown mass in a short time $dt$, while winds remove a fraction $b\,dt$ of both. At steady state the local extinction is

<a id="theory-21.3.2-eq1"></a>
[Equation 21.3.2.1](#theory-21.3.2-eq1)

$$
\begin{aligned}
\beta(x)&=\frac{F}{w}\,e^{-bx/w}\\
&\quad\times\left[\kappa_2-(\kappa_2-\kappa_1)e^{-ax/w}\right].
\end{aligned}
$$

<a id="theory-21.3.2-p9"></a>
Read it from left to right. $F/w$ is the mass in each cubic meter just below the sheet. The first exponential gives the fraction of mass still in the column. The bracket is the extinction per kilogram of the mixture. It starts at $\kappa_1$, because all the mass enters young, and climbs toward $\kappa_2$. When growth wins at first, the peak sits where the gain in the bracket balances the loss of mass,

<a id="theory-21.3.2-eq2"></a>
[Equation 21.3.2.2](#theory-21.3.2-eq2)

$$
x_\text{peak}=\frac{w}{a}\ln\left[\left(1+\frac{a}{b}\right)
\left(1-\frac{\kappa_1}{\kappa_2}\right)\right].
$$

<a id="theory-21.3.2-p10"></a>
This holds when $\kappa_2/\kappa_1>1+b/a$ and the answer lies above the bottom of the column. If growth is too weak, the light loss is greatest at the source itself. Now choose $w=0.02$ m s⁻¹, a growth time $1/a$ of 79.3 days and a removal time $1/b$ of 347.2 days. Let extinction per mass rise fivefold, from 500 to 2,500 m² kg⁻¹. Then $w/a=137$ km and $a/b=4.38$, so

<a id="theory-21.3.2-eq3"></a>
[Equation 21.3.2.3](#theory-21.3.2-eq3)

$$
x_\text{peak}=137\ \text{km}\times\ln(5.38\times0.8)=200\ \text{km}.
$$

<a id="theory-21.3.2-p11"></a>
**All the mass enters at 700 km, yet extinction peaks near 500 km.** Keep the same supply and rates and the two populations moving together, but raise $w$ to 0.05 m s⁻¹. The formula then puts the peak 500 km down. The supply $F$ does not appear in it, so making more haze cannot move the peak. If the column ends at 300 km altitude, only 400 km down, extinction is still rising at the bottom and is greatest there. In both tests we held the fall speed fixed while particles grew. If growth also makes them fall faster, they spread farther apart, which can weaken the peak, move it or remove it.

<details class="theory-proof">
<summary>Show full derivation · Equations 21.3.2.4 to 21.3.2.6 · Balance the mass, then find the peak</summary>

<a id="theory-21.3.2-p13"></a>
Let $c_1$ and $c_2$ be the masses of young and grown particles per volume of air, in kg m⁻³. In steady state, the downward flow of each changes with $x$ only through growth and removal.

<a id="theory-21.3.2-eq4" tabindex="-1"></a>
[Equation 21.3.2.4](#theory-21.3.2-eq4) · Mass balance below the source

$$
\begin{aligned}
w\frac{dc_1}{dx}&=-(a+b)c_1,\\
w\frac{dc_2}{dx}&=ac_1-bc_2.
\end{aligned}
$$

<a id="theory-21.3.2-p14"></a>
All particles start young, so $c_1=F/w$ and $c_2=0$ at $x=0$. Add the lines. Growth cancels, and the total $c_1+c_2$ falls as $e^{-bx/w}$. The first line alone gives $c_1$.

<a id="theory-21.3.2-eq5" tabindex="-1"></a>
[Equation 21.3.2.5](#theory-21.3.2-eq5) · Mass at each distance fallen

$$
\begin{aligned}
c_1&=\frac{F}{w}e^{-(a+b)x/w},\\
c_1+c_2&=\frac{F}{w}e^{-bx/w}.
\end{aligned}
$$

<a id="theory-21.3.2-p15"></a>
Extinction is $\beta=\kappa_1c_1+\kappa_2c_2=\kappa_2(c_1+c_2)-(\kappa_2-\kappa_1)c_1$. Substitute to recover [Equation 21.3.2.1](#theory-21.3.2-eq1). Its units are (kg m⁻² s⁻¹)/(m s⁻¹) × m² kg⁻¹ = m⁻¹. Set the slope to zero and divide by the common factor.

<a id="theory-21.3.2-eq6" tabindex="-1"></a>
[Equation 21.3.2.6](#theory-21.3.2-eq6) · Where growth and loss balance

$$
\begin{aligned}
0&=-b\kappa_2+(a+b)(\kappa_2-\kappa_1)e^{-ax/w},\\
e^{ax/w}&=\frac{a+b}{b}\,\frac{\kappa_2-\kappa_1}{\kappa_2}.
\end{aligned}
$$

<a id="theory-21.3.2-p16"></a>
Take logarithms for [Equation 21.3.2.2](#theory-21.3.2-eq2). At $x=0$ the slope has the sign of $a(\kappa_2-\kappa_1)-b\kappa_1$. It is positive only if $\kappa_2/\kappa_1>1+b/a$, and the slope can vanish only once. In that case the peak lies below the source if the column extends that far. A step-by-step numerical solution of [Equation 21.3.2.4](#theory-21.3.2-eq4) also peaks at 200 km below the source.

</details>

### Can another history draw the same curve?

<a id="theory-21.3.2-p17"></a>
Yes, at every height. In a rival column the particles leave the same sheet fully grown. They never change and none are lost. Instead we vary their net speed with height. A changing wind is one way this could happen. The same production passes every level, so the local mass is $F$ divided by the net downward speed $w_\text{rival}$. Choose the speed that copies [Equation 21.3.2.1](#theory-21.3.2-eq1),

<a id="theory-21.3.2-eq7"></a>
[Equation 21.3.2.7](#theory-21.3.2-eq7)

$$
w_\text{rival}(x)=\frac{\kappa_2F}{\beta(x)}.
$$

<a id="theory-21.3.2-p18"></a>
Particles pile up where they slow down. To compare the two, return to $w=0.02$ m s⁻¹ in the growing column. Choose $F$ so that adding up $\beta$ from 700 to 300 km gives a vertical depth of 0.003. That borrows Titan’s scale and is not a measured total for these heights. It takes $F\approx1.17\times10^{-13}$ kg m⁻² s⁻¹, and we give the rival the same flux. With that flux, the faster column above has a depth of only about 0.0011. The rival starts at 0.100 m s⁻¹, slows down to the peak and then speeds up again. In the table, $x$ is 50 km at a height of 650 km. The last two columns give extinction per mass, which is the bracket in [Equation 21.3.2.1](#theory-21.3.2-eq1) for the growing column and $\kappa_2$ for the rival. We calculated with the unrounded flux.

| Height $z$ (km) | $\beta$, both (10⁻⁹ m⁻¹) | $w_\text{rival}$ (m s⁻¹) | Per mass, growing (m² kg⁻¹) | Per mass, varying speed (m² kg⁻¹) |
| ---: | ---: | ---: | ---: | ---: |
| 650 | 5.98 | 0.049 | 1,110 | 2,500 |
| 600 | 7.60 | 0.038 | 1,540 | 2,500 |
| 500 | 8.53 | 0.034 | 2,040 | 2,500 |
| 400 | 8.07 | 0.036 | 2,280 | 2,500 |

<a id="theory-21.3.2-p19"></a>
**Same source, same optical depth, same extinction at every height, different lives.** A sharper picture in the same color cannot separate them. A measurement of *mass concentration* can. This is the mass of particles in each cubic meter of air, in kg m⁻³, and it must be taken beside the extinction and independently of it. Divide the local extinction by it to get extinction per mass. At 650 km the growing column holds $5.4\times10^{-12}$ kg m⁻³ and the rival only $2.4\times10^{-12}$, for the same light loss. Where should we sample? At 650 km their extinctions per mass differ by 1,390 m² kg⁻¹, and at 400 km by only 220. With comparable precision at both heights, go high, just below the source, before the growing particles catch up. A second color would help only if growth changes the color.

<a id="theory-21.3.2-p28"></a>
One sample is enough here because we stated both values in advance. Suppose the rival’s extinction per mass is constant but unknown. Set it to 1,110 m² kg⁻¹, choose the speed again, and it matches the growing column’s extinction everywhere and its mass at 650 km. At 400 km it still has 1,110, while the growing column has reached 2,280. **When the values are unknown, sample two heights.** A change in extinction per mass rules out every rival that holds it constant. It does not prove that growth caused the change.

<a id="theory-21.3.2-p27"></a>
Would timing do instead? Let production flare briefly, with speeds and rates unchanged. The arrival time adds up $dx/w$ over the path. From 700 to 500 km that takes 116 days in the growing column and 55 days in the original rival. But suppose we do not know the rival’s flux. Multiply its flux and its speed at every height by the ratio of the rival’s time to the growing column’s, 55.4/115.7 or about 0.48. Its extinction stays the same, and its pulse now also reaches 500 km in 116 days. A second height exposes it, because the pulse passes 650 km after 19 days instead of 29. Matching at 650 km instead would take a different factor, about 0.31. **One arrival time can be tuned to match with one number, just as particle number matched the green optical depth.**

### The real layer moved

<a id="theory-21.3.2-p20"></a>
Does motion matter on Titan itself? Two more studies followed the detached layer in Cassini camera images. Their observations overlap with those of the limb study above, so count all three as one line of evidence. The star measurement used a different instrument. From 2004 to 2008 the layer stayed at 500 ± 20 km [[9]](#seignovert21 "Seignovert et al. (2021) · Preprint, PDF 7, §3.1 · Stable altitude of the detached layer before equinox."). Around the 2009 equinox it fell 80 km in 100 days, slowed, and later disappeared. It came back in two steps, at 450 ± 20 km and a year later at 510 ± 20 km [[10]](#west "West et al. (2018) · Preprint, PDF 1 and 3 · Descent of 80 km during 100 days and two-stage reappearance.").

<a id="theory-21.3.2-p21"></a>
West and colleagues found that the drop matches the speed of clusters settling under gravity, as if the rising air that had held them up had failed [[10]](#west "West et al. (2018) · Preprint, PDF 3–4 · Free fall and the loss of ascending winds as the interpretation of the descent."). The images show an optical feature descending. They do not follow single particles, and a change in production or in the particles’ optical properties could also move a peak. Whatever the cause, a layer that sinks 80 km in 100 days cannot serve as a fixed marker of its source.

### What would settle it?

<a id="theory-21.3.2-p22"></a>
Suppose you find a new layer and know its optical depth in one color. Choose the next measurement by the question you want to close.

| Measure next | It can test | It leaves open |
| --- | --- | --- |
| Optical depth in more colors | A stated material and size distribution | Other sizes and materials that also fit, and where particles formed |
| Extinction at each height | Thick and weak against thin and strong | Whether particles formed at the peak |
| Vapor and temperature at each height | Whether vapor can condense there | How the vapor was made |
| Mass concentration beside extinction, just below the suspected source | Stated histories that predict different extinction per mass there | Histories that predict the same value, and what supplied the material |
| The same pair at a second, lower height | Whether extinction per mass changes on the way down | What caused the change |
| The same layer again later | Whether the peak moves, and how fast | Falling, wind, or a change in production or optical properties |

<a id="theory-21.3.2-p23"></a>
> Optical depth tells us how much light a layer removes along one path in one color. More colors can reject a material and size we propose, and a height profile shows where the light is lost. Neither names the source. On Venus, sunlight makes the acid and condensation makes the droplets, more than once. On Titan, haze peaked far below a clue to its chemistry, and later the layer moved. Even two identical extinction profiles can hide growth in one layer and a changing fall speed in the other. **To tell our two histories apart with comparable precision at each height, measure mass concentration beside extinction just below the suspected source.** If the rival’s extinction per mass is constant but unknown, [compare two heights](#theory-21.3.2-p28) to test whether it changes.

<a id="theory-21.3.2-p29"></a>
What carries over from Earth’s air? The physics does. Direct light fades with optical depth in the same way, Mie theory describes spheres of any material, vapor condenses and evaporates around its saturation value, and a layer’s mass still balances supply, fall and loss. The inputs must be found again for each world, among them refractive index, particle shape and temperature. Two shortcuts fail. Photochemical haze and condensate cloud are not always separate things, and the height of a peak does not by itself locate a source.

<a id="theory-21.3.2-p24"></a>
In the [suspension calculation](suspension.md#theory-21.1.2-p6), mixing carried dust back up. Our falling column has one dimension, two kinds of particle and no mixing or evaporation. It shows what is possible and was not fitted to either world. We found no measurement of haze or acid production to set beside a light-loss profile from the same place and time.

<a id="theory-21.3.2-p25"></a>
A probe fell through Venus, and a star set behind Titan. Both gave us height. For a planet around another star we may have only a spectrum. Can [one spectrum](retrieving-layers-on-distant-worlds.md#theory-21.4-p1) determine cloud height and grain size together?

[Part VII opening and symbols](../parts/part-v/index.md) · [Index for this part](../parts/part-v/subject-index.md)

## Sources

<a id="krasnopolsky"></a>
[1] V. A. Krasnopolsky (2012). A photochemical model for the Venus atmosphere at 47–112 km. *Icarus* 218, 230–246. [doi:10.1016/j.icarus.2011.11.012](https://doi.org/10.1016/j.icarus.2011.11.012). [Open copy](https://www.issibern.ch/teams/venusso2/multimedia/pdf/Krasnopolsky_12.pdf#page=9), p. 238 and Fig. 2.
[Return to acid production](#theory-21.3.1-p1).

<a id="dai"></a>
[2] L. Dai, X. Zhang, W. D. Shao, C. J. Bierson and J. Cui (2022). A simple condensation model for the H₂SO₄–H₂O gas-cloud system on Venus. *Journal of Geophysical Research: Planets* 127, e2021JE007060. [doi:10.1029/2021JE007060](https://doi.org/10.1029/2021JE007060). [Preprint](https://arxiv.org/abs/2207.10238), PDF 12 and 17.
Return to [the production heights](#theory-21.3.1-p1) or [recycled acid](#theory-21.3.1-p16).

<a id="palmer"></a>
[3] K. F. Palmer and D. Williams (1975). Optical constants of sulfuric acid; application to the clouds of Venus? *Applied Optics* 14, 208–219. [doi:10.1364/AO.14.000208](https://doi.org/10.1364/AO.14.000208). [Open copy](https://www.cfa.harvard.edu/hitran/HITRAN2012/Aerosols/papers/palmer_williams_h2so4_1975.pdf), p. 208 and p. 211, Table I.
Return to [the refractive index](#theory-21.3.1-p22) or [its uncertainty](#theory-21.3.1-p9).

<a id="mahjoub"></a>
[4] A. Mahjoub, N. Carrasco, P.-R. Dahoo, T. Gautier and others (2012). Influence of methane concentration on the optical indices of Titan’s aerosols analogues. *Icarus* 221, 670–677. [doi:10.1016/j.icarus.2012.08.015](https://doi.org/10.1016/j.icarus.2012.08.015). [NASA Optical Constants Database, dataset 1](https://ocdb.smce.nasa.gov/dataset/Mahjoub_2012_Icarus_dataset-1_gastholin_N2-CH4_99-1_300K). We interpolated between the rows at 400 and 410, 440 and 450, and 550 and 560 nm. We read the database table, not the article.
[Return to the haze analog](#theory-21.3.1-p22).

<a id="titov"></a>
[5] D. V. Titov, N. I. Ignatiev, K. McGouldrick, V. Wilquet and C. F. Wilson (2018). Clouds and hazes of Venus. *Space Science Reviews* 214, 126. [doi:10.1007/s11214-018-0552-z](https://doi.org/10.1007/s11214-018-0552-z). [Open copy](https://ora.ox.ac.uk/objects/uuid:8b6555b8-41b1-4d29-a949-7a805020fcc4), PDF 5, Table 1. The table credits Esposito et al. (1983). It does not explain what its ranges represent, and we did not read the original.
Return to [the unidentified absorber](#theory-21.3.1-p10), [the cloud decks](#theory-21.3.1-p14) or [their composition](#theory-21.3.1-p15).

<a id="knollenberg"></a>
[6] R. G. Knollenberg and D. M. Hunten (1980). The microphysics of the clouds of Venus: results of the Pioneer Venus Particle Size Spectrometer experiment. *Journal of Geophysical Research* 85, 8039–8058. [doi:10.1029/JA085iA13p08039](https://doi.org/10.1029/JA085iA13p08039). [Open copy](https://www.astrobio.k.u-tokyo.ac.jp/imamura/wp/wp-content/uploads/2020/08/Knollenberg_Hunten_1980.pdf), pp. 8041, 8046, 8049 and 8053, Fig. 19.
Return to [the probe’s descent](#theory-21.3.1-p18) or [its limits](#theory-21.3.1-p19).

<a id="fan"></a>
[7] S. Fan, D. Zhao, C. Li, D. E. Shemansky and others (2022). Seasonal variations of chemical species and haze in Titan’s upper atmosphere. *The Planetary Science Journal* 3, 130. [doi:10.3847/PSJ/ac6953](https://doi.org/10.3847/PSJ/ac6953). [Accepted manuscript](https://arxiv.org/abs/2204.07259), §2.1 and PDF 4, 7, 8 and 12. [Data archive](https://zenodo.org/records/6466566), files `T41i_LOS.csv` for slant columns and `T41i_Den.csv` for local values, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Return to [Titan’s chemistry](#theory-21.3.2-p1), [the setting star](#theory-21.3.2-p2), [the gas ratio](#theory-21.3.2-p4) or [the haze column](#theory-21.3.2-p5).

<a id="seignovert17"></a>
[8] B. Seignovert, P. Rannou, P. Lavvas, T. Cours and R. A. West (2017). Aerosols optical properties in Titan’s detached haze layer before the equinox. *Icarus* 292, 13–21. [doi:10.1016/j.icarus.2017.03.026](https://doi.org/10.1016/j.icarus.2017.03.026). [Preprint](https://arxiv.org/abs/1704.00842v1), PDF 5, Table 2 and Eq. 4.
[Return to slant and vertical depth](#theory-21.3.2-p6).

<a id="seignovert21"></a>
[9] B. Seignovert, P. Rannou, R. A. West and S. Vinatier (2021). Haze seasonal variations of Titan’s upper atmosphere during the Cassini mission. *The Astrophysical Journal* 907, 36. [doi:10.3847/1538-4357/abcd3b](https://doi.org/10.3847/1538-4357/abcd3b). [Preprint](https://arxiv.org/abs/2102.05384v1), PDF 7, §3.1.
[Return to the steady layer](#theory-21.3.2-p20).

<a id="west"></a>
[10] R. A. West, B. Seignovert, P. Rannou, P. Dumont and others (2018). The seasonal cycle of Titan’s detached haze. *Nature Astronomy* 2, 495–500. [doi:10.1038/s41550-018-0434-z](https://doi.org/10.1038/s41550-018-0434-z). [Preprint](https://arxiv.org/abs/1804.10842), PDF 1, 3 and 4.
Return to [the descent](#theory-21.3.2-p20) or [its interpretation](#theory-21.3.2-p21).

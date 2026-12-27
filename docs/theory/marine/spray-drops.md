---
theorySection: true
theorySymbols:
  R: local-bubble-radius@theory-11.2.1-p3
  r: local-drop-radius@theory-11.2.1-p3
  l: local-viscous-or-capillary-length@theory-11.2.1-p4
  μ: local-water-viscosity@theory-11.2.1-p4
  ρ: local-density@theory-11.2.1-p4
  γ: local-surface-tension@theory-11.2.1-p4
  g: local-gravitational-acceleration@theory-11.2.1-p34
  n: local-drops-per-bubble@theory-11.2.1-p7
  B: local-bubble-bursting-rate-density@theory-11.2.1-p17
  p: local-drop-size-distribution@theory-11.2.1-p17
  f: local-drop-production-spectrum@theory-11.2.1-p17
  F: local-surface-number-flux@theory-11.2.1-p17
  P: local-white-area-creation-rate@theory-11.2.1-p32
  M: local-bubbles-per-white-area@theory-11.2.1-p32
  y: local-particle-yield@theory-11.2.1-p32
  c: local-drop-to-bubble-radius-ratio@theory-11.2.1-p18
  s: local-bubble-spectrum-slope@theory-11.2.1-p21
  h: local-relative-humidity@theory-11.2.2-p6
  S: local-salinity@theory-11.2.2-p8
  m: local-salt-mass@theory-11.2.2-p9
  π: local-circle-constant@theory-11.2.2-p9
  κ: local-hygroscopicity-parameter@theory-11.2.2-p12
  V: local-volume-in-one-drop@theory-11.2.2-p12
  N: local-cumulative-number-flux@theory-11.2.2-p17
  a: local-ratio-of-two-radii@theory-11.2.2-p17
description: Follow one bursting bubble to its jet drops, film drops and dry salt, then see which drop sizes bubbles can supply and which the wind tears from the crests.
---

# 11.2 Bubbles, jets and spray drops

<a id="theory-11.2"></a>
<a id="theory-11.2-fig1"></a>
![Two separate panels show the same bubble size, 0.5 millimeters in radius, in two settings. In the left panel a bubble bursting alone throws up about 5 jet drops. An arrow from the top drop, which is the first, shows it drying from a radius of 66 micrometers to a salt particle of 17 micrometers. The film drop count for a bubble alone is marked as still open. In the right panel a model for bubbles bursting in a crowd gives about 1 jet drop and about 40 fine film drops per bubble. The film drops vary in size around a mean radius of 0.23 micrometers. The counts in the two panels belong to different settings and do not add. The drawn sizes are not to scale.](../../images/spray-drops/toc.svg)

<a id="theory-11.2-p1"></a>
Which part of the spectrum can a bubble population explain? A *spectrum* here is a count of drops sorted by size. Bubbles of many sizes can supply drops with radii from tens of nanometers to a few hundred micrometers. Strong wind also tears drops straight from the wave crests, from about 20 µm up to several millimeters. Where the two ranges overlap, size alone does not say which process made a drop. Take one bubble of radius 0.5 mm in seawater. When it bursts alone, the hole it leaves throws up a jet of water that breaks into about 5 *jet drops*, the first with a radius near 66 µm. In a model of one laboratory crowd, where neighbors disturb each other, it gives about one jet drop, and about 40 *film drops* from its thin cap, with a mean radius of 0.23 µm. The two settings do not add. To predict how many drops leave the sea, we also need to know how often bubbles of each size burst. And to compare sizes, we need to know whether a radius belongs to a fresh drop, a drop in humid air or a dry particle. The fresh 66 µm drop leaves a salt particle near 17 µm.

## Knowledge graph

<a id="theory-11.2-fig2"></a>
<img src="../../images/spray-drops/graph.svg" width="360" alt="Concept map in ten numbered steps, asking which part of the spectrum a bubble population can explain. It starts at bursting bubbles, which have a bursting rate for each size. The example has a radius of 0.5 millimeters. Two routes, film and jet, each keep two settings apart. For a bubble alone, the cavity throws up about 5 jet drops, the first near 66 micrometers, and the film drop count is not settled. In the crowd model, a bubble gives about 1 jet drop and about 40 fine film drops with a mean radius of 0.23 micrometers. The film route adds fine and rim drops, and the jet route adds larger drops. Both routes feed the central statement, drop spectrum equals bursting rate times drops per bubble times share at each drop size, added up over bubble sizes, with film and jet counts both taken for a bubble alone or both from the crowd model. In a separate branch, wind above about 10 meters per second tears spume from the crests, from about 20 micrometers to several millimeters, with no bubble. Both branches land on one axis of radius at formation. Its bands are typical ranges, not limits. Film drops have two bands there, fine film drops mostly below 1 micrometer and rim film drops from millimeter bubbles, whose mean radii run from 1 to 50 micrometers. Single film drops can be larger. Jet drops reach a few hundred micrometers. Jet drops and spume overlap from about 20 micrometers to a few hundred, where size alone cannot name the source. Two steps are marked as holding for the ocean. A drop shrinks to about half its formation radius at 80 percent humidity and dries to about a quarter, so 66 micrometers becomes 17. Salinity sets both sizes, about a half and a quarter of the formation radius at 35 grams per kilogram but about 0.3 and 0.15 at 7. The values at 80 percent use the approximate rule that a drop there has twice its dry radius. Salinity also changes how bubbles merge.">

<a id="theory-11.2-p2"></a>
Start at the bursting bubble (1) and read its film (2) and its jet (3) within one setting, alone or in the crowd model. For each bubble size, the central panel (4) multiplies how often bubbles burst, how many drops each makes, and what share of those drops falls in a chosen interval of drop radius. Then it adds up all bubble sizes. Now go back to the top right. Wind (5) bypasses this calculation and tears *spume* (6) from the crests. Every route lands on one axis (7), the radius $r_0$ at *formation*, the moment a drop leaves the water. Find a drop of 30 µm there. It could come from a jet, from a torn crest, or from the *rim*, the thick edge of a cap film as it tears open. The rim band shows mean radii, so single rim drops can be larger. In the air the drop shrinks to suit the humidity (8), and if it dries out it leaves a *residue* (9), the solid particle that remains. Salinity (10) sets both of those sizes, a half and a quarter in ocean water, and also changes the bubbles. What does one bubble contribute?

<a id="theory-11.2.1"></a>
## 11.2.1 Film drops and jet drops

<a id="theory-11.2.1-p1"></a>
[Section 11.1](wave-breaking.md#theory-11.1.2-p17) counted the white water where bubbles burst. Now look at a single bubble there. It floats up and rests at the surface. Above the air is a thin sheet of water, the *cap film*. Below it is a rounded hollow in the water, the *cavity*. The film drains, thins and breaks. The drops made from the film are *film drops*.

<a id="theory-11.2.1-p2"></a>
The open cavity cannot last. Surface tension pulls its walls inward, and ripples run down the wall and meet at the bottom. There they push up a thin column of water, the *jet*. The jet is unstable and pinches off a few drops at its tip. These are *jet drops*. The two routes use different water. The film is thin and spread out, so its drops are mostly tiny. The jet is a single thick column, so its drops are few and large. How large depends on the bubble.

### How large is a jet drop?

<a id="theory-11.2.1-p3"></a>
Let $R$ be the radius of the bubble and $r$ the radius of a drop, both in m. The bubble’s radius is that of a sphere with the same volume of air. Throughout this subsection the drop’s radius is taken at formation, before any water evaporates. An old rule says that a jet drop is one tenth as large as its bubble. Blanchard gave it for bubbles in seawater smaller than 500 µm in *diameter* [[1]](#blanchard "Blanchard (1989) · abstract · Top jet drop about one tenth of the bubble diameter, for bubbles below 500 µm diameter in seawater."). The rule cannot hold at every size, because two forces compete as the cavity closes. Surface tension drives the flow, and viscosity, the water’s internal friction, damps it.

<a id="theory-11.2.1-p4"></a>
A length measures this contest. Let $\mu$ be the viscosity of the water, in Pa s, $\rho_\text{w}$ its density, in kg m⁻³, and $\gamma$ its surface tension, in N m⁻¹. Together they form the viscous length $l_\mu$, in m. The *Laplace number* La is the bubble radius counted in these lengths, a pure number,

<a id="theory-11.2.1-eq1"></a>
[Equation 11.2.1.1](#theory-11.2.1-eq1)

$$
l_\mu=\frac{\mu^2}{\rho_\text{w}\gamma},\qquad
\text{La}=\frac{R}{l_\mu} .
$$

<a id="theory-11.2.1-p5"></a>
A large La means that viscosity matters little. For seawater at 20 °C, take $\rho_\text{w}=1025$ kg m⁻³, $\gamma=0.0734$ N m⁻¹ and $\mu=1.08\times10^{-3}$ Pa s [[2]](#calvo "Gañán-Calvo (2017) · Table I · Density, surface tension and viscosity of seawater."). Then $l_\mu=15.5$ nm, and our 0.5 mm bubble has $\text{La}=32{,}000$. Gañán-Calvo collected published measurements of the first, or *top*, jet drop and fitted its radius $r_\text{top}$ with

<a id="theory-11.2.1-eq2"></a>
[Equation 11.2.1.2](#theory-11.2.1-eq2)

$$
r_\text{top}=0.6\,l_\mu
\left[\sqrt{\text{La}}\left(\sqrt{\frac{\text{La}}{541}}-1\right)\right]^{5/4} .
$$

<a id="theory-11.2.1-p6"></a>
The number 541 is the Laplace number at which the predicted drop shrinks to nothing [[2]](#calvo "Gañán-Calvo (2017) · Eq. 8 and text on its fitted constants · Top drop radius for Bond numbers below 0.1. The value 541 is one over the square of the fitted Ohnesorge number, 0.043."). We use the fit from La of about 1,000, a bubble radius of 16 µm, up to a radius of 0.85 mm, where gravity begins to matter. For the 0.5 mm bubble it gives 66 µm, or 0.13 of the bubble’s radius. A 250 µm bubble gives 26 µm, close to one tenth. A 50 µm bubble gives only 2.3 µm, less than half of what the old rule predicts. Doubling a bubble from 250 to 500 µm multiplies the drop by 2.6, not by 2.

<a id="theory-11.2.1-p33"></a>
The drops of one jet are not all the same size. For a bubble bursting alone, with La between 900 and 300,000, Berny and colleagues give their *mean* radius as $0.008\,l_\mu\text{La}^{5/4}$ [[3]](#berny "Berny et al. (2021) · Eq. 7, p. 8 · Mean radius of the jet drops of one isolated bubble, for Laplace numbers from 900 to 300,000."). In seawater [gravity ends the jets](#theory-11.2.1-p10) before that upper value, near La of 170,000. The mean is 54 µm for the 0.5 mm bubble, a little below its top drop. The two fits come from different data. Below La of about 7,700, a bubble radius of 0.12 mm at 20 °C, the mean comes out above the first drop, 3.0 against 2.3 µm for a 50 µm bubble. Use the top-drop fit for the first drop and the mean for the average over all of them.

<a id="theory-11.2.1-p7"></a>
While the drops grow with the bubble, their number falls. Let $n$ be the average number of drops per burst, for bubbles of one radius in one setting, alone or in a crowd. For a bubble that bursts alone, Berny and colleagues also fitted the count from simulations and compared it with laboratory counts [[3]](#berny "Berny et al. (2021) · Eqs. 6 and 7, p. 8 · Mean number and mean radius of the jet drops of one isolated bubble, and the sharp fall in number above a Laplace number of 100,000."),

<a id="theory-11.2.1-eq3"></a>
[Equation 11.2.1.3](#theory-11.2.1-eq3)

$$
n_\text{jet}=145\,\text{La}^{-1/3} .
$$

<a id="theory-11.2.1-p8"></a>
The 0.5 mm bubble makes 4.6 drops on average, and the 50 µm bubble makes 9.8. The simulations behind this count start near La of 1,000. Above La of about 100,000, a radius of 1.55 mm, the count falls much faster than the formula. We use it between those two values.

### Where do jet drops stop?

<a id="theory-11.2.1-p9"></a>
Jet drops have a limit at each end. In a small bubble, viscosity suppresses the jet. The top-drop fit, extended below its range, reaches zero at $\text{La}=541$, a radius of 8.4 µm at 20 °C. Cold water is more viscous, which moves the limit to larger bubbles. To see by how much, suppose the viscosity is half again as large, as in water near 4 °C (an assumed value), and keep the rest. Then $l_\mu$ grows 2.25 times, to 34.9 nm, and the limit moves from 8.4 to 19 µm. The top drop of a 100 µm bubble shrinks from 6.9 to 4.2 µm. A review by Deike puts the smallest useful bubble, at La near 900, between 10 and 30 µm depending on temperature [[4]](#deike "Deike (2022) · section 5.2, p. 213 · Lower limit for jet drops at a Laplace number of about 900.").

<a id="theory-11.2.1-p34"></a>
In a large bubble, gravity suppresses the jet. With $g=9.81$ m s⁻² the gravitational acceleration, gravity and surface tension balance over the *capillary length* $l_\text{c}$, in m. The *Bond number* Bo compares the bubble with it,

<a id="theory-11.2.1-eq4"></a>
[Equation 11.2.1.4](#theory-11.2.1-eq4)

$$
l_\text{c}=\sqrt{\frac{\gamma}{\rho_\text{w}g}},\qquad
\text{Bo}=\left(\frac{R}{l_\text{c}}\right)^2 .
$$

<a id="theory-11.2.1-p10"></a>
Here $l_\text{c}=2.7$ mm. The fit for the top drop was made for Bo below 0.1, which is the 0.85 mm we quoted. A bubble much smaller than this sits almost wholly under the surface as a sphere. A larger one spreads into a shallow dome, and its cavity is too flat to focus a jet. In the simulations of Berny and colleagues, jet drops end near $\text{Bo}=1$, at a bubble radius of about 2.7 mm [[3]](#berny "Berny et al. (2021) · p. 8 · One jet drop at a Laplace number of 200,000 and none above, linked to a bubble radius of 2.7 mm."). A review by de Leeuw and colleagues puts the typical limit at 2 mm [[5]](#leeuw "de Leeuw et al. (2011) · paragraph 13, p. 4 · Typically no jet drops from bubbles above 2 mm radius."). Between the two limits, jet drops run from about 0.5 to 500 µm in radius [[3]](#berny "Berny et al. (2021) · p. 1, Plain Language Summary and abstract · Jet drops from 0.5 to 500 µm, and submicrometer jet drops from bubbles of 10 to 40 µm.").

<a id="theory-11.2.1-fig1"></a>
<img src="../../images/spray-drops/plot.svg" width="415" alt="Two panels share a logarithmic axis of bubble radius from about 5 micrometers to 5 millimeters. Panel a shows the radius of the first jet drop divided by the bubble radius. The Gañán-Calvo curve rises from near zero at 8 micrometers, through 0.046 at a 50 micrometer bubble, which gives a 2.3 micrometer drop, and 0.13 at a 0.5 millimeter bubble, which gives a 66 micrometer drop. It is thin and dashed below 16 micrometers and above 0.85 millimeters, where the fit is extended beyond its range. The Blanco-Rodríguez and Gordillo curve is slightly higher at 50 micrometers and slightly lower at 0.5 millimeters. Circles mark the 50 micrometer and 0.5 millimeter bubbles. A dotted level line marks one tenth, which both curves cross near 0.25 millimeters. Shaded bands are labeled jet suppressed, by viscosity below 8.4 micrometers, where the Gañán-Calvo fit extended below its range reaches zero, and by gravity above about 2.7 millimeters, the approximate cutoff in simulations. Neither edge is a measured count of zero. Panel b shows jet drops per bubble on a logarithmic axis. For one bubble alone, drawn as long black dashes with squares, the count falls from 9.8 at 50 micrometers to 4.6 at 0.5 millimeters. In a crowd, drawn as short magenta dashes with diamonds, it falls from 2.0 to 0.94.">

[**Figure 11.2.1.1.**](#theory-11.2.1-fig1) What one bubble’s jet delivers. Read up from a bubble radius to get the size of its first drop in (a) and the number of its drops in (b). (a) First drop radius as a share of the bubble radius. Both curves rise across the dotted line at one tenth, so the old rule is right only near a bubble radius of 0.25 mm. The circles mark the 50 µm and 0.5 mm bubbles. The thin dashed parts of the blue curve extend the first fit beyond its range, 16 µm to 0.85 mm. The second fit, by Blanco-Rodríguez and Gordillo, is drawn as [tabulated by Mazzatenta and colleagues](#theory-11.2.1-p12) and stops at the ends of its own range, 17 and 604 µm. (b) Jet drops per bubble, in two separate settings, one bubble alone (black, long dashes, squares) and the [crowd model](#theory-11.2.1-p25) (magenta, short dashes, diamonds). At 0.5 mm, an average of 0.94 means about 94 jet drops from 100 bursts, and one burst can give several. The line for one alone stops at 1.55 mm, where the count begins to fall faster. The crowd line covers 30 to 2,300 µm, the range its authors used. In both panels the shaded bands mark where the jet is suppressed in seawater at 20 °C, below 8.4 µm (viscosity, where the extended fit reaches zero) and above about 2.7 mm (gravity, where simulated jet drops end). Neither edge is a measured count of zero.

<a id="theory-11.2.1-p11"></a>
The code repeats the calculation for four bubbles, in plain Python because Particula has no model of bubbles or spray at this version. Its last two columns are separate settings. The first is a bubble alone. The second is the [crowd model](#theory-11.2.1-p25) explained below, which gives $30\,\text{La}^{-1/3}$ jet drops for bubble radii of 30 to 2,300 µm. A dash marks a bubble outside the range of a formula. Before you run it, predict how the ratio in the fourth column will change from the 50 to the 500 µm bubble.

```python
density = 1025.0  # kg m-3, seawater at 20 degrees C
surface_tension = 0.0734  # N m-1
viscosity = 1.08e-3  # Pa s
gravity = 9.81  # m s-2
viscous_length = viscosity**2 / (density * surface_tension)  # m
smallest_laplace = 1 / 0.043**2  # 541, where the top-drop fit reaches zero

print("bubble (um)  Laplace  top drop (um)  ratio  alone  in a crowd")
for bubble_radius in (20e-6, 50e-6, 250e-6, 500e-6):  # m
    laplace = bubble_radius / viscous_length
    bond = density * gravity * bubble_radius**2 / surface_tension
    drop_size = ratio = drops_alone = drops_in_crowd = "-"
    if laplace >= 1000 and bond < 0.1:  # range of the top-drop fit
        excess = (laplace / smallest_laplace) ** 0.5 - 1
        drop_radius = 0.6 * viscous_length * (laplace**0.5 * excess) ** 1.25
        drop_size = f"{drop_radius * 1e6:.3g}"
        ratio = f"{drop_radius / bubble_radius:.3f}"
    if 1000 <= laplace <= 100_000:  # range of the count for a bubble alone
        drops_alone = f"{145 * laplace ** (-1 / 3):.1f}"
    if 30e-6 <= bubble_radius <= 2300e-6:  # range of the crowd model
        drops_in_crowd = f"{30 * laplace ** (-1 / 3):.1f}"
    print(
        f"{bubble_radius * 1e6:11.0f}  {laplace:7.0f}  {drop_size:>13}"
        f"  {ratio:>5}  {drops_alone:>5}  {drops_in_crowd:>10}"
    )
```

```text
bubble (um)  Laplace  top drop (um)  ratio  alone  in a crowd
         20     1290          0.383  0.019   13.3           -
         50     3225           2.29  0.046    9.8         2.0
        250    16125           25.7  0.103    5.7         1.2
        500    32251           66.2  0.132    4.6         0.9
```

<a id="theory-11.2.1-p12"></a>
From 50 to 500 µm the ratio almost triples. Does another fit agree? Blanco-Rodríguez and Gordillo’s law, as tabulated by Mazzatenta and colleagues, is $r_\text{top}=0.20\,R\,[1-(0.033^2\,\text{La})^{-1/4}]$, for La above 1,111 and Bo up to 0.05. It gives ratios of 0.054, 0.102 and 0.118 at 50, 250 and 500 µm [[6]](#mazz "Mazzatenta et al. (2025) · Table 3 and its caption, arXiv p. 20 · The law of Blanco-Rodríguez and Gordillo (2020) and its range, as tabulated there. The three ratios are our calculation."). The two laws differ by up to 18% at these sizes, but both show the ratio rising with bubble size.

### Which bubbles make film drops?

<a id="theory-11.2.1-p13"></a>
Film drops have no single law of this kind. Different experiments looked at different bubbles, so we take four results one at a time. The first is a count from single bubbles between 1 and more than 6 mm in diameter, by Blanchard and Syzdek. In seawater the yield peaked at about 75 film drops per bubble, for diameters of 2 to 2.5 mm, or radii of 1 to 1.25 mm. It fell below 5 at radii of both 0.75 and 1.4 mm [[7]](#syzdek "Blanchard & Syzdek (1988) · abstract · Film drops per bubble against bubble diameter in seawater."). More film does not simply mean more drops. Our 0.5 mm bubble sits at the small end of their range, below the radius where the yield had already dropped under 5.

<a id="theory-11.2.1-p14"></a>
The second result comes from the review by de Leeuw and colleagues. Film drops have formation radii from below 10 nm to several hundred micrometers, but most are smaller than 1 µm. Bubbles below about 1 mm in radius typically make none [[5]](#leeuw "de Leeuw et al. (2011) · paragraph 12, p. 4 · Range of film drop radii at formation, and the bubble radius below which there are typically none.").

<a id="theory-11.2.1-p43"></a>
The third result contradicts the claim that small bubbles make none. Jiang and colleagues found that smaller bubbles, with caps of radius 73 to 1,080 µm, did release submicrometer drops. After drying, their diameters peaked at about 30 to 100 nm, or dry radii of 15 to 50 nm. In ocean water the formation radius is [about four times the dry radius](#theory-11.2.2-p5), so roughly 60 to 200 nm. The authors attribute them to a *flapping* of the cap film, which waves like a flag as it retracts and sheds drops [[8]](#jiang "Jiang et al. (2022) · Figs. 2–4 and accompanying text · Submicrometer drops from bubbles with cap radius 73 to 1,080 µm, attributed to film flapping."). A cap is part of a larger sphere than the bubble. For small bubbles its radius is about twice our $R$ [[9]](#comment "Gañán-Calvo (2022) · letter · Cap radius about twice the volume-equivalent bubble radius."), so those caps belong to bubbles of very roughly 35 to 540 µm.

<a id="theory-11.2.1-p15"></a>
That reading is disputed. Gañán-Calvo compared the counts for bubbles with La below 10,000. They are at least 30 times smaller than known counts of jet drops, so jets from smaller bubbles could explain the particles [[9]](#comment "Gañán-Calvo (2022) · letter, text and Fig. 1 · Counts attributed to flapping compared with jet drop counts at Laplace numbers below 10,000."). Jiang and colleagues reject this argument in a reply [[10]](#reply "Jiang et al. (2022) · reply letter · Rejects jet drops as the source of the measured submicrometer particles."). We do not settle it here.

<a id="theory-11.2.1-p16"></a>
The fourth result concerns larger drops. Millimeter bubbles can also shed film drops from the *rim*, the thick edge that gathers as the film opens. Mazzatenta and colleagues, adapting the law of Lhuissier and Villermaux, tabulate 10 to 120 drops per bubble for bubbles of 0.9 to 10 mm radius, with *mean* drop radii of 1 to 50 µm. Single drops spread around those means. In their own crowd this law gave far fewer drops than the jets did at the same drop sizes, because so few bubbles were large enough [[6]](#mazz "Mazzatenta et al. (2025) · Table 3, arXiv p. 20, and p. 21 · The rim law of Lhuissier and Villermaux (2012) as adapted there, and its small share of the drops in that experiment."). Film drops therefore come in two groups, a fine one mostly below 1 µm in formation radius and a larger one from rims. A drop of 10 µm may have come from a rim or from a jet.

<a id="theory-11.2.1-p41"></a>
Jets reach the fine sizes too. A dry *diameter* of 1 µm is a dry radius of 0.5 µm, or about 2 µm at formation by the same factor of four. A bubble of 46 µm radius gives a top drop of that size, and smaller bubbles give smaller ones. In one laboratory study jet drops supplied up to 43% of the submicrometer particle number [[11]](#wang "Wang et al. (2017) · abstract · Jet drops contribute up to 43 percent of submicrometer sea spray particle number."). A particle smaller than 1 µm in dry diameter is therefore not proof of a film drop. How do all these drops add up beneath a whitecap?

### From bubbles to a spectrum

<a id="theory-11.2.1-p17"></a>
A whitecap holds bubbles of many sizes. Let $B(R)\,dR$ be the number of bubbles with radius between $R$ and $R+dR$ that burst per area of sea and per second. Then $B$ has units of m⁻² s⁻¹ per m of bubble radius. Each makes $n(R)$ drops. As in [counting fragments per breakup](../dynamics/breakup-fragments.md#theory-5.5.1-p7), keep the number produced separate from the share in each size interval. Let $p(r|R)\,dr$ be the share of those drops with radius between $r$ and $r+dr$, so $p$ integrates to 1 over all $r$. The *drop spectrum* $f(r)$ is the number of drops formed per area and time and per unit of drop radius, in m⁻² s⁻¹ m⁻¹. Integrated over drop radius, this $f$ gives the flux $F$ of [Section 11.1](wave-breaking.md#theory-11.1.2-p17), in m⁻² s⁻¹. It is not the $f_j$ there, which was counted per white area. Add up the bubbles to get

<a id="theory-11.2.1-eq5"></a>
[Equation 11.2.1.5](#theory-11.2.1-eq5)

$$
f(r)=\int B(R)\,n(R)\,p(r|R)\,dR .
$$

<a id="theory-11.2.1-p18"></a>
Film and jet drops each have their own $n$ and $p$, and their two integrals are added. The simplest case shows how the integral works. Suppose every bubble makes the same number $n$ of drops, and each drop has a fixed share $c$ of its bubble’s radius, so $r=cR$. Then

<a id="theory-11.2.1-eq6"></a>
[Equation 11.2.1.6](#theory-11.2.1-eq6)

$$
f(r)=\frac{n}{c}\,B\!\left(\frac{r}{c}\right) .
$$

<a id="theory-11.2.1-p19"></a>
To find the drops at radius $r$, look up the bubbles at $r/c$, multiply by the drops each one makes, and divide by $c$. The division is needed because the drops are squeezed into a range of radius $c$ times as wide. With $c=0.1$ and $n=5$, drops of 10 µm come from bubbles of 100 µm, and $f$ is 50 times $B$. The total number of drops is still 5 per bubble.

<details class="theory-proof">
<summary>Show full derivation · From a bubble population to a drop spectrum</summary>

<a id="theory-11.2.1-p20"></a>
**One size per bubble.** Bubbles between $R$ and $R+dR$ make $n\,B(R)\,dR$ drops per area and time. Each has radius $r=cR$, so $R=r/c$ and $dR=dr/c$. The same drops, counted by their own radius, number $f(r)\,dr$. Set the counts equal and substitute.

<a id="theory-11.2.1-eq7" tabindex="-1"></a>
[Equation 11.2.1.7](#theory-11.2.1-eq7) · Same drops, counted by bubble and by drop

$$
\begin{aligned}
f(r)\,dr&=n\,B(R)\,dR \\[4pt]
&=n\,B\!\left(\frac{r}{c}\right)\frac{dr}{c} .
\end{aligned}
$$

<a id="theory-11.2.1-p26"></a>
Divide by $dr$ to get [Equation 11.2.1.6](#theory-11.2.1-eq6). In [Equation 11.2.1.5](#theory-11.2.1-eq5) this case puts all of $p$ at the one radius $r=cR$, a *point mass*. Any interval around $cR$ holds a share of 1, and an interval that leaves it out holds 0. Now integrate $f$ over all $r$. With $r=cR$ and $dr=c\,dR$, the factor $c$ cancels and the total is $n\int B\,dR$, which is $n$ drops per bubble.

</details>

<a id="theory-11.2.1-p23"></a>
What does the sea supply for $B$? Beneath breaking waves, Deane and Stokes found that the density of bubbles, which we read as a number per volume of water and per radius, falls as $R^{-3/2}$ below a break near a radius of 1 mm and more steeply, as $R^{-10/3}$, above it [[12]](#deane "Deane & Stokes (2002) · abstract · Bubble density against radius on either side of a scale of about 1 mm."). That is a concentration in the water. $B$ is a rate at the surface, and the two are not the same.

<a id="theory-11.2.1-p35"></a>
Bubbles reach the surface by rising. In a steady supply, their concentration at each size just below the surface, times their rise speed, gives the rate at which they arrive. It also gives $B$, if every bubble bursts at the size at which it arrives, without merging or being lost [[6]](#mazz "Mazzatenta et al. (2025) · Eq. 1 and text, arXiv p. 13 · Rising bubbles balanced against bubbles bursting at the surface, with coalescence there left out."). If two bubbles merge first, two arrivals make one burst, at a larger radius. Larger bubbles also rise faster, so they arrive more often than their concentration suggests. Suppose the speed grew in proportion to $R$, an assumption for illustration only. A concentration falling as $R^{-3/2}$ would then give a bursting rate falling as $R^{-1/2}$. A spectrum measured in the water is therefore not a measured $B$.

<a id="theory-11.2.1-p36"></a>
Whatever the slope of $B$ turns out to be, the jet passes it on to the drops in altered form. Suppose, for illustration, that the bursts themselves did fall as $R^{-3/2}$, and give every drop of a jet the mean radius for its bubble. With the count for a bubble alone, the drop spectrum then falls as $r^{-5/3}$. This leaves out the spread of sizes within one jet. The next derivation shows the steps.

<details class="theory-proof">
<summary>Show full derivation · From the slope of the bubbles to the slope of the drops</summary>

<a id="theory-11.2.1-p21"></a>
**Slopes.** Let the *bursting rate* follow a power law, $B\propto R^{-s}$, with $s$ a pure number. Keep one drop size per bubble. With $c$ and $n$ constant, $f\propto r^{-s}$ and the slope is unchanged. Real jets have neither constant. Give every jet drop from a bubble the [mean radius](#theory-11.2.1-p33) for that bubble, $r\propto R^{5/4}$, and use the count $n\propto R^{-1/3}$. Then $R\propto r^{4/5}$ and $dR/dr\propto r^{-1/5}$, and the spectrum is the product of three powers.

<a id="theory-11.2.1-eq8" tabindex="-1"></a>
[Equation 11.2.1.8](#theory-11.2.1-eq8) · Slope of the jet-drop spectrum

$$
\begin{aligned}
f(r)&=n\,B\,\frac{dR}{dr} \\[4pt]
&\propto r^{-4/15}\;r^{-4s/5}\;r^{-1/5}
=r^{-(12s+7)/15} .
\end{aligned}
$$

<a id="theory-11.2.1-p22"></a>
Now borrow the two slopes measured in the water and assume that the bursting rate has them too. A slope of $s=3/2$ gives $f\propto r^{-5/3}$. Deike’s review reports the same exponent for jet drops, also taking $-3/2$ for the bubbles that burst at the surface [[4]](#deike "Deike (2022) · section 5.2, text after Eq. 27 · Jet drop spectrum with exponent of minus five thirds from bursting bubbles with exponent of minus three halves."). A slope of $s=10/3$ gives $f\propto r^{-47/15}$, an exponent of about −3.1. That second slope covers only a narrow range, because it needs bubbles larger than about 1 mm and the count law ends at 1.55 mm. Neither exponent is a measured slope of drops at sea.

</details>

<a id="theory-11.2.1-p24"></a>
Which bubbles supply most of the jet drops? The trapped air cannot tell us. Bubbles above the break in the bubble spectrum, which lies at 1 to 2 mm in typical breaking waves, hold about 95% of the air. Bubbles below 50 to 200 µm rise so slowly that turbulence may keep them from surfacing at all [[4]](#deike "Deike (2022) · section 2 and Eq. 5, and section 5.2 · Share of entrained air above the Hinze scale, and slow rise of small bubbles."). The 95% is a share of volume. If no bubble below the break surfaced, that share would be the same, and those bubbles would supply no jet drops.

<a id="theory-11.2.1-p42"></a>
For the bubbles that do burst, the answer depends on the slope of $B$. Compare intervals whose end radii have the same ratio, such as 50 to 100 and 100 to 200 µm. These are equal steps in $\ln R$, and their width grows as $R$. Use the count for a bubble alone within its range. If $B$ falls as $R^{-3/2}$, smaller bubbles supply more of the jet drops. If $B$ falls only as $R^{-1/2}$, as in the [example with rising bubbles](#theory-11.2.1-p35), larger bubbles supply slightly more. The reason is that each step supplies $R\,B\,n_\text{jet}$ drops, with $n_\text{jet}\propto R^{-1/3}$, which goes as $R^{-5/6}$ in the first case and as $R^{1/6}$ in the second. To find the share from each side of the break, we need the bursting rate at the surface.

<a id="theory-11.2.1-p32"></a>
The integral also explains the [yield $y$ of Section 11.1](wave-breaking.md#theory-11.1.2-p35), the number of particles from one whitecap per peak white area, in m⁻². Let $P$ be the rate at which peak white area is made, as a fraction of the sea per second, in s⁻¹. Let $M(R)\,dR$ be the number of bubbles with radius between $R$ and $R+dR$ that burst per peak white area made, so $M$ has units of m⁻² per m of bubble radius. Then $B=PM$. Put this in [Equation 11.2.1.5](#theory-11.2.1-eq5), integrate over the counted drop sizes and take $P$ outside,

<a id="theory-11.2.1-eq9"></a>
[Equation 11.2.1.9](#theory-11.2.1-eq9)

$$
\begin{aligned}
F&=\int f(r)\,dr=P\,y, \\[4pt]
y&=\iint M(R)\,n(R)\,p(r|R)\,dR\,dr .
\end{aligned}
$$

<a id="theory-11.2.1-p37"></a>
The yield is thus the drops of all the whitecap’s bubbles, added up. It needs a count of drops per bubble that holds inside a whitecap.

### What does “per bubble” mean in a crowd?

<a id="theory-11.2.1-p25"></a>
In [Figure 11.2.1.1b](#theory-11.2.1-fig1) the crowd line lies well below the line for a bubble alone. In a whitecap bubbles crowd together, touch, merge and disturb each other. To illustrate this we adapt the crowd model of Mazzatenta and colleagues, which describes a laboratory tank and not the sea. In it, a bubble of radius 30 to 2,300 µm makes $30\,\text{La}^{-1/3}$ jet drops, and a bubble of radius 70 to 1,000 µm makes 40 fine film drops [[6]](#mazz "Mazzatenta et al. (2025) · Table 3, arXiv p. 20, and p. 21 · Jet and film drops per bubble in the crowd model, and their ranges of bubble radius."). We put our seawater values into these laws and assume that they still hold. Over its range the jet count then runs from 2.4 to 0.6.

<a id="theory-11.2.1-p40"></a>
A spectrum needs sizes as well as counts. The crowd model takes the first-drop fit as the *mean* radius of the jet drops, up to a bubble radius of 2.3 mm, well past the 0.85 mm where we stop it. That is a modeling choice. The authors also write the fit with 550 as the critical Laplace number. We keep the 541 of [Equation 11.2.1.2](#theory-11.2.1-eq2), so our adapted mean is the same 66 µm. For the fine film drops the mean radius is $0.40\,(R/l_\text{c})^{1/3}$ µm, which gives 0.23 µm for our bubble. The share $p$ of [Equation 11.2.1.5](#theory-11.2.1-eq5) is a gamma distribution about each mean, of order 11 for jet drops and order 4 for fine film drops [[6]](#mazz "Mazzatenta et al. (2025) · Eq. 2, arXiv p. 18, and Table 3 with its caption, p. 20 · Mean drop radii, the critical Laplace number of 550, and the gamma distributions about the means with their orders."). The 40 counts *all* the fine film drops. For our bubble, by our calculation, about 39 of them fall below 0.5 µm and one above.

<a id="theory-11.2.1-p39"></a>
Here is our 0.5 mm bubble in both settings.

| For one 0.5 mm bubble | Alone | Crowd model, adapted |
| --- | --- | --- |
| Jet drops | 4.6 | 0.94 |
| Radius of the jet drops | first 66 µm, mean 54 µm | mean 66 µm |
| Fine film drops | not settled | 40 |
| Radius of the fine film drops | not settled | mean 0.23 µm |

<a id="theory-11.2.1-p45"></a>
Work within one column. For the bubble alone, older film counts suggest [few or none](#theory-11.2.1-p14). Jiang and colleagues [found fine drops](#theory-11.2.1-p43) from bubbles up to about this size, but [their origin is disputed](#theory-11.2.1-p15).

<a id="theory-11.2.1-p29"></a>
A small example shows how much the choice of what to count matters. Take 100 crowded bubbles, 50 of radius 50 µm and 50 of radius 500 µm. By the crowd model, the small ones make 2.0 jet drops each. The large ones make 0.94 jet drops and 40 film drops each. Two simplifications complete the example. The model gives no film count at 50 µm, and we set that unknown count to zero. We also put every jet drop above 0.5 µm in radius and every film drop below it, which ignores the spread of the film drops. The total is about 2,150 drops.

| Bubbles counted | Drops counted | Drops per bubble |
| --- | --- | ---: |
| All 100 | All | 21.5 |
| Only the 50 large ones | All | 43 |
| All 100 | Only above 0.5 µm radius | 1.5 |

<a id="theory-11.2.1-p30"></a>
The same bursts give 1.5, 21.5 or 43. The 43 divides every drop by the large bubbles only. The drops the large bubbles made themselves would give 41. Both simplifications matter. If each small bubble also made 40 film drops, the 21.5 would become 41.5. If the film drops kept their [spread](#theory-11.2.1-p40), about one in 40 would pass the cut, and the 1.5 would become 2.0. A yield per bubble needs both of its ranges, the bubbles in the denominator and the drops in the numerator, or it cannot be used in [Equation 11.2.1.5](#theory-11.2.1-eq5).

<a id="theory-11.2.1-p27"></a>
Published yields need the same care, because the number 40 turns up in more than one of them. On an Atlantic cruise, Hultin and colleagues let a jet of seawater plunge into a tank and found a peak of 40 to 50 particles per bubble [[13]](#hultin "Hultin (2010) · thesis summary, p. 29, with pp. 26–28 for the instruments · Peak yield in fresh Atlantic seawater, particle range and bubble range."). Mazzatenta and colleagues also drew a line of 40 drops per bubble through all their measurements. That line is not the 40 film drops of their model. Compare what was counted.

| Yield | Bubbles counted | Drops counted | Drops per bubble |
| --- | --- | --- | --- |
| Crowd model, film drops | radius 70 to 1,000 µm | all fine film drops, mean formation radius about 0.1 to 0.3 µm | 40, assumed |
| Same study, measured fine drops | radius 70 to 1,200 µm | formation radius below 0.5 µm | about 50 to 100 |
| Same study, line through all cases | radius below 2 mm, inferred from surface counts | formation radius 0.05 to 500 µm | about 40 |
| Hultin and colleagues | 30 to 1,000 µm, about 4 cm below the surface, radius or diameter not stated | dry diameter 0.02 to 2.2 µm | peak, 40 to 50 |

<a id="theory-11.2.1-p28"></a>
Only the first row is an $n$ for [Equation 11.2.1.5](#theory-11.2.1-eq5). The last two rows look alike but do not confirm each other. Their bubbles, drops and statistics differ, and so does the water, which was artificial in one study and natural in the other. The measured yields of Mazzatenta and colleagues are also not ratios of two rates. They divide drops per volume of air by bubbles per volume of water, with an uncertainty of about a factor of 2 [[6]](#mazz "Mazzatenta et al. (2025) · p. 6, pp. 9–11, Eq. 1 on p. 13, pp. 16–17, Fig. 9 on p. 26, and p. 27 · Liquid, measured ranges, conversion of surface counts, measured film yields, overall line of 40 drops per bubble, and uncertainty.").

<a id="theory-11.2.1-p38"></a>
Where do the model’s own two counts come from? Mazzatenta and colleagues imaged crowds of bubbles in their tank and measured the drops above them. The jet law is [Equation 11.2.1.3](#theory-11.2.1-eq3) with 145 replaced by 30, a value suggested by earlier crowd measurements. The 40 is based on the single-bubble experiments of Jiang and colleagues [[6]](#mazz "Mazzatenta et al. (2025) · Table 3 and its caption, arXiv p. 20, and p. 21 · Origin of the two counts."). The range of bubbles for the 40 is uncertain. The model reads 70 to 1,000 µm as bubble radius, but Jiang’s similar range was for [the radius of the cap](#theory-11.2.1-p43), which would make the bubbles about half as large.

<a id="theory-11.2.1-p46"></a>
What did our adaptation change? The tank held artificial seawater with a low surface tension, 52 mN m⁻¹, and a viscosity of $1.001\times10^{-3}$ Pa s. In that liquid the mean jet drop of our bubble has a radius of 61.1 µm with the published 550, and 61.9 µm with our 541. Our seawater gives 66.2 µm with 541, so the change of water alone raises it by about 7%. The same change lowers the jet count and the mean film drop radius by about 6% each [[6]](#mazz "Mazzatenta et al. (2025) · p. 6 for the liquid, and Table 3 with its caption, arXiv p. 20, for the laws and the critical Laplace number of 550. The radii and percentages are our calculation.").

<a id="theory-11.2.1-p44"></a>
How well does the model fit in its own tank? When the bubbles had a broad mix of sizes, the two laws together followed the measured drops well. When the bubbles were nearly all one size, they followed them less well. There the ratio of drops to bubbles, for the smallest bubbles and drops in the jet range, was about 9 or 20. The model gives at most 2.6 in the tank liquid by our calculation, which the authors quote as 3 [[6]](#mazz "Mazzatenta et al. (2025) · Table 3, arXiv p. 20, with pp. 16–17, 21 and 24 · How well the model fits, the measured ratios for the smallest jet drops, and the modeled range of 3 to 0.6."). The measured ratios depend on which bubbles are paired with which drops, so they are not counts from single bursts.

<a id="theory-11.2.1-p31"></a>
Bubbles now account for a wide part of the spectrum, from fine film drops to jet drops of a few hundred micrometers. Is there anything in the spectrum that no bubble can explain?

<a id="theory-11.2.2"></a>
## 11.2.2 Direct spray and size coordinates

<a id="theory-11.2.2-p1"></a>
Stand on a ship as the wind rises past about 10 m s⁻¹, and water begins to fly sideways off the crests. These are *spume drops*, torn directly from the wave by the wind. No bubble is involved. Two papers, both drawing on earlier observations by Monahan and colleagues, quote an onset near 10 m s⁻¹ [[5]](#leeuw "de Leeuw et al. (2011) · paragraph 14, p. 4 · Onset of spume above about 10 m/s, and radii from several tens of micrometers to several millimeters.") or between 8 and 11 m s⁻¹ [[14]](#andreas "Andreas et al. (2010) · paragraph 64, p. 11, citing Monahan et al. (1983), Andreas et al. (1995) and Andreas (2002) · Spume threshold of 8 to 11 m/s and formation radii of at least 20 µm."). The drops have formation radii from about 20 µm to several millimeters.

<a id="theory-11.2.2-p2"></a>
In stronger wind the crest can fail in another way. The wind lifts a small sheet of water, inflates it like a sail and bursts it. This *bag breakup* appeared in a laboratory wind tunnel at a wind of about 20 m s⁻¹, when converted to 10 m height over the sea [[15]](#troit "Troitskaya et al. (2017) · p. 3 · Bag breakup starts at a friction velocity of about 0.9 m/s, about 20 m/s at 10 m height."). A bag is a film too, but the wind made it, so it does not belong in a bubble count.

<a id="theory-11.2.2-p3"></a>
We can now mark the upper edge of what bubbles explain. It comes mainly from gravity, which ends the jets at a few hundred micrometers. The largest film drops [reach similar sizes](#theory-11.2.1-p14). Drops of a millimeter need another source, and the route these papers name for them is the wind tearing the crests. Below that edge, spume and jet drops overlap from about 20 µm to a few hundred micrometers. In a wind of 15 m s⁻¹, spume and jets are the main candidates for a 100 µm drop, and a large film drop is possible too. At 30 µm, the rim of a film is a typical source as well. Size cannot tell you which one it was. To decide, you need the bubbles as well, or the wind history, or a view of the crests.

### Which radius do you mean?

<a id="theory-11.2.2-p4"></a>
The drop spectrum $f$ uses the radius at formation. Instruments rarely see a drop at that moment, and we have already met results given as dry diameters. In air drier than about 98% relative humidity, a seawater drop loses water and shrinks, but it keeps its salt. The same drop therefore has three radii in common use. The *formation radius* $r_0$ is its size on leaving the water. It is the $r$ of [Section 11.2.1](#theory-11.2.1-p3), which now needs a label of its own. The radius $r_{80}$ is its size once it has settled in air at 80% relative humidity. The *dry radius* $r_\text{dry}$ is that of a solid sphere with the volume of its residue.

<a id="theory-11.2.2-p5"></a>
For seawater of salinity 34 to 36 g kg⁻¹, the convention is that $r_{80}$ is half of $r_0$ and twice $r_\text{dry}$ [[5]](#leeuw "de Leeuw et al. (2011) · paragraph 7, p. 2 · Relations among formation radius, radius at 80 percent relative humidity and volume-equivalent dry radius."). A dry radius is then a quarter of the formation radius. Our 66 µm drop becomes 33 µm at 80% humidity and about 17 µm when dry.

<a id="theory-11.2.2-p6"></a>
Other humidities give other sizes. Let $h$ be the relative humidity as a fraction between 0 and 1, and $r_h$ the radius of a drop that has settled at that humidity. While the salt stays dissolved, and with surface tension left out, the review gives [[5]](#leeuw "de Leeuw et al. (2011) · Eq. 1, p. 2 · Radius of a sea salt particle in the liquid phase relative to its radius at 80 percent relative humidity.")

<a id="theory-11.2.2-eq1"></a>
[Equation 11.2.2.1](#theory-11.2.2-eq1)

$$
\frac{r_h}{r_{80}}=0.54\left(1+\frac{1}{1-h}\right)^{1/3} .
$$

<a id="theory-11.2.2-p7"></a>
Check it at two points. At $h=0.80$ it gives 0.98, which should be 1, so the formula is good to about 2% there. At $h=0.98$ it gives 2.0, which is the formation radius. A fresh drop of ocean water is thus already the size it would have at 98% humidity. In drier air it must shrink. The formula describes a liquid drop, so do not use it to find the dry size. At $h=0$ it gives 0.68 of $r_{80}$, not one half. The dry size comes from the salt.

### Why is the dry radius a quarter of the formation radius?

<a id="theory-11.2.2-p8"></a>
The quarter is not an observation about spray. It follows from the salt. Water evaporates and salt does not, so the salt in the fresh drop equals the salt in the dry particle. Let $S$ be the *salinity*, the mass of salt per mass of seawater. We quote it in g kg⁻¹ and use it in formulas as a pure number, 0.035 for 35 g kg⁻¹. Let $\rho_\text{dry}$ be the density of the dry particle, in kg m⁻³. Then

<a id="theory-11.2.2-eq2"></a>
[Equation 11.2.2.2](#theory-11.2.2-eq2)

$$
\frac{r_\text{dry}}{r_0}=\left(\frac{S\,\rho_\text{w}}{\rho_\text{dry}}\right)^{1/3} .
$$

<details class="theory-proof">
<summary>Show full derivation · The salt in a drop before and after drying</summary>

<a id="theory-11.2.2-p9"></a>
Assume that no salt is lost, that nothing but salt is left, and that the residue is a compact sphere. Let $m$ be the mass of salt in the drop, in kg, and $\pi$ the circle constant. The first line below is the fresh drop, its volume times the density of seawater times the salt per mass. The second is the dry sphere.

<a id="theory-11.2.2-eq3" tabindex="-1"></a>
[Equation 11.2.2.3](#theory-11.2.2-eq3) · Salt mass at formation and when dry

$$
\begin{aligned}
m&=\tfrac43\pi r_0^3\,\rho_\text{w}\,S, \\[4pt]
m&=\tfrac43\pi r_\text{dry}^3\,\rho_\text{dry} .
\end{aligned}
$$

<a id="theory-11.2.2-p10"></a>
Set the two equal. The factor $\tfrac43\pi$ cancels and leaves $r_0^3\rho_\text{w}S=r_\text{dry}^3\rho_\text{dry}$. Divide by $r_0^3\rho_\text{dry}$ and take the cube root to get [Equation 11.2.2.2](#theory-11.2.2-eq2). The ratio does not depend on the size of the drop. It also depends weakly on the density. A 7% lower density raises the dry radius by about 2.4%, one third as much.

</details>

<a id="theory-11.2.2-p11"></a>
With $S=0.035$, $\rho_\text{w}=1025$ kg m⁻³ and a density of 2160 kg m⁻³ for sodium chloride [[16]](#zieger "Zieger et al. (2017) · p. 7 · Density of sodium chloride, 2.16 g/cm³."), the ratio is 0.255. Artificial sea salt is less dense, with a measured 2017 kg m⁻³ [[16]](#zieger "Zieger et al. (2017) · p. 7 · Density of artificial sea salt, 2017 ± 6 kg/m³, and its ion composition."), which gives 0.261. One quarter is a rounding of both, 2 to 4% low. The 66 µm drop holds 43 ng of salt and leaves a dry radius of 16.8 µm.

### Is the radius at 80% humidity twice the dry radius?

<a id="theory-11.2.2-p12"></a>
The other half of the convention, $r_{80}=2r_\text{dry}$, depends on how strongly the salt holds water. We describe uptake at this humidity with the *hygroscopicity parameter* $\kappa$. Let $V_\text{salt}$ be the volume of dry salt in a drop and $V_\text{water}$ the volume of water it holds, both in m³. For drops large enough that surface tension does not matter,

<a id="theory-11.2.2-eq4"></a>
[Equation 11.2.2.4](#theory-11.2.2-eq4)

$$
\begin{aligned}
\frac{V_\text{water}}{V_\text{salt}}&=\kappa\,\frac{h}{1-h}, \\[4pt]
\frac{r_h}{r_\text{dry}}&=\left(1+\kappa\,\frac{h}{1-h}\right)^{1/3} .
\end{aligned}
$$

<a id="theory-11.2.2-p13"></a>
The second line follows from the first, because the volumes add and the radius goes as the cube root of volume. At $h=0.80$ the growth is $(1+4\kappa)^{1/3}$. A factor of exactly 2 needs $\kappa=1.75$. We use $\kappa=1.2$, an assumed value near the 1.1 that Zieger and colleagues propose for sea salt at 90% humidity. They also found that sea salt grows 8 to 15% less in diameter than pure sodium chloride [[16]](#zieger "Zieger et al. (2017) · abstract · Hygroscopicity parameter of 1.1 proposed for sea salt at 90 percent relative humidity, and growth 8 to 15 percent below sodium chloride."). With $\kappa=1.2$ the growth is 1.80. The surface tension we left out lowers the wet radius by about 2% for a dry radius of 50 nm, by our calculation at 20 °C, and by less for larger particles. The rule of two is therefore a convention good to about 10%, so say which factor you used.

<a id="theory-11.2.2-p14"></a>
The next example takes the 66 µm drop through both steps. Salt conservation is plain Python. The water comes from Particula’s `get_water_volume_from_kappa`, which computes the first line of [Equation 11.2.2.4](#theory-11.2.2-eq4). The last column is $r_{80}/r_0$ with this $\kappa$, the product of Equations [11.2.2.2](#theory-11.2.2-eq2) and [11.2.2.4](#theory-11.2.2-eq4). The other rows put the same drop in fresher water, of 20 and 7 g kg⁻¹. Predict the dry radius at 7 g kg⁻¹ before you look. The salt falls by a factor of five, so by how much does the radius fall?

```python
import math

import particula as par

formation_radius = 66e-6  # m, first jet drop of a 0.5 mm bubble
dry_density = 2160.0  # kg m-3, sodium chloride
kappa = 1.2  # hygroscopicity, assumed

print("salinity  salt (kg)  dry (um)  twice dry (um)  kappa (um)  r80/r0")
# Salinity (kg salt per kg seawater), approximate density at 20 C (kg m-3).
for salinity, water_density in (
    (0.035, 1025.0),
    (0.020, 1014.0),
    (0.007, 1004.0),
):
    drop_volume = 4 / 3 * math.pi * formation_radius**3
    salt_mass = drop_volume * water_density * salinity
    salt_volume = salt_mass / dry_density
    dry_radius = (3 * salt_volume / (4 * math.pi)) ** (1 / 3)
    water_volume = par.particles.get_water_volume_from_kappa(
        volume_solute=salt_volume, kappa=kappa, water_activity=0.80
    )
    growth = ((salt_volume + water_volume) / salt_volume) ** (1 / 3)
    print(
        f"{salinity * 1000:8.0f}  {salt_mass:9.2e}  {dry_radius * 1e6:8.1f}"
        f"  {2 * dry_radius * 1e6:14.1f}  {growth * dry_radius * 1e6:10.1f}"
        f"  {growth * dry_radius / formation_radius:6.2f}"
    )
```

```text
salinity  salt (kg)  dry (um)  twice dry (um)  kappa (um)  r80/r0
      35   4.32e-11      16.8            33.7        30.3    0.46
      20   2.44e-11      13.9            27.8        25.0    0.38
       7   8.46e-12       9.8            19.6        17.6    0.27
```

<a id="theory-11.2.2-p15"></a>
The radius falls much less than the salt. In the last row the salt is 8.5 ng, about a fifth of the 43 ng in the first. The dry radius goes from 16.8 to 9.8 µm, which is 0.58 of its ocean value, because radius goes as the cube root of mass and $(1/5)^{1/3}=0.58$. Now compare the two humid sizes in the first row. The rule of two gives 33.7 µm and the Particula call gives 30.3 µm, which is 10% less. The rule of two would put 0.51, 0.42 and 0.30 in the last column. The example pairs the density of sodium chloride with a $\kappa$ for sea salt. With the density of sea salt, 2017 kg m⁻³, the second value would be 31.0 µm.

### What happens to a spectrum?

<a id="theory-11.2.2-p16"></a>
Changing the radius changes the axis of the whole spectrum. Suppose 100 drops m⁻² s⁻¹ form with $r_0$ between 40 and 60 µm. After drying, the same 100 lie between 10 and 15 µm. The number has not changed, but the interval is four times narrower. Per micrometer of radius, the count rises from 5 to 20 drops m⁻² s⁻¹ µm⁻¹. On a logarithmic axis the interval keeps its width, because 60/40 equals 15/10, so the count per logarithmic interval does not change.

<a id="theory-11.2.2-p17"></a>
In general, let $N$ be the number of drops per area and time with radius below a given value. Its slope $dN/dr_0$ is the spectrum $f$ of [Equation 11.2.1.5](#theory-11.2.1-eq5), and over all radii $N$ reaches the flux $F$. Let the second radius be a fixed multiple of the first, $r_2=a\,r_1$, with $a$ a pure number. Then

<a id="theory-11.2.2-eq5"></a>
[Equation 11.2.2.5](#theory-11.2.2-eq5)

$$
\begin{aligned}
\frac{dN}{d\ln r_2}&=\frac{dN}{d\ln r_1}, \\[4pt]
\frac{dN}{dr_2}&=\frac{1}{a}\,\frac{dN}{dr_1} .
\end{aligned}
$$

<details class="theory-proof">
<summary>Show full derivation · One count, two radii</summary>

<a id="theory-11.2.2-p18"></a>
A drop with radius between $r_1$ and $r_1+dr_1$ ends up between $r_2$ and $r_2+dr_2$. No drop is made or lost, so both intervals hold the same $dN$. Only the widths differ. Differentiate $r_2=a\,r_1$, and then its logarithm, with $a$ constant.

<a id="theory-11.2.2-eq6" tabindex="-1"></a>
[Equation 11.2.2.6](#theory-11.2.2-eq6) · Widths of the same interval on two axes

$$
\begin{aligned}
dr_2&=a\,dr_1, \\[4pt]
\ln r_2&=\ln a+\ln r_1, \\[4pt]
d\ln r_2&=d\ln r_1 .
\end{aligned}
$$

<a id="theory-11.2.2-p19"></a>
Divide $dN$ by the last line to get the first line of [Equation 11.2.2.5](#theory-11.2.2-eq5), and by the first line here to get the second. The curve per logarithmic interval moves sideways by $\ln a$ and keeps its height. If $a$ itself changes with size, the widths no longer match, and the right side of the first line must be multiplied by $d\ln r_1/d\ln r_2$.

</details>

<a id="theory-11.2.2-p20"></a>
A peak per logarithmic interval at $r_0=2$ µm appears at $r_{80}=1$ µm with the same height. In $dN/dr$ the same change of axis doubles the values. If you relabel the axis of a published $dN/dr$ but forget this factor, the result is wrong by a factor of 2 from $r_0$ to $r_{80}$, and by about 4 from $r_0$ to $r_\text{dry}$.

### How do you compare a published spectrum?

<a id="theory-11.2.2-p22"></a>
Many published spectra are drawn per decade of dry diameter. To compare one with $f(r_0)$, change the size first and the kind of density second. The first step leaves the density alone. Diameter is twice the radius, so equal ratios of diameter are equal ratios of radius, and $d\ln(2r)=d\ln r$. By [Equation 11.2.2.5](#theory-11.2.2-eq5) a constant shrink factor does not change it either. The second step uses two facts. A decade is $\ln 10=2.303$ units of $\ln r$, and $d\ln r=dr/r$. Hence

<a id="theory-11.2.2-eq7"></a>
[Equation 11.2.2.7](#theory-11.2.2-eq7)

$$
\frac{dN}{dr_0}=\frac{1}{r_0}\,\frac{dN}{d\ln r_0}
=\frac{1}{r_0\ln 10}\,\frac{dN}{d\log_{10}r_0} .
$$

<a id="theory-11.2.2-p23"></a>
Suppose a spectrum shows 100 drops m⁻² s⁻¹ per decade at a dry diameter of 1 µm. The dry radius is 0.5 µm, and in ocean water the formation radius is about 2 µm. The density there is still 100 per decade. Divide by 2.303 and by 2 µm to get 21.7 drops m⁻² s⁻¹ per µm of formation radius. Always divide by the radius you are converting *to*. These are densities at one size, not counts in a bin. Before you compare two spectra, check the radius, whether the axis is a radius or a diameter, and whether the values are counts in bins, per radius, per unit of $\ln r$ or per decade.

<a id="theory-11.2.2-p21"></a>
With the coordinate stated, the review by de Leeuw and colleagues can assign the routes. Among particles in the atmosphere, film drops probably supply most of those with $r_{80}$ below 1 µm, and jet drops most of those between 1 and 25 µm. In formation radius these limits are about 2 and 50 µm. The lower one is the dry diameter of 1 µm [met earlier](#theory-11.2.1-p41). The upper one is where the review stops, not the [limit of the jets](#theory-11.2.2-p3) [[5]](#leeuw "de Leeuw et al. (2011) · paragraph 8, and p. 4 with paragraphs 12 and 13 · Upper size covered by the review, and probable shares of film and jet drops against radius at 80 percent relative humidity."). These assignments, and the rules of a half and a quarter, assume ocean water. The conversions between spectra work at any salinity, as long as the shrink factor is the same at every size. What is that factor if the sea is less salty?

<a id="theory-11.2.3"></a>
## 11.2.3 Salinity and residual material

<a id="theory-11.2.3-p1"></a>
Sail into the Baltic Sea and the water becomes much fresher. Its surface salinity was 6.4 to 7 g kg⁻¹ during two campaigns in 2021 [[17]](#baltic "Zinke et al. (2024) · p. 1907 · Salinity of 6.4 to 7 g/kg in both campaigns."). The last row of the [code above](#theory-11.2.2-p14) was for such water, at 7 g kg⁻¹ and a density of about 1004 kg m⁻³, an approximate value for 20 °C. The 66 µm drop left 9.8 µm of dry salt there, not 16.8 µm. What does it do on the way, at 80% humidity?

<a id="theory-11.2.3-p2"></a>
In Baltic water the familiar rule for $r_{80}$ fails. The drop settles at 0.27 of its formation radius by the $\kappa$ calculation, or 0.30 by the rule of two, and not at one half. Twice the dry radius still works as well as before for a drop that holds only salt, because that step does not involve the water the drop came from. The step from formation to 80% humidity is the one that carries the salinity. Do not use $r_{80}=r_0/2$ outside ocean water. For another salinity or humidity, multiply [Equation 11.2.2.2](#theory-11.2.2-eq2) by the growth in [Equation 11.2.2.4](#theory-11.2.2-eq4),

<a id="theory-11.2.3-eq1"></a>
[Equation 11.2.3.1](#theory-11.2.3-eq1)

$$
\frac{r_h}{r_0}=\left(\frac{S\,\rho_\text{w}}{\rho_\text{dry}}\right)^{1/3}
\left(1+\kappa\,\frac{h}{1-h}\right)^{1/3} .
$$

<a id="theory-11.2.3-p12"></a>
This holds while the salt is dissolved, for drops large enough to ignore surface tension and with the same $\kappa$ throughout. It gives the last column of the code. In the middle row, at 20 g kg⁻¹, the salt factor is 0.211 and the growth is 1.80, so the drop settles at 0.38 of its formation radius, or 25 µm. The assumed density hardly matters, because a 2% error in it changes the radius by less than 1%.

<a id="theory-11.2.3-p3"></a>
Does the cube-root rule show up in measurements? In one experiment it did, over part of the range. Mårtensson and colleagues bubbled water of 33 and 9.2 g kg⁻¹. Below a dry diameter of 0.2 µm, the fresher water gave particles about 1.5 times smaller, and $(33/9.2)^{1/3}$ is 1.53. Above 0.2 µm the spectra had a similar shape, with a peak near 2 µm in both, but the saltier water gave about ten times as many particles [[18]](#martensson "Mårtensson et al. (2003) · paragraph 20 and Fig. 5 · Dry size spectra at salinities of 9.2 and 33 g/kg."). If salt had only changed the size of each residue, the peak near 2 µm would have moved by the same factor of 1.5. It stayed in place. The result suggests that the fresher water made fewer drops of those sizes.

### Does salt change the bubbles too?

<a id="theory-11.2.3-p4"></a>
Salt changes how bubbles merge. In fresh water, two bubbles that touch often join, which is called *coalescence*. In salt water they tend to stay apart, so more small bubbles survive. The behavior changes near a salinity of 10 g kg⁻¹, which gives very different bubble populations on either side [[5]](#leeuw "de Leeuw et al. (2011) · paragraph 79, p. 17 · Transition in bubble coalescence near salinity 10, credited to Lewis and Schwartz (2004), and results of Tyree et al. (2007)."). In [Equation 11.2.1.5](#theory-11.2.1-eq5) salinity then changes $B(R)$, while the cube-root rule changes only the step from $r_0$ to $r_\text{dry}$. An experiment sees both at once. The [crowd model](#theory-11.2.1-p25) was compared with drops from water of 35 g kg⁻¹ only, so do not assume that its counts hold in fresher water.

| Experiment | Change in water | What happened |
| --- | --- | --- |
| May and colleagues | Synthetic seawater to synthetic fresh water | Fewer particles. The main dry peak moved *up*, from 110 to 300 nm diameter, with a second peak at 80 nm |
| May and colleagues | Synthetic seawater to Lake Michigan water | Fewer particles. Peaks at 180 and 46 nm |
| Zinke and colleagues | 35 g kg⁻¹ down to below 5 g kg⁻¹ | Number had a local maximum at 5 to 10 g kg⁻¹ and fell fast below 5 |
| Tyree and colleagues, as reported by de Leeuw and colleagues | 10 up to 70 g kg⁻¹ | Number rose 2.5 times. $r_{80}$ rose by only about 15% |

<a id="theory-11.2.3-p5"></a>
The first two rows are from one study of lake spray [[19]](#may "May et al. (2016) · Fig. 4 and text, p. 4317, and Table 1, p. 4318 · Dry mode diameters for synthetic seawater, synthetic fresh water and Lake Michigan water.") and the third from a study of salinity and temperature [[20]](#zinke "Zinke et al. (2022) · abstract · Particle number against salinity up to 35 g/kg."). For a drop of fixed size, going from 10 to 70 g kg⁻¹ would multiply the dry radius, and $r_{80}$ with it, by about $7^{1/3}=1.9$, not by 1.15. In the first two rows the main peak even moved the opposite way. “Fresher water leaves smaller particles” is true for one drop of fixed size. It is unreliable for a whole sea, because the bubbles and their drops change with the water.

### What is left when the drop dries?

<a id="theory-11.2.3-p6"></a>
We have treated the residue as pure sodium chloride. Sea salt is a mixture. By mass it is about 55% chloride, 31% sodium, 8% sulfate, 4% magnesium, 1% potassium and 1% calcium. Some of these salts hold on to water in their crystals, and “dry” sea-salt particles have been reported to keep 5 to 10% water by mass [[16]](#zieger "Zieger et al. (2017) · p. 7 for the ions, and p. 6 reporting Tang et al. for the water · Composition of sea salt and water left at low humidity."). This water is one reason to measure the density of a residue instead of taking it from a table for pure salt.

<a id="theory-11.2.3-p7"></a>
Drops also carry organic material out of the sea, and the smallest carry the largest share. In one experiment, seawater from a plankton bloom was bubbled and the particles were sorted by size. Organic matter made up 3% of the mass of particles 8 µm in diameter and 77% of those 0.125 µm in diameter [[21]](#facchini "Facchini et al. (2008) · abstract · Organic mass fraction of 3 ± 0.4 percent at 8 µm and 77 ± 5 percent at 0.125 µm."). A laboratory wave channel filled with natural seawater showed a similar trend when particles were counted by type, mostly salt particles at large sizes and mostly organic ones at the smallest [[22]](#prather "Prather et al. (2013) · Fig. 3A and accompanying text · Particle types against size in sea spray made in the laboratory."). Biology varies, so neither result is a constant of the sea.

<a id="theory-11.2.3-p8"></a>
How much does the extra material change the size? Assume that volumes add, that is, the salt and the other material do not shrink or swell when mixed. So far $r_\text{dry}$ was the radius of the salt alone. Call that $r_\text{salt}$ now, from [Equation 11.2.2.2](#theory-11.2.2-eq2), let $r_\text{other}$ be the radius of the other material alone, and keep $r_\text{dry}$ for the whole residue. Then

<a id="theory-11.2.3-eq2"></a>
[Equation 11.2.3.2](#theory-11.2.3-eq2)

$$
r_\text{dry}^3=r_\text{salt}^3+r_\text{other}^3 .
$$

<a id="theory-11.2.3-p9"></a>
If the other material has the same volume as the salt, the radius grows by $2^{1/3}=1.26$. If it has three times the volume, the radius grows by $4^{1/3}=1.59$. So salt conservation gives the smallest dry radius a drop of known salinity can leave, as long as the residue is compact. The reverse calculation is less safe. If you compute $r_0$ from a measured dry radius and assume pure salt, an organic-rich particle will seem to come from a drop that is too large. This matters most for the smallest particles, where the organic share is largest. The ratio of dry to formation radius then varies with size, and the simple shift of [Equation 11.2.2.5](#theory-11.2.2-eq5) no longer holds exactly.

<a id="theory-11.2.3-p14"></a>
The step to a humid radius changes as well. Drops from natural seawater enriched in organic matter grew less in humid air in one study [[5]](#leeuw "de Leeuw et al. (2011) · paragraph 86, p. 19, reporting Fuentes et al. (2010) · Suppressed hygroscopic growth for organically enriched natural seawater."). So neither the $\kappa$ of sea salt nor the [rule of two](#theory-11.2.3-p2) can be assumed for an organic-rich particle. Take a limiting case, in which the other material has the same volume as the salt and takes up no water. The particle then holds half as much water per volume of residue, and its growth at 80% humidity is $(1+2\kappa)^{1/3}=1.50$ instead of 1.80. What happens to [the threshold for cloud drop formation](marine-precursors.md#theory-11.4.1-p12) if we compare particles of the same dry size?

### Back to the spectrum

<a id="theory-11.2.3-p10"></a>
Our 0.5 mm bubble, with smaller and larger ones, tells us which sizes bubbles can reach, not how many drops they make at sea. For that we would need the bursting rate $B$, and we have only a bubble spectrum in the water.

<a id="theory-11.2.3-p13"></a>

> A bubble population can explain formation radii from tens of nanometers to a few hundred micrometers, where gravity ends the jets. For larger drops, the route our sources name is the wind tearing the crests. In winds above about 10 m s⁻¹ the two overlap from about 20 µm upward. Size alone does not name the source there, nor does it separate film drops from jet drops. To predict the bubbles’ part, multiply the bursting rate by the drops per bubble and their size distribution, then add up bubble sizes and both routes within one setting. Say which bubbles and drops were counted, and add wind-torn drops separately. Then say which radius you mean, because the step from fresh to humid or dry depends on the salinity.

<a id="theory-11.2.3-p11"></a>
We have followed drops from their formation to the size they settle at. Large drops fall back within seconds or minutes [[5]](#leeuw "de Leeuw et al. (2011) · paragraph 14, p. 4, citing Andreas (1992) · Spume drops fall back within seconds to minutes."), and a sensor stands some meters above the sea. How much of the release [reaches the sensor’s height for the first time](spray-flux.md#theory-11.3.1-p3)?

[Part III opening and symbols](../parts/part-iii/index.md) · [Index for Part III](../parts/part-iii/subject-index.md)

## Sources

<a id="blanchard"></a>
[1] Duncan C. Blanchard (1989). “The size and height to which jet drops are ejected from bursting bubbles in seawater.” *Journal of Geophysical Research: Oceans* 94, 10999–11002. [doi:10.1029/JC094iC08p10999](https://doi.org/10.1029/JC094iC08p10999). Abstract. [Return to the one-tenth rule](#theory-11.2.1-p3).

<a id="calvo"></a>
[2] Alfonso M. Gañán-Calvo (2017). “Revision of bubble bursting: Universal scaling laws of top jet drop size and speed.” *Physical Review Letters* 119, 204502. [doi:10.1103/PhysRevLett.119.204502](https://doi.org/10.1103/PhysRevLett.119.204502). Eq. 8 and Table I. Return to [the properties of seawater](#theory-11.2.1-p5) or [the top jet drop](#theory-11.2.1-p6).

<a id="berny"></a>
[3] A. Berny, S. Popinet, T. Séon and L. Deike (2021). “Statistics of jet drop production.” *Geophysical Research Letters* 48, e2021GL092919. [doi:10.1029/2021GL092919](https://doi.org/10.1029/2021GL092919). Key Points, summary and abstract, p. 1, and Eqs. 6 and 7, p. 8. Return to [the number of jet drops](#theory-11.2.1-p7), [their mean radius](#theory-11.2.1-p33) or [the upper limit and the size range](#theory-11.2.1-p10).

<a id="deike"></a>
[4] Luc Deike (2022). “Mass transfer at the ocean–atmosphere interface: The role of wave breaking, droplets, and bubbles.” *Annual Review of Fluid Mechanics* 54, 191–224. [doi:10.1146/annurev-fluid-030121-014132](https://doi.org/10.1146/annurev-fluid-030121-014132). Section 2 with Eq. 5, and section 5.2 with p. 213 and Eqs. 26 and 27. Return to [the smallest useful bubble](#theory-11.2.1-p9), [the slope of the jet drops](#theory-11.2.1-p22) or [the trapped air](#theory-11.2.1-p24).

<a id="leeuw"></a>
[5] Gerrit de Leeuw, Edgar L. Andreas, Magdalena D. Anguelova, C. W. Fairall, Ernie R. Lewis, Colin O’Dowd, Michael Schulz and Stephen E. Schwartz (2011). “Production flux of sea spray aerosol.” *Reviews of Geophysics* 49, RG2001. [doi:10.1029/2010RG000349](https://doi.org/10.1029/2010RG000349). Paragraph 7 and Eq. 1, p. 2, paragraph 8, paragraphs 12 to 14, p. 4, paragraph 79, p. 17, and paragraph 86, p. 19. The coalescence transition is credited there to Lewis and Schwartz (2004), and the salinity experiment is that of Tyree and colleagues (2007). Return to [the limit for jets](#theory-11.2.1-p10), [the size of film drops](#theory-11.2.1-p14), [the onset of spume](#theory-11.2.2-p1), [the three radii](#theory-11.2.2-p5), [the humidity formula](#theory-11.2.2-p6), [the shares of film and jet drops](#theory-11.2.2-p21), [the merging of bubbles](#theory-11.2.3-p4), [the growth of organic-rich particles](#theory-11.2.3-p14) or [the fall of large drops](#theory-11.2.3-p11).

<a id="mazz"></a>
[6] Megan Mazzatenta, Martin A. Erinin, Baptiste Néel and Luc Deike (2025). “Linking emitted drops to collective bursting bubbles across a wide range of bubble size distributions.” *Journal of Fluid Mechanics* 1015, A8. [doi:10.1017/jfm.2025.10273](https://doi.org/10.1017/jfm.2025.10273). Page numbers refer to [arXiv:2411.12855v2](https://arxiv.org/abs/2411.12855v2). Table 3, p. 20, lists the laws of Blanco-Rodríguez and Gordillo (2020) and of Lhuissier and Villermaux (2012). Return to [the second jet law](#theory-11.2.1-p12), [the drops from the rim](#theory-11.2.1-p16), [the rate of arriving bubbles](#theory-11.2.1-p35), [the counts](#theory-11.2.1-p25), [drop sizes](#theory-11.2.1-p40), [origin](#theory-11.2.1-p38), [tank liquid](#theory-11.2.1-p46) and [fit](#theory-11.2.1-p44) of the crowd model, or [the meaning of the yield](#theory-11.2.1-p28).

<a id="syzdek"></a>
[7] Duncan C. Blanchard and Lawrence D. Syzdek (1988). “Film drop production as a function of bubble size.” *Journal of Geophysical Research: Oceans* 93, 3649–3654. [doi:10.1029/JC093iC04p03649](https://doi.org/10.1029/JC093iC04p03649). Abstract. [Return to the count of film drops](#theory-11.2.1-p13).

<a id="jiang"></a>
[8] Xinghua Jiang, Lucas Rotily, Emmanuel Villermaux and Xiaofei Wang (2022). “Submicron drops from flapping bursting bubbles.” *Proceedings of the National Academy of Sciences* 119, e2112924119. [doi:10.1073/pnas.2112924119](https://doi.org/10.1073/pnas.2112924119). Figs. 2–4 and accompanying text. [Return to the flapping film](#theory-11.2.1-p43).

<a id="comment"></a>
[9] Alfonso M. Gañán-Calvo (2022). “The complexity of aerosol production from bubble bursting.” *Proceedings of the National Academy of Sciences* 119, e2208770119. [doi:10.1073/pnas.2208770119](https://doi.org/10.1073/pnas.2208770119). Letter. Return to [the radius of a cap](#theory-11.2.1-p43) or [the dispute](#theory-11.2.1-p15).

<a id="reply"></a>
[10] Xinghua Jiang, Lucas Rotily, Emmanuel Villermaux and Xiaofei Wang (2022). “Reply to Gañán-Calvo: Aerosol production from the bursting of submillimeter bubbles.” *Proceedings of the National Academy of Sciences* 119, e2209370119. [doi:10.1073/pnas.2209370119](https://doi.org/10.1073/pnas.2209370119). Letter. [Return to the dispute](#theory-11.2.1-p15).

<a id="wang"></a>
[11] Xiaofei Wang, Grant B. Deane, Kathryn A. Moore and co-authors (2017). “The role of jet and film drops in controlling the mixing state of submicron sea spray aerosol particles.” *Proceedings of the National Academy of Sciences* 114, 6978–6983. [doi:10.1073/pnas.1702420114](https://doi.org/10.1073/pnas.1702420114). Abstract. [Return to submicrometer jet drops](#theory-11.2.1-p41).

<a id="deane"></a>
[12] Grant B. Deane and M. Dale Stokes (2002). “Scale dependence of bubble creation mechanisms in breaking waves.” *Nature* 418, 839–844. [doi:10.1038/nature00967](https://doi.org/10.1038/nature00967). Abstract. [Return to the bubble spectrum](#theory-11.2.1-p23).

<a id="hultin"></a>
[13] Kim A. H. Hultin (2010). *Primary Marine Aerosol Production: Studies using bubble-bursting experiments*. Doctoral thesis summary, Department of Applied Environmental Science, Stockholm University. [Full text](https://su.diva-portal.org/smash/get/diva2:357716/FULLTEXT01.pdf). Pp. 26–29. The cruise results are published in [doi:10.1029/2009JD012522](https://doi.org/10.1029/2009JD012522), which we have not used. [Return to the Atlantic yield](#theory-11.2.1-p27).

<a id="andreas"></a>
[14] Edgar L Andreas, Kathleen F. Jones and Christopher W. Fairall (2010). “Production velocity of sea spray droplets.” *Journal of Geophysical Research: Oceans* 115, C12065. [doi:10.1029/2010JC006458](https://doi.org/10.1029/2010JC006458). Paragraph 64, p. 11. [Return to the onset of spume](#theory-11.2.2-p1).

<a id="troit"></a>
[15] Yu. Troitskaya, A. Kandaurov, O. Ermakova, D. Kozlov, D. Sergeev and S. Zilitinkevich (2017). “Bag-breakup fragmentation as the dominant mechanism of sea-spray production in high winds.” *Scientific Reports* 7, 1614. [doi:10.1038/s41598-017-01673-9](https://doi.org/10.1038/s41598-017-01673-9). P. 3. [Return to bag breakup](#theory-11.2.2-p2).

<a id="zieger"></a>
[16] P. Zieger, O. Väisänen, J. C. Corbin and co-authors (2017). “Revising the hygroscopicity of inorganic sea salt particles.” *Nature Communications* 8, 15883. [doi:10.1038/ncomms15883](https://doi.org/10.1038/ncomms15883). Abstract and pp. 6–7. The water in dry particles is reported there from Tang and colleagues. Return to [the densities of the two salts](#theory-11.2.2-p11), [its hygroscopicity](#theory-11.2.2-p13) or [its composition](#theory-11.2.3-p6).

<a id="baltic"></a>
[17] Julika Zinke, Ernst Douglas Nilsson, Piotr Markuszewski, Paul Zieger, Eva Monica Mårtensson, Anna Rutgersson, Erik Nilsson and Matthew Edward Salter (2024). “Sea spray emissions from the Baltic Sea: Comparison of aerosol eddy covariance fluxes and chamber-simulated sea spray emissions.” *Atmospheric Chemistry and Physics* 24, 1895–1918. [doi:10.5194/acp-24-1895-2024](https://doi.org/10.5194/acp-24-1895-2024). P. 1907. [Return to Baltic water](#theory-11.2.3-p1).

<a id="martensson"></a>
[18] E. M. Mårtensson, E. D. Nilsson, G. de Leeuw, L. H. Cohen and H.-C. Hansson (2003). “Laboratory simulations and parameterization of the primary marine aerosol production.” *Journal of Geophysical Research: Atmospheres* 108, 4297. [doi:10.1029/2002JD002263](https://doi.org/10.1029/2002JD002263). Paragraph 20 and Fig. 5. [Return to the test of the cube root](#theory-11.2.3-p3).

<a id="may"></a>
[19] Nathaniel W. May, Jessica L. Axson, Alexa Watson, Kerri A. Pratt and Andrew P. Ault (2016). “Lake spray aerosol generation: A method for producing representative particles from freshwater wave breaking.” *Atmospheric Measurement Techniques* 9, 4311–4325. [doi:10.5194/amt-9-4311-2016](https://doi.org/10.5194/amt-9-4311-2016). Fig. 4, p. 4317, and Table 1, p. 4318. [Return to fresh water and seawater](#theory-11.2.3-p5).

<a id="zinke"></a>
[20] J. Zinke, E. D. Nilsson, P. Zieger and M. E. Salter (2022). “The effect of seawater salinity and seawater temperature on sea salt aerosol production.” *Journal of Geophysical Research: Atmospheres* 127, e2021JD036005. [doi:10.1029/2021JD036005](https://doi.org/10.1029/2021JD036005). Abstract. [Return to number against salinity](#theory-11.2.3-p5).

<a id="facchini"></a>
[21] Maria Cristina Facchini, Matteo Rinaldi, Stefano Decesari and co-authors (2008). “Primary submicron marine aerosol dominated by insoluble organic colloids and aggregates.” *Geophysical Research Letters* 35 (17). [doi:10.1029/2008GL034210](https://doi.org/10.1029/2008GL034210). Abstract. [Return to organic material](#theory-11.2.3-p7).

<a id="prather"></a>
[22] Kimberly A. Prather, Timothy H. Bertram, Vicki H. Grassian and co-authors (2013). “Bringing the ocean into the laboratory to probe the chemical complexity of sea spray aerosol.” *Proceedings of the National Academy of Sciences* 110, 7550–7555. [doi:10.1073/pnas.1300262110](https://doi.org/10.1073/pnas.1300262110). Fig. 3A. [Return to organic material](#theory-11.2.3-p7).

---
theorySection: true
theorySymbols:
  D: local-wet-diameter@theory-18.1.1-p2
  π: local-circle-constant@theory-18.1.1-p2
  m: local-solids-per-drop@theory-18.1.1-p2
  w: local-solids-mass-fraction@theory-18.1.1-p2
  ρ: local-density@theory-18.1.1-p2
  N: local-drops-in-view@theory-18.1.1-p6
  J: local-drop-rate@theory-18.1.1-p6
  τ: local-mean-time-in-view@theory-18.1.1-p6
  T: local-watch-time@theory-18.1.1-p9
  d: local-dry-outer-diameter@theory-18.1.2-p2
  ε: local-void-fraction@theory-18.1.2-p2
  F: local-solids-fed@theory-18.1.2-p13
  B: local-bottom-product@theory-18.1.2-p13
  C: local-recovered-fines@theory-18.1.2-p13
  E: local-exhaust-solids@theory-18.1.2-p13
  W: local-wall-gain@theory-18.1.2-p13
  x: local-recovered-small-drop-solids@theory-18.1.2-p19
description: Follow the solids in two sizes of drop through drying, loss and wall deposits to see why the same wet spray can yield different powder sizes and mixtures.
---

# 18.1 Industrial sprays and drying

<a id="theory-18.1"></a>
<a id="theory-18.1-fig1"></a>
![In an invented example, one wet drop 100 µm across can dry to a compact 50 µm sphere or to a hollow 63 µm sphere. Cut open, the hollow one surrounds a central void. Both spheres contain the same volume of solid.](../../images/industrial-sprays-and-drying/toc.svg)

<a id="theory-18.1-p1"></a>
A drop of mineral solution, 100 micrometres (µm, millionths of a metre) across, dries in hot air. Its water leaves and its solids stay. They could pack into a compact sphere of 50 µm, or form a shell of 63 µm around an empty center. Either way the solids weigh the same. Suppose you have measured only the wet *spectrum*, the number of drops of each size that the spray sends out per second. Which bag of powder can you promise, the one with 50 µm grains or the one with 63 µm grains? **Can a wet droplet spectrum predict the recovered powder?**

<a id="theory-18.1-p2"></a>
Not by itself. Given the mass of solids per unit volume of solution, the wet diameter tells us how much solid a spherical drop carries. The powder depends on three more things: how much empty space the particle encloses, whether drops stay separate, and which particles reach the bag. We will follow one invented spray of an inert mineral through all three. The two pictured diameters come from it.

<a id="theory-18.1-p3"></a>
Before reading on, make a guess. If the 100 µm drop can give 50 or 63 µm, what can a 50 µm drop give?

## Knowledge graph

<a id="theory-18.1-fig2"></a>
<img src="../../images/industrial-sprays-and-drying/graph.svg" width="360" alt="A map titled “One spray, more than one powder” for an invented example with 100 kg of dry solids fed. There is one 100 µm drop for every eight 50 µm drops. With the same solids per litre, each size supplies 50 kg. A broken red link says that the wet spray alone cannot predict the central box, “Same 90 kg, different mix”. There, bar A has 40 kg from small drops and 50 kg from large ones, and bar B has 50 and 40. With fresh feed alone, A and B are the limits. Two boxes below feed into it. The first shows two outer sizes for a 50 µm drop, enlarged and equal in mass: a compact 25 µm particle and a half-void 31.5 µm particle. Both fit either mix. The second shows the 10 kg that was not recovered, all from small drops in A and all from large drops in B, which changes the mix. Weighed totals of 70 kg from the bottom, 20 kg of fines, 3 kg of exhaust and 7 kg of wall gain are the same for A and B, so they do not show which drops the 10 kg came from. At the bottom, a net wall gain of 7 kg can mean 7 stuck and 0 fell off, or 22 stuck and 15 fell off. A dashed arrow warns that old deposits can shift the mix past A or B.">

<a id="theory-18.1-p4"></a>
The 50 µm drop gives 25 or 31.5 µm, half of each pictured size. The green box on the map shows both, with the same solids in each. That settles the possible sizes of one grain in this example. The rest of the map asks which drops supplied the powder.

<a id="theory-18.1-p5"></a>
Start at the top. The spray delivers eight 50 µm drops for every 100 µm drop. Both sizes carry the same mass of solids per litre of solution. The eight small drops together match the large one, so each size brings 50 of the 100 kg of dry solids fed. We recover 90 kg in a bag that combines powder from the bottom of the chamber with *fines* collected from the outgoing air. “Fines” names that collection route, whatever drops the powder came from. Bars A and B both weigh 90 kg, yet A holds more solids from large drops and B more from small ones. “Small” and “large” name the *drops that supplied the solids*. If drops merge, a single grain may contain both.

<a id="theory-18.1-p6"></a>
Which 10 kg missed the bag? In A it all came from small drops, in B from large ones, and the weighed totals are the same. Old powder falling from the wall could shift the mix even further. All of this rests on the equal shares at the top of the map. Why do eight drops carry as much as one?

<a id="theory-18.1.1"></a>
## 18.1.1 Drop populations and residence

### Eight drops against one

<a id="theory-18.1.1-p1"></a>
Imagine a flat plane across the spray, just after the drops form and before they dry. For every drop of 100 µm that crosses it, eight drops of 50 µm cross too. That is a ratio of *numbers crossing per second*. By count the small drops are 89% of the spray. The [field spray](../agriculture/spray-spectra.md#theory-17.2.1-p1) divided liquid volume among sizes. Here we want to know how much of the solid those small drops carry.

<a id="theory-18.1.1-p2"></a>
Let $D$ be the diameter of a wet drop. Its volume is $\pi D^3/6$ if it is a sphere, where $\pi$ is the ratio of a circle’s circumference to its diameter. A fraction $w$ of its mass is dissolved or suspended solid, the *solids mass fraction*, and the whole drop has density $\rho_\text{drop}$. If the solids neither react nor evaporate, the solid mass $m$ in one drop is

<a id="theory-18.1.1-eq1"></a>
[Equation 18.1.1.1](#theory-18.1.1-eq1)

$$
m=w\,\rho_\text{drop}\,\frac{\pi D^3}{6}.
$$

<a id="theory-18.1.1-p3"></a>
Take $w=0.20$ and $\rho_\text{drop}=1{,}050$ kg/m³ in *every* drop. A nanogram (ng) is a billionth of a gram.

| Wet drop | Relative number | Solids in one drop | Share of the solids |
| ---: | ---: | ---: | ---: |
| 50 µm | 8 | 13.7 ng | 50% |
| 100 µm | 1 | 110 ng | 50% |

<a id="theory-18.1.1-p4"></a>
Twice the diameter means eight times the volume, so one large drop matches eight small ones. The counts are 8 to 1 and the solids are equal. Feed 100 kg of dry solids and each size brings 50 kg. This needs the same mass of solids per *wet volume*, $w\rho_\text{drop}$, in every drop. A size measurement cannot check that. If the small drops were 10% less dense at the same solids fraction, they would bring only 47% of the solids, and every limit below that uses 50 kg would change.

### What would a photograph count?

<a id="theory-18.1.1-p5"></a>
Counting drops as they cross a plane is difficult. A photograph is easier, but it counts the drops that are *in view* at one instant. Suppose that the large drops cross the same view twice as fast as the small ones. Each small drop then stays in view twice as long. One photograph may show 12 small drops and 1 large, and the next 36 and 2. Add the counts before dividing. That gives 48 to 3, or 16 small drops for each large one, although the spray still sends out 8. Averaging the two separate ratios, 12 and 18, would give 15, because it lets the emptier photograph weigh as much as the fuller one.

<a id="theory-18.1.1-p6"></a>
Count each drop of one inlet size once, on first entry, even if it swirls back later. Let $J$ be that steady entry rate. Let $\bar\tau$ be the mean total time in view, with all of a drop’s visits included. If drops do not merge or break there, the average number in view is

<a id="theory-18.1.1-eq2"></a>
[Equation 18.1.1.2](#theory-18.1.1-eq2)

$$
N=J\,\bar\tau.
$$

<a id="theory-18.1.1-p7"></a>
To recover the ratio of rates, average the counts of each size over many photographs, then divide each average by its mean time in view. What if we skip this step? The 16 small drops hold as much solid as two large ones, so they seem to carry two thirds of the solids instead of half. The rule works equally well for a whole drying chamber. There the time runs from the plane until the drop or particle leaves the air, and is called its *residence time*.

<details class="theory-proof">
<summary>Show full derivation · Counting drops in view</summary>

<a id="theory-18.1.1-p8"></a>
Add up the time that all the drops spend in view, in two ways.

<a id="theory-18.1.1-p9"></a>
Watch for a period $T$ that is much longer than any drop’s stay. If the average number in view is $N$, the drops together spend a time $NT$ there. Counted drop by drop, $JT$ drops enter and each stays for $\bar\tau$ on average. Drops already in view at the start or still there at the end add an error that does not grow with $T$, so its share vanishes.

<a id="theory-18.1.1-eq3" tabindex="-1"></a>
[Equation 18.1.1.3](#theory-18.1.1-eq3) · The same drop-seconds counted twice

$$
\begin{aligned}
NT&=(JT)\,\bar\tau,\\[5pt]
\frac{N_\text{small}}{N_\text{large}}&=\frac{J_\text{small}}{J_\text{large}}\,\frac{\bar\tau_\text{small}}{\bar\tau_\text{large}}=8\times2=16.
\end{aligned}
$$

<a id="theory-18.1.1-p10"></a>
**Check two limits.** If both sizes stay equally long, the photograph gives the true ratio of 8. If a size never leaves the view, its count keeps growing and no steady average exists.

</details>

### Does each drop have time to dry?

<a id="theory-18.1.1-p11"></a>
Only the *mean* time appears in [Equation 18.1.1.2](#theory-18.1.1-eq2). Is the mean also enough to tell us whether the drops dry? Choose an endpoint first, say 5% water by mass. For each drop there are now two times to compare: the time it *needs* to reach that endpoint, and the time it *has* on its own path before it meets a wall or an outlet.

<a id="theory-18.1.1-p12"></a>
Suppose that a small drop needs 2.5 s and a large one 10 s. Both numbers are invented. The [steady shrinking of *D*²](../thermodynamics/condensation-kinetics.md#theory-4.4.1-eq2) would give their ratio of four, if both drops met the same constant conditions and shrank in the same way to the same fraction of their starting diameter. Real drops can depart from that rule. The air can get damper as [the drops share it](../thermodynamics/condensation-kinetics.md#theory-4.4.3-p3), and a crust can slow the last water.

<a id="theory-18.1.1-p13"></a>
Now compare two chambers. Both receive the same spray, with eight small drops entering for each large one. No drops merge or break in flight. We stop the clock when a drop first touches a wall or leaves, so this is a *flight time*. Powder that sticks may stay in the dryer much longer, and we return to it below. The mean flight time is 12 s in both.

| Paths through the chamber | Mean flight time | Large drops arriving too wet |
| --- | ---: | ---: |
| All drops take 12 s | 12 s | none |
| Half of each size take 4 s, the rest 20 s | 12 s | half |

<a id="theory-18.1.1-p14"></a>
By [Equation 18.1.1.2](#theory-18.1.1-eq2), both chambers hold the same average number of each class on this first flight, so even a perfect average count would not reveal the difference. Yet in the second, half of the large drops reach the end of their path after 4 s and still need 6 s more. Where they land they may stick. All the small drops reach the 5% endpoint in both chambers.

<a id="theory-18.1.1-p15"></a>
That is a prediction one could test, but sorting the catch by size is not enough. Drops shrink as they dry, and a small grain may have begun as either size. So mark one inlet size with an inert tracer that does not alter its drying. Send the marked drops in as a short pulse at a known time and leave the rest of the spray unchanged. At each outlet and wall sampler, sort the marked arrivals by the time since the pulse and measure their water at once. Even if both paths end at one outlet, the 4 s and 20 s arrivals separate, provided that the pulse and the sampling intervals are short compared with the 16 s between them. Then repeat with the other size. If this account is right, only the 100 µm drops that arrive at 4 s are too wet. A chamber average would hide them.

<a id="theory-18.1.1-p16"></a>
For the size calculation, go further. Assume all the water has left before the particle reaches a wall or an outlet. We know its solid mass. How large is it?

<a id="theory-18.1.2"></a>
## 18.1.2 Solids balance and powder morphology

### One mass, two outlines

<a id="theory-18.1.2-p1"></a>
Give the compact solid a density of 1,680 kg/m³. A cubic metre of our solution contains $0.20\times1{,}050=210$ kg of solids, and they would fill $210/1{,}680=1/8$ of a cubic metre. So a drop that dries to a compact sphere keeps one eighth of its volume and *half* of its diameter. That is the 50 µm sphere in the opening picture. The small drop gives 25 µm.

<a id="theory-18.1.2-p2"></a>
Now let the particle enclose empty space. Its *outer volume* is everything inside its outline, solid and voids together. The *void fraction* $\varepsilon$ is the share of the outer volume that is empty. Let $\rho_\text{solid}$ be the density of the compact solid. One drop that dries to one sphere has an outer diameter

<a id="theory-18.1.2-eq1"></a>
[Equation 18.1.2.1](#theory-18.1.2-eq1)

$$
d=D\left[\frac{w\,\rho_\text{drop}}{(1-\varepsilon)\,\rho_\text{solid}}\right]^{1/3}.
$$

<a id="theory-18.1.2-p3"></a>
If half of the outer volume is void, the outer volume doubles and the diameter grows by $2^{1/3}$, or 26%.

| Wet drop | Compact | Half void |
| ---: | ---: | ---: |
| 50 µm | 25.0 µm | 31.5 µm |
| 100 µm | 50.0 µm | 63.0 µm |

<a id="theory-18.1.2-p4"></a>
In the opening picture the void is a single hole in the middle. The solid takes up half of the outer volume, so the hole takes up the other half and has the volume of the compact sphere, 50 µm across. The shell is only 6.5 µm thick. Many small pores could add up to the same void fraction, and the outer diameter would be the same. Diameter alone reveals neither the hole nor the pores.

<details class="theory-proof">
<summary>Show full derivation · From a wet drop to the outline of a dry particle</summary>

<a id="theory-18.1.2-p5"></a>
Assume one sphere per drop, with all its solids kept. Write the same solid mass before and after drying.

<a id="theory-18.1.2-eq2" tabindex="-1"></a>
[Equation 18.1.2.2](#theory-18.1.2-eq2) · Solids before and after

$$
\begin{aligned}
w\,\rho_\text{drop}\,\frac{\pi D^3}{6}&=(1-\varepsilon)\,\rho_\text{solid}\,\frac{\pi d^3}{6},\\[5pt]
\frac{d^3}{D^3}&=\frac{w\,\rho_\text{drop}}{(1-\varepsilon)\,\rho_\text{solid}}=\frac{0.125}{1-\varepsilon}.
\end{aligned}
$$

<a id="theory-18.1.2-p6"></a>
Take the cube root to recover [Equation 18.1.2.1](#theory-18.1.2-eq1). With $\varepsilon=0$ the ratio $d/D$ is 0.5, and with $\varepsilon=0.5$ it is 0.630. A single central hole has diameter $\varepsilon^{1/3}d$, or $0.794\times63.0=50.0$ µm.

**Check the limit.** A drop that does not swell cannot become larger than it was. Setting $d=D$ gives $\varepsilon=0.875$, the most void such a particle can have. Our half-void case needs no swelling. Nothing here used the volume of the water, so we did not have to assume that the volumes of water and solid add up to that of the solution.

</details>

<a id="theory-18.1.2-p7"></a>
Why would a drop dry hollow? One proposed route starts at the surface. As water leaves, [the skin can dry while the middle is still wet](../thermodynamics/condensation-kinetics.md#theory-4.4.4-p1). If the solids there lock into a crust that no longer shrinks, the water lost afterward leaves space behind. If the drop boils, an elastic crust may inflate and then collapse as it cools [[1]](#francia-thesis "Francia García (2014) · Appendix II, pp. A II-261–262, PDF pp. 304–305 · Review of crust formation, hollow and collapsed particles, citing earlier work."). Which happens depends on the material and the drying history. A drop size tells us neither.

<a id="theory-18.1.2-p8"></a>
Both shapes have been seen in one product. Micrographs of a spray-dried detergent show hollow particles and folded, collapsed ones in the same range of sizes [[1]](#francia-thesis "Francia García (2014) · Appendix II, pp. A II-260 and A II-262, PDF pp. 303 and 305, and Fig. 9, panels 16 and 18, p. A II-273, PDF p. 316 · Hollow and collapsed particles below 150 µm."). The thesis does not give the size of their parent drops, and most of that powder was clusters of several particles. So the images show that the shapes occur. They do not test our diameters.

### A bag is not a particle

<a id="theory-18.1.2-p9"></a>
A bag of powder has a third volume, because air also fills the gaps *between* the particles. Our compact particle has a density of 1,680 kg/m³ and the half-void one 840, counting its outer volume. Suppose that the particles fill 60% of a bag and the gaps take the rest. The *bulk density*, powder mass divided by bag volume, is then 1,008 or 504 kg/m³. The 60% is another assumption. A light bag can mean hollow particles or loose packing. The gaps play no part in the 31.5 or 63 µm.

### Did it dry hollow, or did two drops meet?

<a id="theory-18.1.2-p10"></a>
You find a spherical particle in the bag that is 31.5 µm across. The spray contained 50 µm drops, which would each make a compact sphere of 25 µm. What happened?

<a id="theory-18.1.2-p11"></a>
It may be one drop that dried half void. But suppose that two of the 50 µm drops met and merged *before* drying, and the merged drop then dried compact. It has twice the solids, so twice the compact volume, and its diameter is again $25\times2^{1/3}=31.5$ µm.

| History | Outer diameter | Solids in the particle |
| --- | ---: | ---: |
| One drop, half void | 31.5 µm | 13.7 ng |
| Two drops merged, compact | 31.5 µm | 27.5 ng |

<a id="theory-18.1.2-p12"></a>
A microscope that shows only the outline cannot choose between them. The *mass of one particle* can distinguish these two histories if we know how much solid each starting drop carried. The total solids cannot, because merging moves solids from two particles into one and loses none. Breakup is the reverse. It [raises the count and leaves the material unchanged](../dynamics/breakup-fragments.md#theory-5.5.2-p2). So “one drop makes one particle” is a separate assumption, and a perfect solids balance does not test it.

<a id="theory-18.1.2-p44"></a>
Now let *eight* small drops merge and dry compact. They make a particle of 110 ng and 50 µm, exactly what one large drop makes when it dries compact. Neither the mass nor the diameter can tell these two histories apart, even when the feed is known. A tracer confined to one inlet size could distinguish them.

The program repeats the sizes and the merged pair.

```python
import numpy as np

wet_diameter = np.array([50e-6, 100e-6])  # m
relative_number = np.array([8, 1])  # drops crossing the plane
solids_fraction = 0.20  # by mass
drop_density = 1050.0  # kg/m³
solid_density = 1680.0  # kg/m³

def outer_diameter(solids_mass, void_fraction):
    outer_volume = solids_mass / (solid_density * (1 - void_fraction))
    return np.cbrt(6 * outer_volume / np.pi)

solids_mass = solids_fraction * drop_density * np.pi * wet_diameter**3 / 6
solids_carried = relative_number * solids_mass

print("solids per drop (ng):", np.round(solids_mass * 1e12, 1))
print("share of solids:", np.round(solids_carried / solids_carried.sum(), 2))
print("compact (µm):", np.round(outer_diameter(solids_mass, 0.0) * 1e6, 1))
print("half void (µm):", np.round(outer_diameter(solids_mass, 0.5) * 1e6, 1))

merged_mass = 2 * solids_mass[0]
print(f"two small drops merged: {merged_mass * 1e12:.1f} ng, "
      f"{outer_diameter(merged_mass, 0.0) * 1e6:.1f} µm compact")
```

```text
solids per drop (ng): [ 13.7 110. ]
share of solids: [0.5 0.5]
compact (µm): [25. 50.]
half void (µm): [31.5 63. ]
two small drops merged: 27.5 ng, 31.5 µm compact
```

<a id="theory-18.1.2-p24"></a>
**Try it.** Change the solids fraction to 0.40 and predict the compact diameters before you run it. Keep the solution density fixed. A real solution this strong would usually be denser, but holding the density isolates the effect of the solids fraction. The diameters become 31.5 and 63.0 µm, so a stronger solution can also imitate a void. Now compare across the two runs. One small drop at 0.40 and a merged pair at 0.20 both give 27.5 ng and 31.5 µm. Even the mass of a particle needs a known feed. The balance below uses the original feed, at 0.20.

### Follow 100 kg to the bag

<a id="theory-18.1.2-p13"></a>
Now follow the solids instead of the particles. Draw a boundary around the chamber, its ducts and its *cyclone*, a device that spins the gas so that particles are thrown to the wall and collected. Over one period, $F$ is the mass of dry solids fed. Then $B$ falls to the bottom outlet, $C$ is recovered from the cyclone as *fines*, and $E$ leaves in the exhaust air. $W$ is the *signed* change on the chamber wall, the mass of solids there at the end minus the mass at the start. It is positive when the wall gains powder and negative when it loses some. Water is left out of every term. If the solids in the air, ducts and cyclone do not change and nothing else enters or leaves,

<a id="theory-18.1.2-eq3"></a>
[Equation 18.1.2.3](#theory-18.1.2-eq3)

$$
F=B+C+E+W.
$$

<a id="theory-18.1.2-p14"></a>
Our invented period feeds 100 kg. It yields 70 kg at the bottom, 20 kg of fines and 3 kg of exhaust, and the wall gains 7 kg. The two recovered streams go into one bag, so the *recovery* is 90%. The sum closes at 100. This tests the balance only if we weigh the wall gain independently. Finding it by subtraction forces agreement. What is in the bag?

<a id="theory-18.1.2-p15"></a>
Assume for now that only solids from this period’s feed reach the bag. Constant stocks are not enough to ensure this, because old dust can leave a duct while new dust takes its place. Each size brought 50 kg, and 10 kg never reached the bag. Try the two extremes. In both, the 20 kg of fines comes from small drops.

| Solids from (kg) | Bottom | Fines | Exhaust | Wall | In the bag |
| --- | ---: | ---: | ---: | ---: | ---: |
| **A** · small drops | 20 | 20 | 3 | 7 | **40** |
| **A** · large drops | 50 | 0 | 0 | 0 | **50** |
| **B** · small drops | 30 | 20 | 0 | 0 | **50** |
| **B** · large drops | 40 | 0 | 3 | 7 | **40** |

<a id="theory-18.1.2-p16"></a>
All four stream totals agree. Case B may look odd, since we expect small drops to leave small particles, and those to follow the air into the exhaust. That expectation comes from how particles move. The four weights contain no trace of it.

<a id="theory-18.1.2-p17"></a>
A and B are also the limits. The bag cannot hold more than the 50 kg that either size supplied. So 90 kg must include at least 40 kg of each, and any split in between is possible. Recover all 100 kg and both sizes must be there in full. At half recovery the bag could hold either size alone.

<a id="theory-18.1.2-fig1"></a>
<img src="../../images/industrial-sprays-and-drying/bounds.svg" width="360" alt="The horizontal axis gives total solids recovered, 0 to 100 kg. The vertical axis gives solids from small drops, 0 to 50 kg. The band spans 0 to 50 at 50 kg recovered, narrows to 40 through 50 at 90 kg and closes at 50 kg when all 100 kg are recovered.">

**Figure 18.1.2.1.** Each drop size supplies 50 kg of solids. Only this feed reaches the bag. Read up from the total recovered to find the possible masses from small drops. At 90 kg the marked line runs from A to B. The band gives limits, with no preference for the middle. Calculated from [the most and least that each drop size could supply](#theory-18.1.2-eq4), derived just below.

<details class="theory-proof">
<summary>Show full derivation · Limits on the mixture in the bag</summary>

<a id="theory-18.1.2-p18"></a>
Assume that no solids from earlier periods reach the product and that each size feeds equal solids, $F/2$. Drops may merge or break, because $x$ below follows the solids and not the particles.

<a id="theory-18.1.2-p19"></a>
Let $x$ be the mass in the bag that came from small drops. The rest, $B+C-x$, came from large ones. Neither can be negative or exceed what was fed.

<a id="theory-18.1.2-eq4" tabindex="-1"></a>
[Equation 18.1.2.4](#theory-18.1.2-eq4) · What each size could supply

$$
\begin{aligned}
0\le x&\le \tfrac12F,\\
0\le B+C-x&\le \tfrac12F,\\[5pt]
\max\!\left(0,\;B+C-\tfrac12F\right)\le x&\le\min\!\left(\tfrac12F,\;B+C\right).
\end{aligned}
$$

<a id="theory-18.1.2-p20"></a>
With $F=100$ and $B+C=90$ kg this gives $40\le x\le50$. Every value is possible. Send $50-x$ of small-drop solids and $x-40$ of large-drop solids to the 10 kg outside the bag, divide each between wall and exhaust in the ratio 7 to 3, and all the totals are kept.

<a id="theory-18.1.2-p21"></a>
**Check the limits.** With $B+C=100$ the range closes to $x=50$. With $B+C=50$ it opens to anything from 0 to 50, and the bag could contain solids from one size only. To turn $x$ into a count we need one more assumption, that each drop gives one intact particle. One large particle then holds the solids of eight small ones, so the count ratio by drop of origin, small to large, is $8x/(B+C-x)$ whenever the bag contains large particles. For our 90 kg recovery it runs from $320/50=6.4$ to $400/40=10$. At $x=45$ both sizes are lost equally and the ratio is 8, as in the spray.

</details>

### Same solids, different count

<a id="theory-18.1.2-p38"></a>
How many particles are in the 90 kg bag? Assume that every drop gives one intact particle, and count each particle by the *drop it came from*. A large drop carries the solids of eight small ones. In A, 40 kg from small drops and 50 kg from large ones then give $8\times40/50=6.4$ small-drop particles for each large-drop particle. In B the ratio is $8\times50/40=10$. The spray had 8. The limits in kilograms need no such assumption. They follow the solids, and hold even if drops merge. The counts do not.

<a id="theory-18.1.2-p43"></a>
Counting by origin is also different from counting by size. Suppose that in A every small drop dries 7/8 void and every large one compact. All the particles are then 50 µm across. The ratio by origin is still 6.4, but a sieve would find no small particles at all.

<a id="theory-18.1.2-p39"></a>
Merging breaks the link in another way. Take 80 small drops and 10 large ones, and recover everything. Before drying, 32 of the small drops merge in pairs. All the particles then dry compact.

| Particles in the bag | Number | Solids, in units of one small drop |
| --- | ---: | ---: |
| 25 µm, single small drops | 48 | 48 |
| 31.5 µm, merged pairs | 16 | 32 |
| 50 µm, large drops | 10 | 80 |

<a id="theory-18.1.2-p40"></a>
There are 74 particles. How many small ones are there for each large one? It depends on where we draw the line, and on whether every particle is counted.

| How we count | Small | Large | Ratio |
| --- | ---: | ---: | ---: |
| All 74, split at 40 µm | 48 + 16 = 64 | 10 | 6.4 |
| All 74, split at 30 µm | 48 | 16 + 10 = 26 | 1.8 |
| Only 25 and 50 µm, pairs left out | 48 | 10 | 4.8 |

<a id="theory-18.1.2-p47"></a>
The first ratio equals the one in A, yet here nothing was lost. In all three rows, small drops supplied half of the solids in the bag. So a count ratio needs its size limits and a list of what was left out. Even then, it does not show how much of the solids came from each drop size.

### Did 7 or 22 kg stick to the wall?

<a id="theory-18.1.2-p22"></a>
How much powder stuck to the wall during the period? The gain of 7 kg gives only a difference,

<a id="theory-18.1.2-eq5"></a>
[Equation 18.1.2.5](#theory-18.1.2-eq5)

$$
W=W_\text{on}-W_\text{off},
$$

<a id="theory-18.1.2-p23"></a>
where $W_\text{on}$ is all the mass deposited and $W_\text{off}$ all the mass that came off again. Seven on and none off gives 7. So does 22 on and 15 off. The feed, the product and the exhaust can be the same in both. The gain $W$ already has the 15 kg subtracted, so we must not add it to the feed as well.

<a id="theory-18.1.2-p25"></a>
It does matter where the 15 kg came from. Suppose that small drops laid it all down in an earlier period, and that it now falls to the bottom outlet. The 22 kg of new deposit is all from large drops and stays on the wall. The exhaust takes 3 kg from small ones. These routes are invented, like the rest of the example.

| Solids from (kg) | Fed | Bottom | Fines | Exhaust | Wall change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh small drops | 50 | 27 | 20 | 3 | 0 |
| Fresh large drops | 50 | 28 | 0 | 0 | +22 |
| Old deposit, small drops | 0 | 15 | 0 | 0 | −15 |
| **Total** | **100** | **70** | **20** | **3** | **+7** |

<a id="theory-18.1.2-p41"></a>
Every row closes. The mass fed equals the mass that left plus the change on the wall, so the old deposit enters as −15 and not as extra feed. Every total is the same as before. The bag takes the bottom and fines columns, 90 kg, but only 75 kg of that is from today’s feed. It holds $27+20+15=62$ kg from small drops, well past our limit of 50. To use the 40 to 50 kg range, start with an empty system or show that no solids from earlier periods reached the bag.

### A share is not an efficiency

<a id="theory-18.1.2-p26"></a>
The fines are 20 of the 90 kg recovered, or 22%. Does the cyclone catch only 22%? No. That number compares two *products*. The [efficiency of a collector](industrial-collectors-and-emissions-accounting.md#theory-18.4.1-p2) is the share it keeps of what *entered it*. We need to know what entered. Suppose that all the exhaust passed through the cyclone, and that the solids held in the cyclone and its ducts did not change. Then $20+3=23$ kg entered, and the cyclone caught 20/23, or 87%.

<a id="theory-18.1.2-p27"></a>
To see the two numbers part, let the exhaust carry 10 kg and the wall gain nothing. The bag still holds 90 kg and the fines are still 22% of it, but the cyclone now catches 20 of 30 kg, only 67%.

The program assumes a clean start. Its count ratios are by drop of origin and assume one intact particle per drop. It needs more than 50 kg recovered, so that both sizes must be present. A third case recovers everything.

```python
fed_from_each_size = 50.0  # kg of dry solids

cases = {  # bottom, fines, exhaust, wall gain (kg)
    "original": (70.0, 20.0, 3.0, 7.0),
    "more exhaust": (70.0, 20.0, 10.0, 0.0),
    "all recovered": (80.0, 20.0, 0.0, 0.0),
}
for name, (bottom, fines, exhaust, wall_gain) in cases.items():
    assert bottom + fines + exhaust + wall_gain == 2 * fed_from_each_size
    recovered = bottom + fines
    assert recovered > fed_from_each_size and fines + exhaust > 0
    least_small = max(0.0, recovered - fed_from_each_size)
    most_small = min(fed_from_each_size, recovered)
    lowest_ratio, highest_ratio = (
        8 * small / (recovered - small) for small in (least_small, most_small)
    )
    print(f"{name}: small-drop solids {least_small:.0f} to {most_small:.0f} kg, "
          f"origin count ratio {lowest_ratio:.1f} to {highest_ratio:.1f}")
    print(f"  fines share {fines / recovered:.0%}, "
          f"cyclone efficiency {fines / (fines + exhaust):.0%}")
```

```text
original: small-drop solids 40 to 50 kg, origin count ratio 6.4 to 10.0
  fines share 22%, cyclone efficiency 87%
more exhaust: small-drop solids 40 to 50 kg, origin count ratio 6.4 to 10.0
  fines share 22%, cyclone efficiency 67%
all recovered: small-drop solids 50 to 50 kg, origin count ratio 8.0 to 8.0
  fines share 20%, cyclone efficiency 100%
```

<a id="theory-18.1.2-p28"></a>
In the second case 7 kg shifts from wall storage to exhaust. More dust enters the cyclone and its efficiency falls, yet the range of mixtures stays the same. In the third, the cyclone loses nothing and yet has the smallest share.

### Sizes from an industrial tower

<a id="theory-18.1.2-p29"></a>
Does each drop make one particle in a real dryer? Francia and colleagues studied an industrial tower in which detergent slurry was sprayed into a rising swirl of hot air. Most of the powder left on a belt at the bottom, and the air carried fines out to cyclones. Before the tracer went in, those fines were 2.8% of the powder leaving the tower [[2]](#francia "Francia et al. (2015) · p. 1805 and Table 1, p. 1807 · Layout with cyclones, and elutriated fines as a share of the full exiting powder, stage P−1."). Like our 22%, that is a split between products. The paper does not give that split on a dry basis or say how much the cyclones missed.

<a id="theory-18.1.2-p30"></a>
Look first at the sizes. The drops were measured by laser on a separate rig built to copy the tower [[2]](#francia "Francia et al. (2015) · p. 1806 · Laser diffraction on an external rig, and sieving of the belt samples."). Half of the *spray* volume was in drops smaller than 292 µm. Drops smaller than 530 µm made up 90%. The *belt powder* was sieved and weighed. In the first production stage, 90% of its mass lay below 1,350 µm. In the next two stages that size was 3,234 and 2,450 µm [[2]](#francia "Francia et al. (2015) · p. 1809 and Fig. 5b, p. 1810 · Droplet percentiles by volume, product percentiles by mass: 1350, 3234 and 2450 µm in the three production stages.").

<a id="theory-18.1.2-p42"></a>
Did particles grow, or were the small ones just lost? Losing small drops can raise the 90% size, with no growth at all. But if each drop only shrinks, selection alone cannot put any particle above the largest starting diameter. The drops seen on the rig ranged from 20 to about 1,000 µm [[2]](#francia "Francia et al. (2015) · p. 1809 · Droplet size range of 20–1000 µm, measured on the external rig."). In all three stages, at least a tenth of the belt powder by mass was coarser than that. The authors conclude that particles grew.

<a id="theory-18.1.2-p45"></a>
How firm is that inference? Swelling could also make a large particle, but the thesis from the same project found no evidence of inflation in its porosity data [[1]](#francia-thesis "Francia García (2014) · Appendix II, p. A II-259, PDF p. 302 · No evidence that the drops inflated."). The 1,000 µm is the largest size observed on the *rig*. The tower may have held larger drops that the rig missed. If the laser gave slow drops extra weight, as our photographs did, the spray percentiles would shift, though not the largest size seen. Laser and sieve also define size differently. So these numbers support growth without giving a growth factor.

### Dye the wall

<a id="theory-18.1.2-p31"></a>
Where could a large grain get extra material? One place is the wall. The [wall tracer experiment](../dynamics/surface-reservoirs.md#theory-5.4.3-p9) followed that route. After an initial run with undyed slurry, the team sprayed dyed slurry to mark the active layers of the deposits. They then stopped the slurry and let the airborne powder clear, while a water mist kept the air conditions similar. Last, they restarted with undyed slurry [[2]](#francia "Francia et al. (2015) · pp. 1808–1809 and Fig. 4 · Dyed production, changeover with water nozzles, then undyed production."). From then on, dyed powder on the belt had to come from the wall, provided that the air really was clear.

<a id="theory-18.1.2-p48"></a>
To check that, they repeated the sequence separately and shut the tower down after an earlier clearing of the same kind, before any dye was sprayed. The powder still suspended weighed less than 0.4% of the deposits [[2]](#francia "Francia et al. (2015) · p. 1809 and Fig. 4 · Separate check after CH−1."). That percentage is a share of the *deposits*. The dyed shares below are shares of the *belt powder*, so we cannot subtract one from the other.

<a id="theory-18.1.2-p46"></a>
How much of a belt sample was dyed? The researchers compared the dye content of each size class with fully dyed powder of the same class [[2]](#francia "Francia et al. (2015) · p. 1810, Eq. 1 · Dye content relative to fully dyed powder of the same size class."). To get one share for the whole sample, weight each class by its mass [[1]](#francia-thesis "Francia García (2014) · Chapter V, p. 138, PDF p. 175 · The overall dyed share is described as mass averaged."). Take an invented sample with 90 g of fine powder that is 20% dyed and 10 g of coarse powder that is 60% dyed. It holds $18+6=24$ g of dyed powder in 100 g, or 24%. A plain average of the two percentages would say 40%.

<a id="theory-18.1.2-p32"></a>
After the restart, the tower took about 100 s to fill with airborne powder and reach its steady output [[2]](#francia "Francia et al. (2015) · p. 1809 and Fig. 5a · About 100 s to fill, from a separate repeat of the sequence."). In the first belt sample, about 20% of the powder came from dyed deposits. Near the end of filling it was still **about 12%** [[2]](#francia "Francia et al. (2015) · p. 1811 and Fig. 8 · 20 ± 1% in the first sample, 12 ± 1% near the end of filling."). The share fell as undyed powder settled on the wall and mixed into what came off, so the fall does not show that the wall gave back less. Even the first value has a limit. That sample took about 15 s, and powder that stuck and came off faster than that looked undyed. The authors therefore call it a minimum estimate of what the wall returned [[2]](#francia "Francia et al. (2015) · pp. 1811–1812 · First-sample values as minimum estimates, because exchanges faster than the roughly 15 s sample appear undyed.").

<a id="theory-18.1.2-p33"></a>
The paper gives no absolute feed or exhaust rates and no weight for all the deposits, so we cannot close a solids balance for this tower. That is why ours is invented. But one plate in the wall could be taken out and weighed. Its weight stayed nearly constant while its color changed from white to dyed and mostly back to white [[2]](#francia "Francia et al. (2015) · p. 1810 and Figs. 6–7, p. 1811 · Constant weight during the color changes, at one inspection level."). That goes one step beyond our 22 on and 15 off. At that spot, powder came and went and the net was close to zero.

### What would settle it?

<a id="theory-18.1.2-p34"></a>
Go back to the promise about the bag. The simplest forecast from our spray is one compact particle per drop, with the same fraction of each size lost. It predicts only particles of 13.7 and 110 ng, 25 and 50 µm across, eight to one in the bag. Every part of that can fail in a measurement.

| What we do not know | What to measure |
| --- | --- |
| How many drops enter? | Drops crossing a plane per second, or average counts in view divided by mean time in view |
| Solids in each drop | Solids mass per wet volume for each drop size |
| Dry on arrival? | Water in a timed pulse of one marked inlet size, sorted by arrival time |
| At 31.5 µm, hollow or a merged pair? | Single-particle mass and diameter at known feed composition |
| At 50 µm and 110 ng, one drop or eight? | A tracer in one inlet size |
| Which drops are missing? | Dry mass from each marked inlet size in the bottom product, the fines *and* the exhaust |
| How did the wall change? | Final deposit minus initial deposit, with its sign |
| Old powder in the bag? | A tracer in material stored before the run |
| How good is the cyclone? | Solids entering and leaving it over the same period |

<a id="theory-18.1.2-p35"></a>
A failed forecast shows that at least one assumption is wrong, but it may not show which. We have already met a count ratio of 6.4 twice, once from lost particles and once from merged ones. With a uniform feed of known composition, the masses of single particles help separate those two. Merged pairs would weigh 27.5 ng, a value that the simple forecast never produces. Eight merged drops would weigh 110 ng, which it does produce. A tracer could distinguish those histories. Marking one inlet size is an ideal test, since a single nozzle sprays every size from the same liquid. The tower’s dye marked *when* powder was sprayed, for all sizes at once.

<a id="theory-18.1.2-p36"></a>
> A wet spectrum, together with the solution density and solids mass fraction, tells us how much solid each drop started with. It does not tell us the powder. In our example a 100 µm drop can become a 50 or a 63 µm particle of the same mass, and the same 90 kg in the bag can hold 40 to 50 kg from small drops if all the powder comes from this run. To predict the powder we also need to know how the drops dried, what they met and which ones reached the bag.

<a id="theory-18.1.2-p37"></a>
Here every particle began as a drop that already contained its solids. What if the solid was never in a drop, but formed from hot vapor? Then the first size to explain is that of the smallest grains. That question belongs to [§18.2 on particle formation in a hot tube](high-temperature-particle-synthesis.md#theory-18.2.1-p1).

[Part VI opening and symbols](../parts/part-iv/index.md) · [Index for this part](../parts/part-iv/subject-index.md)

## Sources

<a id="francia-thesis"></a>
[1] Víctor Francia García (2014). *Spray Drying of Detergents in Counter Current Towers: A Study of Turbulent Swirling Flows, Fouling and Agglomeration*. EngD thesis, University of Birmingham. [Birmingham eTheses 5646](https://etheses.bham.ac.uk/5646/). Chapter V, p. 138 (PDF p. 175), and Appendix II, pp. A II-259–262 and Fig. 9, p. A II-273 (PDF pp. 302–305 and 316). The thesis finds no evidence that the drops inflated and describes most of the powder as agglomerated. It comes from the same research program as [2], so we use it only for particle shapes, swelling and the averaging method, not as a second test of the tracer result.
Return to [crusts and collapse](#theory-18.1.2-p7), [the micrographs](#theory-18.1.2-p8), [the test for swelling](#theory-18.1.2-p45) or [the mass average](#theory-18.1.2-p46).

<a id="francia"></a>
[2] Víctor Francia, Luis Martín, Andrew E. Bayly and Mark J. H. Simmons (2015). *The Role of Wall Deposition and Re-Entrainment in Swirl Spray Dryers*. AIChE Journal 61(6), 1804–1821. [doi:10.1002/aic.14767](https://doi.org/10.1002/aic.14767). Open access, CC BY 4.0. Table 1, p. 1807, and pp. 1805–1806 and 1808–1812, Figs. 4–8.
Return to [the split between products](#theory-18.1.2-p29), [the sizes](#theory-18.1.2-p30), [the largest drops](#theory-18.1.2-p42), [the tracer sequence](#theory-18.1.2-p31), [the check on leftover powder](#theory-18.1.2-p48), [the dye comparison](#theory-18.1.2-p46), [the dyed share](#theory-18.1.2-p32) or [the wall plate](#theory-18.1.2-p33).

---
theorySection: true
theorySymbols:
  A: local-projected-area@theory-22.1.1-p8
  D: diameter@theory-22.1.1-p8
  H: local-full-depth@theory-22.1.1-p9
  V: local-envelope-volume@theory-22.1.1-p9
  L: local-mean-depth@theory-22.1.1-p9
  π: local-circle-constant@theory-22.1.1-p8
  z: local-height-above-midplane@theory-22.1.1-p10
  m: local-particle-mass@theory-22.1.2-p2
  ρ: local-solid-density@theory-22.1.2-p1
  φ: local-void-fraction@theory-22.1.2-p1
  i: local-grain-type@theory-22.1.2-p8
  N: local-arrival-number@theory-22.1.2-p8
  p: local-inclusion-probability@theory-22.1.2-p8
  E: local-expected-entries@theory-22.1.2-p8
  f: local-arriving-share@theory-22.1.2-p13
  g: local-expected-entry-share@theory-22.1.2-p13
description: See why two grains with the same outline can differ tenfold in mass, and why two different mixtures of arriving dust can lead to the same expected catalog counts.
---

# 22.1 Cosmic dust collections and inferred populations

<a id="theory-22.1"></a>
<a id="theory-22.1-fig1"></a>
![Two invented grains have the same circular outline from above, 10 µm across. Cut side-on, one is a compact sphere 10 µm deep. The other is a flattened, porous grain 5 µm deep. The view from above shows neither the depth nor the pores. The pore pattern is schematic.](../../images/cosmic-dust/toc.svg)

<a id="theory-22.1-p1"></a>
A [planet’s shadow](../planetary/retrieving-layers-on-distant-worlds.md#theory-21.4.2-p37) hides the individual grains that helped cast it. How much more can we learn when we have the grains in hand? Imagine two dust grains under a microscope. From above, each shows the same circular outline, 10 µm across. One has ten times the mass of the other. Can we tell which is heavier, or even which kind reached the plate more often? In 1994 an aircraft carried sticky plates through the stratosphere, about 20 km up, and NASA cataloged particles picked from them one at a time [[1]](#catalog "CDPET (1997) · PDF p. 2 · Oil-coated flat plates flown in 1994 at 20 km cruise. Particles were removed individually."). Each catalog page gives an image, a size and a tentative type. We would like to know the mass of each grain and the mixture that reached the plates. The record answers neither question by itself.

<a id="theory-22.1-p2"></a>
The two gaps are different. An image leaves out what lies along the line of sight. A catalog leaves out the grains that never entered it. We will read one real entry to see what was measured, then use invented grains, whose every property we know, to see how far each gap can mislead us.

## Knowledge graph

<a id="theory-22.1-p3"></a>
How can two different samples give the same result? The dark band shows two kinds of match. On the left the grains look alike from above. On the right two collections give the same *expected counts*, the average numbers of entries over many repeats of each collection. An arrival means a grain touches the plate. Inclusion is the chance of then entering the catalog. A separate measurement tells us which grains are compact (dark bars) and which are porous (light bars). The matching outlines cannot do that.

<a id="theory-22.1-fig2"></a>
<img src="../../images/cosmic-dust/graph.svg" width="350" alt="A map with two linked halves around a central band titled One record, several explanations. For one grain, hidden structure projects to an outline. A compact grain and a thin, porous grain give the same outline, yet at equal solid density their masses are in the ratio 10 to 1. The outline alone cannot determine mass, which also needs depth, pores and density. For many grains, the incoming mix passes through inclusion into the record. Each case has 200 arrivals. In case X, 100 compact and 100 porous grains with entry chances of 80% and 20% give expected counts of 80 and 20. In case Y, 160 compact and 40 porous grains with equal entry chances of 50% give the same expected counts. The counts alone cannot determine the incoming mix. A dashed arrow says structure might affect inclusion. All values are invented." />

<a id="theory-22.1-p4"></a>
The two lines ending in flat bars mark what we cannot infer from those matches alone. The dashed arrow suggests a link between the two questions. A grain’s structure might change its chance of sticking, surviving or being picked. The image cannot tell us whether it does. What exactly does a catalog page record?

<a id="theory-22.1.1"></a>
## 22.1.1 Catalog descriptors and projection

### What does one entry say?

<a id="theory-22.1.1-p1"></a>
Take particle L2036B1. The catalog lists it as 10 × 3 µm, irregular, transparent, colorless and glassy in luster, and assigns it to type C [[1]](#catalog "CDPET (1997) · printed p. 64, PDF p. 17 · Entry for L2036B1, photo 97E00013. The same values appear in the table on PDF p. 10."). Each item answers a narrower question than it seems to.

| Catalog item | What it records | What it leaves open |
| --- | --- | --- |
| Size, 10 × 3 µm | Two spans in the plane of the image | Projected area, depth and mass |
| Type C | A provisional judgment that the grain is extraterrestrial | Confirmed origin |
| Cluster 7, related to L2036B2 | A link to another entry and to a parent particle | An independent arrival |
| Plate L2036, 300 cm² for 26 h | The exposure of the plate | The chance that a grain is caught and cataloged |

<a id="theory-22.1.1-p2"></a>
*Type is provisional.* C stands for cosmic dust or other extraterrestrial material. The compilers say that types serve description and curation, and are not firm identifications [[1]](#catalog "CDPET (1997) · PDF pp. 4–5 · Types are tentative and are not scientific classifications. Definitions of type C and of the contaminant types."). The catalog also has categories for natural terrestrial material and particles from rocket exhaust. We will say that L2036B1 is *cataloged as type C*, and no more.

### Are two spans enough to give an area?

<a id="theory-22.1.1-p3"></a>
The size has a precise recipe. Find the smallest dimension in the plane of the image, then measure the largest at a right angle to it [[1]](#catalog "CDPET (1997) · PDF p. 3 · Definition of SIZE for an irregularly shaped particle."). So 10 and 3 µm are two widths. Neither is a depth.

<a id="theory-22.1.1-p4"></a>
They do not give the area either. A 10 × 3 µm rectangle covers 30 µm². An ellipse with the same two spans covers $\pi\times10\times3/4=23.6$ µm². A grain with a notch in its side could cover still less. To get the projected area we need the whole *contour*, the closed line around the grain in the image, together with the scale bar. The [area inside the contour](../measurements/microscopy-morphology-and-particle-images.md#theory-10.11.2-p3) can then be reported as the diameter of a disk with the same area. The catalog lists no such area, and we do not estimate one for L2036B1.

### Is one entry one arrival?

<a id="theory-22.1.1-p5"></a>
Not always. Large clusters can break apart on the plate, and their pieces can be cataloged as separate “sibling” entries. A cluster number means that the entry represents a much larger parent still on the plate [[1]](#catalog "CDPET (1997) · PDF p. 5 · Meaning of cluster numbers and sibling grains in the COMMENTS field."). L2036B1 and L2036B2 both carry cluster 7. Counting them as two arrivals would count one event twice, and 10 × 3 µm describes a piece, not the particle that landed.

<a id="theory-22.1.1-p6"></a>
Even after grouping siblings, we need to know which plate the grains came from and how long it was exposed. Plate L2036 had an area of 300 cm² and spent 26 hours open to the stratosphere [[1]](#catalog "CDPET (1997) · PDF p. 2 · Area of each collector and accumulated exposure of L2036."). Area times time says how much opportunity there was to catch dust. It does not say what fraction of the dust was caught, or what fraction of the catch was picked and cataloged. The volume lists 468 particles from two plates together, so that total cannot be assigned to L2036. We therefore calculate no rate of arrival from this record.

### Two grains we can know completely

<a id="theory-22.1.1-p7"></a>
**The model grains and counts are invented.** They describe no particular catalog entry. We choose simple shapes so that we know the answers the image hides.

<a id="theory-22.1.1-p8"></a>
Both grains show a circular contour of diameter $D=10$ µm, measured in the plane of the image. The area inside it is the projected area $A=\pi D^2/4=78.5$ µm², where $\pi$ is the circle constant. For a circle, one width does fix the area, because we have been told the shape. For a [sphere of known diameter](../properties/modes-moments.md#theory-3.2.1-p2) we also know the volume. Which part of that argument fails for the flattened grain?

<a id="theory-22.1.1-p9"></a>
Now give the grains a third dimension. Let $H$ be the full depth along the line of sight, through the thickest point. Grain 1 is a sphere with $H=10$ µm. Grain 2 is an oblate spheroid, a sphere scaled to half its depth, so $H=5$ µm. Each has a smooth outer surface, its *envelope*, which encloses the solid and any pores. Let $V$ be the volume inside the envelope. A flat slab with this outline would fill a volume $AH$, but our grains thin toward the rim. We therefore need the mean depth $L$, averaged over the projected area. Viewed along the symmetry axis of each spheroid, that mean is two thirds of the full depth.

<a id="theory-22.1.1-eq1"></a>
[Equation 22.1.1.1](#theory-22.1.1-eq1)

$$
V=AL,\qquad L=\frac{2H}{3}.
$$

<details class="theory-proof">
<summary>Show full derivation · Mean depth of a round grain seen from above</summary>

<a id="theory-22.1.1-p10"></a>
**Slice the grain.** Let $z$ be the height above the middle plane, measured along the line of sight, so it runs from $-H/2$ to $H/2$. The envelope is a sphere stretched or squeezed along that line. At height $z$ the cross-section is a disk, and its radius is $(D/2)\sqrt{1-(2z/H)^2}$. Its area is therefore $A\,[1-(2z/H)^2]$.

<a id="theory-22.1.1-p11"></a>
**Add the slices.** Integrate the area over the depth.

<a id="theory-22.1.1-eq2" tabindex="-1"></a>
[Equation 22.1.1.2](#theory-22.1.1-eq2) · Volume from a stack of disks

$$
\begin{aligned}
V&=\int_{-H/2}^{H/2}A\left[1-\left(\frac{2z}{H}\right)^2\right]dz\\
&=A\left(H-\frac{H}{3}\right)=\frac{2}{3}AH.
\end{aligned}
$$

<a id="theory-22.1.1-p12"></a>
**Check it.** Divide by $A$ to get $L=2H/3$. With $A=\pi D^2/4$ the volume is $\pi D^2H/6$, and setting $H=D$ returns the volume of a sphere, $\pi D^3/6$.

<a id="theory-22.1.1-p13"></a>
**Where it stops.** The factor 2/3 belongs to this shape, viewed along its axis. A flat slab has $L=H$. The relation $V=AL$ holds for any envelope that each line of sight enters and leaves once, because it defines the mean depth.

</details>

<a id="theory-22.1.1-p14"></a>
Grain 1 has a mean depth of 6.67 µm and an envelope volume of 523.6 µm³. Grain 2 has 3.33 µm and 261.8 µm³. Using the full depth in place of the mean would overstate both volumes by half. The outlines are identical, and the volumes already differ by a factor of two. How much of each volume is solid?

<a id="theory-22.1.2"></a>
## 22.1.2 Material density and collection bias

### What fills the envelope?

<a id="theory-22.1.2-p1"></a>
The *void fraction* $\phi$ tells us how much of the envelope volume is empty. Grain 1 is compact ($\phi=0$), while grain 2 is porous ($\phi=0.8$). Both consist of the same material, whose solid density $\rho$ excludes the pores. We choose $\rho=3000$ kg m⁻³, or 3 pg µm⁻³. One picogram (pg) is 10⁻¹⁵ kg. For the same envelope, the [filling factor in collision experiments](../disks/collision-outcomes.md#theory-23.2.1-p4) counts the solid fraction instead.

<a id="theory-22.1.2-p2"></a>
Only the fraction $1-\phi$ of the envelope contains solid. Neglect the mass of any gas in the pores. The mass $m$ of one grain is then

<a id="theory-22.1.2-eq1"></a>
[Equation 22.1.2.1](#theory-22.1.2-eq1)

$$
m=\rho\,(1-\phi)\,A\,L.
$$

<a id="theory-22.1.2-p3"></a>
Use one envelope for both $L$ and $\phi$, or some pores will be counted twice or missed. A contour and a scale supply $A$. The other three factors have to come from somewhere else. A spectrum that identifies the material could narrow $\rho$, but it would not reveal $\phi$. The table changes depth and void fraction one at a time, then together.

| Depth $H$ (µm) | Void fraction $\phi$ | Mass (pg) | Mass relative to grain 1 |
| ---: | ---: | ---: | ---: |
| 10 (grain 1) | 0 | 1570.8 | 1 |
| 10 | 0.8 | 314.2 | 1/5 |
| 5 | 0 | 785.4 | 1/2 |
| 5 (grain 2) | 0.8 | 157.1 | 1/10 |

<a id="theory-22.1.2-p4"></a>
All four grains show the same outline. Halving the depth halves the mass. Emptying 80% of the envelope leaves one fifth. Together they make the tenfold difference we began with. Ten is our choice and not a limit, since the image rules out neither a thinner grain nor a deeper one.

<a id="theory-22.1.2-fig1"></a>
![Line plot of particle mass in picograms against void volume fraction from 0 to 100 percent, for invented grains with the same 10 µm outline and a solid density of 3000 kg per cubic meter. Two straight lines fall to zero at 100 percent void. The solid line, for grains 10 µm deep, starts at 1571 pg, marked by a circle for the compact, thick grain. The dashed line, for grains 5 µm deep, starts at 785 pg and passes through 157 pg at 80 percent void, marked by a square for the porous, thin grain. A dotted guide joins two open circles at 785 pg.](../../images/cosmic-dust/plot.svg)

**Figure 22.1.2.1.** Mass of two model spheroids with the same 10 µm circular outline, calculated from [Equation 22.1.2.1](#theory-22.1.2-eq1) with $\rho=3000$ kg m⁻³. The horizontal axis shows void fraction as a percentage, so 80% means $\phi=0.8$. The filled circle marks grain 1 and the square marks grain 2. The open circles mark two grains of equal mass, 785 pg. Move up or down at a fixed void fraction to change the depth. Follow a line to change the void fraction. At 100% void the model reaches zero mass because no solid remains.

<a id="theory-22.1.2-p5"></a>
Follow the dotted line between the open circles. At 785 pg, a grain 5 µm deep with no voids weighs the same as one 10 µm deep that is half empty. So even a direct weighing, added to the image, would leave depth and porosity tangled. It would fix only the product $\rho(1-\phi)L$. For these spheroids, a side view gives the full depth and the shape tells us how to convert it to mean depth. With the mass, area and solid density known, we could then recover the void fraction.

### How can different mixtures give the same expected counts?

<a id="theory-22.1.2-p6"></a>
Suppose we solved that problem and knew the mass of every cataloged grain. Would we know the dust that arrived? In our model, an arrival means a grain makes contact with the plate. The air may carry some types past the plate more readily than others. Our count starts after that selection. For a grain to enter the catalog after contact, it must stick, survive, be picked and be recorded. If one kind of grain passes these steps more often than another, the catalog is tilted toward it.

<a id="theory-22.1.2-p7"></a>
Sometimes the search removes the very material we hope to find. Meteorites, a different source of grains, give a real example. Some grains inside them are *presolar*, older than the Solar System. A 2003 review points out that the procedures used to search for them began with chemical treatments designed to dissolve the surrounding silicate. It was no surprise, then, that silicates were missing from its list of presolar grains [[2]](#draine "Draine (2003) · §4 and Table 3, arXiv p. 19 · Search procedures begin by dissolving the silicate matrix, so silicates are absent from the table."). Yet the same review describes glassy silicate grains, collected from Earth’s atmosphere, that appear to be presolar [[2]](#draine "Draine (2003) · §4, arXiv p. 20 · Glass with embedded metals and sulfides, collected as interplanetary dust, appears to be presolar."). Those atmospheric grains came from a different sample. They cannot tell us what was in the meteorites. A search that dissolves silicates cannot establish their original absence.

<a id="theory-22.1.2-p8"></a>
Now test this with counts. Let $i$ label the structural class, 1 for compact and 2 for porous. These classes describe the model grains. The catalog’s type C gives neither label. Suppose $N_i$ grains of class $i$ reach the plate. Let $p_i$ be the *inclusion probability*, the chance that one arriving grain of that class ends up in the catalog. It combines the steps after contact, much as [inlet, line and detector efficiencies](../measurements/inlet-sampling.md#theory-10.1.1-p3) multiply. The *expected* number of entries $E_i$ is the average over many repeats of the same collection:

<a id="theory-22.1.2-eq2"></a>
[Equation 22.1.2.2](#theory-22.1.2-eq2)

$$
E_i=N_i\,p_i.
$$

<a id="theory-22.1.2-p9"></a>
Assume the grains stay intact and each arrival makes at most one entry. No contaminants enter the count. We measure each grain’s structural class independently. Cases X and Y on the map both start with 200 grains at the plate.

| | Compact | Porous | Compact share |
| --- | ---: | ---: | ---: |
| **Case X:** arrivals | 100 | 100 | 50% |
| Inclusion probability | 0.8 | 0.2 | |
| Expected entries | 80 | 20 | 80% |
| **Case Y:** arrivals | 160 | 40 | 80% |
| Inclusion probability | 0.5 | 0.5 | |
| Expected entries | 80 | 20 | 80% |

<a id="theory-22.1.2-p10"></a>
The expected counts match exactly. The variation across repeated collections can still differ. In X, half the arriving grains were porous and the selection hid most of them. In Y, one in five was porous and the selection left the mixture alone. Both collections received 200 grains and expect 100 entries, so knowing those totals would not separate them. Any one real catalog would scatter around the expected counts, perhaps 77 and 23. With independent inclusion decisions and stable inclusion probabilities, a larger sample reduces the relative scatter. The selection bias remains. A camera can miss particles too. Try changing the [brightness of a pebble near Bennu](../airless/lunar-ejecta-and-asteroid-particles.md#theory-24.5.1-p18) while keeping its diameter fixed.

<a id="theory-22.1.2-p11"></a>
To recover the arriving mixture from the expected counts, we need the ratio $p_1/p_2$ of the two inclusion probabilities. Both must be positive, and the expected total must be greater than zero. In X, compact grains outnumber porous ones by 4 to 1 among the expected entries. They are also four times as likely to enter. Divide one 4 by the other and the arrivals were 1 to 1. In Y the chances are equal, so the arrivals were 4 to 1, like the entries.

<a id="theory-22.1.2-p23"></a>
Why does the ratio suffice? Keep the expected counts at 80 and 20 but halve both chances in X to 0.4 and 0.1. Now we need 200 arrivals of each type. The mixture stays half compact, but the total doubles. Recovering that total requires the absolute probabilities. If porous grains have zero chance of entry, catalog counts alone cannot tell us how many reached the plate. An independent total could still help. Suppose the compact chance is 0.8 and the porous chance is zero. If we know 200 grains arrived and the expected 80 compact entries represent 100 compact arrivals, the other 100 must have been porous.

<a id="theory-22.1.2-p24"></a>
In a real collection we have observed counts. Provided there are entries, correcting those counts gives an estimate. In X, a porous grain has one quarter the chance of entry of a compact grain. We therefore give each porous entry four times the weight of a compact entry. With 77 compact and 23 porous entries, the estimated compact fraction is $77/(77+4\times23)$, about 46%. The difference from the true 50% in X comes from chance variation in the counts. The expected 80 and 20 would give exactly 50%.

<a id="theory-22.1.2-p25"></a>
Contamination has a different effect. Start with 80 compact and 20 porous entries. Add 20 contaminants that we mistake for compact grains. Applying the same weights now gives $100/(100+4\times20)$, or 55.6% compact. Even the right weights cannot remove these extra entries.

<a id="theory-22.1.2-p26"></a>
The probabilities in all these examples are our own choices. The catalog pages give no such calibration for L2036. For a clean sample with positive inclusion probabilities, divide each class count by its inclusion probability, then divide the corrected compact count by the corrected total. Expand the [derivation of the compact share](#theory-22.1.2-eq3) to see why only the probability ratio enters.

<details class="theory-proof">
<summary>Show full derivation · From expected entries back to the arriving mixture</summary>

<a id="theory-22.1.2-p12"></a>
**Undo each selection.** If $p_i$ is greater than zero, [Equation 22.1.2.2](#theory-22.1.2-eq2) gives $N_i=E_i/p_i$ for each class.

<a id="theory-22.1.2-p13"></a>
**Form the shares.** Let $f$ be the compact share of the arrivals, $N_1/(N_1+N_2)$. Let $g$ be the compact share of the expected entries, $E_1/(E_1+E_2)$. Substitute for each $N_i$, then divide top and bottom by $E_1+E_2$ and multiply both by $p_1$.

<a id="theory-22.1.2-eq3" tabindex="-1"></a>
[Equation 22.1.2.3](#theory-22.1.2-eq3) · Arriving share from the expected share

$$
\begin{aligned}
f&=\frac{E_1/p_1}{E_1/p_1+E_2/p_2}\\
&=\frac{g}{g+(1-g)\,p_1/p_2}.
\end{aligned}
$$

<a id="theory-22.1.2-p14"></a>
**Check both collections.** Each has $g=0.8$. In X, $p_1/p_2=4$ and $f=0.8/(0.8+0.8)=0.5$. In Y the ratio is 1 and $f=0.8$. Equal probabilities leave the shares unchanged.

<a id="theory-22.1.2-p15"></a>
**Where it stops.** If $p_2=0$, no porous grain can enter and $E_2=0$ whatever arrived. The division fails, and the catalog counts alone cannot recover $N_2$. With real counts in place of $E_i$, the same formula gives an estimate, which carries the scatter of the counts and the uncertainty in the ratio.

</details>

### Run it

<a id="theory-22.1.2-p16"></a>
The program follows the two halves of the map. It first finds the masses of grains 1 and 2 in SI units and prints them in picograms. It then applies the inclusion probabilities of case X, and finally divides by them to recover the arrivals. The results in the second half are expected numbers, not a simulated catalog, so they come out the same every time.

```python
"""Synthetic example: one projected size, two depths, two porosities."""

import numpy as np

projected_diameter = 10e-6  # m, circular outline seen by the microscope
solid_density = 3000.0  # kg/m³ of solid, excluding voids
particle_depth = np.array([10e-6, 5e-6])  # m, compact thick and porous thin
void_fraction = np.array([0.0, 0.8])  # void volume / envelope volume

projected_area = np.pi * projected_diameter**2 / 4
mean_depth = 2 * particle_depth / 3
envelope_volume = projected_area * mean_depth
particle_mass = (1 - void_fraction) * solid_density * envelope_volume
print("Mass per particle (pg):", np.round(particle_mass * 1e15, 1))
print("Mass ratio:", round(particle_mass[0] / particle_mass[1], 1))

# Both arrays list compact grains first, then porous grains.
incoming_number = np.array([100.0, 100.0])
inclusion_probability = np.array([0.8, 0.2])  # hypothetical
expected_number = incoming_number * inclusion_probability
expected_share = expected_number / expected_number.sum()
print("Expected number included:", expected_number)
print("Share of expected number:", expected_share)

# Dividing by a known inclusion probability recovers the incoming numbers.
print("Corrected number:", expected_number / inclusion_probability)
```

```text
Mass per particle (pg): [1570.8  157.1]
Mass ratio: 10.0
Expected number included: [80. 20.]
Share of expected number: [0.8 0.2]
Corrected number: [100. 100.]
```

<a id="theory-22.1.2-p17"></a>
For case Y, replace the two input lines with `incoming_number = np.array([160.0, 40.0])` and `inclusion_probability = np.array([0.5, 0.5])`. Rerun the block. The expected counts are still 80 and 20, but the last line recovers 160 and 40. Now make a deliberate mistake. Leave Y’s inputs in place and run `print(expected_number / np.array([0.8, 0.2]))` to apply X’s correction. The answer is 100 and 100. Even checking the total of 200 would miss this error.

### Try a changed case

<a id="theory-22.1.2-p18"></a>
Decide on each answer before reading ours.

1. Keep grain 2’s spheroidal envelope, viewing direction and solid density, but make half its volume empty. What is its mass? What if it were a flat cylinder with the same circular face, depth and void fraction?
2. Case X runs twice as long under the same conditions, so 200 grains of each type arrive. What happens to the expected porous share?
3. A catalog holds 80 compact grains and no porous ones. Were porous grains absent from the arrivals at the plate?
4. Suppose every compact grain in case X is a copy of grain 1 and every porous grain a copy of grain 2. What share of the *mass* is porous, among the arrivals and among the expected entries?

<a id="theory-22.1.2-p19"></a>
*Answers.*

1. 392.7 pg, a quarter of grain 1. The spheroid has half the depth and half the solid fraction of grain 1. The cylinder fills the whole depth across the disk, so its mean depth is 5 µm instead of 3.33 µm. Its mass is 589.0 pg.
2. It stays at 20%, the complement of the 80% compact share in the table. The expected entries become 160 and 40. More exposure brings more grains through the same selection.
3. We cannot tell. They may have been absent, or rare enough to miss, or unable to enter at all.
4. A compact grain weighs ten times as much, so the porous share of the arriving mass is $1/(10+1)=9.1\%$. Among the expected entries the masses are as $80\times10$ to $20\times1$, and the share is $20/820=2.4\%$. A share by number and a share by mass answer different questions.

### What the record could and could not tell us

<a id="theory-22.1.2-p20"></a>
The two grains we began with matched because an outline drops depth and porosity. The two collections had the same expected counts because the selection in X offset the difference in the arriving mixtures. Knowing the projected area and the mean counts more precisely would still leave both gaps.

<a id="theory-22.1.2-p27"></a>
Return to cluster 7. L2036B1 and L2036B2 together represent one parent grain. For a parent count we would group those entries and count that parent once. The relevant inclusion probability is now the chance that **at least one** piece of the parent is recorded. When a parent breaks up, each piece can give it another chance to appear. Grouping the siblings prevents double counting, but the chance of recording one particular piece need not equal the chance of finding any of them. Even with that calibration, we would need an independent measurement of the parent’s structure before assigning it to either class. The 468 entries pooled across two plates cannot give a count for L2036 alone.

| To infer | The record gives | Still needed |
| --- | --- | --- |
| Mass of one grain | Projected area, once the contour is traced to scale | Mean depth, solid density and void fraction, or a direct weighing |
| Mixture of arriving grains | One count per represented parent on the chosen plate | Independent parent classes, a contamination check, a nonempty sample and the ratio of positive parent inclusion probabilities |
| Number reaching the plate per unit area and time | One count per represented parent for the same plate and exposure, plate area and exposure time | Independent parent classes, a contamination check and each class’s positive probability of representation |
| Concentration in air | A sample selected by the plate and the catalog | Sampled air volume, chance of reaching the plate and chance of inclusion after contact |

> A matching outline does not mean a matching mass, and matching counts do not mean a matching population. State the missing depth, solid density and porosity before giving a mass. For a clean sample of classified parents, use the ratio of positive inclusion probabilities to estimate the mixture from observed counts. To estimate the total, use both probabilities.

### What sunlight would notice

<a id="theory-22.1.2-p21"></a>
For one question the outline is the right place to start. Light meets a grain across its projected area, while the grain’s response to a push depends on its mass. Divide the area by the mass from [Equation 22.1.2.1](#theory-22.1.2-eq1), and $A$ cancels from the right-hand side:

<a id="theory-22.1.2-eq4"></a>
[Equation 22.1.2.4](#theory-22.1.2-eq4)

$$
\frac{A}{m}=\frac{1}{\rho\,(1-\phi)\,L}.
$$

<a id="theory-22.1.2-p22"></a>
Grain 1 has 50 m² of projected area per kilogram. Grain 2 has 500. In the same beam of sunlight, with the same outline facing the Sun, would the porous grain experience ten times the acceleration from radiation pressure? That prediction requires both grains to take up momentum from the beam equally well. The outline alone cannot settle the question. Follow the [momentum that leaves with the scattered light](radiation-forces.md#theory-22.2.1-p2) to find out why.

[Part VII opening and symbols](../parts/part-v/index.md) · [Index for this part](../parts/part-v/subject-index.md)

## Sources

<a id="catalog"></a>
[1] Cosmic Dust Preliminary Examination Team (1997). *Cosmic Dust Catalog, Volume 15: Particles from Collectors L2036 and L2021*. NASA Johnson Space Center, JSC 27897, NASA/CR-97-112971. [NTRS 19980004630](https://ntrs.nasa.gov/citations/19980004630). PDF pages refer to the NTRS file. PDF p. 2, collectors, exposure and retrieval. PDF p. 3, definition of size. PDF pp. 4–5, types, clusters and sibling grains. PDF p. 10, table. Printed p. 64, PDF p. 17, particle L2036B1. The rectangle and ellipse are our own comparison. Return to [the plates](#theory-22.1-p1), [the entry](#theory-22.1.1-p1), [its type](#theory-22.1.1-p2), [the two spans](#theory-22.1.1-p3), [clusters](#theory-22.1.1-p5) or [exposure](#theory-22.1.1-p6).

<a id="draine"></a>
[2] B. T. Draine (2003). Interstellar dust grains. *Annual Review of Astronomy and Astrophysics* 41, 241–289. [doi:10.1146/annurev.astro.41.011802.094840](https://doi.org/10.1146/annurev.astro.41.011802.094840). Page numbers refer to the author’s manuscript, [arXiv:astro-ph/0304489](https://arxiv.org/abs/astro-ph/0304489). §4 and Table 3, pp. 18–20. The review reports what was known in 2003. Return to [the missing silicates](#theory-22.1.2-p7).

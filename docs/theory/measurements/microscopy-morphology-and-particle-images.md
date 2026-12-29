---
theorySection: true
theorySymbols:
  N: local-particle-count@theory-10.11.1-p2
  E: local-collection-efficiency@theory-10.11.1-p2
  D: diameter@theory-10.11.1-p2
  p: local-pixel-size@theory-10.11.1-p6
  k: local-reference-span@theory-10.11.1-p6
  m: local-pixel-count@theory-10.11.1-p6
  A: local-projected-area@theory-10.11.1-p6
  δ: local-optical-resolution@theory-10.11.1-p8
  λ: local-wavelength@theory-10.11.1-p8
  π: local-circle-constant@theory-10.11.2-p3
  V: local-material-volume@theory-10.11.2-p4
  F: local-caliper-width@theory-10.11.2-p7
  φ: local-caliper-direction@theory-10.11.2-p7
  s: local-position-along-caliper@theory-10.11.2-p7
  i: local-bead-index@theory-10.11.2-p7
description: See how two lobes in a particle image can hide a third bead, then trace what collection, pixels, thresholds and viewing direction do to a measured size.
---

# 10.11 Microscopy, morphology and particle images

<a id="theory-10.11"></a>
<a id="theory-10.11-fig1"></a>
![Three equal touching beads form an upright L, a rust bead with a teal bead above it and another to its right. Straight bands carry their outlines down to a pale image plane. Only two dark touching disks appear there, so one bead is hidden.](../../images/microscopy/toc.svg)

<a id="theory-10.11-p1"></a>
Two round lobes appear in a particle image. How many beads made them? There could be three. Stack one 100 nm bead on another, place a third beside the lower one and look straight down. The top bead hides the one beneath it. Look perpendicular to the plane of the three centers and its outline covers 50% more area, although no material was added. An image records an outline from one direction, after the particle has landed and someone has decided where its edge lies. What can we safely infer from that outline?

## Knowledge graph

<a id="theory-10.11-fig2"></a>
<img src="../../images/microscopy/graph.svg" width="460" alt="Three touching 100 nm beads sit at the top, in the air. On the film, a view from above shows two disks and a view from the side shows three. These give area diameters of 141 and 173 nm at the center for the same beads. A separate example shows which salt particles a grid collects. In one filter example about one in six 50 nm particles stay and two in six 100 nm particles stay. The film also crowds particles together, and an edge rule can split two neighbors into two objects or join them as one. A separate path from the beads leads through drag to a mobility size. A dashed arrow shows that mobility checks the image size without using the film or the edge rule." />

<a id="theory-10.11-p2"></a>
Start with the two circles in the center. Each has the same area as the dark shape behind it. Trace the thick arrow back to the two views. One diameter is 141 nm and the other is 173 nm because the top view hides a bead that the side view reveals. Follow the arrows back to the collector. It determines which particles reach the image and how close together they land. A loose edge rule can join neighbors in the *mask*, the set of pixels we count as particle. The dashed arrow brings in a separate measurement. The [mobility diameter](mobility-scans.md#theory-10.7.1-p3) is the diameter of a sphere that drifts at the same speed in the same electric field and gas for the same charge. It gives us a check on the image size that does not depend on the collector or the mask.

<a id="theory-10.11.1"></a>
## 10.11.1 Collection and image scale

<a id="theory-10.11.1-p1"></a>
[Section 10.10](optical-counters-and-spectrometers.md#theory-10.10.2-p18) ended by asking what one view can reveal about shape. For the electron micrographs here, the particles must hold still. We collect them on a thin film or grid. Which of the particles in the air will we find there?

<a id="theory-10.11.1-p2"></a>
Consider one incoming size class of diameter $D$, in nanometers. In the experiment below, an electrical classifier selects particles by mobility. Here $N$ means a particle count over a fixed time. To turn it into a concentration we would need the sampled volume. Let $N_{\text{in}}$ be the number that would pass through the empty holder and $N_{\text{grid}}$ the number that stay on the grid. The fraction that stays is the **collection efficiency** $E$, which depends on size. Compare the [size cut of an impactor](impactors-cyclones-and-electrical-collection-stages.md#theory-10.9.1-p1). Here the question is which particles stay on a grid.

<a id="theory-10.11.1-eq1"></a>
[Equation 10.11.1.1](#theory-10.11.1-eq1) · Particles left on the grid

$$
N_{\text{grid}}(D)=E(D)\,N_{\text{in}}(D).
$$

<a id="theory-10.11.1-p3"></a>
R’Mili and coauthors drew size-selected sodium chloride particles through a porous microscope grid at 0.3 L min⁻¹. They compared downstream counts with the grid in place and with the holder empty before and after each run. On the Quantifoil 1.2/1.3 grid, the average overall collection efficiency was 17% at 50 nm and 34% at 100 nm [[1]](#rmili "R’Mili et al. (2013) · §2, §4 and Table 2, p. 770 · Sodium chloride on a Quantifoil 1.2/1.3 grid, overall efficiency, means of at least three runs."). Suppose 1000 particles of each size arrive in separate runs and all the extra losses with the grid installed are intact particles deposited on it. We expect about 170 small ones and 340 large ones on the grid. Even a complete count would favor the larger size by a factor of two on average.

<a id="theory-10.11.1-p4"></a>
To estimate how many particles would have passed through the empty holder, divide the full count at each size by its nonzero efficiency. Use the same sampler, grid, flow and particle type as in the calibration. Separate runs preserve the incoming size label even if the outline changes. Suppose we count only a representative half of each grid. The expected counts fall to 85 and 170. Dividing by efficiency gives 500 of each. The ratio survives, but we still need to double both estimates for full coverage and account for any particles we missed. To infer arrivals upstream we would also need to know the holder losses.

### Did the particle survive the landing?

<a id="theory-10.11.1-p5"></a>
Not always. NASA’s cosmic dust catalog reports large cluster particles that broke apart on the collector plate. Pieces of one parent appear in the catalog as separate “sibling” grains [[2]](#dustcat "Cosmic Dust Preliminary Examination Team (1997) · §4, Comments, PDF p. 5 · Large cluster particles broken apart on the collector plate, with portions listed as sibling grains."). One arrival can therefore become several entries. The catalog keeps the relationship in its comments, but a table of sizes alone would lose it. The catalog does not say how often breakup occurred, so it cannot supply a correction for other samples.

### How large is one pixel?

<a id="theory-10.11.1-p6"></a>
Now suppose the particle landed intact. The image is a grid of square pixels, and we need the width $p$ of the sample that each one covers. Photograph an object of known diameter $D_{\text{ref}}$ at the same settings and count the pixels $k_{\text{ref}}$ across it. For any outline that covers $m$ pixels, we can measure the **mask area** $A$. We use it to estimate the projected area, the area of a shadow cast by parallel rays. The two agree only to the extent that the chosen edge traces that shadow. An electron microscope records contrast from interactions with electrons, so a faint region can be missing from the mask.

<a id="theory-10.11.1-eq2"></a>
[Equation 10.11.1.2](#theory-10.11.1-eq2) · Pixel scale and mask area

$$
p=\frac{D_{\text{ref}}}{k_{\text{ref}}},\qquad A=m\,p^2.
$$

<a id="theory-10.11.1-p7"></a>
A 200 nm sphere that spans 100 pixels gives $p=2$ nm. Each pixel then covers 4 nm². Because the scale is squared, a 1% error in $p$ becomes about 2% in area. Hamacher-Barth and coauthors used 2 nm pixels in a scanning electron microscope (SEM). They deposited latex spheres from liquid, bypassing airborne collection. After excluding sizes outside the limits marked in their Figure 6, the researchers found that the mean diameters inferred from image area were 199.7 nm for a certified mean of 200 nm and 22.5 nm for 21 nm, about 7% high in the smaller case [[3]](#hamacher "Hamacher-Barth et al. (2013) · §§4.1 and 4.3, Fig. 6, pp. 3464–3465 and Table 1, p. 3466 · Pixel size, certified and measured mean diameters. We calculated the 7% difference."). Reference spheres near the size of interest test both the scale and how accurately we locate the edge.

### Do smaller pixels show smaller details?

<a id="theory-10.11.1-p8"></a>
Only if the microscope can resolve them. For a light microscope limited by diffraction, the smallest resolved detail $\delta$ is set approximately by the wavelength $\lambda$ and the numerical aperture NA. A larger NA means that the lens accepts light over a wider cone [[4]](#lunar "Abel et al. (2023) · Appendix B.4, Eqs. B.5 and B.6, p. 74 · Approximate diffraction-limited resolution and numerical aperture in air.").

<a id="theory-10.11.1-eq3"></a>
[Equation 10.11.1.3](#theory-10.11.1-eq3) · Approximate optical resolution

$$
\delta\approx\frac{\lambda}{2\,\text{NA}}.
$$

<a id="theory-10.11.1-p9"></a>
With green light of 550 nm and an NA of 0.9, $\delta$ is about 306 nm. Our 100 nm beads would blur together even if each pixel covered just 2 nm. At least two pixels should span the smallest resolved detail. Adding more beyond that does not sharpen the optics [[4]](#lunar "Abel et al. (2023) · Appendix B.4, p. 74 · Two samples across the smallest detail, and no gain in effective resolution from oversampling."). The optical limit above does not apply to SEM. Even when the electron beam can resolve a bead, weak contrast at its edge can change which pixels we keep. The 21 nm reference result tests the combined procedure and cannot by itself isolate the cause of the bias. With the scale checked and the beads resolved, two questions remain. Where is the edge, and which side of the particle do we see?

<a id="theory-10.11.2"></a>
## 10.11.2 Segmentation, orientation and projected area

<a id="theory-10.11.2-p1"></a>
A micrograph contains shades of gray. *Segmentation* decides which pixels belong to the particle. For bright particles on a dark background, a simple rule keeps every pixel brighter than a chosen **threshold**. The kept pixels form a *mask*, and their number is the $m$ in [Equation 10.11.1.2](#theory-10.11.1-eq2).

<a id="theory-10.11.2-p2"></a>
The choice of threshold matters. If it moves the edge of a 100 nm disk inward by one 2 nm pixel all around, the diameter falls to 96 nm and the area by 8%. In the SEM study, the authors set the threshold 40% of the way from maximum background brightness to peak particle brightness. They describe the choice as subjective and made it after comparing settings from 5% to 50% [[3]](#hamacher "Hamacher-Barth et al. (2013) · §2.3.1, p. 3461 · Threshold at 40% of the intensity difference, chosen by manual comparison of 5% to 50%."). A calibrated pixel cannot settle this choice, because it fixes the ruler and not the edge.

<a id="theory-10.11.2-p3"></a>
Once the mask is drawn, its area is often reported as the diameter of a disk with the same area. This is the **projected-area diameter** $D_A$ [[3]](#hamacher "Hamacher-Barth et al. (2013) · Eq. 1, p. 3461 · Diameter of a circle with the projected area of the particle."). The paper calls this $D_{\text{pa}}$. Here $\pi$ is the circle constant.

<a id="theory-10.11.2-eq1"></a>
[Equation 10.11.2.1](#theory-10.11.2-eq1) · Diameter of a disk with the same area

$$
D_A=2\sqrt{\frac{A}{\pi}}.
$$

### Can two lobes contain three beads?

<a id="theory-10.11.2-p4"></a>
Return to the opening particle. For the geometry below, imagine a sharp shadow cast by parallel rays. We now use $A$ for its ideal projected area. Any overlap counts only once, however many beads lie along the same ray. The particle has three equal, opaque beads of diameter $D_{\text{b}}=100$ nm that touch at points. Its material volume $V$ is the sum of three spheres. A single sphere with that volume has diameter $D_V$.

<a id="theory-10.11.2-eq2"></a>
[Equation 10.11.2.2](#theory-10.11.2-eq2) · Volume that every view shares

$$
V=3\,\frac{\pi D_{\text{b}}^3}{6},\qquad D_V=3^{1/3}D_{\text{b}}.
$$

<a id="theory-10.11.2-p5"></a>
For our beads, $D_V$ is 144 nm in every row of the figure. In the first row, we look down the stack from above. This end-on view shows two disks. In the second, we look from the side, perpendicular to the plane of the L. All three appear in this side-on view. Only its *pose* has changed. In the third, we return to the first view and swing the top bead down beside the one below it, on the side opposite the third, until all three form a row. The bend opens from 90° to 180°, bringing all three centers to the same height above the film. This simple model shows what flattening could do. It does not predict how a particle responds to impact.

<a id="theory-10.11.2-fig1"></a>
<img src="../../images/microscopy/projection.svg" width="360" alt="Three outlines at one scale, made from three touching beads of diameter 100 nm. The L seen end-on shows two disks with an area of 15,708 square nanometers and a longest width of 200 nm. The third bead is hidden. The same L seen side-on shows three disks with an area of 23,562 square nanometers and a longest width of 241.4 nm, measured diagonally. The hinged row also shows three disks and the same 23,562 square nanometers, but its longest width is 300 nm." />

**Figure 10.11.2.1.** The area diameter (“Area dia.”) describes the whole outline. Equal area does not mean equal shape. All three views represent the same material volume. Turning the L raises the area from 15,708 to 23,562 nm². Hinging it into a row gives the same larger area. The longest width separates the last two, at 241 and 300 nm. This is ideal geometry with sharp edges.

<a id="theory-10.11.2-p6"></a>
Area rises by half whether we turn the particle or reshape it. It therefore cannot tell us which happened. The outlines differ in length, so measure that next.

<a id="theory-10.11.2-p7"></a>
Close a pair of parallel jaws on the outline, as with a caliper. Let $\varphi$ be the direction in the image along which the jaws close, and let $s_i(\varphi)$ be the position of the center of bead $i$ along that direction. For these equal circular disks, the **caliper width** $F$ is the spread of the centers plus half a bead at each end.

<a id="theory-10.11.2-eq3"></a>
[Equation 10.11.2.3](#theory-10.11.2-eq3) · Width between parallel jaws

$$
F(\varphi)=D_{\text{b}}+\max_i s_i(\varphi)-\min_i s_i(\varphi).
$$

<a id="theory-10.11.2-p8"></a>
Turn the jaws through every direction in the image and keep the longest and shortest widths. We define the *aspect ratio* as longest divided by shortest. Other definitions exist, such as the sides of a box or the axes of a fitted ellipse, and they can give different numbers for the same outline. The last column tests a tempting shortcut. If we mistake the area diameter for a sphere’s volume-equivalent diameter, our estimate of material volume is off by a factor of $(D_A/D_V)^3$, because [sphere volume scales with diameter cubed](../properties/modes-moments.md#theory-3.2.1-p4). For a different consequence of that choice, compare [scattering by spheres matched to different particle properties](../optics/sphere-limits.md#theory-8.2.5-p1).

| Outline | $D_A$ (nm) | Longest (nm) | Shortest (nm) | Aspect ratio | Volume of a sphere of diameter $D_A$ ÷ true volume |
| --- | ---: | ---: | ---: | ---: | ---: |
| L, end-on | 141 | 200 | 100 | 2.00 | 0.94 |
| Same L, side-on | 173 | 241 | 171 | 1.41 | 1.73 |
| Hinged row | 173 | 300 | 100 | 3.00 | 1.73 |

<details class="theory-proof">
<summary>Show full derivation · Areas, widths and the longest possible L</summary>

<a id="theory-10.11.2-p9"></a>
**Area.** Each bead projects to a disk of area $\pi D_{\text{b}}^2/4$. Count a region covered twice only once. End-on, two of the three disks coincide, so subtract one full disk. Disks that touch at a point share no area. Side-on and in the row, nothing is subtracted.

<a id="theory-10.11.2-eq4" tabindex="-1"></a>
[Equation 10.11.2.4](#theory-10.11.2-eq4) · Area covered by the disks

$$
\begin{aligned}
A_{\text{end}}&=3\,\frac{\pi D_{\text{b}}^2}{4}-\frac{\pi D_{\text{b}}^2}{4}=\frac{\pi D_{\text{b}}^2}{2},\\
A_{\text{side}}&=A_{\text{row}}=\frac{3\pi D_{\text{b}}^2}{4}.
\end{aligned}
$$

<a id="theory-10.11.2-p10"></a>
The ratio is 3/2. Substitution into [Equation 10.11.2.1](#theory-10.11.2-eq1) gives $D_A=\sqrt2\,D_{\text{b}}$ and $\sqrt3\,D_{\text{b}}$. Cube $D_A/D_V$ to obtain the volume ratios $2\sqrt2/3=0.94$ and $\sqrt3=1.73$.

<a id="theory-10.11.2-p11"></a>
**Widths of the side-on L.** Put the corner bead at the origin and the other two a distance $D_{\text{b}}$ along each axis. Their positions along the closing direction are 0, $D_{\text{b}}\cos\varphi$ and $D_{\text{b}}\sin\varphi$. Between 0 and 90°, the spread is the larger of the last two. It is smallest at 45°. Between 90° and 180°, the cosine is negative and the spread is $D_{\text{b}}(\sin\varphi-\cos\varphi)$. It is largest at 135°. Throughout this second quadrant $\sin\varphi-\cos\varphi$ is at least one, so the full width never falls below 200 nm. The minimum at 45° is therefore the shortest width in any direction.

<a id="theory-10.11.2-eq5" tabindex="-1"></a>
[Equation 10.11.2.5](#theory-10.11.2-eq5) · Shortest and longest widths of the side-on L

$$
\begin{aligned}
F(45^\circ)&=\left(1+\frac{1}{\sqrt2}\right)D_{\text{b}}\approx 171\ \text{nm},\\
F(135^\circ)&=\left(1+\sqrt2\right)D_{\text{b}}\approx 241.4\ \text{nm}.
\end{aligned}
$$

<a id="theory-10.11.2-p12"></a>
**Any other view of the L.** Projection cannot lengthen the distance between two centers. The two farthest centers in the L are $\sqrt2\,D_{\text{b}}$ apart in space. Let $F_{\text{L}}$ be the longest caliper width in any chosen view. Its upper limit is reached side-on.

<a id="theory-10.11.2-eq6" tabindex="-1"></a>
[Equation 10.11.2.6](#theory-10.11.2-eq6) · Upper limit for every view of the intact L

$$
F_{\text{L}}\le D_{\text{b}}+\sqrt2\,D_{\text{b}}\approx 241.4\ \text{nm}.
$$

<a id="theory-10.11.2-p13"></a>
As a check, the row has end centers $2D_{\text{b}}$ apart. Its longest width is $3D_{\text{b}}=300$ nm, above this limit.

</details>

<a id="theory-10.11.2-p14"></a>
The caliper adds what the area missed. The distance between any two bead centers in a projection cannot exceed their distance in space. Even the most widely separated pair spans at most $100\sqrt{2}$ nm between centers. Adding one bead diameter gives an upper limit of about 241.4 nm. If we know that the beads are 100 nm across and touch, a length of 300 nm rules out the intact L provided the measurement uncertainty is small compared with the 59 nm gap. The reverse does not work. A tilted row can look shorter than 241 nm, and the end-on L has exactly the same outline as a pair of beads. One outline does not fix the number of beads.

<a id="theory-10.11.2-p15"></a>
Nor does it fix the volume. Treat $D_A$ as the diameter of a sphere and the end-on view gives 6% too little volume, while the side-on view gives 73% too much. Both views show the same particle.

### Will finer pixels settle the object count?

<a id="theory-10.11.2-p16"></a>
Finer pixels can improve the area estimate. They need not settle whether touching disks count as one object. Take the row of three beads and draw it with 10 nm and then 2 nm pixels. A pixel belongs to the mask when its center lies inside a disk. Mask pixels belong to the same object only if a chain of pixels sharing sides connects them, a rule called *4-connectivity*. Align the row with the horizontal pixel axis and start with a pixel center at the middle bead’s center. At each pixel size, make three masks. The first includes pixel centers that lie exactly on an edge. The second leaves them out. The third also leaves them out, but shifts the pixel centers along the row by half a pixel.

<details>
<summary>Run the calculation and compare the output</summary>

Lengths are in nm and areas in nm². The whole-mask diameter uses every mask pixel. The object diameter uses only the pixels in the largest object.

```python
import numpy as np
from scipy import ndimage

BEAD_DIAMETER = 100  # nm
BEAD_CENTERS = (-100, 0, 100)  # nm along the row


def area_diameter(area):
    """Return the diameter (nm) of a disk with this area (nm²)."""
    return 2 * np.sqrt(area / np.pi)


def measure_row(pixel_size, shift, include_edge):
    """Return the object count, then mask and largest object areas (nm²)."""
    pixel_centers = np.arange(-200, 201, pixel_size)  # nm
    x, y = np.meshgrid(pixel_centers + shift, pixel_centers)
    # Squared distance (nm²) from each pixel center to the nearest bead center
    distance_squared = np.min(
        [(x - center) ** 2 + y**2 for center in BEAD_CENTERS], axis=0
    )
    limit = (BEAD_DIAMETER / 2) ** 2  # nm²
    mask = distance_squared < limit
    if include_edge:
        mask |= distance_squared == limit
    # By default, label joins only pixels that share a side.
    labels, object_count = ndimage.label(mask)
    largest = np.bincount(labels[mask]).max()  # pixels
    return object_count, mask.sum() * pixel_size**2, largest * pixel_size**2


print("pixel  shift  edge  objects  mask area  mask diameter  object diameter")
print(" (nm)   (nm)                    (nm²)           (nm)             (nm)")
for pixel_size in (10, 2, 4):
    half_pixel = pixel_size / 2  # nm
    for shift, include_edge in ((0, True), (0, False), (half_pixel, False)):
        count, area, largest = measure_row(pixel_size, shift, include_edge)
        edge = "in" if include_edge else "out"
        print(
            f"{pixel_size:5d}  {shift:5.1f}  {edge:>4}"
            f"  {count:7d}  {area:9d}  {area_diameter(area):13.1f}"
            f"  {area_diameter(largest):15.1f}"
        )
```

```text
pixel  shift  edge  objects  mask area  mask diameter  object diameter
 (nm)   (nm)                    (nm²)           (nm)             (nm)
   10    0.0    in        1      24100          175.2            175.2
   10    0.0   out        3      20700          162.3             93.7
   10    5.0   out        1      23400          172.6            172.6
    2    0.0    in        1      23524          173.1            173.1
    2    0.0   out        3      23292          172.2             99.4
    2    1.0   out        1      23448          172.8            172.8
    4    0.0    in        1      23472          172.9            172.9
    4    0.0   out        1      23472          172.9            172.9
    4    2.0   out        3      23232          172.0             99.3
```

Try 5 nm next. The 2.5 nm shift also changes three objects back to one.

</details>

<a id="theory-10.11.2-p17"></a>
The ideal area is $7500\pi$ nm², about 23,562 nm². Adding up every mask pixel, the 10 nm masks miss it by up to about 12%, while the 2 nm masks all come within 1.2%. Yet at either pixel size, the same row counts as one object or as three. With no shift, a pixel center falls exactly on each contact, and leaving out those centers cuts the row apart. For these two pixel sizes, a half-pixel shift along the row reconnects it.

<a id="theory-10.11.2-p18"></a>
At 4 nm the effect reverses. Each contact lies 50 nm from the central bead’s center, or 12.5 pixels. With no shift, adjacent pixels straddle each contact and the row stays connected under both edge rules. Shift by 2 nm and a pixel center lands on each contact. Excluding those centers now splits the row. The three counts are 1, 1 and 3.

<a id="theory-10.11.2-p19"></a>
At 2 nm, dropping the contact pixels and other edge pixels barely changes the total area, but it changes the reported size. In the 2 nm mask that splits, all the pixels together give $D_A=172$ nm. Software that sizes each object would instead list three particles of 99 nm. With the half-pixel shift, it would list one of 173 nm. A good total area therefore does not show that the objects were separated correctly.

<a id="theory-10.11.2-p20"></a>
Real images add blur, noise and necks between beads, which this test leaves out. The [map](#theory-10.11-fig2) shows a different way to join two objects. If their edges are 3 nm apart and lowering the brightness threshold extends each edge by 2 nm, the masks overlap even though the particles are separate. Report the threshold and the connection rule with the pixel size, then show how the object count and the size of each object change when you vary them.

### Do images and mobility give the same size?

<a id="theory-10.11.2-p21"></a>
So far we have sized one object at a time. To compare a whole sample with another instrument, sort the diameters into intervals of equal width in log diameter and count the particles in each. The curve of those counts is a number distribution, and its peak marks the size where particles are most concentrated on that scale. A shift compares two distributions. It does not follow any one particle.

<a id="theory-10.11.2-p22"></a>
Hamacher-Barth and coauthors compared SEM images with a [mobility sizer](mobility-scans.md#theory-10.7.1-p1) that sampled the same Arctic air. Samples A and B came from 15 and 19 August 2008. Each method gave one peak in the smaller Aitken mode and another in the larger accumulation mode. In Sample B the SEM curve also has a shoulder near 200 nm that the mobility curve lacks. The two instruments sampled different individual particles [[3]](#hamacher "Hamacher-Barth et al. (2013) · §5.1, pp. 3466–3471, Figs. 9 and 10 · Peak diameters from SEM and simultaneous mobility measurements. We calculated the differences.").

| Sample and mode | SEM peak $D_A$ (nm) | Mobility peak (nm) | SEM − mobility (nm) |
| --- | ---: | ---: | ---: |
| A, Aitken | 42 | 34 | +8 |
| A, accumulation | 109 | 133 | −24 |
| B, Aitken | 47 | 52 | −5 |
| B, accumulation | 122 | 166 | −44 |

<a id="theory-10.11.2-p23"></a>
Should the peaks match at all? The authors assume that projected-area and mobility diameters are similar below 400 nm, citing earlier work on diesel exhaust, titanium dioxide and silicon [[3]](#hamacher "Hamacher-Barth et al. (2013) · §5.1, p. 3469 · The assumed similarity below 400 nm rests on earlier studies of other materials."). All eight peaks lie in that range, so the assumption is what turns a difference between peaks into a sign of measurement error. It was not tested on these Arctic particles. If their shapes make the two diameters differ, some of the shift could remain even with perfect outlines.

<a id="theory-10.11.2-p24"></a>
In Sample A the ratios of SEM to mobility peak diameters are 42/34 ≈ 1.24 and 109/133 ≈ 0.82, so no single multiplier matches both peaks. The authors judged the 8 nm Aitken difference consistent with sizing uncertainty, taking about 14% for SEM and at least 5% for mobility. For the accumulation peaks they used about 5% for each method and judged the 24 and 44 nm differences too large for sizing uncertainty alone [[3]](#hamacher "Hamacher-Barth et al. (2013) · §5.1, pp. 3469–3471 · Sizing uncertainties used for each mode and the authors’ judgment of the peak differences.").

<details>
<summary>How sensitive is the 8 nm judgment?</summary>

<a id="theory-10.11.2-p25"></a>
Take exactly 14% and 5%. The SEM range reaches down to 42 × 0.86 = 36.12 nm and the mobility range reaches up to 34 × 1.05 = 35.70 nm, which leaves a gap of 0.42 nm. A mobility uncertainty of 6.24% would close it. Since the authors gave 5% as a minimum, the gap is no evidence of a real disagreement. These percentages are approximate and are not confidence limits.

</details>

<a id="theory-10.11.2-p26"></a>
What could make the accumulation peaks smaller in the images? The authors suggest that the threshold missed weakly contrasting material and small satellites around some particles, which would shrink their outlines [[3]](#hamacher "Hamacher-Barth et al. (2013) · §5.1, pp. 3469–3471 · Proposed effect of weak contrast and satellites."). The study did not isolate that cause. Spreading on the film enlarges outlines, but it can move a peak either way. Take equal log intervals centered at 80, 100, 125 and 156.25 nm with boundaries halfway between centers on the log scale. Put 60, 70, 100 and 0 particles at those centers. If every diameter grows by 25%, the peak moves up from 125 to about 156 nm. If instead the three groups grow to 100, 105 and 130 nm, the 100 nm interval (about 89 to 112 nm) holds 130 particles and the peak falls to 100 nm. Every particle grew, yet the peak moved down.

<a id="theory-10.11.2-p27"></a>
Could collection explain the shift? Losing a constant fraction at every size leaves a peak in place. Losing more particles on one side of it can shift the peak. Two electrostatic samplers operated side by side both caught particles below 25 nm [[3]](#hamacher "Hamacher-Barth et al. (2013) · §3.2, p. 3463 · Comparison with a TSI 1236 sampler. Neither the fraction collected at each size nor an incoming reference count is reported there."). Without the number arriving at each size, that observation cannot tell us the fraction that stayed. The 17% and 34% above came from filtration through a different grid and cannot fill the gap. Working backward from the peak shift to an efficiency would assume the answer.

### Which test would find the hidden bead?

<a id="theory-10.11.2-p28"></a>
Choose a test that isolates one step in the measurement.

1. **Tilt the grid.** Tilt about the line through the two lower centers. At 30° the upper center moves sideways by 100 × sin(30°) = 50 nm relative to the bead beneath it. The two disks still overlap. Each contributes a 120° sector minus a triangle to the shared lens. Its area is about 3,071 nm², so the three disks together cover 23,562 − 3,071 = 20,491 nm², giving an area diameter of about 162 nm. Check whether the instrument can resolve that offset. If the particle stays rigid, one three-dimensional arrangement must explain every outline.
2. **Move the threshold.** Repeat the area, longest width and object count over a range of plausible settings. A difference between particles should exceed the spread that this creates.
3. **Image reference spheres.** Match the magnification, size and, where possible, the contrast of the sample. Bright latex does not test the edge of a faint particle.
4. **Measure before collection.** Select particles by mass or mobility, then image them. For known bead size and density, mass can separate two beads from three. Mobility also depends on shape.
5. **Count both sides of the sampler.** Compare the numbers entering and leaving at each size to measure the overall loss. Check separately that the losses are on the grid.

### Check your understanding

1. With the filtration grid above, you find 150 particles of 50 nm and 300 of 100 nm. Which size would pass through the empty holder more often?
2. An image is analyzed with 2.0 nm per pixel, but the correct scale is 2.1 nm. How far off is the reported area?
3. A particle’s area is 50% larger in a second image. Did it flatten?

<details>
<summary>Show the answers</summary>

1. The counts suggest equal numbers. Dividing by 0.17 and 0.34 gives about 880 arrivals at each size, if we count every collected particle and know the incoming size classes. If we image only a representative half of each grid, double both estimates.
2. It is about 9% low, since $(2.0/2.1)^2=0.907$.
3. The area cannot say. Turning the rigid L gives the same increase. Compare the longest widths and tilt the grid.

</details>

> An image gives the outline of what landed, from one direction and with a chosen edge. Report the pixel size, threshold and collection method with every size. Use a second view to look for hidden material, and use mass or mobility to test the inferred size.

<a id="theory-10.11.2-p29"></a>
Our two lobes held three beads. The outline alone could not reveal the third, and a larger outline could not tell a turn from a change of shape. A mask estimates a projected area, a mobility sizer responds to charge and drag, and an optical counter responds to scattered light. When their sizes disagree for the same air, [how can we compare them?](electrical-and-optical-sizing.md#theory-10.2-p1)

[Part III opening and symbols](../parts/part-ii/index.md) · [Index for Part III](../parts/part-ii/subject-index.md)

## Sources

<a id="rmili"></a>
[1] B. R’Mili, O. L. C. Le Bihan, C. Dutouquet, O. Aguerre-Charriol and E. Frejafon (2013). “Particle Sampling by TEM Grid Filtration.” *Aerosol Science and Technology* 47, 767–775. [doi:10.1080/02786826.2013.789478](https://doi.org/10.1080/02786826.2013.789478). §§2 and 4 and Table 2, p. 770. Return to [the two efficiencies](#theory-10.11.1-p3).

<a id="dustcat"></a>
[2] Cosmic Dust Preliminary Examination Team (1997). *Cosmic Dust Catalog, Volume 15: Particles from Collectors L2036 and L2021*. NASA Johnson Space Center, JSC 27897. [NTRS 19980004630](https://ntrs.nasa.gov/citations/19980004630). §4, Comments, PDF p. 5. Return to [the broken clusters](#theory-10.11.1-p5).

<a id="hamacher"></a>
[3] E. Hamacher-Barth, K. Jansson and C. Leck (2013). “A method for sizing submicrometer particles in air collected on Formvar films and imaged by scanning electron microscope.” *Atmospheric Measurement Techniques* 6, 3459–3475. [doi:10.5194/amt-6-3459-2013](https://doi.org/10.5194/amt-6-3459-2013). §2.3, p. 3461, §3.2, p. 3463, §§4.1 and 4.3 and Table 1, pp. 3464–3466, and §5.1, pp. 3466–3471. Return to [the pixel size and spheres](#theory-10.11.1-p7), [the threshold](#theory-10.11.2-p2), [the area diameter](#theory-10.11.2-p3), [the paired peaks](#theory-10.11.2-p22), [the assumed similarity](#theory-10.11.2-p23), [the sizing uncertainties](#theory-10.11.2-p24), [the proposed causes](#theory-10.11.2-p26) or [the sampler comparison](#theory-10.11.2-p27).

<a id="lunar"></a>
[4] P. B. Abel et al. (2023). *Lunar Dust Mitigation: A Guide and Reference*, first edition (2021). NASA/TP-20220018746. [NTRS 20220018746](https://ntrs.nasa.gov/citations/20220018746). Appendix B.4, p. 74, Eqs. B.5 and B.6. Return to [the resolution limit](#theory-10.11.1-p8) or [the pixel spacing](#theory-10.11.1-p9).

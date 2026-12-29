---
theorySection: true
theorySymbols:
  D: diameter@theory-10.22.1-p2
  z: local-detectable-depth@theory-10.22.1-p9
  c: local-focus-constant@theory-10.22.1-p9
  λ: local-laser-wavelength@theory-10.22.1-p9
  G: local-arm-gap@theory-10.22.1-p9
  A: local-effective-area@theory-10.22.1-p10
  w: local-usable-width@theory-10.22.1-p10
  i: bin-index@theory-10.22.2-p1
  k: local-accepted-count@theory-10.22.2-p1
  N: number-concentration@theory-10.22.2-p1
  V: local-sampled-air-volume@theory-10.22.2-p1
  U: local-air-speed-past-probe@theory-10.22.2-p1
  t: local-time@theory-10.22.2-p1
  P: local-projected-area-per-volume@theory-10.22.2-p5
  L: local-liquid-water-content@theory-10.22.2-p5
  ρ: local-liquid-water-density@theory-10.22.2-p5
  π: local-circle-constant@theory-10.22.2-p5
  n: number-spectrum@theory-10.22.2-p6
  μ: local-expected-count@theory-10.22.2-p13
  f: local-surviving-fraction@theory-10.22.2-p22
  R: local-arrival-rate@theory-10.22.2-p22
  s: local-cutoff-time@theory-10.22.2-p22
description: Turn pulses and shadow images from an aircraft into drop number and liquid water, and see how one large drop can be negligible in the first and dominate the second.
---

# 10.22 Airborne cloud probes and hydrometeor imaging

<a id="theory-10.22"></a>
<a id="theory-10.22-fig1"></a>
![Schematic probe and drops in a synthetic example. A single 500 µm drop in an imaging probe's beam supplies 0.00091% of the drops per cm³ of air but 39.7% of liquid water mass.](../../images/airborne-cloud-probes/toc.svg)

<a id="theory-10.22-p1"></a>
An aircraft crosses 100 m of cloud in one second. In this synthetic example its probes record 11,011 water drops. All but eleven are 10 or 20 µm across. Ten are 100 µm. One is 500 µm. Is that one drop worth keeping? It is 1 of 11,011 events, or 0.0091%. The probe that caught it searched ten times more air than the probe that counted the small ones, so its share of the drops *per volume of cloud* is smaller still, 0.00091%. Yet it carries **39.7% of the liquid water**. Leave it out and the water estimate falls from 0.165 to 0.099 g/m³, while the number falls from 110.011 to 110.010 drops per cm³. That large share of the water rests on a single count, so it is very uncertain. Both totals come from the same flight, and they rest on different drops.

<a id="theory-10.22-p2"></a>
[Section 10.21](ice-nucleating-particles.md#theory-10.21.2-p28) ended by asking how many ice crystals are in the cloud. Its frozen wells showed what *could* start ice. Now we fly through the cloud and look. Drops and ice crystals together are called *hydrometeors*. We first ask what a probe sees when one passes. Then we turn counts into number and water, and ask when a second instrument can check the result.

## Knowledge graph

<a id="theory-10.22-fig2"></a>
<img src="../../images/airborne-cloud-probes/graph.svg" width="400" alt="Concept map of a synthetic cloud pass with spherical liquid drops. Scattering pulses count 10,000 drops at 10 µm and 1,000 at 20 µm. Shadow images count ten at 100 µm and one at 500 µm. Coincidence can make two drops look like one, and shattering can make one particle look like many. Each count is divided by the air sampled at its size: 100 cm³ for the pulses and 1000 cm³ for the images, over the same 100 m of flight. The concentrations are 100, 10, 0.01 and 0.001 drops per cm³. Weighted by 1 or by diameter squared, small drops decide number (99.99%) and projected area (97.6%), from 11,000 counts. Weighted by diameter cubed, one counted 500 µm drop supplies 39.7% of the 0.165 g/m³ of liquid water and the smaller drops supply 60.3%. The large share is very uncertain. Only liquid enters this total: a blocked path shows ice left out. Pulse sizes assume water too. The estimate falls to 0.099 g/m³ if no large drop is counted or the image is ice. If phase is unclear, give both liquid totals. A bulk water sensor can test the water total in the same air and phase, over sizes both instruments can catch, but it can't test the count. No bulk reading is given.">

<a id="theory-10.22-p3"></a>
Start with the two bold answers. Small drops decide number and area, and one image carries about 40% of the water. Both answers use the same four concentrations. Only the weight given to size differs. A drop of diameter $D$ counts once for number, as $D^2$ for its *projected area* (the circle it would show from one side) and as $D^3$ for its water. Now look up. Each concentration depends on how much air was searched at that size. The map draws *coincidence* (two drops read as one) beside pulses and *shattering* (one particle read as many) beside images, but either kind of probe can suffer both. Look right for *phase*, whether a particle is liquid or ice. Ice is left out of the liquid total, even if it is round. The map asks this of the images, but it matters for pulses too, because their sizes assume water. At the bottom, a sensor that measures water in bulk can test one answer and not the other. All of this starts with a single event. What does a probe record when one drop goes by?

<a id="theory-10.22.1"></a>
## 10.22.1 Cloud spectrometers and stereo imaging

### Small drops make pulses

<a id="theory-10.22.1-p1"></a>
A *scattering spectrometer* sends a laser beam across the airflow. A drop passing through scatters a flash of light, and a detector turns the flash into an [electrical pulse](optical-counters-and-spectrometers.md#theory-10.10.1-p1). A taller pulse usually means a larger drop. The probe never sees an outline. It looks up a diameter in a calibration table.

<a id="theory-10.22.1-p2"></a>
That table contains an assumption about what the particle is made of. $D$ always means a particle's diameter in this section, but each probe only estimates it. For a pulse, the reported value is the diameter of the *water sphere* that would scatter as much light. One probe flown by the U.S. Atmospheric Radiation Measurement (ARM) program, the Cloud and Aerosol Spectrometer, covers 0.51 to 50 µm this way. ARM always processes it with the refractive index of water, 1.33 [[1]](#caps "Goldberger (2020) · §7.2.1, p. 5, and §9.0, p. 8 · Reported size range, and processing in the configuration for water."). An ice crystal in the beam still gets a water diameter. So a spectrum “processed for water” does not show that the cloud was liquid.

<a id="theory-10.22.1-p3"></a>
Calibration needs water too. For one Cloud Droplet Probe, a similar instrument, glass and plastic beads agreed with optical theory. Water drops of known size did not, and the size scale had to move by 2 µm [[2]](#lance "Lance et al. (2010) · Abstract, p. 1683 · Bead and water-drop calibrations and the 2 µm shift."). Even a 1 µm sizing error, at 10 µm, changes that drop's water by about 30%.

### Two drops, one pulse

<a id="theory-10.22.1-p4"></a>
What if two drops are lit at once? Their light adds. The probe may count one drop and call it larger than either. This is *coincidence*, which also troubled [counters that grow particles into droplets](condensation-counters.md). Here it damages size as well as number. The second drop need not even cross the counting area. Its light can inflate the first drop's size although it would never have been counted itself [[2]](#lance "Lance et al. (2010) · p. 1688 · Extended coincidence from a drop outside the counting area.").

<a id="theory-10.22.1-p5"></a>
Predict the effect on water before reading on. On that Cloud Droplet Probe’s calibration curve, doubling the voltage for a 6.4 µm drop gives an apparent diameter of 13.2 µm [[2]](#lance "Lance et al. (2010) · p. 1692 · Doubling the signal from 195 to 390 mV raises the apparent diameter from 6.4 to 13.2 µm."). Suppose two such drops give that doubled signal and register once in the same sample volume. The number is halved. The water is multiplied by $13.2^3/(2\times6.4^3)=4.4$. **The count goes down while the water goes up.**

### Larger drops cast shadows

<a id="theory-10.22.1-p6"></a>
A 500 µm drop is far too large for that calibration, and too rare for so narrow a beam. An *optical array probe* shines a wide laser sheet onto a row of light detectors. A particle crossing the sheet casts a shadow. The row is read again and again as the air moves by, and the slices are stacked into an image. The length *across* the flight comes from the number of dark detectors. The length *along* the flight comes from the number of slices, so it needs the air speed. With the slice times fixed, using too high a speed stretches the image along the flight path.

<a id="theory-10.22.1-p7"></a>
Consider the Two-Dimensional Stereo probe, or 2D-S. Each of its two rows has 128 detectors, and each detector covers 10 µm. ARM's handbook gives full images from 25 to 1280 µm. Below 25 µm the shadow covers one or two pixels, and the handbook does not consider it reliable. Above 1280 µm, and up to 3000 µm, only the along-flight length can be measured [[3]](#stereo "Glienke & Mei (2019) · §7.2, p. 6 · Pixel size, range of full images, unreliable images below 25 µm and sizing along the flight direction."). A dark pixel shows that something passed. It does not show a shape.

### How deep can the probe see?

<a id="theory-10.22.1-p8"></a>
Move a small particle away from the plane of best focus. Its shadow can spread into rings wider than the particle or split into separate marks [[3]](#stereo "Glienke & Mei (2019) · §7.3, p. 6 · Diffraction patterns outside the depth of field."). Farther out it fades below the detection threshold. Small particles fade sooner. The probe therefore searches a thinner slab of air for small particles than for large ones.

<a id="theory-10.22.1-p9"></a>
So the *apparent width* of an image is not always the particle's own size. In the model below, $D$ is the physical diameter of a round, opaque particle. We take it to equal the width of its sharp, in-focus shadow. The physical diameter sets how far from focus the particle can be detected. A probe knows only the apparent width and has to use that instead. Let $z(D)$ be the full *detectable depth* along the laser beam, $\lambda$ the laser wavelength and $G$ the open gap between the probe's arms. The number $c$ describes the optics and the detection threshold. The depth grows as the square of the diameter until it fills the gap [[4]](#lawson "Lawson et al. (2006) · p. 1463, Eq. 1 · Detectable distance on each side of the object plane. The factor of two for both sides, the change from radius to diameter and the limit at the gap are ours.").

<a id="theory-10.22.1-eq1"></a>
[Equation 10.22.1.1](#theory-10.22.1-eq1)

$$
z(D)=\min\!\left(\frac{cD^{2}}{2\lambda},\;G\right) .
$$

<a id="theory-10.22.1-p10"></a>
The particle must also fit on the row. The 2D-S has 128 detectors 10 µm wide, so its beam is 1.28 mm across. Between the *centers* of the two end detectors there are only 127 spacings, or 1.27 mm. Accepting only whole images inside those centers leaves a *usable width* $w(D)$ of 1.27 mm minus the diameter, or zero for anything larger. The *effective area* $A(D)$ is the depth times the usable width, and the air searched per second is that area times the speed. The table assumes 100 m/s, a wavelength of 0.8 µm, a 63 mm gap and round images as wide as the particle. It uses $c=8$, the design value for the 2D-S, though its builders noted that real pixels could bring it closer to 6 [[4]](#lawson "Lawson et al. (2006) · p. 1463 · Theoretical value of 8, and a value closer to 6 when discrete pixels are included."). For a stereo match we require only a detection in the other view. The two laser sheets cross at right angles, so the other view reaches only 1.28 mm along this beam. That caps the depth in the last column.

| Diameter (µm) | Detectable depth (mm) | Air searched by one view (L/s) | Air shared by both views (L/s) |
| ---: | ---: | ---: | ---: |
| 25 | 3.1 | 0.39 | 0.16 |
| 100 | 50 | 5.9 | 0.15 |
| 200 | 63 | 6.7 | 0.14 |
| 800 | 63 | 3.0 | 0.06 |

<a id="theory-10.22.1-p11"></a>
Follow the third column down. It rises because larger particles can be seen farther from focus. It falls again because a large particle has less room to fit on the row. The last column only falls, because its depth is fixed and its width shrinks. Now try $c=6$. With one view, the 25 µm depth falls by a quarter, so the same count gives a concentration one third higher. At 200 µm the gap sets the depth and nothing changes. With both views nothing changes even at 25 µm, because the depth is still more than 1.28 mm. The 1.27 mm rule is slightly stricter than the handbook's 1280 µm limit. A 1275 µm shadow has no usable width, so a count there gives no concentration.

<details class="theory-proof">
<summary>Show full derivation · From focus to air searched</summary>

<a id="theory-10.22.1-p12"></a>
On each side of focus a round shadow stays detectable out to $c(D/2)^2/\lambda=cD^2/(4\lambda)$. Double it for both sides to get [Equation 10.22.1.1](#theory-10.22.1-eq1). Let $w_\text{row}$ be the distance between the centers of the end detectors, $127\times10$ µm for the 2D-S. A whole image of width $D$ fits if its center lies within a width $w_\text{row}-D$. This is the usual count of positions for complete images [[5]](#oshea "O'Shea et al. (2021) · p. 1929, Eq. 5 · Sample volume from true air speed, depth and usable array width. The version for one view replaces the overlap limit with the arm gap."). If $D$ exceeds $w_\text{row}$, no position works and the usable width is zero.

<a id="theory-10.22.1-eq2" tabindex="-1"></a>
[Equation 10.22.1.2](#theory-10.22.1-eq2) · Effective area for whole images

$$
\begin{aligned}
w(D)&=\max\!\left(0,\;w_\text{row}-D\right), \\[4pt]
A_\text{one}(D)&=z(D)\,w(D), \\[4pt]
A_\text{both}(D)&=\min\!\left(z(D),\,w_\text{beam}\right)w(D) .
\end{aligned}
$$

<a id="theory-10.22.1-p13"></a>
The last line is for a particle seen in both views. The two beams cross at right angles, so the other beam's width, $w_\text{beam}=1.28$ mm, limits the depth. At 25 µm and one view, $z=8\times25^2/(2\times0.8)=3125$ µm. The usable width is 1.245 mm, and the area is 3.89 mm². Multiply by 100 m/s to get 389 cm³/s, or 0.39 L/s.

<a id="theory-10.22.1-p14"></a>
These formulas assume that the image keeps the width $D$ through the detectable depth. Blur breaks that assumption. Software that puts the apparent width into both factors can then assign the wrong area. Where $w(D)=0$ no air was searched, so the concentration is undefined, not zero. Crystals are not round disks. Their $c$ depends on shape and on which diameter is used. If a processing rule accepts partial images, the usable width changes too.

</details>

### One particle twice, or one size twice?

<a id="theory-10.22.1-p15"></a>
Coincidence merges two particles into one event. *Overlap* means something else, and it comes in two kinds that need opposite treatment. In a stereo probe, two *beams* overlap. A particle in the crossing leaves two images. They are one particle, so count it once, with the smaller volume in the last column. In a pair of instruments, two *size ranges* overlap. A pulse probe and an imaging probe may both report 40 µm drops, but they usually catch different drops. Compare the two concentrations. Choose one for each size, or pool counts and volumes only for independent samples of the same population with matching size and phase definitions. Never add the concentrations.

<a id="theory-10.22.1-p16"></a>
Why give up so much air for a second view? A correctly matched pair places the particle near the intersection of the two focal planes. Without that check, imagine a 100 µm particle whose blurred shadow leaves only a 25 µm mark. Its physical diameter let it be seen in 5.9 L of air each second. Software that trusts the apparent width divides by 0.39 L instead, so the particle gets about 15 times its proper weight in number concentration. How much does that matter across a cloud? O'Shea and colleagues simulated ice rosettes in a 70 mm gap. With one view, blur raised the total number by 3 to 13% where small particles already dominated and by 4% for a spectrum peaking near 400 µm. For a peak near 100 µm it raised the total by 74 to 80%, depending on how diameter was measured. Requiring both views brought that case within 1% of the input [[5]](#oshea "O'Shea et al. (2021) · p. 1934, Fig. 18 · Simulated total concentration from 10 to 1280 µm, diffraction errors only.").

<a id="theory-10.22.1-p17"></a>
Those are model results. In liquid stratus at 13 °C, one-view and two-view estimates agreed up to about 100 µm. A separate pulse probe covered only 3 to 50 µm and agreed over the shared range. Beyond that the two-view data ran short of counts [[5]](#oshea "O'Shea et al. (2021) · p. 1931, Fig. 16 · Liquid stratus on 17 August 2018, with counting statistics limiting co-located particles at larger sizes."). So use both views where blur is the larger danger, and one view where rarity is. In the geometry of our table, a second view at 500 µm would keep only 2% of the air (1.28/63). Our single large drop needs all the air it can get.

### Ice or liquid?

<a id="theory-10.22.1-p18"></a>
A sharp image of a branched crystal is good evidence of ice. A round image is weaker evidence of liquid, because a frozen drop can be round. Below a few tens of micrometers there may be no shape to judge at all.

<a id="theory-10.22.1-p19"></a>
Some pulse probes use *polarization*, the direction in which light waves vibrate. In exact backscatter an ideal sphere preserves linear polarization. An irregular particle changes some of it. ARM's rule compares two backscatter channels, labeled S and P, through the ratio (S − P)/(S + P). Below −0.5 the particle is called water. Above 0 it is called ice. The handbook gives no class for values between [[1]](#caps "Goldberger (2020) · §9.0, p. 8 · Polarization rule for the CAS and its two limits."), so keep a third one, *unresolved*. The rule responds to shape, not directly to phase, and an ice label does not repair a diameter read from the water table. How much ice can such a cut miss? A laboratory test used a related probe and a different ratio, cross-polarized light divided by total light. Only 13.5% of small ice crystals reached the cut of 0.3 meant to pick out ice. The authors call everything below it unknown, not water [[6]](#zenker "Zenker et al. (2017) · p. 4646, Fig. 3 · Share of ice training crystals with a depolarization ratio of at least 0.3 in the CASPOL.").

<a id="theory-10.22.1-p20"></a>
Beware of a circle in the argument. If we assume liquid to assign a diameter, and then compute liquid water from that diameter, the water total cannot tell us that the particle was liquid. This applies to every pulse sized with a water table. Phase needs its own evidence, such as a sharp shape or air warmer than 0 °C that has not just received melting ice.

<a id="theory-10.22.1-p21"></a>
When that evidence runs out, carry the unresolved particles into the answer. Suppose a probe searched 2 L of air at every size and found ten clear ice images and four unresolved ones. The accepted images then allow 5 to 7 crystals per liter. That range covers the labels only, not chance, missed sizes or pieces broken off by the probe. For the calculation ahead we simply *declare* that our four sizes are water spheres.

<a id="theory-10.22.2"></a>
## 10.22.2 Sample volume, shattering and water content

### Divide by the air that was searched

<a id="theory-10.22.2-p1"></a>
Sort the drops into narrow size classes, numbered $i$. Let $k_i$ be the accepted count and $A_i$ the effective area for that size, taken here as constant during the pass. Let $U(t)$ be the speed of the air *past the probe* at time $t$, not the speed over the ground. A probe is *live* when it is able to record. Each probe has its own live periods, so $\text{live}_i$ means those of the probe that supplies class $i$. The volume of air searched is $V_i$, and the count divided by it estimates $N_i$, the number of drops in the class per volume of cloud air.

<a id="theory-10.22.2-eq1"></a>
[Equation 10.22.2.1](#theory-10.22.2-eq1)

$$
N_i=\frac{k_i}{V_i},\qquad V_i=A_i\int_{\text{live}_i}U(t)\,dt .
$$

<a id="theory-10.22.2-p2"></a>
The integral is the length of cloud crossed while that probe was live. Use the product of speed and live fraction moment by moment. Suppose a probe flies half a second at 80 m/s fully live, then half a second at 120 m/s but live only half the time. It searches 40 + 30 = 70 m. Multiplying the average speed by the average live share gives 75 m, which is wrong. A second probe on the same wing, live throughout, searches 100 m. One flight path can hold two exposures.

<a id="theory-10.22.2-p3"></a>
Count each loss once. If the live time already excludes periods when the electronics were busy, do not correct for those periods again. Rejected images need their own acceptance model. And if $V_i=0$ for some size, the count of zero there says nothing about the cloud.

<a id="theory-10.22.2-p4"></a>
Our pass is one second at 100 m/s, with both probes live throughout. The drops move with the air. Both probes sample the same uniform population, each class enters once and we take sizes as exact. The areas are simple numbers chosen for illustration, not specifications of any probe. An area of 1 mm² swept through 100 m gives 100 cm³. An area of 10 mm² gives 1000 cm³.

| Diameter (µm) | Seen as | Count | Area (mm²) | Air searched (cm³) | Drops per cm³ |
| ---: | --- | ---: | ---: | ---: | ---: |
| 10 | pulse | 10,000 | 1 | 100 | 100 |
| 20 | pulse | 1,000 | 1 | 100 | 10 |
| 100 | image | 10 | 10 | 1000 | 0.01 |
| 500 | image | 1 | 10 | 1000 | 0.001 |

### Same drops, three totals

<a id="theory-10.22.2-p5"></a>
Now add the classes in three ways. Give every drop the same weight and we get the number. Weight each drop by the area of its shadow, $\pi D_i^2/4$, and we get the *projected area* $P$ per volume of air. Weight each by its mass, with $\rho_\text{w}$ the density of water (1000 kg/m³ here), and we get the *liquid water content* $L$. Such weighted sums are often called *moments* of the size distribution.

<a id="theory-10.22.2-eq2"></a>
[Equation 10.22.2.2](#theory-10.22.2-eq2)

$$
\begin{aligned}
N&=\sum_i N_i, \\[2pt]
P&=\sum_i \frac{\pi}{4}D_i^{2}\,N_i, \\[2pt]
L&=\sum_i \rho_\text{w}\frac{\pi}{6}D_i^{3}\,N_i .
\end{aligned}
$$

<details class="theory-proof">
<summary>Show full derivation · From a spectrum to a sum, without counting the width twice</summary>

<a id="theory-10.22.2-p6"></a>
Many data files give a *spectrum* $n_D(D)$, the number per volume of air *per unit of diameter*. Integrate it over class $i$ to get the number in that class. Integrate it with the mass of a sphere to get the water.

<a id="theory-10.22.2-eq3" tabindex="-1"></a>
[Equation 10.22.2.3](#theory-10.22.2-eq3) · Class number and water from a spectrum

$$
\begin{aligned}
N_i&=\int_{i} n_D(D)\,dD=\bar n_{D,i}\,\Delta D_i, \\[4pt]
L&=\sum_i\int_{i}\rho_\text{w}\frac{\pi}{6}D^{3}n_D(D)\,dD
\approx\sum_i\rho_\text{w}\frac{\pi}{6}D_i^{3}N_i .
\end{aligned}
$$

<a id="theory-10.22.2-p7"></a>
The bar marks the mean over the class and $\Delta D_i$ is its width. The last step needs classes narrow enough for one diameter to stand for all. If the file already gives $N_i$ in cm⁻³, the width is inside it. Multiply a density per µm by the width in µm. A density per logarithmic interval needs the width in that same logarithm. If the area changes noticeably within a class, divide each event by the volume for its own size and then add.

<a id="theory-10.22.2-p8"></a>
Check the last class. A 500 µm water sphere has a volume of $6.545\times10^{-11}$ m³ and a mass of 65.4 µg. One in 1000 cm³, which is 0.001 m³, gives 0.0654 g/m³. The 10 µm drop has a volume $50^3=125{,}000$ times smaller. In the same volume of air, one large drop matches 125,000 small ones. To match that mass per volume, the smaller probe would need 12,500 drops of 10 µm in its 100 cm³. It saw 10,000.

</details>

<a id="theory-10.22.2-p9"></a>
Which row will lead each total? Guess, then find the longest bar in each panel. After that, follow the shaded row across all three.

<a id="theory-10.22.2-fig1"></a>
![Three bar panels for a synthetic pass share one linear scale of percent of each total. Rows are drops of 10, 20, 100 and 500 µm diameter. Of 110 drops per cubic centimeter, the shares are 90.9%, 9.09%, 0.0091% and 0.00091%. Of 0.0113 m²/m³ projected area, they are 69.7%, 27.9%, 0.70% and 1.74%. Of 0.165 g/m³ liquid water, they are 31.7%, 25.4%, 3.17% and 39.7%. The shaded 500 µm row is one counted drop. It is negligible by number but holds the largest share of liquid water.](../../images/airborne-cloud-probes/moments.svg)

[**Figure 10.22.2.1.**](#theory-10.22.2-fig1) Shares of three totals for the synthetic pass. Each count is divided by the air searched at its size before the shares are taken. All bars start at zero on the same linear scale. The two smallest number shares are too thin to see, so read their printed values. The shaded row is the single 500 µm drop, so its shares rest on one count.

<a id="theory-10.22.2-p10"></a>
The 10 µm drops lead the first two panels. The single large drop leads the third. The code repeats the calculation, then changes one exposure. Suppose the log shows that the imaging probe was live for only a quarter of the second, while the pulse probe ran throughout and all four counts stay the same. Which shares will move?

```python
import numpy as np

diameter_um = np.array([10, 20, 100, 500])
counts = np.array([10_000, 1_000, 10, 1])
effective_area_mm2 = np.array([1, 1, 10, 10])
air_speed = 100  # m/s
water_density = 1000  # kg/m³

# Live time in seconds, one value per class: two pulse, two image
both_live = np.array([1, 1, 1, 1])
images_quarter = np.array([1, 1, 0.25, 0.25])


def get_totals(counts, live_time=both_live):
    air_volume = effective_area_mm2 * 1e-6 * air_speed * live_time  # m³
    if np.any(air_volume <= 0):
        raise ValueError("Each class needs positive sampled volume")
    number = counts / air_volume  # per m³
    diameter = diameter_um * 1e-6  # m
    shadow_area = np.pi / 4 * diameter**2  # m²
    drop_mass = 1000 * water_density * np.pi / 6 * diameter**3  # g
    return {
        "number (per cm³)": number / 1e6,
        "projected area (m²/m³)": number * shadow_area,
        "liquid water (g/m³)": number * drop_mass,
    }


for label, live_time in (
    ("Both probes live for 1 s", both_live),
    ("Imaging probe live for 0.25 s", images_quarter),
):
    print(label)
    for name, classes in get_totals(counts, live_time).items():
        shares = "  ".join(f"{x:.3g}%" for x in 100 * classes / classes.sum())
        print(f"  {name}: {classes.sum():.6g}, shares {shares}")
```

```text
Both probes live for 1 s
  number (per cm³): 110.011, shares 90.9%  9.09%  0.00909%  0.000909%
  projected area (m²/m³): 0.0112705, shares 69.7%  27.9%  0.697%  1.74%
  liquid water (g/m³): 0.164934, shares 31.7%  25.4%  3.17%  39.7%
Imaging probe live for 0.25 s
  number (per cm³): 110.044, shares 90.9%  9.09%  0.0363%  0.00363%
  projected area (m²/m³): 0.0120951, shares 64.9%  26%  2.6%  6.49%
  liquid water (g/m³): 0.376991, shares 13.9%  11.1%  5.56%  69.4%
```

<a id="theory-10.22.2-p11"></a>
The image volumes shrink from 1000 to 250 cm³, so both image concentrations rise fourfold. Water more than doubles, to 0.377 g/m³, and the one large drop now holds 69% of it. Number moves only from 110.011 to 110.044 per cm³. An error in one probe's area or live time changes its own classes, so the shares move. A speed error shared by both probes behaves differently. If both probes use 100 m/s when the true speed is 80 m/s, they report 80% of each true total at fixed sizes and areas. All shares stay put.

### What can one count tell us?

<a id="theory-10.22.2-p12"></a>
Return to the original pass, with both probes live throughout. Would another one-second pass find a 500 µm drop? Often it would not. If the drops are scattered at random and one is expected per pass, 37% of passes find none. Holding the other three counts fixed, a pass with none gives 0.099 g/m³.

<a id="theory-10.22.2-p13"></a>
Let $\mu$ be the average count over many passes through the same cloud. Under this *Poisson* model, any count $k$ of one or more has an exact central 95% interval for $\mu$, with at most 2.5% risk of missing the mean on each side because counts are discrete. One drop allows 0.025 to 5.6. Two allow 0.24 to 7.2. What about none? Zero counts do not mean zero drops. They set a one-sided 95% upper limit of 3.0 on the mean count, provided the probe really searched that air. Continue the first block with the original exposure. To find the water per event, put one drop in each class and take the last result. This works even if we saw no large drops.

```python
from scipy.stats import chi2


def get_central_limits(k):  # exact 95% limits on the expected count, k >= 1
    return chi2.ppf(0.025, 2 * k) / 2, chi2.isf(0.025, 2 * k + 2) / 2


exposure = both_live
water = get_totals(counts, exposure)["liquid water (g/m³)"]
unit_counts = np.ones_like(counts)
water_per_drop = get_totals(unit_counts, exposure)["liquid water (g/m³)"][3]
other_water = water[:3].sum()  # held fixed below

for k in (1, 2):
    limits = np.array(get_central_limits(k))
    large_water = limits * water_per_drop
    shares = 100 * large_water / (large_water + other_water)
    print(f"{k} counted, central 95% interval")
    print(f"  expected count {limits[0]:.3g} to {limits[1]:.3g}")
    print(f"  500 µm water {large_water[0]:.4f} to {large_water[1]:.3f} g/m³")
    print(f"  share of water {shares[0]:.1f}% to {shares[1]:.1f}%, others fixed")

upper_if_none = -np.log(0.05)
print("0 counted, one-sided 95% upper limit")
print(f"  expected count {upper_if_none:.2f}")
print(f"  500 µm water {upper_if_none * water_per_drop:.3f} g/m³")

for k in (0, 1, 2):
    print(f"{k} large images: total {other_water + k * water_per_drop:.3f} g/m³")
```

```text
1 counted, central 95% interval
  expected count 0.0253 to 5.57
  500 µm water 0.0017 to 0.365 g/m³
  share of water 1.6% to 78.6%, others fixed
2 counted, central 95% interval
  expected count 0.242 to 7.22
  500 µm water 0.0159 to 0.473 g/m³
  share of water 13.7% to 82.6%, others fixed
0 counted, one-sided 95% upper limit
  expected count 3.00
  500 µm water 0.196 g/m³
0 large images: total 0.099 g/m³
1 large images: total 0.165 g/m³
2 large images: total 0.230 g/m³
```

<a id="theory-10.22.2-p14"></a>
**One count gives a share of 39.7%, but the underlying share could be about 2% to 79%.** Here we hold the other three classes fixed. Adding their 0.09948 g/m³ to the large-drop limits gives 0.101 to 0.464 g/m³ under that same condition. This interval accounts only for random arrivals in the 500 µm class. It leaves out fluctuations in the other counts and errors in area, speed, size and phase. With no large image at all, the upper limit for that class alone is 0.196 g/m³, twice the water in the other three. How much flying would help? The *relative standard error* of a count is one over the square root of the number expected. For 100 large drops that is 10%, or roughly ±20% at 95% confidence, and at this rate it takes 10 km of the same cloud. The number total needs none of this patience. Its 11,000 small drops already give a relative standard error of about 1%, if chance is the only error.

<details class="theory-proof">
<summary>Show full derivation · Limits from one count and from none</summary>

<a id="theory-10.22.2-p15"></a>
For an expected count $\mu$, the Poisson chance of zero is $e^{-\mu}$ and of one is $\mu e^{-\mu}$. Suppose we see $k$ drops, with $k$ at least 1. The lower limit is the $\mu$ at which seeing $k$ or more would happen only 2.5% of the time. The upper limit is the $\mu$ at which seeing $k$ or fewer would. Our case is $k=1$.

<a id="theory-10.22.2-eq4" tabindex="-1"></a>
[Equation 10.22.2.4](#theory-10.22.2-eq4) · Limits on the expected count

$$
\begin{aligned}
\Pr(k\text{ or more}\mid\mu_\text{low})&=0.025, \\[2pt]
\Pr(k\text{ or fewer}\mid\mu_\text{high})&=0.025, \\[6pt]
k=1:\quad 1-e^{-\mu_\text{low}}&=0.025 &&\Rightarrow\; \mu_\text{low}=0.0253, \\[2pt]
k=1:\quad (1+\mu_\text{high})\,e^{-\mu_\text{high}}&=0.025 &&\Rightarrow\; \mu_\text{high}=5.572, \\[2pt]
k=0:\quad e^{-\mu_\text{none}}&=0.05 &&\Rightarrow\; \mu_\text{none}=2.996 .
\end{aligned}
$$

<a id="theory-10.22.2-p16"></a>
For any $k\ge1$ the first two lines have a ready solution, which the code uses. The lower limit is half the 2.5% point of a chi-square distribution with $2k$ degrees of freedom. The upper limit is half the 97.5% point with $2k+2$. The last line is different. It is a one-sided limit with all 5% in one tail, so do not mix it with a central interval. Each expected drop in 1000 cm³ adds 0.06545 g/m³, which gives the printed water values. For one count, the symmetric normal approximation $1\pm1.96\sqrt{1}$ would put the 95% lower limit below zero.

</details>

<a id="theory-10.22.2-p17"></a>
So keep the drop unless the image itself fails. A large effect on the total is no reason to delete it, and systematically deleting valid large drops biases liquid water low. Is the image whole and in focus? Judge that by a rule chosen before looking at the total. If the image fails and the exposure for valid images is unknown, report 0.099 g/m³ for the other three classes and leave the 500 µm class unresolved. The zero-count limit needs a known exposure. For a valid image, ask whether the particle is water. If it is ice, the liquid total is 0.099 g/m³, and the ice mass stays unknown until we have its volume and density or a defensible mass rule. If the phase is unclear, report both liquid totals, 0.099 and 0.165. That spread is not a counting error, and more flying through similar images would not shrink it.

### Did the probe make its own crystals?

<a id="theory-10.22.2-p18"></a>
Now picture one large crystal followed by a tight cluster of small shadows. Did ice multiply in the cloud, or did a crystal hit the probe's arm and break? This is *shattering*. Fragments from the arm enter the beam and are counted as if they had been in the air.

<a id="theory-10.22.2-p19"></a>
Two remedies help. Reshaped arm tips throw fragments away from the beam. Software rejects particles that arrive too close together. Lawson flew two 2D-S probes side by side, one with each kind of tip. The table covers three minutes near a thunderstorm anvil. The rows marked “filtered” include a correction for chance losses [[7]](#shatter "Lawson (2011) · pp. 1365–1366, Fig. 6 on p. 1367, pp. 1374–1375 and 1379 · Average number and ice water content for standard and modified tips, before and after arrival-time rejection. The percentages in the text are ours.").

| Tips | Close arrivals | Particles per liter | Ice water (mg/m³) |
| --- | --- | ---: | ---: |
| Standard | kept | 707 | 100 |
| Standard | filtered | 37 | 84 |
| Modified | kept | 214 | 103 |
| Modified | filtered | 50 | 90 |

<a id="theory-10.22.2-p20"></a>
With standard tips, rejection removed 95% of the number and 16% of the ice water. Our synthetic pass would behave the other way. If we omitted its one large drop, water would fall by 40% and number would hardly change. Many small particles decide the number, and a few large ones the mass. Compare the remedies used alone. Filtering took 707 particles per liter to 37, while changing tips took 707 to 214. Once the tips had changed, filtering took 214 to 50. Lawson reports the opposite ranking of the two remedies for other probe designs. The ice water is itself calculated from the images with a mass rule, so it is no outside check.

<a id="theory-10.22.2-p21"></a>
Which row is right? The table cannot tell us. A lone fragment has no close neighbor and is kept. Two whole crystals can be close by chance and are rejected. A blurred image can break into pieces that look like a cluster [[8]](#arrival "Korolev & Field (2015) · §§3.1 and 3.3, p. 764, and §§3.5–3.6, p. 765 · Chance neighbors, single fragments, diffraction fringes and fragmented out-of-focus images.").

<a id="theory-10.22.2-p22"></a>
How many intact particles would the rule reject by chance? Suppose arrivals follow a Poisson process at a constant rate $R$, and software checks the original sequence and rejects any with a neighbor within a time $s$ on either side. A fraction $f=e^{-2Rs}$ survives. At 800 per second, a cutoff of 0.01 ms costs 1.6% of them, and 0.1 ms costs 15%. Clustering in the cloud breaks this calculation. It also makes the counting limits above too narrow.

<details class="theory-proof">
<summary>Show full derivation · Whole crystals lost to a closeness rule</summary>

<a id="theory-10.22.2-p23"></a>
For random arrivals, the chance that no particle comes during a time $s$ is $e^{-Rs}$ [[8]](#arrival "Korolev & Field (2015) · p. 764, Eq. 1 · Exponential distribution of the time between intact particles. The two-sided rule below is our derivation."). A particle survives if the interval before it and the interval after it are both empty. The two are independent, so multiply.

<a id="theory-10.22.2-eq5" tabindex="-1"></a>
[Equation 10.22.2.5](#theory-10.22.2-eq5) · Fraction of whole particles kept

$$
f=e^{-Rs}\times e^{-Rs}=e^{-2Rs} .
$$

<a id="theory-10.22.2-p24"></a>
Take $R=800$ s⁻¹ and $s=10^{-4}$ s. Then $2Rs=0.16$ and $f=0.852$. Here $R$ is the underlying rate of intact detections across all sizes, before rejection. For a steady Poisson stream of intact particles with known $R$, dividing by $f$ corrects the average loss away from the ends of the record. Do not apply it again to the corrected table. It cannot remove a fragment that passed the rule. The formula fails if particles are clustered in the cloud itself.

</details>

<a id="theory-10.22.2-p25"></a>
So report the crystal number with the tips, the cutoff and the result both with and without rejection. If the small shadows were fragments, they say nothing about [ice multiplying in the cloud](../clouds/mixed-phase-clouds.md#theory-6.3.4-p2).

### Air speed enters more than once

<a id="theory-10.22.2-p26"></a>
A speed error reaches water by up to three routes. It always changes the air volume. It can also stretch the image, and the stretched diameter can then change the effective area. Suppose the assumed speed is 10% too high while counts and live time are right. At fixed area the volume is 10% too large, so number is reported at 1/1.1, or 91%, of its true value. Water depends on how each drop was sized. Every factor below is reported water divided by true water.

| How diameter is found | Effective area | Water, reported / true |
| --- | --- | ---: |
| From a pulse, unaffected by speed | Fixed | $1/1.1=0.91$ |
| From the shadow's area | Fixed | $1.1^{1.5}/1.1=1.05$ |
| From the along-flight length | Fixed | $1.1^3/1.1=1.21$ |
| From the length, true diameter 25 µm | Looked up from the stretched diameter | 1.00 |
| From the length, true diameter 500 µm | Looked up from the stretched diameter | 1.29 |

<a id="theory-10.22.2-p27"></a>
The last two rows use the one-view probe from the depth table, with the stretched diameter used for both depth and width. Its area is depth times usable width, and the width is 1.27 mm minus the diameter. At 25 µm the stretched drop seems visible through 1.21 times the depth, which almost cancels the 1.21. At 500 µm the depth already fills the gap, so only the width changes, from 0.77 to 0.72 mm. The factor becomes $1.21\times0.77/0.72=1.29$.

<a id="theory-10.22.2-p28"></a>
Now take our pass as the truth, keep its areas fixed and size the images by length. Pulse water is reported at 91% and image water at 121%. The total reads 0.171 g/m³ instead of 0.165, only 4% high. Two errors nearly cancel, for no good reason. In a cloud with pulse drops alone, the same mistake would make water read 9% low. State the speed used, where it was measured and how size was found. There is no single correction for water.

### Can a bulk sensor check the water estimate?

<a id="theory-10.22.2-p29"></a>
A *bulk* sensor measures water without sizing drops. The common type is a heated wire. Drops hit it and evaporate, and the extra power needed to keep it hot gives the water content. It uses no counts and no diameters, so it can test $L$. It cannot test $N$, because many combinations of count and size hold the same water. The wire has its own losses, and its volume of air also depends on speed, so a shared speed error can hide in the ratio. Ask three things of each comparison below. Did both instruments cover the same sizes? What could each one miss? Was one of them adjusted to match the other?

<a id="theory-10.22.2-p30"></a>
Here is a measured case. On 29 March 2008 an aircraft crossed liquid clouds warmer than 0 °C, with no precipitation. Lance and colleagues compared, second by second, the water from a Cloud Droplet Probe with a King hot wire on the same aircraft. They divided the difference (probe minus wire) by the wire reading. For the liquid clouds their fitted line is $-10.07+0.247\,N$ in percent, where $N$ is the measured number of drops per cm³ [[2]](#lance "Lance et al. (2010) · p. 1693, Eq. 4, for the definition, and p. 1696, §4.2.1 and Fig. 7 · Liquid-only fit of water-content bias against measured droplet concentration.").

| Drops per cm³ | Arithmetic | Probe above wire | Probe / wire |
| ---: | --- | ---: | ---: |
| 217, the liquid-cloud mean | −10.07 + 0.247 × 217 | 44% | 1.44 |
| 300 | −10.07 + 0.247 × 300 | 64% | 1.64 |

<a id="theory-10.22.2-p31"></a>
These are values of the fitted line. Individual seconds scatter widely around it. Could coincidence explain the rise? In the authors’ simulations it raised the volume mean diameter by up to 60% and, in a patchy cloud at 400 drops per cm³, hid up to half the drops [[2]](#lance "Lance et al. (2010) · pp. 1699–1700, Figs. 12–13 · Simulated upper values of oversizing and undercounting at a prescribed 400 droplets per cm³."). That makes it a plausible cause, not a proven one. At 217 drops per cm³, reading every diameter 13% too large would also give a 44% excess, although a constant sizing error would not by itself grow with number. The wire can read low too. It misses some drops below 5 µm, and drops above about 40 µm can splash [[2]](#lance "Lance et al. (2010) · pp. 1684–1685 · Collection of small droplets and splattering of large ones.").

<a id="theory-10.22.2-p32"></a>
Would that line correct our large drop? No. The probe stopped at 50 µm, a tenth of the size we need, and the fit leaves out wire readings below 0.1 g/m³. Speed was uncertain as well. Two pitot tubes near the probes read 12 and 18 m/s below the aircraft speed used for the counts, which averaged about 125 m/s over the campaign. The authors treated those gaps as measurement bias and put the uncertainty in drop concentration at about 20% [[2]](#lance "Lance et al. (2010) · Table 1, p. 1685, for the size range and the 0.1 g m⁻³ limit, and §2.5.7, p. 1688, for air speed and uncertainty."). Because the wire uses speed too, that 20% does not carry over to the ratio. Nor does a better probe settle the matter. A later one, modified to reduce coincidence, still averaged 19.6% above a different wire, mostly in supercooled clouds [[9]](#faber "Faber et al. (2018) · p. 3655 · Comparison with a Nevzorov wire after installation of a pinhole."). Neither comparison gives a general correction.

<a id="theory-10.22.2-p33"></a>
In flight, speed, drop size and cloud all change together. Can a tunnel, where speed is set, isolate its effect? In one tunnel with liquid drops, a compact evaporating probe plotted against a hot wire gave a slope of 1.19 at 51 m/s and 1.14 at 103 m/s, with 95% intervals of 1.08 to 1.30 and 1.09 to 1.20 [[10]](#davison "Davison et al. (2017) · pp. 4–5, Table 1 · Probe positions, the expected limit on the difference in water between them, and slopes of the compact isokinetic probe against a multi-wire probe in liquid water at 51 and 103 m/s."). The slopes differ by 0.05. The overlap alone cannot tell us whether speed mattered. The two probes also sat 38 cm apart. The tunnel's calibration indicates that water at the two places should differ by less than 10%. That is an upper limit, not a measured difference. To isolate speed, check the water at each position and test the slope difference directly.

### When agreement was built in

<a id="theory-10.22.2-p34"></a>
Ice looks better at first. In two mostly glaciated clouds at about 100 m/s, Korolev and Strapp compared the mass of imaged crystals per volume with a Nevzorov probe. One heated sensor collects total water. The other responds mainly to liquid but also picks up some ice. With the responses assumed in that study, ice water was 0.99 times the difference (total reading minus liquid reading). The slopes of image estimates against that estimate were 0.98 and 1.02 [[11]](#korolev "Korolev & Strapp (2002) · p. 3 for speed and Eq. 9, p. 5, Fig. 5, and p. 6, Fig. 7 · Fits of image-derived ice water against the Nevzorov probe in two mostly glaciated clouds."). Is that better evidence than the 44% gap for liquid?

<a id="theory-10.22.2-p35"></a>
No. The authors chose the mass rule to match the wire. Below 100 µm they assumed ice spheres. Above 100 µm they took the length of the box around the image, measured parallel to the detector row, raised it to the power 1.9 and multiplied by a coefficient $a$. For mass in grams and length in micrometers, $a$ was $4\times10^{-11}$ in the first cloud and had to be lowered to $3\times10^{-11}$ in the second. They conclude that no universal pair of constants exists, and that each case must be fitted to a bulk measurement [[11]](#korolev "Korolev & Strapp (2002) · p. 4, Eq. 11, pp. 5–7, and conclusions 2 and 3, p. 7 · Case-by-case choice of the mass coefficient. The paper prints no units for it. We infer grams and micrometers from its coefficient for ice spheres.").

<a id="theory-10.22.2-p36"></a>
What if the first value had been kept for the second cloud? If crystals above 100 µm supplied all the image mass at every point, each estimate would grow by 4/3 and the slope would become $1.02\times4/3=1.36$. Holding most of the mass *on average* is not enough. Suppose the large crystals gave the same mass at every point and only the small ones varied. Raising $a$ would then lift every point equally. With a freely fitted intercept, only that intercept would move. The slope would stay at 1.02. So a slope near one need not mean that the coefficient, or the total, is right. The correlations printed in the figures, 0.94 and 0.88, show only that the two estimates tended to rise and fall together.

<a id="theory-10.22.2-p37"></a>
Can ice escape the sensor? Tunnel video showed ice bouncing out of the original Nevzorov cone. A later flight comparison found it read about one third as much as three other estimates when the largest particles were at most 4 mm [[12]](#cone "Korolev et al. (2013) · Abstract only · Tunnel video, original and modified cones, flight comparison and 4 mm limit."). That finding warns against treating the wire as truth. It does not give a correction for either earlier cloud.

<a id="theory-10.22.2-p38"></a>
Even at similar speeds, the ratio between instruments can change. Chen and colleagues flew a different hot wire beside an evaporating probe designed to take in nearly all the ice, at about 200 m/s in both 2018 and 2022. They kept data colder than −25 °C and averaged the wire-to-evaporator ratio in bins of evaporator reading 0.2 g/m³ wide. We read two bins from their plot by eye [[13]](#chen "Chen et al. (2024) · pp. 7–8 and Fig. 5, p. 8 · Binned mean ratio of the wing hot wire to the isokinetic evaporator in glaciated cloud. Bars are one standard deviation.").

| Evaporator reading (g/m³) | Mean ratio, 2018 | Mean ratio, 2022 |
| --- | ---: | ---: |
| 0.1 to 0.3 | about 0.65 | about 0.41 |
| 0.9 to 1.1 | about 0.52 | about 0.40 |

<a id="theory-10.22.2-p39"></a>
The gap between campaigns shrinks from about 0.24 to 0.12. The plotted bars show one standard deviation of the ratio, not the uncertainty of its mean. In the first bin the two campaigns' bars overlap slightly. Single readings vary widely. Knowing that an aircraft flew near 200 m/s does not tell us which ratio to expect. To test a mass rule, fix it with one set of clouds and predict another.

### Which claim can you defend?

<a id="theory-10.22.2-p40"></a>
Take any flight record and find the claim you want to make. Each needs its own evidence.

| Claim | What it rests on | What can break it | What would test it |
| --- | --- | --- | --- |
| Drops per volume | Accepted counts and the live air searched, over stated sizes. In our pass, mostly small pulses | Coincidence, wrong sampled area, sizes not covered | A second counter in the same cloud, over the same sizes |
| Ice crystals per volume | Accepted images labeled as ice and the live air searched, over stated sizes | Fragments, blur, unresolved phase | Both views, and results with and without rejection |
| Liquid water | Cubes of diameter, often from few large drops | One missed or mislabeled image | A bulk sensor in the same air, time, phase and size range |
| Ice water | A mass rule for crystals | A rule fitted to the check itself | A rule fixed beforehand, and a bulk sensor known to keep ice |

<a id="theory-10.22.2-p41"></a>
Which drops and ice crystals contribute to each moment? In our pass the 10 and 20 µm drops set number and nearly all of the projected area. One 500 µm drop supplied more water than any other class. If it was ice, it belonged to no liquid moment. Another cloud can reverse these roles. If every drop were 100 µm across, images would carry the number too. And if a drop was too large, too blurred to be accepted or too rare to appear, it contributed to none of our totals, whatever it did in the cloud.

> A count becomes a concentration only after division by the air searched at that size. State which sizes and phases carry the number and which carry the water, and how many events stand behind each. Agreement in water does not check the number, and matching the sensor used to fit a mass rule does not independently test that rule.

<a id="theory-10.22.2-p42"></a>
Four measurements now surround one cloud, and each answers its own question. [How much does a particle grow in humid air](hygroscopic-growth.md)? That is measured below saturation. [How many would become drops at a chosen supersaturation](ccn-counters.md)? The cloud chooses its own, and mixing, [collisions](../clouds/droplet-spectra-warm-rain.md#theory-6.2.4-p1) and evaporation then change the drops. [How many could start ice by a chosen temperature](ice-nucleating-particles.md)? The cloud may never test them all, and ice can also arrive from above or multiply. How many drops and crystals are there now, and how much water do they hold? The probe answers that for the thin line of air it crossed. If the predicted and observed numbers disagree, all four measurements can still be right. Before asking which one failed, ask what happened to the air between them. Then ask which drop you did not see. In Part IV we collect light from many particles together. [Which particles contribute most to the scattering](nephelometers.md#theory-10.23-p1)? Return to the [Part III reading routes](../parts/part-ii/index.md) or the [Part III index](../parts/part-ii/subject-index.md).

## Sources

<a id="caps"></a>
[1] L. Goldberger (2020). *Cloud, Aerosol, and Precipitation Spectrometer (CAPS) Instrument Handbook*. DOE/SC-ARM-TR-246, U.S. Department of Energy, Atmospheric Radiation Measurement user facility. [Open the handbook](https://www.osti.gov/servlets/purl/3018466). §7.2.1, p. 5, and §9.0, p. 8. Return to [the water calibration](#theory-10.22.1-p2) or [the polarization rule](#theory-10.22.1-p19).

<a id="lance"></a>
[2] S. Lance, C. A. Brock, D. Rogers and J. A. Gordon (2010). “Water droplet calibration of the Cloud Droplet Probe (CDP) and in-flight performance in liquid, ice and mixed-phase clouds during ARCPAC.” *Atmospheric Measurement Techniques* 3, 1683–1706. [doi:10.5194/amt-3-1683-2010](https://doi.org/10.5194/amt-3-1683-2010). Pp. 1683–1685, 1688, 1692, 1693, 1696 and 1699–1700. Return to [water calibration](#theory-10.22.1-p3), [coincidence](#theory-10.22.1-p4), [doubled light](#theory-10.22.1-p5), [the comparison with a hot wire](#theory-10.22.2-p30), [its possible causes](#theory-10.22.2-p31) or [its limits](#theory-10.22.2-p32).

<a id="stereo"></a>
[3] S. Glienke and F. Mei (2019). *Two-Dimensional Stereo (2D-S) Probe Instrument Handbook*. DOE/SC-ARM-TR-233, U.S. Department of Energy, Atmospheric Radiation Measurement user facility. [Open the handbook](https://www.osti.gov/servlets/purl/1597436). §§7.2–7.3, p. 6. Return to [the image range](#theory-10.22.1-p7) or [blurred shadows](#theory-10.22.1-p8).

<a id="lawson"></a>
[4] R. P. Lawson, D. O'Connor, P. Zmarzly, K. Weaver, B. Baker, Q. Mo and H. Jonsson (2006). “The 2D-S (Stereo) Probe: Design and Preliminary Tests of a New Airborne, High-Speed, High-Resolution Particle Imaging Probe.” *Journal of Atmospheric and Oceanic Technology* 23, 1462–1477. [doi:10.1175/JTECH1927.1](https://doi.org/10.1175/JTECH1927.1). P. 1463, Eq. 1. Return to [the detectable depth](#theory-10.22.1-p9) or [the focus constant](#theory-10.22.1-p10).

<a id="oshea"></a>
[5] S. O'Shea, J. Crosier, J. Dorsey and coauthors (2021). “Characterising optical array particle imaging probes: implications for small-ice-crystal observations.” *Atmospheric Measurement Techniques* 14, 1917–1939. [doi:10.5194/amt-14-1917-2021](https://doi.org/10.5194/amt-14-1917-2021). P. 1929, Eq. 5, p. 1931, Fig. 16, and p. 1934, Fig. 18. Return to [the effective area, in the first derivation](#theory-10.22.1-p12), [the simulated blur](#theory-10.22.1-p16) or [the liquid cloud](#theory-10.22.1-p17).

<a id="zenker"></a>
[6] J. Zenker, K. N. Collier, G. Xu and coauthors (2017). “Using depolarization to quantify ice nucleating particle concentrations: a new method.” *Atmospheric Measurement Techniques* 10, 4639–4657. [doi:10.5194/amt-10-4639-2017](https://doi.org/10.5194/amt-10-4639-2017). P. 4646, Fig. 3. [Return to ice or liquid](#theory-10.22.1-p19).

<a id="shatter"></a>
[7] R. P. Lawson (2011). “Effects of ice particles shattering on the 2D-S probe.” *Atmospheric Measurement Techniques* 4, 1361–1381. [doi:10.5194/amt-4-1361-2011](https://doi.org/10.5194/amt-4-1361-2011). Pp. 1365–1367, Fig. 6, and pp. 1374–1375 and 1379. [Return to the two probes](#theory-10.22.2-p19).

<a id="arrival"></a>
[8] A. Korolev and P. R. Field (2015). “Assessment of the performance of the inter-arrival time algorithm to identify ice shattering artifacts in cloud particle probe measurements.” *Atmospheric Measurement Techniques* 8, 761–777. [doi:10.5194/amt-8-761-2015](https://doi.org/10.5194/amt-8-761-2015). Pp. 764–765 and Eq. 1. Return to [the limits of rejection](#theory-10.22.2-p21) or [random arrivals, in the last derivation](#theory-10.22.2-p23).

<a id="faber"></a>
[9] S. Faber, J. R. French and R. Jackson (2018). “Laboratory and in-flight evaluation of measurement uncertainties from a commercial Cloud Droplet Probe (CDP).” *Atmospheric Measurement Techniques* 11, 3645–3659. [doi:10.5194/amt-11-3645-2018](https://doi.org/10.5194/amt-11-3645-2018). P. 3655. [Return to the comparison](#theory-10.22.2-p32).

<a id="davison"></a>
[10] C. R. Davison, C. Landreville and T. P. Ratvasky (2017). “Validation of a Compact Isokinetic Total Water Content Probe for Wind Tunnel Characterization at NASA Glenn Icing Research Tunnel and at NRC Ice Crystal Tunnel.” AIAA Aviation Forum. [Open the NASA record](https://ntrs.nasa.gov/citations/20170006540). Pp. 4–5, Table 1. [Return to the tunnel test](#theory-10.22.2-p33).

<a id="korolev"></a>
[11] A. V. Korolev and J. W. Strapp (2002). “Accuracy of Measurements of Cloud Ice Water Content by the Nevzorov Probe.” AIAA 2002-0679 (article header), 40th Aerospace Sciences Meeting, Reno. [Open the paper](https://archive.eol.ucar.edu/homes/dcrogers/C130/Probes/Nevzorov/IWC_AIAA.pdf). Pp. 3–7, Eqs. 9 and 11 and Figs. 5 and 7, by printed page. The units of the mass coefficient are our inference. Return to [the two slopes](#theory-10.22.2-p34) or [the fitted mass rule](#theory-10.22.2-p35).

<a id="cone"></a>
[12] A. Korolev, J. W. Strapp, G. A. Isaac and E. Emery (2013). “Improved Airborne Hot-Wire Measurements of Ice Water Content in Clouds.” *Journal of Atmospheric and Oceanic Technology* 30, 2121–2131. [doi:10.1175/JTECH-D-13-00007.1](https://doi.org/10.1175/JTECH-D-13-00007.1). Abstract only. [Return to ice bouncing out](#theory-10.22.2-p37).

<a id="chen"></a>
[13] R.-C. Chen, T. P. Ratvasky, J. W. Strapp and L. E. Lilie (2024). “Analysis of Hot-Wire Probe Ice Water Content Measurements in High Ice Water Content Conditions.” AIAA Aviation Forum. [Open the NASA record](https://ntrs.nasa.gov/citations/20240007359). Pp. 7–8, Fig. 5. The ratios are our readings from the plot. [Return to the two campaigns](#theory-10.22.2-p38).

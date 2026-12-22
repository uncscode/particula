# When a coating hides the main absorber

A shell adds an organic signal even on a ray through the center of a soot inclusion. It can also focus light into that inclusion. Those two effects make it possible for a map to lose its last soot label while the core still absorbs most of the light. We tested this explanation from [Sharpe et al., pages 29825–29826](https://doi.org/10.1021/acs.analchem.6c04225) on particles with known geometry.

## How much soot must lie along the ray?

We used two [supplementary spectra](https://doi.org/10.1021/acs.analchem.6c04225.s001), diesel S9 and the pyrolysis-oil proxy S31, as shapes for the carbon-edge absorption. Each fitted trace has unit jump from 278 to 320 eV. Let $q$ be the ratio of soot to organic edge jump per unit path. For a narrow beam through soot length $L_s$ and organic length $L_b$, the fraction of the carbon jump from soot is

$$
x=\frac{q L_s}{q L_s+L_b}.
$$

For an ideal concentric sphere, the central ray spends a fraction $f^{1/3}$ of its path in the core, where $f$ is the core volume fraction. Averaging optical depth over the disk gives a length fraction $f$. These limits differ even without measurement noise.

We mixed the two spectral shapes in proportion to their optical depths. With the full maximum as divisor, a narrow ray first passed both the aromatic and [Soot Index](bands.md) thresholds at $x=0.717$. At $q=2$, this requires 55.8% of the particle volume in a disk average of optical depths, or 17.4% for an ideal central ray. Both estimates are conditional on the chosen spectra.

A real beam averages transmitted photons. With a normalized beam profile $G$, the apparent optical depth at a scan position is

$$
D_{\rm beam}(E)=-\log\!\left[G*\exp(-D(E))\right].
$$

We set a 35 nm pitch and a Gaussian full width at half maximum of 35 nm. A 200 nm path in pure host has an assumed jump of 0.5 and zero pre-edge background. The [projection calculation](../../../../studies/sharpe-soot/visibility.py) integrates the circular Gaussian over chords, splitting the radial integral at the core boundary. Increasing the quadrature from 32 to 128 nodes changed the three centered thresholds below by less than 0.0001 in volume fraction.

| Index divisor | Maximum SI at 10% core | Sites above threshold out of 29 | First central crossing by core volume |
|---|---:|---:|---:|
| Full spectral maximum | 0.0817 | 0 | 20.39% |
| Maximum of the four bands | 0.0990 | 0 | 10.32% |
| Carbon jump | 0.1354 | 1 | 4.58% |

We required a jump of at least 0.05 and the conventional graphite screen. The center scored 0.499 on that screen. The middle row misses by only 0.001. Even a beam of vanishing width would give SI about 0.107 there. We allowed a single positive site to count as detection and imposed no spatial filter. These are thresholds on noiseless synthetic images. Noise can add positive sites or remove them.

The jump ratio was a design variable. For $q=1,2,3$, the centered full-maximum thresholds were 39.3%, 20.4% and 12.8%. Offsetting the $q=2$ center by half a pitch in both directions raised its threshold to 25.6%. A chemical calibration and a beam measurement are therefore necessary to transfer the [threshold plot](index.md) to a sample.

## A detection limit needs a calibration

A change of divisor calls for a new cutoff. We minimized the number of disagreements with the 37 Figure 3 area labels, using the reconstructed SI alone. Each gap between successive scores gives one possible split. We used the midpoint of the widest gap with the fewest errors, then checked **every tied gap**. We reapplied the aromatic screen on the model sphere.

| Divisor | Midpoint cutoffs | Central crossings at those cutoffs | Errors on 37 spectra | Errors with each source group held out in turn |
|---|---:|---:|---:|---:|
| Full peak | 0.0799 | 9.34% | 1 | 3 |
| Four bands | 0.0932 or 0.1415 | 8.34% or 37.5% | 2 | 5 |
| Jump | 0.1338 or 0.1895 | 9.66% or 31.1% | 2 | 5 |

The leave-out calculation uses the widest gap rule. The ten source groups are exploratory and uneven in size. The same midpoints minimized disagreements with the 28 matched published SI decisions. Omitting both source families used to make the model sphere moved the four-band and jump cutoffs above even the pure diesel score. Neither then detected that soot at any tested fraction.

![Equally accurate thresholds give distinct crossings for a central core. Counting a single hit among 29 noisy sites flags 58% of soot-free simulations.](../../../images/sharpe-soot/calibration.webp)

*Top, the end points of each bar are the limiting crossings as the cutoff moves through a gap between reference scores. The dots use the midpoint of the score gap. The dotted line marks a 10% core. Bottom, 5,000 count simulations per bar with the noisy maximum and a fixed cutoff of 0.1.*

The full-peak score of 0.0817 lies inside the optimal gap of 0.0748–0.0851. Its ends give crossings of 7.66% and 11.40%. Omitting S17 moves the midpoint crossing to 6.78%. Omitting S12 moves it to 28.2%. A second reading of S12’s plotted green trace gave 0.085, but its matched journal marker gives 0.127. Substituting just that marker moves the crossing to 21.3%. Neither the exact calibration nor a universal detection limit follows from the figure.

We also changed the X-ray spectra at fixed geometry and held the optical inputs constant. With the original cutoff of 0.1 and full-peak normalization, 106 of the 192 combinations of eight soot and 24 brown carbon spectra gave no positive sites at 10% core volume. With the same cutoff the four-band divisor missed 86 of 192 and the jump missed 56. With full-peak normalization the diesel reference gave no label for 21 of 24 hosts, hexane only five. S31 obscured three of eight soot references. The [pair table](data.md) includes all combinations. This exchange of spectral shapes is a sensitivity test without an assumption that the corresponding real materials have identical optical properties.

### What counts as a detection in a noisy image?

For the same 29 positions we generated Poisson transmission counts at 1,024, 4,096 and 16,384 expected blank counts per band. We shared a 100-site blank, added half a count before taking logarithms and subtracted the pre-edge value. Each site still had to pass the jump floor, positivity and aromatic tests. To estimate a noisy maximum we used 98 distinct energies, combining the four bands with Table S2. We read its descending “287 to 284” as 278 to 284 eV for the stated 13 points. The compact tables also compare a known noiseless peak, four-band peak and jump.

With the center unknown, a single positive site barely distinguished a 10% core from none. At 4,096 counts the noisy peak and fixed cutoff gave at least one positive site in 57.9% of host-only runs and 67.0% of runs with a 10% core. Requiring three positive sites reduced those rates to 4.5% and 8.4%. The independent center alone gave 0 of 5,000 and 17.1%. With the recalibrated midpoint it gave 0.1% and 49.7%. These are design calculations with a known center, equal exposure per band and no spatial cleanup. The scan and sparse designs consume different total counts. Real registration errors and damage would require additional controls.

The simulations do not describe the noise of the published experiment. For the soot-free sphere we counted 0.835 positives per 29 positions, or 2.88% per position. In the [published proxy image](maps.md) zero of 1,526 aromatic-screened sites were positive. Treating those trials as independent and interchangeable would give a one-sided 95% upper limit of $1-0.05^{1/1526}=0.196\%$. The two denominators differ. Adjacent sites can share errors and spatial filtering, and the thickness, exposure and processing of the proxy are unknown. We would reject the simulation as an error model for that image.

### Would the coating keep its shape on the substrate?

Consider a limiting geometry after collection. Keep the 92.83 nm solid core resting on the substrate. Spread the same organic volume into a flat layer of radius 200 nm around it. If $r$ is the core radius, the film height $h$ in nm satisfies

$$
\pi 200^2 h-\pi h^2(r-h/3)=0.9\,(4\pi/3)\,100^3.
$$

The second term removes the submerged spherical cap. The layer is only 30.86 nm high. An ideal vertical ray through the center would encounter pure soot and pass the index threshold. This calculation assumes no wetting film on the exposed core and a pencil beam. It illustrates why height or a second view matters when transferring the spherical model to a collected particle. The optical calculation below concerns the airborne sphere.

## Which phase dissipates the power?

We used a dry sphere in air and separate optical inputs. Our reference soot has $m=1.95+0.79i$ from the high end of [Bond and Bergstrom](https://doi.org/10.1080/02786820500421521). The organic host has $m=1.49+0.056i(550\,\mathrm{nm}/\lambda)^{0.49}$ from a [Richland wildfire sample](https://doi.org/10.1038/s41467-024-54506-5). We assigned those optical constants independently of S9 and S31. No paired measurements establish that these materials share those properties.

For a 200 nm particle with a 92.83 nm core, we calculated total absorption from extinction minus scattering. We calculated absorption **inside the core** from the inward time-averaged electromagnetic energy flux through its surface. Replacing the core with organic material changes the field throughout the particle, so the difference between two particle cross sections cannot measure the core's dissipation.

| Wavelength | Particle absorption, µm² | Core absorption, µm² | Core share | Particle / all-organic absorption |
|---|---:|---:|---:|---:|
| 450 nm | 0.01835 | 0.01101 | 60.0% | 2.12 |
| 550 nm | 0.01376 | 0.00858 | 62.3% | 2.32 |
| 660 nm | 0.01031 | 0.00652 | 63.2% | 2.44 |
| 870 nm | 0.00651 | 0.00420 | 64.5% | 2.56 |

The all-organic comparison holds outer size and number constant and changes composition. Its 2.56 ratio uses a 200 nm organic sphere as denominator. The [coating experiment](closure.md) instead uses a bare seed. For a fixed inventory we put the same 10% volume of soot in four locations. The external mixture uses one pure soot sphere per nine organic spheres, all at 200 nm. The dispersed case uses Maxwell–Garnett mixing for small spherical inclusions. We used their electrostatic local field to partition the effective dielectric loss and verified that the two phase losses sum to the total.

| Location of the same soot volume | Soot share, 450 nm | Soot share, 870 nm |
|---|---:|---:|
| Central core | 60.0% | 64.5% |
| Outer layer | 55.9% | 64.1% |
| Dispersed inclusions | 53.6% | 61.6% |
| Separate particles | 39.4% | 59.1% |

At 450 nm moving soot into separate particles reverses the majority. At 870 nm it stays with soot in all four arrangements. Replacing the soot index with [$1.76+0.63i$](https://doi.org/10.1029/2022JD037169) leaves the central core at 55.3% and 61.1%. Assigning the host the [450 °C nanochar fit](controls.md) instead reduces the reference core shares to 19.3% and 39.5%. The darker host nearly removes the blue absorption contrast with the all-host particle, reducing the ratio to 1.08.

### Numerical checks

[Particula](../../../guide/optics/sphere-scattering.md) supplies the homogeneous-sphere efficiencies and cross sections. The study's [two-layer calculation](../../../../studies/sharpe-soot/optics.py) matches the electric and magnetic partial waves at both interfaces. For an inner radial field $U$ and its continuous scaled derivative $Y=wU$, the inward term is $\operatorname{Im}(U Y^*)=-\operatorname{Im}(w)|U|^2$. We sum both polarizations with weights $2(2\ell+1)/(\pi d/\lambda)^2$ and multiply by projected area.

[Checks on 168 geometries per test](../../../../studies/sharpe-soot/dissipation.py) include equal materials, a lossless core or shell, an air shell and extra partial waves. Independent discrete dipole calculations with 48 cells across the diameter recovered the core shares within 0.001 at both wavelengths after allowing for the realized volume. The 3.45 nm outer soot layer was harder. Even 112 cells left differences of 0.019 and 0.018 in share. We used the exact spherical solution for that layer. [Aggregates](geometry.md) test a different limitation of a sphere.

## An independent coating experiment checks the scale

[Schnaiter et al., experiment 4](https://doi.org/10.1029/2005JD006046) measured the enhancement of diesel soot absorption after coating. We compared their Figure 9 maxima with a single approximation to the late size distribution. We used their revised diesel indices, a transparent shell with index 1.5, the optically fitted 169 nm core, a lognormal number median of 425 nm and assumed geometric standard deviation 1.2. We truncated the distribution below the seed size.

At 450, 550 and 700 nm the calculated coated-to-bare ratios were **1.83, 1.87 and 2.17**. The reported maxima were 1.80 ± 0.23, 2.00 ± 0.18 and 2.10 ± 0.44. This checks the scale of enhancement only. The fitted core differs from the 144 nm compact estimate, the three maxima need not coincide in time, and the authors report overprediction of absolute absorption.

Applying S9 and S31 hypothetically to a growing particle with that 169 nm core, the last full-maximum site disappeared between 295 and 300 nm at $q=2$. The predicted 550 nm enhancement was already 1.66 at 300 nm. The optical experiment used a different coating and supplied no such X-ray scan. A [separate imaging study](https://doi.org/10.1080/02786826.2013.772950) also reports difficulty resolving a core in coated particles.

## A laboratory test can use the gradient before thresholding

We compared a central core with the same material dispersed uniformly. On each fresh particle we used five inner and twelve outer sites, between 50 and 80 nm from the center for the outer group. We measured the inner excess in aromatic signal divided by carbon jump. We then compared that excess across paired core and dispersed preparations.

In 5,000 simulated sets of 16 pairs with random subpixel positions and 4,096 effective blank counts per site per band, a one-sided paired statistic above 2.371 detected the core in 99.9% of aligned trials. Detection exceeded 91% with a common quarter-site displacement or a common beam width of 30 or 40 nm. Identical dispersed controls passed in 1.5% of aligned trials, but a 2 nm difference in beam width raised that to 7.0%. Changing the host to S21 erased the signal. The [two contrasts useful on a large disk](maps.md) detected the smaller core in only 2.3% of trials at the same count level.

Use this test on known materials with a common beam and independently located centers. A radial gradient alone establishes neither soot identity nor its share of absorption. The [optical controls](closure.md) test those assumptions separately.

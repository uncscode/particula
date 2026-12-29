---
theorySection: true
theorySymbols:
  N: number-concentration@theory-10.2.1-p3
  i: bin-index@theory-10.2.1-p3
  y: local-raw-count@theory-10.2.1-p3
  f: local-charged-fraction@theory-10.2.1-p3
  V: local-sampled-air-volume@theory-10.2.1-p3
  k: local-optical-bin@theory-10.2.2-p7
  C: local-collected-cross-section@theory-10.2.2-p2
  n: local-real-refractive-index@theory-10.2.2-p2
  E: local-optical-edge@theory-10.2.2-p2
  g: local-matched-dry-diameter@theory-10.2.2-p2
  F: local-cumulative-concentration@theory-10.2.2-p5
  a: lower-edge@theory-10.2.4-p2
  b: upper-edge@theory-10.2.4-p2
  L: local-overlap-start@theory-10.2.4-p2
  U: local-overlap-end@theory-10.2.4-p2
  s: local-bin-share@theory-10.2.4-p2
description: Put a mobility spectrum and an optical spectrum on the same particles, predict a bin you have not looked at, and learn what their agreement can prove.
---

# 10.2 Electrical and optical sizing

<a id="theory-10.2"></a>
<a id="theory-10.2-fig1"></a>
![One group of dry particles splits into two parallel paths, one between charged plates and one through a focused light beam. Two bar charts share a row of size bins, and the tallest electrical bar sits one bin larger than the tallest optical bar.](../../images/electrical-optical/toc.svg)

<a id="theory-10.2-p1"></a>
Why do two counters report different mode diameters for the same dry air? Here the mode is the tallest bin after dividing concentration by bin width on a logarithmic scale. In our example, the mobility spectrum peaks at 250–300 nm and the optical spectrum at 200–250 nm. Both counters can be right. One assigns a size by electrical drift, the other by scattered light. We will find which particles each bin contains, then use the electrical counts to predict an optical concentration we have set aside.

## Knowledge graph

<a id="theory-10.2-fig2"></a>
<img src="../../images/electrical-optical/graph.svg" width="460" alt="The same dry spheres feed two responses. Charge and drag set the mobility edges and need a known charge. The light pulse sets the optical edges and needs a refractive index, because a sphere of index 1.45 gives a lower pulse than one of index 1.59 at the same size. At the center, both sets of edges lie on one axis of dry size. The mobility bin labeled 200 to 250 nanometers holds three dots. The optical bin with the same label runs from 229 to 323 nanometers and holds five, including a marked sphere of 268 nanometers. The three and five dots give different heights at equal reported width. A withheld optical bin tests the prediction." />

<a id="theory-10.2-p2"></a>
Follow the marked sphere among the seven dots. Its dry diameter of 268 nm puts it under the 250–300 nm mobility bracket, yet its pulse lands in the optical bin labeled 200–250 nm. That bin covers dry diameters from 229 to 323 nm when the calibration spheres have refractive index 1.59 and the sample has index 1.45. Compare the two bars at lower left. For the same reported width, five dots make a taller bar than three. The dots illustrate the rule. To predict the actual optical concentration, we need the mobility concentrations and both sets of edges.

<a id="theory-10.2.1"></a>
## 10.2.1 Mobility classification and counting

<a id="theory-10.2.1-p1"></a>
[Section 10.11](microscopy-morphology-and-particle-images.md#theory-10.11.2-p29) ended with two instruments that disagree about the same air. To see how that can happen, we invent a population and assume ideal selection and detection. It has 1000 dry, nonabsorbing spheres per cm³, spread as a lognormal with a median of 260 nm and a geometric standard deviation of 1.30. In other words, the natural log of diameter in nanometers is normally distributed with mean $\ln(260)$ and standard deviation $\ln(1.30)$. We keep only diameters from 100 to 600 nm. That leaves 999.1 cm⁻³, and we do not scale it back up.

<a id="theory-10.2.1-p2"></a>
A mobility sizer selects particles by how fast they drift in an electric field and then counts them. The result is a [mobility diameter](mobility-scans.md#theory-10.7.1-p3), the diameter of a sphere that would drift equally fast, once we have assumed a charge. For our dry spheres it equals the true diameter. In a real sample, “dry” is a condition to check. Guidelines for atmospheric mobility sizers keep the relative humidity below 40%, where the remaining water is expected to change the diameter by less than 5% [[1]](#wied "Wiedensohler et al. (2012) · pp. 661–662 · Humidity below 40% and expected diameter change below 5% for typical atmospheric particles.").

<a id="theory-10.2.1-p3"></a>
Let $N_i$ be the number concentration in bin $i$, in cm⁻³. A fraction $f$ of all particles in that bin carries one positive charge. The rest are neutral. Let the sizer sample an air volume $V$ in cm³ at the setting for each bin. The expected **raw count** $y_i$ is then $fVN_i$, and we recover the concentration by dividing.

<a id="theory-10.2.1-eq1"></a>
[Equation 10.2.1.1](#theory-10.2.1-eq1) · From counts to concentration

$$
N_i=\frac{y_i}{f\,V}.
$$

<a id="theory-10.2.1-p4"></a>
We set $f=0.2$ at every size. Each setting samples 1 cm³, selects its bin exactly and loses nothing. A real charger gives [a fraction that depends on size](../properties/electrical-mobility.md#theory-3.6.1-p2), and some particles carry two charges. [Section 10.7](mobility-scans.md#theory-10.7.2-p1) removes those from the count.

<a id="theory-10.2.1-p5"></a>
We use seven mobility bins to predict five optical bins. Each bin includes its lower edge and excludes its upper edge. A decade is a factor of ten in diameter. The width of the 200–250 nm bin is therefore $\log_{10}(250/200)=0.0969$ decades.

| Mobility bin (nm) | Expected raw count | Concentration (cm⁻³) | Width (decades) | Height (cm⁻³ per decade) |
| --- | ---: | ---: | ---: | ---: |
| 100–150 | 3.6 | 17.9 | 0.1761 | 102 |
| 150–200 | 28.1 | 140.6 | 0.1249 | 1126 |
| 200–250 | 56.4 | 281.9 | 0.0969 | 2909 |
| 250–300 | 53.3 | 266.7 | 0.0792 | **3368** |
| 300–400 | 48.5 | 242.4 | 0.1249 | 1940 |
| 400–500 | 8.8 | 44.0 | 0.0969 | 454 |
| 500–600 | 1.1 | 5.6 | 0.0792 | 71 |

<a id="theory-10.2.1-p6"></a>
Which bin is the peak? By count it is 200–250 nm. To compare bins of unequal width, divide each concentration by its [width in decades](../properties/size-distributions.md#theory-3.1.3-eq1), $\log_{10}$ of the upper edge over the lower. The 250–300 nm bin is narrower, and it becomes the tallest. In this section, the *mode* is the tallest bin per decade.

### Would one scan show this peak?

<a id="theory-10.2.1-p7"></a>
One scan can put the peak in the right bin, but the separation is less than one standard deviation. If counts at separate settings are independent Poisson variables, 56.4 counts carry a standard deviation of 7.5. Dividing by the charged fraction and sampled volume gives about 38 cm⁻³. Divide again by each bin’s width and add the two variances to compare heights. The two tallest heights differ by 459 cm⁻³ per decade, while the standard deviation of that difference is 602. At 100 cm³ per setting it falls to 60, and the peak stands clear. The table gives expectations over many scans. We use mobility concentrations corrected for charge and sample volume throughout. The optical counter samples the same population. Why does it put the peak elsewhere?

<a id="theory-10.2.2"></a>
## 10.2.2 Optical bins and humidity response

<a id="theory-10.2.2-p1"></a>
Take an ideal optical counter that records one pulse of scattered light per sphere. We calculate the expected concentration in each channel, without counting noise. It reports the size of the calibration sphere that would give [the same pulse](optical-counters-and-spectrometers.md#theory-10.10.1-eq3). If the particle has another refractive index, the label and the true diameter part ways, as they did for the [431 and 473 nm spheres](optical-counters-and-spectrometers.md#theory-10.10.1-p6). Now apply that idea to the edges of a bin.

<a id="theory-10.2.2-p2"></a>
Let $C(D,n)$ be the [scattering collected by the lens](optical-counters-and-spectrometers.md#theory-10.10.1-eq2) from a sphere of diameter $D$ and real refractive index $n$, expressed as an area. The counter was calibrated at index $n_{\text{cal}}$. An optical edge $E$ is therefore a pulse height in disguise. We want the dry diameter $g(E)$ of the sample sphere that gives that pulse.

<a id="theory-10.2.2-eq1"></a>
[Equation 10.2.2.1](#theory-10.2.2-eq1) · Dry diameter behind an optical edge

$$
C\big(g(E),n\big)=C(E,n_{\text{cal}}).
$$

<a id="theory-10.2.2-p3"></a>
We keep the light and lens of Section 10.10, with unpolarized light at 405 nm in air of index one and an ideal lens centered at 90° with half-angle 52°. The calibration index is 1.59 and our spheres have index 1.45. Both are chosen for the example. A 250 nm calibration sphere gives 14,782 nm². To give that much light, a sphere of index 1.45 must be 323.3 nm across. To repeat this step, run the [first code block in Section 10.10](optical-counters-and-spectrometers.md#theory-10.10.1-p12) and call `matching_diameters(collected_area(250, 1.59)[0], 1.45, 100, 650)`.

| Reported optical edge (nm) | 150 | 200 | 250 | 300 | 400 | 500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matching dry diameter (nm) | 167.573 | 229.363 | 323.272 | 368.346 | 499.580 | 582.557 |

<a id="theory-10.2.2-p4"></a>
The ratio of the two rows runs from 1.12 to 1.29, so no single factor converts one scale to the other. Each edge pulse must lie within the sample response range and have one match on the chosen rising branch. Both response curves rose at every step of a 0.1 nm grid from 60 to 704 nm, which covers the whole population. Beyond the [first peak near 709 nm](optical-counters-and-spectrometers.md#theory-10.10.1-p14) in the calibration curve, one pulse can have several calibration labels. If the sample curve turns back too, several dry intervals may feed one optical bin.

### How many particles fall in an optical bin?

<a id="theory-10.2.2-p5"></a>
Converting an edge moves no particles. A sphere reads between $E_1$ and $E_2$ exactly when its dry diameter lies between $g(E_1)$ and $g(E_2)$. Let $F(D)$ be the concentration of particles smaller than $D$. Subtracting its value at the two dry edges gives the concentration in the optical bin.

<a id="theory-10.2.2-eq2"></a>
[Equation 10.2.2.2](#theory-10.2.2-eq2) · Concentration between two optical edges

$$
N_{\text{opt}}(E_1,E_2)=F\big(g(E_2)\big)-F\big(g(E_1)\big).
$$

<details class="theory-proof">
<summary>Show full derivation · Why no particle is lost</summary>

<a id="theory-10.2.2-p6"></a>
Take both curves of $C$ to be continuous and strictly rising over the sizes in use. Every edge $E$ then has at most one partner $g(E)$, and a larger $E$ has a larger partner. A sphere of dry diameter $D$ gives a pulse at or above the lower edge when $C(D,n)\ge C(E_1,n_{\text{cal}})$. By [Equation 10.2.2.1](#theory-10.2.2-eq1) the right side equals $C(g(E_1),n)$. Since $C$ rises with diameter, this means $D\ge g(E_1)$. The same steps at the upper edge give $D<g(E_2)$.

<a id="theory-10.2.2-p7"></a>
Now add neighboring optical bins indexed by $k$. Each interior edge appears once with a plus sign and once with a minus sign, so it cancels.

<a id="theory-10.2.2-eq3" tabindex="-1"></a>
[Equation 10.2.2.3](#theory-10.2.2-eq3) · Sum over neighboring optical bins

$$
\begin{aligned}
\sum_k N_{\text{opt}}(E_k,E_{k+1})
&=\sum_k\Big[F\big(g(E_{k+1})\big)-F\big(g(E_k)\big)\Big]\\
&=F\big(g(E_{\text{last}})\big)-F\big(g(E_{\text{first}})\big).
\end{aligned}
$$

<a id="theory-10.2.2-p8"></a>
The sum depends only on the two outer edges. If they enclose the whole population, the total is the whole population. As a check, set $n=n_{\text{cal}}$. Then $g(E)=E$ and the optical concentrations equal the charge-corrected mobility concentrations on shared edges.

</details>

<a id="theory-10.2.2-p9"></a>
We can evaluate this difference because we know the whole lognormal distribution. A reader with only a mobility histogram has less information. We will set aside the optical 200–250 nm result and predict it from that histogram in [Section 10.2.4](#theory-10.2.4). Read mobility concentrations over the first column’s interval and optical concentrations over the second. Divide by the reported width in the first column to get the optical height. Keep the two outer mobility bins for the prediction even though only five labels appear here.

| Reported bin (nm) | Dry range for optical bin (nm) | Mobility (cm⁻³) | Optical (cm⁻³) | Optical height (cm⁻³ per decade) |
| --- | ---: | ---: | ---: | ---: |
| 150–200 | 167.6–229.4 | 140.6 | 269.3 | 2156 |
| 200–250 | 229.4–323.3 | 281.9 | held back | held back |
| 250–300 | 323.3–368.3 | 266.7 | 111.1 | 1403 |
| 300–400 | 368.3–499.6 | 242.4 | 85.7 | 686 |
| 400–500 | 499.6–582.6 | 44.0 | 5.3 | 55 |

<a id="theory-10.2.2-p10"></a>
Start with sample index 1.59. Every optical edge then matches its mobility label and both spectra coincide. Change only the sample index to 1.45. The counter now finds almost twice as many particles at 150–200 nm and far fewer above 250 nm. The missing bin spans 0.1490 decades of dry diameter but only 0.0969 reported decades. It also contains the median sphere. This compression multiplies its height per dry decade by 1.54. In contrast, the next interval expands from 0.0567 to 0.0792 decades, multiplying its height by 0.72. Before predicting its height, check three things that could change which particles reach it. Are the particles dry, is the scale right and how sharply does the counter sort them?

### What if the particles are damp?

<a id="theory-10.2.2-p11"></a>
Water uptake can enlarge a sphere and lower its refractive index. In the [worked example of Section 10.10](optical-counters-and-spectrometers.md#theory-10.10.2-p8), a 200 nm sphere with dry index 1.53 grows to 308 nm, a factor of 1.54. Mixing the dry material and water (index 1.34) by volume gives a wet index of 1.392. The optical diameter goes from 190 to only 229 nm. Dividing 229 nm by 1.54 would give 149 nm, well below the 190 nm that the dry sphere reads. A growth factor alone is therefore not a conversion between optical scales. Keep the dry diameter as the population coordinate. Use $C(D_{\text{wet}}(g(E)),n_{\text{wet}})$ on the left of [Equation 10.2.2.1](#theory-10.2.2-eq1).

<a id="theory-10.2.2-p12"></a>
Di Antonio and coauthors applied a growth factor to a real spectrum. An undried, low-cost optical counter stood beside a dried optical spectrometer in Cambridge. They divided each wet edge by an assumed growth factor, kept the counts and shared them back onto the original bins. For the winter period, the slope of the low-cost PM₂.₅ mass against the reference fell from 4.59 to 1.43 [[2]](#antonio "Di Antonio et al. (2018) · Eqs. 6–8, pp. 6–7, and Table 6, p. 14 · Dry edge from wet edge and growth factor, unchanged counts, and winter regression slopes assuming ammonium sulfate."). The growth came from an assumed composition, the change in index was not treated, and both instruments use light. The result shows that humidity can matter a great deal. It does not show that the corrected diameters are right.

<a id="theory-10.2.2-p13"></a>
If you cannot dry both samples alike, measure humidity where each instrument sizes the particles. Our spheres stay dry from here on. Could calibration or limited resolution also shift the peak?

<a id="theory-10.2.3"></a>
## 10.2.3 Calibration and resolution

<a id="theory-10.2.3-p1"></a>
Two kinds of error can move a peak. A **scale error** shifts all the edges together. Limited **resolution** spreads particles of one size over several bins. Each needs its own test.

### How far off can the scale be?

<a id="theory-10.2.3-p2"></a>
Start with the mobility scale. For 200 nm latex spheres, one guideline allows ±3.5%, made up of 2.5% for the spheres and 1% for the sheath flow [[1]](#wied "Wiedensohler et al. (2012) · p. 667 · Tolerance for 200 nm latex as the sum of sphere size and sheath flow limits."). Apply that to our population. If every true diameter were 3.5% above its label, the 200–250 nm concentration would rise from 282 to 300 cm⁻³. If every true diameter were 3.5% below its label, multiplying the edges by 0.965 would give 260 cm⁻³. In both cases the mode stays at 250–300 nm.

<a id="theory-10.2.3-p3"></a>
The change of index does more. Our median sphere, 260 nm across, reads 222 nm on the optical scale, 15% low. Real counters show composition effects too. Brock and coauthors calibrated an optical counter with latex and with several materials selected by mobility. They report an earlier result from Kupc and coauthors. For a 1053 nm laser, diameter errors ranged from +4% to −10% relative to an ammonium sulfate scale [[3]](#brock "Brock et al. (2019) · §2.2, pp. 3082–3083, and p. 3088 · Calibration materials, laser wavelength and a shift of up to 10% in diameter for real indices from 1.44 to 1.58."). Our 15% belongs to our light, lens and indices.

<a id="theory-10.2.3-p4"></a>
In a laboratory test, a mobility classifier selected ammonium sulfate at 500 nm. A mobility sizer then gave 502 nm. One optical counter gave a mean of 483 nm and another gave 455 nm for its main mode [[4]](#mei "Mei et al. (2020) · Fig. 5, p. 10 · Geometric mean diameters for ammonium sulfate selected at 500 nm. The second optical value is for the main mode."). The authors assumed a dynamic shape factor of 1.07 for the sulfate. Shape, index and calibration can all contribute to these differences. Selecting your sample material by mobility lets you test how the two scales relate for that material.

### Can the counter tell two sizes apart?

<a id="theory-10.2.3-p5"></a>
A perfect scale is not enough. Send 1000 identical spheres of 268 nm through our optical counter. All belong in the 200–250 nm bin. Now suppose that noise in the pulses moves 10% of them into each neighboring bin. The counter reports 100, 800 and 100. The total is still 1000, yet the spectrum now seems to contain dry diameters from 168 to 368 nm. That width describes the instrument.

<a id="theory-10.2.3-p6"></a>
Even without pulse noise, a wide bin can hide a difference. Sousan and coauthors sent latex spheres of 0.83 and 1.0 µm to two optical counters. Both instruments put both sizes in the same peak bin [[5]](#sousan "Sousan et al. (2016) · author manuscript p. 7 · Peak bin with a midpoint of 0.9 µm for both latex sizes in both counters."). From the peak bin alone, those two sizes are one.

<a id="theory-10.2.3-p7"></a>
To measure the spread, send particles much narrower than a bin and record the fraction that lands in each one. Do this at several sizes. Then apply those fractions to the *predicted* spectrum before comparing it with the measured one. If the spread is wider than the bins, narrower bins will not bring back the detail. With the edges matched and both errors understood, we can fill in the blank.

<a id="theory-10.2.4"></a>
## 10.2.4 Overlapping ranges and consistency of bin widths

<a id="theory-10.2.4-p1"></a>
Return to the ideal counter with no spill. Can we predict its missing bin using only the mobility histogram and the matched edges? Its dry interval, 229.363–323.272 nm, cuts through two mobility bins and contains the entire 250–300 nm bin. Check coverage first. For example, the last optical channel reaches 582.557 nm dry. A mobility scan ending at 500 nm would leave most of that channel unknown. Before choosing a bin to withhold, ask [which extra channel could distinguish two fits](../climate/inverse-problems.md#theory-9.7.2-p27).

<a id="theory-10.2.4-p2"></a>
We have to guess how particles are arranged inside a cut bin. We spread them evenly in log diameter. Let source bin $i$ run from $a_i$ to $b_i$, and let $g_1=g(E_1)$ and $g_2=g(E_2)$ be the dry edges of the optical bin. The **share** $s_i$ is the part of the source bin's log width that lies inside. Write $L_i=\max(a_i,g_1)$ and $U_i=\min(b_i,g_2)$ for the candidate overlap limits. A disjoint bin contributes zero to the predicted concentration $N_{\text{split}}$.

<a id="theory-10.2.4-eq1"></a>
[Equation 10.2.4.1](#theory-10.2.4-eq1) · Share the concentration by log width

$$
\begin{aligned}
s_i&=\frac{\max(0,\log_{10}(U_i/L_i))}{\log_{10}(b_i/a_i)},\\
N_{\text{split}}&=\sum_i s_i N_i.
\end{aligned}
$$

| Mobility bin (nm) | Concentration (cm⁻³) | Part inside (nm) | Share | Predicted (cm⁻³) |
| --- | ---: | ---: | ---: | ---: |
| 200–250 | 281.9 | 229.363–250 | 0.386 | 108.9 |
| 250–300 | 266.7 | all | 1.000 | 266.7 |
| 300–400 | 242.4 | 300–323.272 | 0.260 | 63.0 |
| Sum | | | | **438.5** |

<a id="theory-10.2.4-p3"></a>
Adding the contributions before rounding gives 438.5 cm⁻³. We used the corrected mobility concentrations and an index fixed beforehand. Now look at the bin we held back. The known distribution gives **480.4 cm⁻³**. The prediction is 8.7% low. Without converting the edges, we would have predicted 281.9, which is 41% low.

<a id="theory-10.2.4-fig1"></a>
<img src="../../images/electrical-optical/modes.svg" width="420" alt="Step histogram of number per decade against reported diameter on a logarithmic axis from 150 to 500 nm. The solid mobility distribution, which equals the optical one at refractive index 1.59, is tallest at about 3370 per cubic centimeter in the 250–300 nm bin. The dashed optical distribution at index 1.45 is tallest at about 4960 in the 200–250 nm bin. It is higher than the mobility distribution below 250 nm and lower above. Hatching marks the limits of the displayed range." />

**Figure 10.2.4.1.** The same particles peak in different bins on two diameter scales. The solid line is the mobility spectrum. An optical counter would draw the same line if the spheres matched its calibration index of 1.59. The dashed line is the optical spectrum for index 1.45, with the held-back bin now shown at its exact height of 4957 cm⁻³ per decade. Markers show the tallest bin on each scale. Hatching marks sizes outside the five displayed bins. The mobility input continues on both sides. The same 480.4 cm⁻³ gives 3223 per dry decade or 4957 per reported decade. Compressing the interval raises the plotted height by a factor of 1.54. All values are calculated, without noise or loss of resolution.

### Why is the prediction low?

<a id="theory-10.2.4-p4"></a>
The edges are right, so the error comes from the guess about the cut bins. The population peaks near the middle of the optical bin and falls away on both sides. In the 200–250 nm mobility bin, particles crowd toward the upper end. The part above 229.4 nm holds 44.1% of them, not 38.6%. In the 300–400 nm bin they crowd toward the lower end. The part below 323.3 nm holds 36.9%, not 26.0%. Both guesses give away particles from the side facing the peak. They miss 15.4 and 26.6 cm⁻³, a total of 41.9 before rounding. The bin that lies wholly inside adds no error.

<a id="theory-10.2.4-p5"></a>
Where did the difference go? Of the five predicted bins, only 300–400 nm is high, by 32%. Some particles also cross the two outer boundaries. The split places 926.2 cm⁻³ inside the plotted range and 73.0 outside, compared with 951.9 inside and 47.2 outside for the known distribution. Both totals round to 999.1 cm⁻³ when calculated from the unrounded values. Narrower mobility bins help if the instrument resolves them and counts enough particles.

<details>
<summary>Run the calculation and compare the output</summary>

Particula’s `get_rebinned_number_spectrum` uses the same even split. It takes edges in m and the concentration in each bin in m⁻³, and returns concentrations. The dry edges are the matched values from [Equation 10.2.2.1](#theory-10.2.2-eq1), given here to three decimals. The source bins reach from 100 to 600 nm, because the last optical bin extends to 582.6 nm. The lower tail falls outside the optical range. Omitting the upper tail would cut off part of the last optical bin. The coverage check catches that mistake even when the measured total is conserved.

```python
from statistics import NormalDist

import numpy as np
from particula.particles import get_rebinned_number_spectrum

mobility_edges = np.array([100, 150, 200, 250, 300, 400, 500, 600])  # nm
optical_edges = np.array([150, 200, 250, 300, 400, 500])  # nm, as reported
dry_edges = np.array([167.573, 229.363, 323.272, 368.346, 499.580, 582.557])  # nm
log_diameter = NormalDist(np.log(260), np.log(1.30))


def concentration_between(edges):
    """Return the exact concentration (cm⁻³) between neighboring edges."""
    return 1000 * np.diff([log_diameter.cdf(np.log(edge)) for edge in edges])


mobility_concentration = concentration_between(mobility_edges)
if dry_edges[0] < mobility_edges[0] or dry_edges[-1] > mobility_edges[-1]:
    raise ValueError("The mobility scan does not cover the optical bins")
rebinned = get_rebinned_number_spectrum(
    mobility_concentration * 1e6,  # cm⁻³ to m⁻³
    mobility_edges * 1e-9,  # nm to m
    dry_edges * 1e-9,
)
predicted = rebinned.bin_number_density / 1e6
tails = (rebinned.below_range + rebinned.above_range) / 1e6
np.testing.assert_allclose(
    predicted.sum() + tails, mobility_concentration.sum(), rtol=0, atol=1e-9
)
exact = concentration_between(dry_edges)
exact_height = exact / np.diff(np.log10(optical_edges))

print("reported bin  predicted   exact  error  exact height")
print("        (nm)    (cm⁻³)  (cm⁻³)    (%)  (cm⁻³/decade)")
for i in range(5):
    error = 100 * (predicted[i] / exact[i] - 1)
    print(
        f"{optical_edges[i]:8d}–{optical_edges[i + 1]}"
        f"  {predicted[i]:9.1f}  {exact[i]:6.1f}  {error:5.1f}"
        f"  {exact_height[i]:12.0f}"
    )
```

```text
reported bin  predicted   exact  error  exact height
        (nm)    (cm⁻³)  (cm⁻³)    (%)  (cm⁻³/decade)
     150–200      259.6   269.3   -3.6          2156
     200–250      438.5   480.4   -8.7          4957
     250–300      110.0   111.1   -1.0          1403
     300–400      113.3    85.7   32.1           686
     400–500        4.9     5.3   -8.7            55
```

To test finer data, replace `mobility_edges` with `np.arange(100, 601, 10)` and run the block again. The miss in the held-back bin falls to about 0.1%.

</details>

### What could hide a bad prediction?

<a id="theory-10.2.4-p16"></a>
**Unknown positions within bins.** Set aside the even split. The complete 250–300 nm bin supplies at least 266.7 cm⁻³. If every particle in both cut bins also fell inside the matched interval, the prediction would reach 791.0 cm⁻³. These are bounds from the histogram alone. They are not a confidence interval. More air at the same settings cannot tell us where those particles sit.

<a id="theory-10.2.4-p6"></a>
**Counting noise.** Restore the even split and treat the optical concentration as known. Each independent raw count has Poisson variance $fVN_i$. Multiply the count by $s_i/(fV)$ to get its contribution to the prediction. Its variance therefore becomes $s_i^2 N_i/(fV)$. Sum the three variances and take the square root. At 1 cm³ per setting the standard deviation is 40.3 cm⁻³, almost as large as the 41.9 cm⁻³ miss. At 100 cm³ it falls to 4.03 cm⁻³. The splitting error remains.

<a id="theory-10.2.4-p7"></a>
**Cancelling errors.** Give the optical counter the spill from [Section 10.2.3](#theory-10.2.3-p5), moving 10% into each neighbor and keeping 80% in place. The held-back bin loses 96 cm⁻³, gains 38 from its neighbors and reports 422. Our prediction of 438.5 now looks good to within 4%, although it still ignores the shape inside the bins and the spill. Before trusting an agreement, list the errors that could hide in it.

<a id="theory-10.2.4-p8"></a>
**Fitting the index.** Remove the spill again and pretend we do not know the index. Search from 1.42 to 1.59 for the index whose split predictions best fit the other four optical bins, weighting each squared miss by one over its exact concentration. Treat sizes outside 100–600 nm as empty. The fitted index rounds to 1.4332, although the true value is 1.45. The fit has bent the index to absorb part of the splitting error. Using the unrounded fit, the held-back bin comes out at 443.7 cm⁻³, still 7.7% low. Those four bins helped set the index. The fifth tests the whole prediction, including the assumed shape, mobility scale and split. Even a good match cannot identify the index by itself. The same caution applies when a [density is chosen to join aerodynamic and mobility spectra](aerodynamic-time-of-flight.md#theory-10.8.2-p23), and to [tuned inputs in general](field-closure.md#theory-10.5.3-p3).

<details>
<summary>Fit four channels and predict the fifth</summary>

Run the concentration calculation above with the original seven mobility bins. In the same session run the [first Python block in Section 10.10](optical-counters-and-spectrometers.md#theory-10.10.1-p12) to define `collected_area`. Keep the optical targets fixed. For each trial index, match all six pulse thresholds again. Here the population is known to be empty outside 100–600 nm, so a trial interval can extend beyond that range.

```python
from scipy.optimize import brentq, minimize_scalar

pulse_edges = collected_area(optical_edges, 1.59)
training = [0, 2, 3, 4]  # leave out the second optical bin


def predict_at(index):
    def match(pulse):
        def residual(diameter):
            return collected_area(diameter, index)[0] - pulse

        return brentq(residual, 60, 704)  # nm, rising branch

    matched = np.array([match(pulse) for pulse in pulse_edges])
    return get_rebinned_number_spectrum(
        mobility_concentration * 1e6, mobility_edges * 1e-9, matched * 1e-9
    ).bin_number_density / 1e6


def loss(index):
    target = exact[training]
    difference = predict_at(index)[training] - target
    return np.sum(difference**2 / target)


fit = minimize_scalar(
    loss, bounds=(1.42, 1.59), method="bounded", options={"xatol": 1e-8}
)
if not fit.success:
    raise RuntimeError(fit.message)
print(f"Index {fit.x:.4f}, held-back prediction {predict_at(fit.x)[1]:.1f} cm⁻³")
```

```text
Index 1.4332, held-back prediction 443.7 cm⁻³
```

Try doubling `exact[1]` before fitting. The prediction stays the same because the second optical bin never enters the loss.

</details>

### Can similar totals hide a size error?

<a id="theory-10.2.4-p9"></a>
Return to the true index of 1.45. The five bins cover 150–500 nm dry by mobility and 167.6–582.6 nm dry by light. The mobility sizer finds 975.6 cm⁻³ and the optical counter 951.9, only 2.4% less. Yet the 200–250 nm bin differs by 70% and the 400–500 nm bin by 88%. The peak alone could mislead us. Even with matching indices, losing 20% of particles at and above 250 nm would lower the 250–300 nm bar from 3368 to 2694 cm⁻³ per decade, below the 2909 in the preceding bin. That loss could shift the peak but could never raise the 200–250 nm concentration from 281.9 to 480.4 cm⁻³.

<a id="theory-10.2.4-p10"></a>
On the ATom-1 flights, researchers integrated two optical spectra from 0.104 to 0.97 µm. Plotting the laser aerosol spectrometer against the ultra-high sensitivity aerosol spectrometer gave slopes of 1.01 for number and 1.09 for volume, with $r^2$ of 0.96 and 0.80 [[3]](#brock "Brock et al. (2019) · §6.2, p. 3092, and Fig. 7, p. 3094 · Integrated number and volume from two optical counters over their overlap, 10 s averages. The slopes describe the fits, not bounds for individual observations."). African dust departed from the volume fit. Volume weights the larger particles, so it is more sensitive to size. The lasers differ, but both counters use scattered light and a sulfate scale, so some errors can be common.

<a id="theory-10.2.4-p11"></a>
The held-back test is synthetic. The aircraft comparison did not test a prediction from electrical counts. A field test would need matched samples and a prediction made before looking at the optical channel.

### How should we compare two real spectra?

<a id="theory-10.2.4-p12"></a>
Decide each step before looking at the bin you hold back.

1. **Match the sample.** Use the same air, the same time and the same humidity. Correct each instrument for its own losses. Check for [coincidence](condensation-counters.md#theory-10.6.2-p2) with a [dilution test](optical-counters-and-spectrometers.md#theory-10.10.2-p15). Express both concentrations at the same temperature and pressure.
2. **Fix the inputs.** Take index, shape and charge from other measurements. Give each an uncertainty.
3. **Match the edges.** Convert them with the counter's own light and lens. Check that the mobility scan covers each matched interval. Stop where one pulse fits more than one size.
4. **Share the concentrations.** Correct raw counts for charge, efficiency and air volume before splitting them. Apply the measured resolution to the prediction.
5. **Predict, then look.** Compare the held-back bin with an uncertainty that includes counting, sizing and the split. Repeat with another bin.

### Check your understanding

1. Both instruments report one wide bin, 200–300 nm, in place of two. Where is each mode now?
2. A second counter was calibrated with spheres of index 1.45. Where does it put the mode of our population?
3. A colleague adjusts the index until the optical and mobility spectra overlap in every shared bin, and reports the index as measured. What would you ask for?
4. Name a case in which matching the edges cannot work.

<details>
<summary>Show the answers</summary>

1. Both are at 200–300 nm. The bin spans 0.1761 decades. Mobility has 548.6 cm⁻³ in it, a height of 3116 cm⁻³ per decade. The optical counter has 591.5 cm⁻³, a height of 3359. The disagreement about the mode has disappeared because the bins became too coarse to show it. The concentrations still differ by 8%.
2. At 250–300 nm, the same as mobility. The sample and calibration spheres now match, so $g(E)=E$.
3. A bin that played no part in the fit, or an index from another method. Ask also how the concentrations were split and whether the resolution was included.
4. Above the first peak of the response, where one pulse fits several sizes. It also fails if particles of one size have different indices or shapes, because each kind then needs its own set of edges.

</details>

### What does each size mean?

<a id="theory-10.2.4-p13"></a>
This chapter has followed particles from the inlet to the image. Each method answers a different question and needs something from outside to become comparable with the others.

| Method | Responds to | Supply before comparing |
| --- | --- | --- |
| [Inlet and tubing](inlet-sampling.md#theory-10.1-p1) | Which particles arrive | Losses at each size |
| [Condensation counter](condensation-counters.md#theory-10.6.1-p1) | Droplets counted after growth | Efficiency by size and material |
| [Mobility sizer](mobility-scans.md#theory-10.7.1-p3) | Charge and drag | Charge fractions and shape |
| [Time of flight](aerodynamic-time-of-flight.md#theory-10.8.1-p1) and [impactors](impactors-cyclones-and-electrical-collection-stages.md#theory-10.9.1-p1) | Inertia against drag | Density and shape |
| [Optical counter](optical-counters-and-spectrometers.md#theory-10.10.1-p5) | Light into a lens | Index, shape and water |
| [Particle image](microscopy-morphology-and-particle-images.md#theory-10.11.2-p3) | Outline from one direction | Edge rule, collection and orientation |

<a id="theory-10.2.4-p14"></a>
> The mobility peak falls at 250–300 nm. The optical counter groups spheres from 229 to 323 nm under the narrower label 200–250 nm, making that bar tallest. Matching the edges explains the shift. Splitting two coarse bins evenly explains the remaining 8.7% miss.

<a id="theory-10.2.4-p15"></a>
Small differences in size become large ones in mass. Reading a 260 nm sphere as 222 nm underestimates its volume by 38%, and turning volume into mass still requires a density. A balance avoids both steps by weighing what a filter has collected. What is in the mass [on that filter](filter-gravimetry.md#theory-10.12)? Return to the [Part III reading routes](../parts/part-ii/index.md) or the [Part III index](../parts/part-ii/subject-index.md).

## Sources

<a id="wied"></a>
[1] A. Wiedensohler et al. (2012). “Mobility particle size spectrometers: harmonization of technical standards and data structure to facilitate high quality long-term observations of atmospheric particle number size distributions.” *Atmospheric Measurement Techniques* 5, 657–685. [doi:10.5194/amt-5-657-2012](https://doi.org/10.5194/amt-5-657-2012). Pp. 661–662 and 667. Return to [the dry sample](#theory-10.2.1-p2) or [the latex tolerance](#theory-10.2.3-p2).

<a id="antonio"></a>
[2] A. Di Antonio, O. A. M. Popoola, B. Ouyang, J. Saffell and R. L. Jones (2018). “Developing a Relative Humidity Correction for Low-Cost Sensors Measuring Ambient Particulate Matter.” *Sensors* 18, 2790. [doi:10.3390/s18092790](https://doi.org/10.3390/s18092790). Eqs. 6–8, pp. 6–7, and Table 6, p. 14. Return to [the shifted edges](#theory-10.2.2-p12).

<a id="brock"></a>
[3] C. A. Brock et al. (2019). “Aerosol size distributions during the Atmospheric Tomography Mission (ATom): methods, uncertainties, and data products.” *Atmospheric Measurement Techniques* 12, 3081–3099. [doi:10.5194/amt-12-3081-2019](https://doi.org/10.5194/amt-12-3081-2019). §2.2, pp. 3082–3083, p. 3088, §6.2, p. 3092, and Fig. 7, p. 3094. Return to [the index range](#theory-10.2.3-p3) or [the paired counters](#theory-10.2.4-p10).

<a id="mei"></a>
[4] Fan Mei et al. (2020). “Performance Assessment of Portable Optical Particle Spectrometer (POPS).” *Sensors* 20, 6294. [doi:10.3390/s20216294](https://doi.org/10.3390/s20216294). Fig. 5, p. 10. Return to [the selected sulfate](#theory-10.2.3-p4).

<a id="sousan"></a>
[5] S. Sousan, K. Koehler, L. Hallett and T. M. Peters (2016). “Evaluation of the Alphasense optical particle counter (OPC-N2) and the Grimm portable aerosol spectrometer (PAS-1.108).” *Aerosol Science and Technology* 50, 1352–1365. [doi:10.1080/02786826.2016.1232859](https://doi.org/10.1080/02786826.2016.1232859). [Author manuscript](https://stacks.cdc.gov/view/cdc/48197), p. 7. Return to [the shared peak bin](#theory-10.2.3-p6).

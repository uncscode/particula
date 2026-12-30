---
theorySection: true
theorySymbols:
  T: local-core-temperature@theory-10.18.1-p4
  t: local-time@theory-10.18.1-p4
  I: local-light-intensity@theory-10.18.1-p4
  α: local-mass-absorption-cross-section@theory-10.18.1-p4
  c: local-heat-capacity@theory-10.18.1-p4
  S: local-glow-signal@theory-10.18.1-p8
  m: local-core-mass@theory-10.18.1-p8
  s: local-sensitivity@theory-10.18.1-p8
  V: local-core-volume@theory-10.18.1-p11
  λ: local-wavelength@theory-10.18.1-p11
  b: local-radiation-constant@theory-10.18.1-p11
  K: local-signal-constant@theory-10.18.1-p11
  D: diameter@theory-10.18.1-p7
  Q: local-sample-flow@theory-10.18.2-p15
  M: local-mass-concentration@theory-10.18.2-p15
  f: local-mass-share-inside-limits@theory-10.18.2-p16
  g: local-geometric-standard-deviation@theory-10.18.2-p16
  Φ: local-standard-normal-cdf@theory-10.18.2-p16
  σ: local-absorption-coefficient@theory-10.18.2-p35
description: Weigh the refractory carbon in single particles by its glow, choose a calibration soot and size limits, and compare the result with thermal and optical carbon.
---

# 10.18 Incandescence and refractory black carbon

<a id="theory-10.18"></a>
<a id="theory-10.18-fig1"></a>
![Under the words One place stand three small pictures, each with a number in ng/m³ and a name. A glowing soot cluster in a laser beam: 17, rBC. A dark spot on a filter above a flame: 40, EC. A wide light beam that leaves soot on a filter as a thin arrow: 36, eBC.](../../images/incandescence/toc.svg)

<a id="theory-10.18-p1"></a>
Do thermal carbon, absorption and refractory carbon give the same mass? In general, no. At Alert, in the Canadian Arctic, three instruments measured soot for almost three years, and their means were 17, 40 and 36 ng/m³ [[1]](#sharma-2017 "Sharma et al. (2017) · Table 3, p. 15234 · Means by three methods, March 2011 to December 2013."). Soot is the dark carbon from flames and engines. Each instrument reads it in its own way, so each number has its own name. **Refractory black carbon** (rBC), 17 ng/m³, is the carbon that glows when a laser heats single particles. The instrument is the **single-particle soot photometer** (SP2). **Elemental carbon** (EC), 40 ng/m³, is the carbon that stays on a [heated filter](filter-chemistry.md#theory-10.14.3) until oxygen burns it. **Equivalent black carbon** (eBC), 36 ng/m³, is the light lost in a loaded filter, divided by [the loss assumed for one gram of soot](filter-absorption.md#theory-10.24.1-p53). Nobody knows the true mass at Alert, so none of the three can be called right.

<a id="theory-10.18-p2"></a>
Is the gap only a matter of different times? The three means do cover different times, because each uses only the times when its own instrument was above the detection limit. If we keep only the times that two methods share, the means are 40 for EC and 21 for rBC, and 37 for eBC and 18 for rBC [[1]](#sharma-2017 "Sharma et al. (2017) · Table 3, p. 15234 · Means and medians of paired data."). These ratios are 1.9 and 2.1. The medians of the single ratios are 2.3 and 2.2, and their means, which the study quotes, are 3.1 and 2.7. So different times explain a part of the gap, but a factor of two or more stays. We [come back to Alert](#theory-10.18.2-p43) when we know the methods.

<a id="theory-10.18-p3"></a>
Two examples of our own lead there. The first is a soot particle with a measured mass and an invented coating. The second is invented air, so its true soot mass is known. Cited values are measured unless the text says otherwise, and calculations without a citation are ours.

## Knowledge graph

<a id="theory-10.18-fig2"></a>
<img src="../../images/incandescence/graph.svg" width="510" alt="Map titled Do three methods give the same soot mass? At the top: air at Alert, Canada, averages of 2011 to 2013, a gap stays in shared periods. Three columns are read downward. Heat with a laser: glow per particle, calibration soot and size limits, rBC 17 ng/m³. Burn on a filter: carbon dioxide, heating program and charring, EC 40 ng/m³. Pass light through a filter: light loss, assumed loss per gram, eBC 36 ng/m³. The last box says: the true mass is not known, name the method and its reference with every mass." />

<a id="theory-10.18-p4"></a>
Follow each column of the map downward: what is done, what is measured, how it is read, and the result. The dashed boxes hold what turns the signal into a mass, so none of the three masses follows from its signal alone. *Charring* means that organic matter turns into dark carbon during heating, which can make EC too high. The second and third columns have their own sections, on [heated filters](filter-chemistry.md#theory-10.14.3) and on [filter absorption](filter-absorption.md#theory-10.24.1). This section takes the first column. How can a glow weigh carbon?

<a id="theory-10.18.1"></a>
## 10.18.1 Heating and incandescence

### What happens in the beam?

<a id="theory-10.18.1-p1"></a>
A particle with soot heats up, loses its coating, glows and evaporates. The glow is called **incandescence**, the light that a body emits because it is hot. The **core** is the refractory carbon in one particle, and the **coating** is everything else in it. **Refractory** means hard to evaporate. Here it means carbon that evaporates only near 4000 K, so it glows before it is gone. In [section 10.15](aerosol-mass-spectrometry.md#theory-10.15.1-p7) the word covers everything that stays at 600 °C, also dust and sea salt. Particles cross a laser beam one by one. The beam has a wavelength of 1064 nm, in the infrared. It lies inside the cavity of the laser and has an intensity of about 1 MW/cm² [[1]](#sharma-2017 "Sharma et al. (2017) · p. 15228 · Laser wavelength and intensity.").

<a id="theory-10.18.1-fig1"></a>
<img src="../../images/incandescence/pulses.svg" width="510" alt="Two panels. Panel a: a coated particle crosses the laser beam in four stages: the whole particle scatters, the coating leaves, the bare core glows, the core is gone. Panel b: three strips on one time axis. The beam intensity is a smooth peak. The scattered light of the coated particle rises, falls while the coating leaves to a dip near 22.4 µs, rises again and is gone before 32 µs. A dashed curve for a particle that does not absorb keeps the shape of the beam. The glow peaks at 24.5 µs, before the center of the beam, and ends at about 32 µs." />

**Figure 10.18.1.1.** The coating leaves first, and then the core glows. (a) Four stages of one crossing. (b) Beam intensity, scattering and glow against time. Schematic, heights not to scale. The three times with a decimal are from one measured particle.

<a id="theory-10.18.1-p2"></a>
Figure 10.18.1.1 follows one coated particle from outside air [[2]](#laborde-2012a "Laborde et al. (2012a) · Fig. 1, p. 1034, and p. 1035 · Times of coating loss and glow for one ambient particle."). Until 19.6 µs the particle is unchanged and only scatters light. From 19.6 to 22.4 µs the coating evaporates, and its scattering soon stops growing and falls, although the light still gets stronger. The bare core moves on into stronger light. Its scattering rises again, and its glow peaks at 24.5 µs. Then the core evaporates too. By our reading of the published figure, the crossing takes about 20 µs, and the glow peaks about 3 µs before the center of the beam.

<a id="theory-10.18.1-p3"></a>
A particle that does not absorb, such as a salt particle, only scatters and leaves the beam unchanged. Three kinds of detectors watch. Two see the glow, one from 350 to 800 nm and one from 630 to 800 nm [[2]](#laborde-2012a "Laborde et al. (2012a) · pp. 1032–1033 · Detectors, and particles that do not absorb."). The wider one is called **broadband** and gives the mass. A third detector sees the scattered laser light.

### How much light does a particle need?

<a id="theory-10.18.1-p4"></a>
Enough to heat the core faster than the air cools it. We first leave out the cooling. Let $T$ be the temperature of the core, in K, and $t$ the time, in s. Let $I$ be the light intensity, in W/m². The **mass absorption cross section** $\alpha$ is the light-absorbing area per mass of carbon. The equation needs it in m²/kg, and we quote it in m²/g. Let $c$ be the heat capacity of the core per mass, in J/(kg K). The absorbed power and the heat for the warming both grow with the mass of the core, so the mass cancels. If nothing cools the particle, then

<a id="theory-10.18.1-eq1"></a>
[Equation 10.18.1.1](#theory-10.18.1-eq1)

$$
\frac{dT}{dt}=\frac{I\alpha}{c} .
$$

<a id="theory-10.18.1-p5"></a>
Put in rough numbers. The intensity is 10¹⁰ W/m², which is 1 MW/cm². We calculate $\alpha$ = 2.9 m²/g, or 2900 m²/kg, at 1064 nm for a compact sphere of 2.17 fg with a refractive index of 1.95 + 0.79i. The second number of the [index](../optics/cross-sections.md#theory-8.1.1-p1), before the i, stands for the absorption, and a material without it does not absorb. For $c$ we choose a round 2000 J/(kg K). The rate is 10¹⁰ × 2900/2000 = 1.45 × 10¹⁰ K/s. Warming by 3700 K, to about 4000 K, then takes 3700/(1.45 × 10¹⁰) = 2.6 × 10⁻⁷ s, or about 0.3 µs.

<a id="theory-10.18.1-p6"></a>
This is short against a crossing of 20 µs. But it does not show that the laser is strong enough, because we left out the cooling, and a real particle starts at the weak edge of the beam. So the laser power must be tested, as in step 1 at the end of this page.

<a id="theory-10.18.1-p7"></a>
Cooling matters most for very small cores. Let $D$ be the diameter of a compact core. If the core is small, every part of it absorbs, and the absorbed power grows with the volume, as $D^3$. The heat leaves through the surface, so the loss to the air grows roughly as $D^2$. Absorbed power over loss then grows as $D$. If the core is too small or the laser too weak, cooling wins, and the core never vaporizes [[3]](#yuan-2021 "Yuan et al. (2021) · p. 638 · Cooling by conduction for small cores or weak light."). This argument explains why a lower limit exists. It does not give its value, which must be measured.

### Why does the glow follow the mass?

<a id="theory-10.18.1-p8"></a>
A small hot core emits light from its whole volume, and ordinary soot cores peak at nearly one temperature. Let $m$ be the mass of the core, in fg (1 fg = 10⁻¹⁸ kg), and $S$ the peak height of its glow signal. The **sensitivity** $s$ is the signal per fg of core.

<a id="theory-10.18.1-eq2"></a>
[Equation 10.18.1.2](#theory-10.18.1-eq2)

$$
S=s\,m .
$$

<a id="theory-10.18.1-p9"></a>
Vaporization holds the temperature nearly fixed, because near 4000 K [[4]](#petzold-2013 "Petzold et al. (2013) · p. 8372 · Vaporization near 4000 K.") more light mostly removes carbon and warms it little. Measurements from the colour of the glow gave 4230 to 4325 K [[3]](#yuan-2021 "Yuan et al. (2021) · p. 638 · Range of temperatures."). Among nine kinds of black carbon, the values differed by less than 2.2% [[5]](#moteki-2010 "Moteki and Kondo (2010) · Abstract · Temperatures of nine samples.").

<a id="theory-10.18.1-p10"></a>
Even this matters. By our calculation, 1% more temperature gives about 6% more broadband signal from the same mass. A difference of 2.2% gives 1.022⁶ = 1.14, or 14% more. Some kinds of carbon also emit more light at the same temperature. So different kinds of soot can have different sensitivities.

<details class="theory-proof">
<summary>Show full derivation · How strongly the glow depends on temperature</summary>

<a id="theory-10.18.1-p11"></a>
Let $V$ be the volume of the core and $\lambda$ the wavelength of the glow. A small core absorbs in proportion to $V/\lambda$, if its refractive index is the same at all wavelengths. A body emits as well as it absorbs, so we multiply $V/\lambda$ by the spectrum of a black body, which holds the factor $\lambda^{-5}$. The detector sees the wavelengths from $\lambda_1$ to $\lambda_2$. The constant $b$ = 0.01439 m K is Planck's constant times the speed of light, divided by Boltzmann's constant. One constant factor, $K$, holds everything else, also the response of the detector.

<a id="theory-10.18.1-eq3" tabindex="-1"></a>
[Equation 10.18.1.3](#theory-10.18.1-eq3) · Glow of a small core between two wavelengths

$$
S=K\,V\int_{\lambda_1}^{\lambda_2}\frac{\lambda^{-6}}{e^{b/(\lambda T)}-1}\,d\lambda .
$$

<a id="theory-10.18.1-p12"></a>
The volume stands in front, so $S$ is proportional to the mass at one temperature. We integrate from 350 to 800 nm at 4320 K and assume that the detector gives the same signal per watt at all these wavelengths. If $T$ rises by 1%, $S$ rises by about 6%.

</details>

<a id="theory-10.18.1-p13"></a>
Equation 10.18.1.2 therefore has four conditions.

- The laser must be strong enough to vaporize the core.
- The core must be above the lower limit of the instrument.
- The core must be small, or the curve must be calibrated over all sizes, because it bends for large cores.
- The carbon must glow like the soot used for calibration.

<a id="theory-10.18.1-p14"></a>
How small is small? The signal was proportional to the mass if the circumference of the particle was less than the wavelength [[5]](#moteki-2010 "Moteki and Kondo (2010) · Abstract · Signal proportional to mass for a size parameter below 1."). For light of 600 nm this means a compact core below 600/π = 190 nm, or 6.5 fg. Above this the curve bends slowly, so it needs calibration particles of every size, or a tested approximation.

### Does a coating change the glow?

<a id="theory-10.18.1-p15"></a>
Hardly, under these four conditions, because the coating leaves before the core glows. One study coated flame soot [[6]](#slowik-2007 "Slowik et al. (2007) · Abstract · Two coatings, two instruments."). About 50 nm of oleic acid, an oil, did not change the SP2 reading. About 60 nm of anthracene, a solid hydrocarbon, did not change it either. But the anthracene raised the reading of a photoacoustic instrument, which measures absorption, by about 65%, and the oleic acid did not. So a coating can raise the absorption, but need not, as [we will see](#theory-10.18.2-p27).

<a id="theory-10.18.1-p16"></a>
A second study let a coating on burner soot grow from about 25 to about 50 nm while six SP2s measured. The mass distribution of rBC changed by 5% [[7]](#laborde-2012b "Laborde et al. (2012b) · p. 3088 · Mass before and after a coating step."). Most of this came from dilution of the air in between.

### What else can glow?

<a id="theory-10.18.1-p17"></a>
Some other materials that absorb at 1064 nm glow too, and one kind of soot hardly does. The sources follow the table.

| Material | Does it glow? | Is it counted as rBC? |
| --- | --- | --- |
| Ordinary soot | Yes | Yes |
| Iron oxide | Yes, but cooler | Yes, unless its colour is recognized |
| Tar from one ship engine | About 70% of the tar particles, weakly | Little of its mass |
| Soot from an electric spark | 0 to 12% of the particles | Mostly missed |
| Salt or organic matter that does not absorb | No, it only scatters | No |

<a id="theory-10.18.1-p18"></a>
Iron oxide glows at about 3300 K, against about 4320 K for rBC. In one modified SP2 its colour ratio, blue signal over red signal, was about 0.7 times that of rBC. Colour and peak height together tell the two apart if the signal is at least that of about 2 fg of rBC. Below this they overlap [[8]](#lamb-2019 "Lamb (2019) · pp. 3887 and 3890 · Temperatures, colour ratio and limit.").

<a id="theory-10.18.1-p19"></a>
Of the tar particles found in the exhaust of one ship engine, about 70% by number glowed weakly. There was three times as much tar as soot by mass, but it changed the soot mass from the SP2 by less than 5% [[9]](#corbin-2019 "Corbin and Gysel-Beer (2019) · Abstract, p. 15673, and pp. 15684–15685 · Glowing tar and bias of the soot mass."). A filter analysis counts such tar as EC, because it leaves only in oxygen [[10]](#pileci-2021 "Pileci et al. (2021) · p. 1383 · Tar is assigned to EC."). So tar can make EC larger than rBC.

<a id="theory-10.18.1-p20"></a>
Soot from a spark generator, 200 to 500 nm in [mobility diameter](../properties/equivalent-diameters.md#theory-3.4.2-p10), is the clearest failure. The glow detector found only 0 to 12% of the particles, at a laser power that was enough for four other kinds of black carbon [[11]](#gysel-2012 "Gysel et al. (2012) · pp. 3102–3103 · Counting efficiency for five materials."). A later study knew of no such failure for soot in outside air [[10]](#pileci-2021 "Pileci et al. (2021) · p. 1386 · Counting of atmospheric soot.").

<a id="theory-10.18.2"></a>
## 10.18.2 Calibration material, coatings and size coverage

<a id="theory-10.18.2-p1"></a>
A signal is not yet a mass. The SP2 compares it with the signal of particles of known mass. So the result depends on those particles and on the sizes covered.

### Which soot is the reference?

<a id="theory-10.18.2-p2"></a>
The reported mass follows the reference. Let $s_\text{ref}$ be the sensitivity for the calibration material and $s$ the sensitivity for the sample. We divide the signal by $s_\text{ref}$ and report $m_\text{rep}$.

<a id="theory-10.18.2-eq1"></a>
[Equation 10.18.2.1](#theory-10.18.2-eq1)

$$
m_\text{rep}=\frac{S}{s_\text{ref}}=m\,\frac{s}{s_\text{ref}} .
$$

<a id="theory-10.18.2-p3"></a>
The mass is right if sample and reference glow equally per fg. Two materials are common: *fullerene soot*, a commercial powder, and *Aquadag*, graphite flakes in water. At 8.9 fg, Aquadag gave 1.34 times the signal of fullerene soot, the mean of nine SP2s [[7]](#laborde-2012b "Laborde et al. (2012b) · Fig. 13 and pp. 3093–3094 · Signal ratio of Aquadag to fullerene soot."). Suppose that a sample glows like fullerene soot and we use an Aquadag curve. Then $s/s_\text{ref}$ = 1/1.34 = 0.75.

<a id="theory-10.18.2-p4"></a>
Our first example shows the effect. It is the [flame soot of section 10.17](particle-mass-classifiers.md#theory-10.17-p1), with a measured mass of 2.17 fg and a mobility diameter of 250 nm. We assume that all of it is refractory carbon and glows like fullerene soot. If the ratio at 8.9 fg also holds here, an Aquadag curve gives 0.75 × 2.17 = 1.63 fg. The **core diameter** $D_c$ is the diameter of a compact sphere with the mass $m$ and a density $\rho$ of 1800 kg m⁻³, so $D_c=(6m/\pi\rho)^{1/3}$. This density is a convention, and the core need not be a sphere. For 2.17 fg, $D_c$ is 132 nm, and for 1.63 fg it is 120 nm.

<a id="theory-10.18.2-p5"></a>
The same effect was measured. For one burner soot, the Aquadag curve gave about 30% less total mass, and the peak of the mass distribution moved from 184 to 165 nm [[7]](#laborde-2012b "Laborde et al. (2012b) · p. 3094 and Fig. 14 · One soot read with two calibration curves."). This fits, because (165/184)³ = 0.72.

<a id="theory-10.18.2-p6"></a>
Fullerene soot is the recommended reference. For cores up to 15 fg its signal lay within ±10% of the signals of diesel soot and of soot from outside air. But two batches of fullerene soot differed by about 14% [[2]](#laborde-2012a "Laborde et al. (2012a) · Abstract, p. 1031 · Comparison with diesel and ambient soot."), so the batch must be named too. An old Aquadag curve can be converted. Draw a straight line from zero through its point at 8.9 fg, and divide the mass that it gives for each signal by 0.75. The core diameters then grow by a factor of 0.75^(−1/3) = 1.10. The factor belongs to the standard broadband detector [[12]](#baumgardner-2012 "Baumgardner et al. (2012) · pp. 1881–1882, Eq. 1 · Reference and conversion.").

<a id="theory-10.18.2-p7"></a>
The converted line is an approximation, because the true curve bends and one factor serves all sizes. In one test it gave the same mass distribution as a fullerene curve within 5%, down to about 100 nm [[7]](#laborde-2012b "Laborde et al. (2012b) · p. 3094 and Fig. 14b, p. 3095 · Test of the converted curve."). But the factor is not really constant. Against diesel soot, the extra signal of Aquadag fell from about 40% at 2 fg to about 20% at 24 fg [[2]](#laborde-2012a "Laborde et al. (2012a) · pp. 1039–1040, Fig. 5 · Aquadag against diesel soot from 2 to 24 fg."). The 5% test ended near 300 nm. So we use the converted line only up to 24 fg, a core of 294 nm.

<a id="theory-10.18.2-p8"></a>
Fullerene soot is still a choice. No reference material for the mass of black carbon can be traced to the SI units [[10]](#pileci-2021 "Pileci et al. (2021) · p. 1380 · No traceable method or reference material.").

<a id="theory-10.18.2-p9"></a>
There are two routes to the mass of a calibration particle. The first weighs it with a [mass classifier](particle-mass-classifiers.md#theory-10.17.1). The second selects a mobility diameter $D_m$ with a differential mobility analyzer (DMA) and takes the mass from a published curve [[13]](#gysel-2011 "Gysel et al. (2011) · Table 1, p. 2855, pp. 2853–2854, and p. 2856 with Fig. 4 · Mass curves, ranges, accuracy, and another laboratory."). We calculated the first three rows below from these curves. They hold from 65 to 900 nm for fullerene soot and from 60 to 710 nm for Aquadag, and the density behind them is accurate to 10%. But from 500 to 750 nm another laboratory found densities 20 to 30% higher for fullerene soot.

| $D_m$ (nm) | 100 | 250 | 300 | 500 | 700 | 900 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| $m$ of fullerene soot (fg) | 0.45 | 5.22 | 8.63 | 33 | 71 | 115 |
| $m$ of Aquadag (fg) | 0.41 | 5.42 | 8.95 | 33 | 70 | – |
| $D_c$ of this fullerene soot (nm) | 78 | 177 | 209 | 326 | 422 | 496 |
| Compact sphere, 1800 kg m⁻³ (fg) | 0.94 | 14.73 | 25.45 | 118 | 323 | 687 |

<a id="theory-10.18.2-p10"></a>
Do not use the last row for $m$. The calibration particles are open clusters, so a compact sphere with the diameter $D_m$ is 0.94/0.45 = 2.1 times too heavy at 100 nm and 25.45/8.63 = 2.9 times at 300 nm. A curve also belongs to one material. At 250 nm fullerene soot has 5.22 fg, but the flame soot of our example has 2.17 fg. The curve of fullerene soot ends at 115 fg, or $D_c$ = 496 nm. Heavier calibration particles must be weighed with a mass classifier.

<a id="theory-10.18.2-p11"></a>
Both routes let some particles with a [second charge](particle-mass-classifiers.md#theory-10.17.1-p14) through, but here they are easy to see. The SP2 measures each particle, so the heavier particles with two charges form a second peak in the histogram of the signals [[2]](#laborde-2012a "Laborde et al. (2012a) · p. 1037 · Multiple charges in the SP2."). Use the first peak.

### Which sizes are weighed?

<a id="theory-10.18.2-p12"></a>
Cores between a lower and an upper limit are weighed, and the rest must be estimated. From here on, every size of a core is $D_c$, for 1800 kg m⁻³. Six well-adjusted SP2s counted all fullerene soot particles down to about 1 fg, or 100 nm. They counted half of the particles at 57 to 90 nm [[7]](#laborde-2012b "Laborde et al. (2012b) · pp. 3086–3087, Fig. 4 · Counting efficiency of six SP2s."). Five field campaigns used a lower limit of 80 nm, or 0.48 fg [[10]](#pileci-2021 "Pileci et al. (2021) · p. 1385 with Table 3 · Limits of five campaigns.").

<a id="theory-10.18.2-p13"></a>
The upper limit is electronic. The signal of a heavy core saturates the detector, so the core is counted but not weighed. In the same five campaigns this limit lay between 439 and 766 nm.

<a id="theory-10.18.2-p14"></a>
How much mass do the limits cost? We use our second example, the invented air. It holds the [soot group of section 10.24](filter-absorption.md#theory-10.24.1-p1): 2000 cores per cm³, a number median of 80 nm, a geometric standard deviation of 1.6 and 1800 kg m⁻³. Its true mass is 2.61 µg m⁻³. [Half of this mass](../properties/modes-moments.md#theory-3.2.2-p4) is in cores above 155 nm. We assume that these cores glow like fullerene soot.

<a id="theory-10.18.2-p15"></a>
The SP2 adds the reported masses $m_\text{rep}$ of all cores between its limits. Its sizes, too, are as read with the curve. Let $Q$ be the flow of sampled air and $t$ now the sampling time. The mass concentration that it weighs is $M_\text{seen}$. If the sample does not glow like the reference, $M_\text{seen}$ and the total $M_\text{rBC}$ below carry the error $s/s_\text{ref}$.

<a id="theory-10.18.2-eq2"></a>
[Equation 10.18.2.2](#theory-10.18.2-eq2)

$$
M_\text{seen}=\frac{1}{Qt}\sum m_\text{rep} .
$$

<a id="theory-10.18.2-p16"></a>
Let $f$ be the share of the soot mass that lies between the limits $D_\text{lo}$ and $D_\text{hi}$. We can calculate it if the mass follows one [lognormal distribution](../properties/modes-moments.md#theory-3.2.2) over $D_c$. Let $D_\text{med}$ be the mass median diameter, $g$ the geometric standard deviation and $\Phi$ the cumulative normal distribution. The total that the SP2 reports, $M_\text{rBC}$, is then

<a id="theory-10.18.2-eq3"></a>
[Equation 10.18.2.3](#theory-10.18.2-eq3)

$$
\begin{aligned}
M_\text{rBC}&=\frac{M_\text{seen}}{f},\\
f&=\Phi\!\left[\frac{\ln(D_\text{hi}/D_\text{med})}{\ln g}\right]
-\Phi\!\left[\frac{\ln(D_\text{lo}/D_\text{med})}{\ln g}\right] .
\end{aligned}
$$

<a id="theory-10.18.2-p17"></a>
Take limits of 80 and 500 nm. The two brackets are ln(500/155.2)/ln 1.6 = 2.49 and ln(80/155.2)/ln 1.6 = −1.41. So $f$ = 0.9936 − 0.0793 = 0.9143. The SP2 weighs 2.38 of the 2.61 µg m⁻³, and 2.384/0.9143 = 2.61 returns the total. The limits hold 91% of the mass, but only 50% of the number of cores.

<a id="theory-10.18.2-p18"></a>
The first code example does the same with narrow size bins. It fits a lognormal curve to the masses inside the limits and fills the two tails from the fit. The factor 0.75 stands for an Aquadag curve that is not converted. The limits in the table are true sizes, so the same cores are weighed in both rows, but each is read too light. An Aquadag curve would call the limits of 80 and 500 nm 73 and 454 nm, and the mass at the lower limit 0.36 instead of 0.48 fg. One factor for all cores is our simplification. If the factor [changes with mass](#theory-10.18.2-p7) as measured, both totals move by about 1% or less.

```python
"""Recover a soot mass from the sizes an SP2 weighs (invented air)."""

import numpy as np
from particula.particles import get_lognormal_pdf_distribution

edges = np.geomspace(5e-9, 5e-6, 1201)  # m, wide enough for all the mass
diameter = np.sqrt(edges[1:] * edges[:-1])
number = np.diff(edges) * get_lognormal_pdf_distribution(
    diameter, np.array([80e-9]), np.array([1.6]), np.array([2000e6])
)  # per m³ in each bin: soot-like group from the filter example
mass = 1800 * np.pi / 6 * diameter**3 * number * 1e9  # µg/m³, at 1800 kg/m³


def read(low, high, factor=1.0):
    """Return the mass weighed, alone and with fitted tails."""
    seen = (diameter > low) & (diameter < high)
    size = factor ** (1 / 3) * diameter  # the curve moves the diameter
    x = np.log(size / 1e-7)
    fit = np.polyfit(x[seen], np.log(factor * mass[seen]), 2)
    filled = np.where(seen, factor * mass, np.exp(np.polyval(fit, x)))
    return factor * mass[seen].sum(), filled.sum()


print(f"true mass {mass.sum():.2f} µg/m³")
print("limits (nm) | factor | weighed, with tails (µg/m³) | weighed/true")
for low, high in ((80e-9, 500e-9), (120e-9, 500e-9), (80e-9, 300e-9)):
    for factor in (1.0, 0.75):
        seen, filled = read(low, high, factor)
        row = f"{low * 1e9:.0f}-{high * 1e9:.0f} | {factor} | {seen:.2f}"
        print(f"{row} {filled:.2f} | {seen / mass.sum():.2f}")
```

<a id="theory-10.18.2-p19"></a>
It prints:

```text
true mass 2.61 µg/m³
limits (nm) | factor | weighed, with tails (µg/m³) | weighed/true
80-500 | 1.0 | 2.38 2.61 | 0.91
80-500 | 0.75 | 1.79 1.96 | 0.69
120-500 | 1.0 | 1.83 2.61 | 0.70
120-500 | 0.75 | 1.37 1.96 | 0.53
80-300 | 1.0 | 2.19 2.61 | 0.84
80-300 | 0.75 | 1.64 1.96 | 0.63
```

<a id="theory-10.18.2-p20"></a>
With an Aquadag curve and limits of 80 and 500 nm, the SP2 weighs 1.79 µg m⁻³. With the correct curve and limits of 120 and 500 nm, it weighs 1.83. Two different errors give nearly one number, so the total cannot tell them apart. The fitted tails repair only the loss by size and return 2.61. With the Aquadag curve they return 1.96, and 1.96/2.61 is still 0.75.

<a id="theory-10.18.2-p21"></a>
The fit works here because our air is exactly one lognormal group, which real air need not be. In five European campaigns the fitted lower tail added 3 to 25% of the measured mass [[10]](#pileci-2021 "Pileci et al. (2021) · Table 4, p. 1388, and pp. 1390–1391 · Fitted tail and upper bounds."). A separate group of small cores, below the lower limit, would not show in the fit. If such a group peaks at 60 nm or below, the particle counts in three of the campaigns allowed it to hold up to 23, 125 and 263% of the measured mass, if at most 30% of all particles were soot. These are upper bounds, not findings. So a good fit inside the limits does not prove what lies outside.

<a id="theory-10.18.2-p22"></a>
Two more errors remain. The first is random, about 30% for the mass of one core [[14]](#taylor-2015 "Taylor et al. (2015) · Supplement, §S1 · Error per particle, and shared error of the mass scale."). For many cores it averages out. In our air an SP2 that samples 0.12 L/min weighs 1000 cores per cm³ × 120 cm³ = 120,000 cores in 60 s. By our calculation the 30% per core then adds only 0.2% to $M_\text{seen}$. Chance adds 0.6%, because a few heavy cores hold much of the mass. The second error is shared by all cores. The same study estimates it as ±14% of the mass. This combines 10% between two instruments and 10% for fullerene soot against diesel soot. Soot that differs more, or an unconverted Aquadag curve, lies outside it.

### What does a coating change?

<a id="theory-10.18.2-p23"></a>
It changes the whole mass, the scattering and perhaps the absorption, but hardly the rBC. We give our 2.17 fg core an invented coating that grows to three times its mass. The coating has 1400 kg m⁻³ and a refractive index of 1.5, so it does not absorb. We assume a compact core in the center of the coating. The library then solves the [coated sphere](../../guide/optics/population-extinction.md#choose-a-statistical-optical-model). It does not simulate the heating, so the carbon that the SP2 reads is an input.

<a id="theory-10.18.2-fig1"></a>
<img src="../../images/incandescence/coating.svg" width="510" alt="Four curves against coating thickness from 0 to 60 nm, each relative to the bare core of 2.17 fg, on a logarithmic axis. The core mass read from the glow stays at 1. At a coating of 46 nm, absorption at 880 nm is 1.59 times, the whole mass 4 times and scattering at 1064 nm 7.8 times the value of the bare core. Points mark the five cases of the program." />

**Figure 10.18.2.1.** A growing coating changes three of the four signals. Calculated for a compact core of 2.17 fg with an invented coating, on a logarithmic vertical axis. The line of the glow is flat because we assume Equation 10.18.1.2. The points are the cases of the program.

```python
"""Coat one refractory core and see which signals change (invented coating)."""

import numpy as np
import particula as par
from particula import optics

core_mass = 2.17e-18  # kg, soot particle from the mass classifier example
coating_mass = core_mass * np.array([0.0, 0.5, 1.0, 2.0, 3.0])  # invented
density = [1800.0, 1400.0]  # kg/m³: carbon, coating (assumed)
wavelength = np.array([880e-9, 1064e-9])  # m
index = [[1.95 + 0.79j, 1.5], [1.95 + 0.79j, 1.5]]  # wavelength by material

# One particle in 1 m³ of air per box, so m⁻¹ here reads as m² per particle.
core = np.full_like(coating_mass, core_mass)
masses = np.stack([core, coating_mass], axis=-1)[:, None, :]
particles = par.particles.create_resolved_particle_data(
    masses=masses, density=density, volume=np.ones(len(core))
)
config = optics.OpticalConfig(wavelength, species_index=index)
light = optics.population_optics(particles, config, core_material=0)
thickness = 1e9 * (particles.radii[:, 0] - particles.radii[0, 0])  # nm
absorbed = light.absorption[:, 0] / core_mass / 1000  # m² per g of carbon
scattered = light.scattering[:, 1] / light.scattering[0, 1]
print("carbon whole (fg) | coating (nm) | absorption (m²/g) | scattering")
for i, whole in enumerate(particles.total_mass[:, 0] * 1e18):
    row = f"{core_mass * 1e18:.2f} {whole:.2f} | {thickness[i]:.0f}"
    print(f"{row} | {absorbed[i]:.2f} | {scattered[i]:.1f}")
```

<a id="theory-10.18.2-p24"></a>
It prints:

```text
carbon whole (fg) | coating (nm) | absorption (m²/g) | scattering
2.17 2.17 | 0 | 3.72 | 1.0
2.17 3.25 | 12 | 4.38 | 1.7
2.17 4.34 | 21 | 4.82 | 2.6
2.17 6.51 | 35 | 5.44 | 4.8
2.17 8.68 | 46 | 5.91 | 7.8
```

<a id="theory-10.18.2-p25"></a>
Compare the first and the last row, with a coating of 46 nm. A mass classifier reads 2.17 and then 8.68 fg, but the SP2 reads 2.17 fg both times. At 880 nm the absorption per gram of carbon rises by 5.91/3.72 = 1.59 times. At 1064 nm the scattering rises 7.8 times.

<a id="theory-10.18.2-p26"></a>
A thick coating also separates the two signals in time. The scattering peaks while the coating is still there, and the glow comes later. In one SP2, this delay appeared only if the coating was about 70% or more of the particle volume [[2]](#laborde-2012a "Laborde et al. (2012a) · p. 1036 · Threshold of the delay method."). Our coating of 46 nm is 79%. So a delay reveals a thick coating, but no delay does not mean a bare core.

<a id="theory-10.18.2-p27"></a>
Our absorption is a model result, and measured increases can be smaller. In two campaigns in California, heating the coatings away showed that they had raised the absorption at 532 nm by only 6% on average. In one of them the mass of coating material per mass of black carbon rose from 3 to 16 [[15]](#cappa-2012 "Cappa et al. (2012) · p. 1079, and Fig. 1 · Absorption increase at 532 nm and coating ratio."). In rural England in winter the factor was 1.4 at 781 nm [[16]](#liu-2015 "Liu et al. (2015) · Article p. 2 · Mean increase from the heater method."). One reason can be the arrangement: a core at the edge of a particle absorbs less than [a core near its center](../optics/sphere-limits.md#theory-8.2.4-p13).

<a id="theory-10.18.2-p28"></a>
So we can predict what happens if a coating grows on a fixed core. The rBC stays, under the four conditions. The eBC should lie between unchanged and the result of the coated sphere, if the coating does not absorb and the filter reading is corrected for scattering. The EC stays if the coating evaporates in helium. It rises if organic coating chars and burns later with the EC. A light beam through the filter (*transmittance*) can [correct for the char](filter-chemistry.md#theory-10.14.3-p4), but not always fully [[10]](#pileci-2021 "Pileci et al. (2021) · p. 1382 · Charring and its incomplete correction.").

### How thick is the coating?

<a id="theory-10.18.2-p29"></a>
The SP2 infers the thickness $\delta$ in three steps. The glow gives the core mass, and an assumed density gives $D_c$. The first part of the scattering signal comes from the whole particle, before anything evaporates. A coated-sphere model then finds the outer diameter that would scatter this much [[7]](#laborde-2012b "Laborde et al. (2012b) · pp. 3082–3083 · Coating thickness from a coated-sphere model."). The thickness $\delta$ is the difference of the two radii.

<a id="theory-10.18.2-p30"></a>
The answer depends on the refractive index assumed for the core. For the same fresh particles, heated to remove coatings, one study calculated a median $\delta$ of 2 nm with an index of 2.26 + 1.26i, and of 26 nm with 1.76 + 0.44i [[14]](#taylor-2015 "Taylor et al. (2015) · Table 2 and text, p. 1712 · Thickness for several core indices.").

<a id="theory-10.18.2-p31"></a>
Our coated particle behaves in the same way. Its true $\delta$ is 46 nm. With these two indices the model returns 38 and 50 nm. If the core mass comes from an Aquadag curve, it returns 54 nm.

<a id="theory-10.18.2-p32"></a>
Weighing needs no optical model. With 8.68 fg from a mass classifier and 2.17 fg from the SP2, the coating weighs 8.68 − 2.17 = 6.51 fg. One study used this pair of instruments [[17]](#liu-2017 "Liu et al. (2017) · Accepted manuscript, pp. 3–6 · Weighing, and optical models by mass ratio."). For coating masses below 1.5 times the core mass, the scattering fitted a core and separate material beside it. Above 3 times, it fitted a coated sphere.

### What do three methods report for the same air?

<a id="theory-10.18.2-p33"></a>
We now read the invented air with all three methods, so each error has a known cause. The coated case gives every core a coating of three times its mass.

| Reading | What it assumes | Result (µg m⁻³) | Result / true |
| --- | --- | ---: | ---: |
| EC, EUSAAR2 heating | Finds all soot, our choice | 2.61 | 1.00 |
| EC, NIOSH870 heating | Finds 0.80 of the EC of the first | 2.09 | 0.80 |
| eBC, bare soot | 7.77 m²/g, but the soot has 3.87 | 1.30 | 0.50 |
| eBC, coated soot | 7.77 m²/g, but the soot has 6.19 | 2.08 | 0.80 |
| rBC, fullerene soot, with tails | One lognormal group | 2.61 | 1.00 |
| rBC, fullerene soot, no tails | No soot outside 80 to 500 nm | 2.38 | 0.91 |
| rBC, Aquadag, with tails | Sample glows like Aquadag | 1.96 | 0.75 |
| rBC, Aquadag, no tails | Both of the last two | 1.79 | 0.69 |

<a id="theory-10.18.2-p34"></a>
EUSAAR2 and NIOSH870 are two heating programs for filters. The factor 0.80 is their [measured ratio](filter-chemistry.md#theory-10.14.3-p6), NIOSH870 over EUSAAR2, with the transmittance correction. It gives 0.80 × 2.61 = 2.09 µg m⁻³. We assume that EUSAAR2 finds all of this soot.

<a id="theory-10.18.2-p35"></a>
The eBC follows from the absorption coefficient $\sigma_\text{ap}$, the absorption area per volume of air. Let $\alpha_\text{ref}$ be the assumed cross section, and here let $M$ be the true soot mass. We insert $\sigma_\text{ap}=\alpha M$ into [Equation 10.24.1.13](filter-absorption.md#theory-10.24.1-eq13).

<a id="theory-10.18.2-eq4"></a>
[Equation 10.18.2.4](#theory-10.18.2-eq4)

$$
M_\text{eBC}=\frac{\sigma_\text{ap}}{\alpha_\text{ref}},\qquad
\frac{M_\text{eBC}}{M}=\frac{\alpha}{\alpha_\text{ref}} .
$$

<a id="theory-10.18.2-p36"></a>
At 880 nm the bare soot, with all its sizes together, has $\alpha$ = 3.87 m²/g and absorbs 10.1 Mm⁻¹ (1 Mm⁻¹ = 10⁻⁶ m⁻¹). An aethalometer, a filter instrument, [assumes 7.77](filter-absorption.md#theory-10.24.1-p38) and reports 10.1/7.77 = 1.30 µg m⁻³. With the coating, our coated-sphere calculation gives 6.19 m²/g, or 16.1 Mm⁻¹. The eBC is then 2.61 × 6.19/7.77 = 2.08 µg m⁻³. In winter air at Melpitz, in Germany, the measured value at 870 nm was 7.4 m²/g, by rBC [[3]](#yuan-2021 "Yuan et al. (2021) · p. 644 · Mean mass absorption cross section at 870 nm."). With 7.77, eBC would be only about 5% below rBC there. So the large error here belongs to our spheres, not to every soot.

<a id="theory-10.18.2-p37"></a>
Compare two rows: EC from NIOSH870 heating, 2.09, and eBC of the coated soot, 2.08. They agree within 1%, and both are 20% too low, one by a program that lost EC and one by a cross section that was too large. These causes are unrelated, so agreement of two methods is no proof.

<a id="theory-10.18.2-p38"></a>
A change in the sample can uncover the accident. Remove the coating in a heater, and eBC falls from 2.08 to 1.30. The EC stays at 2.09, if the coating did not char, but it is still 20% too low.

<a id="theory-10.18.2-p39"></a>
Even $\alpha$ is not free of the mass method. For one burner soot, a cross section of 12.5 m²/g at 532 nm made the measured absorption agree with rBC. A value of 14.5 made it agree with EC [[7]](#laborde-2012b "Laborde et al. (2012b) · p. 3089 · Two cross sections for one soot.").

### What do real pairs show?

<a id="theory-10.18.2-p40"></a>
The ratio rBC/EC scatters within each campaign, and its median also differs between campaigns. The table gives medians of rBC/EC from five European campaigns [[10]](#pileci-2021 "Pileci et al. (2021) · Table 5, p. 1393 · Medians, percentiles and numbers of samples."). All used the EUSAAR2 program with transmittance and SP2s calibrated with fullerene soot, and the fitted lower tail was added. The largest sampled particles were not the same: the filters took particles up to 10 µm at Cabauw and up to 2.5 µm at the other sites.

| Campaign | rBC/EC, median | 10th to 90th percentile | Samples |
| --- | ---: | ---: | ---: |
| Cabauw | 0.53 | 0.44 to 0.64 | 32 |
| Bologna | 0.65 | 0.49 to 0.82 | 7 |
| Melpitz, summer | 0.97 | 0.63 to 1.23 | 55 |
| Palaiseau | 1.20 | 0.72 to 1.50 | 39 |
| Melpitz, winter | 1.29 | 0.76 to 1.58 | 21 |

<a id="theory-10.18.2-fig2"></a>
<img src="../../images/incandescence/methods.svg" width="510" alt="Two panels. Panel a, invented air, truth known: bars for the eight readings in the table of methods, with a line at the true 2.61 µg/m³. Panel b, measured, truth unknown: the medians and ranges of rBC/EC in the table above, with a line at 1." />

**Figure 10.18.2.2.** We can name the cause of each difference only where we know the truth. (a) The eight readings of the invented air. *Correct curve* means fullerene soot, and *tails* means the fitted mass outside 80 to 500 nm. (b) Measured rBC/EC in five campaigns. The bars run from the 10th to the 90th percentile, and the brackets hold the numbers of pairs.

<a id="theory-10.18.2-p41"></a>
Between campaigns the median differs by a factor of 1.29/0.53 = 2.4. The authors could not assign this to one method. Hidden small cores and large cores above the limit could explain ratios below 1, but not above 1. Soot that glows differently could explain both [[10]](#pileci-2021 "Pileci et al. (2021) · pp. 1394–1396 · Possible causes and conclusion.").

<a id="theory-10.18.2-p42"></a>
All 154 pairs together look better. Their median is 0.92, with 0.51 and 1.42 as the 10th and 90th percentiles. The authors conclude that the two methods essentially measure the same quantity, in good overall agreement, but with systematic differences of up to about ±50% at some sites [[10]](#pileci-2021 "Pileci et al. (2021) · Table 5, p. 1393, and p. 1397 · All pairs, and conclusion."). So the two masses agree on average over many sites, but we may not assume it at one site.

### Why do the three masses at Alert differ?

<a id="theory-10.18.2-p43"></a>
Now we can read 17, 40 and 36 ng/m³ with their references. All three come from one study, which also names possible causes of the gap [[1]](#sharma-2017 "Sharma et al. (2017) · pp. 15228–15229 and 15235–15237 · Settings, possible causes and best estimate. Size ranges: Table 1, p. 15227. Winter distribution: Fig. 3a, p. 15230. Seasons: p. 15239.").

| Mass | How it was read | What could shift it |
| --- | --- | --- |
| rBC, 17 | Cores weighed up to 225 nm, from March 2012 up to 530 nm; a lognormal fit adds the rest from 80 to 1000 nm; Aquadag curve, masses divided by 0.70 | The fitted share, the Aquadag factor |
| EC, 40 | Carbon that burns at 900 °C with oxygen, after 870 °C in helium, which should limit the charring; no optical correction | Organic carbon counted as EC |
| eBC, 36 | Light loss in the filter at 880 nm, divided by 16.6 m²/g | Other substances that absorb, scattering in the filter |

<a id="theory-10.18.2-p44"></a>
The authors see good reasons to expect that eBC and EC are too high. For the rBC they found no clear error, but they could not rule one out. In their winter average, though, the highest measured point of the rBC mass distribution is also the last one, so the maximum may lie outside. By step 12 of our [checks below](#theory-10.18.2-p49), such a distribution gives only a lower bound. The EC and the eBC, 40 and 36, are close, but they do not confirm each other. From November to May the eBC was higher, and from June to August the EC was. As their best estimate of the soot the authors took the average of rBC and EC.

<a id="theory-10.18.2-p45"></a>
The factor 0.70 comes from a published comparison of Aquadag with soot from diesel and wood smoke. It is already in the 17, so do not divide again. With our 0.75 the rBC would be 17 × 0.70/0.75 = 15.9 ng/m³, and the gap would be wider. The value 16.6 m²/g divides the whole light loss, [also that from scattering in the filter](filter-absorption.md#theory-10.24.1-p53). The sizes differ too: the instrument for eBC sampled all particles, while the other two stopped at 1 µm.

<a id="theory-10.18.2-p46"></a>
Can a mass budget decide which mass is right? The [filter of section 10.14](filter-chemistry.md#theory-10.14.3-p10) holds 15 µg of EC in an explained mass of 392 µg. With EC/rBC = 2.3, as at Alert, rBC would give only 15/2.3 = 6.5 µg. The sum would fall by 2%, [less than its random error](filter-chemistry.md#theory-10.14.3-p27), so the budget cannot decide. Never add EC and rBC, because both count the same soot. Add one of them to the masses from an aerosol mass spectrometer, which [does not see soot](aerosol-mass-spectrometry.md#theory-10.15.1-p7).

### How do we compare two black carbon masses?

<a id="theory-10.18.2-p47"></a>
Six steps compare two finished masses. For the rBC, first ask for the calibration soot and its batch, the size limits, and the share that a fit added. If an Aquadag curve was not converted, divide the mass by 0.75 and multiply the size limits by 1.10. This is only approximate, above all for cores heavier than 24 fg. The brackets hold the numbers of our invented air.

1. Average both methods over the same hours.
2. Convert both to air volumes at the same temperature and pressure.
3. Write down the largest particle size of each method. If they differ, large soot can explain part of a difference.
4. Against a filter, calculate rBC/EC. Write the heating program and the optical correction beside it. If the rBC is a lower bound, so is this ratio. [2.61/2.09 = 1.25 for NIOSH870]
5. Against absorption, calculate $\alpha=\sigma_\text{ap}/M_\text{rBC}$, or use the EC in place of $M_\text{rBC}$. If the instrument reports eBC, first multiply it by the value that it assumed. This returns absorption only if the value is for absorption, such as 7.77 m²/g. With 16.6 m²/g it returns the light loss in the filter, which must be [corrected first](filter-absorption.md#theory-10.24.1-p53). Write the wavelength and the mass method beside $\alpha$. If $M_\text{rBC}$ is a lower bound, $\alpha$ is an upper bound. [1.30 × 7.77 = 10.1 Mm⁻¹, and 10.1/2.61 = 3.87 m²/g at 880 nm, by rBC]
6. If you can, change one cause and see which reading moves. For the eBC, remove the coating with heat. For the EC, use a second heating program. The rBC has no such simple change, so test its curve: [weigh bare cores of the sample](#theory-10.18.2-p53).

<a id="theory-10.18.2-p48"></a>
A reading that moves in step 6 depends on this cause. It is not wrong for that reason, and a reading that stays is not proved right. Agreement is no proof either. If the assumed value of an eBC was chosen so that it fits EC, the eBC must agree with that EC.

### How do we get an rBC mass that we can compare?

<a id="theory-10.18.2-p49"></a>
First calibrate the SP2, then measure the air. The work ends in one of two results: a total with fitted tails, or a lower bound. Steps 11 to 13 decide which. If one of them says *stop*, add no tails. Report $M_\text{seen}$ plus the least mass of step 9 as a lower bound, and go on with step 14. The brackets hold the numbers of our invented air, with limits of 80 and 500 nm.

**Calibrate with fullerene soot.**

1. Let soot particles of many sizes into the SP2. Raise the laser power until the ratio of the two glow signals stops changing, then keep this power.
2. Select particles of one mass per charge with a mass classifier, or of one mobility diameter with a DMA. Make a histogram of the signals $S$ and note the first peak. Repeat for about ten sizes, spread over the whole range that you want to weigh.
3. Give each peak its mass $m$. With a mass classifier, it is the selected mass per charge, for one charge. With a DMA, take it from the [table above](#theory-10.18.2-p9), or from its source for other sizes.
4. Fit a smooth curve that gives $m$ for every $S$.
5. Find the lower limit. Count particles of one size, selected as in step 2, with the SP2 and with a particle counter. Go to smaller sizes until the SP2 counts fewer. Without a counter, use 1 fg, or 100 nm, and say that it was not tested. Otherwise convert the last good $S$ to a mass $m_\text{lo}$ with the curve, and the mass to $D_\text{lo}=(6m_\text{lo}/\pi\rho)^{1/3}$. [0.48 fg, 80 nm]
6. Find the upper limit. The mass $m_\text{hi}$ belongs to the largest $S$ below saturation, or to the heaviest calibration particle if that is lighter. Convert it to $D_\text{hi}$. [118 fg, 500 nm, with a mass classifier. A DMA reaches at most 115 fg, 496 nm]

<details>
<summary>Show the changes if you have only Aquadag</summary>

In steps 2 and 3, one size is enough, the one of 8.9 fg ($D_m$ = 300 nm). In step 4, draw a straight line from zero through this point, and divide all masses on it by 0.75. In step 5, set the lower limit to at least 1 fg, or 100 nm, because the line was not tested below. In step 6, set the upper limit to at most 24 fg, or 294 nm, which is our choice. For the particle of our first example, the line gives 1.63 fg before the division, and 1.63/0.75 = 2.17 fg after it.

</details>

**Measure the air.**

7. Convert every $S$ between the limits to $m_\text{rep}$ and $D_c$. Count the particles above the upper limit separately. [0.097 per cm³ above it]
8. Calculate $M_\text{seen}=\sum m_\text{rep}/(Qt)$, with $Q$ at a stated temperature and pressure. [2.38 µg m⁻³]
9. Find the least mass above the upper limit. Multiply the count above it by $m_\text{hi}$. [0.097 per cm³ × 118 fg = 11 fg per cm³, or 0.01 µg m⁻³, because 1 fg per cm³ is 0.001 µg m⁻³]
10. Find the most mass above the upper limit. Multiply the same count by the mass of the heaviest core that the inlet lets through. Inlets are rated by the aerodynamic diameter at which half of the particles pass. We ignore the few larger ones. For an open core $D_c$ can be 1.16 times as large as this rating. [Our inlet is rated at 1000 nm, so cores up to 1160 nm may pass. Each holds at most (1160/500)³ = 12.5 times $m_\text{hi}$. Together 0.14 µg m⁻³]
11. Compare the most mass with $M_\text{seen}$. If it is above 10%, our choice, stop. To avoid this, raise the upper limit with a less sensitive detector, or measure with an inlet of a smaller rated size. With the smaller inlet, the result holds only for soot below that size. [0.14/2.38 = 6%, go on]
12. Plot the mass per interval of $\ln D_c$. If the highest interval is the first or the last one, the maximum may lie outside, so stop. [Maximum at 155 nm, go on]
13. Fit one lognormal curve between the limits: a parabola $p_0+p_1x+p_2x^2$ through the logarithm of the mass per interval, with $x=\ln(D_c/100\text{ nm})$ and all intervals with equal weight. Each interval needs at least about ten cores. If one has fewer, measure longer or use wider intervals. If the curve does not follow the data, stop. Then $\ln(D_\text{med}/100\text{ nm})=-p_1/(2p_2)$ and $\ln g=1/\sqrt{-2p_2}$. Calculate $f$ from [Equation 10.18.2.3](#theory-10.18.2-eq3), and $M_\text{rBC}=M_\text{seen}/f$. [$D_\text{med}$ = 155 nm, $g$ = 1.6, $f$ = 0.914, $M_\text{rBC}$ = 2.61 µg m⁻³]
14. Bound the small cores, which the fit cannot show. Heat the air so that coatings and volatile particles evaporate, count all particles that remain, and correct for losses in the heater. Subtract the weighed cores and the cores above the upper limit, and multiply the rest by $m_\text{lo}$. If the counter sees them, the cores below the lower limit cannot hold more mass than this. Always report this bound. If you have a fit, compare the bound with its lower tail. If the difference is more than 14% of $M_\text{rBC}$, our choice, write that $M_\text{rBC}$ is not confirmed for small cores. Without a heated count, write that small cores were not tested. [2000 − 1000 = 1000 per cm³, times 0.48 fg, is 0.48 µg m⁻³. The fit put 0.21 there. The difference, 0.27, is 10% of 2.61]
15. Repeat the result for a calibration error of ±14%, without tails, and with twice the tails. If you stopped, multiply your lower bound by 0.86. This new bound holds only if the calibration error is not larger than 14% and nothing else that glows was counted.

| $M_\text{rBC}$ (µg m⁻³) | Masses × 0.86 | Masses × 1 | Masses × 1.14 |
| --- | ---: | ---: | ---: |
| No tails | 2.05 | 2.38 | 2.72 |
| Fitted tails | 2.24 | 2.61 | 2.97 |
| Twice the tails | 2.43 | 2.83 | 3.23 |

<a id="theory-10.18.2-p50"></a>
Step 1 follows a published test of the laser power [[7]](#laborde-2012b "Laborde et al. (2012b) · p. 3079 · Ratio of the glow signals as a test of the laser power."), and step 14 a method named in the study of the five campaigns [[10]](#pileci-2021 "Pileci et al. (2021) · pp. 1390–1392 · Upper bound from a particle count, 30% assumption, and aerodynamic size of a bare core."). The factor 1.16 in step 10 comes from the same study, for one core size. It calculated that a bare core with $D_c$ = 722 nm has an [aerodynamic diameter](../properties/equivalent-diameters.md#theory-3.4-p1) of about 625 nm if it is open, and 970 nm if it is compact.

<a id="theory-10.18.2-p51"></a>
We ran steps 7 to 14 on four changed cases. In one, we add 0.50 µg m⁻³ of soot in a separate group of small cores, with a mass median of 50 nm and a geometric standard deviation of 1.4. In the last, we add 1.00 µg m⁻³ of large cores instead, with a mass median of 1500 nm and a deviation of 1.3, and an inlet that lets cores up to 2500 nm through.

| Case (all in µg m⁻³) | $M_\text{seen}$ | $M_\text{rBC}$ | Small cores hold at most (step 14) | True total |
| --- | ---: | ---: | ---: | ---: |
| Our air, 80 to 500 nm | 2.38 | 2.61 | 0.48 | 2.61 |
| Lower limit of 120 nm | 1.83 | 2.61 | 2.62 | 2.61 |
| Aquadag curve, not converted | 1.79 | 1.96 | 0.36 | 2.61 |
| Small cores added | 2.43 | 2.69 | 3.86 | 3.11 |
| Large cores added | 2.38 | at least 2.45 | 0.48 | 3.61 |

<a id="theory-10.18.2-p52"></a>
With small cores added, the fit misses 0.42 µg m⁻³. Only step 14 warns us, so we report 2.69 as not confirmed for small cores, with the bound of 3.86. With large cores added, the fit alone would give 2.61 again. But the count above the limit allows large cores up to 7.7 µg m⁻³, so step 11 says stop. With a lower limit of 120 nm the result is right, but the bound is too wide to confirm it.

<a id="theory-10.18.2-p53"></a>
One error passes all these steps: a sample that does not glow like the calibration soot. With the unconverted Aquadag curve the fit is perfect, and no step gives a warning. If the sample glows more than the reference, even a lower bound can lie above the truth. A second calibration material does not help, because its ratio to the first is the same for every sample. Test the sample itself. Evaporate its coatings, select bare cores of one mass with a mass classifier, and see whether the curve returns this mass. Diesel soot and soot from outside air were compared with fullerene soot in this way [[2]](#laborde-2012a "Laborde et al. (2012a) · Abstract, p. 1031 · Heated and weighed soot as calibration, and material left after heating."). In that study up to 30% of the mass could still be other material after the heating, so the test has its own error.

<a id="theory-10.18.2-p54"></a>
Steps 11 to 13 are strict. Step 11 would stop our fit for limits of 80 and 300 nm, although it is right. A converted Aquadag line, used from 100 to 294 nm, gives only a lower bound for our air, 2.06 µg m⁻³.

<a id="theory-10.18.2-p55"></a>
A report for our air can read: “The rBC mass is 2.61 µg m⁻³ (temperature and pressure named), by incandescence, calibrated with fullerene soot (batch named, curve not from Aquadag). Cores from 80 to 500 nm, for 1800 kg m⁻³, were weighed and gave 2.38. A lognormal fit added the rest. Cores above 500 nm hold at most 0.14, for an inlet rated at 1000 nm. A calibration error of ±14%, shared by all particles, changes 2.61 to 2.24 or 2.97. The curve was not tested with cores from this air. By the count of heated particles, cores below 80 nm hold at most 0.48, and the fit put 0.21 there. The ratio rBC/EC is 1.25 for NIOSH870 with transmittance.” In Particula, the [reader for ARM files](../../guide/data-model/arm-aerosol.md) returns the total rBC mass of an SP2. The size limits and the calibration stay in the original file.

### Check your understanding

1. Our coated particle of 8.68 fg loses its whole coating in a heater, and the core does not change. What happens to its whole mass, its glow, its scattering at 1064 nm and its absorption at 880 nm?
2. An SP2 with an unconverted Aquadag curve reports 0.50 µg m⁻³. A filter in the same air gives 0.70 µg m⁻³ of EC. Convert the rBC approximately, and calculate rBC/EC before and after. Does the new ratio prove that both masses are right?
3. In one hour of air, $\sigma_\text{ap}$ is 14.0 Mm⁻¹ at 880 nm, rBC is 2.0 µg m⁻³ and EC is 1.6 µg m⁻³. Calculate $\alpha$ with each mass. Which value is the property of the soot?

<details>
<summary>Show the answers</summary>

1. The whole mass falls from 8.68 to 2.17 fg. The glow stays the same. In the coated-sphere model the scattering falls by a factor of 7.8 and the absorption by a factor of 1.59. The real fall in absorption can be smaller, if the core was not in the center.
2. The converted mass is 0.50/0.75 = 0.67 µg m⁻³. The ratio rises from 0.50/0.70 = 0.71 to 0.71/0.75 = 0.95. This does not prove it. The SP2 may miss small cores while the heating program loses EC, and two such errors can cancel.
3. With rBC, $\alpha$ = 14.0/2.0 = 7.0 m²/g. With EC, $\alpha$ = 14.0/1.6 = 8.75 m²/g. The data cannot say which one belongs to the soot. Report each value with its mass method.

</details>

### So do the three methods give the same mass?

> Not in general, and none of them is the true mass. Over many sites rBC and EC can agree on average, but at one site they can differ by half, and at Alert by a factor of two or more. The rBC is the carbon that glows like the reference soot, in the sizes that the SP2 can weigh, and a fit may add the rest. The EC is the carbon that burns only when oxygen enters, in one heating program. The eBC is lost light, divided by the loss assumed for one gram of soot. The methods agree if their references fit the sample and no soot is missed, but also if they share a reference or if errors cancel. So name the method and its reference with every mass, and change one cause to see what each reading depends on.

<a id="theory-10.18.2-p56"></a>
We now have three numbers for soot, one component of the particles. The last section of this chapter, on [chemical composition and mass closure](mass-closure.md#theory-10.3-p1), adds all components and asks what part of the weighed mass they explain.

[Part III opening and symbols](../parts/part-ii/index.md) · [Index for Part III](../parts/part-ii/subject-index.md)

## Sources

<a id="sharma-2017"></a>
[1] Sangeeta Sharma and colleagues (2017). *An evaluation of three methods for measuring black carbon in Alert, Canada*. Atmospheric Chemistry and Physics 17, 15225–15243. [DOI 10.5194/acp-17-15225-2017](https://doi.org/10.5194/acp-17-15225-2017). Read in part: pp. 15227–15229 and 15232–15239. Return to [the three means](#theory-10.18-p1), [the paired medians](#theory-10.18-p2), [the laser beam](#theory-10.18.1-p1) or [the causes at Alert](#theory-10.18.2-p43).

<a id="laborde-2012a"></a>
[2] M. Laborde and colleagues (2012). *Sensitivity of the Single Particle Soot Photometer to different black carbon types*. Atmospheric Measurement Techniques 5, 1031–1043. [DOI 10.5194/amt-5-1031-2012](https://doi.org/10.5194/amt-5-1031-2012). Read in part: pp. 1031–1040. Return to [the times in the beam](#theory-10.18.1-p2), [the detectors](#theory-10.18.1-p3), [the recommended reference](#theory-10.18.2-p6), [the changing ratio](#theory-10.18.2-p7), [the second charge](#theory-10.18.2-p11), [the test of the sample](#theory-10.18.2-p53) or [the delay](#theory-10.18.2-p26).

<a id="yuan-2021"></a>
[3] Jinfeng Yuan and colleagues (2021). *Variability in the mass absorption cross section of black carbon (BC) aerosols is driven by BC internal mixing state at a central European background site (Melpitz, Germany) in winter*. Atmospheric Chemistry and Physics 21, 635–655. [DOI 10.5194/acp-21-635-2021](https://doi.org/10.5194/acp-21-635-2021). Read in part: pp. 638–639 and 644. Return to [small cores](#theory-10.18.1-p7), [the temperature](#theory-10.18.1-p9) or [the absorption at Melpitz](#theory-10.18.2-p36).

<a id="petzold-2013"></a>
[4] A. Petzold and colleagues (2013). *Recommendations for reporting "black carbon" measurements*. Atmospheric Chemistry and Physics 13, 8365–8379. [DOI 10.5194/acp-13-8365-2013](https://doi.org/10.5194/acp-13-8365-2013). Read in part: pp. 8372–8373. Return to [the temperature](#theory-10.18.1-p9).

<a id="moteki-2010"></a>
[5] Nobuhiro Moteki and Yutaka Kondo (2010). *Dependence of laser-induced incandescence on physical properties of black carbon aerosols: measurements and theoretical interpretation*. Aerosol Science and Technology 44, 663–675. [DOI 10.1080/02786826.2010.484450](https://doi.org/10.1080/02786826.2010.484450). Abstract only. Return to [the temperature](#theory-10.18.1-p9) or [the size limit of the equation](#theory-10.18.1-p14).

<a id="slowik-2007"></a>
[6] Jay G. Slowik and colleagues (2007). *An inter-comparison of instruments measuring black carbon content of soot particles*. Aerosol Science and Technology 41, 295–314. [DOI 10.1080/02786820701197078](https://doi.org/10.1080/02786820701197078). Abstract only. Return to [coated flame soot](#theory-10.18.1-p15).

<a id="laborde-2012b"></a>
[7] M. Laborde and colleagues (2012). *Single Particle Soot Photometer intercomparison at the AIDA chamber*. Atmospheric Measurement Techniques 5, 3077–3097. [DOI 10.5194/amt-5-3077-2012](https://doi.org/10.5194/amt-5-3077-2012). Read in part: pp. 3078–3080, 3082–3084, 3086–3089 and 3093–3095. Return to [the coating step](#theory-10.18.1-p16), [the signal ratio](#theory-10.18.2-p3), [two calibration curves](#theory-10.18.2-p5), [the converted line](#theory-10.18.2-p7), [the size limits](#theory-10.18.2-p12), [the inferred thickness](#theory-10.18.2-p29), [two cross sections](#theory-10.18.2-p39) or [the published tests](#theory-10.18.2-p50).

<a id="lamb-2019"></a>
[8] Kara D. Lamb (2019). *Classification of iron oxide aerosols by a single particle soot photometer using supervised machine learning*. Atmospheric Measurement Techniques 12, 3885–3906. [DOI 10.5194/amt-12-3885-2019](https://doi.org/10.5194/amt-12-3885-2019). Read in part: pp. 3887 and 3890. Return to [iron oxide](#theory-10.18.1-p18).

<a id="corbin-2019"></a>
[9] Joel C. Corbin and Martin Gysel-Beer (2019). *Detection of tar brown carbon with a single particle soot photometer (SP2)*. Atmospheric Chemistry and Physics 19, 15673–15690. [DOI 10.5194/acp-19-15673-2019](https://doi.org/10.5194/acp-19-15673-2019). Read in part: pp. 15673 and 15684–15685. Return to [tar](#theory-10.18.1-p19).

<a id="pileci-2021"></a>
[10] Rosaria E. Pileci and colleagues (2021). *Comparison of co-located refractory black carbon (rBC) and elemental carbon (EC) mass concentration measurements during field campaigns at several European sites*. Atmospheric Measurement Techniques 14, 1379–1403. [DOI 10.5194/amt-14-1379-2021](https://doi.org/10.5194/amt-14-1379-2021). Read in part: pp. 1380 and 1382–1397. Return to [tar](#theory-10.18.1-p19), [spark soot](#theory-10.18.1-p20), [the missing standard](#theory-10.18.2-p8), [the size limits](#theory-10.18.2-p12), [hidden small cores](#theory-10.18.2-p21), [charring](#theory-10.18.2-p28), [the five campaigns](#theory-10.18.2-p40), [the open causes](#theory-10.18.2-p41), [all pairs](#theory-10.18.2-p42) or [the published tests](#theory-10.18.2-p50).

<a id="gysel-2012"></a>
[11] M. Gysel and colleagues (2012). *Technical Note: The single particle soot photometer fails to reliably detect PALAS soot nanoparticles*. Atmospheric Measurement Techniques 5, 3099–3107. [DOI 10.5194/amt-5-3099-2012](https://doi.org/10.5194/amt-5-3099-2012). Read in part: pp. 3102–3103. Return to [spark soot](#theory-10.18.1-p20).

<a id="baumgardner-2012"></a>
[12] D. Baumgardner and colleagues (2012). *Soot reference materials for instrument calibration and intercomparisons: a workshop summary with recommendations*. Atmospheric Measurement Techniques 5, 1869–1887. [DOI 10.5194/amt-5-1869-2012](https://doi.org/10.5194/amt-5-1869-2012). Read in part: pp. 1881–1882. Return to [the recommended reference](#theory-10.18.2-p6).

<a id="gysel-2011"></a>
[13] M. Gysel and colleagues (2011). *Effective density of Aquadag and fullerene soot black carbon reference materials used for SP2 calibration*. Atmospheric Measurement Techniques 4, 2851–2858. [DOI 10.5194/amt-4-2851-2011](https://doi.org/10.5194/amt-4-2851-2011). Read in part: pp. 2852–2857. Return to [the mass curves](#theory-10.18.2-p9).

<a id="taylor-2015"></a>
[14] J. W. Taylor and colleagues (2015). *Assessment of the sensitivity of core/shell parameters derived using the single-particle soot photometer to density and refractive index*. Atmospheric Measurement Techniques 8, 1701–1718. [DOI 10.5194/amt-8-1701-2015](https://doi.org/10.5194/amt-8-1701-2015). Read in part: pp. 1709–1712, and §S1 of the supplement. Return to [random and shared error](#theory-10.18.2-p22) or [the assumed index](#theory-10.18.2-p30).

<a id="cappa-2012"></a>
[15] Christopher D. Cappa and colleagues (2012). *Radiative absorption enhancements due to the mixing state of atmospheric black carbon*. Science 337, 1078–1081. [DOI 10.1126/science.1223447](https://doi.org/10.1126/science.1223447). Read in part: pp. 1078–1080. Return to [measured absorption](#theory-10.18.2-p27).

<a id="liu-2015"></a>
[16] Shang Liu and colleagues (2015). *Enhanced light absorption by mixed source black and brown carbon particles in UK winter*. Nature Communications 6, 8435. [DOI 10.1038/ncomms9435](https://doi.org/10.1038/ncomms9435). Read in part: article pp. 1–3. Return to [measured absorption](#theory-10.18.2-p27).

<a id="liu-2017"></a>
[17] Dantong Liu and colleagues (2017). *Black-carbon absorption enhancement in the atmosphere determined by particle mixing state*. Nature Geoscience 10, 184–188. [DOI 10.1038/ngeo2901](https://doi.org/10.1038/ngeo2901). Read in part: pp. 3–6 of the accepted manuscript. Return to [weighing the coating](#theory-10.18.2-p32).

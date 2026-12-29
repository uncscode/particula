---
theorySection: true
theorySymbols:
  P: local-lens-transmission@theory-10.15.1-p6
  k: local-organic-matter-per-organic-carbon@theory-10.15.2-p8
  c: local-mass-concentration@theory-10.15.3-p1
  Q: local-lens-air-flow@theory-10.15.3-p1
  E: local-collection-efficiency@theory-10.15.3-p1
  I: local-ion-rate@theory-10.15.3-p1
  W: local-nitrate-molar-mass@theory-10.15.3-p2
  N: local-avogadro-number@theory-10.15.3-p2
  ε: local-nitrate-ionization-efficiency@theory-10.15.3-p2
  R: local-relative-ionization-efficiency@theory-10.15.3-p2
  s: local-species-subscript@theory-10.15.3-p1
  f: local-ammonium-nitrate-mass-fraction@theory-10.15.3-p11
  r: local-ammonium-ratio@theory-10.15.3-p11
  m: local-mass@theory-10.15.3-p21
description: Follow one day of particles through an aerodynamic lens, a hot vaporizer and a mass spectrometer, then calculate which mass the spectrum misses and which part a collection efficiency can restore.
---

# 10.15 Aerosol mass spectrometry and chemical speciation monitors

<a id="theory-10.15"></a>
<a id="theory-10.15-fig1"></a>
![One bar of arriving particle mass, 392 µg, split into four parts. Seen, 132 µg, stands beside a small spectrum. The missing parts are 132 µg that bounces off, 83 µg too large for the lens, and 45 µg of soot and dust. A bracket over seen and bounced reads corrected, 264 µg.](../../images/aerosol-mass-spectrometry/toc.svg)

<a id="theory-10.15-p1"></a>
An aerosol mass spectrometer evaporates particles as they arrive and weighs the pieces of their molecules. What mass is missing from its spectrum? On the day we follow, 260 of 392 µg, or two thirds. We keep the invented mixture of the [previous section](filter-chemistry.md#theory-10.14.1-p3), in which the 392 µg of dry particles come from 24.0 m³ of air and reach a filter. The instrument draws far less air, so we scale all its masses to the same 24.0 m³. Of the 392 µg, 45 µg is elemental carbon (soot) and dust, which does not evaporate on the hot surface. Another 83 µg is in particles too large for the lens, the row of openings at the entrance that focuses particles into a beam. The other 264 µg passes the lens, but half of it bounces off the hot surface before it evaporates. The spectrum shows the other half, 132 µg. Only the bounce has a correction that needs no other instrument. We divide by the **collection efficiency** $E$, the share of the evaporable mass behind the lens that does evaporate. A rule from other studies estimates $E$ from the composition. For this day it gives its lowest value, 0.50, and the result is 264 µg, or 67% of the arriving mass. The remaining 128 µg needs other instruments.

## Knowledge graph

<a id="theory-10.15-fig2"></a>
<img src="../../images/aerosol-mass-spectrometry/graph.svg" width="510" alt="Map titled Which mass reaches the spectrum, and what is missing? 392 µg of arriving particles hold 212 µg of salts, 135 of organic matter, 15 of elemental carbon and 30 of dust. They enter the lens, which loses 83 µg that is too large. At the vaporizer, 132 µg bounces off, and 45 µg, elemental carbon and dust, does not evaporate, although most dust already stops at the lens. The vapour passes an electron beam and becomes ions, and a mass spectrometer records ion rates. Converted with a calibration and the air flow, they give the largest box: seen, 132 of 392 µg. Division by the collection efficiency E of 0.50 returns only the bounce and gives a corrected mass of 264 µg. It is compared with a filter of 392 µg, which also holds the 83 and 45 µg." />

<a id="theory-10.15-p2"></a>
Read the map from the top. *Arriving particles* enter the *Lens*, which loses those that are too large. The *Vaporizer* turns what sticks into vapour. Some particles bounce off it, and elemental carbon and dust do not evaporate. We count all 45 µg of them here, although most dust already stops at the lens. The *Electron beam* turns the vapour into ions, which are charged molecules or charged pieces of them. The *Mass spectrometer* sorts the ions and records *Ion rates*. A calibration and the air flow convert the rates to mass and give the largest box, *Seen*. Dividing by $E$ returns only the bounce and gives the *Corrected mass*. The *Filter* also holds the two losses that $E$ cannot return. Why does each step lose what it loses?

<a id="theory-10.15.1"></a>
## 10.15.1 Aerodynamic lenses and vaporization

<a id="theory-10.15.1-p1"></a>
Two related instruments use the path in the figure. The **aerosol mass spectrometer** (AMS) can also measure particle size. The **aerosol chemical speciation monitor** (ACSM) is a simpler version for long unattended records. Both report five species: organic matter, sulfate, nitrate, ammonium and chloride. Our day has no chloride.

<a id="theory-10.15.1-fig1"></a>
<img src="../../images/aerosol-mass-spectrometry/instrument.svg" width="510" alt="Side view titled Two flights, and where mass is lost. From left to right, particles pass an inlet, a lens and a chopper, which only an AMS has, and hit a vaporizer at 600 °C. In the lens, one particle is too large and hits a plate, and some too small ones leave the beam. At the vaporizer, one particle bounces off, and dust and elemental carbon do not evaporate. Vapour crosses an electron beam, and the ions fly up through the mass spectrometer to a detector. The particle flight, from chopper to vaporizer, takes milliseconds and gives size. The ion flight takes microseconds and gives m/z." />

**Figure 10.15.1.1.** Mass is lost in two places, the lens and the vaporizer. The drawing is schematic and not to scale. An ACSM has no chopper and does not measure the particle flight. The classic ACSM also has no ion flight, because it uses another kind of mass spectrometer.

<a id="theory-10.15.1-p2"></a>
The **aerodynamic lens** is a tube with a row of small openings that leads from the air into a vacuum. It presses the particles into a narrow beam while pumps remove most of the gas. The ratio of particles to gas becomes about 10⁷ times higher in the instrument than in the sampled air [[1]](#canagaratna-2007 "Canagaratna et al. (2007) · p. 189 · Enrichment of particles over gas.").

### Which size decides whether a particle passes?

<a id="theory-10.15.1-p3"></a>
The size that matters is the **vacuum aerodynamic diameter**. For a compact sphere it is the physical diameter times the density in g cm⁻³ [[1]](#canagaratna-2007 "Canagaratna et al. (2007) · Eq. 6 and its text · Vacuum aerodynamic diameter."). A sphere of 258 nm with a density of 1.55 g cm⁻³ has a vacuum aerodynamic diameter of 400 nm. The [aerodynamic diameter in air](../properties/equivalent-diameters.md#theory-3.4.2-p1) of an ordinary inlet grows more slowly with density, so the two must not be mixed.

<a id="theory-10.15.1-p4"></a>
The common lens is called a PM₁ lens, although its cut is neither sharp nor exactly at 1 µm. One such lens passed half of the particles at 47 nm and half at 830 nm. That was measured near 790 mbar, and the upper limit moves with outside pressure [[2]](#kim-2025 "Kim et al. (2025) · §3.3.1, p. 390 · 50% points of one PM1 lens near 790 mbar."). Our day is at 830 mbar, so we use these two points.

### How much of our day passes the lens?

<a id="theory-10.15.1-p5"></a>
About three quarters of the material that could evaporate. Our filter stands behind an inlet for particles up to about 2.5 µm (PM₂.₅), but the instrument has a PM₁ lens. We draw a simple curve through the two measured points. It passes everything from 70 to 500 nm. On a logarithmic size axis it falls in straight lines through one half at 47 and 830 nm, and reaches zero at 32 nm and 1.38 µm. The particles follow the [fine mode of the filter section](filter-gravimetry.md#theory-10.12.1-fig1), with half of the mass above 0.40 µm in air and a geometric standard deviation of 2.0. For a density of 1.60 g cm⁻³ the physical diameter is about 0.30 µm, and 1.60 × 0.30 = 0.48 µm in vacuum.

<a id="theory-10.15.1-p6"></a>
Let $P$ be the **lens transmission**, the share of the evaporable mass that the lens passes. We calculate $P=0.76$. It ranges from 0.74 to 0.80 for densities from 1.8 to 1.3 g cm⁻³. The size distribution is assumed, not measured. We also assume that all fine species share one size distribution, so the same $P$ applies to each. Almost all of the loss is at the large end. Only about 0.1% of the evaporable mass is too small, so we call the whole loss “too large”.

### What evaporates, and what does not?

<a id="theory-10.15.1-p7"></a>
The beam hits a **vaporizer**, a hot metal surface at about 600 °C. Material that evaporates there is called **nonrefractory** [[3]](#shilling-2021 "Shilling & Levin (2021), DOE/SC-ARM-TR-271 · §1.0, p. 1 · Operational definition of nonrefractory."). All other material is **refractory**. The definition includes speed: the material must evaporate fast enough in the vacuum. Soot, mineral dust, fly ash, metal oxides and sea salt are not quantified. A coating of sulfate or organic matter on a soot core is detected, because the coating evaporates and leaves the core behind [[1]](#canagaratna-2007 "Canagaratna et al. (2007) · p. 193 · Fast evaporation, refractory materials and internal mixtures."). To ask how much organic material was in the particles before heating, consider [partitioning between particles and vapor](../thermodynamics/organic-partitioning.md#theory-4.3.2-p1).

<a id="theory-10.15.1-p8"></a>
Sea salt shows why speed matters. Sodium chloride gives a small, slow signal, not zero. One study saw it even with a vaporizer at 720 °C. An ACSM finds particles by comparing normal air with filtered air. If salt from the last sample is still evaporating while the filtered air is measured, part of the difference can even become negative [[4]](#tobler-2020 "Tobler et al. (2020) · Abstract, p. 5293, and §3.2, p. 5295 · Slow chloride signals and negative differences.").

### Why keep the losses apart?

<a id="theory-10.15.1-p9"></a>
Each loss has its own cause and its own remedy.

| Reason | Where | Mass lost (µg) | How to find it |
| --- | --- | ---: | --- |
| Refractory: elemental carbon 15 µg, dust 30 µg | Vaporizer, but most dust at the lens | 45 | Measure both separately |
| Too large for the lens | Lens | 83 | Use the same size cut, or measure the size distribution |
| Bounced | Vaporizer | 132 | Divide by the collection efficiency |

<a id="theory-10.15.1-p10"></a>
We count all elemental carbon and dust as refractory first, so that no mass is counted twice. Most of our dust is coarse and would already stop at the lens. The other 347 µg is nonrefractory: 87.2 µg of sulfate, 71.3 of nitrate, 53.5 of ammonium and 135 of organic matter. The lens passes 0.76 of it, or 264 µg. How does vapour from these particles become a list of species?

<a id="theory-10.15.2"></a>
## 10.15.2 AMS spectra and ACSM response

<a id="theory-10.15.2-p1"></a>
A **mass spectrum** shows how many ions of each mass arrive. Fast electrons strike the vapour and knock an electron out of each molecule they ionize. Most molecules also break, so we see fragments. The spectrometer sorts the ions by **mass-to-charge ratio**, written m/z: the ion's mass in atomic mass units divided by its number of charges. Here nearly every ion has one charge, so m/z is its mass.

### How does a pattern become a species?

<a id="theory-10.15.2-p2"></a>
Each species leaves a known pattern of fragments. The table lists the main ones [[1]](#canagaratna-2007 "Canagaratna et al. (2007) · Table 1 and p. 194 · Main ion fragments of each species.").

| Species | Main fragments (m/z) | What they are |
| --- | --- | --- |
| Nitrate | 30, 46 | NO⁺, NO₂⁺ |
| Sulfate | 48, 64 | SO⁺, SO₂⁺ |
| Ammonium | 16, 17 | NH₂⁺, NH₃⁺ |
| Organic matter | 43, 44 and many others | For example C₂H₃O⁺, CO₂⁺ |

<a id="theory-10.15.2-p3"></a>
Two sources can share one m/z. At m/z 16, for example, oxygen ions from air and water add to the ammonium signal. A list of rules, the **fragmentation table**, uses other peaks to divide each shared peak among its sources [[1]](#canagaratna-2007 "Canagaratna et al. (2007) · p. 194 · Shared peaks and the fragmentation table."). The method rarely identifies one organic compound. A receptor model starts with those species and asks [how much each emission source contributed](../climate/receptor-models.md#theory-9.4.1-p1).

### Why are there two times of flight?

<a id="theory-10.15.2-p4"></a>
They answer different questions. The **particle flight** gives the size of a particle. In an AMS, a **chopper**, a turning disk with a slit, lets a short burst of particles through and starts a clock. The gas that expands out of the lens speeds small particles up more than large ones. The time to the vaporizer therefore gives the vacuum aerodynamic diameter. The link between speed and size is a calibration with latex spheres of known size [[1]](#canagaratna-2007 "Canagaratna et al. (2007) · pp. 187–192 · Chopper, particle flight and its calibration.").

<a id="theory-10.15.2-p5"></a>
The **ion flight** gives m/z. In a time-of-flight spectrometer, a voltage gives every ion with one charge the same energy, so light ions are faster. The energy is the charge times the voltage, and it equals half the mass times the speed squared. Ions of known mass set the scale. For m/z 46 and 2 kV the speed is 92 km s⁻¹.

| Flight | What is measured | Distance (m) | Example | Time |
| --- | --- | ---: | --- | ---: |
| Particle | Size | 0.40 | 100 nm | 2.0 ms |
| | | | 400 nm | 3.1 ms |
| | | | 1000 nm | 4.2 ms |
| Ion | m/z | 0.50 | m/z 30 | 4.4 µs |
| | | | m/z 46 | 5.5 µs |
| | | | m/z 64 | 6.4 µs |

<a id="theory-10.15.2-p6"></a>
We chose the distances, the voltage and the curve of particle speed, which gives 131 m s⁻¹ at 400 nm. A particle flight here lasts about 300 to 950 times as long as an ion flight. Many spectra can therefore be recorded during one burst, and each size gets its own.

### What does an ACSM leave out?

<a id="theory-10.15.2-p7"></a>
An ACSM gives composition without size. It has no chopper. The classic model has a quadrupole, a filter that lets one m/z through at a time. A valve switches between normal air and air from which a filter has removed the particles. The difference between the two spectra belongs to the particles. The usual result is one record every 30 minutes [[5]](#watson-2017 "Watson (2017), DOE/SC-ARM-TR-196 · §8.0, pp. 6–7, and §6.0, p. 3 · Filtered-air difference and data rate."). Newer ACSMs can use an ion flight, but this does not give particle size. The three losses are the same.

### Can the spectrum give the organic matter per carbon?

<a id="theory-10.15.2-p8"></a>
Yes, if the spectrometer can separate elements. In the previous section, $k=1.8$ was the mass of organic matter per mass of organic carbon, [taken from other studies](filter-chemistry.md#theory-10.14.3-p15). A spectrum of high resolution shows the oxygen and hydrogen atoms per carbon atom, the ratios O:C and H:C. Add the masses of the atoms and divide by the mass of carbon.

<a id="theory-10.15.2-eq1"></a>
[Equation 10.15.2.1](#theory-10.15.2-eq1)

$$
k=\frac{12.011+15.999\,(\text{O:C})+1.008\,(\text{H:C})}{12.011}
=1+1.332\,(\text{O:C})+0.084\,(\text{H:C}).
$$

<a id="theory-10.15.2-p9"></a>
This leaves out nitrogen and sulfur. For O:C = 0.5 and H:C = 1.6 it gives $k=1.80$, the value we assumed. Oxygen decides: 0.1 more in O:C raises $k$ by 0.13, and 0.1 more in H:C by only 0.008. A published fit to ambient data needs only oxygen, $k=1.29\,(\text{O:C})+1.17$, and gives 1.8 at O:C = 0.49. For single test compounds, $k$ from counted atoms had a mean error of 8% [[6]](#canagaratna-2015 "Canagaratna et al. (2015) · Eq. 10, p. 265, and p. 262 · OM:OC from O:C and its error for single standards."). The collection efficiency and the air flow cancel, because O:C compares ions within one organic spectrum. An ACSM of low resolution cannot count the atoms. It can only estimate O:C from m/z 44.

<a id="theory-10.15.2-p10"></a>
Nitrate can disturb this estimate. When ammonium nitrate evaporates, its products can react on the vaporizer or in the ion chamber and form carbon dioxide. This looks like organic CO₂⁺ at m/z 44. Across the instruments tested, the median false signal was 3.4% of the nitrate signal, and it varied widely [[7]](#pieber-2016 "Pieber et al. (2016) · Abstract only · Median false CO2+ relative to nitrate."). For the 54 µg of nitrate that pass our lens, the false signal would equal that of about 2 µg of nitrate.

<a id="theory-10.15.2-p11"></a>
The name “nitrate” is wider than ammonium nitrate. Organic nitrates also form NO⁺ and NO₂⁺ and are included. Their balance is different: the ratio of NO₂⁺ to NO⁺ is about 2.75 times as high for ammonium nitrate as for organic nitrates, and this difference can be used to separate them [[8]](#day-2022 "Day et al. (2022) · Abstract, p. 459, and Eq. 1, p. 461 · Ratio of ratios, 2.75 ± 0.41.").

<a id="theory-10.15.2-p12"></a>
False CO₂⁺ adds to the organic signal, and organic nitrates are counted as nitrate. Neither is a further loss of particles. The spectrum now gives us an ion rate for each species. How much mass does an ion stand for?

<a id="theory-10.15.3"></a>
## 10.15.3 Ionization and collection efficiency

<a id="theory-10.15.3-p1"></a>
Follow one species $s$ from the lens to the counter. Let $c_s$ be its mass per volume of air, in kg m⁻³, counting only particles that the lens passes. Air enters at the flow $Q$, in m³ s⁻¹ at outside temperature and pressure, so $c_s$ is also per volume of outside air. The mass $c_sQ$ enters each second. The collection efficiency $E$ is the share of it that evaporates and does not bounce off or miss the vaporizer. It is not the $E$ of the [liquid sampler](filter-chemistry.md#theory-10.14.1-p7) in the previous section. The detector counts the ion rate $I_s$, in s⁻¹. It is the sum over all fragments of the species, after subtraction of the background.

<a id="theory-10.15.3-p2"></a>
Few molecules become ions. The **ionization efficiency** $\varepsilon$ is the number of ions detected at m/z 30 and 46, the two main fragments of nitrate, per nitrate that evaporates. In an AMS with a quadrupole it was of the order of 10⁻⁶, one in a million. It is measured with ammonium nitrate particles. The hundreds of organic compounds in air cannot all be calibrated, so other species are compared with nitrate per unit of mass, through the **relative ionization efficiency** $R_s$ [[1]](#canagaratna-2007 "Canagaratna et al. (2007) · Eqs. 3 and 5, pp. 196–199 · Relative ionization efficiency and mass concentration."). Let $W$ be the molar mass of nitrate, 0.062 kg mol⁻¹, and $N_{\text{A}}$ Avogadro's number, 6.022 × 10²³ mol⁻¹.

<a id="theory-10.15.3-eq1"></a>
[Equation 10.15.3.1](#theory-10.15.3-eq1)

$$
c_s=\frac{W\,I_s}{E\,R_s\,\varepsilon\,Q\,N_{\text{A}}} .
$$

<a id="theory-10.15.3-p3"></a>
$W$ is nitrate's molar mass for *every* species, because $R_s$ already holds the difference. With $W$ in g mol⁻¹ and $Q$ in cm³ s⁻¹, multiply by 10¹² to get µg m⁻³. The equation assumes that all fragments are assigned to the right species, that the signal grows in proportion to the mass, and that all species share one $E$.

<details class="theory-proof">
<summary>Show full derivation · From an ion rate to a mass concentration</summary>

<a id="theory-10.15.3-p4"></a>
Let species $s$ have the molar mass $W_s$ and the ionization efficiency $\varepsilon_s$, the ions detected per molecule. In one second the mass $c_sQ$ enters and $E\,c_sQ$ evaporates. That is $E\,c_sQN_{\text{A}}/W_s$ molecules, and each gives $\varepsilon_s$ ions on average. For a mixture of organic compounds we know neither $\varepsilon_s$ nor $W_s$, but only their ratio matters. Define $R_s$ as that ratio divided by $\varepsilon/W$, where $\varepsilon$ counts only m/z 30 and 46. Nitrate also makes a few other ions, so its own $R_s$ is 1.1 and not 1.

<a id="theory-10.15.3-eq2" tabindex="-1"></a>
[Equation 10.15.3.2](#theory-10.15.3-eq2) · Molecules, ions, then the reference to nitrate

$$
\begin{aligned}
I_s &= \varepsilon_s\,\frac{E\,c_s\,Q\,N_{\text{A}}}{W_s},
\qquad
\frac{\varepsilon_s}{W_s}=R_s\,\frac{\varepsilon}{W},\\
I_s &= E\,R_s\,\varepsilon\,\frac{Q\,N_{\text{A}}}{W}\,c_s .
\end{aligned}
$$

<a id="theory-10.15.3-p5"></a>
Solve for $c_s$ to get [Equation 10.15.3.1](#theory-10.15.3-eq1). Units check: (kg mol⁻¹)(s⁻¹) divided by (m³ s⁻¹)(mol⁻¹) is kg m⁻³. If no particle evaporates, $E=0$ and $I_s=0$, and no correction can recover the mass.

</details>

### What does one species look like in numbers?

<a id="theory-10.15.3-p6"></a>
Take nitrate. We choose $\varepsilon$ = 1.0 × 10⁻⁶ and $Q$ = 1.40 cm³ s⁻¹. Our invented ion rate is 1.688 × 10⁴ s⁻¹. Usual values of $R_s$ are 1.1 for nitrate, 1.15 for sulfate, 1.4 for organic matter and 3.5 to 6 for ammonium [[1]](#canagaratna-2007 "Canagaratna et al. (2007) · p. 197 · Usual relative ionization efficiencies and the order of magnitude for nitrate."). Nitrate is above 1 because $\varepsilon$ counts only two of its fragments. For ammonium we choose 4.0. We do not know $E$ yet, so we first leave it out. This gives the **uncorrected concentration**, 10¹² × 62.0 × 1.688 × 10⁴ / (1.1 × 10⁻⁶ × 1.40 × 6.022 × 10²³) = 1.13 µg m⁻³. Later in this part we find $E=0.50$ from such uncorrected values. Then $c$ = 1.13/0.50 = 2.26 µg m⁻³. The filter's 2.97 µg m⁻³ times the lens transmission of 0.76 is also 2.26, because we built the ion rate that way.

| Species | Ion rate (s⁻¹) | $R_s$ | $c$ with $E=0.50$ (µg m⁻³) | Share of ions | Share of mass |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sulfate | 2.160 × 10⁴ | 1.15 | 2.76 | 17.2% | 25% |
| Nitrate | 1.688 × 10⁴ | 1.1 | 2.26 | 13.5% | 21% |
| Ammonium | 4.607 × 10⁴ | 4.0 | 1.69 | 36.8% | 15% |
| Organic matter | 4.070 × 10⁴ | 1.4 | 4.28 | 32.5% | 39% |
| Sum | 12.525 × 10⁴ | | 10.99 | 100% | 100% |

<a id="theory-10.15.3-p7"></a>
Ammonium gives the most ions and has the least mass, so a spectrum is not a picture of the mass. $R_s$ must also be calibrated for each instrument. For one ACSM, eight years of calibrations gave 5.91 ± 1.08 for ammonium and 0.78 ± 0.21 for sulfate. They used a fast method that can give errors in both values, and a later full scan gave 4.55 and 0.70 [[9]](#watson-2020 "Watson et al. (2020), DOE/SC-ARM-TR-249 · §3.3, p. 5, and Table 4, pp. 9–10 · Calibration history of one ACSM and errors of the fast method.").

### Why do particles bounce?

<a id="theory-10.15.3-p8"></a>
A solid particle can hit the vaporizer and rebound before it evaporates. A liquid one tends to stick. Published collection efficiencies usually combine three losses: the lens, the spread of the beam past the vaporizer, and the bounce. Our $E$ holds only the last two, because we keep the lens in $P$. Beam spread costs little, about 5% of the signal even for irregular flame soot [[1]](#canagaratna-2007 "Canagaratna et al. (2007) · p. 190, and p. 201 · Beam spread, and the three parts of the collection efficiency."). So $E$ is mostly bounce, and we call its whole loss “bounced”.

<a id="theory-10.15.3-p9"></a>
Composition says something about the phase. Particles rich in ammonium nitrate, and acidic particles, tend to be liquid and stick. Crystalline particles bounce. A rule turns this into a number. For our day it is 0.50, the lowest value that the rule allows. We use the version of the Atmospheric Radiation Measurement (ARM) program of the United States [[3]](#shilling-2021 "Shilling & Levin (2021), DOE/SC-ARM-TR-271 · §§1.0 and 2.0, pp. 1–2 · Phase, composition rule and its limits."). We assume that it describes only bounce and beam spread. If it also held some lens loss, $P$ would count that part twice.

<a id="theory-10.15.3-p10"></a>
The rule holds only under certain conditions. It is for dry particles [[9]](#watson-2020 "Watson et al. (2020), DOE/SC-ARM-TR-249 · §4.1, p. 8 · The rule as a dry collection efficiency."). It is for the standard vaporizer. A newer **capture vaporizer** holds particles in a deep cavity, and far fewer bounce. In one laboratory study ammonium sulfate had an efficiency of about 0.8 in it and 0.4 with the standard one, and for mixed particles in air the authors quote about 1 [[10]](#hu-2017 "Hu et al. (2017) · Conclusions, p. 2917 · Collection efficiencies with the capture and standard vaporizers."). For such mixed particles, dividing by 0.50 would give about twice the true mass.

<a id="theory-10.15.3-p11"></a>
The rule needs two ratios. The first, $f$, is the share of ammonium nitrate in the sum of all reported species. The second, $r$, is the measured ammonium divided by the ammonium that would neutralize the sulfate, nitrate and chloride. Near 1 the particles are neutral, and well below 1 they are acidic. The rule has one formula for each case, and $r$ decides between them. On our day $r$ equals the [ion balance](filter-chemistry.md#theory-10.14.1-p18) $B$ of the previous section, because ammonium is the only positive ion. Sodium or calcium would count in $B$ but not in $r$. The numbers 80, 62, 18, 96 and 35.5 are molar masses in g mol⁻¹ of ammonium nitrate, nitrate, ammonium, sulfate and chloride. The rule takes all nitrate as ammonium nitrate. Organic nitrates make $f$ too high and $r$ too low.

<a id="theory-10.15.3-eq3"></a>
[Equation 10.15.3.3](#theory-10.15.3-eq3)

$$
\begin{aligned}
f &= \frac{80}{62}\,\frac{c_{\text{nitrate}}}{\sum_s c_s},\\
r &= \frac{c_{\text{ammonium}}/18}
{2\,c_{\text{sulfate}}/96+c_{\text{nitrate}}/62+c_{\text{chloride}}/35.5},\\
E_{\text{line}} &=
\begin{cases}
0.0833+0.9167\,f & \text{if } r>0.75,\\
1-0.73\,r & \text{otherwise},
\end{cases}\\
E &= \min\left[1,\ \max\left(0.50,\ E_{\text{line}}\right)\right].
\end{aligned}
$$

<a id="theory-10.15.3-p12"></a>
A shared $E$ cancels in $f$ and $r$, because both are ratios. So first calculate the uncorrected concentrations, then find $E$, and then divide by it once. Apply $R_s$ at the start, because it does not cancel. The equation leaves out one exception. The ammonium needed for neutral particles is 18 times the denominator of $r$. It is 1.69 µg m⁻³ on our day, after division by $E$. If it is below 0.2 µg m⁻³, the ARM rule sets $E$ to 0.50. This limit is a concentration, so $E$ does not cancel in it. ARM tests it on the concentrations in its files, which already include the efficiency entered in the instrument [[3]](#shilling-2021 "Shilling & Levin (2021), DOE/SC-ARM-TR-271 · §2.0, step 7a, p. 2, and Table 1, p. 4 · Low-ammonium limit and the efficiency in the input files.").

<a id="theory-10.15.3-p13"></a>
The rule jumps at $r=0.75$. For $f=0.66$ it gives 0.50 just below and 0.69 just above. A small error in $R_s$ for ammonium can then raise the total by 38% while the air has not changed. Another ARM report puts the limit at 0.7 [[9]](#watson-2020 "Watson et al. (2020), DOE/SC-ARM-TR-249 · §4.1, p. 8 · Ammonium threshold of 0.7.").

### Which efficiency does our day get?

<a id="theory-10.15.3-p14"></a>
The lowest value that the rule allows, 0.50. Our day has $f=0.27$ and $r=1.00$. The line gives 0.33, which is below the floor. So the floor sets $E$ for this day. A comparison of 13 ACSMs used the same floor [[11]](#crenn-2015 "Crenn et al. (2015) · Supplement S3, Eqs. C1 to C3, p. 11 · Composition rule with a floor of 0.5."). The other ARM report gives a floor of 0.45 [[9]](#watson-2020 "Watson et al. (2020), DOE/SC-ARM-TR-249 · §4.1, p. 8 · Floor of 0.45, second-hand."). With 0.45 every corrected mass would be 11% higher. The floor is an empirical choice, not a physical limit. An AMS on an aircraft counted particles larger than about 0.28 µm by the light they scattered between the lens and the vaporizer. Only 0.2 to 0.9 of them gave a measurable spectrum, so the efficiency was sometimes below 0.50 [[12]](#liao-2017 "Liao et al. (2017) · Abstract, p. 3801, and pp. 3802–3803 · Efficiency from light scattering, 0.2 to 0.9, sometimes below the floor."). If the true $E$ of our day were 0.40, the corrected mass would be 20% too low.

<a id="theory-10.15.3-fig1"></a>
<img src="../../images/aerosol-mass-spectrometry/efficiency.svg" width="510" alt="Two panels of collection efficiency E from 0 to 1. Upper panel, neutral sulfate: E is 0.50 until the ammonium nitrate share f reaches 0.45, then rises in a straight line to 1. A dashed line continues below the floor to 0.08. The followed day at f 0.27 is 0.33 on the dashed line and 0.50 on the floor. The nitrate-rich case at f 0.66 has 0.69. Lower panel, acidic sulfate: E falls from 1 as the ammonium ratio r rises, to 0.635 at r 0.50, and meets the floor at r 0.68. Above r 0.75 the upper panel applies." />

**Figure 10.15.3.1.** The floor sets $E$ for our day. Top, neutral particles: solid is the value used, dashed the line without the floor. Bottom, acidic particles. The lines are [Equation 10.15.3.3](#theory-10.15.3-eq3), and the marked cases are three of the invented mixtures in the table under “What if we always use 0.50?”.

<a id="theory-10.15.3-p15"></a>
The program turns the four ion rates into concentrations, then halves the ammonium to make the particles acidic.

```python
import numpy as np

# Order: sulfate, nitrate, ammonium, organic matter
ion_rate = np.array([2.160e4, 1.688e4, 4.607e4, 4.070e4])  # ions/s
relative = np.array([1.15, 1.1, 4.0, 1.4])  # relative ionization efficiency
nitrate_efficiency = 1.0e-6  # ions detected per nitrate evaporated
air_flow = 1.40  # cm^3/s into the lens, at outside temperature and pressure
# The molar mass is nitrate's for every species. 1e12 turns g/cm^3 into µg/m^3.
per_ion = 1e12 * 62.00 / (nitrate_efficiency * air_flow * 6.022e23)
uncorrected = per_ion * ion_rate / relative  # µg/m^3


def collection_efficiency(conc):
    """Composition rule for a dried sample, never below 0.50."""
    sulfate, nitrate, ammonium, _ = conc
    nitrate_share = 80.04 / 62.00 * nitrate / conc.sum()
    ratio = ammonium / (18.04 * (2 * sulfate / 96.06 + nitrate / 62.00))
    line = 0.0833 + 0.9167 * nitrate_share if ratio > 0.75 else 1 - 0.73 * ratio
    return line, np.clip(line, 0.50, 1.0)


for change in (1.0, 0.5):  # the followed day, then half the ammonium
    conc = uncorrected * [1, 1, change, 1]
    line, used = collection_efficiency(conc)
    print(f"line {line:.3f}, E {used:.3f}, µg/m^3:", *np.round(conc / used, 2))
```

<a id="theory-10.15.3-p16"></a>
It prints, with the concentrations in the order sulfate, nitrate, ammonium and organic matter:

```text
line 0.326, E 0.500, µg/m^3: 2.76 2.26 1.69 4.28
line 0.635, E 0.635, µg/m^3: 2.17 1.78 0.67 3.37
```

<a id="theory-10.15.3-p17"></a>
The first line is our table. In the second, the acidic particles stick better, and $E$ rises to 0.635. The program leaves out chloride and the low-ammonium limit.

### What if we always use 0.50?

<a id="theory-10.15.3-p18"></a>
Then the total is too high whenever particles stick better than that, and too low whenever they stick worse. Suppose that the rule is exact, and compare three more invented mixtures.

| Mixture | $f$ | $r$ | $E$ from the rule | Error in the total if 0.50 is used |
| --- | ---: | ---: | ---: | ---: |
| Followed day | 0.27 | 1.00 | 0.50 | 0 |
| Followed day with three times the ammonium nitrate | 0.52 | 1.00 | 0.56 | +12% |
| Nitrate-rich: 60 µg ammonium sulfate, 230 µg ammonium nitrate, 57 µg organic matter | 0.66 | 1.00 | 0.69 | +38% |
| Acidic: all sulfate as NH₄HSO₄, no nitrate, 135 µg organic matter | 0 | 0.50 | 0.635 | +27% |

<a id="theory-10.15.3-p19"></a>
The *fractions* of the species stay right in all four. $E$ divides every species alike, so it cancels when one mass is divided by the total.

### When does one efficiency fail?

<a id="theory-10.15.3-p20"></a>
It fails when the species travel in separate particles. Suppose that the 92 µg of ammonium nitrate of our day forms its own particles, which all stick, and that the other 255 µg of nonrefractory mass bounces with $E=0.50$. Let the lens pass the same share of both. The spectrum now shows too much ammonium nitrate, $f=0.42$ instead of 0.27. That is still below 0.45, where the line leaves the floor, so the rule gives 0.50. Dividing everything by 0.50 doubles the ammonium nitrate. The total is 27% too high, and its composition is wrong as well. The lens can change the composition too, if nitrate sits in larger particles than sulfate, and no shared $E$ repairs that.

### Where did all the mass go?

<a id="theory-10.15.3-p21"></a>
Let $m_{\text{arrive}}$ be the arriving mass and $m_{\text{ref}}$ the refractory part, so $m_{\text{nr}}=m_{\text{arrive}}-m_{\text{ref}}$. The mass behind the counted ions is $m_{\text{seen}}$.

<a id="theory-10.15.3-eq4"></a>
[Equation 10.15.3.4](#theory-10.15.3-eq4)

$$
\begin{aligned}
m_{\text{seen}} &= P\,E\,m_{\text{nr}},\\
m_{\text{arrive}} &= m_{\text{ref}}+(1-P)\,m_{\text{nr}}
+P\,(1-E)\,m_{\text{nr}}+m_{\text{seen}} .
\end{aligned}
$$

<a id="theory-10.15.3-p22"></a>
Assume that the true $E$ is the 0.50 of the rule. In µg, 392 = 45 refractory + 83 too large for the lens + 132 bounced + 132 seen. In 24.0 m³ of air, the seen mass is 5.5 µg m⁻³, the sum of the uncorrected concentrations. Dividing by $E$ gives 264 µg, or 11.0 µg m⁻³. The other 128 µg is still missing, and nothing in the spectrum shows it.

<a id="theory-10.15.3-fig2"></a>
<img src="../../images/aerosol-mass-spectrometry/ledger.svg" width="510" alt="Five stacked bars in µg. Arriving, 392: sulfate 87, nitrate 71, ammonium 54, organic matter 135, elemental carbon 15 and dust 30. Can evaporate, 347, after a loss of 45. Passes the lens, 264, after a loss of 83 that is too large. Seen, 132, after a loss of 132. Seen divided by E, 264: sulfate 66, nitrate 54, ammonium 41 and organic matter 103. The 83 and 45 are still missing." />

**Figure 10.15.3.2.** The efficiency correction returns only the last loss. Each bar is what remains after one step. The mixture is invented and the losses are calculated.

<a id="theory-10.15.3-p23"></a>
The second program follows the ledger with right and wrong values of $E$.

```python
air = 24.0  # m^3 sampled, at outside temperature and pressure
sulfate, others = 87.2, 71.3 + 53.5 + 135.0  # µg; nitrate, ammonium, organic
nonrefractory = sulfate + others
refractory = 15.0 + 30.0  # µg of elemental carbon and dust
arriving = nonrefractory + refractory
print(f"arriving {arriving:.0f} µg, refractory {refractory:.0f}")


def ledger(lens, true_efficiency, used_efficiency):
    """Follow the mass (µg) to the spectrum and back to a reported value."""
    beam = nonrefractory * lens  # leaves the lens and reaches the vaporizer
    seen = beam * true_efficiency  # evaporates before it can bounce off
    reported = seen / used_efficiency
    share = sulfate * lens * true_efficiency / used_efficiency / reported
    too_large, bounced = nonrefractory - beam, beam - seen
    print(f"too large {too_large:.0f}, bounced {bounced:.0f}, ", end="")
    print(f"seen {seen:.0f}, reported {reported:.0f} µg ", end="")
    print(f"or {reported / air:.1f} µg/m^3, sulfate {share:.1%}")


ledger(lens=0.76, true_efficiency=0.50, used_efficiency=1.00)  # not corrected
ledger(lens=0.76, true_efficiency=0.50, used_efficiency=0.50)  # right value
ledger(lens=0.76, true_efficiency=0.50, used_efficiency=0.38)  # wrong value
ledger(lens=1.00, true_efficiency=0.50, used_efficiency=0.38)  # finer particles
```

<a id="theory-10.15.3-p24"></a>
It prints:

```text
arriving 392 µg, refractory 45
too large 83, bounced 132, seen 132, reported 132 µg or 5.5 µg/m^3, sulfate 25.1%
too large 83, bounced 132, seen 132, reported 264 µg or 11.0 µg/m^3, sulfate 25.1%
too large 83, bounced 132, seen 132, reported 347 µg or 14.5 µg/m^3, sulfate 25.1%
too large 0, bounced 174, seen 174, reported 457 µg or 19.0 µg/m^3, sulfate 25.1%
```

<a id="theory-10.15.3-p25"></a>
The share of sulfate never changes, whatever $E$ we use. The third result, 347 µg, equals all the nonrefractory mass that arrived. Why is it still wrong?

### How can we test the efficiency?

<a id="theory-10.15.3-p26"></a>
Compare one species with an independent method, and do not adjust $E$ to it. Sulfate is a good choice. It hardly evaporates from a filter, and [ion chromatography](filter-chemistry.md#theory-10.14.1-p15) measures it well. Our PM₂.₅ filter gives 3.63 µg m⁻³ and the instrument 2.76. The ratio is 0.76 although $E$ is exactly right.

<a id="theory-10.15.3-p27"></a>
The ratio alone cannot separate $E$ from $P$. If $\varepsilon$, $Q$ and the filter are right, the ratio is the product of $P$, the true over the used $E$, and the true over the used $R_s$ of sulfate. We know that our gap is the lens, because we built the day that way. But a true $E$ of 0.38 with no lens loss also gives 0.76, and so does an $R_s$ of 0.87 where we used 1.15. A second species does not separate $E$ from $P$, because both move all species alike if the species have the same sizes. It can show an error in one $R_s$, which moves that species alone, unless it also changes $E$ through the rule. Even a ratio of 1 can mislead: with $P=0.76$, a true $E$ of 0.66 and a used one of 0.50 give 1.00. To separate $E$ from $P$ you need equal size cuts, a measured size distribution, or a light-scattering detector behind the lens, which counts the larger particles just before they hit the vaporizer.

<a id="theory-10.15.3-p28"></a>
Suppose that someone lowers $E$ to 0.38 to make the sulfate agree. The corrected mass becomes 347 µg. With 45 µg of elemental carbon and dust from the filter, the sum is 392 µg, exactly 100%. It agrees for the wrong reason: a lens loss has been booked as bounce. The next day, all particles are small enough for the lens, and $E=0.38$ reads 32% too high. A check that was used to set $E$ cannot also confirm it.

<a id="theory-10.15.3-p29"></a>
In real comparisons the size cuts can move the ratio either way. At Melpitz in Germany, ACSM sulfate was compared with 24-hour filters over more than five years [[13]](#poulain-2020 "Poulain et al. (2020) · §3.1.1, pp. 4977 and 4979 · Sulfate slopes against PM1 filters, with and without the selection of days, and against PM2.5 filters."). Against PM₂.₅ filters, which is our case, the slope was 0.68. As possible causes the authors name the size cuts and coarse sulfate, such as sodium sulfate, that the ACSM does not detect. Against PM₁ filters the slope was 1.45, so there the ACSM read higher. According to the authors, the lens still passes some particles above 1 µm that the PM₁ inlet of the filter removes. On days when PM₁ made up more than 60% of PM₂.₅, which was over 80% of the days, this slope was 0.96.

### How well do we know the mass?

<a id="theory-10.15.3-p30"></a>
Our corrected 10.99 µg m⁻³ has a standard uncertainty of about 17%, and averaging hardly improves it. This number covers only evaporable mass that passed the lens, not the 128 µg that is still missing. A **shared error** in $E$, $\varepsilon$ or $Q$ moves every species and every half hour the same way. It does not average out, but it cancels in the fractions. A **random error** changes from record to record and averages out. The table gives our assumed standard uncertainties as a share of the total. Its parts add as squares. The 15% for $E$ follows one aircraft study, which used 30% for two standard deviations [[14]](#guo-2021 "Guo et al. (2021) · p. 3634 · Collection efficiency uncertainty of 30%, 2σ.").

| Source | Half hour | Mean of 48 half hours | Averages out? |
| --- | ---: | ---: | --- |
| $E$ 15%, $\varepsilon$ 5% and $Q$ 3%, shared by all species | 16.1% | 16.1% | No |
| $R_s$: sulfate 7.5%, ammonium 5%, organic matter 10% | 4.4% | 4.4% | No |
| Random | 4.5% | 0.6% | Yes |
| All together | 17.3% | 16.7% | |

<a id="theory-10.15.3-p31"></a>
Nitrate has no error of its own in $R_s$, because it is part of $\varepsilon$. For the random part we take the detection limits in the ACSM handbook for 30 minutes, 0.3 µg m⁻³ for organic matter, 0.4 for sulfate, 0.2 for nitrate and 0.5 for ammonium [[5]](#watson-2017 "Watson (2017), DOE/SC-ARM-TR-196 · §6.5, p. 6 · Detection limits, 3σ, 30 minutes."). They are three standard deviations, so we divide by 3. We also divide by $E$, assuming that the limits were given before that correction.

<a id="theory-10.15.3-p32"></a>
Agreement between instruments of one kind is a different quantity. The 13 ACSMs agreed with each other within 9% for the total, 28% for sulfate and 36% for ammonium, at about two standard deviations [[11]](#crenn-2015 "Crenn et al. (2015) · Abstract, p. 5064, and p. 5076 · Reproducibility among 13 instruments, k = 2."). They shared the same rule for $E$ and the same $R_s$ for sulfate, so an error in either would not appear. Agreement is not accuracy.

<a id="theory-10.15.3-p33"></a>
One day cannot prove a lens loss either. Add the shared error, the error in $R_s$ of sulfate and 5% for the chromatography as squares, in percent: √(16.1² + 7.5² + 5²) = 18. A true sulfate ratio of 1 would therefore be measured with a standard uncertainty of about 0.18. Our gap of 0.24 is only 1.3 times that. More days help little, because the error is shared.

### How do we compare the spectrum with a filter?

<a id="theory-10.15.3-p34"></a>
If you can still choose, put the instrument and the filter behind the same PM₁ inlet. The lens still loses part of the largest particles, but less than behind a PM₂.₅ inlet. Then find out what the file already contains. Particula's [reader for ARM instruments](../../guide/data-model/arm-aerosol.md#choose-an-instrument) returns ACSM masses that ARM has already divided by a collection efficiency. It does not keep that value or the averaging interval, so read both from the original file. The [NASA aircraft file with AMS data that Particula reads](../../guide/data-model/earthdata.md#read-an-individual-aircraft-or-station-instrument) gives mass per standard cubic metre. Then work in this order.

1. Check that the rule for $E$ fits: a standard vaporizer and a dried sample. If not, skip step 4 and use an $E$ measured for that instrument, or skip steps 4 and 5 and say that the mass is not corrected.
2. Multiply every concentration by the efficiency that the file used (1 if the file is not corrected). This gives the uncorrected concentrations.
3. Correct $R_s$ if your calibration differs: multiply by the old value and divide by the new one.
4. Smooth a copy of the values from step 3, as described below the list. Calculate $f$, $r$ and $E$ for each record from this copy. The ARM limit needs one more number: from the same copy, take 18 times the denominator of $r$ and divide it by the efficiency from step 2. If the result is below 0.2 µg m⁻³, use $E=0.50$.
5. Divide the values from step 3 by the new $E$, once. A file nitrate of 3.00 µg m⁻³ with an old value of 0.60 and a new one of 0.50 becomes 3.00 × 0.60/0.50 = 3.60. If you skip step 2, you get 6.00.
6. Convert to the filter's [air volume](filter-gravimetry.md#theory-10.12.1-p11). From standard air at 273.15 K and 101.3 kPa to our 283 K and 83 kPa the factor is 0.79, and 3.60 becomes 2.85. Read the reference state from the file. If it is not stated, find out first.
7. If the times in the file mark the end of each average, as in the ARM files, move them to the start. Then average over the hours of the filter.
8. If the filter takes larger particles than the lens passes, estimate $P$ and say how. Then expect a sulfate ratio near $P$ in step 9, not 1 (if you skipped step 5, the product of $P$ and the unknown $E$), and a sum in step 10 that stays below the weighed mass. If the filter's cut is the smaller one, both can come out too high. Never hide $P$ in $E$.
9. Compare sulfate with the filter's sulfate, and leave $E$ as it is. Report the ratio in every case. If it misses your expected value by more than its uncertainty, about 18% of that value in our example, check the size cuts, $R_s$, $E$, the vaporizer and the humidity.
10. Add elemental carbon, dust and any sea salt from separate measurements with the same size cut. Only then compare the sum with the weighed mass, which can [hold water](filter-gravimetry.md#theory-10.12.2-p5).

<a id="theory-10.15.3-p35"></a>
Smoothing matters in step 4 because noise can lift $E$ off its floor. ARM replaces single spikes and smooths the concentrations over five records before this calculation [[3]](#shilling-2021 "Shilling & Levin (2021), DOE/SC-ARM-TR-271 · §2.0, steps 2–3, p. 2 · Spike removal and smoothing."). Use the smoothed values only to find $E$. Humidity matters in step 1 because wet particles are more liquid and bounce less. In one study, AMS sulfate about doubled when the inlet air was close to its dew point [[1]](#canagaratna-2007 "Canagaratna et al. (2007) · Fig. 12, pp. 199–200, quoting Allan et al. (2004) · Sulfate near the dew point."). If $E$ rises to 1 in this way, correcting with 0.50 doubles the mass.

### What can the spectrum not tell us?

<a id="theory-10.15.3-p36"></a>
Some questions need another measurement, however good the spectrum is.

| Question | What the spectrum shows | What you need |
| --- | --- | --- |
| Is elemental carbon or dust present? | Nothing reliable | [Carbon and element analysis](filter-chemistry.md#theory-10.14.2-p1) of a filter |
| Were particles too large for the lens? | Nothing | A size distribution, or a filter with the same cut |
| Is $E$ right? | Nothing if all species share it | An independent mass of one species with the same size cut, and a calibrated $R_s$. Or light scattering behind the lens |
| Are the species in the same particles? | Only their average | Spectra of single particles |
| Is the nitrate inorganic? | A hint from NO₂⁺ and NO⁺ | A calibration of both ratios |

### Check your understanding

1. An ACSM counts 3.00 × 10⁴ sulfate ions per second. $R_s$ is 0.80, $\varepsilon$ is 2.0 × 10⁻⁶, $Q$ is 1.30 cm³ s⁻¹ and $E$ is 0.60. What is the sulfate concentration? What would you get with the molar mass of sulfate, 96, by mistake?
2. The ammonium nitrate of our day triples from 92 to 276 µg, while 120 µg of ammonium sulfate and 135 µg of organic matter stay. Find $f$, $E$ and the error of the total if you use 0.50. Which fractions change because of that error?
3. On another day 100 µg arrives, of which 60 µg is nonrefractory. The lens passes 0.90 of it and the true $E$ is 0.50. How is the arriving mass divided? A colleague uses 0.45, gets 60 µg and says that 0.45 is confirmed. Is it?

<details>
<summary>Show the answers</summary>

1. 10¹² × 62.0 × 3.00 × 10⁴ / (0.60 × 0.80 × 2.0 × 10⁻⁶ × 1.30 × 6.022 × 10²³) = 2.47 µg m⁻³. With 96 you would get 3.83, which is 55% too high.
2. The nonrefractory mass is 531 µg, so $f$ = 276/531 = 0.52. Then $E$ = 0.0833 + 0.9167 × 0.52 = 0.56. Using 0.50 gives 0.56/0.50, or 12% too much. No fraction changes because of it.
3. Refractory 40 µg, too large 6, bounced 27 and seen 27. The colleague's 27/0.45 = 60 µg equals all nonrefractory mass, but the lens passed only 54. The wrong $E$ hides the lens loss.

</details>

### So what mass is missing?

> On our invented day, 392 µg of particles arrive in 24.0 m³ of air, and the spectrum sees 132 µg, or 34%. It misses mass that does not evaporate, that is too large for the lens or that bounces. The collection efficiency restores only the bounce and brings the result to 264 µg, or 67%. If it is wrong and the species share the same particles, the total is wrong and the fractions still look right. So never adjust $E$ to close the budget.

<a id="theory-10.15.3-p37"></a>
These shares belong to this mixture, this lens and this size distribution. One question is still open. The spectrum averages over many particles, so it cannot say whether sulfate and nitrate were in the same ones. The next section, on [single-particle mass spectra and mixing state](single-particle-mass-spectra.md#theory-10.16-p1), looks at the particles one at a time.

[Part III opening and symbols](../parts/part-ii/index.md) · [Index for Part III](../parts/part-ii/subject-index.md)

## Sources

<a id="canagaratna-2007"></a>
[1] M. R. Canagaratna and colleagues (2007). *Chemical and microphysical characterization of ambient aerosols with the Aerodyne aerosol mass spectrometer*. Mass Spectrometry Reviews 26, 185–222. [DOI 10.1002/mas.20115](https://doi.org/10.1002/mas.20115). Read in part: pp. 187–202. The dew-point result is from J. D. Allan and colleagues (2004), which we have not read. Return to [the lens](#theory-10.15.1-p2), [the diameter](#theory-10.15.1-p3), [what evaporates](#theory-10.15.1-p7), [fragments](#theory-10.15.2-p2), [shared peaks](#theory-10.15.2-p3), [the particle flight](#theory-10.15.2-p4), [the ion equation](#theory-10.15.3-p2), [usual values](#theory-10.15.3-p6), [bounce](#theory-10.15.3-p8) or [humidity](#theory-10.15.3-p35).

<a id="kim-2025"></a>
[2] Dongwook Kim and colleagues (2025). *Development and characterization of an aircraft inlet system for broader quantitative particle sampling at higher altitudes: aerodynamic lenses, beam and vaporizer diagnostics, and pressure-controlled inlets*. Aerosol Research 3, 371–404. [DOI 10.5194/ar-3-371-2025](https://doi.org/10.5194/ar-3-371-2025). Read in part: §3.3.1, p. 390. The shift with pressure comes from measurements that it quotes. Return to [the lens range](#theory-10.15.1-p4).

<a id="shilling-2021"></a>
[3] John E. Shilling and Maxwell S. Levin (2021). *ACSM Composition-Dependent Collection Efficiency Value-Added Product Report*. DOE/SC-ARM-TR-271. [PDF](https://www.osti.gov/servlets/purl/1813010). §§1.0 and 2.0, pp. 1–2, and Table 1, p. 4. It adapts A. M. Middlebrook and colleagues (2012), [DOI 10.1080/02786826.2011.620041](https://doi.org/10.1080/02786826.2011.620041), of which we read only the abstract. Return to [the definition](#theory-10.15.1-p7), [the rule](#theory-10.15.3-p9), [the low limit](#theory-10.15.3-p12) or [smoothing](#theory-10.15.3-p35).

<a id="tobler-2020"></a>
[4] Anna K. Tobler and colleagues (2020). *Improved chloride quantification in quadrupole aerosol chemical speciation monitors (Q-ACSMs)*. Atmospheric Measurement Techniques 13, 5293–5301. [DOI 10.5194/amt-13-5293-2020](https://doi.org/10.5194/amt-13-5293-2020). Read in part: abstract and §3.2. Return to [sea salt](#theory-10.15.1-p8).

<a id="watson-2017"></a>
[5] Thomas B. Watson (2017). *Aerosol Chemical Speciation Monitor (ACSM) Instrument Handbook*. DOE/SC-ARM-TR-196. [PDF](https://www.osti.gov/servlets/purl/1375336). Pp. 2–7. Return to [the ACSM](#theory-10.15.2-p7) or [detection limits](#theory-10.15.3-p31).

<a id="canagaratna-2015"></a>
[6] M. R. Canagaratna and colleagues (2015). *Elemental ratio measurements of organic compounds using aerosol mass spectrometry: characterization, improved calibration, and implications*. Atmospheric Chemistry and Physics 15, 253–272. [DOI 10.5194/acp-15-253-2015](https://doi.org/10.5194/acp-15-253-2015). Read in part: pp. 262–266. Return to [the organic multiplier](#theory-10.15.2-p9).

<a id="pieber-2016"></a>
[7] Simone M. Pieber and colleagues (2016). *Inorganic salt interference on CO₂⁺ in Aerodyne AMS and ACSM organic aerosol composition studies*. Environmental Science & Technology 50, 10494–10503. [DOI 10.1021/acs.est.6b01035](https://doi.org/10.1021/acs.est.6b01035). We read only the abstract. Return to [the false signal](#theory-10.15.2-p10).

<a id="day-2022"></a>
[8] Douglas A. Day and colleagues (2022). *A systematic re-evaluation of methods for quantification of bulk particle-phase organic nitrates using real-time aerosol mass spectrometry*. Atmospheric Measurement Techniques 15, 459–483. [DOI 10.5194/amt-15-459-2022](https://doi.org/10.5194/amt-15-459-2022). Read in part: abstract and pp. 461–463. Return to [organic nitrates](#theory-10.15.2-p11).

<a id="watson-2020"></a>
[9] Thomas B. Watson and colleagues (2020). *Second ARM Aerosol Chemical Speciation Monitor Users' Meeting Report*. DOE/SC-ARM-TR-249. [DOI 10.2172/3018440](https://doi.org/10.2172/3018440). Read in part: §3.3, p. 5, §4.1, p. 8, and Table 4, pp. 9–10. Its floor of 0.45 and its limit of 0.7 are second-hand, from Middlebrook and colleagues. Return to [calibration](#theory-10.15.3-p7), [the conditions of the rule](#theory-10.15.3-p10), [its jump](#theory-10.15.3-p13) or [the floor](#theory-10.15.3-p14).

<a id="hu-2017"></a>
[10] Weiwei Hu and colleagues (2017). *Evaluation of the new capture vapourizer for aerosol mass spectrometers (AMS) through laboratory studies of inorganic species*. Atmospheric Measurement Techniques 10, 2897–2921. [DOI 10.5194/amt-10-2897-2017](https://doi.org/10.5194/amt-10-2897-2017). Read in part: conclusions, p. 2917. The value for mixed particles is quoted there from another paper by the same authors, which we have not read. Return to [the conditions of the rule](#theory-10.15.3-p10).

<a id="crenn-2015"></a>
[11] V. Crenn and colleagues (2015). *ACTRIS ACSM intercomparison – Part 1: Reproducibility of concentration and fragment results from 13 individual Quadrupole Aerosol Chemical Speciation Monitors (Q-ACSM) and consistency with co-located instruments*. Atmospheric Measurement Techniques 8, 5063–5087, with supplement. [DOI 10.5194/amt-8-5063-2015](https://doi.org/10.5194/amt-8-5063-2015). Read in part: pp. 5064 and 5076, and supplement S3. Return to [the floor](#theory-10.15.3-p14) or [reproducibility](#theory-10.15.3-p32).

<a id="liao-2017"></a>
[12] Jin Liao and colleagues (2017). *Single-particle measurements of bouncing particles and in situ collection efficiency from an airborne aerosol mass spectrometer (AMS) with light-scattering detection*. Atmospheric Measurement Techniques 10, 3801–3820. [DOI 10.5194/amt-10-3801-2017](https://doi.org/10.5194/amt-10-3801-2017). Read in part: abstract and pp. 3802–3803. Its count of lost particles includes refractory ones. Return to [the floor](#theory-10.15.3-p14).

<a id="poulain-2020"></a>
[13] Laurent Poulain and colleagues (2020). *Multi-year ACSM measurements at the central European research station Melpitz (Germany) – Part 1: Instrument robustness, quality assurance, and impact of upper size cutoff diameter*. Atmospheric Measurement Techniques 13, 4973–4994. [DOI 10.5194/amt-13-4973-2020](https://doi.org/10.5194/amt-13-4973-2020). Read in part: §3.1.1, pp. 4977–4979. Return to [the sulfate test](#theory-10.15.3-p29).

<a id="guo-2021"></a>
[14] Hongyu Guo and colleagues (2021). *The importance of size ranges in aerosol instrument intercomparisons: a case study for the Atmospheric Tomography Mission*. Atmospheric Measurement Techniques 14, 3631–3655. [DOI 10.5194/amt-14-3631-2021](https://doi.org/10.5194/amt-14-3631-2021). Read in part: pp. 3632–3634. The 30% comes from an earlier study that it quotes. Return to [the uncertainty](#theory-10.15.3-p30).

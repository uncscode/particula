# Could chlorine escape explain the decline in salt particle growth?

[Main study](index.md) · [Particle model](methods.md) · [Data and reproduction](replay.md#repeat-the-particle-and-gas-calculations)

In [Rosati et al. (2021), experiment 2](https://doi.org/10.1038/s41598-021-89346-6), sodium chloride particles took up progressively less water. Replacing chloride with bicarbonate could explain the low water uptake if much of the bicarbonate remained solid at 80% humidity. We tested whether a chemical reaction could make that much material in the time available.

**Producing enough molecular chlorine was harder than evaporating it.** At the authors’ estimated exposure, the [published surface reaction](https://doi.org/10.5194/acp-13-8045-2013) with hydroxyl radicals (OH) supplied about 1% of the required chloride loss at 50 nm and less than 0.4% at 200 nm. The experiment did not establish how much chlorine left the particles. A [coating that slows water uptake](index.md#longer-humidification-could-reveal-a-delay-in-water-uptake) can also explain the growth and activation measurements while retaining the chloride.

## The surface reaction cannot supply the required loss

The researchers exposed humid NaCl particles to ozone in the dark, then switched on ultraviolet lamps. The 50 nm growth factor had already fallen from 1.92 to 1.76 by lamp onset. We used Particula to calculate the wet size, water activity and gas capture of particles with a fixed number of sodium ions. At each observation time, we calculated which particles would pass each dry size selector. A particle that eventually passed the 50 nm selector could have started near 46 nm.

**Modeled chloride inventory for particles selected near hour three**

| Chlorides per 100 sodium ions | 50 nm | 200 nm |
|---|---:|---:|
| Present at lamp onset | 83.5 | 97.4 |
| Remaining at the late growth measurement | 52.9 | 79.1 |
| Loss required after lamp onset | 30.6 | 18.3 |
| Loss if every OH arrival removes one chloride | 15.5 | 3.36 |
| Loss using the published surface rate | 0.28 | 0.042 |
| Loss using ten times that rate | 2.59 | 0.35 |

The table assumes saturation during the obscured early part of the chamber humidity record. The first three rows assume sodium bicarbonate replaces chloride. The calculation allows extra space in the dry particle, calibrated to the measured 0.39% activation threshold. That threshold therefore cannot independently confirm the composition. The later observations averaged 2.84 hours at 50 nm and 3 hours at 200 nm. We allowed the reaction three hours at each size and assumed that all the Cl₂ could escape without returning.

The authors estimated about one million OH molecules per cm³ from butanol decay in a separate chamber experiment. Their estimate could include reactions with chlorine radicals. The actual light intensity and OH concentration during experiment 2 are unknown.

The [IUPAC evaluation, section VI.A2.1](https://acp.copernicus.org/articles/13/8045/2013/acp-13-8045-2013.pdf#page=61) gives a surface reaction probability of 0.04 times the chloride concentration in moles per litre at 298 K, uncertain by about a factor of ten. We applied that term to the modeled droplets at 291 K using total wet volume. Increasing humidity makes droplets larger targets for OH but dilutes the chloride. With this rate, matching the endpoints separately required **120–136 million OH molecules per cm³ at 50 nm and 332–481 million at 200 nm**. The ranges use 99% or 100% humidity before the chamber trace becomes visible. These numbers describe the demands of this mechanism. They cannot be read as measurements of OH.

## Two fits predict similar molecular chlorine but different hydrogen chloride

We used automatic differentiation to fit reaction rates to 11 unheated growth measurements at each size through 2.1 hours. We then checked six later observations at 50 nm and seven at 200 nm. We excluded these later observations from the rate fit, although we had already examined them in the [particle study](methods.md). A single fit at 50 nm gave little guidance about the larger particles. For example, adding the 200 nm observations to the fit of OH and a volume reaction reduced the late 200 nm growth factor error from 0.211 to 0.011.

A joint gas measurement near hour two could separate these two fits more clearly than molecular chlorine alone. Compare the lower panels at the same time. The extra surface source gives nearly twice as much HCl as the high-OH fit, while their Cl₂ predictions differ by less than two parts per trillion by volume.

![Growth factors measured in experiment 2 and predicted by four reaction scenarios. The lower panels show similar molecular chlorine near hour two for the two fitted scenarios, while predicted hydrogen chloride differs by nearly a factor of two.](../../../images/rosati-salt/chlorine.webp)

*Dots in the upper panels are unheated measurements. The shaded intervals exclude points from fitting. The purple curve uses the published surface law. The dotted curve lets every arriving OH react. The lower panels are predictions for gases the experiment did not measure. The bend after 2.55 hours follows a drop in the humidity trace in supplementary Figure S2. Smaller wet droplets collect less gas.*

In both fitted scenarios, every OH radical reaching a particle removed one chloride. The surface case adds a second source proportional to wet area, with weak HCl return. The high-OH case fits the OH exposure and the strength of HCl return together, without a second source. Gas concentrations below are parts per trillion by volume.

| Prediction | OH plus surface source | High OH with return |
|---|---:|---:|
| OH molecules per cm³ | 1.00 million | 5.04 million |
| Released chlorine returned by hour three | 3.3% | 31% |
| Late growth factor error, 50 nm | 0.028 | 0.057 |
| Late growth factor error, 200 nm | 0.042 | 0.043 |
| Activation supersaturation at three hours | 0.387% | 0.381% |
| Cl₂ at two hours | 13.4 ppt | 11.7 ppt |
| HCl at two hours | 76.2 ppt | 38.5 ppt |

*Errors are root mean square differences in growth factor at the observed times. The authors estimated less than 3% uncertainty in growth factor, with shared humidity and sizing errors. Activation calibration uncertainty was approximately 0.02 percentage point.*

To compare the gases on a chlorine atom basis, divide HCl by twice Cl₂ because each Cl₂ molecule carries two chlorine atoms. In `chlorine/curves.csv` in the [figure data (ZIP)](../../../../website/public/study-data/rosati-salt/figure-data.zip), select `t = 2`. The surface case (`bounded0.001`) gives 76.22 / (2 × 13.37) ≈ 2.85. The high-OH case (`direct`) gives 38.48 / (2 × 11.66) ≈ 1.65. These ratios describe the gas present at two hours. The return percentages track chlorine taken back up by particles over three hours.

The surface case predicted too little growth for the larger particles near the end. The high-OH case predicted too much late growth at both sizes. Choosing the high-OH case after looking at the later data gave smaller errors at 5.4 million OH per cm³. This shows why the curves alone cannot establish a second reaction. A dark comparison also matters. Continuing the slower decline in a separate dark jet experiment and refitting OH gave late errors of 0.032 and 0.006. That continuation still missed the decline before lamp onset in experiment 2.

## Molecular chlorine can leave a droplet and return in another form

For every mole of Cl₂ released, the proposed route consumes two moles each of NaCl, OH and CO₂ and produces two moles of NaHCO₃. We assumed sufficient CO₂ was available. We followed dissolved Cl₂ in two droplet populations, gas-phase Cl₂, HCl, chlorine taken back up by particles and losses to the chamber walls. All pools count chlorine atoms, so each Cl₂ contributes two.

Using [chlorine solubility in water](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7782505&Mask=10&Units=S) and a liquid diffusivity of 10⁻⁹ m²/s, mean escape times ranged from about 0.2 to 71 microseconds. Allowing [hydrolysis](https://doi.org/10.1021/ic00084a014) to divert dissolved Cl₂ at 30.5 per second intercepted about 0.2% over the run. A hypothetical much faster sink of 10,000 per second intercepted 38%. A film, high pH or reactive impurities could alter these fractions.

Light can split a Cl₂ molecule into two chlorine atoms. Each can abstract hydrogen from another molecule to form HCl. HCl can react with bicarbonate and restore NaCl, releasing CO₂ and water. In the two plotted fits every photolyzed chlorine atom becomes HCl immediately. This requires sufficient hydrogen donors. We scaled HCl capture with accessible bicarbonate and fitted or prescribed a fraction of the transport limit. Separate tests used the [evaluated HCl accommodation coefficient](https://doi.org/10.5194/acp-13-8045-2013) of approximately 0.093 at 291 K. Entry into a droplet alone cannot establish how much HCl it retains.

The [HCl equilibrium calculation](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7647010&Mask=10) exposes a difficulty. With ideal activities and the modeled late chloride concentrations, about 60 ppt HCl in equilibrium would require pH near 3.4–3.5. At pH 7 the same estimate is about 0.02 ppt. Sustaining gas-phase HCl alongside an alkaline residue would require continuous supply, limited contact or another competing process.

## Which other reactions could supply the loss?

We combined 16 candidate reactions into 33 element-balanced pathways and continuations. Several shared the same observable rate law. We fitted those laws and checked their chemical requirements separately. Balancing an equation establishes what must be supplied and where the atoms can go. It cannot establish a reaction rate.

| Candidate | What the comparison establishes |
|---|---|
| Ozone at the wet surface | With unit OH efficiency and no return, the extra source would need about 1.65 × 10⁻⁷ productive events per ozone collision at 150 ppb, assuming two chlorides per event. We have no identified catalyst for that yield. |
| Ozone dissolved in water | At about 2 nM [dissolved ozone](https://webbook.nist.gov/cgi/cbook.cgi?ID=C10028156&Mask=10), [ordinary bulk oxidation](https://doi.org/10.1016/0043-1354%2885%2990368-9) gives at most about 4.4 × 10⁻⁸ per hour under the assumed rate. The fitted volume reaction needed 0.052 per hour. |
| Recycling through hypochlorous acid | A fast cycle regenerating Cl₂ from HOCl could approach both endpoints if about 64% of photolyzed chlorine followed that route. It missed the early growth by 0.076 and 0.040. The [uptake evidence](https://acp.copernicus.org/articles/13/8045/2013/acp-13-8045-2013.pdf#page=76) gives little support for such efficient recycling on pure NaCl. |
| Nitric acid displaces chloride as HCl | [Nitric acid can react with NaCl](https://pubmed.ncbi.nlm.nih.gov/16774205/). Even complete replacement by sodium nitrate predicted 75.5 nm wet diameter at 0.39% activation, compared with 70.9 nm measured. At 0.41% the minimum fell to 73.0 nm. |
| Chlorine stays in the particle | Conversion to hypochlorite or chlorate can remove chloride while leaving total chlorine unchanged. Both routes conserve chlorine atoms. Their effects on wet growth remain unresolved. |

[Experiments with nitrate photolysis](https://doi.org/10.1038/s41467-022-28383-9) found strong chlorine production below pH 3. [Oxygen-driven chloride oxidation](https://doi.org/10.1021/jacs.6c10175) also involved acidic droplets. A [study of irradiated ammonium chloride](https://doi.org/10.1038/s41467-026-70941-y) reported no detectable Cl₂ in its illuminated NaCl controls. These findings make acidity, nitrate and other impurities worth measuring. None provides a composition measurement for experiment 2.

## Which measurements could distinguish the fits?

**Start with chloride, total chlorine and sodium on the same size-selected particles.** A late molar chloride-to-sodium ratio near one would challenge the extensive replacement assumed here. If chloride fell while total chlorine stayed constant, look for oxidized chlorine in the particle. Measure organic and inorganic carbon separately, use a chamber blank and repeat the [longer humidification test](index.md#longer-humidification-could-reveal-a-delay-in-water-uptake).

**Calibrate the chamber before comparing gases.** The plotted calculations assign 25% of dry area to the 50 nm class and 75% to the 200 nm class. The supplementary figure suggests about 65% of the initial area remained after three hours. Its printed units are inconsistent with the particle counts. A comparison with another run suggests µm²/cm³. That interpretation and the assumed size split imply an initial sodium inventory equivalent to 1.94 ppb. We apply the same removal fraction to gases and sodium, with extra gas loss of 1 per hour and a Cl₂ photolysis rate of 3.6 per hour. These are scenarios for unknown chamber properties.

**Measure HCl and Cl₂ together near hour two.** Across nine assumed area and size combinations at the same light and wall loss, the ratio HCl/(2 Cl₂) ranged from 2.68 to 2.91 for the extra surface source and 0.84 to 2.23 for high OH. Changing the light, wall loss and initial Cl₂ made the ranges overlap. Independent measurements of OH, photolysis, wall loss and the size distribution would make that gas comparison more informative.

[Return to the main findings](index.md) · [Reproduce the analysis](replay.md) · [Download the fitted curves and budgets (ZIP)](../../../../website/public/study-data/rosati-salt/figure-data.zip)

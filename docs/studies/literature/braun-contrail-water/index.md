---
description: Both ice-to-water ratios predict the same observation. With 0.84 or 4.60 times the emitted water in ice, the simulated detector gives the same counts in all 20 optical size bins.
---

# More ice crystals per unit of aircraft exhaust, but did their mass exceed the emitted water?

![The emitter on the left flies ahead of the chase aircraft sampling its wake on the right. Ice masses below and above the 8.938 kg water release (7.54 and 41.11 kg per equivalent kg of hydrogen) give the same modeled counts in all 20 optical size bins.](../../../images/braun-contrail-water/toc.svg)

A chase aircraft counted more ice crystals per unit of exhaust in one contrail passage than in two others. Could the water released by the lead aircraft supply all that ice? Braun and colleagues measured how much vapor an exhaust emulator released and used a tracer to track dilution. We simulated ice formation in its wake and used Particula to calculate how the surviving crystals would scatter light into the chase probe. Two populations produced the same modeled counts and indicated sizes, yet contained **7.54 and 41.11 kg of frozen water** per equivalent kilogram of hydrogen. The emitter supplied **8.938 kg** on that basis. Even adding a hypothetical pulse-height threshold gave the same result in both populations. Crystals of quite different physical sizes can send the same amount of light to this detector. Resolving the water source requires a measurement that can tell those sizes apart and establish which exhaust the sampled crystals accompanied.

## Braun and colleagues measured more ice crystals per unit of tagged exhaust near the freezing threshold

The question matters for aircraft that emit water vapor. Controlling water at the aircraft could influence the amount of ice in a young contrail. But crystals can also grow from water already in the surrounding air. On 12 December 2023 a Convair C131 released warm, humid air from a fuel-cell exhaust emulator while a Piper Cheyenne sampled the resulting wake. The emulator consumed no hydrogen. An *equivalent kilogram of hydrogen* is the amount that would have yielded the measured 8.938 kg of emitted water. Nitrous oxide (N₂O) tagged the emulator exhaust, while carbon dioxide (CO₂) traced the carrier engines. The researchers observed a sharp rise in surviving crystal number as the ambient temperature fell near the freezing threshold. Their later duct measurements also found abundant particles in the hot-air supply, limiting direct transfer to a clean fuel cell. [Braun et al., flight measurements and interpretation](https://doi.org/10.5194/amt-19-7951-2026)

![Both aircraft fly left. The Convair on the left releases tracer-tagged vapor into the mixing wake. The Cheyenne on the right measures ice with an optical probe and gases through nearby inlets. Scattered light produces a pulse that is assigned to a size channel.](../../../images/braun-contrail-water/overview.webp)

**Figure 1.** *From aircraft exhaust to a count.* The chase probe collects a portion of the light scattered by each qualifying particle, then sorts the peak signal into an optical size channel. The gas instruments separately track dilution. Aircraft separation in the middle passage averaged 1.46 km, equivalent to about 15 s of travel at the authors’ reference speed. The gas average spans 56 s and includes many sampled parcels.

In three individually timed spectra, the middle passage at 20:34:53 UTC reached 2.50 × 10¹⁵ detected crystals per equivalent kg H₂, 5.43 times the first passage and 13.89 times the last. That ordering survived a separate comparison of integrated ice and tracer signals above a tracer cutoff. Applying the same modeled parcel histories to all three passages produced middle-to-outer count ratios of at most 1.29, leaving the observed contrast unexplained. About three quarters of the middle spectrum’s particle count fell in one broad channel spanning 1.10–2.83 µm. The mass depends on where the crystals fall within and across the channels, since a sphere’s volume grows as its diameter cubed. [Published size spectra](https://doi.org/10.5194/amt-19-7951-2026-supplement) · [Counts, size moments and vapor observations](observations.md)

## Two modeled populations straddle the water budget while producing the same detector counts

Starting with the published outlet conditions, we followed liquid droplets forming, freezing and exchanging water with the air as the plume diluted. The number and size of the incoming dry aerosol and the humidity along each parcel’s path were uncertain. We therefore allowed different mixtures of physically evolved parcels to contribute to the chase sample. We calculated the light their ice spheres would scatter into a forward collection angle, then applied pulse-height thresholds to the modeled light signal. Each mixture had to satisfy the same number, apparent size and gas constraints. [How the parcel histories were constructed and tested](parcel-histories.md)

![Two populations have different physical crystal sizes in the dominant channel. The middle panel shows multiple sizes crossing one scattering threshold. The right panel shows overlapping modeled channel spectra.](../../../images/braun-contrail-water/matched-populations.webp)

**Figure 2.** *Physical size, collected light and detector counts.* At the nominal calibration, spheres 1.39, 2.20 and 2.73 µm across reach the same pulse amplitude. The plot on the right compares the fraction of detected crystals in each optical channel with the fractions reconstructed from Figure S1. Both reconstructions miss the rare channel around 33 µm.

| Quantity at the middle passage | Lower-mass reconstruction | Higher-mass reconstruction |
|---|---:|---:|
| Apparent crystals per equivalent kg H₂ | 2.50 × 10¹⁵ | 2.50 × 10¹⁵ |
| Indicated effective diameter | 2.80 µm | 2.80 µm |
| Simulated fraction of dominant-channel pulses above the additional threshold | 28.02% | 28.02% |
| Total frozen water per equivalent kg H₂ | **7.54 kg** | **41.11 kg** |

The two reconstructions agree more closely with each other than either agrees with the flight. Both reproduce the same modeled fraction in every channel to within 3 × 10⁻¹¹ of the total count. Look at the 31–35 µm channel in Figure 2. The digitized flight spectrum puts about 38 crystals per million there, while the common model target puts none there. That difference accounts for nearly all the counts that would have to move between channels to match the flight.

A few large crystals could change the answer for the lower inventory. In a [separate calculation with pre-existing ice](parcel-histories.md#a-few-pre-existing-large-crystals-could-supply-a-tail-the-model-missed), filling that channel added about 1.8 kg per equivalent kg H₂ of apparent ice. The lower reconstruction falls only 1.40 kg per equivalent kg H₂ short of the emitted water. We did not jointly refit the other channels and gases with those crystals present. In-plume and off-plume counts from the flight’s 15–900 µm imaging probe could test whether the large crystals came from the surrounding air.

Both mixtures match the reported apparent ice emission index and closely reproduce the normalized channel fractions. The fit does not test the absolute concentration implied by the plotted heights. [Integrating those heights](observations.md#how-the-orange-spectrum-sets-the-channel-fractions) gives a much higher concentration than the nearby passage mean.

The spectral averaging window is unknown, so we used the nearby passage for the tracer and vapor constraints. The 28.02% split is a proposed measurement and the optical calibration is assumed. The relative likelihood of the two inventories and the total ice in the flight sample remain unknown. [Optical assumptions, numerical refinement and power](detector-and-power.md)

## The dry flight encounter gives a bound that the vapor record cannot supply for the middle passage

A separate comparison in the paper concerns a dry, thin contrail and a humid, persistent one. Using the dry encounter’s reported count and the upper end of its mean-diameter range, its detected ice could account for at most 0.44 kg per equivalent kg H₂, about 5% of the emitted vapor. This bound assumes compact ice spheres and that the reported diameter represents a physical cubic mean or effective diameter. The humid encounter had far more crystals. Its detected mass is at least 1.82 kg/kg if the optical detection floor of 0.5 µm applies to physical diameters and the count and diameter refer to the same sample. A relative increase in mass can therefore be supported without showing that the humid ice exhausted the emitter’s 8.938 kg/kg. The paper gives no unique time linking the humid photograph to the middle spectrum. [The two flight comparisons](observations.md)

For the middle passage, the vapor instrument measured 4.44 ppmv more water than its local background. Two quiet intervals analyzed in the same way yielded apparent increases of 2.35 and 2.81 ppmv, already comparable with the largest additional water requirement in the tested passage balances, 2.54 ppmv. The measurement includes both exhausts and ambient variability. Its background controls leave the source unresolved. [Passage and quiet-air comparisons](observations.md#two-quiet-intervals-already-span-the-expected-vapor-signal)

## A calibrated amplitude distribution or an independent size measurement could distinguish the alternatives

Recovering the actual probe calibration and the raw pulse amplitudes could tell us more than adding a single count threshold. In one prospective test with a known calibration, 256 independent pulses in eight amplitude intervals gave 99.8% power to reject an exhaust-only inventory for the specified high-mass population. The same sample size gave only 18.4% power for the middle-mass population. Across 36 tested calibration settings, neither prespecified rule could reject the budget with 256 pulses, even if every pulse was flagged. These are simulation design results for particular populations and decision rules. [Pulse distributions, decision rules and calibration sensitivity](detector-and-power.md)

For a flight test, first obtain the spectral acquisition window, gain settings, threshold table and calibrated response, then align the pulse data with the tracer and source release. A second calibrated scattering angle or independent physical sizing of the same small crystals could separate sizes that send equal light into the original detector. If every population consistent with those measurements held more ice than the emitter supplied, additional water or differential sampling would be required. Attribution to ambient air would also require accounting for carrier-engine water. The FT5 merged archive lists bulk counts and diameter, so the original instrument pulse files are a separate data need. [FT5 data catalogue](https://halo-db.pa.op.dlr.de/dataset/11644)

## Conclusion

The chase aircraft detected more ice crystals per unit of tagged exhaust in the middle passage. **Whether their combined mass exceeded the water released by the emitter remains unresolved.** Under the assumed probe calibration, two populations matched the reported emission index and produced the same distribution of counts across optical channels. One contained 7.54 kg of ice per equivalent kilogram of hydrogen, below the 8.938 kg of emitted water. The other contained 41.11 kg, well above it.

The ambiguity arises even among crystals the probe detects. Different crystal diameters can produce the same scattered-light signal, and the probe groups a range of signals into each reported size channel. Ice mass increases with the cube of diameter for compact spheres, so populations with the same counts can carry very different amounts of water. Rare large crystals could also move the lower reconstruction above the budget. The flight measurements leave the relative likelihood of the two outcomes unknown. Independent sizing of the small crystals and a check of the large-crystal counts would test which ice masses remain consistent with the flight. [Detector response](detector-and-power.md) · [Flight observations and size bounds](observations.md)

## Explore the calculations

- [Flight observations and size bounds](observations.md)
- [Physical parcel histories and transfer to the other passages](parcel-histories.md)
- [Detector calibration, matched populations and power](detector-and-power.md)
- [Reproduction guide](reproduction.md) · [Download the compact study data (ZIP)](../../../../website/public/study-data/braun-contrail-water/study.zip) · [Check both ice inventories](check_budget.py)

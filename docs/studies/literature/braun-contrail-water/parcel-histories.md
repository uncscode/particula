---
description: The measured outlet and chase conditions constrain ice formation without uniquely determining the aerosol seeds, entrainment or sampling of the wake.
---

# One passage admits several ice histories. A shared history misses the observed count contrast.

A chase aircraft encounters the end of a process that began at the lead aircraft. Warm water vapor mixes with cold air, liquid droplets form on aerosol particles, and some droplets freeze before they evaporate. Ice can then grow or sublimate as the wake mixes further. We followed this process from the outlet of the exhaust emulator to the optical probe on the chaser. The available measurements constrain different stages. [Braun et al., Sections 2–4](https://amt.copernicus.org/articles/19/7951/2026/)

| Location | Measured constraint | What the calculation supplies |
|---|---|---|
| Convair C131, exhaust emulator | Outlet temperature, humidity, dry airflow, metered N₂O | Dry seed sizes, number and water uptake during this flight |
| Wake | Downstream tracer dilution and aircraft separation | Earlier entrainment, temperature and humidity experienced by individual parcels |
| Piper Cheyenne, chaser | Ice size channels, N₂O, CO₂, vapor and temperature | Time matching between gas and ice samples, optical response and any difference in sampling |

The emulator’s hot-air duct contained particles. A counter saturated above 3 million particles/cm³ **on a later flight**. Even with every emitted seed becoming one surviving detected crystal, supplying the middle apparent count from the duct alone would require roughly 6.8–8.6 million seeds/cm³ across the outlet conditions tested. The chaser’s aerosol counters also sampled carrier-engine emissions. Neither measurement determines how many dry seeds of a given size entered the emulator during the middle spectrum. [Flight methods and source conditions](https://amt.copernicus.org/articles/19/7951/2026/)

## Ice formed near the outlet in the calculation, but the central middle-passage parcels lost it before sampling

The simulation conserves dry cores, water and moist enthalpy while entraining ambient air. It follows liquid and frozen particle populations and maps the surviving ice to the chase probe’s channels. For the middle passage, a 321 K outlet mixed with 230.3 K air near 95% relative humidity over ice. With the three central seed populations, ice formed within about 0.03 s and disappeared before the nominal 14.6 s arrival. A mixture containing parcels that passed through moister air can retain ice.

| Near-source comparison | Distance to return below liquid-water saturation |
|---|---:|
| Three central source-seed simulations | About 4–5 m |
| Authors’ published cloud-model calculation with condensation | About 11.5 m |

The return distances compare two physical calculations. The authors’ result came from their Lagrangian Cloud Module. We read the plotted transition in Figure 9c. Decreasing particle uptake in our model prolonged supersaturation and changed its peak. The passage tracer constrains dilution downstream more directly than it constrains the first metres of cooling. [Published cloud-model comparison, Figure 9](https://amt.copernicus.org/articles/19/7951/2026/#section4)

## Three source mixtures match the count and indicated diameter at the middle passage

We first treated optical size as a noisy estimate of physical size. We selected mixtures of evolved parcels that matched the printed count of 2.50 × 10¹⁵ crystals per equivalent kg H₂ and effective diameter of 2.80 µm. We also imposed the nearby passage’s tracer enhancement of 5.921 ppbv and its vapor and thermodynamic constraints. This assumes the gas average applies to the same sample as the timed spectrum. Relative sampling of ice to tagged gas was fixed at one.

| Simulated mixture | Early → late entrained-air ice RH, source-weighted | Mean age | Total frozen water (kg per equivalent kg H₂) | At least 2 µm within the indicated 1.10–2.83 µm channel |
|---|---:|---:|---:|---:|
| Lower mass, mostly sparse small seeds | 97.0 → 96.0% | 12.2 s | 9.64 | 0.7% |
| Intermediate mass, mostly larger seeds | 97.9 → 95.9% | 14.4 s | 16.79 | 47.2% |
| Higher mass, wetter early air | 103.4 → 93.5% | 11.4 s | 23.94 | 99.75% |

The low and high rows are constructed extremes within the chosen history grid and histogram tolerance of about 1% in total variation. In the last case, water accumulated early in wetter air and persisted into drier air near the chase aircraft. All three yielded 213.8 ppmv vapor, about 1.4 ppmv above the graphical passage mean. Their terminal temperatures were 0.4–0.5 K cooler than the digitized mean, within the instrument’s stated ±1 K accuracy. No tested mixture simultaneously matched temperature, vapor and derived relative humidity to the widths of all three plotted traces. These are fits to a selected passage under an assumed detector response.

We next replaced the sizing approximation with forward light scattering and electronic thresholds. Feeding the same three particle populations through that detector moved 3.5%, 16.6% and 18.2% of their counts between channels relative to the measured histogram. Refitting the physical mixtures against the optical detector produced examples both below and above the emitted-water inventory. [Detector response and refined comparison](detector-and-power.md)

## A common mixture of histories fails to explain how much the count rose in the middle passage

Using separate mixtures to fit each passage allows considerable freedom. We instead paired each set of source and mixing assumptions across all three passages and changed the conditions assigned to the flight segment. For any mixture applying the same source weights and inlet factor to all three times, the maximum attainable count ratio is bounded by the largest ratio among the matched settings. At the nominal optical response, 5,481 settings had matched histories.

| Ratio of apparent number per equivalent kg H₂ | Observed | Maximum in the matched calculations |
|---|---:|---:|
| Middle / first passage | 5.43 | 1.285 |
| Middle / last passage | 13.89 | 1.286 |

Why can’t mixing the histories close the gap? For the middle-to-first ratio, each history contributes in proportion to the number of crystals it supplies to the first passage. A history that supplies half that count gets half the weight in the average of the individual ratios. With common source weights, this average cannot exceed the largest individual ratio. For the second comparison the last passage supplies the weights.

For differences in the sampling of ice relative to tagged gas to explain the remaining gap, sampling would have to favor the middle passage by at least 4.23 times compared with the first and 10.80 times compared with the last. These factors divide each observed ratio by its modeled maximum before rounding. They describe how large a sampling difference would be needed under the shared histories. The flight did not measure such a difference.

This mismatch survives a ±10% change in optical size scale. In a separate control at one second of age and ice saturation, cooling from 231.5 to 229.5 K increased detected count by 1.00–1.35 times across nine seed and outlet combinations. The paper shows roughly a tenfold change across this temperature range with other conditions also changing. The calculation can reproduce features of one spectrum while missing the physical history responsible for how the count changed across the flight. Simultaneous duct aerosol, matched gas and ice measurements, and the early humidity history would narrow that interpretation. [Braun et al., Figure 12](https://amt.copernicus.org/articles/19/7951/2026/#section4)

## A few pre-existing large crystals could supply a tail the model missed

The middle spectrum has a sparse 31–35 µm channel that the source-to-chase calculation misses. If the spectrum’s number fractions held through the whole nearby passage at 89.5 crystals/cm³, that channel would require about 3.4 crystals per litre. In a separate scenario, pre-existing ice entrained 58 m behind the aircraft spent about 14 s at 85–105% ice RH. Starting diameters of 32.8–34.0 µm could reach 33.1 µm at sampling. Adding about 3.8 such crystals per litre with a small size spread supplied the tail by construction. It increased the apparent ice inventory by about 1.8 kg/kg with less than 0.005% change in count. In-plume and off-plume records from the separate 15–900 µm imaging probe could test this explanation. [Flight instrument inventory](https://amt.copernicus.org/articles/19/7951/2026/)

[Study overview](index.md) · [Flight observations](observations.md) · [Reproduction instructions](reproduction.md)

---
description: A forward-scattering calculation shows why one electronic threshold can represent several ice sizes, and how calibration changes the power of a prospective water-budget test.
---

# One extra pulse threshold still permits ice inventories on opposite sides of the water budget

The published Cloud and Aerosol Spectrometer (CAS) channels tell us how many crystals produced signals within specified ranges. An electronic threshold responds to light collected at particular angles. If the signal rises and then falls with physical size, several diameters can end up on the same side of that threshold. We simulated the scattering explicitly to test what recovering the flight’s individual pulses could add. [CAS operating principle](https://www.dropletmeasurement.com/wp-content/uploads/2020/02/DOC-0167-Rev-E-3-CAS-DPOL-Manual.pdf#page=5) · [Published FT5 spectrum](https://doi.org/10.5194/amt-19-7951-2026-supplement)

## Three physical diameters give the same nominal threshold signal

Particula calculated the light scattered by compact, homogeneous ice spheres at a wavelength of 658 nm. We integrated the sphere’s angular scattering over a forward annulus, varied electronic gain and pulse-amplitude spread, then assigned a probability of detection in each optical channel. The primary response assumes uniform collection from 4° to 12°, ice refractive index 1.31 and a water-sphere reference calibration. A second collection range and an ice-reference calibration tested these choices. The flight did not release its unit-specific voltage thresholds, gain stages or raw particle pulses. Crystal habit also matters. Another airborne contrail campaign used an aspherical ice calibration. [Manufacturer's CAS manual](https://www.dropletmeasurement.com/manual/operator-manual-cloud-aerosol-spectrometer-depolarization-option-cas-dpol/) · [Alternative CAPS optical geometry](https://www.aerosols.univie.ac.at/instrumentation/caps/) · [Märkl et al., Section 2.2.1](https://acp.copernicus.org/articles/24/3813/2024/)

| Modeled 4–12° calibration reference | Physical ice diameters crossing the indicated 2 µm cut |
|---|---|
| Water spheres | 1.389, 2.199 and 2.730 µm |
| Ice spheres | 1.495, 2.154 and 2.760 µm |

The instrument must associate increasing channel labels with ordered electronic thresholds. We smoothed the calibration signal in log diameter and fitted a nondecreasing response. At the nominal smoothing width (0.08 in log diameter), the added 1.5 and 2.0 µm labels mapped to the same pulse amplitude. Stronger smoothing can separate the thresholds, and an operator can choose distinct electronic cuts directly. Neither change makes forward-scattered light a unique measure of physical diameter. The simulated particle signals themselves retained the unsmoothed scattering response.

## Matched 20-channel spectra contain 7.54 or 41.11 kg of frozen water

We passed each evolved ice population through the optical detector before fitting the middle flight spectrum. We allowed mixtures of entire physical trajectories to vary while holding the emitted vapor, outlet tracer and sampling convention fixed. At unit relative sampling of gas and ice, each mixture had to match the particle index, indicated effective diameter, range of passage vapor and ice relative humidity, and the terminal thermometer within its stated accuracy. The 5.921 ppbv tracer enhancement is a passage average used conditionally for the timed spectrum. Relative humidity depends on water vapor and temperature and does not count as another independent measurement. [Source and chase conditions](parcel-histories.md)

| Allowed difference from the common modeled 20-channel fractions at a fixed 28.02% pulse split | Lowest frozen water (kg per equivalent kg H₂) | Highest frozen water (same units) |
|---|---:|---:|
| Pin every channel to the reference | **7.544** | **41.108** |
| Permit 0.0000001 of total count per channel | 7.522 | 41.250 |
| Permit 1% in total variation | 7.155 | 44.017 |

For the first row, the two populations match the same indicated effective diameter of 2.80 µm and apparent particle index of 2.50 × 10¹⁵ per equivalent kg H₂. Both have 28.02% of dominant-channel pulses above the extra threshold. Their mean terminal vapor is 213.801 ppmv. Their mean terminal temperatures differ by only 0.015 K. Frozen water includes surviving modeled ice below the diameter cutoff and excludes the dry seed mass. Even the most restrictive match admits examples below and above the emitter’s 8.938 kg of released vapor. Nothing in this construction assigns probabilities to the two source histories.

These values came from 150 contributing or candidate trajectories re-evolved on an NVIDIA GeForce RTX 5060 with 256 dry-seed classes, four freezing cohorts and 16,384 time intervals. Each final mixture uses 18 of the refined histories. The two histograms match a common target within 3 × 10⁻¹¹ of the total count per channel. The target retains a small discrepancy with the digitized flight spectrum, including the sparse large-crystal tail. Enlarging the physical trajectory set or altering the probe calibration could widen the interval. The concrete pair already demonstrates the ambiguity for this detector model. [Reproducing the inventory and histogram checks](reproduction.md)

## Eight calibrated amplitude intervals can distinguish some water excesses

Discriminating among three *fixed* simulated populations is easier than excluding every tested population that could satisfy the emitted-water budget. Under known nominal calibration, one added threshold identifies three selected fixed histories at least 98.3% of the time with 32 independent dominant-channel particles. The matched pair above shows why this success would leave other histories open.

For a stronger test, we divided the dominant channel into eight intervals in log pulse amplitude. We trained a separate pulse score for each designated alternative, then determined the largest possible frequency of flagged pulses across budget-compatible model mixtures. The exact upper binomial tail at that frequency gives a count threshold for rejecting the budget. A prospective flight test would need to choose its score before viewing its pulses. These designs assume independent, representative, qualified particles inside the broad channel.

| Target population at known calibration | Independent pulses | Flags needed to reject | Power | Maximum false rejection |
|---|---:|---:|---:|---:|
| Higher mass | 256 | 172 | 99.8% | 4.1% |
| Intermediate mass | 256 | 238 | 18.4% | 4.6% |
| Intermediate mass | 4,096 | 3,706 | 94.1% | 4.7% |

For example, 172 flags in 256 pulses suffice to reject the budget under the high-mass rule. A budget-compatible population has at most a 4.1% chance of reaching that count under the nominal calibration. Under the specified high-mass population, the probability of at least 172 flags is 99.8%. The intermediate-mass rule scores pulses differently, so its cutoff applies only to flags counted with that rule.

The high-mass score flags 75.1% of pulses in its target population versus a budget-compatible ceiling of 61.7%. For the intermediate case those values are 91.2% and 89.7%, so many more particles are needed. Bursts of crystals from the same parcel can reduce the effective sample size.

## Calibration uncertainty can erase the gain from counting more pulses

We then challenged both scores with 36 combinations of reference material, angular collection range, gain and pulse spread. Both budget-compatible ceilings rose to at least 99.994%. In the [archived power table](reproduction.md#which-data-are-measured) (`pulse/optics/source-power.csv`), `reject_at_or_above` becomes 257 for a sample of 256 pulses. Even flagging every pulse would leave a budget-compatible calibration that produces this outcome more than 5% of the time. Neither rule can reject the budget under these conditions. These probabilities describe a proposed experiment with the tested populations and calibrations. The 2023 flight supplied no pulse record for this test.

The next measurement would pair the full raw-amplitude histogram with the actual discriminator table, gain settings and calibration. A second scattering angle or independent measurement of the same small crystals’ physical sizes would test which branch of the response they occupied. The separate 15–900 µm imaging probe on this flight could check the coarse tail, but it cannot resolve the dominant 1.10–2.83 µm channel. [FT5 instruments](https://amt.copernicus.org/articles/19/7951/2026/) · [Merged data catalogue and release information](https://halo-db.pa.op.dlr.de/dataset/11644)

[Study overview](index.md) · [Flight observations](observations.md) · [Reproduction instructions](reproduction.md)

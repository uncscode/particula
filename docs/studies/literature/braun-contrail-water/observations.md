---
description: Ice counts, optical size channels and gas tracers delimit which source-water claims can be tested in the Nephele flight.
---

# The dry contrail held little detected ice, while three timed spectra admit the same ice mass

Braun and colleagues measured two different kinds of evidence on 12 December 2023. Their Figure 11 compares photographs, counts and reported ice diameters in a dry and a humid encounter. Their supplement pairs three timed size spectra with separate estimates of crystal number per unit of tagged exhaust. The dry passage lies outside the published flight time series, and the humid photograph has no unique time label there. Each comparison answers a different question. [Braun et al., Figure 11](https://amt.copernicus.org/articles/19/7951/2026/#section4) · [Three timed spectra, Figure S1](https://doi.org/10.5194/amt-19-7951-2026-supplement)

## Detected ice in the dry encounter accounted for at most 5% of the emitted vapor

For compact ice spheres of density 917 kg/m³, ice mass equals crystal number times density times mean crystal volume. Diameters measured in metres give volume in cubic metres. The emitter supplied 8.938 kg of vapor per equivalent kilogram of hydrogen.

| Figure 11 encounter | Ambient relative humidity over ice | Detected number per equivalent kg H₂ | Reported diameter | Ice mass if reported diameter is the cubic mean (kg per equivalent kg H₂) |
|---|---:|---:|---:|---:|
| Dry, thin contrail | 44% | 4.2 × 10¹³ | 1.9–2.8 µm | 0.14–0.44 |
| Humid, persistent contrail | 103% | 3.8 × 10¹⁵ | 4.0–4.1 µm | 116.8–125.7 |

The dry upper bound also applies if the reported size is the area-weighted effective diameter. That diameter, the third diameter moment divided by the second, is at least as large as the cubic mean of the same population. Even the upper bound represents just 4.95% of the emitted vapor. The location of the remaining water is unknown. The paper refers to both mean volume diameter and effective diameter. [Measurement and terminology](https://amt.copernicus.org/articles/19/7951/2026/)

The humid observation supports a relative mass difference even with the weaker effective-diameter interpretation. For a cloud probe that counts only diameters of at least 0.5 µm, the mean squared diameter is at least 0.25 µm². Multiplying by an effective diameter of 4 µm gives a mean cubed diameter of at least 1 µm³. At the reported count that yields at least **1.82 kg/kg**, more than four times the dry upper bound but still below the water release. These moment calculations require that count and size refer to the same detected population and interval, and that optical size represents physical size. Differential sampling and the unavailable spectrum prevent recovering the humid ice mass from the photograph and bulk values alone.

## The middle of three timed passages contained more crystals per unit of emulator tracer

The chaser sampled ice with an external cloud probe and gases through nearby inlets. Nitrous oxide (N₂O) tagged the emulator. Carbon dioxide (CO₂) traced the carrier engines. Dividing excess ice concentration by excess N₂O compares the ice accompanying a given amount of emulator exhaust. The paper’s apparent particle index also uses the tracer release and gas reference volume to express the number per equivalent kilogram of hydrogen.

| Passage near the spectrum (UTC) | Published apparent crystal index (per equivalent kg H₂) | Published effective diameter | Ice per ppbv excess N₂O where the enhancement reaches 8 ppbv (cm⁻³/ppbv) |
|---|---:|---:|---:|
| 20:28:59 | 4.6 × 10¹⁴ | 4.2 µm | 3.00 |
| 20:34:53 | 2.5 × 10¹⁵ | 2.8 µm | 13.10 |
| 20:38:14 | 1.8 × 10¹⁴ | 5.1 µm | 1.34 |

We digitized Figure 7 and integrated the nearby passages. The middle passage retained the highest count per unit of tracer when gas timing, background and graph reading changed. Its mean aircraft separation was 1.46 km and its mean ambient relative humidity over ice was 94.6%. The supplement gives a timestamp for its spectrum but leaves the integration window unspecified. The count contrast establishes neither a cause for the change nor a corresponding mass contrast. [Flight records and tracer threshold](https://amt.copernicus.org/articles/19/7951/2026/) · [Spectrum labels](https://doi.org/10.5194/amt-19-7951-2026-supplement)

## How the orange spectrum sets the channel fractions

A single channel in the middle spectrum contains nearly three quarters of the detected crystals. To recover that share from [the study archive](reproduction.md#which-data-are-measured), select the 20:34:53 rows in `spectra/bins.csv`. Use the unrounded channel edges in the file. For this nominal reconstruction, assign zero to blank heights in `density_per_log10_cm3`.

We interpret each plotted height as a number concentration per decade of diameter. Multiply each height by `log10(upper_um / lower_um)` and divide each resulting area by the sum of all 20 areas. The 1.098–2.826 µm channel spans about 0.411 decades and accounts for **74.45%** of the total (`number_fraction`). Multiplying every height by the same positive factor scales each area and the total equally, leaving all channel fractions unchanged.

[Figure S1](https://amt.copernicus.org/articles/19/7951/2026/amt-19-7951-2026-supplement.pdf#page=2) separately reports an apparent ice emission index of 2.50 × 10¹⁵ crystals per equivalent kg H₂. Multiplying the channel fraction by that index gives 1.86 × 10¹⁵ crystals per equivalent kg H₂ in the broad channel. This is how the study converts the spectral shape to counts per unit of exhaust.

**The absolute concentration remains unresolved.** Before normalization, the areas sum to about **13,360,102 cm⁻³** using the unit printed in Figure S1. The [Figure 7 time series](https://amt.copernicus.org/articles/19/7951/2026/amt-19-7951-2026-f07-web.png) gives a mean ice concentration **89.51 cm⁻³ above local background** over 20:34:21–20:35:17 UTC (the orange `passage` row in `tracer/matched-windows.csv`). Figure S1 does not specify its averaging interval. These summaries cannot establish a unit correction or a common concentration for the two observations.

## The same channel populations permit equal masses or a twofold water excess

The channel fractions leave the sizes within each channel unknown. Assigning every crystal its channel’s geometric-center diameter reproduced the reported effective diameter to its printed precision in the last spectrum only. In the middle spectrum this assumption gave 18.08 kg/kg and an effective diameter of 3.09 µm, compared with the printed 2.8 µm.

![Possible ice masses from each timed spectrum as particle sizes vary within the measured channels, alongside the emitted-water inventory.](../../../images/braun-contrail-water/flight-bounds.webp)

**Figure 3.** *Ice-mass bounds for the three timed passages.* Thick lines retain nominal channel populations and the exact printed effective diameter. Thin lines allow two-pixel reading errors, hidden or overlapping sections of the curves, and rounding of the diameter. Circles are the geometric-center estimates before imposing the diameter constraint. The bounds describe possible size assignments under the stated assumptions.

With positive counts, physical diameter equal to optical diameter, and each reported effective diameter held fixed, all three nominal ranges include **8.25 kg/kg**. We constructed three such distributions and checked their masses with Particula. Redistributing particles inside the middle spectrum’s bins instead gives **17.876 kg/kg**, twice the emitter water, while preserving all three nominal channel histograms, particle indices and effective diameters. These constructions give two indistinguishable explanations under the binned observation model. The data assign no probabilities to them.

The middle spectrum puts 74.45% of its nominal count in the 1.10–2.83 µm optical channel. If those bounds were exact *physical* sizes, at most 15.2% of that channel could be at least 2 µm across while remaining within the emitted-water budget. The upper bound rises to 40.7% allowing graphical uncertainty, or 54.5% if the count index is also 10% lower. The last change is a sensitivity case. In the scattering calculation, several physical sizes can give the same electronic pulse amplitude, so a discriminator inside this channel measures a different quantity. [Pulse-height calculation](detector-and-power.md)

## Two quiet intervals already span the expected vapor signal

The middle passage showed a 4.44 ppmv vapor enhancement over interpolated local background. Holding its size distribution fixed over the nearby passage, the largest positive difference between estimated ice and tagged source water was equivalent to 2.54 ppmv across the tested sizing, source and gas-volume assumptions. This is a modeled requirement for additional water. The measured enhancement includes water from both exhausts and ambient variability.

| 56-second interval | Measured vapor relative to interpolated background |
|---|---:|
| Quiet, before middle passage | +2.35 ppmv |
| Middle passage | +4.44 ppmv |
| Quiet, after middle passage | +2.81 ppmv |

Only these two disjoint quiet intervals met the full ice, tracer, visibility and timing criteria. Moving the integration within the same two quiet stretches gave apparent changes from −7.29 to +2.86 ppmv. The stated vapor instrument specification, 50 ppmv or 5% at the concentrations of interest, supplies no measured standard error for a background-corrected passage mean. A prospective one-sided test with 5% false positives and 80% power for a 2.54 ppmv signal would need a paired standard error of about 1.02 ppmv or better under unbiased Gaussian errors. Co-located gas, seed and ice measurements would still be needed to allocate that signal to a source. [Waran and CR-2 measurements](https://amt.copernicus.org/articles/19/7951/2026/) · [Waran instrument characterization](https://doi.org/10.5194/amt-11-4015-2018)

[Study overview](index.md) · [Source-to-chase parcel calculation](parcel-histories.md) · [Reproduction instructions](reproduction.md)

# Sublimation and settling reversed which cloud transmitted more light in the dry pulse

Ice water can disappear long before a cloud’s small crystals stop intercepting light. In the matched dry-air pulse, the freeze-dried mineral population produced about 60 times as many ice crystals as the re-compacted population during ascent. Distributing the same water across those crystals gave them four times the projected area. They sublimed faster in dry air, while much of the ice in the re-compacted cloud left by settling. Below we compare the freely growing clouds, isolate size and number at fixed water, then test the optical assumptions against aircraft data. [Wagner et al., chamber measurements](https://doi.org/10.1029/2024JD041576)

## Inherited ice narrowed the optical difference between the freely growing clouds

The reference parcels began at 230 K and 300 hPa with 100 mineral cores per litre. They rose 219 m at 0.2 m/s. Newly formed ice consumed vapor and released latent heat. The more active freeze-dried cores seeded more crystals and accumulated more ice. At the end of ascent, air at 65% relative humidity over ice replaced half the air over 20 minutes. The parcels were still supersaturated when mixing began, so their ice could initially grow even as drier air entered.

| 500 m cloud layer, end of 20 min mixing | Suspended ice path, freeze-dried / re-compacted (g/m²) | Direct transmission at 804 nm, freeze-dried / re-compacted (%) |
|---|---:|---:|
| Freely growing reference | 0.3320 / 0.00660 | 97.97 / 99.96 |
| Same ascent and inflow, with ten inherited 20 µm-radius crystals/L | 0.6309 / 0.4820 | 96.74 / 97.79 |
| Same ascent, zero entrainment | 1.598 / 0.0310 | 93.17 / 99.87 |

Inherited ice made the reference clouds look more alike. It grew in both and consumed some of the vapor available to newly freezing particles. A separate constant-temperature test isolated that competition. Supplying the same vapor for one hour at 228 K produced 7.63 extra new ice crystals/L on freeze-dried cores without inherited ice, 1.09/L with ten inherited crystals/L, and zero with 100/L. In the last case the calculated humidity stayed below both measured spectra, where the model assumes zero activity.

| Inherited 20 µm-radius crystals/L | Extra new crystals/L, freeze-dried minus re-compacted | Range under coherent shifts in chamber humidity and counts |
|---:|---:|---:|
| 0 | 7.63 | 5.41–9.59 |
| 10 | 1.09 | 0.27–1.97 |
| 100 | 0 | 0–0 |

## Most freeze-dried cloud ice sublimated, while most re-compacted cloud ice settled out

To separate crystal size from the amount of ice formed, we took the two ascent populations and gave each 0.500 mg/m³ of suspended ice. We preserved their counts and scaled crystal volumes within each population. This gave effective radii of 26.5 µm for freeze-dried cores and 106.2 µm for re-compacted cores. Both parcels began at 228 K and ice saturation. Ice-free air at 50% relative humidity over ice replaced half the parcel over 20 minutes.

| Water per initial cubic metre (mg) | Starting ice | Sublimated | Settled out | Removed with outgoing air | Suspended at 20 min |
|---|---:|---:|---:|---:|---:|
| Freeze-dried | 0.500 | 0.33504 | 0.03975 | 0.12478 | 0.000428 |
| Re-compacted | 0.500 | 0.01878 | 0.35808 | 0.10291 | 0.02022 |

Disabling settling left more large crystals suspended in the re-compacted cloud. The optical reversal then came earlier and produced a larger transmission difference. Supplying ice-saturated air preserved the initial ordering. Giving both clouds intermittent pulses of dry air changed the crossover time even though the total amount of air replaced stayed the same.

| Inflow and settling treatment | When the freeze-dried cloud began transmitting more | Final direct transmission difference, dried minus compact (percentage points) |
|---|---:|---:|
| Steady dry air, settling | 17.63–17.67 min | +0.02487 |
| Steady dry air, no settling | 13.5–14.0 min | +0.23199 |
| Dry air in alternating two-minute intervals, settling | 16.5–17.0 min | +0.02776 |
| Steady ice-saturated air, settling | No crossover by 20 min | −0.85949 |

The settling control changes how we would interpret a measurement at minute 15. With settling, the [saved pulse](data.md) gives 99.8315% transmission for the freeze-dried cloud and 99.9404% for its partner. Without settling, the freeze-dried cloud already transmits **more** light by then. A measurement at that one time could therefore give opposite answers under the same dry inflow. Collecting the ice that falls out during the pulse would help distinguish loss by settling from ice returning to vapor.

The refined steady-pulse trajectory brackets the optical crossover to two seconds. Halving the integration step from 0.50 to 0.25 s across all four paired pulses changed the final transmission contrast by at most 0.0000102 percentage points. The two-second bracket describes numerical resolution. Humidity history, initial crystal sizes and crystal habit would all affect the timing in a cloud. [Plotted trajectory and paired endpoints](index.md)

## Time-dependent freezing produced larger reversals on the same cloud histories

We drew the starting ice water from 0.25–1.00 mg/m³ and both the incoming ice-relative humidity and the fraction of air replaced from 0.35–0.65. The primary calculation used triangular distributions centered at 0.50 and also varied chamber humidity and count errors. Each pair shared the same atmospheric conditions. At fixed freezing thresholds, the freeze-dried cloud initially attenuated more light in all 2,048 pairs. Its optical ordering reversed in 59.3% (95% Monte Carlo interval 57.1–61.4%). No positive difference exceeded the prespecified 0.1 percentage-point mark. Giving equal weight throughout the same input ranges lowered the reversal frequency to 51.1%.

| Source of variation under fixed thresholds | Reversed at 20 min | Middle 95% of transmission differences (percentage points) |
|---|---:|---:|
| Chamber scans only | 87.3% | −0.022 to +0.040 |
| Starting water and dry pulse only | 61.0% | −0.215 to +0.032 |
| Both, triangular inputs | 59.3% | −0.227 to +0.038 |
| Both, uniformly weighted inputs | 51.1% | −0.402 to +0.042 |

The time-dependent model allows each remaining susceptible core to freeze with a probability that depends on humidity and exposure duration. Calibrating that probability to the same ten-second chamber measurement changes how many new crystals form during ascent. With 30% of cores susceptible, the nominal ascent produced 28.3 and 4.38 crystals/L for dried and re-compacted cores. Under fixed thresholds the counts were 9.07 and 0.152/L. Matching the ice mass then produced two new size distributions.

| Freezing model on the same draws | Optical order reversed at 20 min | Extra direct transmission above 0.1 percentage points |
|---|---:|---:|
| Fixed thresholds | 149/256 | 0/256 |
| Time dependent, 12% of cores susceptible | 247/248 | 154/248 |
| Time dependent, 30% susceptible | 255/256 | 155/256 |
| Time dependent, 100% susceptible | 255/256 | 149/256 |

Eight draws in the 12% case required greater measured activity than that model permits. A fresh comparison reproduced the difference between models. The 30% model exceeded +0.1 points in 163/256 new pairs, while the fixed-threshold model again gave zero. Finite mineral counts also matter. In simulated 10 L samples, 447 of 2,048 pairs had no re-compacted ice to bring to the specified starting mass. Among the remaining 1,601 pairs, 62.8% reversed. These are conditional model frequencies under chosen cloud conditions. [Testing duration dependence and detectability](experiment.md)

## Crystal area reproduced typical extinction, but modeled spheres scattered too much light forward

In the INCA campaigns, size probes measured size and projected area, while a separate polar nephelometer sampled 804 nm scattering. We compared two estimates of extinction with the nephelometer during 6,054 in-cloud seconds within 0.5 K of 228 K. Assigning all crystals one sphere radius from total mass and number overestimated extinction. Using projected area usually brought the estimate closer. The comparison uses a size-probe effective diameter derived from mass and area, with no input from the nephelometer measurement under test. [Gayet et al., INCA observations](https://doi.org/10.1029/2004JD004803)

| Independent field comparison | Area or observed value | Spherical comparison |
|---|---:|---:|
| Median estimated / measured extinction, 6,054 seconds | 0.977, using area | 2.49, using identical mass-equivalent spheres |
| Flight dates with smaller absolute log error in extinction | 13/15 favor area | 2/15 favor identical spheres |
| Asymmetry of scattering, pooled medians | 0.772 measured | 0.882 for a spherical size distribution at representative effective diameter |

On a typical flight date, using area reduced the absolute extinction error by 0.41 km⁻¹. The multiplicative error shrank by a factor of 1.48 (whole-date bootstrap interval 1.10–1.79). Giving each date one vote produced an exploratory two-sided sign-test p-value of 0.0074. With the two campaigns as independent units, both favored area and the p-value was 0.50. Shared instrument calibration and cloud conditions therefore matter to the field inference. The flights support obtaining an area measurement. They did not determine the mineral or coating history of the sampled ice.

The sphere calculation also sent too much scattered light forward. To show what this affects, we retained the reference clouds’ 804 nm extinction and absorption and changed the assumed scattering direction or the surface below the layer. The fraction of light emerging upward changed sign over a reflecting surface. Direct-beam loss depends on extinction, while reflected light also depends on scattering angles and the surface.

| Reference cloud after mixing | Freeze-dried minus re-compacted upward spectral flux at the layer top (percentage points of incident horizontal flux) |
|---|---:|
| Native Mie spheres, black lower boundary | +0.0831 |
| Common aircraft-like asymmetry of 0.77 with a Henyey–Greenstein phase function, black boundary | +0.1836 |
| Native spheres over a Lambertian surface with albedo 0.6 | −0.0276 |

The calculation describes one layer at one wavelength. A broadband top-of-atmosphere flux would also require the overlying atmosphere, spectral weighting and natural cloud structure. The paired prediction can be tested closer to its assumptions by measuring size-resolved projected area, suspended ice water, fallout and direct transmission during the same dry pulse. [Paired experimental design](experiment.md) · [Simulation and field data](data.md)

# Different sources can mimic a cloud’s preference for large particles

Mixing air from two sources can mimic preferential removal of large particles even when each source loses the same fraction at every size. Suppose the first sample contributes 75 small particles and 25 large ones, and the second contributes 25 small and 75 large. In both size classes, let 60% survive in the first sample and 8% in the second. Together they leave 47 of 100 small particles and 21 of 100 large ones. Those are the same survival fractions [Xiao et al.](https://doi.org/10.1029/2026JD047330) inferred for one tropical cloud. This example shows why we need to know which air reached the outflow. How well do the flight measurements constrain that mixture?

## The aircraft sampled the lowest layer after the outflow

On [CAMP²Ex flight RF14](https://doi.org/10.5067/SUBORBITAL/CAMP2EX2018/DATA001) on 25 September 2019, 48 of the 66 times in the [authors’ dilution analysis](https://doi.org/10.5281/zenodo.19616059) met both the authors’ figure selection criteria and our instrument quality requirements. We used 14 seconds with a dilution index below 0.50 to represent outflow and 22 above 0.85 to estimate the background. Even the background may include cloud-processed air.

We estimated the incoming size distribution from eight altitude bands elsewhere on the flight, excluding all 66 times. The lowest band, below 1.2 km, supplied 33–43% of the source air under three sets of weights from Figure 6. The aircraft sampled that band 86–102 km away after the outflow. We therefore checked whether earlier air nearby could account for the trace gases.

Earlier samples nearby contained too little carbon monoxide to explain the outflow. Only six of the 14 outflow seconds had simultaneous methane, carbon monoxide, wind and particle measurements in the original records. In those six seconds, carbon monoxide averaged 105.1 ppb. We allowed a 25 km separation after transport plus a wind error of 3 m/s over the travel time. The highest concentration in the 37 earlier seconds that qualified below 4.7 km was 94.7 ppb. Even allowing twice the scatter of the carbon monoxide regression and no dilution required at least 97.9 ppb. An unobserved source could fill that gap.

## The choice of logarithm changes absolute counts by a factor of 2.303

The fast integrated mobility spectrometer reported number per logarithmic interval in dry diameter. We integrated using base-10 widths, consistent with the channel spacing of about 0.061 decades. Natural-log widths reproduce the archived Figure 2 series after five-second averaging and multiply concentrations by 2.303. A common factor cancels in a ratio of counts but changes the water available per particle in a cloud simulation. We use the base-10 convention throughout our comparison. We could not verify every step of the authors’ processing.

Two missing channels aloft limit the [main comparison](index.md) to about 485 nm. We included partial channels in proportion to their logarithmic overlap with 50–485 nm. At 35% mean dilution the estimated background supplied 114.25 of the 212.64 particles per standard cm³ measured across this range at 273 K and 1013 hPa. We applied a single survival fraction to the reference source mixture to supply the remainder.

## Changing the air mixture closed the gap at 100 nm

The excess above 100 nm persisted when we changed the sampling times. The reference mixture overpredicted the count by 16.07 particles per standard cm³. Dropping each of the three outflow stretches in turn left an excess of 15.85–16.91.

Changing the source and background weights closed the gap completely. We required an exact match to the total. Methane and carbon monoxide each had to fall within one root mean square residual of their respective dilution fits. Both gases informed the dilution estimate, so the agreement checks internal consistency.

A second cutoff exposed a remaining discrepancy. With 33–43% of source air from below 1.2 km, matching the total and the 100 nm count exactly still left at least 41.82 particles above 125 nm per standard cm³. The aircraft measured 32.12. We chose 125 nm after examining this flight.

The best joint fit depended on how much air could come from the lowest layer. We minimized the larger absolute error at the two cutoffs. Dropping the 33–43% constraint reduced that error from 9.65 to 1.87 particles per standard cm³.

## Omitting the last four seconds allowed uniform loss within each source

To avoid splitting channels at a chosen cutoff, we fitted all 16 complete channels together. We allowed different survival fractions for 433 source samples lasting up to five seconds each. Each could contribute at most twice its share by duration within its altitude band. We retained the lowest-layer constraint and let the 22 background samples contribute in any proportions. We assumed particles kept their dry sizes. The 16 complete channels span 50.71–485 nm and contain 207.76 particles per standard cm³, excluding the partial channel at 50 nm.

We asked how much survival had to vary across sizes within a source to fit every channel. We allowed an error of 0.739 particles per standard cm³ per channel, estimated from simulated flights with uniform loss within each source. With all 14 seconds, at least one source needed a spread of 5.6 percentage points between its highest and lowest survival fractions. Omitting the last four seconds brought the best uniform fit within the error allowance.

| Outflow sample | Worst channel error in best uniform fit (standard cm⁻³) | Minimum survival spread |
| --- | ---: | ---: |
| All three stretches, 9 + 1 + 4 seconds | 1.518 | 5.6 percentage points |
| First two stretches, 9 + 1 seconds | 0.584 | 0 |

Keeping all 14 seconds and adding a hypothetical narrow population also allowed uniform survival within each source. The smallest successful addition among 35 tested lognormal shapes contained 5.47 particles per standard cm³ at a median diameter of 105 nm and geometric standard deviation of 1.06. We added no gas or air with these particles. The flight supplies no independent evidence for that population.

The instrument team reports 10% uncertainty in total concentration. We lack the errors and correlations across channels needed to set a field tolerance. Holding the simulated tolerance fixed for a shorter record shows how much those four seconds matter. It cannot establish a detection in the field.

## No pair of samples in a second storm met all the conditions within 5 km

Could a repeat pass through outflow help identify the same air? We tested the sampling strategy in a different storm. We used [Barth et al.’s published windows](https://acp.copernicus.org/articles/26/9907/2026/acp-26-9907-2026-supplement.pdf#page=16) for a Mississippi multicell storm on 2 September 2013. The [SEAC⁴RS DC-8](https://doi.org/10.5067/ASDC/SUBORBITAL/SEAC4RS_Merge_Data_1) crossed the outflow twice near 11.9 km, about 22 minutes apart. Only 44 seconds on the first pass and 16 on the second had simultaneous gas, wind and particle data.

We used [Doppler radar velocities](https://registry.opendata.aws/noaa-nexrad/) from Jackson and Slidell to estimate horizontal transport at fixed altitude. Requiring radar, aircraft and regional winds each to predict arrival within 5 km allowed 14 pairs without reusing any second. We also required altitudes within 100 m and compatible carbon monoxide and carbon dioxide. Both [optical particle instruments](https://doi.org/10.5067/ASDC/SUBORBITAL/SEAC4RS_Aerosol_AircraftInSitu_DC8_Data_1) recorded a lower mean concentration of large particles on the later pass across all such sets of 14 pairs.

Those pairs sampled different cloud conditions. We required measurable ice on both passes, comparable readings from two ice probes, similar temperature and similar liquid-equivalent optical signals. The optical signal alone cannot establish that liquid was present. Even before applying winds, none of the 419 gas- and altitude-compatible pairings met all the cloud conditions.

## Extending the pass to follow the ice plume left a fragile match at 10 km

The first ice probe continued to register at least 0.01 g/m³ for 61 seconds beyond the published second pass. We examined this interval separately after seeing the ice record. Sixty seconds had the necessary gas and optical data. The cloud and gas screens now allowed 79 possible pairings, many sharing a second. Even the closest predicted arrivals fell outside the 5 km limit. The shortest distances were 7.54 km for Jackson and Slidell, 7.75 km for Jackson and Columbus, and 8.00 km for Mobile and Columbus. Requiring both radar beam centers within 1 km of flight altitude left no complete paths. The available winds cannot exclude a closer match.

At 10 km, the forward Jackson–Slidell calculation and both other wind estimates allowed four pairs without reuse. For all nine ways to choose those four pairs, one optical instrument (UHSAS) indicated a decrease in mean concentration and the other (LAS) an increase. The table shows later minus earlier counts in particles per standard cm³ for optical bin centers of 200–355 nm on a common polystyrene latex calibration. The ranges span alternative assignments.

| Comparison | UHSAS | LAS |
| --- | ---: | ---: |
| Published passes, 14 pairs at 5 km, no cloud screen | −15.67 to −11.38 | −14.00 to −9.73 |
| Added interval, four pairs at 10 km with cloud screen | −9.09 to −4.46 | +0.75 to +3.59 |
| Same test with optical times shifted one second earlier | −10.68 to −7.75 | −4.57 to +0.88 |

The first two rows differ in time coverage, distance and cloud conditions, so the change cannot be attributed to cloud matching alone.

Checking the radar paths in reverse left just one pair at 10 km. Both instruments recorded a decrease for that pair, but shifting the optical times one second earlier reversed the LAS result. Using Jackson and Columbus for the reverse check eliminated the match. These comparisons cannot establish a removal rate.

A repeat flight could sample across the predicted arrival region and another 3 km into the neighboring ice plume. Continuous gas measurements, winds at flight altitude and synchronized particle instruments would help test whether the decrease persists in comparable cloud conditions.

[Simulated scavenging and its consequences](index.md) · [Data and replay](reproduce.md)

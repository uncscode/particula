# What the burst and the quiet period reveal about crystal supply

A ground camera records arrivals. Inferring how many crystals a freezing drop released requires their flight times, the fraction that grew into recognizable shapes, and the number of parent drops that sampled the same part of the storm. We tested these requirements against the original flux calculation, two equal hours with different arrival rates, and the five-minute shape of the burst. The final 45 minutes probe where a constant-yield model sends the crystals that it delays. [Main study](index.md) · [Pfeifer et al.](https://doi.org/10.1038/s43247-025-02953-3)

## Two counts answer different questions

For each camera size bin we multiplied concentration per metre of diameter by the bin width and measured vertical velocity. Summing the bins gives number flux in m⁻² s⁻¹. To repeat the authors' lower estimate, we retained the velocity sign, integrated over 15:30–17:00 UTC and divided the column and aggregate flux by the reconstructed parent-drop flux. Each pair of hemispheres contributed one drop to that denominator. The timing analysis instead follows descending particles with positive measured speeds and divides by the hemisphere flux alone, halved to represent visible breakup pairs. [Pfeifer et al., Equations 3–7](https://doi.org/10.1038/s43247-025-02953-3) · [Data](https://doi.org/10.5281/zenodo.17434700) · [Author notebook](https://doi.org/10.5281/zenodo.17434749)

| Phase III comparison, 15:30–17:00 UTC | Published value | Reconstructed from the archive |
| --- | ---: | ---: |
| Classified columns and aggregates per parent, Equation 5 | 1.2 | 1.179 |
| Upper estimate, assigning small particles to fragmentation | 6.1 | 5.47 using Equation 6, 6.77 using the notebook expression |
| Downward classified arrivals per visible hemisphere pair | — | 7.79 |

The printed upper-limit equation and the plotting notebook use different numerators. Neither reproduced 6.1 with this phase integration, so the reconstruction uses the reproducible lower estimate as its reference. The cameras reliably detected objects near 93.4 µm, but shape classification began around 0.41 mm. The authors estimated less than 5% error separating columns and aggregates from drops and pellets. For hemispheres, the authors described their visual assessment as “an overall classification accuracy of 20%.” It supplies no event-specific confidence interval for reconstructed breakup flux. Some broken drops lack recognizable halves, some elongated pellets resemble them, and an aggregate containing several columns counts as one arrival. [Classification methods and Figures 7–9](https://doi.org/10.1038/s43247-025-02953-3)

## A moving refreezing layer shifts crystals between hours

We identified the depth of enhanced radar depolarization across a lower interface and traced descending, size-resolved camera flux backward until it intersected that moving interface. Median interface height rose from 443 m in the 14:30–15:30 hour to 649 m in the 15:30–16:30 hour. The radar detects nonspherical hydrometeors over a layer, so its height constrains a release scenario. It does not locate individual breakups. [Original radar](https://hdl.handle.net/21.12132/1.d980ed07e8924e86) · [Slow-echo measurements and limitations](radar-and-wind.md#the-slow-echo-strengthened-at-409-m)

| How crystals were assigned to the two hours | Late/early classified arrivals per visible pair |
| --- | ---: |
| Ground arrival time | 10.84 |
| Release at the central radar interface, measured camera speeds throughout | 1.54 |
| Same speeds, release at alternate contours within the interface | 1.37–1.76 |
| Release halfway between the ground and each of those contours | 3.47–4.39 |
| Central interface, equal weights for camera and observed slow-echo speed where resolved | 1.00 |
| Central interface, slow-echo speed wherever resolved | 0.53 |

At the central height and camera speeds, the median early crystal transit was about 29 minutes. The median hemisphere transit was five minutes. Adding roughly 7.4 minutes of crystal residence before the camera-speed descent also brought the ratio to one. Halving the integration step changed the equal-weight ratio by less than 0.001. The transfer from Doppler speed to particle flight time dominates that numerical shift. Resampling paired ten-minute source-time blocks within each hour gave a central 95% range of 0.91–4.95 around the camera-speed calculation. One storm supplies these blocks. [Transport calculation and uncertainty source](https://github.com/uncscode/particula/tree/main/studies/hyytiala-ice-burst)

## The late arrivals test conservation of crystal number

Bringing the two hourly averages into agreement left a timing error. In a forward run we released crystals in proportion to the measured supply of breakup pairs, drew their speeds from calibration observations and predicted four withheld ten-minute blocks. With equal weights on radar and camera speeds, one fitted yield predicted 3,545 crystals m⁻² s⁻¹ in the 16:40–16:50 decline, when the camera recorded 569. Using the yield pooled from both hours still predicted 2,277. Slow transit moved arrivals into precisely the interval in which the camera count was falling.

For a more demanding test we fitted the five-minute record from 14:50 to 17:10, again withholding four ten-minute windows. The first model used one yield and one speed distribution. A second fitted a time-varying supply of visible crystals per pair at release, with one value every ten minutes and a smoothness penalty. A third kept the yield constant but varied the fraction of crystals taking each of seven travel times, from 0.25 to 2.5 times the camera-speed transit. Automatic differentiation supplied the gradients for fitting. The core CUDA comparison covered 42 combinations of model, calibration windows and geometry, with 138 optimizer starts. All models inferred breakup forcing from the same storm's hemisphere observations. These withheld predictions test recovery of missing blocks within this storm. [Scientific model and fitting source](https://github.com/uncscode/particula/tree/main/studies/hyytiala-ice-burst)

| Five-minute model | Error across four withheld windows (RMSE, crystals m⁻² s⁻¹) | Mean flux during 17:10–17:55 (crystals m⁻² s⁻¹) |
| --- | ---: | ---: |
| Measured by the camera | — | 5.54 |
| Fixed yield and camera-speed distribution | 769 | 63.1 |
| Time-varying visible supply at release | 428 | 1.25 |
| Constant yield, time-varying allocation among seven travel times | 379 | 518 |

The model with seven travel times sent far too many crystals to the camera after the burst. To count those arrivals, open `ground-flux.csv` in the [plot data](../../../../website/public/study-data/hyytiala-ice-burst/plot-data.zip). The `constant_yield` column gives the fit with seven travel times. The fixed speed distribution in the first model row is a separate calculation.

Select the nine bins with `start_utc_min` from 1030 through 1070. The last starts at 17:50 and ends at 17:55. Multiply each flux by 300 seconds and sum each column. Per square metre, the camera record (`measured`) implies about 14,952 arrivals. The seven routes deliver 1,397,502 and the changing supply (`variable_supply`) delivers 3,388. Divide the unrounded totals by 2,700 seconds to recover the mean fluxes in the [worked check](check_burst.py).

The travel-time fit gave the smallest error in the four withheld windows. Including the quiet period in calibration lowered its predicted flux during those 45 minutes to 132. It then predicted 1,336 during the 16:40–16:50 decline against 569 observed. The fitted source operates from 14:30 to 17:00 and conserves crystals assigned to the seven routes. Lateral export, longer storage and loss along the path could change the late arrivals. [Measured and fitted burst](index.md#the-period-after-the-peak-tests-what-fall-times-can-explain)

## Where could the extra visible crystals have come from?

The inferred supply rose and fell before the measured camera flux did. With the central radar height and camera speeds, it rose from 0.84 effective visible crystals per inferred pair at 15:10 to 22.8 at 15:30. The middle 80% of peak amplitudes across 200 within-event block resamples was 13.4–23.4. Halving the release height shifted the peak to 15:40. Lengthening crystal flight times by 40% moved it to 15:20. Fitting a change in visibility at arrival also recovered much of the same burst. The observations constrain the delivery of countable ice better than the place or time at which the change occurred.

| Challenge | Evidence from this event |
| --- | --- |
| Withhold the 15:50–16:00 crest as well | The variable-supply model predicted 2,673 in the measured five-minute peak bin (3,780 observed), then peaked ten minutes late. Its RMSE over the expanded holdout was 612 against 1,250 for the fixed-yield model. |
| Allow visibility to change at the camera | With central transit times, withheld RMSE was 545 for changing visibility and 428 for changing release supply. With 40% longer flights, the respective errors were 565 and 616 crystals m⁻² s⁻¹. |
| Let observed pellet-half size alone set a different yield | Eight constant yields fitted to the measured hemisphere-size classes gave a withheld RMSE of 723 crystals m⁻² s⁻¹. |
| Count every detected small particle with a measured downward speed as possible early ice | Under central transport, 15:00–15:10 could accommodate at most 4.83 crystals per pair. Classified arrivals alone required at least 17.89 at 15:50–16:00. |

The small-particle budget challenges an explanation based solely on whether *detected* particles crossed the 0.41 mm classification threshold. It leaves room for much smaller splinters outside the camera's detection range or particles falling elsewhere. The test for local production is therefore a paired measurement of small-ice number and parent flux along the wind. The existing aloft observations narrow down where to look. [Radar and wind comparison](radar-and-wind.md) · [Model source and replay](https://github.com/uncscode/particula/tree/main/studies/hyytiala-ice-burst) · [Plot data](../../../../website/public/study-data/hyytiala-ice-burst/plot-data.zip)

# Could an ice-rich patch pass the camera and leave it quiet?

The source that came closest to the quiet period changed when we withheld later observations of the parent drops. At the finest resolution, a local rise in visible crystals per breakup pair predicted 7.07 crystals m⁻² s⁻¹ when its parent supply followed the pellet measurements. A patch of ice entering 12 km upwind predicted 19.24. The camera measured 5.54. Continuing the earlier parent supply instead raised the local prediction to 41.27, leaving the incoming patch closer. Both then substantially overpredicted the measured decline. The camera record alone therefore supplies no robust attribution to one source. An upwind measurement would have to establish how much small ice was available to enter the flow. [Ground record and earlier fall-time fits](burst-fit.md) · [Event measurements](https://doi.org/10.1038/s43247-025-02953-3)

## Does the fitted source predict the end of the burst?

The earlier wind comparison placed the modeled 409 m crossing of a typical peak crystal about 10–13 km upwind, compared with about 3 km for a pellet half. The open-boundary comparison uses the observed horizontal wind and prescribed settling speeds with zero vertical air motion. [Measured winds and footprint assumptions](radar-and-wind.md#wind-places-the-peak-crystals-farther-upstream-than-the-pellet-halves)

The reference domain extends 12 km upwind, 4 km downwind, 8 km across the wind and 800 m above ground. We averaged modeled arrivals over a 2 km by 2 km square centered on the camera. Comparison with its point measurement assumes the camera represents this 4 km² mean. Particula’s FlowGrid, GridReplay and GridRun transported particles in the time-dependent horizontal winds from the sounding and lower lidar observations. Camera measurements before the peak supplied the settling speeds, held fixed throughout descent. We treated both sources as already visible. No independent observation established the upwind sizes or habits. [Sounding and camera data](https://doi.org/10.5281/zenodo.17434700) · [Doppler winds](https://hdl.handle.net/21.12132/1.0d2626e5c4474cea)

We divided the downward flux of pellet halves by two and traced it back to 409 m to estimate the supply of breakup pairs. In both models a fitted constant yield can supply visible ice in proportion to those parents. In the local model, a temporary increase in yield multiplies the parent flux across the 409 m plane. In the patch model, a pulse of ice enters through the upwind face independently of the local parent flux. We assumed a number flux uniform across the 8 km width and between 100 and 700 m in height. Each pulse had the same three adjustable properties. We fitted its amplitude, central time and duration. A reference run holds yield constant throughout. [Scientific source and replay](https://github.com/uncscode/particula/tree/main/studies/hyytiala-ice-burst)

Using automatic differentiation, we fit the five-minute downward crystal flux from 14:50 to 16:40 UTC. We then compared the predicted 16:40–16:50 decline and the 17:10–17:55 quiet period with the camera record. An additional fit withheld ten minutes around the peak. The later camera flux was excluded from both fits, though earlier work had already examined the aftermath. The interior source uses the observed parent supply throughout, applying one station's time series across the release plane.

In the first calculation the incoming patch gave the smallest calibration error, partly because it reached nearer to the measured peak. The average downward camera flux at 15:50–16:00 was 3,592 crystals m⁻² s⁻¹. The patch supplied 2,448 and the local pulse 2,065. Once calibration ended, the local source came much closer to the quiet-period average. It predicted 6.74 against 5.54 measured, while the fitted inlet still supplied 77.1. [Open-flow plot data](../../../../website/public/study-data/hyytiala-ice-burst/open-flow-plot.zip)

| Initial transport calculation | Calibration RMSE, 14:50–16:40 | Mean in decline, 16:40–16:50 | Mean in quiet period, 17:10–17:55 |
| --- | ---: | ---: | ---: |
| Camera | — | 569 | 5.54 |
| Constant yield per breakup pair | 945 | 1,782 | 115 |
| Added local yield pulse | 643 | 1,000 | 6.74 |
| Incoming ice patch | 526 | 1,330 | 77.1 |

All entries are in crystals m⁻² s⁻¹. Calibration error is the root-mean-square difference between modeled and measured five-minute fluxes. Hiding the 15:50–16:00 peak as well made the quiet-period predictions less accurate. The local and incoming pulses then predicted 21.2 and 180 crystals m⁻² s⁻¹.

The fitted local excess reached 34.9 visible crystals per inferred breakup pair. Its timing matters because the number released every minute also depends on how many pairs are supplied. We tested that dependence by cutting off parent observations at 16:40 UTC and continuing their inferred 16:10–16:30 mean from 16:30 onward at the release plane. The local model then gave 1,091 in the decline and 43.7 in the quiet period, against 1,000 and 6.74 when the measured parent history was available. The inlet still gave 77.1 during the quiet period. Both pulse fits placed their constant background yield at zero, so only the local pulse depended on the later parent measurements. Its closer agreement with the quiet camera was conditional on the observed decline in parents.

The primary patch fit required a peak inflow of 124,400 visible crystals per square metre of the upstream face per second. Dividing this horizontal number flux by the wind normal to the face at each height implied a mean concentration of 7.32 crystals L⁻¹ across 100–700 m, ranging from 5.44 to 10.24 crystals L⁻¹ with height. The pulse spent about 61 minutes above half its peak flux. A time series of upstream ice number concentration could test both the amplitude and the duration.

![Measured and predicted crystal flux through the burst, with quiet-period detail on a partly logarithmic scale. The mean late flux was 5.54 measured, 6.74 from the local yield pulse, and 77.1 from the incoming patch.](../../../images/hyytiala-ice-burst/open-flow.svg)

*Figure 1. Both panels show the initial 12 km calculation with eight settling speeds and measured parent supply. Left, observed and modeled five-minute downward number flux. The line at 16:40 UTC separates the fit from its later predictions (shaded). Right, the same late observations and predictions on a scale that is logarithmic above 1 crystal m⁻² s⁻¹. The shading here marks the 17:10–17:55 quiet period.* [Data behind both panels](../../../../website/public/study-data/hyytiala-ice-burst/open-flow-plot.zip)

The local mean of 6.74 hides a change in the sign of the error. In `open-flow-flux.csv` from the [figure download](../../../../website/public/study-data/hyytiala-ice-burst/open-flow-plot.zip), separate the row starting at 17:10 (`start_utc_min` = 1030) from the remaining eight five-minute bins. Average each column over those eight rows.

| Initial grid, crystals m⁻² s⁻¹ | Camera | Local pulse | Incoming patch |
| --- | ---: | ---: | ---: |
| 17:10–17:15 | 16.57 | 44.55 | 273.84 |
| 17:15–17:55 | 4.16 | 2.02 | 52.45 |

The local pulse delivered too much ice in the first five minutes and too little on average over the next forty. The incoming patch overpredicted both intervals. These curves use eight settling speeds. The [finest calculation](#which-source-predicts-the-quiet-period-with-only-earlier-parent-observations) uses sixteen.

## Where did the modeled ice go?

Open boundaries allow ice to fall outside the modeled camera area or travel through the edge of the domain while still airborne. The first calculation accounted for the number assigned to each source. The patch deposited a larger fraction on the modeled ground, yet it still sent too much ice into the camera area after 17:10. These percentages describe the chosen inlet, domain and sampling area. Changing the domain changes which particles reach the model boundary before landing.

| Fate of injected crystals by the end of the first calculation | Local yield pulse | Incoming patch |
| --- | ---: | ---: |
| Landed in modeled camera area | 0.94% | 2.02% |
| Landed elsewhere in the domain | 15.24% | 56.85% |
| Left the domain while airborne | 83.83% | 41.12% |
| Remained airborne inside the domain | <0.001% | 0.004% |

## How did inlet position and height change the late arrivals?

Refining the transport calculation changed how much late ice reached the camera and how strongly inlet distance appeared to matter. With eight settling speeds, moving the inlet from 12 to 15 km lowered the patch's quiet-period prediction from 77.1 to 10.1 crystals m⁻² s⁻¹. The fitted peak inflow rose from 124,400 to 189,800 crystals m⁻² s⁻¹ at the farther inlet. With sixteen settling speeds, a 15-second step and finer release spacing, the two inlet distances gave about 31 crystals m⁻² s⁻¹. Finer sampling of injection positions at 12 km reduced the estimate again, to 19.24. The patch flux was still sensitive to numerical resolution. The apparent benefit of the more distant source on the initial grid did not survive refinement. At 15 km the refined local and patch models still overpredicted the decline, giving 937 and 1,160 against 569 measured.

| Transport or source assumption | Quiet-period mean, local yield pulse | Quiet-period mean, incoming patch |
| --- | ---: | ---: |
| Inlet at 12 km, 100–700 m, initial grid | 6.74 | 77.1 |
| Same inlet, finer grid and more settling speeds | 6.50 | 30.9 |
| Same 12 km inlet, finest sampling of release positions | 7.07 | 19.24 |
| Inlet at 15 km, initial grid | 4.85 | 10.1 |
| Inlet at 15 km, finer grid and more settling speeds | 7.04 | 31.1 |
| Inlet at 12 km, alternate continuation of lower winds aloft | 4.66 | 25.7 |
| Inlet at 12 km, ice entering only at 100–400 m | 6.74 | 109.7 |
| Inlet at 12 km, ice entering only at 400–700 m | 6.74 | 43.7 |

The camera measured 5.54 crystals m⁻² s⁻¹ in this interval. Changing the assumed pulse shape could improve the fitted burst while predicting far too much late ice. In a subsequent sensitivity test, fitting separate rise and fall durations lowered calibration RMSE to 512 for the local source and 393 for the incoming patch. Their quiet-period predictions rose to 41.4 and 746 crystals m⁻² s⁻¹. These differences quantify sensitivity to the assumed pulse shape within this event.

## Which source predicts the quiet period with only earlier parent observations?

The finest 12 km runs used identical transport in both parent-supply tests. They placed releases every 125 m along the wind, 1 km across the wind and 6.25 m vertically on the inlet. When later pellet counts were available, the local source came closer to the quiet period than the incoming patch. With those counts withheld, the imported source came closer both in the quiet-period mean and across its five-minute bins. Both sources still predicted more than 1,040 crystals m⁻² s⁻¹ during the decline, nearly twice the measured 569.

| Finest 12 km calculation | Quiet-period mean, measured parents | Quiet-period mean, earlier parents held constant | Quiet-bin RMSE, earlier parents held constant | RMSE over all bins after 16:40, earlier parents held constant |
| --- | ---: | ---: | ---: | ---: |
| Camera | 5.54 | 5.54 | — | — |
| Local yield pulse | 7.07 | 41.27 | 58.05 | 266 |
| Incoming patch | 19.24 | 19.24 | 28.15 | 245 |

All fluxes and errors are in crystals m⁻² s⁻¹. At 15 km on the finer grid, withholding the later parent observations brought the two quiet-period means to 31.35 and 31.09. The seven CUDA transport runs tracked 11,778,240 particle records in 306.7 seconds on an NVIDIA GeForce RTX 5060, in addition to the CPU pilot. Resolving more paths narrowed the numerical comparison, but the unmeasured upstream ice population and the late parent supply mattered to its interpretation. [Model and replay instructions](https://github.com/uncscode/particula/tree/main/studies/hyytiala-ice-burst)

The missing measurement is the concentration of incoming ice by size and height through the rise and fall. Combining concentration with wind normal to the face would give the incoming number flux in the same units as the fitted patch. Measuring breakup-pair flux and vertical air motion along the same paths would locate where the ratio of small ice to parents increased. An enhancement already present upwind that arrives at the predicted time and magnitude would favor advection. An increase along a tracked path through the refreezing layer would favor local multiplication. [What the existing radar measured](radar-and-wind.md) · [Main study](index.md)

# Low Sun changed which snow model fit the tower measurements

The same snow can appear brighter at an oblique viewing angle while the fraction of all sunlight reflected upward changes very little. The aircraft changed **where the observer looked from**. The towers stayed in place and recorded what happened as **the Sun moved**. That distinction explains why the aircraft can favor directional reflection even when an isotropic model predicts a tower measurement more accurately.

## The aircraft sampled angles the satellites could not resolve

On 6 April 2008 UTC, NASA’s Cloud Absorption Radiometer flew four low circles above snow and ice near Elson Lagoon. Averaging over viewing azimuth, the measured red increase at the most oblique angles varied by less than one percentage point between circles. The near-infrared increase was larger and the models missed more of it. All four circles belong to flight 2001, so the small spread describes repeatability within that flight.

| Wavelength | Measured increase at 55–65° | Measured increase at 65–75° | Modeled increase at 65–75° |
| --- | ---: | ---: | ---: |
| 677 nm | 13.1% | 19.8% | 21.9–22.4% |
| 873 nm | 15.5% | 23.4% | 28.3–28.9% |
| 1,032 nm | 27.0% | 39.3% | 25.4–26.0% |

For each [NASA ARCTAS CAR circle](https://doi.org/10.5067/SQSWDF366LDY), we divided the mean bidirectional reflectance factor in each viewing band by the mean at 0–10° from nadir. The bands include the lower edge and exclude the upper edge. All 360 azimuths and 0.5° view samples were present. A reflectance factor compares brightness in a specific direction with a diffuse white reference. It can exceed one even though the snow reflects less energy than it receives.

We examined 26 clear, snow or ice circles. The four closest in geometry had mean GPS altitude below 300 m and solar zenith within 3° of the March reference. Their altitudes were 201–211 m above sea level and their solar zeniths were 70–71°. In all 22 remaining circles the red increase at 65–75° was positive, ranging from 9.5% to 18.3%. The aircraft saw a different surface through a short atmospheric path. We evaluated the surface law directly at the channel centers and omitted that path and the instrument band response. The circles test the shape of the angular response without determining absolute local albedo.

We also looked for simultaneous satellite views over Barrow. Of 37 [MISR cloud classifications](https://doi.org/10.5067/Terra/MISR/MIL2TCCL_L2.003) in March and April 2013, none classified the nearest cell as known clear. Five overpasses matched aerosol study dates. Each of the nine cameras and four bands in the [MISR land product](https://doi.org/10.5067/TERRA/MISR/MIL2ASLS_L2.003-23) returned a missing surface reflectance on each date. On 28 March, the satellite flagged overcast at 22:30:35 UTC, over 11 minutes before the stable beam window began. This leaves the later cloud state open. None of six [VIIRS views](https://doi.org/10.5067/VIIRS/VNP09GA.002) that day passed green-band quality screening.

## Separating direct and diffuse sunlight reversed the Barrow ranking

The April test asked whether the March model could predict the change in reflected fraction as the Sun moved from 67–70° to 74–77° from vertical. We kept the March atmosphere and surface fixed. We scored the change between these bands, pairing readings on the same morning or afternoon. April measurements played no part in fitting the reflection law.

At Barrow the preferred model changed with the measurement of incoming light. In the left panel, compare the two horizontal strokes for each method. The global sensor favors angular reflection. Adding diffuse light to the horizontal component of the direct beam favors isotropic reflection. At ARM C1 the small mean advantage of angular reflection under the component sum can reverse if one date is left out.

![For the Barrow global sensor the angular mean error is smaller, but for the direct plus diffuse estimate the isotropic mean error is smaller. ARM C1 shows greater scatter.](../../../../website/results/titos-snow/figure-6-3.png)

*Each point is one local solar date. Horizontal strokes show the mean absolute error in the change in albedo for the 78° model and its control. The panels share weather on overlapping dates. The two angle limits give the same ranking at each tower.*

On 3 April even the direction of the observed change reversed. In `figures/towers.csv` from the [analysis archive](methods.md#data-and-replay), select `BAR`, the 78° limit and `2013-04-03`. With the global sensor, albedo was 0.0352 higher in the lower-Sun band. The angular prediction (+0.0116) missed by 0.0236 and the isotropic prediction (−0.0012) by 0.0364.

With the component sum (`sum`), the observed albedo fell by 0.0040. The angular prediction now missed by 0.0160 and the isotropic one by only 0.0028. To recover the five-day scores below, take the absolute error on each date before averaging so that overpredictions and underpredictions cannot cancel.

The component sum deserves particular attention. At low Sun, an unshaded sensor can respond differently from the ideal projection of the beam onto the horizontal surface. [Cox et al. (2021)](https://amt.copernicus.org/articles/14/1205/2021/) investigated that problem at Utqiaġvik. In our comparison, even the sign of the apparent effect of diffuse light on 28 March changed with the denominator. At matched solar angles on opposite sides of noon, the diffuse-dominated albedo minus beam-rich albedo changed from −0.0062 to +0.0365 on exactly the same minutes.

| Tower and incoming light | April dates | Mean observed change | Angular mean error | Isotropic mean error |
| --- | ---: | ---: | ---: | ---: |
| Barrow global | 5 | +0.0203 | 0.0105–0.0116 | 0.0215 |
| Barrow components | 5 | +0.0009 | 0.0114–0.0132 | 0.0046 |
| C1 global | 4 | +0.0634 | 0.0493–0.0511 | 0.0648 |
| C1 components | 4 | +0.0115 | 0.0151 | 0.0176 |

*Errors are absolute differences in albedo change, averaged by date. Ranges span the two angular limits. For each instrument choice we used the corresponding March brightness calibration. Keeping that calibration fixed at its global value preserved the number of wins. At the intermediate 70–73° band, both towers favored the angular case with global sensors and the isotropic case with components.*

## Instrument checks leave only a few comparable days

We divided the [March](https://doi.org/10.1594/PANGAEA.881395) and [April](https://doi.org/10.1594/PANGAEA.881397) Barrow records into ten-minute intervals. We selected March as the development period and 1–15 April for testing before examining the angle contrasts. We added the component check after seeing the global-sensor results. The five April dates were 2, 3, 4, 11 and 13 April in local solar time.

Each interval required at least eight qualifying minutes with incident shortwave flux of at least 100 W m⁻², physical fluxes, air temperature at or below −2 °C and a diffuse fraction of at most 0.40. The two estimates of incident light had to agree within the larger of 15 W m⁻² or 8% of the global reading. The direct beam’s coefficient of variation could not exceed 10%. Two intervals per band were required on each qualifying solar arc. Tightening the diffuse fraction to 0.30 left only one April arc.

We summed the observed fluxes within each band before taking the ratio. For the model we interpolated albedo at each mean solar angle and weighted each interval by its incident flux and accepted minute count. We gave morning and afternoon differences equal weight when both qualified. The same day can give different answers. On 4 April the Barrow global-sensor increase was 0.0003 in the morning and 0.0428 in the afternoon.

The [ARM C1 radiation measurements](https://psl.noaa.gov/arctic/observatories/nsa/netcdf/BBradiation/qcrad/) required zero quality flags for all four shortwave fluxes and at least eight coincident minutes. On applying the Barrow closure and diffuse tests independently to C1, no high-angle pair remained. [ARM E10](https://psl.noaa.gov/arctic/observatories/nsa/netcdf/sebs/) sampled half hours. Its apparent mean increase of 0.0762 on three dates did not survive requiring a dry detector and incident flux within 8% of C1. Its enclosing half hour cannot supply the ten-minute March brightness calibration.

[Return to the snow comparison](index.md) · [Data and replay instructions](methods.md)

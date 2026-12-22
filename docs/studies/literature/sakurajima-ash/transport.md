# The wind fields permit a fast descent without establishing delivery to the ground instrument

The same-event meteorological supplement contains three-dimensional WRF winds, a terrain grid and an ERA5 pressure-level subset for event A. We used them to challenge two assumptions behind the arrival counts: that the same stream passes through both instruments and that a large downdraft can supply a missing ground speed. At 14:52 JST, the simulated vertical wind in the aircraft column varied from **0.16 m/s downward at 585 m** above sea level to **0.12 m/s upward near 85 m**. At the disdrometer location the lowest-level estimate was 0.09 m/s upward. The nearest quarter-degree ERA5 column gave about 0.0002–0.015 m/s upward between its roughly 170 and 605 m levels at 05 and 06 UTC. Neither grid resolves a wind gust at the LPM aperture. [Archived weather and terrain, S8](https://static-content.springer.com/esm/art%3A10.1038%2Fs41598-026-45460-x/MediaObjects/41598_2026_45460_MOESM8_ESM.zip) · WRF profiles (`wind_profiles.csv`) · ERA5 profiles (`era5.csv`)

## Fast particles can reach terrain within five minutes and still miss the detector

We initialized three release times within the airborne tape, five seed sizes and three densities at the median observed UAS position. Horizontal motion follows WRF in both calculations. One control sets vertical air motion to zero and the other uses WRF's vertical velocity. Particles retain their core, add a 60 kg/m³ fine-ash shell from the repeated tape spectrum and re-evaluate drag. The following trajectories start at 14:52 at 584.3 m above sea level. Distances are horizontal separation from the campaign site at the model’s first terrain crossing. They should be read against a horizontal wind grid of about 0.5 km.

| Initial size and density | Vertical motion | Final diameter | Time to terrain | Landing distance from site |
|---|---|---:|---:|---:|
| 125 µm, 2700 kg/m³ | Still vertically | 126.16 µm | 540 s | 681 m |
| 125 µm, 2700 kg/m³ | WRF | 126.16 µm | 564 s | 725 m |
| 125 µm, 760 kg/m³ | Still vertically | 126.05 µm | 1511 s | 902 m |
| 125 µm, 760 kg/m³ | WRF | 128.00 µm at cutoff | Still aloft at 4400 s | — |
| 300 µm, 2700 kg/m³ | WRF | 301.19 µm | 204 s | 466 m |
| 500 µm, 2700 kg/m³ | WRF | 501.31 µm | 126 s | 412 m |

Only the 300 µm seed among the WRF cases shown reached terrain during the [14:55–14:56 ground tape exposure](ground-plate.md). For the 14:52 release, the tape was open from 180 to just under 240 seconds after launch. Adding 204 seconds puts the 300 µm seed at terrain near 14:55:24 JST. The faster 500 µm seed arrived about 54 seconds before the tape opened. The compact 125 µm seed arrived at 15:01:24.

The 300 µm seed still landed 466 m from the station, about one wind grid spacing. Its arrival time alone cannot link a deposit on that tape to the aircraft sample.

Three of 45 WRF releases, the lowest-density 125 µm seeds, stayed aloft to the time cutoff. Of the 42 that reached terrain, predicted landings spanned 412–933 m from the LPM. This calculation samples a point release at the median aircraft position and prescribes the measured ash spectrum even after horizontal separation. The actual fallout streak has an unknown width. The grid can support a transport-timescale comparison but cannot resolve interception by a centimetre-scale detector. The authors' backward calculations start at the ground site and cover a region aloft. Our forward point releases answer a different sampling question. The weak fine-ash growth survives this wind replay. Forward trajectories (`wind_tracks.csv`) · [Thivet et al., Fig. 7](https://doi.org/10.1038/s41598-026-45460-x)

The S8 WRF file stores destaggered vertical wind in m/s, earth-rotated horizontal velocities, and height above mean sea level. We interpreted its unlabelled serial times as MATLAB days in UTC; the 11 half-hour frames then bracket the observed local events. We interpolated time and horizontal coordinates on the supplied axes, then height between atmospheric levels. At heights below the first mass level we used that level’s wind. The DEM is the supplied terrain array. The initial UAS position was (31.558027° N, 130.677775° E) and the campaign site was (31.555204° N, 130.678855° E). At neighboring releases, differences between 1.398 and 0.699 s integration across matched cases were at most 1.61 m in horizontal distance, 0.42 s in duration and 0.018 µm in final diameter. Model and exposure uncertainty dominate. ERA5 omega is in Pa/s and was converted with −ω/(ρg), using pressure and temperature at the same level. S7 supplies a link to the LagTrack code. It does not contain the authors’ individual modeled paths. Meteorology replay (`meteorology.py`) · [Campaign ground data](https://doi.org/10.25519/VOLDORAD_SAKU_LPM23)

[Return to the Sakurajima study](index.md) · [Download the scripts and regenerate the tables](replay.md)

# What the Wuhan lidar can tell us about falling ice

In the [Wuhan study](index.md), a lidar recorded light from a changing population of ice crystals in one vertical beam. Could the movement of a peak in that signal tell us how much ice crossed the dry layer between two clouds? We first reconstructed the size and fate of the crystals modeled by [He et al. (2022), sections 2.3, 3.1 and 3.2, figures 5–10](https://doi.org/10.1029/2021JD036094). We then used Particula to test how the inferred mass of a compact sphere changes when the air moves and the sphere slows during a measurement.

## The lidar ratio reproduced the June descent but fell short in May

In [Yun He’s 532 nm lidar archive](https://doi.org/10.5281/zenodo.5595886), we tracked the peak in the ratio of two photon signals. In June it moved from range bin 257 to 252. At the paper’s spacing of 30 m per bin and one minute per profile, those five bins give 150 m of apparent descent, or 2.5 m/s. In May the peak moved only one of the three bins expected from the published speed. We therefore used the published 1.5 m/s for the May simulation.

| Local date and time (UTC+8) | Archived columns, zero-based | Published descent | Descent for averaging widths of 1, 3 and 5 bins |
|---|---|---:|---:|
| 1 June 2019, 21:25–21:26 | 1270–1329 | 150 m | 150, 150, 180 m |
| 28 May 2020, 00:08–00:09 | 0–52 | 90 m | 30, 30, 30 m |

Each daily file contains 2,048 range bins and 1,440 profiles. We assumed that each record began at local midnight based on the filenames and the timing of the features. The headers do not independently establish the time zone, clock drift or exposure centering. Both photon channels had finite values over bins 160–339 throughout the extracted windows. We compared 17 profiles per event, starting one minute before each interval above.

For each profile we subtracted each channel’s mean over bins 1500–1999, averaged each channel over the selected width and divided channel 2 by channel 1. We excluded clipped windows. To reduce interference from weak denominators and bright clouds, we required channel 1 to exceed 0.1 MHz and stay below 6 MHz and channel 2 to exceed 0.1 MHz. We searched for the largest eligible ratio in bins 201–263 in June and 225–252 in May. A constant height offset cancels from the displacement.

The ratios lack corrections for relative gain, polarization leakage and detector dead time. They cannot establish whether the paper’s depolarization threshold of 0.03 was met. The extracts, ratios and figures adapt He’s data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## The published speed laws assigned much more ice to the plate

At a given speed, the initial mass depends on the assumed shape. We used the article’s heights and speeds with a regional balloon profile and independently implemented the equations from [Proske et al. (2021)](https://acp.copernicus.org/articles/21/5195/2021/). We did not run the Wuhan authors’ software or digitize their curves.

With radius $r$ in metres, mass $m$ in kilograms and air density $\rho_a=p/(287.05T)$ in kg/m³, the terminal speed relative to air is $v=\alpha m^\beta(1.225/\rho_a)^\gamma$ in m/s. Pressure $p$ is in pascals and temperature $T$ in kelvin. We solved for the initial radius in still air.

| Shape | Mass law | $(\alpha,\beta,\gamma)$ | Capacitance $C$ |
|---|---|---|---|
| Sphere | $4\pi(920)r^3/3$ | $(375000,2/3,1)$ | $r$ |
| Hexagonal plate | $900(0.00917)(2r)^{2.475}$ | $(317,0.363,0.5)$ | $2r/\pi$ |

We express relative humidity over ice $H_i$ as a fraction. A crystal loses mass when $H_i<1$. Its rate of mass change depends on the capacitance $C$ in metres, the ventilation factor $f$ for airflow past the crystal and the combined resistance $F$ to vapor and heat transport.

$$
\frac{dm}{dt}=\frac{4\pi C f(H_i-1)}{F},
\qquad F=\frac{R_vT}{D e_i(T)}+
\frac{L}{KT}\left(\frac{L}{R_vT}-1\right).
$$

Here $e_i(T)$ is the saturation vapor pressure over ice in Pa and $R_v=461.5$ J/(kg K) is the gas constant for water vapor. The vapor diffusivity is $D=2.11\times10^{-5}(T/273.15)^{1.94}(101325/p)$ m²/s. We used the temperature-dependent latent heat $L$ and dynamic viscosity $\mu$ in [Proske’s archived implementation](https://doi.org/10.5281/zenodo.4558745), with thermal conductivity $K=0.024$ W/(m K). The exact implementation used in Wuhan remains uncertain.

The archived ventilation factor depends on the square root of the Reynolds number $\mathrm{Re}=2r\rho_a v/\mu$. For spheres we used $f=1+0.108(0.71^{1/3}\sqrt{\mathrm{Re}}/10)^2$. For plates, with $z=0.632^{1/3}\sqrt{\mathrm{Re}}/10$ and $\mathrm{Re}<120$, we used

$$
f=1-0.6042z+2.7982z^2-0.31933z^3-0.06247z^4.
$$

The reconstruction recovered all four starting radii within 1 µm. In June the plate began with about 104 times the mass of the sphere and crossed the 1,500 m gap. In May the modeled sphere gained 28% in mass across the 600 m gap, whereas the paper described slight shrinkage. Agreement on the initial size leaves the subsequent vapor exchange uncertain.

| Event, starting speed and shape | Published radius | Reconstructed radius | Outcome at 0.25 s steps |
|---|---:|---:|---|
| June, 2.5 m/s, sphere | 107.6 µm | 107.5 µm | Lost at 7,545 m |
| June, 2.5 m/s, plate | 605.2 µm | 604.8 µm | Reached 6,300 m in 657 s |
| May, 1.5 m/s, sphere | 85.1 µm | 85.05 µm | Reached 6,900 m in 353 s |
| May, 1.5 m/s, plate | 350.7 µm | 350.62 µm | Reached 6,900 m in 403 s |

## Matching launch speed in a downdraft gave a sphere too small to survive

We next replaced the spherical speed law with [Particula’s finite-Reynolds-number drag calculation](https://github.com/uncscode/particula/blob/49e00e0ee6d8fecc5d8866a5dc8a80fe08fd583c/particula/particles/properties/settling_velocity.py#L255). For compact ice we used density $\rho_i=917$ kg/m³, unit slip correction, $\mu=1.64\times10^{-5}$ Pa s, $L=2.834$ MJ/kg and $K=0.023$ W/(m K). The mass equation then gives

$$
\frac{d(r^2)}{dt}=\frac{2f(H_i-1)}{\rho_i F}.
$$

We take downward motion as positive. At release, we subtracted the vertical air speed $w$ from the apparent speed $s$ and solved for the radius giving $v=s-w$. The crystal descends at $v+w$, but only its air-relative speed $v$ enters ventilation.

In still air, 2.5 m/s implied a radius of 241.5 µm and a mass of 54.1 µg. With a 0.25 m/s downdraft, the same apparent speed required a smaller sphere that lost all its ice. Keeping the still-air mass instead let the sphere arrive in 878 s. All six cases below use the June balloon profile and the stronger ventilation formula.

| Constraint in the 0.25 m/s downdraft | Initial radius | First-minute descent | Outcome from 7,800 m |
|---|---:|---:|---|
| Keep still-air mass | 241.5 µm | 159.3 m | Arrived in 878 s |
| Keep 2.5 m/s launch speed | 219.2 µm | 144.1 m | Lost at 6,699 m |
| Fit displacement over 60 s | 227.9 µm | 150 m | Arrived in 1,221 s |
| Fit two exposure means | 228.3 µm | 150 m between means | Arrived in 1,199 s |
| Require arrival in 14 minutes | 244.5 µm | 161.3 m | Retained 15.2% of initial mass |
| Require arrival in 12 minutes | 258.6 µm | 170.7 m | Retained 23.6% of initial mass |

The sphere slowed as it lost ice. Fitting the 150 m descent over a full minute gave a larger starting radius and a crossing time of 1,221 s. To test temporal averaging, we also fitted the difference between two mean heights. We used uniform 60 s exposures centered at release and one minute later, assuming constant speed in the 30 s before release. This gave a crossing time of 1,199 s. Neither calculation simulates variations in brightness.

The paper gives clock times of 21:25–21:39 and describes about 12 minutes in transit. In the last two rows we solved for the starting mass needed to meet each time. Both fitted first-minute drops differ from 150 m by less than the 30 m bin spacing. That spacing describes sampling resolution. We have no statistical confidence interval for either drop.

### Weaker ventilation shortened the crossing by eight minutes

The preceding table uses a [sphere ventilation approximation](https://rams.atmos.colostate.edu/cotton/archives/bluebooks/Flatau-ATS451.pdf#page=37), $f=\max(1,0.78+0.308X)$, where $X=[\mu/(\rho_aD)]^{1/3}\sqrt{\mathrm{Re}}$. It enhances vapor exchange more than the archived factor over most of the fall. We changed only the ventilation law and refitted the first 150 m. With the weaker archived factor, the sphere retained more ice and reached the lower cloud sooner. No local measurement selects either formula.

| June balloon profile, 0.25 m/s downdraft | Initial radius | Crossing time | Mass retained |
|---|---:|---:|---:|
| Stronger exchange | 227.9 µm | 1,221 s | 3.9% |
| Archived sphere factor | 223.4 µm | 718 s | 46.1% |

Replacing the stronger formula below $X=1.4$ with $1+0.108X^2$ barely changed the fall distance. At a fixed 2.5 m/s launch in the same downdraft the sphere still disappeared, after 1,099 m instead of 1,101 m.

In still air with stronger ventilation, a sphere starting at the slower edge of the June signal (1.5 m/s) fell only 256 m. At that speed the sphere crossed from 7,500 to 6,900 m in the moister May profile in 381 s.

## Humidity changed the crossing time more than the grid wind

The June balloon recorded a minimum relative humidity over ice of 31%. In nine nearby ERA5 weather profiles the minima ranged from 81% to 86%. To isolate humidity from vertical air motion, we replaced one field at a time in the balloon profile with the nearest ERA5 value at each height. We held the apparent launch speed at 2.5 m/s, recalculated the radius and used stronger ventilation throughout.

| June atmosphere | Time to 6,300 m | Mass retained |
|---|---:|---:|
| Balloon, still air | 1,595 s | 3.5% |
| Replace only vertical air speed | 1,491 s | 4.1% |
| Replace only relative humidity over ice | 678 s | 56.2% |
| Replace the entire profile, nine ERA5 cells | 659–681 s | 57–61% |

The [NOAA balloon station CHM00057494](https://www.ncei.noaa.gov/pub/data/igra/data/data-por/CHM00057494-data.txt.zip) at 30.60° N, 114.05° E lies about 35 km from the lidar near 30.5° N, 114.4° E. The 11:15 UTC launches on 1 June 2019 and 27 May 2020 preceded the peaks by 130 and 293 minutes. The May sounding gave horizontal speeds near 28 m/s, compared with 14–17 m/s in the paper. Neither sounding establishes conditions along the actual path.

We screened missing values and nonpositive pressures, retained populated temperature and height fields including those flagged B, and filled missing heights by interpolation in log pressure. We interpolated temperature, dewpoint depression, log pressure and horizontal wind components by height. For air temperature $T$ and dewpoint $T_d$ in kelvin, the Magnus formulas give $H_i=e_w(T_d)/e_i(T)$. Here $e_w$ and $e_i$ are saturation vapor pressures over water and ice in Pa.

$$
e_w(T_d)=611.2\exp\left(\frac{17.62(T_d-273.15)}{T_d-30.03}\right),
$$

$$
e_i(T)=611.2\exp\left(\frac{22.46(T-273.15)}{T-0.60}\right).
$$

We sampled [ERA5 pressure levels](https://doi.org/10.24381/cds.bd0915c6) through the [ARCO mirror](https://github.com/google-research/arco-era5) at 0.25° spacing from 30.25 to 30.75° N and 114 to 114.5° E. Each column spans 350–550 hPa in 50 hPa steps. At each hour we interpolated log pressure, temperature, specific humidity $q$, pressure velocity $\omega$ and horizontal winds by geopotential height. We calculated $H_i=pq/[(0.622+0.378q)e_i(T)]$ and downward air speed $w=\omega(287.05)T/(pg)$ with $g=9.80665$ m/s². We blended the hourly profiles to 13:25 UTC in June and 16:08 UTC on 27 May and held them fixed during each fall.

Contains modified Copernicus Climate Change Service information (2019–2020), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Neither the European Commission nor ECMWF is responsible for any use of this information.

### Moving the dry layer changed whether the sphere survived

The position of the dry air mattered even at fixed mean humidity. In the still-air launch calculation, reversing the vertical order of the balloon humidity values caused complete loss 80 m above the lower cloud. Uniform humidity at the same mean gave loss 54 m above it.

In a separate test, we moved the whole profile closer to saturation by multiplying each signed departure $H_i-1$ by 0.692. The sphere arrived in 840 s.

An 80 m shift in the heights we sampled could also reverse survival. With a 0.25 m/s downdraft and stronger ventilation, we fitted either the observed first minute or the 14-minute crossing.

| Profile sampled at each modeled height | Fit a 150 m first minute | First minute needed for 14 min |
|---|---:|---:|
| 80 m lower | Arrived in 989 s | 157.2 m |
| Nominal height | Arrived in 1,221 s | 161.3 m |
| 80 m higher | Lost after 1,173 m | 165.0 m |

Resampling the balloon at 50 hPa intervals preserved the 31% minimum at 400 hPa. Coarser pressure spacing alone did not explain the difference from ERA5. The height offsets show how sensitive the result is. The actual height error remains unknown.

## Only the longer transit matched both intermediate peaks with two wind layers

We tested whether one sphere could follow the June peaks as it gained or lost ice. Each case used a fixed atmosphere without collisions, replenishment or feedback from the crystal. Above and below 7,100 m, we independently varied the multiplier on $H_i-1$ and the vertical wind. We blended the layers linearly across 100 m.

In the upper layer the multipliers were 0.4, 0.55, 0.7, 0.85, 1 and 1.15. In the lower layer they were 0.4, 0.7, 1 and 1.3. Each wind ranged from −0.5 to +0.5 m/s in 0.125 m/s steps. With both ventilation laws this gives 3,888 cases. Five iterations adjusted the launch speed to fit 150 m in the first minute within 0.02 m.

More cases met the shorter arrival target, but none of those cases matched both intermediate positions even within 120 m. We allowed one minute on either side of each target. At minutes 6 and 10 the peaks in the unsmoothed ratio lay 690 and 1,050 m below the starting peak, respectively.

| Timing and position checks | Cases out of 3,888 | Ice per arriving sphere |
|---|---:|---:|
| 12 ± 1 minutes | 1,211 | 8.1–71.7 µg |
| Also minutes 6 and 10 within 120 m | 0 | — |
| 14 ± 1 minutes | 629 | 4.4–38.6 µg |
| Also minutes 6 and 10 within 60 m | 28 | 4.7–30.6 µg |

The 28 paths matching both intermediate positions within 60 m traveled 23–24 km east in the regional wind. A fixed beam could therefore sample different parts of the band from one minute to the next.

### At 120 m tolerance, changing one peak raised the count from 19 to 360

At minutes 11–13 a weaker signal lay below the strongest peak. We chose the lower features after inspecting the returns. For these late profiles we included bin 200, kept the clipping and channel 1 limits, and dropped the channel 2 cutoff. The strongest peak jumped down 480 m between minutes 13 and 14.

Our two ways of selecting the lower feature agreed at minutes 11 and 12, with apparent descents of 1,230 and 1,320 m. At minute 13 the largest ratio in bins 200–217 lay 240 m above a separate local peak. We checked all 3,888 two-layer cases for arrival in 14 ± 1 minutes and agreement at minutes 6, 10, 11, 12 and 13. Neither choice yielded a match within 60 m at all five positions. At 120 m the lower target admitted many more matches.

| Lower feature at minute 13 | Descent | Within 60 m | Within 120 m |
|---|---:|---:|---:|
| Largest ratio in bins 200–217 | 1,230 m | 0 | 19 |
| Local peak at bin 208 | 1,470 m | 0 | 360 |

The local peak at bin 208 reached 44% of that minute’s maximum. In a separate test we accepted any local peak with prominence at least 8% of the maximum and varied the minimum peak height. We fitted 120 m in the first minute, one bin less than observed. At a minimum height of 40% of the maximum, 62 cases passed all five checks within 60 m. Raising the threshold to 50% removed all 62.

## With three wind layers, 188 paths matched five positions within 60 m

We returned to the observed first-minute descent of 150 m and added a third wind layer to each of the 3,888 cases. The final transition spanned 100 m centered at one of three depths below release. Nine final wind speeds from −0.5 to +0.5 m/s at each depth gave 104,976 combinations. We retained the 14 ± 1 minute target and chose the local peak 1,470 m below the starting peak for minute 13.

The two paths in the [Wuhan study](index.md) delivered the least and most ice among those 188 matches. Neither followed the full sequence. We checked every minute from 2 through 13, using the largest ratio through minute 10 and the three selected lower peaks thereafter. For each path we took the largest absolute position error across these minutes. The last column gives the smallest such error among matches at each depth.

| Depth of final wind change | Five checks within 60 m | Ice per arriving sphere | Best full-sequence error |
|---|---:|---:|---:|
| 900 m | 58 | 8.84–24.16 µg | 126.5 m |
| 1,050 m | 94 | 10.54–26.98 µg | 131.3 m |
| 1,200 m | 36 | 14.50–30.57 µg | 146.8 m |

The paths delivering the least and most ice pass at minute 6 and miss by more than 150 m at minute 8. Take modeled descent minus the descent of the strongest peak. A positive error places the sphere below the peak.

At minute 6 the peak had descended 690 m. The 8.84 and 30.57 µg paths were 23.0 and 42.5 m below it, both within two lidar bins. At minute 8 the peak had descended only 750 m. The same paths were now 152.1 m and 171.8 m below it. Minute 8 enters the full sequence but falls between the selected checks at minutes 6 and 10. The [figure tables](data.md#match-a-modeled-minute-to-a-lidar-peak) let you repeat this comparison.

None of the 188 cases matched the full sequence within 60 m. Allowing final downdrafts up to 1.5 m/s reduced the smallest maximum error to 118.8 m. With this wider wind range and a 120 m tolerance, 18 cases matched every position. These counts depend on the chosen grid, peaks and tolerances. They do not estimate the probability of a path.

### The lidar ratio was higher above both example paths

For both example paths, the median ratio was higher 120 m above the modeled sphere than at its predicted height. We divided each eligible ratio by that minute’s maximum and sampled the nearest bin and bins four steps above and below it. The medians over minutes 2–13 test alignment only. The relative signal cannot determine ice mass or number flux.

| Ice at arrival | At predicted height | 120 m above | 120 m below |
|---|---:|---:|---:|
| 8.84 µg | 0.63 | 0.82 | 0.25 |
| 30.57 µg | 0.62 | 0.82 | 0.22 |

## Numerical refinement left the main timing discrepancy intact

The reference solver advanced mass in time using the starting speed for each step. It shortened the last step at arrival or ice loss and checked that ice plus net vapor released equaled the initial mass within a relative tolerance of $10^{-10}$.

Our Warp solver ran on an NVIDIA GeForce RTX 5060. It advanced squared radius in steps of height using single precision and atmospheric fields at each step’s midpoint. It interpolated 23,001 Particula speeds tabulated at radii of 1–451 µm and air densities of 0.44–0.69 kg/m³. We distinguished arrival, ice loss, stopped descent and a one-hour cutoff.

For an independent check we integrated in time with an adaptive double-precision solver, solving the unit-slip drag balance independently of the lookup table. For terminal Reynolds numbers from 0.2 to 1 we inverted the power law that joins the Stokes and Schiller–Naumann drag factors. We used a bracketed root above this interval. This solver treated a remaining radius of 0.1 µm as loss. The numerical differences below are small compared with the one-minute sampling interval and the range of outcomes across atmospheres.

| Check | Result |
|---|---|
| Reference time step from 10 to 0.25 s | June sphere loss moved from 7,539 to 7,545 m. Plate arrival shifted from 656.9 to 657.4 s. |
| Stronger ventilation, 2.5 m/s launch, wind increments of 0.001 m/s | Largest downdraft allowing arrival fell from 0.076 m/s at 1 m steps to 0.075 m/s at both 0.25 and 0.0625 m. |
| Two-layer positions at minutes 6 and 10 within 60 m | 28 cases at both 0.25 and 0.0625 m steps. Independent arrival times differed by less than 0.048 s and masses by less than 0.0012 µg. |
| Three wind layers, five positions within 60 m | 189 cases at 1 m steps and 188 at 0.25 m. At the two mass extremes, independent times differed by less than 0.08 s and masses by less than 0.003 µg. |
| Same Warp calculation on CPU and CUDA at 1 m steps | All 1,170 arrival classifications agreed. Shared arrivals differed by at most 0.00037 s. |

After the [drag correction](https://github.com/uncscode/particula/pull/2497), the finest grid placed the arrival boundary two wind increments lower. The independent time integration also gave arrival at 0.075 m/s and loss at 0.076 m/s. The boundary depends on the assumed profile and ventilation. The six-minute timing gap for the measured first-minute descent remains.

The [data and calculations](data.md) include the inputs and numerical results. Resolving which feature crossed the layer would require an independent view and air-motion measurements along the path. Related [Xi’an Doppler measurements](https://doi.org/10.5194/acp-24-5783-2024) and [Eriswil observations](https://doi.org/10.5194/acp-25-17363-2025) describe different clouds.

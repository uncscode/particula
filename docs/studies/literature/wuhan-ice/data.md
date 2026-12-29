# Reproduce the Wuhan ice study

In the [Wuhan study](index.md), the lidar peak moved down 150 m in one minute. A sphere fitted to cross the cloud gap in 14 minutes fell 161 m in the same interval. [Check the two distances](descent.py) on a CPU or use the files below to inspect the later peaks and repeat the analysis. The [methods](methods.md) explain how we selected the peaks and tested the assumptions.

## Redraw the figures without a simulation

The [figure tables (ZIP)](../../../../website/public/study-data/wuhan-ice/figure-data.zip) contain the plotted values and numerical checks. From the root of a Particula checkout with the `data` extra installed, run the [plotting script](../../../../studies/wuhan-ice/replot.py). It reads the archive in the checkout and writes two lossless WebP figures and the [cloud illustration](../../../../studies/wuhan-ice/toc.py) to `docs/images/wuhan-ice/`. The script needs no network connection or GPU.

```bash
python studies/wuhan-ice/replot.py
```

| Figure or check | Tables in the figure archive | How to read the values |
|---|---|---|
| Cloud illustration | `lidar.csv`, `timing.csv` | Use the unsmoothed June ratio and the 840 s fit. The clock starts at 21:25 local time. Each range bin spans 30 m. |
| Humidity and trajectories | `profiles.csv`, `paths.csv`, `timing.csv` | Multiply the ice saturation ratio by 100 for percent. Subtract the descent in metres from 7,800 m. Append each endpoint from the timing table. |
| Lidar and modeled paths | `signal.csv`, `peaks.csv`, `track.csv`, `lidar.csv` | Signal minutes 25–39 mean 21:25–21:39 local time. Missing bins failed the display criteria. Divide each column by its maximum. Track minutes count from release. Mass is in µg per sphere. |
| Reference and sensitivity | `reference.csv`, `controls.csv`, `cuts*.csv`, `vertical.csv` | Radii are in µm, speeds in m/s, elapsed times in seconds and heights in metres. The controls use 0.0625 m steps. The cuts retain rows near the wind and humidity thresholds at three step sizes. |
| Two wind layers | `screen.csv`, `independent.csv`, `ridges.csv`, `late.csv`, `peak_choice.csv`, `support.csv` | Compare the 12- and 14-minute windows, change the last peak or require a minimum fraction of the strongest ratio. Time and delivered mass differences are in seconds and µg. |
| Third wind layer | `challenge.csv`, `challenge_check.csv` | Group by vertical step, tolerance in metres and upper wind bound in m/s. Sum counts across the three transition depths. Position errors are modeled minus selected descent in metres. |

Rows follow the simulation or acquisition sequence within each series. In `timing.csv`, `down` is the added downward air speed in m/s. Ventilation is stronger for `mode` 0 and weaker for `mode` 1.

Read `goal` as the constraint on each simulation. `launch` fixes the initial speed, `y60` fixes the first-minute descent and `avg60` fixes the difference between two mean heights. A number specifies the crossing time in seconds. The 720 and 840 s targets come from the duration and clock times in [He et al. (2022), figures 6–10](https://doi.org/10.1029/2021JD036094). We did not digitize any curves.

In the controls and wind sweeps, `state` is 0 for arrival, 1 for ice loss, 2 for stopped descent, 3 for the one-hour cutoff and 4 for leaving the drag table. With the corrected drag law the fixed-mass June control at 1.5 m/s in a 0.25 m/s updraft stopped descending with ice remaining. The calculation ends there, so it cannot establish whether the crystal later disappears.

### Match a modeled minute to a lidar peak

The modeled paths and the lidar profiles use different clocks in the [figure tables](../../../../website/public/study-data/wuhan-ice/figure-data.zip). Add 25 to the elapsed minute in `track.csv` to find the minute past 21:00 in the June observations. Use `width` = 1 for the unsmoothed signal.

1. For elapsed minute 13, look up 21:38 local time. In `lidar.csv`, select `date` = 20190601, `feature` = `ratio` and `minute` = 38. The strongest peak is at gate 221, down (257 − 221) × 30 = 1,080 m from release.
2. For the [five-position test](methods.md#with-three-wind-layers-188-paths-matched-five-positions-within-60-m), use the lower peak at gate 208 in `peaks.csv` for that same clock minute. Its descent is 1,470 m.
3. In `track.csv`, select `minute` = 13 and `offset` = 0. Of the three rows, take the smallest and largest `mass` values. Subtract each modeled descent from 1,470 m before rounding. The 8.84 and 30.57 µg paths descended 1,410.3 and 1,421.2 m. They lie 59.7 m and 48.8 m above the lower peak. Both pass the 60 m test there. Against gate 221 each would miss by more than 300 m.

## Inspect the source observations and weather

The [source extracts (ZIP)](../../../../website/public/study-data/wuhan-ice/source-data.zip) supply the inputs for the full calculation. To trace those inputs to the original records, use the selections below.

- [Yun He’s lidar files](https://doi.org/10.5281/zenodo.5595886) are adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). In each HDF5 file use `CH1/DataOriginal` and `CH2/DataOriginal`. Retain rows 160–339 of `Data_PC` (MHz) and `Clip`. Average rows 1500–1999 of each photon channel for the background in each column. All indices are zero-based and inclusive. Each date folder holds the two channel arrays, two clip masks and two background vectors in NumPy format.
- For [NOAA IGRA station CHM00057494](https://www.ncei.noaa.gov/pub/data/igra/data/data-por/CHM00057494-data.txt.zip), retain the two 12 UTC records on 1 June 2019 and 27 May 2020, including their headers and quality flags, in `igra.txt`.
- [ERA5 pressure levels](https://doi.org/10.24381/cds.bd0915c6) in `era.csv` include the [ARCO](https://github.com/google-research/arco-era5) source URL for each value. Use 13 and 14 UTC on 1 June 2019 and 16 and 17 UTC on 27 May 2020. Select 30.25–30.75° N and 114–114.5° E at 0.25° spacing and 350–550 hPa at 50 hPa spacing. The six fields are temperature, specific humidity, geopotential, pressure velocity and the two horizontal winds in SI units. Contains modified Copernicus Climate Change Service information (2019–2020), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Neither the European Commission nor ECMWF is responsible for any use of this information.

| Lidar original | Columns | Source MD5 |
|---|---|---|
| [20190601.H5](https://zenodo.org/records/5595886/files/20190601.H5) | 1270–1329 | `ffbd627e164e2acafd797a30e7582665` |
| [20200528.H5](https://zenodo.org/records/5595886/files/20200528.H5) | 0–52 | `d5fde227707e8bae58809ea759840d85` |

Check the two study archives against these SHA-256 digests.

```text
e1f83cc598933952c60b6a8f765d3f7591e04d371182ba632aa742c0b4174391  figure-data.zip
707a73ba30b5db086a3e10b00cf5b0c77731d1ba87b33d5c861a761aa706bf16  source-data.zip
```

## Rerun the physics on CUDA

Start at the root of a checkout with Particula and its `data` and `gpu` extras installed in the active environment. The [replay script](../../../../studies/wuhan-ice/replay.py) reads the source archive directly and writes tables and logs to your working directory. Run it in a new directory, then use the [exporter](../../../../studies/wuhan-ice/export.py) to create a fresh figure archive there.

```bash
root="$PWD"
mkdir wuhan-run
cd wuhan-run
python "$root/studies/wuhan-ice/replay.py"
python "$root/studies/wuhan-ice/export.py"
```

We used [Particula 0.5.0](https://github.com/uncscode/particula/tree/49e00e0ee6d8fecc5d8866a5dc8a80fe08fd583c), Python 3.12.12, NumPy 2.3.4, SciPy 1.16.2, Polars 1.36.1, Matplotlib 3.10.7 and Warp 1.11.1. Allow about 40 seconds on an NVIDIA GeForce RTX 5060 at `cuda:0`.

The CPU reference has 86 rows. The [study kernel](../../../../studies/wuhan-ice/study.py) interpolates 23,001 Particula settling speeds and integrates 534,108 trajectories including pilots, fitting iterations and refinements. Each run uses the same grid of conditions.

To repeat the [CPU and CUDA comparison](../../../../studies/wuhan-ice/parity.py), run `python "$root/studies/wuhan-ice/parity.py"` from the same output directory after the replay. This separate check compares the arrival flags and transit times for 1,170 cases at a 1 m step.

In `lidar.csv`, check for June peak bins 257 and 252 at 21:25 and 21:26 local time. With the balloon profile, stronger ventilation and a 0.25 m/s downdraft, the 840 s fit should give 161.34 m of first-minute descent. Fitting the observed 150 m instead should give a crossing time of 1,221 s.

In `challenge.csv`, select `step` 0.25 m, `tol` 60 m and `bound` 0.5 m/s. At depths of 900, 1,050 and 1,200 m, the counts in `n` should be 58, 94 and 36. The count in `full` should be zero at every depth.

In the full output, states 0–4 mean arrival, complete loss, stopped descent, a one-hour cutoff and departure from the drag table, respectively. A position of −1 means the particle never reached that sampling time.

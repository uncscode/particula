# How much ice reached the lower cloud over Wuhan?

![A modeled ice sphere crosses from 7.8 to 6.3 km in 14 minutes in a 0.25 m/s downdraft. In the first minute it falls 161 m while the lidar peak moves down 150 m.](../../../images/wuhan-ice/toc.svg)

On 1 June 2019 a lidar in Wuhan recorded a band of ice descending through dry air between clouds. [He and colleagues](https://doi.org/10.1029/2021JD036094) calculated that a flat ice plate could survive the crossing while a small sphere would disappear. We used Particula to ask how much ice could have reached the lower cloud. The peak in the lidar signal moved down 150 m in the first minute. A compact sphere fitted to that descent took just over 20 minutes to cross. That simulation used a regional balloon profile, a 0.25 m/s downdraft and strong vapor exchange. The paper’s clock times span 14 minutes, though the authors describe about 12. To cross in 14 minutes under our assumptions, the sphere needed to fall 161 m in the first minute. Later, several peaks appeared at different heights. With vertical winds up to 0.5 m/s in either direction, paths that matched five selected positions and arrived within a minute of the 14-minute target delivered 8.8 to 30.6 µg per sphere. None matched every minute within 60 m. The lidar alone cannot tell us how much ice arrived.

## He and colleagues found that a plate could cross the dry gap

Ice falling from a high cloud can supply crystals to a lower liquid cloud. How much ice reaches it depends on how quickly the crystals turn to vapor. [He et al. (2022), Figs. 6–10](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2021JD036094) studied 19 events. In the June event they inferred a downward speed of 2.5 m/s by tracking a peak in the polarization signal from the returning laser light. They used that speed to estimate crystal size in still air and identified air motion as a possible source of error.

At the same speed, the authors’ equations gave a hexagonal plate about 104 times as much ice as a sphere. We reconstructed the fall from 7.8 km to the lower cloud top at 6.3 km using a regional balloon profile. We implemented the equations independently, including the airflow correction in [Proske et al.’s archived code](https://doi.org/10.5281/zenodo.4558745). We reproduced both initial radii to within 1 µm and both survival outcomes.

| Shape at 2.5 m/s | Published radius | Reconstructed radius | Initial mass per crystal | Reconstructed outcome |
|---|---:|---:|---:|---|
| Sphere | 107.6 µm | 107.5 µm | 4.79 µg | Gone at 7.54 km |
| Hexagonal plate | 605.2 µm | 604.8 µm | 497 µg | Reached 6.3 km in 657 s |

*The [reconstruction](data.md) used 10-second time steps. The starting masses and outcomes are model estimates.*

## Fitting the first minute put a sphere six minutes behind the 14-minute target

Particula’s drag calculation gave a larger sphere than the original speed law. At 2.5 m/s in still air, the inferred starting radius was 241 µm and the mass was 54 µg. If descending air supplied 0.25 m/s of that speed, a smaller sphere could start just as fast. But as it lost ice, it slowed. Matching the full 150 m of descent over one minute required a larger starting sphere than matching 2.5 m/s at release.

The smaller sphere disappeared. The larger one reached the cloud with 3.9% of its ice. The last two rows show how far a sphere had to fall in the first minute to meet each arrival time. All four simulations use the stronger of two formulas for ventilation, the increase in vapor exchange as air flows past the sphere.

| Balloon profile and 0.25 m/s downdraft | Starting radius | First-minute descent | Result |
|---|---:|---:|---|
| Launch at 2.5 m/s | 219 µm | 144 m | Gone 398 m above cloud |
| Match the observed drop | 228 µm | 150 m | Arrived in 20 min 21 s with 3.9% of initial mass |
| Require 14 minutes | 245 µm | 161 m | Arrived with 15.2% |
| Require 12 minutes | 259 µm | 171 m | Arrived with 23.6% |

*The percentages refer to each sphere’s initial mass. In the last two [timing calculations](data.md), we chose the starting size to meet the arrival time.*

The sphere fitted to 14 minutes fell just 11 m farther in the first minute than the one fitted to the observed drop. Their speeds over the rest of the fall explain the six-minute gap in arrival times. If the peak kept moving at 2.5 m/s, it would cover the 1,500 m gap in ten minutes. The sphere fitted to the observed drop took another 1,161 s to cover the remaining 1,350 m, averaging 1.16 m/s. The sphere fitted to 14 minutes covered its remaining 1,339 m in 780 s, averaging 1.72 m/s. The larger sphere retained more ice and sustained a faster descent. Both averages include the same downdraft.

At the slower edge of the June signal, a compact sphere launched at 1.5 m/s in still air disappeared after falling just 256 m. In the moister air of 28 May 2020, the same starting speed let a sphere cross a shorter, 600 m gap in 381 s. We used the published May speed because our analysis of the lidar signal did not recover it.

## Weaker vapor exchange cut the crossing time from 20 to 12 minutes

We kept the first-minute descent at 150 m and changed how quickly the ice turned to vapor. With the balloon profile and a 0.25 m/s downdraft, weaker ventilation shortened the crossing from 20 to 12 minutes. For the last curve, we kept stronger ventilation and used the nearest ERA5 weather profile, including its vertical wind. In that moister air the crossing took 11 minutes.

![Relative humidity over ice fell to 31% in the balloon profile and stayed above 80% in all nine ERA5 profiles. Three simulated spheres reached the lower cloud in 11 to 20 minutes. One disappeared above it.](../../../images/wuhan-ice/crossing.webp)

*A. The [NOAA balloon](https://www.ncei.noaa.gov/pub/data/igra/data/data-por/CHM00057494-data.txt.zip) sampled drier air above 7.3 km than the nine [ERA5](https://doi.org/10.24381/cds.bd0915c6) grid cells. B. The first three [simulated paths](data.md) use the balloon profile and a 0.25 m/s downdraft. The fourth uses ERA5 and stronger ventilation. The cross marks complete ice loss. Triangles mark the paper’s 12- and 14-minute crossing times.*

ERA5 changes humidity, temperature and wind together. To isolate humidity, we returned to a 2.5 m/s launch in still air. Replacing only the balloon humidity with ERA5 humidity shortened that crossing from 1,595 to 678 s.

The balloon launched about 35 km away, over two hours before the June peak. Sampling its profile 80 m lower or higher at each step changed the first-minute drop needed for a 14-minute crossing from 161 m to 157 or 165 m, respectively. With the higher samples, the sphere fitted to 150 m disappeared before arrival. The original 11 m difference is smaller than the lidar’s 30 m bin spacing, but the spacing alone gives no statistical confidence interval.

## Two nearly identical paths delivered 8.8 and 30.6 µg per sphere

The [archived Wuhan lidar channels](https://doi.org/10.5281/zenodo.5595886) show why it is hard to follow a single crystal. We tracked the peak in the ratio of the two signals. It moved down five bins in the first minute. Later, a weaker peak descended while the strongest lingered higher. From 21:38 to 21:39 the strongest peak jumped down 480 m. A crystal following that peak would have had to average 8 m/s for that minute.

To see how much ice could follow the lower feature, we varied humidity and allowed three layers of vertical wind, each up to 0.5 m/s in either direction. We fitted the first 150 m and required arrival in 14 ± 1 minutes. We then checked the positions against the strongest peak at minutes 6 and 10 and the lower peaks at minutes 11–13. Of 104,976 simulations, 188 came within 60 m of all five positions and met the timing requirement.

Choosing a different peak at minute 13 changed the count in a separate test with two wind layers. At a tolerance of 120 m, moving the last target 240 m lower raised the number of matches from 19 to 360 out of 3,888. Neither choice gave a match within 60 m in that test.

The figure shows the two extremes among the 188 matches with three wind layers. The paths nearly overlap, yet one delivered 8.8 µg per sphere and the other 30.6 µg. We checked each minute from 2 to 13, using the strongest peak through minute 10 and the lower peaks thereafter. Even the best of the 188 missed at least one position by 126.5 m.

![The strongest ratio lingers above a second descending feature. Two modeled paths follow parts of the lower feature but miss earlier peaks.](../../../images/wuhan-ice/returns.webp)

*Circles mark the strongest ratios and squares the lower peaks we selected after inspecting the record. The lines show [simulated positions through minute 13](data.md). The dotted line marks the 1,500 m drop. Color shows the background-corrected ratio relative to each minute’s maximum among eligible bins. White space marks excluded bins. The ratio lacks the calibration needed to recover absolute depolarization.*

## A second view could test whether the lidar followed the same band

The same apparent descent can imply complete ice loss, late arrival or delivery within the reported time. In the two-layer test, 28 simulated paths matched minutes 6 and 10 within 60 m and arrived in 14 ± 1 minutes. In the simulation, the regional wind carried those spheres 23–24 km east. A fixed beam could sample successive parts of the band. Its changing peak alone cannot tell us how much ice each crystal carried or how many crystals arrived.

A follow-up could pair an upwind view with a vertically pointing Doppler radar and an independent wind profiler. [Di and Yuan (2024)](https://acp.copernicus.org/articles/24/5783/2024/) separated air and particle motion in a different cloud system. In Wuhan, first check whether the same descending feature persists in both views after allowing for horizontal transport. A changing band would undermine the use of a single transit time.

If the band persists, use the measured air speed and a concurrent balloon humidity profile along the path to predict its later descent without fitting the arrival. A band crossing faster than the modeled spheres would challenge the model and motivate direct measurements of crystal mass and projected area.

## Explore the calculation

[Check the first minute of descent](descent.py) with the saved measurements and model results. The [methods](methods.md) explain the peak choices and sensitivity tests. [Download the data and reproduce the figures](data.md) or rerun the full calculation.

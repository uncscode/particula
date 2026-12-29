# Reproduce the Graciosa TFA comparison

Use the [outlet spray calculation](budget.py) to check how much trifluoroacetic acid (TFA) the seawater would need to explain the archived gas mean. At the estimated salt loading, complete release from unenriched outlet spray alone requires 37.1 mg/L. The [Graciosa study](index.md) also tests how much acid returning drops could supply.

## Redraw the figures and check the mass balance on a CPU

Keep [source-data.zip](../../../../website/public/study-data/graciosa-tfa/source-data.zip) and [figure-data.zip](../../../../website/public/study-data/graciosa-tfa/figure-data.zip) compressed. From the root of a Particula checkout containing the [study scripts](https://github.com/uncscode/particula/tree/main/studies/graciosa-tfa), run these commands.

```bash
python -m pip install -e '.[data]'
python studies/graciosa-tfa/replot.py
python docs/studies/literature/graciosa-tfa/budget.py
python studies/graciosa-tfa/checks.py
```

`replot.py` redraws both plots and the gallery image in `docs/images/graciosa-tfa/` without fitting a model or running flights. For a standalone redraw, put both ZIPs and `replot.py` in one directory and run `python replot.py` there. Look in `figures/` for the results.

`budget.py` converts the mean of 202.01 parts per trillion (ppt) by mole to 5.649 ng/min of gaseous TFA. The outlet salt flux represents 0.1522 µL/min of original seawater. The full example download also runs as `python example.py` alongside `source-data.zip`.

`checks.py` repeats the loading sensitivity, burst fits, bath depletion and label tests. It uses random seeds 281226 for resampling days, 107 for reversible uptake, 410 for detector lag and 178 for the calibration port.

## No complete ambient record coincides with any of the seven tank bursts

[Aggarwal et al. (2026)](https://doi.org/10.5194/acp-26-18325-2026) describe eight tank trials. Their [Bolin Centre archive, version 1](https://doi.org/10.17043/aggarwal-2026-pfas-1) contains seven between June 17 and July 12, 2022. July 2 is absent. Neither the jet start time nor a TFA measurement of the tank water accompanies these records.

Three tables in `source-data.zip` connect the gas records to sampling dates. Two more preserve the figure readings described below.

- `tank.csv` contains every UTC timestamp and corrected TFA reading in ppt by mole from `AGENA_tank_pfas_ppt.csv`. Sort by time and split at each date change. The gas mean weights all 85 readings equally. For the uncertainty interval, we resampled seven daily means with replacement 100,000 times.
- `flanks.csv` summarizes `AGENA_ambient_pfas_ppt.csv` after dropping rows missing any of the four acids. Of 21,046 timestamps, 19,143 remain. None of these complete records fall within a tank burst, including its endpoints. Only three bursts have ambient data on both sides within 30 minutes. All seven do within 60 minutes. We retained signed readings and averaged the two flanking means. Varying the scrubber correction shifts the tank mean by −0.6 to +0.4 times that average. We used this range only in the sensitivity calculation.
- `ions.csv` contains six SW samples on five shared dates from [Zinke et al., version 1](https://doi.org/10.17043/zinke-2023-mesocosm-azores-1), file `Ionic-concentrations-seawater.csv`. Sum available ions in mg/L and divide by 1,000 to get g/L. The source already accounts for dilution. July 6 has two samples. Dates match across experiments, but we could not match individual bottles. These samples constrain salinity alone. For dates without ion data the sensitivity calculation uses 35 and 38 g/L.

Both data extracts retain attribution under [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/). Our example of 306 ng/L comes from a different Atlantic site and date. See station PIRATA-CTD3 at 5 m on November 24, 2022, in [Freeling and Mangels, Table 2](https://www.umweltbundesamt.de/system/files/medien/11850/publikationen/35_2024_texte_tfa_meerwasser.pdf).

## The archive agrees with the plotted median but gives a higher upper quartile

The archived median and lower quartile fall within our reading tolerance for the published plot. The upper quartile exceeds that tolerance.

We digitized two figures from Aggarwal et al. under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Pixel positions count from the upper left. In [Figure 1A](https://acp.copernicus.org/articles/26/18325/2026/acp-26-18325-2026-f01.png), rows 510 and 8 mark 0 and 300 ppt. The orange box edges and median at rows 205, 185 and 144 give the values in `box.csv`. Two pixels correspond to 1.2 ppt.

| Tank TFA | Figure 1A (ppt) | Archive (ppt) |
| --- | ---: | ---: |
| Lower quartile | 182.3 | 182.7 |
| Median | 194.2 | 195.3 |
| Upper quartile | 218.7 | 229.0 |

The 10.3 ppt difference at the upper quartile exceeds the reading tolerance. The archive cannot tell us whether coverage or processing accounts for the difference. We used the archived series throughout.

## Submicron water matches the published estimate when the integration stops at the outer bin centers

The integration limits affect the reconstructed aerosol water content. To reproduce `spectrum.csv`, extract the first image on page 13 of the [supplement](https://acp.copernicus.org/articles/26/18325/2026/acp-26-18325-2026-supplement.pdf) with `pdfimages -f 13 -l 13 -png supplement.pdf panel`. In the 1,076 × 717 pixel Figure S12, isolate the Atlantic curve with RGB thresholds $R>235$, $G<170$, $B<140$, $R-G>85$ and $G-B>15$. Interpolate the median row per column at the 36 recorded vertices.

Fit columns 195, 290, 357, 409, 451, 487, 518, 545, 570, 731, 826, 893, 945, 986, 1023 and 1054 against log₁₀ of dry diameter in µm, using 0.02 through 0.10 in steps of 0.01 and 0.2 through 0.8 in steps of 0.1.

Fit rows 599, 501, 404, 306, 209 and 111 against number per log₁₀ diameter from 0 to 1,000 cm⁻³ in steps of 200.

Weight spherical volumes by logarithmic bin width, halve both endpoint weights and calculate water uptake with κ = 1.1. At 90% relative humidity, this gives 102.83 µg/m³ of water, close to the reported 105 ± 3 µg/m³. Counting both full endpoint bins extends the integration beyond the plotted centers and raises the result to 113.65 µg/m³. Shifting diameters by two pixels and number densities by five units together gives 108.50–119.00 µg/m³ for full bins. That range describes sensitivity to reading the graph. The published uncertainty describes replicate scatter.

We used the reported water content to set the submicron mass and the digitized curve to distribute it across sizes. For larger particles we apportioned the remaining salt by the third moment of the size distribution in [Salter et al., Eq. 9 and Table 2](https://acp.copernicus.org/articles/15/11047/2015/) at 20 °C.

## Repeat the flight simulations on CUDA

To recalculate TFA transfer in the tank and sampling tube, run the flight model on `cuda:0`.

```bash
python -m pip install -e '.[data,gpu]'
python studies/graciosa-tfa/flights.py
```

Allow several hours. The original investigation used 10,251 seconds of summed simulation time including exploratory cases. The public script repeats the cases reported here. It uses a study-specific Warp solver with Particula properties on `cuda:0`. We used an NVIDIA GeForce RTX 5060 with 8 GiB, CUDA toolkit 12.9, Warp 1.11.1 and double precision, converting Warp normal draws to double. The [original Particula revision](https://github.com/uncscode/particula/commit/bda6d7de31df9a12675672de8ebcb9ee669cae34) ran with Python 3.12.12, NumPy 2.3.4, SciPy 1.16.2, Polars 2.2.0, Matplotlib 3.10.7 and Pillow 11.3.0.

Read the five digits of each case number from left to right as zero-based indices for vertical velocity scatter (0.03, 0.1 or 0.01 m/s), sampling fraction of tank height (1 or 0.2), relative humidity (0.9 or 0.97), correlation time (0.05 or 0.25 s) and launch height (1 or 25 mm).

We launched at 2 m/s. Each of 48 cases used 16,384 paths per size at 21 sizes with seed 45000 plus the case number.

For the refined calculation in case 20101, we used 8,192 paths per size at 55 sizes in batches of up to eight sizes. Seeds equal 700000 plus the case number plus 997 times the first size index in each batch. We reused streams across chemistry settings.

We averaged eight equal blocks of path probabilities and inventories by size before applying the [pump and evaporation limits](methods.md). The expected result at unit accommodation with abrupt acidification is 0.0630 ppt of gas after the tube. Small differences in trajectories can affect the last digits.

## Read the saved predictions and observations in the figure archive

- `supply.csv` gives the plotted gas values and observed daily range in ppt. `windows.csv` gives observed and fitted means for the final three samples of each burst. Day zero is June 17. The marker lies at the middle of each window. The modes `wash`, `floor`, `wall` and `fixed` denote initial gas, continuing input, reservoir release and constant concentration, respectively.
- `reference.json` holds the budget and gallery values. `paths.csv` gives the sampling fraction, fraction of outlet volume resolved, original water demand in mL/min and percentage of vapor capacity used. `transfer.csv` records accommodation, Henry multipliers for outlet and returning drops, pH, returning dry diameter in µm, speed in m/s, flow and mixing ratios. The total counts gas and dissolved acid in ppt equivalent.
- `checks.json` contains sensitivity limits, transfer and refinement checks and false-positive probabilities. `bath.csv` and `storage.csv` give the depletion and reservoir estimates. In `label.csv`, `ka` is the uptake rate in s⁻¹, `extra` is the delay before gas entry in seconds, `predicted` is excess label in ppt and `power` is the fraction of simulations that detected the delay.

### Check the first prediction against the tank readings

Each prediction in the [burst plot](index.md) represents three readings. In `tank.csv`, the June 17 burst starts at 18:31:02 UTC. The final readings at 18:32:32, 18:32:42 and 18:32:52 average 181.59 ppt. Their midpoint is 100 s after the start, so select `day = 0` and `center_s = 100` in `windows.csv`. All four rows share that observed mean.

Subtract the observed mean from each prediction before rounding. Initial gas alone (`wash`) falls short by 28.59 ppt. Continuing input (`floor`) and reservoir release (`wall`) overshoot by just 0.08 and 0.03 ppt. To reconstruct the [seven-burst errors](timing.md), average the absolute differences separately for each mode, weighting all seven bursts equally.

## Verify the files

Compare SHA-256 hashes before using the original downloads or the study extracts.

| File | SHA-256 |
| --- | --- |
| [Aggarwal data](https://bolin.su.se/data/s3/upload-next/next-s3-uploads/1bcf2344-3fae-4739-874d-8ecacc10a38b/aggarwal-2026-pfas-1.zip) | `2e2c0f6bb4cdb30ba55afa7fc5efc7c98a7ad25dd8c179065203a5f70bb5324f` |
| [Zinke data](https://bolin.su.se/data/uploads/zinke-2023-mesocosm-azores-1.zip) | `de039b2279af464c28d148b666e02c80ac8366fd9ed5aecd83ff4757e0dbde99` |
| [Paper](https://acp.copernicus.org/articles/26/18325/2026/acp-26-18325-2026.pdf) | `063865905c37f76bc74cd2b50c9fbd00c04b923f87834ed10acb332067f16a44` |
| Supplement | `cbd5fc193d3cb68d6b4b925f9f76ab03d54b4644a535e8563af07479476febb0` |
| Figure 1 | `2e7eddb76d42e5aa33aeb10c8d5c530bb99c4254cc862c30db3f169563e19709` |
| source-data.zip | `7359185551dd142eabb2f8734ef40d291a33a3d0f4bdee5ec40fcdb0959bf746` |
| figure-data.zip | `0c161b2e677b6c011fc732b59535073b4c6501a264ff59a33e50ec5d33bf5e76` |

[Study overview](index.md) · [Mass balance and transfer](methods.md) · [Burst fits and label test](timing.md)

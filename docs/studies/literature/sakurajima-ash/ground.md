# Most 250–500 µm detections fell faster than 1.3 m/s in event A

Across the entire event A ground workbook, 232 of 1,415 optical detections measured 250–500 µm. The reconstructed margin-faller screen retains 176. Their median speed is 1.83 m/s and the central 80% spans 1.33–2.43 m/s. The slowest detection in this size range fell at 0.77 m/s. These are detected particles crossing the instrument, a mixture of aggregates and individual grains. A modeled collector can be compared with this joint size–speed distribution. The number of clusters in each speed class remains unknown.

## The sparse upper tail changes how a model match reads

Most large event A detections lay near the lower end of the 250–500 µm interval. The only 400 µm detection fell at 1.04 m/s, and the instrument recorded no larger object during the event A file. Aggregate silhouettes extending to the 500 µm bin come from microscopy. The one 400 µm point appears at elapsed 7,534 s, well after the principal Fig. 3A pulse under both clock interpretations below. Fractions in this table count detections once per crossing. Faster particles deliver a larger flux for the same airborne number concentration. [S2 workbook](https://static-content.springer.com/esm/art%3A10.1038%2Fs41598-026-45460-x/MediaObjects/41598_2026_45460_MOESM2_ESM.xlsx) · [Thivet et al., Figs. 3 and 6](https://doi.org/10.1038/s41598-026-45460-x)

| Ground diameter | Raw count | Retained count | Median m/s | 10th–90th percentile m/s | Full range m/s |
|---|---:|---:|---:|---:|---:|
| 150 to <200 µm | 553 | 402 | 1.01 | 0.55–1.42 | 0.10–1.60 |
| 200 to <250 µm | 630 | 373 | 1.22 | 0.77–1.77 | 0.44–2.11 |
| 250 to <300 µm | 187 | 135 | 1.79 | 1.27–2.28 | 0.77–2.61 |
| 300 to <400 µm | 44 | 40 | 2.08 | 1.69–2.63 | 1.48–3.24 |
| 400 through 500 µm | 1 | 1 | 1.04 | one detection | 1.04 |

Which crossings set the speed range in Figure 3 of the [Sakurajima study](index.md)? The three largest size classes above contribute 135 + 40 + 1 = 176 accepted crossings over the whole file. Restricting the record to the reconstructed main pulse leaves 121 from 250 to below 400 µm. The lone 400 µm observation falls outside that pulse.

The simulated particle near 297 µm belongs in the lower of the two remaining size classes. Of the 121 pulse crossings, 95 were below 300 µm and 26 were at least 300 µm. Taking the 10th and 90th percentiles of the 95 speeds gives the plotted 1.27–2.28 m/s bracket. The same rounded endpoints appear for all 135 crossings in the 250 to below 300 µm class, so check the row count as well as the speeds when [redrawing the figure](replay.md).

## The physical filter recovers the main speed contrast with a residual in the published counts

A grazing transit through the edge of the laser can shorten a pulse and reduce its extinction, inflating inferred speed and shrinking inferred diameter. For dry events we retain positive downward speeds ≤10 m/s and reported diameters 150–8,000 µm, then exclude detections faster than a compact, 2,700 kg/m³ sphere under Ganser drag. The inputs are the diameter and speed in S2 columns C and D. The local reconstruction solves the weight–drag inequality using air density 1.20 kg/m³, viscosity 1.81 × 10⁻⁵ Pa s and gravity 9.80665 m/s². The lower-density classification line uses 2,150 kg/m³ and sphericity 0.55 with the original instrument study's printed equations. It provides a check on the authors' classification. Using it to select “known aggregates” and verify their speeds would reuse the same velocity. [Instrument calibration and filter, Eqs. 3–6](https://doi.org/10.1038/s41598-022-08711-1)

| Event | Raw S2 | Reconstructed retained | Published Fig. 3 | Reconstructed slow fraction | Published slow fraction |
|---|---:|---:|---:|---:|---:|
| A, dry | 1,415 | 951 | 1,036 | 151 / 951 = 15.9% | 17% |
| B, dry | 165 | 136 | 141 | 94 / 136 = 69.1% | 67% |
| C, dry | 1,944 | 1,667 | 1,684 | 400 / 1,667 = 24.0% | 23% in figure |
| D, rainy | 250 | 250 in instrument range | 250 | separate rain comparison | 6% PC1/PC3 |

The S2 charts reference the full raw columns. They contain no dry threshold curves, row rejection flags or absolute LPM times. Fig. 3C labels the two fractions 77% and 23%. Its accompanying prose gives 77% and 33%. The archive also contains a few C diameters above the paper's indicated 900 µm range, including a 4,180 µm detection within the reconstructed pulse. We leave these identifiable in the per-detection table. Exact published membership remains unresolved.

One systematic grid-step test moves each reported diameter by half its 10 µm grid and each speed by half its 0.01 m/s grid in opposite directions at the margin cutoff. It retains 919–994 A detections, including 174–180 at measured 250–500 µm. Their medians span 1.82–1.86 m/s, compared with 2.02 m/s across the 232 raw detections. The event window below gives a median of 1.82 m/s for 121 retained detections in this size interval. Each scenario gives the same 0.77 m/s lower endpoint. The grid-step sensitivity omits effects of shape, flow and shared optical retrieval error. Empirical percentiles describe detected-particle variability. All screen counts (`ground_screens.csv`) · Size-class summaries (`ground_quantiles.csv`)

## Projecting the source detections onto Figure 3A recovers the count within three particles

The nominal reconstruction misses an isolated published dot at 320 µm and 3.05 m/s. To test how much the difference matters, we projected every original S2 size–speed pair back onto the published panel. The panel contains overlapping class-colored points. Four isolated points give a marker radius close to 5.15 pixels, while a 10 µm step in diameter covers only three pixels. An image match can constrain the outer boundary more tightly than it can identify the membership of individual rows inside the overlapping cloud.

We varied one multiplier on the nominal upper speed cutoff from 0.950 to 1.150 in steps of 0.001. At each setting we computed the fraction of shared colored pixels among all pixels colored by the measured or simulated scatter. The best match yields 1,033 accepted particles using the scatter alone. Changing the marker radius from 5.15 to either 4.65 or 5.65 pixels selects the same 1.064 multiplier. A 1.065 multiplier reproduces the annotated count exactly. The median speed for 250–500 µm moves up by only 0.07 m/s, and the slowest particle remains at 0.77 m/s. Both alternative thresholds are calibrations to this paper's plot, and neither establishes the source of the nominal drag discrepancy.

| A physical screen or plot calibration | Count / 1,036 published | Colored-pixel intersection / union | Mean absolute upper-edge discrepancy, m/s | 250–500 µm count | Median speed, m/s |
|---|---:|---:|---:|---:|---:|
| Nominal compact sphere | 951 | 0.885 | 0.114 | 176 | 1.83 |
| Maximum pixel overlap | 1,033 | 0.952 | 0.011 | 186 | 1.895 |
| Match the published count | 1,036 | 0.944 | 0.021 | 187 | 1.90 |

The uniform 1.064 multiplier chosen from A then retains 142 detections for B and 1,705 for C, versus the plotted counts of 141 and 1,684. Their 250–500 µm medians are 1.12 and 1.82 m/s. We retained both masks and the full A objective curve so that another analysis can score sensitivity without repeating the digitization. Digitized Fig. 3A pixel analysis (`ground_raster.py`) · Fit data (`ground_raster_fit.csv`) · Source-row flags (`ground_raster_flags.csv`) · Ground-speed checks (`ground_raster_classes.csv`)

## The figure identifies the principal pulse and one of two archived clocks

The two time columns have distinct meanings. Column A retains duration in 10 µs ticks according to the matching archive's native fields, despite the workbook's millisecond label. Column B is elapsed recorder time in milliseconds. Distinct detections can share B, so the row key also includes the event and source worksheet row. Event A extends from elapsed 1,730.167 to 11,330.791 s, spanning 160.0 minutes of detections around a 41-minute published fallout pulse. Figure 3A's time and its scatter cover different aspects of this record.

To recover the clock at minute resolution, we matched the shape of the retained-count histogram to the Fig. 3 black minute-count trace. For A, equating the 14:30 JST minute label with the left edge of its count interval yields elapsed 1,604 s (correlation 0.993 over 41 digitized minute labels, RMSE 3.55 detections/min). Shifts between 1,600 and 1,610 s fall within 0.01 of the maximum correlation. Assigning right or center bin labels changes the clock origin by another minute or half minute. The best raw-count shift is 1,603 s. The paper gives 58 detections/min at its A maximum, within two of our 56/min raster reading. The fit recovers a temporal pattern and leaves instrument synchronization unverified. Digitized counts (`ground_fig3_counts.csv`) · Clock fits (`ground_clock.csv`)

A separate publication from the same field campaign tabulates the start and end of LPM sessions. If elapsed time started at the tabulated session start, A would lie 196 s earlier than inferred from Fig. 3. The corresponding offsets are 42 s for B and 66 s for C, with those session starts later than the figure-based origins. The session table and S2 have different processed counts and ranges. This initial comparison used the tabulated session start as elapsed zero. Later row matching identified the actual recorder relationships in two overlapping UTC exports. The short export supports the figure alignment and the long export stamps the same crossings 460.252 s later. The session-start comparison below is retained to show the effect of using deployment times. [Verified archive clocks, tape counts and duration units](ground-archive.md) In A, the microscopy tapes sample successive intervals at the two sites. The two verified recorder exports give five or four size-eligible objects during the one-minute ground tape. Using the deployment start as elapsed zero would give three. Both instruments can sample the same minute and intercept different particles. [Fries et al., Supplementary Tables S2–3](https://static-content.springer.com/esm/art%3A10.1007%2Fs00445-026-02027-y/MediaObjects/445_2026_2027_MOESM1_ESM.pdf) · All matched tape windows (`ground_tapes.csv`)

| A clock assumption | Accepted ground detections during 14:49–14:55 UAS tape | Of these, 250–500 µm | Accepted ground detections during 14:55–14:56 ground tape | Of these, 250–500 µm | Ground-tape median, 250–500 µm |
|---|---:|---:|---:|---:|---:|
| Figure-3 count shape, elapsed zero near 14:03:16 | 223 | 31 | 33 | 5 | 2.05 m/s |
| Reported 14:00 session start used as elapsed zero | 207 | 31 | 27 | 3 | 1.73 m/s |

The Fries et al. companion table records only individual particles on the 14:36–14:38 tape at site Sk2 and all three PC aggregate types on its 14:55–15:00 tape. That second interval includes the one-minute Thivet ground tape. Its 4,062 analyzed particles and 213 µm median describe the companion tape analysis. In S2, a separate charge detector at the ground site measured an object at 15:05:30 JST moving at 0.453 m/s. It supplies a slow speed without a measured diameter. Fries et al. describe the distinct sampling areas and the preferential detection of electrically charged objects. [Fries et al., sampling methods](https://doi.org/10.1007/s00445-026-02027-y)

## Dry transfer and wet fallout span different ground signatures

Dry B had substantially slower 250–500 µm ground detections than A or C. The model's speed at a given size can therefore face a different observational constraint even with identical drag and shell-density settings. In wet event D, S2 supplies an independent empirical reference curve for water droplets in columns F–G. Across all 250 detections the median measured minus water-reference speed is +0.16 m/s (10th–90th percentile −0.39 to +0.95 m/s). At 250–500 µm the median residual is +0.41 m/s. Above 500 µm it is −0.16 m/s. Using the separate rain-specific speed/diameter columns in the raw archive shifts the median residual above 500 µm to +0.002 m/s. Size-conditioned scatter around the water curve cannot establish how much ash a droplet carried. [Rain convention check](ground-archive.md) Wet and dry detections with reference speeds (`ground.csv`)

| Event, full sheet | 250–500 µm retained | Median m/s | 10th–90th percentile m/s | Range m/s |
|---|---:|---:|---:|---:|
| A | 176 | 1.83 | 1.33–2.43 | 0.77–3.24 |
| B | 115 | 1.12 | 0.73–1.74 | 0.49–2.33 |
| C | 1,135 | 1.81 | 1.20–2.50 | 0.54–3.44 |
| D, instrument range only | 116 | 2.30 | 1.73–3.02 | 0.60–3.99 |

## Replay

Run `python ground.py` with NumPy and Polars. It reads the downloaded S2 workbook and compact Fig. 3 counts and regenerates the ground detections, screens, quantiles, clocks and tape summaries. Run with `--figure3 IMAGE` and Pillow to regenerate that input. The source image is the 1,954 × 1,206 pixel Fig. 3 embedded on PDF page 4, extractable with `pdfimages -f 4 -l 4 -j article.pdf figure` (figure-001.jpg in the retrieved article). The script stores axis calibrations, color thresholds, omitted charge-symbol points and count extraction. The `valid` flag for A–C is the nominal dry reconstruction. D uses the instrument-range flag. Quantiles use linear interpolation. Wet residuals are measured speed minus the `rain_reference_ms` column. Ground input SHA-256 is `eb134a13d42b559566dbe27e0237dfdc5cc0ad6ee904dfb3777bed79d21fe3ff`. Replay script (`ground.py`)

Run `python ground_raster.py` after the ground extraction for the scatter sensitivity. It reads a compact mask of the colored points in Fig. 3A. To re-extract the mask, pass the same full-resolution image with `--figure3 IMAGE`. Thivet et al. (2026) supply the original figure under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The retained mask and minute counts are numerical extractions of that figure.

[Return to the Sakurajima study](index.md) · [Download the scripts and regenerate the tables](replay.md)

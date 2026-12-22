# Two archived clocks assign different UTC times to the same event A particles

The VOLDORAD archive preserves the individual disdrometer crossings used by Thivet et al. One Arimura export contains all 1,415 entries in S2 event A. A shorter, overlapping export contains 441 of the same entries. For those 441 particles the ISO timestamps in the two releases differ by exactly 460.252 s. The short export follows the published Fig. 3A count trace to within two seconds in fitted clock origin. It directly places five accepted 250–500 µm particles in the ground microscopy minute. The long export places four there, with a lower median speed. Exact record identity recovers the ground observations under each clock and exposes an unresolved synchronization error. [Fréret-Lorgeril et al., campaign dataset](https://doi.org/10.25519/VOLDORAD_SAKU_LPM23) · [Source archive](https://www.opgc.fr/DOI/DataObs/voldorad_saku_lpm23/Data_Saku23.zip)

## Matching individual pulses identifies the two clocks

We matched the recorder duration, reported standard diameter and fall speed to S2 in their native grid units. For each file we found the single offset in recorder milliseconds that aligned the greatest number of otherwise identical records. No runner-up offset matched more than one detection in any of the eight matching files. Each match has a unique row on both sides. We also tested the separate LPM site 1 files on the same dates and found no repeated-offset match. C export subsets repeat rows from its longer file. The 1,875 C detections in the table count distinct S2 rows once.

| S2 event / release | Matched / S2 rows | Archive elapsed minus S2 elapsed | JST corresponding to S2 elapsed zero | Separate check |
|---|---:|---:|---|---|
| A, short site 2 | 441 / 1,415 | 0 ms | 14:03:17.748 | Figure-3 reconstruction 14:03:16 |
| A, long site 2 | 1,415 / 1,415 | +8,513,546 ms | 14:10:58.000 | Same 441 crossings as above differ by 460.252 s |
| B, site 3 | 165 / 165 | 0 ms | 10:03:27.153–154 | Figure-3 reconstruction 10:03:18 |
| C, site 2 | 1,875 / 1,944 | 0 ms | 12:49:03.081–082 | Figure-3 reconstruction 12:52:54 |
| D, site 3 | 250 / 250 | 0 ms | 16:00:09.621–622 | Figure-3 reconstruction 16:00:09 |

The raw UTC cells, converted using JST = UTC + 9 h, provide the clock evidence. The short A filename begins at 05:45:00 UTC while its first data row is 05:47:00 UTC. The row clocks take precedence over filenames. Clock differences in B and D are within a minute-count bin. C differs by nearly four minutes despite matching individual recorder timestamps and pulse characteristics. An event label or a high count-pattern correlation can therefore conceal an absolute clock offset. The companion Fries et al. session start at 14:00 is a deployment annotation and does not match either A epoch. File audit (`ground_archive_files.csv`) · Row-to-row UTC/JST matches (`ground_archive_matches.csv`)

The archive README settles a unit discrepancy. Column A in S2 preserves duration ticks of **10 µs** despite its millisecond heading. A value of 25 is 0.25 ms. Column B is elapsed milliseconds on the running instrument timebase. The long A export uses a shifted timebase. The S2 optical diameter and velocity correspond to the standard archive columns on matched rows. In the ground table (`ground.csv`), `duration_ticks_10us` retains the original field and `duration_ms` gives its converted value.

## The one-minute ground tape has few size-matched speed detections

The two clocks select different, nonoverlapping minutes of the recorder file for the same tape exposure. To reproduce the selection, subtract the event A origin in the first table from 14:55:00 JST. Keep the start and exclude the end of the next 60 seconds.

| Clock | Lower limit for S2 column B, inclusive (ms) | Upper limit excluded (ms) |
| --- | ---: | ---: |
| Short export | 3,102,252 | 3,162,252 |
| Long export | 2,642,000 | 2,702,000 |

Both exports cover their respective windows directly. To recover the size-matched counts in the next table from the regenerated `ground.csv`, keep rows for `event` A with `valid` true and `diameter_um` from 250 through 500. Divide the limits above by 1,000 before applying them to `elapsed_s`. The long export’s later origin selects earlier recorder rows. The five and four accepted crossings are alternative samples for one exposure and should stay separate.

Site 2 at the Arimura lava observation deck (A and C) is at 31.555204° N, 130.678855° E. Site 3 (B and D) is at 31.619182° N, 130.689436° E. The campaign used two instruments across three numbered sites. The instrument-method paper reports a nominal beam area of 46.5 cm² and notes differences among instruments. The campaign archive lists no serial-number-specific effective collection area. No area correction is needed for the counts in these tables. [Instrument area and response](https://doi.org/10.1038/s41598-022-08711-1)

| Clock and published ground tape interval | Raw directly matched ground rows | Accepted detections | Accepted 250–500 µm | Median speed and range in this size interval, m/s |
|---|---:|---:|---:|---|
| A short, 14:55–14:56 | 46 | 34 | 5 | 2.05 (1.45–2.87) |
| A long, 14:55–14:56 | 27 | 18 | 4 | 1.445 (1.34–1.69) |
| B, 10:05–10:20 | 146 | 119 | 102 | 1.105 (0.49–2.33) |
| C, 13:11–13:15 | 360 | 313 | 238 | 1.80 (0.74–3.30) |
| D wet, 17:00–17:30 | 185 | 185 | 95 | 2.30 (0.60–3.99) |

Use the dry nominal mask and the wet instrument-range mask in these comparisons. During 14:49–14:55, when the A aerial tape was exposed, the short-clock Arimura ground data contain 31 accepted 250–500 µm crossings (median 1.67 m/s), versus 24 (1.91 m/s) under the long clock. During the whole Fig. 3A pulse, treating 15:11 as the last included minute, the 250–<400 µm sample is 121 under the short-file timebase (median 1.82 m/s). Of those 121, 47 have direct ISO entries in the short excerpt and the other 74 use its verified S2 clock relationship. The long-file convention gives 107 entries, all directly matched and with median 1.81 m/s. Integration over the pulse stabilizes the median. The disagreement concentrates in smaller time windows. All windows, cutoffs and direct-coverage counts (`ground_archive_windows.csv`)

## The wet instrument convention affects larger droplets

The archive supplies a second (“Hamburger”) diameter and fall speed intended for rain. Among 250 wet S2 crossings it changes 22 diameters (up to 20 µm) and 27 speeds (up to 0.48 m/s). We re-interpolated the S2 rain reference at each corrected diameter. The median measured-minus-water-curve residual in the 101 detections above 500 µm shifts from −0.163 to +0.002 m/s. Across the 116 detections at 250–500 µm both conventions give +0.405 m/s. This strengthens the consistency with falling water at larger diameters and leaves ash content unresolved. Paired standard and rain outputs (`ground_archive_rain.csv`)

## Replay

Download the [VOLDORAD ZIP](https://www.opgc.fr/DOI/DataObs/voldorad_saku_lpm23/Data_Saku23.zip) to `raw/Data_Saku23.zip`. Its SHA-256 is `4df3fe385b273ce2c173d12e5876bb9d619814170fa575391d4f24d82936d81e`. After `python ground.py`, run `python ground_archive.py` in the replay directory. The script reads both UTF-8 and UTF-16 source exports, matches stated integer measurement grids, checks row uniqueness, and separates direct UTC coverage from extrapolation of a matched clock epoch. One-millisecond variation in some files is within ISO export resolution. Calculation (`ground_archive.py`)

[Return to the Sakurajima study](index.md) · [Download the scripts and regenerate the tables](replay.md)

# A dense coarse grain can carry a small seed into the observed size and speed range

The measured fine spectrum and the coarse deposits offer two physically different collision tests. Many small captures produce a coating. One large encounter can deliver most of the final particle’s mass. A model that always spreads that mass through a low-density shell can miss the resulting speed. We treated large projectiles as intact objects, conserved their mass, and calculated the new collector area and fall speed before the next encounter. [Measured coarse deposits](plate.md) · Discrete solver (`stochastic.py`)

## Halving the airborne diameters almost eliminates matches in both size and speed

Each CUDA trajectory begins with one seed in an independent prescribed environment. During a step, the number of hits in each bin is Poisson with mean equal to number concentration × pair kernel × step duration. Fine captures add volume at the specified shell density. For coarse collisions we used two idealized joining rules. In the compact case the projected-sphere-equivalent volumes add. For objects with nonoverlapping silhouettes, projected areas add. Both rules retain the initial mass and every captured projectile. Effective density and drag change as the object grows. Neither rule specifies actual orientation, fragmentation or bonding. The 24 fine bins vary at the aircraft cadence. The coarse population is a time-constant sensitivity inferred from a six-minute tape flux under steady still-air fall. Ten-micrometre coarse bins preserve number and mass. Its nominal concentrations are 24.60 and 19.14 mg/m³ at 2700 and 760 kg/m³ respectively, close to the separate first-impact calculation. We included 30% and 100% capture and ¼, 1 and 4 times the tape-equivalent concentration. Coarse concentration reconstruction (`coarse.py`) · [Single-impact analytic test](plate.md)

The table uses the complete phase-randomized trajectories and the nominal tape scale at unit capture. A size hit ends at 250 to below 400 µm. A joint hit also falls in the observed 10th–90th percentile of that size class. Two independent random seeds contribute 16,384 releases each to every row. Percentages refer to **all initial seeds**. The model gives no fraction of actual ground detections attributable to this route.

| Seed and projectile densities (kg/m³) | Joining rule | At least one coarse collision | Size hits | Joint hits |
|---|---|---:|---:|---:|
| 760 seed, 2700 projectile | Volumes add | 32.9% | 2.71% | 1.72% |
| 760 seed, 2700 projectile | Areas add | 32.9% | 3.65% | 2.82% |
| 2700 seed, 2700 projectile | Volumes add | 6.81% | 0.91% | 0.31% |
| 2700 seed, 2700 projectile | Areas add | 6.81% | 1.00% | 0.74% |
| 760 seed, 760 projectile | Areas add | 20.9% | 3.06% | 0% |
| 2700 seed, 760 projectile | Areas add | 28.4% | 1.13% | 0% |

In the dense-projectile, porous-seed area-addition case, **923 of 32,768** ended in the joint range. The binomial Monte Carlo standard error is 0.09 percentage points. Reducing the capture efficiency to 0.3 gave 0.94%. At unit capture and ¼ to 4 times the inferred concentration, the share ran from 0.77% to 9.59%. Making the seed and projectiles both dense reduced the relative speed and the chance of contact. At nominal exposure there were 241 central-speed matches among 32,768 dense seeds under area addition. Halving the step produced 241 across another 32,768 realizations; the two constituent random streams gave different counts. Rescoring with the A figure-count filter gave the same nominal pulse joint rates for both seed densities. Numerical precision is much smaller than the shift with projectile structure or along-path exposure. Joint scores by case and seed (`joint_scores.csv`) · Ground-screen sensitivity (`robustness.csv`)

Four broad-mask footprints exceeded 250 µm. Excluding the grey pixels reduced central-speed matches to 0.72% for porous seeds and 0.16% for dense seeds under area addition. With intact sizes set to half of the deposited diameters, only one of 65,536 seeds in each density case met the central-speed test under area addition, and none under volume addition. A grain overtaking a seed may itself already be large enough to explain much of the final size. The independent event A ground tape overpredicted the observed beam count by about a factor of nine under the broad, intact-footprint conversion. This favors treating the coarse joint matches as an optimistic feasibility test. [Paired ground footprints and beam](ground-plate.md) [Image count and threshold checks](plate.md)

## Time of arrival restricts the coarse contribution

The independently published backward trajectories give an A aircraft-to-ground time of roughly two to five minutes for dense objects and about five minutes for less dense clusters. By contrast, a 125 µm seed with a compact core took about ten minutes in the measured fine exposure. Among the 923 joint hits for porous seeds and dense projectiles above, only 25 had two-to-five-minute transit times (binned to 10 s). A late encounter can yield a fast ground speed after a long slow transit. Recorded binned joint outcomes (`joint_coarse.parquet`) · [Field trajectories, Fig. 7](https://doi.org/10.1038/s41598-026-45460-x)

For an absolute comparison we assigned the 56 observed 63–125 µm aircraft footprints to seed classes, preserving their six-minute flux. Only footprints above 125 µm supplied the disjoint coarse projectile pool in this test. We sampled uniform release phase in the 14:49–14:55 JST airborne window, followed each particle to 500 m and counted arrivals between 14:55 and 14:56. For each seed class the predicted count is its observed aircraft count × the ratio of nominal LPM area (22.8 × 2 cm) to analyzed tape area (82.79 mm²) × the simulated arrival probability. The areas are perpendicular to assumed vertical flux. This scenario prescribes an undiluted stream through both instruments, perfect geometric collection, full mask, intact footprints, and addition of projected areas. Different sampling positions, retention, beam response and air motion limit the comparison. A forward WRF replay of the compact 300 µm seed gave a 204 s transit and landed 466 m from the detector. [Transport test](transport.md) The separate inherited-large scenario starts with the four airborne footprints already in the tested band. Those cases describe alternative uses of the same deposits and should not be added without a population balance. [Instrument geometry](https://pmc.ncbi.nlm.nih.gov/articles/PMC8931165/) · Gate calculation (`arrival.py`)

| Source population and assumed flow | Expected size-qualified arrivals in the ground minute | Also in central same-size speed range |
|---|---:|---:|
| Measured fine supply only, 63–125 µm seeds, still air | 0 | 0 |
| Plus coarse impacts, porous / dense seeds, still air | 1.05 / 1.59 | 0.78 / 1.02 |
| Same coarse impacts, 0.5 m/s downdraft throughout, porous / dense seeds | 2.38 / 2.54 | 0.27 / 0.49 |
| Same coarse impacts, 1 m/s downdraft only in final 50 m, porous / dense seeds | 1.22 / 1.71 | 0 / 0 |
| Four initially large footprints with fine exposure, porous / dense, still air | 2.71 / 36.65 | 0 / 27.36 |
| Measured ground counts, short / long campaign export | 5 / 4 | 4 / 3 |

In the downdraft scenarios we retained the same number concentration as the still-air reconstruction to isolate the transit and ground-speed effects. A common downdraft changes time available for encounters and measured ground-relative speed, while leaving terminal speed differences relative to the air intact. The alternative background is illustrative. Treating the four grey deposits as porous objects already large aloft and adding 1 m/s downward air speed only in the final 50 m gives 5.50 expected arrivals passing both criteria. Treating them as dense in still air overpredicts the observed number. These examples show why matching one minute’s count cannot select a unique growth history. The seed source has no individual release times, the four deposits have no measured pre-impact diameters or velocities, and two viable clocks change the small comparison sample. All arrival ensembles (`arrivals.csv`) · [Ground clock and count checks](ground.md)

## The structure inferred in A transfers less well to dry B than to dry C

We froze A's empirical core density at 2,084 kg/m³, the median spherical-drag inversion of its 121 nominal pulse detections at 250–400 µm. For each event we propagated a grid of already-large seeds under its own repeated fine spectrum with a 60 kg/m³ shell, then interpolated final speed at each observed diameter. Only A contributed speed data to this calibration. These are predictions conditional on diameter in the shared band; they do not predict the frequency of each diameter or infer cohort membership. S6 independently establishes that the B and C airborne deposits already extended into these sizes. [Grain spectra and event C bin discrepancy](grains.md) · Per-detection predictions (`transfer.parquet`)

| Dry pulse | Pairs at 250–400 µm | Median observed speed | Median predicted speed | Median paired prediction minus observation | Median absolute error |
|---|---:|---:|---:|---:|---:|
| A, calibration | 121 | 1.82 m/s | 1.74 m/s | −0.015 m/s | 0.31 m/s |
| B, transfer | 91 | 1.13 m/s | 2.11 m/s | +0.98 m/s | 0.98 m/s |
| C, transfer | 899 | 1.80 m/s | 2.07 m/s | +0.20 m/s | 0.43 m/s |

With a 760 kg/m³ initial density instead, the median paired errors in A, B and C became −0.96, −0.13 and −0.81 m/s. Event mixtures, shape, wind and optical response can all affect a density inferred from speed. B's slow population thus provides a meaningful transfer failure. For a 1000 µm compact seed in B, replay at the first hover phase added only 0.06 µm, versus 126 µm at the sustained B peak. The 500 and 1000 µm C seeds gained 5.51 and 4.08 µm at the first hover phase. Neither result establishes growth of a specific aggregate. In wet D, 116 detections at 250–500 µm had a median speed of 2.30 m/s. For 101 drops above 500 µm the median residual from the water curve changed from −0.163 to +0.002 m/s using the instrument’s rain-specific outputs. [Native rain response](ground-archive.md) Dry trajectories (`trajectories.parquet`) · [Wet water-curve residuals](ground.md)

Using the original recorder clocks instead of the figure-derived clock preserves the speed-transfer result. The 91 B pairs still give +0.983 m/s. In C the pulse changes from 899 to 897 pairs and the median error changes from +0.2022 to +0.2021 m/s. In A the longer export’s shifted interval contains 107 pairs with a median observed 1.81 m/s instead of 121 at 1.82 m/s. The broader pulse is less sensitive to a timestamp conflict than the one-minute ground-tape comparison. Independent clock transfer (`clock_transfer.csv`) · [Campaign detections](https://doi.org/10.25519/VOLDORAD_SAKU_LPM23)

[Return to the Sakurajima study](index.md) · [Download the scripts and regenerate the tables](replay.md)

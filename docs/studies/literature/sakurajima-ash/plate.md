# Coarse deposits allow occasional collisions that reach the ground size and speed range

The authors published a scaled overview of the event A aircraft tape and its segmented image. Over the six-minute exposure, that field retained 170 connected deposits at least 40 µm across under the broader of two mask interpretations. If each was the footprint of an intact spherical projectile, the inferred coarse concentration ranges from 19.1 mg m⁻³ for porous particles to 24.5 mg m⁻³ for dense grains. In a stationary, uniform column with the inferred dense grains, some 125 µm seeds undergo a collision that satisfies both the observed ground size and the speed distribution at that size. The inferred concentration and collision frequency depend on how material spread on impact and on how long the seed traveled through similar air. [Original S5 atlas, pp. 1–2](https://static-content.springer.com/esm/art%3A10.1038%2Fs41598-026-45460-x/MediaObjects/41598_2026_45460_MOESM5_ESM.pdf) · [Sampling and image-analysis methods](https://doi.org/10.1038/s41598-026-45460-x)

## Four large deposits change the collision prediction

The four footprints above 250 µm appear only when we include midgrey pixels. The S5 atlas lacks a key for the two shades, so we measured the same field three times with different intensity thresholds. Choose one row for a flux estimate. Adding rows would count many deposits repeatedly.

For example, the middle row gives 8 + 56 + 102 + 4 = 170 deposits at least 40 µm across. The tape was open for 360 s (14:49–14:55 JST) over 82.79 mm². Dividing 170 by the area in square metres and by 360 gives about 5,704 deposits per m² per second. To infer how many particles occupied a cubic metre of air, we need a fall speed for each size. Faster particles can deliver the same flux from a smaller airborne population.

Each threshold refers to pixel intensity on the archived 8-bit grayscale. Footprint catalog (`plate-footprints.csv`) · [S5 image atlas](https://static-content.springer.com/esm/art%3A10.1038%2Fs41598-026-45460-x/MediaObjects/41598_2026_45460_MOESM5_ESM.pdf)

| Included pixels | 40–63 µm | 63–125 µm | 125–250 µm | 250–500 µm | Largest | Coarse equivalent concentration, 2700 kg m⁻³ |
|---|---:|---:|---:|---:|---:|---:|
| Dark (intensity <100) | 7 | 51 | 95 | 0 | 234.1 µm | 20.45 mg m⁻³ |
| Dark and midgrey (<180) | 8 | 56 | 102 | 4 | 374.3 µm | 24.54 mg m⁻³ |
| Dark and midgrey (<210) | 8 | 56 | 102 | 4 | 374.4 µm | 24.55 mg m⁻³ |

For each footprint with inferred intact diameter *d*, the mass-flux proxy is the assumed particle mass, ρπ*d*³/6, divided by plate area and exposure time. Dividing each number flux by its still-air terminal speed gives its equivalent suspended concentration. The conversion prescribes perfect retention of the intercepted particles, spheres, no vertical air motion, and steady fallout. The speed comes from a spherical Schiller–Naumann weight–drag balance using air density 1.2 kg m⁻³ and viscosity 1.8 × 10⁻⁵ Pa s. The full mask gives a dense-grain deposition flux of 29.07 mg m⁻² s⁻¹ and a pooled concentration of 24.54 mg m⁻³. Applying the same procedure to four contiguous equal-area quarters gives 16.79–27.93 mg m⁻³. This describes variation within a single tape field. It does not measure the variation along a descent or between flights. Input catalog (`plate-footprints.csv`) · Sensitivity table (`plate-encounters.csv`)

The more consequential uncertainty is whether a footprint corresponds to a single airborne object of the same size. Multiplying all footprint diameters by 0.75 or 0.50 before the 40 µm cutoff lowers the dense-particle concentration to 15.24 or 8.28 mg m⁻³. Both factors are sensitivity scenarios. Multiple constituents can leave a single footprint, and a single impact can leave multiple deposits. Some cores can rebound. Conversely, a collector can miss incident particles. In S6, event A’s later air sample has all its classified apparent-aggregate and individual volume at or below the 125 µm bin edge. The unclassified S5 overview contains much larger patches on its printed scale. Without a feature-to-class map across image magnifications, the two products cannot establish an intact airborne number concentration for these coarse objects. [Archived volume reconstruction](grains.md) · Conditional plate calculation (`plate_encounters.py`)

## The first collision reaches both targets only for some projectile structures

We prescribed the same plate-equivalent grain population throughout 500 m, retained all geometric encounters, and let a 125 µm spherical seed overtake or be overtaken by falling particles. The analytic calculation stops at the first encounter. It combines the two intact volumes into one sphere, conserves their masses, and solves for the resulting fall speed. For the speed test, a collision product must enter one of the 250–300 or 300–400 µm ground size bins and fall inside that bin’s filtered 10th–90th percentile. Products in the 400–500 µm group lack a populated speed distribution for that comparison. The probabilities below have all initially released seeds as denominator. Ground speed data (`ground_quantiles.csv`) · Analytic results (`plate-encounters.csv`)

| Seed density | Projectile density | At least one encounter | First encounter ends in 250–500 µm | First encounter also meets same-size speed test | Fall speeds among size hits |
|---:|---:|---:|---:|---:|---:|
| 760 kg m⁻³ | 760 kg m⁻³ | 21.58% | 2.23% | 0.00% | 0.83–1.26 m s⁻¹ |
| 2700 kg m⁻³ | 760 kg m⁻³ | 29.17% | 0.20% | 0.00% | 0.99–1.34 m s⁻¹ |
| 760 kg m⁻³ | 2700 kg m⁻³ | 32.80% | 2.56% | 1.69% | 1.96–2.94 m s⁻¹ |
| 2700 kg m⁻³ | 2700 kg m⁻³ | 7.05% | 0.77% | 0.27% | 2.07–2.99 m s⁻¹ |

For each observed deposit the first-encounter hazard is its inferred number concentration times π(*D* + *d*)²/4, the absolute speed difference and the seed’s 500 m fall time. The probability of any encounter is one minus the exponential of minus the summed hazard. Multiplying that probability by a subset’s share of total hazard gives the probability that the first impact belongs to that subset. Under the dark-only convention, the largest single compact joining remains below 250 µm. The dense-projectile result depends on a few candidate deposits, a persistent column and efficient capture. If a fast, dense grain sweeps up a smaller seed, much of the final object was already present in that coarse grain. A successful joint hit therefore identifies a physically possible coarse-encounter route and gives a scale for how rarely it could occur. The ground detector sampled all arrivals and cannot identify descendants of the particular seed population used here. First-encounter calculation (`plate_encounters.py`)

## Image scale and replay

The red 1000 µm scale bar spans 319 pixel-center intervals in the original image. The published mask uses a different crop and resolution. Matching 166 deposits in the mask to the overview gave coordinate-conversion slopes of 0.52076 and 0.52081 original pixels per mask pixel, with a median matched-centroid error of 0.76 original pixels. This yields 1.633 µm per mask pixel. The catalog uses the connected area to obtain the projected-circle diameter, 2√(area/π). It excludes deposits cut off by the mask boundary and counts only centroids in a rectangle inset 100 pixels. Using the centers of the red endpoint ticks (313.5 original pixels apart) instead gives 171 qualifying objects, 24.44 mg m⁻³ and a 0.268% dense-seed first-collision joint success rate. The diameter convention on impact dominates that calibration difference. Image extraction (`coarse_plate.py`) · Numerical checks (`plate-encounters.csv`)

Download the [S5 PDF](https://static-content.springer.com/esm/art%3A10.1038%2Fs41598-026-45460-x/MediaObjects/41598_2026_45460_MOESM5_ESM.pdf) to scratch space. Its SHA-256 digest is `864e276412af1a956420257bc2f8207c9e3eb8a624e5db1b1e2ba46368b75adb`. With Poppler’s `pdfimages`, Pillow, SciPy, NumPy and Polars installed, run `python coarse_plate.py /path/to/S5.pdf`. Run `python ground.py` for the measured speed percentiles, then `python plate_encounters.py`. The first script writes all three mask thresholds into one catalog. Select exactly one threshold per analysis.

[Return to the Sakurajima study](index.md) · [Download the scripts and regenerate the tables](replay.md)

# Reproduce the cloud cycles and check the droplet counts

The [cloud-cycle study](index.md) finds a tie with whole classes and a gain of 4.25 droplets per cm³ with interpolation in the published reversal case. The checks below separate the paper’s grid scale, the response to changing updrafts and the composition of the surviving particles.

## One class held 21–23 particles per cm³

[Romakkaniemi, Kokkola, Lehtinen and Laaksonen (2006)](https://acp.copernicus.org/articles/6/1627/2006/) give the continental modes in Table 1 and the counts in Table 3. We use the table’s third speed of 0.1 m/s where the adjacent text says 1 m/s. The article carries a [CC BY-NC-SA 2.5 licence](https://creativecommons.org/licenses/by-nc-sa/2.5/). The archive contains our calculations. Consult the original for the published table and curves.

We read initial dry diameters of about 54 and 242 nm at classes 40 and 65 in Figure 6. With equal spacing in log diameter, the step is ln(242/54)/25 ≈ 0.060. Class 50 centers on 98.4 nm, consistent with the direct reading of about 98 nm. Integrating the three lognormal number distributions half a step either side gives 22.19 cm⁻³. Moving each endpoint independently by ±2 nm gives 21.27–23.14 cm⁻³. This range describes reading sensitivity only.

The replay uses 60 central classes from 35 to 260 nm with 14 more on either side. At 33 central classes the log step is 0.0608. At 160 it is 0.0125. We shift the edges by 0 through 7/8 of one step and integrate particle number and volume again. The cutoff correction interpolates in log wet diameter between adjacent class centers.

## Sulfate production agreed more closely than droplet counts

We start at 285 K, 900 hPa and 90% relative humidity. After an hour at rest, the parcel rises and descends three times, to about 100 m above saturation for increasing speeds and 150 m for decreasing speeds. Initial particles contain equal masses of insoluble material and ammonium sulfate. We compare 0 and 1 ppb HNO₃, with and without 2 ppb SO₂ and 0.5 ppb H₂O₂. These runs exclude collisions and ozone. Across all 24 table entries the largest relative count error is about 17%.

To reproduce the [slowing sequence](index.md#the-published-third-cloud-lost-about-one-size-class-of-droplets), open `anchor.csv` in the [figure archive](../../../../website/public/study-data/romakkaniemi-cloud-cycles/figure-data.zip). Select `order = falling` and `so2 = 2`. Within each `cycle`, pair the two `hno3` values. For cycle 3, the interpolated count `n` rises from 264.957 to 269.202 cm⁻³ as nitric acid rises from 0 to 1 ppb. The `whole` column reads 264.894 cm⁻³ for both. Switching columns changes how we count the same trajectories.

To check sulfate production, follow **one** nitric acid level across cycles. In the 0 ppb run, `made_ppt` rises from 144.47 to 422.78 ppt. Subtract the first total from the second to get the 278.3 ppt produced during cycle 2.

The study solver exchanges water, nitric acid and ammonia with a finite gas supply. It uses κ of 0.61 for sulfate and 0.67 for nitrate. Peroxide and ozone oxidize dissolved sulfur dioxide between exchange steps. Ozone stays fixed where enabled. Collisions transfer material to the larger class at its mean composition. The parcel excludes mixing, drizzle and metal-catalyzed oxidation. Against Particula’s water-only CPU reference, maximum relative wet diameter errors were 0.101% at 0.2 m/s and 0.049% at 1 m/s. That check covers water growth only.

## The 49 parcels passed a separate first-cloud screen

The broad design uses 512 scrambled Sobol points (seed 19). The screen uses 1,536 other points (seed 77), narrower particle and updraft ranges and the same assumed starting pressure of 940 hPa. Both use 16 coordinates. The [design code](../../../../studies/romakkaniemi-cloud-cycles/ensemble.py) records all ranges, including mode radii in nm and numbers per cm³. We convert cloud-water concentrations in µmol/L to approximate ppb using 0.002 g/m³ of liquid per metre of depth and the molar density of air. Initial gas ammonia is the excess above particle ammonium, bounded below by zero.

We screen at 48 central classes after 600 s at rest without collisions. The limits combine three summaries from one campaign.

| First cloud with nitric acid | Range used | Source |
| --- | ---: | --- |
| Droplets per cm³ of cloudy air | 152–272 | [Schneider et al. (2017)](https://doi.org/10.5194/acp-17-1571-2017) |
| Cloud-water pH | 3.6–5.3 | [van Pinxteren et al. (2016)](https://doi.org/10.5194/acp-16-3185-2016) |
| Sulfate increase relative to initial sulfate | 23–72% | [Harris et al. (2014), event 11.3](https://doi.org/10.5194/acp-14-4219-2014) |

The model estimates pH as the negative base-ten logarithm of the water-weighted mean hydrogen ion molality across all wet classes, including particles below the droplet cutoff. This proxy differs from the activity in a collected cloud-water sample. The oxidation calculation includes dissolved sulfur(IV) species, but the charge balance omits their ions. That simplification matters most when interpreting ozone oxidation, which is sensitive to acidity.

The field sulfate estimate concerns fine mixed particles. The screen uses total modeled sulfate growth as a proxy. The later uptake measurements support gas transfer in a hill cloud but cannot verify the simulated repeated cycles. The 49 selected cases need not meet every limit after refinement.

Full runs start with an hour at rest and include collisions at a dissipation rate of 0.001 m²/s³. The broad grid has 48 central classes from 40 to 300 nm plus eight per side. The selected grid doubles both counts. We use the actual speed ratios without a lower speed limit. Among 15 broad cases chosen for refinement, the same 14 losses exceeded 3% with twice the classes, a half-class shift on that finer grid, and separately with halved chemistry intervals and a threefold tighter integration tolerance.

Restarts keep sulfate, insoluble material, particle number, water and ammonia gas from the chosen history. Removing nitrate subtracts up to one mole of ammonium per mole of nitrate from each class. The gas-only removal leaves particle nitrate free to evaporate. The last-cloud-only treatment adds the original nitric acid dose to an acid-free history. Relative to the continuous calculation, restarting with everything retained changed the response by at most 0.64 percentage points at full speed and 3.42 at quarter speed.

In the nitrate-free restarts, ammonium and gas ammonia have no direct term in the water growth law. Water activity depends on sulfate and nitrate, and the dry volume also includes insoluble material. To compare removals, divide the difference between two treated counts by the same acid-free restart count for that history and speed. For the four-speed sensitivity, instead average counts over speeds separately for each treatment and use the acid-free mean as the denominator. The [archive checks](../../../../studies/romakkaniemi-cloud-cycles/check.py) reproduce both calculations.

## Updating acidity selected the same 49 of 1,536 parcels

The original solver carries hydrogen ion molality from the start of the last accepted exchange substep into oxidation and the reported pH. We repeated the entire first-cloud screen, recomputing speciation just before oxidation and again at output after chemistry and collisions. Only the pH criterion admitted additional cases. Compare the sets of parcel IDs, since equal totals alone could hide substitutions.

| Criterion | Original passes | Updated passes | IDs added | IDs lost |
| --- | ---: | ---: | ---: | ---: |
| Droplet concentration | 265 | 265 | 0 | 0 |
| pH | 729 | 733 | 4 | 0 |
| Sulfate growth | 346 | 346 | 0 | 0 |
| All three together | 49 | 49 | 0 | 0 |

The four parcels that entered the pH range (IDs 27, 227, 368 and 393) all exceeded 272 droplets per cm³. Across all cases the median absolute pH change was 0.00029 and the largest was 0.093. Among the 49 selected cases the largest shift was 0.015. The choice of histories therefore survives this change. The four-speed and removal comparisons still use the original trajectories. This first-cloud test cannot establish how much each later droplet count would change under refreshed chemistry.

The updated calculation gave +4.26 droplets per cm³ in the slowing Table 3 case. In broad cases 10, 203 and 263, all three fourth-cloud differences changed by less than 0.001 droplet per cm³ and retained their original classifications. To repeat these checks from the repository root, run the following commands with the environment described below.

```bash
python studies/romakkaniemi-cloud-cycles/replay.py endpoint-screen screen --endpoint-acidity
python studies/romakkaniemi-cloud-cycles/replay.py endpoint-pairs broad anchor --endpoint-acidity --ids 10 203 263
```

## Redraw the figures offline

Use the repository root with Particula and its data dependencies installed. The [plot script](../../../../studies/romakkaniemi-cloud-cycles/replot.py) reads the [figure archive](../../../../website/public/study-data/romakkaniemi-cloud-cycles/figure-data.zip) directly. The second command compares both denominators. The third checks the class integral, the screen and the paired results.

```bash
python studies/romakkaniemi-cloud-cycles/replot.py
python docs/studies/literature/romakkaniemi-cloud-cycles/compare.py
python studies/romakkaniemi-cloud-cycles/check.py
```

The archive SHA-256 is **f7c9e821d733fffbef06612f8d07d1ce4ea65b33026b4bfbba05983f57f00825**. In the CSVs, id is the zero-based Sobol index within each design. Use ratio (fourth speed divided by earlier speed) and treatment or test to distinguish repeats. Speeds are in m/s. Suffixes _0 and _1 denote without and with nitric acid.

- **anchor** records cycles, initial gases in ppb, interpolated and whole counts and cumulative sulfate in ppt. Subtract successive totals for production per cloud. **class** gives the nine diameter readings and derived populations. **edges33** and **edges160** give paired count differences. **native** checks water growth.
- **broad** records droplet counts n1–n4 above 2 µm wet diameter and all survivors tot4 per cm³ of starting air, peak supersaturation smax4 in percent and cumulative fractional sulfate growth gain3. **off** and **refine** repeat selected pairs.
- **screen** and **endpoint-screen** give original and updated in-cloud counts, pH and fractional sulfate growth. Join on id using all 1,536 rows. **endpoint-anchor** and **endpoint-broad** give the corresponding updated Table 3 replay and three four-cloud checks. The two **boundary** files describe the original slowing sequence with 0 or 1 ppb of nitric acid.
- **matched** contains the four final speeds and counts, with first-cloud pH. **retain** gives restarted counts per cm³ of restart air. Compute 100 × (treated / control − 1) before taking medians. Always match the design, parcel and speed.

## Repeat the physics

The [CPU driver](../../../../studies/romakkaniemi-cloud-cycles/replay.py) compiles the adjacent C++ solver in temporary storage with GNU C++ and OpenMP. Use a fresh output directory for each command. The working environment used Python 3.12, NumPy 2.3.4, SciPy 1.16.2, Polars 2.2.0 and Matplotlib 3.10.7. Use the source checkout for the internal water reference. Allow minutes for the first command and hours for the complete ensembles. Native compiler optimizations can change low-order digits.

```bash
export THREADS=4
python studies/romakkaniemi-cloud-cycles/replay.py paper anchor native edges33 edges160
python studies/romakkaniemi-cloud-cycles/replay.py sample broad --ids 10 203 263
python studies/romakkaniemi-cloud-cycles/replay.py cycles broad off fine shift step
python studies/romakkaniemi-cloud-cycles/replay.py selected screen matched retain
```

The anchor command also writes two boundary tables with initial diameter, class population, sulfate per particle and dry diameter after two cycles, and wet diameter at the third cloud top. Align rows by initial diameter. For the class starting at 97.01 nm, the sulfate amounts were 3.741 × 10⁻¹⁷ mol per particle without nitric acid and 3.276 × 10⁻¹⁷ with it. The adjacent 93.82 nm class reached 1.32 and 1.56 µm wet diameter, respectively. These classes bracket the count cutoff on this grid. They do not map one to one onto the original authors’ bins. The solver checks nitrate and ammonia across both phases, insoluble volume, and sulfate production against sulfur dioxide consumption per kilogram of dry air at every saved time.

The sample includes a clear reversal, a small decline above half speed and the highest speed ratio with a loss over 3%. The last two commands regenerate the full designs. The selected runs use archived IDs so changes to the screen can be checked independently. Compare the IDs passing all three inclusive ranges with the unique IDs in the matched table before interpreting a new run.

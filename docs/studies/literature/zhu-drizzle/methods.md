# What the two drizzle calculations measure

The archive tests the shape and timing of one falling layer. We then asked how the duration of contact between two layers changes the water that drizzle collects. The two-layer simulations and workstation timings are our extensions.

## The cloud peak was half the expected cell average

We used the uniform grid from [Zhu et al., Figures 4–5](https://gmd.copernicus.org/articles/19/11729/2026/#F4). We read the cloud and drizzle NetCDF files and mass workbook from [Zhu’s archive](https://doi.org/10.5281/zenodo.19373048), reversed the height axis and normalized each case by its initial column mass. The archive refers to the preprint. To check it against the final figures we required a ten-hour cloud peak between 27% and 33% of its initial value and a two-hour drizzle remainder between 43% and 51%. Both passed. These ranges allow for reading plotted lines. The workbook and density field give the same normalized shape to within 10⁻¹³. A constant scale difference of about 0.013% remains unexplained. Each case populated 48 bins with a common speed and profile. The figure labels describe nominal radii. We used two discrete starting radii for the new collection tests.

Even a layer that keeps its shape can occupy two grid cells. In ten hours
the cloud drops fall 0.015 m/s × 36,000 s = 540 m. The original layer
between 2,000 and 2,100 m now spans 1,460–1,560 m. It fills 40 m of the
lower cell and 60 m of the upper one. Averaging over each 100 m cell
therefore gives a peak of 60% of the initial concentration.

The grid assigns those mass fractions to cell centers at 1,450 and
1,550 m. Their weighted mean is 1,510 m, and the spread is
$\sqrt{0.4(60)^2 + 0.6(40)^2}$ ≈ 49 m. This spread arises from the
grid alone. To see how much further the simulated cloud spread, compare
`projected` with `archive` for `cloud` at 36,000 s in
[`results/moments.csv`](../../../../website/public/study-data/zhu-drizzle/figure-data.zip).
The archived peak is half the sharp layer’s peak even though almost all
the mass remains aloft.

| Cloud after ten hours at 0.015 m/s | Mean fall (m) | Spread (m) | Peak relative to initial |
|---|---:|---:|---:|
| Sharp layer on 100 m grid | 540 | 49 | 60% |
| Zhu archive | 523 | 115 | 30% |
| First-order implicit upwind | 540 | 243 | 17% |

Our independent upwind calculation adds the old cell mass to the new mass in the cell above multiplied by the Courant number, then divides by one plus that number. The Courant number is fall distance per step divided by cell depth. With no inflow and an absorbing bottom, the largest summed absolute cell difference from the drizzle archive through five hours was 0.059% of initial mass at a Courant number of 1.8. For cloud drops at 0.09 it reached 88% over the archived run. Agreement for drizzle cannot identify the transport scheme in every regime.

We counted drizzle lost through the bottom as arrived. Interpolation gave 69.7, 118.1 and 178.1 minutes at 10%, 50% and 90% loss. The exact 10–90% width is 80 m divided by 0.30 m/s. Refining our upwind calculation to 12.5 m and 75 s narrowed the width to 38.4 minutes. This refinement belongs to the independent calculation.

## A smaller timestep could reverse the collection error

We built the public [CARMA v4.11 atmosphere module](https://github.com/ESCOMP/CARMA/tree/755e2371766db0bc6d517f97c045391a15a20cfc) and [base model](https://github.com/ESCOMP/CARMA_base/tree/7b12e0cce0f83de0c55682d20c64222cc339dfce) with our own column driver. We could not establish that this code exactly matches the paper’s [deposit](https://doi.org/10.25810/SNMH-NW73) or executable. We did not run CESM.

The 0–3 km column has a standard atmosphere, no inflow, removal at the ground and no mixing or evaporation. The cloud occupies 2,000–2,100 m. The three drizzle layers have bases at 1,900, 2,000 and 2,100 m. Drops have density 1,000 kg/m³. The 19 bin centers start at 10 µm radius. The adjacent mass ratio is 125 raised to the power 1/7, placing 50 µm in bin 8. We sum the mass changes in bins 8 and up between the post-transport state and the end of each coagulation step. This counts growth even when a collector later leaves the column.

In the [main comparison](index.md), CARMA computed all collisions and fall speeds. To isolate contact time, we also fixed the speeds at 0.015 and 0.30 m/s. Only cloud–collector pairs could collide. Their constant kernel was π times (60 µm)² times 0.285 m/s, or 3.2233 × 10⁻⁹ m³/s, with unit collection efficiency.

| Controlled case on the 100 m grid | Inside (mg/m²) | Above (mg/m²) |
|---|---:|---:|
| 600 s | 51.09 | 50.09 |
| 300 s | 6.48 | 47.11 |
| 60 s | 33.78 | 47.33 |
| Continuous crossing with depletion | 23.68 | 47.35 |

Collection follows transport in this version. A long step can move the layers apart before collection acts. Numerical spreading can also prolong contact. Allocation to bins can change collector number. We cannot separate these contributions from the sign change alone. For the continuous values, the fraction of targets remaining after crossing a collector layer of depth x is the exponential of −1,000 π (60 × 10⁻⁶)² x, with x in meters. We averaged the loss over x from 0 to 100 m for the joint release.

The [paired tables](../../../../website/public/study-data/zhu-drizzle/figure-data.zip) identify the prescribed case as mode 1 and the native case as mode 2. Modes 0 and 3 disable collisions and retain only native cross collisions, respectively. Use zero wind, seed bin 8, efficiency multiplier 1 and no extra bins for the tables here. A uniform upward speed w reduces each downward speed by w. It cancels from the geometric relative speed. The tables also include the sensitivity to this translation on the grid.

## A statistical collector could catch several drops in a single update

One collector in a column of area 10⁻⁵ m² traverses 100,000 cloud drops over 100 m. We used 1,024 independent paths. Each 0.1 m slice initially contained 100 identical cloud drops. Particula’s full-pair statistical solver held them in one cohort and the collector in another. The individual-drop solver used unit counts. Our driver refreshed each slice and carried the collector forward. It directly updated private device arrays for the prescribed motion. Particula selected collisions and updated mass and counts.

At 275 K and 80 kPa the slip-corrected Stokes speeds were 0.01275 and 0.31641 m/s. See [measured water-drop speeds](../drizzle-settling/index.md) for the limits of the speed law. At fixed radius, multiplying the gravitational kernel by crossing time cancels relative speed. We used the same initial residence time of 0.329318 s across paths and scaled each box volume by current divided by initial relative speed. This preserves the rate exposure at entry. Within a statistical call the growing drop’s rate can change while its allotted time stays fixed.

The continuous calculation follows the probability of having caught j drops after traveling distance x. Each capture advances j by one. Its rate per meter is 10⁸ times the cross section π(r + 10 µm)², with dimensions converted to meters. The growing radius is 10 µm times the cube root of (125 + j). For fixed radius we use j = 0 in the cross section. This single-collector reference neglects competition and differs slightly from the depletion calculation above. Co-release averages accumulated gain over distance. A start below has zero contact by construction.

| Growing collector, full crossing | One call per slice | Six calls per slice |
|---|---:|---:|
| Individual drops (mg/m²) | 55.54 | 59.47 |
| Statistical particles (mg/m²) | 60.06 | 59.92 |

The reference is 59.86 mg/m². The six-call individual-drop result had a 95% sampling interval of 59.10–59.84 mg/m², narrowly below the reference. Meeting the 3% screen leaves room for a systematic difference. Growth with six individual-drop calls was an exploratory addition. The shorter updates retained surviving targets within each slice.

In the radius-reset case, 6,064 of 1,024,000 statistical calls contained multiple captures. Summing only the first capture in each call reduced the full-crossing gain from 47.43 to 44.85 mg/m². This check uses the same histories. It isolates repeat events when every slice starts fresh. It would miss feedback on later collisions if growth carried forward.

## Replay and data

The [figure tables](../../../../website/public/study-data/zhu-drizzle/figure-data.zip) include the profiles, arrival estimates, grid refinements, paired CARMA results, statistical and resolved means with sampling intervals, and raw timing trials. From the repository root, run [the plot script](../../../../studies/zhu-drizzle/replot.py) with Polars, NumPy and Matplotlib to recreate the settling figure from the tables. Run `python -m scripts.render_literature_tocs zhu-drizzle` to rebuild the gallery illustration.

The [replay ZIP](../../../../website/public/study-data/zhu-drizzle/replay.zip) includes the drivers, checksums, reference histories, run keys and download script. Extract it to a writable directory. Use [Particula 0.5.0 source](https://github.com/uncscode/particula/tree/8b1b9dfdd46348a1e9b5161d1df0f34d590825d1) with Python 3.12, NumPy 2.3.4, SciPy 1.16.2, Polars 1.32.0, openpyxl 3.1.5 and Warp 1.11.1. Set ROOT to the checkout and PY to the interpreter. The first two commands retrieve the authors’ archive as needed. The columns and timing commands require GNU Fortran, LAPACK and BLAS. The last three commands require a CUDA device.

```bash
sha256sum -c SHA256SUMS
bash reproduce.sh archive
bash reproduce.sh columns
bash reproduce.sh resolved
bash reproduce.sh particles
bash reproduce.sh timing
```

Each command writes to its own directory under `recomputed`. The particle and timing checks use saved baseline histories for comparison. The [timing page](timing.md) explains which costs enter the measured times.

# Reproduce the Oʻahu sea-salt comparison

The [main study](index.md) compares three starting heights for water uptake. The [paired calculation](onset.py) reads the individual cloud outcomes and redraws the figure on a CPU. The full replay below regenerates the outcomes with a CUDA climb and CPU cloud model.

## Check the result without a GPU

Install Particula with its data dependencies, download the full ZIP from the [example page](onset.py) and extract it. Keep the inner [source-data.zip](../../../../website/public/study-data/oahu-salt/source-data.zip) compressed beside the script.

```bash
python -m pip install 'particula[data]==0.6.0'
python example.py
```

In a source checkout, run `python docs/studies/literature/oahu-salt/onset.py` instead. The script checks the Figure 4 fall speed, counts the large arrivals, verifies the liquid budget and estimates paired intervals with seed 32761. Expect time changes of −32.50 and −56.02 seconds in the fixed-position calculation. Both active-only mass intervals span zero. The script draws the timing and mass figure without recomputing trajectories. Run with `MPLBACKEND=Agg python example.py` to save `drizzle.png` in the working directory instead of opening a plot window.

## Two records constrain different parts of the calculation

Katherine Ackerman and Alison Nugent’s [Sea Salt Aerosol Datasets, version 1.0](https://doi.org/10.5281/zenodo.10052135) accompany [Ackerman, Nugent and Taing (2023)](https://doi.org/10.5194/acp-23-13735-2023). We redistribute two unchanged CSVs under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The other two tables contain derived simulations. The checksums below are the archive’s MD5 values.

| File | Contents | MD5 |
| --- | --- | --- |
| `plt4_data.csv` | 22 August 2019 profile, altitude in m, humidity in %, temperature in °C, pressure in hPa and modeled radii and speeds | `c0a3f74b83944fa20bc005284ceb4b9e` |
| `plt10_cst_data.csv` | 15 August 2019 coastal impaction slides, dry bin centres in µm and concentrations per m³ | `4c1b5ce1aade1b9f99e12162052c52af` |

The smooth Figure 4 profile covers 0–1,021 m. None of the coastal spectra overlap that date. Of 15 slides, 12 at 90–364 m passed the 80 m height screen. They came from three groups of four slides. We retained dry radii from 2.8 µm upward and averaged each bin equally across slides, with zero weight beyond each measured range. The column `bin_conc` gives counts per bin. Multiplying by five would convert to density per micrometre for the 0.2 µm spacing. We sum the bin counts in integer thousandths before dividing by the number of slides. This makes the result independent of the order of floating-point additions. The 49 occupied dry sizes plus one zero-weight 12.2 µm check represent a mean of 9,667 particles and 5.482 µg dry salt per m³. The assumed 10 m release is a model boundary. The slides sampled higher air and do not determine the emission flux.

## Read the two simulation tables

In both tables, divide `wind` by 100 for the mean subcloud wind in m/s. The codes 22 and 40 have time limits of two hours and one hour respectively. Level 0 tracks uptake from release. Levels 850 and 1021 give the altitude in metres of the switch from equilibrium. Level −1 omits the salt population.

- `arrivals.csv` gives all cores and those at wet radii of at least 40 or 50 µm per starting m³ at first arrival.
- `clouds.csv` has one row per wind, mode, seed and level. Pair by seed within wind and mode. The columns `onset` and `onset_mass` give seconds to one drop or 0.01 mg liquid per initial m³ at wet radius ≥50 µm. A blank means the threshold was never reached during 900 s. Liquid columns ending in `_mg` give mg per initial m³. The suspended, moving-bottom and size-cutoff contributions sum to the total.

To check the sign of the timing change, select `mode = mix`, `wind = 40` and `seed = 100` in `clouds.csv`. Read `onset` at levels 1021 and 0. The 29 m shortcut reached the count threshold at 51.5 s and uptake from release at 104.0 s. For this seed the change was 51.5 − 104.0 = −52.5 s, an advance of 52.5 seconds. Level 850 tests the longer 200 m growth interval. Leave it out of this pair.

Repeat the subtraction within each of the 32 seeds at that wind and mode. The mean is −56.02 s, shown as −56.0 s on the plot and 56.0 seconds earlier in the [study table](index.md). Using `onset_mass` instead answers when the drops carried the specified liquid mass, a different question even for the same seed.

The [method comparisons](methods.md) use `forced`, `vapor`, `closed`, `gust` and `mix` in order of increasing coupling. Mode `native` repeats the mixed cloud with Particula’s active-only sampler. The other modes test efficiency (`half`), time step (`temporal`), number of representatives (`spatial`), both refinements (`both`), common arrivals (`common`), salt dilution (`diluted`), background drops per cm³ (`N25`, `N100`) and removal radius in µm (`exit70`, `exit100`).

## Rebuild the two wind ensembles and the 2,160 cloud trajectories

Use a checkout containing the [study scripts and case list](https://github.com/uncscode/particula/tree/main/studies/oahu-salt). We used Particula 0.6.0 at [e8110cd](https://github.com/uncscode/particula/tree/e8110cdd09c4dca65e352743664aaa827773729c) for the original calculations and [ef25c19](https://github.com/uncscode/particula/tree/ef25c19aa194b22ab63030b2ac3704965a730f20) for the publication replay. The cloud code calls [private super-droplet routines](https://github.com/uncscode/particula/blob/ef25c19aa194b22ab63030b2ac3704965a730f20/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py) whose interface may change. The study supplies its own layer thermodynamics, efficiency and CUDA solver. The CUDA solver uses Particula’s atmospheric coefficients. The cloud stage runs gravitational collection on the CPU.

We used Python 3.12.12, NumPy 2.3.4, SciPy 1.16.2, Polars 2.2.0 and Matplotlib 3.10.7 on Linux. For the 2,457,600 subcloud trajectories we used CUDA 13.5 and an NVIDIA GeForce RTX 5060 on device 0. Set the architecture flag for your card. Run from the checkout root in an environment with Python assertions enabled.

```bash
python -m pip install 'particula[data]==0.6.0' numpy==2.3.4 scipy==1.16.2 polars==2.2.0 matplotlib==3.10.7
study="$PWD/studies/oahu-salt"
archive="$PWD/website/public/study-data/oahu-salt/source-data.zip"
example="$PWD/docs/studies/literature/oahu-salt/onset.py"
work=$(mktemp -d)
cd "$work"
mkdir results
unzip "$archive" 'plt*.csv' -d inputs
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=2
export LIB="$work/model.so"
nvcc -arch=sm_120 -O3 -shared -Xcompiler -fPIC "$study/model.cu" -o "$LIB"
python "$study/reference.py"
python "$study/entries.py"
python "$study/cloud_sdm.py"
python "$study/package.py"
cp "$example" example.py
python example.py
```

The work directory retains the rebuilt archive, Figure 4 check, entry arrays, method citations and cloud histories at one-minute intervals. The simulation checks both thresholds at every step. The last command reads the rebuilt archive beside the copied example. Compare the two CSV members with the published tables before interpreting any differences. Floating-point changes near a collision or size threshold can change individual stochastic trajectories.

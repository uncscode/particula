# How the drizzle forecasts were trained and tested

The [drizzle exploration](index.md) tests whether carrying a reduced collection rate forward improves a forecast of water crossing cloud base.
We issue the forecast ten minutes after releasing a layer of large drops, which we call collectors.
The event occurs if the collectors deliver at least 1 g/m² of liquid water across cloud base during the next hour.
This threshold defines a simulated event and has no observational calibration in this study.

## Paired clouds start with the same drops

Each of four test sets contains 512 pairs in each of two background droplet concentration ranges.
Both clouds in a pair share the conditions below.
We train and tune the forecasts only in the lower concentration range, so the higher range tests extrapolation.

| Quantity | Distribution or value |
|---|---|
| Background liquid water | Uniform from 0.16 to 0.47 g/m³ |
| Background number concentration | Log-uniform from 55 to 240 or 300 to 650 droplets/cm³ |
| Water in tagged collectors | Log-uniform from 0.0015 to 0.012 g/m³ |
| Initial collector diameter | Uniform from 53 to 65 µm, with a 50% chance of adding a uniform 13 to 28 µm |
| Initial heights above cloud base | Uniform over a 200 m layer centered at a height drawn uniformly from 320 to 660 m |
| Temperature and air density | 263.15 K and 1.2 kg/m³ |

All drops are liquid spheres of density 1,000 kg/m³. Each cloud starts with one background diameter and one collector diameter. Dividing the water content of each population by its number concentration gives the mass per drop. We use this relationship to infer background diameter and collector number concentration.

Particula supplies terminal speeds with sphere drag, a slip factor of one and Sutherland air viscosity. We interpolate speeds on a 0.25 µm diameter grid. The [settling comparison](../../literature/drizzle-settling/index.md) shows why uncertainty in the speeds of the smallest collectors matters.

## Recovery changes the collision frequency

For collector diameter $D$, background diameter $b$ and background number $N$, the collision frequency in s⁻¹ is

$$
\lambda = f N \frac{\pi}{4}(D+b)^2 |v(D)-v(b)| E(b/D,D/2).
$$

In the geometric and velocity terms, use diameters in metres, fall speeds $v$ in m/s and number concentration in m⁻³. The efficiency $E$ uses the smaller-to-larger radius ratio and collector radius in micrometres. We interpolate linearly in both coordinates, hold the edge values outside the grid and retain efficiencies above one.

The [source table](../../../../website/public/study-data/drizzle-memory/source-data.zip) contains the numeric grid from [Hall (1980), Table 1, p. 2492](https://journals.ametsoc.org/downloadpdf/journals/atsc/37/11/1520-0469_1980_037_2486_admmwa_2_0_co_2.pdf#page=7). We checked all 220 entries against the publisher’s indexed table text. We could not check the typeset page image. The archive contains our transcription of numerical values only. The article remains subject to the publisher’s terms. The first CSV column gives the radius ratio. The other headers give collector radii in µm.

The multiplier $f$ equals one for the reference population. For its partner we set $f=0.25$ for ten minutes, then restore it to one at a delay of 0 to 60 minutes after the forecast, in five-minute steps. We impose this reduction without assigning a physical cause. The frequency still changes as the collector grows.

In a separate experiment, recovery depends on distance. The multiplier $f$ rises linearly from 0.25 to one over the first 250 m of descent after we issue the forecast. A collector can reach cloud base before full recovery.

The cloud continuously replaces captured droplets. We check that initial collector water plus captured water equals the sum of water still aloft and water delivered across cloud base. We omit air motion in transport, evaporation, collisions between collectors, breakup and ice. These choices isolate collection by existing drops. They leave the origins of drizzle and its survival below cloud base unresolved.

## Training uses continuous growth and testing uses discrete collisions

The training solver replaces discrete captures with continuous mass growth at the expected rate. It advances mass and distance by midpoint steps of ten seconds. The test solver integrates the collision frequency over time until the integral reaches a random threshold drawn from a unit exponential distribution. Each collision adds one background droplet and resets the integral with a new threshold. Both solvers use the same fall speeds and collision efficiencies.

For each test population, we average the water delivered over 2,048 simulated collision paths. For each path we integrate over the uniform distribution of starting heights and stop counting growth for water that has already crossed the base. We reuse the random draws across delays and check that the histories agree up to forecast time. No tagged water has crossed by that time.

## Radar spectra inform training only

Each of 100 fits uses 768 new pairs for training and 256 for tuning.
We keep the test clouds fixed.
Simulated radar spectra help us construct training outcomes.
When we test the forecasts, the only inputs are cloud conditions, release height and noisy indicators of the collectors’ history.

### Simulate five spectra per cloud

We sample at 150-second intervals from release through forecast time.
Each population contributes power proportional to its number concentration times the sixth power of its diameter.
We distribute the power over 48 velocity bins from −0.6 to 1 m/s.

At each time, both populations share a Gaussian velocity shift with standard deviation 0.045 m/s.
The Gaussian spectral width ranges from 0.065 to 0.19 m/s.
We add a total noise floor of 0.0001 mm⁶/m³ and multiply by gamma-distributed speckle with mean one and shape 30.
Every retrieval uses the true shift, width and background conditions.
Knowing these values makes the retrieval unusually favorable.

### Estimate collector water, number and growth

The physical fit compares templates for both multipliers at initial diameters from 52 to 94 µm in 1 µm steps.
It fits initial collector water by weighted least squares and selects the template with the highest gamma likelihood.

We also use Gaussian kernel regression and an ensemble of three 64-unit neural networks.
Each method predicts the logarithms of collector water content, number concentration and mean water gain per second from all five log spectra and the same auxiliary information.
We split training pairs into four folds, keeping both clouds in a pair together.
We estimate each fold’s quantities with models trained on the other three folds and select model settings using the separate tuning pairs.

### Project two outcomes from each estimate

Collector water and number imply an effective diameter, which we limit to 50–160 µm.
We integrate backward to estimate the distance already fallen, keeping the entire layer above cloud base at forecast time.
One projection assumes normal collection throughout.
The other seeks a multiplier between 0.25 and one that reproduces the estimated ten-minute gain.
It uses that multiplier to reconstruct past descent and project future growth.
Each projection yields a binary outcome for the next hour.

### Predict the event from the same inputs

A Gaussian kernel regression learns each projected outcome from the inputs available at forecast time.
We supply background liquid water, background number concentration and the center height of the release layer.
To represent imperfect knowledge of the collectors, we add independent Gaussian errors to the natural logarithms of initial diameter, initial water content and collection multiplier.
The respective standard deviations are 0.17, 0.38 and 0.75.

The final input estimates cumulative collection.
We divide the water captured in ten minutes by the original background water content to obtain a fraction $c$.
We perturb the log counts at both endpoints independently with Gaussian errors of standard deviation 0.01.
We add the difference between those errors to $-\ln(1-c)$, divide by 0.001 and take the inverse hyperbolic sine.
This diagnostic requires a cumulative collection counter because the cloud replaces captured droplets.

The direct forecasts skip spectral retrieval and projection.
For each recovery delay, we train the same regression on the continuous solver’s binary outcomes.
We either average the 13 probabilities equally, use the prediction for a full hour of suppression or select the actual recovery delay.
Only the last choice requires knowing when collection recovers.

We select a bandwidth and penalty for each target by minimizing the tuning-set Brier score.
For projected targets, we tune against outcomes with the initial multiplier held fixed throughout.
We clip probabilities to the interval from zero to one.

## Cloud sampling and retraining measure different uncertainties

We average squared probability errors across fits before resampling whole test pairs 3,000 times.
Each resample keeps all recovery times and forecasts together.
The 2.5th and 97.5th percentiles bound the 95% interval conditional on the fitted models.
The central 95% of results across individual fits describes variation from retraining and redrawing noisy inputs on the same test clouds.

We define gain as the Brier score without the rate minus the score with it.
The first sustained improvement is the earliest tested delay at which the gain reaches at least 0.01 and remains at or above that margin for every longer delay.
We chose the margin for this experiment.

## Redraw the figures or repeat the calculation

Use a [Particula checkout](https://github.com/uncscode/particula) containing the [study scripts](https://github.com/uncscode/particula/tree/main/studies/drizzle-memory) with Python 3.12 and the data extra. From the repository root, install the dependencies once. The figure command then works offline, with no training or simulation.

```bash
python -m pip install -e '.[data]'
python studies/drizzle-memory/figures.py --out redraw
```

The [figure and score archive](../../../../website/public/study-data/drizzle-memory/figure-data.zip) contains five tables. Scores are mean squared probability errors. In `scores.csv`, each row gives minutes after issue, event count among 8,192 test clouds, scores for each rule and paired interval limits. A suffix of `_rate` adds rate memory. The `exact` columns use true training states. The `gain` intervals subtract the rate score from the corresponding two-moment score. The `vs_average` intervals subtract the rate score from the equally weighted direct score.

- `diagnostics.csv` gives the physical forecast’s gains by concentration range and the number of fits meeting the margin at each delay.
- `retrieval.csv` reports mean absolute retrieval errors in log₁₀ units on training cases.
- `crossings.csv` counts the first sustained improvement for the physical forecast in 3,000 paired resamples and 100 refits. A value of 65 means the gain never stayed at or above the margin through minute 60.
- `ramp.csv` gives event counts and scores for recovery over 250 m of descent.

The direct forecast labeled `persistent` always uses the 60-minute prediction. The `average` forecast weights all delays equally. The `informed` forecast uses the actual delay. For gradual recovery, we score the same fixed forecasts without retraining and omit the informed forecast because there is no single switch time.

For a fresh CPU replay, use a C++17 compiler available as `g++`. The following commands compile the jump solver in temporary storage, generate the four test sets, retrain all forecasts and redraw from the new archive.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=1
python studies/drizzle-memory/replay.py replay
python studies/drizzle-memory/figures.py --archive replay/figure-data.zip --out redraw
```

We used Linux, an AMD Ryzen AI 9 HX 370, GCC 16.2.1, Particula 0.5.0, NumPy 2.3.4, SciPy 1.16.2, Polars 2.2.0 and Matplotlib 3.11.2. Allow roughly 35–40 minutes on one similar CPU core. The offline redraw takes only seconds. The calculation uses panel indices 1–4, training seeds 960001–960100 and bootstrap seed 312. Other streams derive from these indices in the source. C++ standard libraries can transform random draws differently. Compare scores and trends across platforms before comparing files byte for byte.

### Verify the downloads

Compare the SHA-256 hashes of the downloaded archives with these values.

| Archive | SHA-256 |
|---|---|
| `source-data.zip` | `53d07f4c71919d473ead1ae5b3c3b7e879268a637a08a6134549da37d74c5665` |
| `figure-data.zip` | `4b40cb644da45dce4bbfc30b2b350d5a0e40e1114f2c9f491ad89b0dde2eec90` |

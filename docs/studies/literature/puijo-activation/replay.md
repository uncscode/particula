# Data and reproduction for the Puijo cloud analysis

The study follows four clouds in October 2014 and examines 11 October in detail. The accompanying archive contains the published comparison, extracted inputs, selected simulation outputs and a calculation that reproduces the paired uncertainty figure from the saved minute series.

[Download the Puijo study tables and scripts (ZIP)](../../../../website/public/study-data/puijo-activation/puijo-results.zip) · [Main analysis](index.md)

## Reproduce the paired activation result

Extract the archive, open its directory and run the commands below in a Python 3.12 environment with NumPy, Polars and Matplotlib. The script draws 40,000 resamples per block length from the nominal optical calibration. It checks the two original event means and all eight pairs of interval endpoints against the archived Monte Carlo summaries before writing the figure.

```bash
python -m pip install numpy polars matplotlib
python replot.py
```

The script writes `paired.png` and prints “Verified both event means and all eight paired intervals.” You can check the [paired activation figure](variability.md) directly from two tables.

1. In `activation-variability/mode_replay.csv`, select `gain` equal to 1 for the nominal optical calibration. This leaves 184 rows, one per station minute for each of two fitted scenarios. The other gain values reuse the same cloud minutes.
2. Within each row, subtract `high120` from `high150` and multiply by 100 to convert the difference in fractions to percentage points. Average the 92 differences for each `recipe`. Expect zero for sulfate and 5.5 points for glycol.
3. In `activation-variability/monte_carlo.csv`, select `high150_minus_high120` under `metric`, `nominal` under `gain_model` and false under `halves_fixed`. For the 10-minute glycol row, `p025` and `p975` round to 2.9 and 7.9 points. These limits describe resampled event means.

The script uses NumPy’s random generator with seed components 20141011, block length in minutes and zero for unrestricted block placement. Both sizes and both scenarios share block starts.

## Retrieve the original observations

The paired calculation runs offline. To check the observations against the model, run these commands from the extracted directory. Both scripts use only the Python 3.12 standard library.

```bash
python fetch_sources.py event
python observations.py
```

The downloader reads `sources.csv` and caches verified files in `raw/`. It checks available file digests and validates the format of service responses. The second script writes 92 one-minute optical ranges to `raw/tower.csv` and 11 pairs of cloud bases to `raw/ceiling_sites.csv`. The tower median should be 119.5 m. Use the station minute to join the tower series to `visibility/optical_curves.csv` and UTC to compare the two ceiling sites.

Other downloads are optional. Choose any of the following groups. The station files alone exceed 100 MB.

```bash
python fetch_sources.py papers station lidar
python fetch_sources.py terrain weather clock context
```

The first line retrieves the papers and supplement, hourly Puijo spectra and weather, and Cloudnet catalogue responses used to check lidar coverage. The second retrieves National Land Survey of Finland elevation tiles, additional SmartSMEAR and Finnish Meteorological Institute records, clock comparisons and regional background data.

For the regional ascent comparison, `python regional.py` retrieves selected blocks of Copernicus ERA5 pressure velocity from Google’s public ARCO-ERA5 archive. It writes 243 samples to `raw/regional.csv` and requires NumPy, curl and the Blosc 1 shared library.

## Inputs and observation conventions

Väisänen et al. (2016) supplied event means in Table 1 and calculated hourly changes in Figure 5. We transcribed the table and digitized the 26 plotted hours in Figure 5 and the growth curves in Figures 1 and S5. The published hourly points lack identifiers that could tie them to a particular minute. The event-specific inlet records needed to estimate measurement uncertainty would have to come from the investigators. [Article, CC BY 3.0](https://acp.copernicus.org/articles/16/10385/2016/) · [Supplement](https://doi.org/10.5194/acp-16-10385-2016-supplement)

The chemistry tables also include readings from the [Puijo campaign composition study](https://doi.org/10.1080/16000889.2020.1799687).

Joutsensaari and colleagues archived the hourly Puijo spectra and weather. We integrated number per unit log₁₀ dry mobility diameter over 50 bins from 2.9 to 800 nm, weighting hourly averages by their overlap with the event. We aligned the printed hours with the paper and interpreted station time as UTC+2 based on comparison with nearby weather. This gives 18:25–19:56 UTC inclusive. The archive yielded 699 dry particles cm⁻³ on 11 October. Its signed total-minus-interstitial difference over 80–800 nm was 115 cm⁻³. The study uses the authors’ 135 cm⁻³ as the event target because the hourly archive includes samples outside the cloud and the restricted integral uses a different size window. [Puijo archive v1, CC BY 4.0](https://doi.org/10.5281/zenodo.13358529)

Tower visibility and horizontal wind give minute conditions. The Savilahti and airport ceiling reports are relative to local ground. We assigned the closest report within five minutes and tested two timing conventions. The airport serves as a spatial check. [SmartSMEAR station catalogue](https://smear-backend.2.rahtiapp.fi/station/4/table) · [FMI stations](https://en.ilmatieteenlaitos.fi/kuopio-measurement-stations) · [Ascent calculation](ascent.md)

## Locate the evidence for each comparison

| Archive directory | Calculation and saved evidence |
| --- | --- |
| `evidence` | Table 1, Figure 5, campaign growth curves, event inputs and the fixed-peak reconstruction |
| `constraints` | Fits to the eight inlet bins, gains for each original particle group and sensitivity to dry size |
| `chemistry` | Dry mass spectra, growth curves, pinic-acid phase calculations and competing salt models |
| `visibility` and `gap` | Fitted water fractions, optical power, comparisons on the second half and physical perturbations |
| `ceiling-fit` | Ceiling timing comparison, shared and variable mixing fits, two-history solutions and tighter count tolerance |
| `activation-variability` | Minute series, block lengths, calibration sensitivity and separate equilibrium threshold draws |

In the fit tables, `reference` includes the assumed background lift and `neutral_only` uses terrain alone on the final approach. The main sulfate result selects reference, sulfate, RH90, variable and aggregate from `ceiling-fit/lagged-fit/residence.csv`. Select glycol and RH90 in `ceiling-fit/mixed_histories.csv` for the two-history example. The seven chemistry cases specify sulfate by soluble volume. For the plotted chemical size spectra, concentrations refer to the mass of the labeled species per unit log₁₀ dry diameter.

## Numerical checks and scope

The original study runs used Particula source version 0.5.0 at revision `bf12bcff9a9242c29d8924a40b34c1c99c644e4a`, Python 3.12.12, NumPy 2.3.4, SciPy 1.16.2 and Warp 1.11.1. The source checkout took precedence over older installed package metadata. The parcel runs used CPU reference calculations and double-precision CUDA calculations on an NVIDIA GeForce RTX 5060. The dry bins within a parcel shared the same supply of vapor. [Particula revision](https://github.com/uncscode/particula/tree/bf12bcff9a9242c29d8924a40b34c1c99c644e4a)

The fixed-height calculation retained a similar fraction of the droplet gain as we refined the dry sizes, height steps and ascent grid. Each row bounds the 11 October gain over mixtures of ascent speeds that passed the same inlet checks.

| Subdivisions per dry bin | Height steps | Ascent speeds | Extra droplets cm⁻³ | Gain retained |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 1,600 | 81 | 40.5–58.2 | 58.3–70.8% |
| 8 | 3,200 | 81 | 43.4–57.0 | 62.1–69.7% |
| 8 | 3,200 | 199 | 41.9–57.5 | 60.9–70.0% |

For the optical calculation, doubling time and dry-size resolution on eight reference arrivals changed the mean difference between chemical endpoints from 8.68 to 8.50 m at 40% retained water. The nominal replay recovered all four activation fractions in each manuscript scenario to within 0.0000001 in fraction. These checks address numerical stability. The downloadable calculation starts with saved predictions. Regenerating the original cloud trajectories and chemical fits requires the separate research scripts and parcel states.

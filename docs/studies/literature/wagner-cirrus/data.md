# Reproduce the figures and trace the measurements

The pulse figure follows two simulated clouds with the same initial ice water content. At 15 minutes the cloud seeded by freeze-dried particles has less suspended mass and still removes more light from the direct beam. The download contains both time series, the samples bracketing the crossings, digitized particle sizes, transcribed flight-leg measurements and the 15 flight-date comparisons. The full replay retrieves the chamber scans, aircraft records and optical constants from the original archives. [Download the figure and measurement data (ZIP, 5.6 KiB)](../../../../website/public/study-data/wagner-cirrus/figure-data.zip) · [Main study](index.md)

## Redraw the pulse and graphical abstract

Save the archive as `figure-data.zip` and the Python example as `plot.py` in the same directory. Run the following command with Python and Matplotlib to create the two-panel figure on a CPU. The example also accepts `--data` for an archive stored elsewhere. [Plotting example](plot.py)

```sh
python plot.py --data figure-data.zip --output pulse.png
```

| Archive table | Quantity and source |
|---|---|
| `pulse.csv` | The two central dry-air simulations, 41 samples each from 0 to 1,200 s. Columns give coating, time in seconds, suspended ice water content in mg m⁻³ and the fraction of incident direct 804 nm light transmitted. The plotted percentage removed is 100 × (1 − direct fraction). |
| `toc.csv` | The two 900 s samples used for the numbers in the graphical abstract. The drawn crystal symbols illustrate the two size distributions. |
| `crossings.csv`, `crossing-samples.csv` | Three crossover brackets and the ice water, projected area (m² m⁻³) and transmitted fraction of both populations at each distinct bounding time. Mass changes order at 744–746 s, area at 1,056–1,058 s and transmission at 1,058–1,060 s. |

### Check the two markers at 15 minutes

The cloud with less suspended ice removes more light at this point.
Use the two rows at 900 s in `toc.csv`, or select the same time in
`pulse.csv`. Subtract each `direct_fraction` from one before rounding.
Both fractions would round to 1.00 at two decimal places.

| Coating | Suspended ice (mg m⁻³) | Direct fraction transmitted | Direct light removed |
| --- | ---: | ---: | ---: |
| `dried` | 0.02468 | 0.9983147 | 0.1685% |
| `compact` | 0.04468 | 0.9994041 | 0.0596% |

For the dried case, 100 × (1 − 0.9983147) gives 0.1685%. The two
clouds differ by about 0.109 percentage points. A larger transmitted
fraction puts a marker lower on the light-removal plot.

The direct beam traverses a 500 m layer at a solar zenith angle of 45°. The dry air is at 50% relative humidity with respect to ice and replaces half of the layer air over 20 minutes. The pulse figure uses a 0.5 s integration step and a 30 s output interval. A second integration with a 0.25 s step and 2 s outputs brackets the crossings. These are numerical time brackets for the modeled pulse. The 15-minute rows in `toc.csv` also reproduce the graphical abstract with `python studies/wagner-cirrus/toc.py --data figure-data.zip --output toc.svg` from the checkout. [Cloud assumptions and sensitivity](cloud-physics.md)

## Freezing spectra and dry particle sizes used to initialize the clouds

During replay, the preparation step writes `spectra.csv` with the five numeric columns of the four archived 228 K scans in Wagner et al.’s Figure 11a. `coating` identifies the bare zeolite (40 rows), pristine organic coating (43), freeze-dried coating (31) and re-compacted coating (51). `S_ice`, `S_ice_max` and `S_ice_min` are the ice saturation ratio and its experimental bounds. `f_ice` and `df_ice` are the fraction active and its reported uncertainty. All five quantities are dimensionless. `organic-onsets.csv` contains the two pure freeze-dried organic aerosol measurements in the 227–229 K window from Figure 10, including temperature and saturation-ratio uncertainties. The original figure data are available under CC BY 4.0. [Wagner et al., paper](https://doi.org/10.1029/2024JD041576) · [Wagner et al., KIT data archive](https://doi.org/10.35097/e4xhczc6s8ebypv5)

`size.csv` contains the 87 square markers in Figure 2b. We read the centers of the printed vector symbols against the logarithmic mobility-diameter axis and the linear normalized number-per-log-diameter axis. The two columns retain diameter in nm and normalized marker height. Integrating this distribution above a 160 nm division puts 37.5% of particles in the larger mode and gives a 397 nm median within that mode. The authors report about 38% and 400 nm. Moving the division from 140 to 200 nm changes the share from 38.0% to 36.7%. Raw counter counts and uncertainties for individual markers cannot be recovered from this normalized figure. [Source PDF, Figure 2b](https://publikationen.bibliothek.kit.edu/1000175796/155347733) · [Freezing analysis](freezing.md)

## Aircraft measurements of crystal size, ice mass and scattered light

The preparation step downloads the flight archive, checks its fingerprint and writes `paired.csv` with 6,054 unique one-second measurements on 15 dates during the southern and northern INCA Falcon campaigns in 2000. The selection requires measured air temperature of 227.5–228.5 K, polar-nephelometer extinction above 0.05 km⁻¹, and valid positive cloud-probe mass, number and diameter. Dates use DDMMYY and time uses HHMMSS UTC. Read those columns as text to preserve leading zeros. Credit the INCA team, LaMP and DLR for the airborne observations. The archive permits data use and recommends consultation with the investigators. [Original LaMP flight data (ZIP)](https://www.pa.op.dlr.de/inca/data/data/inca_falcon_LaMP-data_2014-10-14.zip) · [INCA fields and data-use information](https://www.pa.op.dlr.de/inca/data/data/README%20for%20INCA%20data%20files_vers4.pdf)

| Columns | Measurement and dependence |
|---|---|
| `np_ext_km_inv`, `np_g` | The polar nephelometer measured the 804 nm scattering pattern. Its extinction in km⁻¹ and its dimensionless angular asymmetry come from the same instrument. |
| `pms_ext_km_inv`, `pms_iwc_g_m3`, `pms_deff_um`, `pms_n_cm3` | Optical particle probes supplied the size-derived extinction, ice water (g m⁻³), effective diameter (µm) and number (cm⁻³). Their effective diameter uses their own mass and extinction. Comparing a mass-and-diameter prediction against `np_ext_km_inv` tests it against a separate instrument. |
| `cvi_n_cm3`, `cvi_iwc_g_m3`, `pms_iwc_5_60_g_m3` | The counterflow virtual impactor sampled a narrower size interval. The last field gives the probe estimate for the nominal 5–60 µm interval. These auxiliary fields retain the archive’s missing and near-zero readings. The documented March 23 comparison applies its own validity cuts. |

`flight-dates.csv` gives each date’s sample count and the paired extinction-prediction errors for the area-based and equal-mass-sphere representations. Log errors use the natural logarithm of the predicted-to-observed ratio. Absolute errors are in km⁻¹. The 15 dates are the units of inference. `flight-legs.csv` separately transcribes the three leg and satellite-box means and standard deviations for the 23 March case. Only the first leg profiled the full cirrus depth. The satellite passed about 30 minutes earlier, and its temperatures describe the retrieval boxes. The 228 K selection above uses the aircraft thermometer. [Gayet et al., instruments and field measurements](https://doi.org/10.1029/2004JD004803) · [González et al., cirrus case](https://doi.org/10.1029/2002JD002535) · [Published leg tables](https://ams.confex.com/ams/pdfpapers/44920.pdf)

The preparation step selects from the source table the values for `index-knots.csv`, which holds the seven tabulated real and imaginary ice refractive indices used in the cloud optics calculation, with wavelengths in µm. The source is the Warren and Brandt compilation for ice at 266 K. The cloud model uses those coefficients at 228 K. [Optical constants table](https://atmos.washington.edu/ice_optical_constants/) · [Warren and Brandt, 2008](https://doi.org/10.1029/2007JD009744)

## Replay the physics and statistical analysis

Unzip the complete source bundle and open `replay/README.md` for the commands. Its `replay/replay.py` driver supports preparing an empty work directory from the ZIP, rerunning the chamber reference, replaying the aircraft comparison and rebuilding the cloud and instrument ensembles. The source guide lists Python packages, Particula revisions and which steps use CUDA. The archive’s SHA-256 is `1f265fa7f5f716ed8cd5ec256fcb10d62d75cba76d948fcdeb85def07084cc41`. [Plotting example with the complete ZIP download](plot.py) · [Experimental design](experiment.md)

# Why Hyytiälä’s ice-crystal burst leaves the yield per breakup uncertain

A stereo camera and radar observed refreezing rain at Hyytiälä on 16 February 2024. The [study](../../docs/studies/literature/hyytiala-ice-burst/index.md) compares the crystal arrivals with the visible broken-pellet halves, the time required for crystals to fall, and the horizontal distance that wind could carry them during descent. The complete example ZIP on the study page includes the calculation source, acquisition manifests and compact figure tables.

## Replot from the published values

Use the repository root, or the root of the extracted example ZIP, with Particula, Matplotlib and NumPy installed. In a source checkout set `PYTHONPATH=.` to select its registered plot styles. The following commands render the three scientific figures and the graphical abstract. The source uses `particula.default` for result plots and `particula.toc` for the three-inch graphical abstract.

```sh
python studies/hyytiala-ice-burst/figures.py
python studies/hyytiala-ice-burst/toc.py
python studies/hyytiala-ice-burst/plot_open_flow.py
```

The original three graphics use [plot-data.zip](../../website/public/study-data/hyytiala-ice-burst/plot-data.zip). Times are UTC minutes since midnight at the **start** of each five-minute bin except for the instantaneous source-time knots. The curves in the arrival plots use bin midpoints.

| Archive member | Source and meaning | Graphic |
| --- | --- | --- |
| ground-flux.csv | Camera-derived downward arrival flux and modeled flux (crystals m⁻² s⁻¹). The two main fits withheld four ten-minute windows. The peak-withheld curve also omits 15:50–16:00 from its calibration. | TOC, burst, footprints |
| release-yield.csv | Fitted visible crystals per inferred breakup pair at 16 source times under three assumed travel-time histories. | Burst, lower panel |
| radar-grid.csv | Horizontal reflectivity (dBZ) sampled from the 15:40 FMI C-band sweep on a 1 km plotting grid. Grid spacing is finer than the beam resolution. Coordinates in kilometres east and north of the camera. | Footprints, map |
| crossings.csv | Modeled crystal and hemisphere crossings of 409 m for 15:55–16:00 arrivals. The locations refer to different crossing times. | Footprints, map |
| radar-echo.csv | Five-minute mean 94 GHz slow cross-polar excess reflectivity (mm⁶ m⁻³) at the gate nearest 409 m, derived from the observed spectra. | Footprints, upper time series |
| peak-distances.csv | Flux-weighted median upwind distances in kilometres for 15:50–16:00 camera arrivals, calculated for each population and wind assumption. | TOC |

The observational series come from numerical archives. No point was digitized from a published graph. The [paper](https://doi.org/10.1038/s43247-025-02953-3), [author measurements](https://doi.org/10.5281/zenodo.17434700), [author plotting notebook](https://doi.org/10.5281/zenodo.17434749), [University of Helsinki radar spectra](https://cloudnet.fmi.fi/instrument/19156417-0f8a-4686-ac5d-9d51f62229d7/raw-files?date=2024-02-16) and [FMI weather radar](https://en.ilmatieteenlaitos.fi/radar-data-on-aws-s3) document the source measurements. The [wind manifest](source/wind-radar/winds/wind-sources.json) identifies the wind and mast products.

## Rebuild from the observations

Follow the [scientific replay](source/README.md) to retrieve the public archives, verify their checksums and reproduce the reductions, trajectory calculations, CUDA inverse fits and wind tests in a separate output directory. Particula conservatively rebins the camera spectra. The study-specific trajectories and automatic-differentiation code use prescribed fall speeds and observed forcing. Their effective yields do not predict breakup microphysics.

After replay, compile the plotted subset from its reconstructed results. This step uses NumPy, SciPy and geographiclib. Supply a new output path to compare it with the reviewed archive. Small differences in the fitted curves are possible across GPU runs.

```sh
python studies/hyytiala-ice-burst/compile_plot_data.py /path/to/replay --output /tmp/rebuilt-hyytiala.zip
python studies/hyytiala-ice-burst/figures.py --archive /tmp/rebuilt-hyytiala.zip --output /tmp/hyytiala-figures
```


## Reproduce the open-boundary source fits

Use the rebased study checkout. The transport requires the Particula spatial-flow implementation at upstream revision `eccb95aad63c07a85516fd0f30d539b82e327072` or its study descendant, with the Python and Warp environment described in [source/README.md](source/README.md). From a clean example ZIP, install Particula from that revision before using the transport scripts. Start with the reconstructed `camera.npz` and `wind-radar/winds/hybrid-wind.npz` produced by the raw-observation replay. The original study reports in that README give the provenance of both inputs. Use the **repository root** or the **extracted download root** as the working directory.

```sh
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1
study=studies/hyytiala-ice-burst
inputs=/path/to/replay
work=/path/to/open-flow-results
python "$study/open_flow.py" --data "$inputs" --output "$work" --case all --device cuda:0
python "$study/fit_open_flow.py" "$inputs" "$work/open-flow.npz" "$work/primary" --plot-zip "$work/open-flow-plot.zip"
python "$study/plot_open_flow.py" --archive "$work/open-flow-plot.zip" --output "$work/open-flow.svg"
```

The [transport script](open_flow.py) compares uniform-wind contact times with an analytic reference, runs the Hyytiälä pilot and writes response matrices and inventories for each event geometry. Particula transports unit releases with fixed settling speeds. Positive downward camera flux before 15:50 UTC determines the speed classes. A study-specific mapping collects first contacts in a 2 km square centered on the camera and tracks all other deposition, export and airborne storage. The two inlet height bands can be selected separately from the same calculation. Horizontal winds continue at their last profile after the observed wind sequence ends. Particle growth, microphysical breakup and wind fluctuations inside a grid cell are outside these calculations.

The [fit script](fit_open_flow.py) derives parent-pair forcing from the downward hemisphere flux, computes two pulses with Warp reverse-mode differentiation and fits five-minute camera arrivals using bounded L-BFGS-B. Each fit uses six timing starts selected from a CPU scan with nonnegative least squares. Numerical differences check the gradient and an independent bounded linear fit checks the two amplitudes. Main fits use source center times between 14:30 and 16:40 UTC and Gaussian standard deviations between 3 and 60 minutes. The backgrounds and pulse amplitudes are nonnegative. The program repeats each comparison with the peak excluded. Its fit and budget JSON files contain the numbers in the [new analysis](../../docs/studies/literature/hyytiala-ice-burst/open-flow.md). Optional generated files may be kept outside the checkout.

To reproduce the geometry comparisons, replace `open-flow.npz` in the fit command with `open-flow-refined.npz`, `open-flow-receptor-refined.npz`, `open-flow-domain.npz`, `open-flow-domain-refined.npz` or `open-flow-wind.npz`, and choose a separate output directory for each. To reproduce the source controls, keep the primary matrix and run once for each of `--inlet boundary_low`, `--inlet boundary_high`, `--asymmetric` and `--persist-parents`. The persistence control uses only hemisphere observations available by 16:40. It extends the 16:10–16:30 source mean through the rest of the run. The asymmetric control fits separate rise and fall times for both source families.

[open-flow-plot.zip](../../website/public/study-data/hyytiala-ice-burst/open-flow-plot.zip) contains one CSV with UTC bin starts and the four displayed ground fluxes in crystals m⁻² s⁻¹. Columns are the measured camera flux and the modeled constant, local-pulse and incoming-patch fluxes. The public download contains the plotted series. The scripts rebuild optimizer outputs and individual trajectory budgets on demand.

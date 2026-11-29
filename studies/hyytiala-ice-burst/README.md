# Why Hyytiälä’s ice-crystal burst leaves the yield per breakup uncertain

A stereo camera and radar observed refreezing rain at Hyytiälä on 16 February 2024. The [study](../../docs/studies/literature/hyytiala-ice-burst/index.md) compares the crystal arrivals with the visible broken-pellet halves, the time required for crystals to fall, and the horizontal distance that wind could carry them during descent. The complete example ZIP on the study page includes the calculation source, acquisition manifests and compact figure tables.

## Replot from the published values

Use the repository root, or the root of the extracted example ZIP, with Particula, Matplotlib and NumPy installed. In a source checkout set `PYTHONPATH=.` to select its registered plot styles. The following commands render the two scientific figures and the graphical abstract. The source uses `particula.default` for result plots and `particula.toc` for the three-inch graphical abstract.

```sh
python studies/hyytiala-ice-burst/figures.py
python studies/hyytiala-ice-burst/toc.py
```

All plotted values fit in [plot-data.zip](../../website/public/study-data/hyytiala-ice-burst/plot-data.zip). Times are UTC minutes since midnight at the **start** of each five-minute bin except for the instantaneous source-time knots. The curves in the arrival plots use bin midpoints.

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

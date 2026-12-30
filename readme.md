# Particula

Particula is a Python library for studying how aerosol particles form, grow,
collide and deposit. Follow particle size and composition through a simulation,
compare predictions with measurements and trace the methods behind a result.

| Research task | Start here |
| --- | --- |
| Select published gas reactions or model particle aging and uptake | [Gas mechanisms and reaction catalog](https://particula.science/guide/processes/gas-chemistry/) · [Resolved particle chemistry](https://particula.science/guide/processes/resolved-chemistry/) |
| Predict aerosol scattering, absorption or the change in reflected sunlight | [Particle optics](https://particula.science/guide/optics/) · [Solar flux through a parcel or column](https://particula.science/guide/optics/#solar-flux-through-a-parcel-or-column) |
| Import counter logs and mobility spectra, compare sampling windows, and replay a calibrated product | [Instrument measurements](https://particula.science/guide/data-model/measurements/) · [Campaign alignment](https://particula.science/guide/data-model/measurement-collections/) · [Calibration and processing](https://particula.science/guide/data-model/measurement-processing/) |

<!-- RECENT_NEWS_START -->
## Recent news

- **Particula 0.6.0** adds [method citations](https://particula.science/guide/getting-started/recording-restart/#preview-citations-from-a-native-cpu-configuration).
  Record which supported calculations contributed to a run and export
  references for the runs you include in a paper.
- Repeat a [CPU simulation from a recipe](https://particula.science/guide/getting-started/simulation-recipes/)
  or [recover a local Compute job](https://particula.science/guide/getting-started/local-compute/).
- Comparing with 0.5.0? Check the changes to
  [condensation rates](https://particula.science/guide/processes/condensation/#vapor-diffusivity-and-the-collision-limit)
  and [discrete coagulation](https://particula.science/guide/processes/coagulation/)
  before reusing saved results.

<!-- RECENT_NEWS_END -->

## Installation

Use Python 3.12 or later. For research with plotting and data tools, run

```bash
python -m pip install "particula[standard]>=0.6.0"
```

For the CPU library alone, use `python -m pip install particula`.
For Warp, choose `particula[standard,gpu]`. See the
[installation guide](https://particula.science/guide/getting-started/installation/)
for other profiles. For Conda, use `conda install -c conda-forge particula`.
The [conda-forge package](https://anaconda.org/conda-forge/particula) has its
own release schedule.

## Documentation

- [Run your first simulation](https://particula.science/guide/getting-started/first-simulation/) or explore the [user guide](https://particula.science/guide/).
- [Browse literature studies](https://particula.science/studies/literature/) for comparisons with published experiments and models.
- [Find runnable studies](https://particula.science/studies/) and the [theory behind the models](https://particula.science/theory/).
- [Explore aerosol topics](https://particula.science/guide/topics/) or look up a function in the [API reference](https://particula.science/api/).
- [Set up Particula Helper](https://particula.science/guide/agent-plugins/) and [choose a science skill](https://particula.science/guide/agent-plugins/#choose-a-science-skill) for your research question.
- [Contribute to Particula](https://particula.science/contribute/CONTRIBUTING/).

## Citation

Please cite the software and the methods you used. With Particula 0.6.0,
you can [collect references for a calculation](https://particula.science/guide/getting-started/recording-restart/#cite-a-gas-viscosity-calculation)
and [export selected runs](https://particula.science/guide/getting-started/recording-restart/#choose-runs-in-a-fresh-python-session)
to Markdown, text, BibTeX or CSL JSON. Review the explanations and gaps
before choosing references for your manuscript.

> Particula [Computer software]. [10.5281/zenodo.6634653](https://doi.org/10.5281/zenodo.6634653)

## License

MIT

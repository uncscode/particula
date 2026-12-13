# Particula

Particula is a Python library for simulating how aerosol particles form, grow,
collide, and deposit. Combine physical processes in a simulation, track how
particle size and composition change, and compare the results with laboratory
measurements and field observations.

| Research task | Start here |
| --- | --- |
| Select published gas reactions or model particle aging and uptake | [Gas mechanisms and reaction catalog](https://particula.science/guide/processes/gas-chemistry/) · [Resolved particle chemistry](https://particula.science/guide/processes/resolved-chemistry/) |
| Predict aerosol scattering, absorption or the change in reflected sunlight | [Particle optics](https://particula.science/guide/optics/) · [Solar flux through a parcel or column](https://particula.science/guide/optics/#solar-flux-through-a-parcel-or-column) |
| Import counter logs and mobility spectra, compare sampling windows, and replay a calibrated product | [Instrument measurements](https://particula.science/guide/data-model/measurements/) · [Campaign alignment](https://particula.science/guide/data-model/measurement-collections/) · [Calibration and processing](https://particula.science/guide/data-model/measurement-processing/) |

<!-- RECENT_NEWS_START -->
## Recent news

- **Particula 0.5.0** introduces [installation profiles](https://particula.science/guide/getting-started/installation/).
  Start with `python -m pip install "particula[standard]>=0.5.0"` for aerosol
  research. Bare installs use the native CPU library. Add `gpu` for Warp.
  The guide includes a 0.4.1 fallback if your package index lacks 0.5.0.

<!-- RECENT_NEWS_END -->

## Installation

Particula requires Python 3.12 or later.

```bash
pip install particula
```

Or install from conda-forge.

```bash
conda install -c conda-forge particula
```

## Documentation

- [Run your first simulation](https://particula.science/guide/getting-started/first-simulation/) or explore the [user guide](https://particula.science/guide/).
- [Browse literature studies](https://particula.science/studies/literature/) for comparisons with published experiments and models.
- [Find runnable studies](https://particula.science/studies/) and the [theory behind the models](https://particula.science/theory/).
- [Explore aerosol topics](https://particula.science/guide/topics/) or look up a function in the [API reference](https://particula.science/api/).
- [Set up Particula Helper](https://particula.science/guide/agent-plugins/) and [choose a science skill](https://particula.science/guide/agent-plugins/#choose-a-science-skill) for your research question.
- [Contribute to Particula](https://particula.science/contribute/CONTRIBUTING/).

## Citation

If you use Particula in your research, please cite:
> Particula [Computer software]. DOI: [10.5281/zenodo.6634653](https://doi.org/10.5281/zenodo.6634653)

## License

MIT

# Particula

Particula is a Python library for simulating how aerosol particles form, grow,
collide, and deposit. Combine physical processes in a simulation, track how
particle size and composition change, and compare the results with laboratory
measurements and field observations.

| Research task | Start here |
| --- | --- |
| Select published gas reactions or model particle aging and uptake | [Gas mechanisms and reaction catalog](https://uncscode.github.io/particula/guide/processes/gas-chemistry/) · [Resolved particle chemistry](https://uncscode.github.io/particula/guide/processes/resolved-chemistry/) |
| Predict aerosol scattering, absorption or the change in reflected sunlight | [Particle optics](https://uncscode.github.io/particula/guide/optics/) · [Solar flux through a parcel or column](https://uncscode.github.io/particula/guide/optics/#solar-flux-through-a-parcel-or-column) |
| Import counter logs and mobility spectra, compare sampling windows, and replay a calibrated product | [Instrument measurements](https://uncscode.github.io/particula/guide/data-model/measurements/) · [Campaign alignment](https://uncscode.github.io/particula/guide/data-model/measurement-collections/) · [Calibration and processing](https://uncscode.github.io/particula/guide/data-model/measurement-processing/) |

<!-- RECENT_NEWS_START -->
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

- [Run your first simulation](https://uncscode.github.io/particula/guide/getting-started/first-simulation/) or explore the [user guide](https://uncscode.github.io/particula/guide/).
- [Browse literature studies](https://uncscode.github.io/particula/studies/literature/) for comparisons with published experiments and models.
- [Find runnable studies](https://uncscode.github.io/particula/studies/) and the [theory behind the models](https://uncscode.github.io/particula/theory/).
- [Explore aerosol topics](https://uncscode.github.io/particula/guide/topics/) or look up a function in the [API reference](https://uncscode.github.io/particula/api/).
- [Set up Particula Helper](https://uncscode.github.io/particula/guide/agent-plugins/) and [choose a science skill](https://uncscode.github.io/particula/guide/agent-plugins/#choose-a-science-skill) for your research question.
- [Contribute to Particula](https://uncscode.github.io/particula/contribute/CONTRIBUTING/).

## Citation

If you use Particula in your research, please cite:
> Particula [Computer software]. DOI: [10.5281/zenodo.6634653](https://doi.org/10.5281/zenodo.6634653)

## License

MIT

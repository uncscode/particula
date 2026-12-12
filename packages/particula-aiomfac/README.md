# particula-aiomfac

`particula-aiomfac` calculates liquid-phase activities in mixtures of water,
organic compounds and salts. [Particula](https://particula.science/) uses
these activities to model condensation and phase equilibrium on CPUs and
NVIDIA GPUs.

## Use AIOMFAC with Particula

Install Particula with the AIOMFAC backend on Python 3.12 or later.

```sh
python -m pip install "particula[aiomfac]"
```

Start with the [Particula AIOMFAC guide](https://particula.science/guide/processes/activity/aiomfac/)
to calculate water activity, predict water uptake or follow salt crystallization.
For standalone calculations, CUDA setup and runnable examples, see the
[package usage guide](https://github.com/uncscode/particula/blob/main/packages/particula-aiomfac/USAGE.md).

## Model attribution and citation

Particula’s Python implementation derives its activity equations and parameters
from [AIOMFAC-web 3.15](https://github.com/andizuend/AIOMFAC/tree/24041a1b0db090de1285008814a5285b4b9b746b),
developed by Andi Zuend and contributors. The package includes the
[license](https://github.com/uncscode/particula/blob/main/packages/particula-aiomfac/LICENSE)
and [source notices](https://github.com/uncscode/particula/blob/main/packages/particula-aiomfac/NOTICE).

When reporting AIOMFAC results, cite the
[AIOMFAC website at McGill University](https://aiomfac.lab.mcgill.ca/)
and both papers below, following the authors’
[citation guidance](https://aiomfac.lab.mcgill.ca/citation.html).

- [Zuend et al. (2008)](https://doi.org/10.5194/acp-8-4559-2008) introduced
  the thermodynamic framework for mixed organic–inorganic aerosols.
- [Zuend et al. (2011)](https://doi.org/10.5194/acp-11-9155-2011) extended
  the parameterization of interactions between organic groups and ions.

Cite the following extensions when they apply to your mixture.

- [Zuend and Seinfeld (2012)](https://doi.org/10.5194/acp-12-3857-2012)
  for hydroperoxides, peroxyacids, peroxides, peroxyacyl nitrates or organonitrates.
- [Yin et al. (2022)](https://doi.org/10.5194/acp-22-973-2022) for iodide,
  iodate, bicarbonate, carbonate, hydroxide or dissolved CO₂.

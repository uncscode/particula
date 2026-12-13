# Install Particula with Conda

If your lab manages Python with Conda, choose one of the two routes below.
Install [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/main)
first if you need the `conda` command.

## Research tools in a Conda environment

Create an environment with Python and pip. Install Particula once with pip
so you can use the same [profiles](index.md#choose-a-profile) as other
Python projects.

```bash
conda create -n particula --override-channels -c conda-forge python=3.12 pip
conda activate particula
```

For **0.5.0 and later, once published**, use the standard research profile.

```bash
python -m pip install "particula[standard]>=0.5.0"
```

For **the current PyPI release (0.4.1)**, use this command instead.

```bash
python -m pip install "particula[data,aiomfac]>=0.4.1,<0.5" tqdm
```

Use [pip](pip.md) for subsequent Particula updates in this environment.

## Conda-forge packages only

Conda-forge publishes on its own schedule. Its recipe controls which
dependencies are included. The pip extras do not select Conda packages.
For a first CPU simulation with plotting, create a separate environment.

```bash
conda create -n particula-cpu --override-channels -c conda-forge python=3.12 particula matplotlib
conda activate particula-cpu
```

Use `conda update --override-channels -c conda-forge particula` to update
this installation or `conda remove particula` to remove the library.

## Check the selected installation

For either route, confirm the executable belongs to the active environment
and compare the version with the study you intend to run.

```bash
python -c "import sys, particula; print(sys.executable, particula.__version__)"
```

[Run the first CPU simulation](../first-simulation.md) and check for
`first-cpu-results/growth.png`. To work on Particula itself, start with a
fresh environment and follow the [contributor setup](../../../contribute/setup.md).

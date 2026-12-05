# Setup via conda

`conda` is a cross‑platform environment & package manager.  Using an isolated
Conda *environment* keeps Particula’s dependencies from colliding with other
projects.

## 1. Install Miniconda (one‑time)

Download the latest *Miniconda* installer for your OS from  
<https://docs.conda.io/en/latest/miniconda.html> and run it (accept the
defaults).  After installation, open a new terminal so the `conda` command is
on your path.

## 2. Create & activate an environment

Create a named environment with Python 3.12 and Particula in one solve.
The channel flags apply to this command.

```bash
conda create -n particula --override-channels -c conda-forge python=3.12 particula
conda activate particula
python -c "import sys, particula; print(sys.executable, particula.__version__)"
```

The executable path should point into the `particula` environment. Check
the version against the requirements of the example you want to run.
To add plotting for the [first CPU simulation](../first-simulation.md),
run `conda install --override-channels -c conda-forge matplotlib` with the
environment active.

## 3. Upgrade / Uninstall

Upgrade Particula:

```bash
conda update --override-channels -c conda-forge particula
```

Uninstall Particula:

```bash
conda remove particula
```

## 4. Developing Particula from source

Working from a fork?  After activating your `particula` environment, install
Particula **editable + dev extras** with pip (inside Conda it’s safe):

Install editable:

```bash
pip install -e ".[dev,extra]"
```

If you want to contribute to Particula, see the [Contributor Setup](../../../contribute/setup.md) section for details on setting up a development environment and workflow.


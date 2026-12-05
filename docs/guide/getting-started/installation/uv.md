# Install Particula with uv

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and open
a terminal in the folder where you plan to run your simulation. Create a
project environment with Python 3.12 and install the release into it.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv particula
uv run --no-project --python .venv python -c "import sys, particula; print(sys.version, particula.__version__)"
```

The check prints the interpreter and Particula versions. From this folder,
use `uv run --no-project --python .venv python first_cpu_workflow.py` to run
the script from the [first CPU simulation](../first-simulation.md).
For tutorials that need the optional scientific Python tools, install them
in the same environment with `uv pip install --python .venv "particula[extra]"`.

## Upgrade or remove the release

From the project folder, use `uv pip install --python .venv --upgrade particula`
to upgrade, or `uv pip uninstall --python .venv particula` to remove it.

## Work from a checkout

To change Particula itself, follow the [contributor setup](../../../contribute/setup.md)
to install the checkout in editable mode with its development dependencies.

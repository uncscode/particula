# Install Particula with uv

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and open
a terminal in the folder where you plan to run your simulation. Create a
project environment with Python 3.12.

```bash
uv venv --python 3.12 .venv
```

For **Particula 0.5.0 or later**, install the recommended research profile.

```bash
uv pip install --python .venv "particula[standard]>=0.5.0"
```

If your project needs **0.4.x** or your package index does not yet
offer 0.5.0, use this command instead. It also installs Warp.

```bash
uv pip install --python .venv "particula[data,aiomfac]>=0.4.1,<0.5" tqdm
```

Verify that the project environment has compatible packages. The second
command prints the interpreter path and Particula version.

```bash
uv pip check --python .venv
uv run --no-project --python .venv python -c "import sys, particula; print(sys.executable, particula.__version__)"
```

From this folder, use `uv run --no-project --python .venv python first_cpu_workflow.py`
to run the script from the [first CPU simulation](../first-simulation.md).

## Upgrade or remove the release

Repeat your chosen install command with `--upgrade` after `install`.
[Check your profile](index.md#migrate-an-existing-environment) when
upgrading a project that uses Warp. Remove Particula with
`uv pip uninstall --python .venv particula`.

## Work from a checkout

To install the research profile from source, run
`uv pip install --python .venv -e ".[standard]"` from the checkout root.
For test tools, see the [contributor setup](../../../contribute/setup.md).

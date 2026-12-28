# Install Particula with pip

Use a virtual environment to keep Particula and its dependencies in your
project folder. Start in the folder where you plan to run your simulation.

## Create and activate the environment

Check that your Python interpreter is version 3.12 or newer. If you need
Python, install it from [Python.org](https://www.python.org/downloads/).

```bash
python --version
```

If the version is 3.12 or newer, run `python -m venv .venv`. Otherwise create the environment with
the supported interpreter explicitly. For example, use
`python3.12 -m venv .venv` on Linux or macOS, or `py -3.12 -m venv .venv`
with the Windows Python launcher. An environment inherits the interpreter
used to create it.

Activate the environment in your current shell.

| Shell | Command |
| --- | --- |
| Bash or Zsh on Linux or macOS | `source .venv/bin/activate` |
| PowerShell on Windows | `.\.venv\Scripts\Activate.ps1` |
| Command Prompt on Windows | `.venv\Scripts\activate.bat` |

## Install and verify Particula

Check which pip your active Python will use. Its path should include the
project's `.venv` directory.

```bash
python -m pip --version
```

For **Particula 0.5.0 or later**, install the recommended research tools.

```bash
python -m pip install "particula[standard]>=0.5.0"
```

If your project needs **0.4.x** or your package index does not yet
offer 0.5.0, use this command instead. It also installs Warp.

```bash
python -m pip install "particula[data,aiomfac]>=0.4.1,<0.5" tqdm
```

Check the installed requirements and confirm the path points inside `.venv`.

```bash
python -m pip check
python -c "import particula; print(particula.__version__, particula.__file__)"
```

You can now [run the first CPU simulation](../first-simulation.md).
The [installation profiles](index.md#choose-a-profile) describe smaller
environments and options for GPU studies, external property data and archives.

## Upgrade or uninstall

Activate the same environment when you return to the project. To upgrade,
repeat your chosen install command with `--upgrade` after `install`.
[Review the Warp change](index.md#migrate-an-existing-environment) before
moving from 0.4.x to 0.5.0. To remove Particula, run
`python -m pip uninstall particula`.

## Develop Particula from source

Use a checkout of the current `main` branch. If you need a copy, run
`git clone https://github.com/uncscode/particula.git` and `cd particula`.
From the repository root,
[create and activate a separate environment](#create-and-activate-the-environment).

For [simulation recipes](../simulation-recipes.md) and
[Local Compute](../local-compute.md), install the base dependencies and
check the imports and launcher. The `-I` option keeps Python from finding
an uninstalled package in the current directory. Expect the imports to
finish without errors and the last command to print usage information.

```bash
python -m pip install -e .
python -I -c "from particula.recipes import save_aerosol; from particula.remote import ComputeClient"
particula-compute --help
```

For the research tools, install the standard profile from the checkout.

```bash
python -m pip install -e ".[standard]"
particula doctor
```

For tests and documentation tools, follow the [contributor setup](../../../contribute/setup.md).

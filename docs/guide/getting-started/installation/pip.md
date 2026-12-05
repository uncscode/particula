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

Once the path points inside `.venv`, upgrade pip and install Particula.

```bash
python -m pip install --upgrade pip
python -m pip install particula
python -c "import particula; print(particula.__file__)"
```

The last command prints the installed package path, also inside `.venv`.
You can now [run the first CPU simulation](../first-simulation.md).
For tutorials that use plotting, notebooks, or progress bars, install
the tutorial extras in the same environment.

```bash
python -m pip install "particula[extra]"
```

## Upgrade or uninstall

When you return to the project in a new terminal, activate its environment
again. To upgrade Particula, run `python -m pip install --upgrade particula`.
To remove it, run `python -m pip uninstall particula`.

## Develop Particula from source

For an editable install, follow the [contributor setup](../../../contribute/setup.md).
Run the following command from the root of your Particula checkout with its
virtual environment active. Edits to Python sources then take effect on the
next run.

```bash
python -m pip install -e ".[dev,extra]"
```

# Install Particula

## Run the first CPU simulation

Use Python 3.12 or newer in a project environment. If you need one,
follow the [pip](pip.md), [uv](uv.md) or [Conda](conda.md) instructions.
Choose **one** of these commands for a new research project.

For **Particula 0.5.0 or later**, start with `standard`. It includes
plotting, unit conversions, measurement processing and the AIOMFAC activity
model. It runs on the CPU without a GPU driver.

```bash
python -m pip install "particula[standard]>=0.5.0"
```

If your project needs **0.4.x** or your package index does not yet
offer 0.5.0, use the older extras instead. This also installs Warp.

```bash
python -m pip install "particula[data,aiomfac]>=0.4.1,<0.5" tqdm
```

To work from a **development checkout**, run
`python -m pip install -e ".[standard]"` from the repository root.

[Run the first CPU simulation](../first-simulation.md) and look for
`first-cpu-results/growth.png`. You can run the downloaded Python script
directly. No notebook or kernel setup is needed.

## Upgrade from 0.5.0

For [method citations](../recording-restart.md#preview-citations-from-a-native-cpu-configuration),
[simulation recipes](../simulation-recipes.md) or [Local Compute](../local-compute.md),
use Particula 0.6.0 or later. To upgrade a standard research environment,
run `python -m pip install --upgrade "particula[standard]>=0.6.0"` and
`python -m pip check`. Keep any other extras your project uses.

Keep the original environment for restarting old checkpoints. For new
comparisons, rerun affected cases from their initial conditions. The
[default vapor transport path](../../processes/condensation.md#vapor-diffusivity-and-the-collision-limit)
uses vapor diffusivity and computes mean molecular speed from temperature
and vapor molar mass. On CPU, explicitly supplying `dynamic_viscosity`
keeps the legacy path. Omit that override to use the new default and
rebuild prepared plans. The
[discrete coagulation calculation](../../processes/coagulation.md) uses
midpoint bin widths, which can change particle births on expanding grids.
Enable citation capture before rerunning if you need observed methods.

For AIOMFAC gas exchange, check the
[backend limitations](../../processes/activity/aiomfac.md#include-a-finite-gas-inventory).
The separate PyPI backend 0.1.5 can miss wet trace-component errors
and skip dry NH₄Cl exchange. Upgrading Particula alone leaves those
limitations in place.

## Choose a profile

All selections use the same `import particula`. These profiles require
Particula 0.5.0 or later. Keep the version constraint on PyPI commands
because pip can warn about an unknown extra and still install an older release.

| Selection | When to use it |
| --- | --- |
| `particula[standard]` | Run aerosol studies, plot with Matplotlib, convert units with Pint, process measurements with Polars, display progress with tqdm and calculate [AIOMFAC activities](../../processes/activity/aiomfac.md). |
| `particula` | Work entirely in SI units with native CPU simulations, chemistry, analysis and restart. Core requires NumPy, SciPy, typing extensions and PyYAML. |
| `particula[full]` | Add [EBAS](../../data-sources/ebas.md), [HRRR](../../data-sources/hrrr.md), [terrain](../../data-sources/usgs-3dep.md) and optional system credential storage to standard. Version 0.6.0 also includes the [EarthCARE reader](../../data-sources/earthcare.md). |
| `particula[gpu]` | Add Warp to core for prepared simulations and kernels on Warp CPU or compatible NVIDIA CUDA hardware. Combine with `standard` or `full` for plotting and research tools. |
| `particula[thermo]` | Look up chemical properties with thermo and chemicals. These dependencies bring in pandas. Choose `standard,thermo` for studies that need both. |

For the [EarthCARE reader](../../data-sources/earthcare.md), install
`python -m pip install "particula[earthcare,auth]>=0.6.0"` to include HDF5
and the desktop keyring. Particula 0.6.0 also includes both in `full`.
The 0.5.0 wheel predates this reader.

For one feature, choose `plot`, `data`, `aiomfac`, `ebas`, `hrrr`, `terrain`
or `auth`. For example, `particula[standard,hrrr]` adds the ecCodes reader
to standard. The separate `particula-aiomfac` distribution is licensed under
GPL-3.0-or-later. Installing readers or a credential backend does not create
accounts or configure credentials. On older macOS versions, check wheel
availability for netCDF4 and rasterio before selecting `full`.

### Look up a chemical property

For example, add `thermo` to `standard` to compare the saturation vapor pressure
of water at 20 °C and 25 °C. Convert the temperatures to kelvin before the
lookup. The resulting pressures should be about 2.34 and 3.17 kPa.

```python
import numpy as np
import particula as par

temperatures_k = par.util.get_unit_conversion("degC", "K", np.array([20., 25.]))
pressure_pa = par.util.get_chemical_vapor_pressure("water", temperatures_k)
print(pressure_pa / 1000)
```

## Migrate an existing environment

Before changing a working project, check the interpreter, version and package path.

```bash
python -c "import sys, particula; print(sys.executable, particula.__version__, particula.__file__)"
```

In 0.5.0, a bare `particula` install gives you the native CPU library.
For a study that plots results or imports measurements, use
`particula[standard]>=0.5.0`. The migrated studies use Polars for tables.
If your own scripts import pandas, declare it directly in your project.
For chemical property lookups, use `particula[standard,thermo]>=0.5.0`.
The property backend brings in pandas indirectly.

If you previously relied on Warp being installed automatically, add `gpu` to
your project's requirements when moving to 0.5.0. Use
`python -m pip install "particula[standard,gpu]>=0.5.0"` for research or
`python -m pip install "particula[gpu]>=0.5.0"` for a minimal Warp environment.
Follow the [GPU checks](../../gpu/index.md) before requesting CUDA.

Changing a requirement leaves previously installed packages in place. Use a
fresh environment to check that a project works without Warp or pandas.
The legacy `extra` and `all` selections retain property support and can
install pandas. Both also include Warp. Fresh `extra` installations no longer
supply notebook execution tools. If you maintain notebooks or refresh the
documentation, use the [contributor setup](../../../contribute/setup.md).
Existing notebook environments can stay in place.

After upgrading to 0.5.0, check the active environment.

```bash
python -m pip check
particula doctor
```

If you followed the [uv instructions](uv.md), run these checks from the
project folder instead. Both commands select the same environment.

```bash
uv pip check --python .venv
uv run --no-project --python .venv particula doctor
```

Check the interpreter and source paths. Missing optional features are normal
for a smaller installation. A broken import or version mismatch needs attention.
Use `particula doctor --json` for automation. Neither diagnostic initializes
CUDA or installs packages.

## Other installation options

| Starting point | Next step |
| --- | --- |
| Python 3.12 or newer is already installed | [Create a virtual environment with pip](pip.md). |
| Choose a Python version for this project | [Create a Python 3.12 environment with uv](uv.md). |
| Your lab uses Conda environments | [Install from conda-forge](conda.md). |
| This is your first Python project | [Set up Python and your editor](new-to-python.md). |
| You plan to edit Particula itself | [Install an editable checkout](../../../contribute/setup.md). |

## Local documentation

Wheels built from this source include version-matched documentation. After
installing such a release with `pip install particula`, no checkout or network
connection is needed to read or search it:

```bash
particula-docs
python -m particula_docs --json
rg "ParticleData" "$(python -m particula_docs)/guide"
```

Use the Python interpreter from your Particula environment. The locator uses
only the standard library and does not import simulation code, NumPy, or Warp.
The JSON output records the package version, documentation path, file count,
uncompressed source size, and manifest path. `bundle-manifest.json` records
SHA-256 hashes and byte sizes for every bundled source file.

The bundle contains `docs/index.md` and the `guide/`, `theory/`, `contribute/`,
`studies/`, `data/`, and `images/` trees, preserving source bytes, directory
structure, and relative links between included files. Python examples remain
readable source; running them may require optional dependencies and hardware.
Generated API pages, caches, website builds/saved website results, and `.trash/`
are excluded. Links to repository tooling or rendered website resources still
require those resources; this is a searchable source bundle, not a built site.

For editable installations, the locator points directly to the repository's
maintained `docs/` directory, so edits appear immediately. `docs/` is the only
maintained documentation source; `particula/docs/` is generated in temporary
build staging and must not be edited. Older releases without the locator can
use their matching source documentation or the online documentation after
checking version compatibility.

## Application logging

Importing Particula leaves application logging configuration unchanged and
does not create package-local log files. Configure Python logging in your
application when output is wanted, for example with `logging.basicConfig`.
The `particula` logger accepts application handlers and levels. Calling
`particula.logger_setup.setup()` explicitly retains the legacy file-logging
configuration and requires write access to its configured destination.

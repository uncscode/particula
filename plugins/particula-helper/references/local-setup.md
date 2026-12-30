# Set up the selected Python environment

Use a host with local Python and file access. Installing Helper alone leaves
the computer's Python packages unchanged. The scripts need no API key or
hosted service. Work in the user's project directory and resolve the Helper
path from the installed skill. The examples below use a POSIX shell and an
activated Python 3.12+ environment.

## Inspect before installing

Reuse the selected environment. Only for a new project without an environment,
run `python -m venv .venv` and `source .venv/bin/activate`. On Windows activate
with `.venv\Scripts\Activate.ps1` in PowerShell and set `$HELPER` to the
extracted directory. In a POSIX shell, set the path and inspect the interpreter.

```sh
HELPER=/absolute/path/to/particula-helper
python "$HELPER/scripts/doctor.py"
```

The default check leaves the GPU alone. A nonzero exit can mean the plotted
starter lacks prerequisites. An empty environment has no Particula import. Read the JSON even in an empty environment.
Compare `executable`, `packages`, `particula_source` and
`particula_source_version`. Resolve conflicting paths or a broken import
before adding packages. Check `supports_profiles` and `profile_extras` in
the installed distribution. A development checkout can share a version
number with an older release. Declared extras describe what the distribution
offers. Verify installed capabilities separately.

Before a fresh installation, check visibility where the code will run.
For an explicit CPU request, replace `--preinstall` with `--cpu-only` to skip
the driver probe.

```sh
python "$HELPER/scripts/doctor.py" --preinstall
```

Use `candidate_profile` as guidance. A visible NVIDIA device can justify
adding Warp for a supported workload. If visibility is restricted, record
it as unknown. A driver check cannot prove a kernel runs. Honor a minimal
installation or a requested backend over the suggestion. Never install
drivers or change system Python.

## Choose one installation path

For method citations, recipes or Local Compute, select Particula 0.6.0 or
later. Use `python -m pip install "particula[standard]>=0.6.0"` for a new
research project that needs these features. For a pinned older study,
preserve its environment and discuss a separate environment for reruns.
See [compatibility](compatibility.md) before comparing versions.

**Particula 0.5.0 or later.** For a fresh aerosol research environment
use the version guard below. The bundled `requirements.txt` requests this
same CPU profile. Standard includes plotting, Pint, Polars, tqdm and the
separately distributed GPL-3.0-or-later AIOMFAC backend.

```sh
python -m pip install "particula[standard]>=0.5.0"
```

For supported acceleration, substitute `particula[standard,gpu]>=0.5.0`.
Warp supports prepared Warp CPU and CUDA work. Intel macOS lacks a matching
Warp wheel. Apple silicon Warp CPU support does not provide CUDA.

**Published 0.4.x path.** If the profile release is unavailable or the
project needs 0.4.x, use the published research dependencies below in a
fresh environment compatible with Warp. This also works when Helper arrives
before the library release. The 0.4.1 wheel requires Warp even for native
CPU work. For a strict no-Warp request, report that limitation.

```sh
python -m pip install "particula[data,aiomfac]>=0.4.1,<0.5" tqdm
```

**Selected development checkout only.** From a checkout that declares
the new extras, install `python -m pip install -e ".[standard]"` or use
`".[standard,gpu]"`. Use that same checkout for later additions. Never
switch a researcher to development code without their direction.

### Adapt to the task

| Need | Selection on a profile-capable distribution |
| --- | --- |
| Native CPU simulation, SI inputs and restart | Plain `particula` |
| Warp without the research tools | `particula[gpu]` |
| One extra capability | `plot`, `data`, `aiomfac`, `ebas`, `hrrr`, `terrain` or `auth` |
| Standard with archive readers, terrain and credential storage | `particula[full]` or `particula[full,gpu]` |
| External chemical property lookup | Add `thermo` to the chosen selection, for example `particula[standard,thermo]` |

Use Polars for study tables. The property backend can install pandas
indirectly. It is separate from standard and full. Credential storage
support leaves accounts and tokens untouched. Run study scripts directly
with Python and leave existing notebook environments intact.

In an existing released environment, respect its lock file and add only a
missing capability. For example, after confirming the installed release
offers `gpu`, keep the same version when adding it.

```sh
VERSION=$(python -c 'from importlib.metadata import version; print(version("particula"))')
python -m pip install "particula[gpu]==$VERSION"
```

Verify the same release and source after adding an extra. Pip may warn
about an unknown extra and still succeed. Changing selections
does not uninstall older dependencies. Use a fresh environment to check
whether a smaller selection works alone.

## Verify capabilities and outputs

Use the project’s package manager and lock file. For a uv environment
without pip, use `uv pip install --python .venv` with the selected requirement
and `uv pip check --python .venv`. Activate that environment or use
`uv run --no-project --python .venv` for the other checks.

Run these checks using the same interpreter. See [sources](sources.md) for
how to search the matching documentation.

```sh
python -m pip check
python "$HELPER/scripts/doctor.py"
python -m particula_docs --json
particula --help
```

When the CLI lists `doctor`, run `particula doctor --json`. Check each
capability required for the task. A missing optional dependency is valid on
core. Investigate a broken import or version mismatch. On published 0.4.1
use the Helper report and direct imports instead, for example
`python -c "import matplotlib, pint, polars, particula_aiomfac, tqdm"`.

For CUDA work run the explicit device check in the target execution
environment.

```sh
python "$HELPER/scripts/doctor.py" --verify-cuda
```

Require exit code zero, `cuda.status` equal to `verified`, a named device
and a synchronized sum of 256. Report a failed verification before any
requested CUDA run. Check process support and use the
[backend timing guidance](cpu-gpu-timing.md) when the choice is open.

For a CPU starter with plotting, require `starter_ready` and choose a new
output directory. The script rejects existing directories.

```sh
python "$HELPER/scripts/run_example.py" --process condensation --output ./runs/condensation-001
```

Check `run.json` for completion, finite nonnegative values, number
conservation and a passing total mass balance. Inspect `time_series.csv`,
`distribution.csv` and `result.png`. The second CPU starter uses
`--process coagulation`. See [compatibility](compatibility.md) for the
limits of these numerical checks.

## Optional GitHub CLI sign-in

You can run Particula and draft feedback without signing in. To submit public
Issues or Discussions from your terminal, [install GitHub CLI](https://cli.github.com/)
if needed. Use the same environment where your assistant runs commands.

First check the active account privately in your terminal.

```sh
gh auth status --active --hostname github.com
```

If the intended account is already active, you're done. If signed out,
start [browser sign-in](https://cli.github.com/manual/gh_auth_login) yourself.

```sh
gh auth login --hostname github.com --web
```

Follow GitHub's prompts, review the requested permissions and repeat the
status check to confirm the account. Keep passwords, tokens, one-time codes
and status output out of chat. If the wrong account is active, sign-in fails
or the CLI lacks access, keep the copyable draft for manual submission.

Use particula-report for corrections and suspected errors or particula-discuss
for questions and feedback. **Issues, Discussions, comments and attachments
are public.** Signing in does not authorize posting. Review and explicitly
approve [each exact post](public-feedback.md) before anything is uploaded.

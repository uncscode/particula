---
name: particula-setup
description: "Help with Particula installation, Python environment selection, dependency problems, first-run verification or optional GitHub CLI sign-in for Issues and Discussions."
---

# Set up Particula

For GitHub sign-in alone, skip the Python checks and go directly to the
optional step below.

## Set up and verify Python

1. Identify the project and its selected Python interpreter. Run the bundled
   `../../scripts/doctor.py` with that interpreter before changing anything.
   Check the loaded source, distribution version and advertised extras. A
   missing plotting dependency can leave a working core install with
   `starter_ready` false. Preserve the user's environment and constraints.
2. Read `../../references/local-setup.md` for the release check, commands and
   0.4.1 fallback. For a new research environment choose
   `particula[standard]>=0.5.0` when available. Before installation run the
   Helper doctor with `--preinstall` in the target environment. For an explicit
   CPU request use `--cpu-only` instead. Choose `standard,gpu` for a compatible
   visible NVIDIA device and a workload that can use it. A restricted probe
   leaves hardware availability unknown. Honor minimal or explicit GPU requests.
   For method capture, recipes or Local Compute, use Particula 0.6.0 or
   later and check the requested imports. Preserve older study environments.
3. Add only the capabilities the project needs. Use Polars for study tables.
   Choose `thermo` only for external property lookup and explain its indirect
   pandas dependency. Keep drivers, system Python, notebook environments and
   external accounts unchanged.
4. Check the selected environment with `python -m pip check` or
   `uv pip check --python .venv`. Repeat the Helper check and use
   `particula doctor --json` where available. Inspect the requested imports
   even if pip succeeded. For CUDA, run the Helper doctor with `--verify-cuda`
   and require a verified device and correct sum before reporting success.
   If CUDA was requested and verification fails, report the failure and stop
   that run. Never silently switch to CPU.
5. Run a small example in a new directory and check numerical results and
   outputs. The bundled condensation starter is a CPU check with a plot.
   For a minimal installation, test the requested native operation without
   adding plotting tools. Route failures to particula-debug.

Report the selected interpreter, package versions, working command, checks
and remaining limitations.

## Optional GitHub CLI sign-in for public feedback

At first setup, mention that researchers can sign in now or later to use
particula-report for Issues and particula-discuss for Discussions. Local
work and copyable drafts need no GitHub account. Continue without waiting
for a decision. Skip this offer for offline or draft-only requests.

If the researcher opts in, show the [sign-in steps](../../references/local-setup.md#optional-github-cli-sign-in)
for them to run in their own terminal. Never start login automatically,
switch accounts or request credentials. Signing in does not authorize
posting. Require explicit approval of each exact public post and attachment
as described in `../../references/public-feedback.md`.

## Shared operating rules
Use the selected interpreter’s `python -m particula_docs --json` to locate and search version-matched installed docs before relying on the live site; see `../../references/sources.md` for commands and older-version fallback.
Read `../../references/compatibility.md` for tested versions and known numerical limitations.
Read `../../references/scientific-practice.md` before technical work and use `../../references/sources.md` to find authoritative documentation. Resolve these paths relative to this skill file, not the user's working directory.
Use the user's chosen local project and Python environment. Treat bundled files as read-only templates; write studies and results to the user's project. A host with local execution and file access is required to run on the user's computer. If unavailable, explain the limitation and provide runnable files; never describe proposed code as executed.
Check the installed version and actual signatures before using an API. Do not silently upgrade, replace a user's environment, or switch to the development branch to make an example work. Keep progress moving with reasonable, explicit scientific defaults for demonstrations; ask only for missing inputs that materially affect the requested study.

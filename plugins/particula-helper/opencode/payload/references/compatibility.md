# Compatibility and evidence

The helpers require Python 3.12 or newer. Always run `scripts/doctor.py` with
the user's selected interpreter before simulation. An editable checkout may
differ from the installed distribution metadata; inspect both.

## Moving a study to Particula 0.6.0

Helper 0.3.25 includes [method citation guidance](method-citations.md).
The Python package supplies the API. The 0.5.0 wheel supports the standard
profile but lacks method capture, simulation recipes and Local Compute.
Check imports in the selected environment before planning those tasks.

Preserve old inputs, checkpoints, outputs and software versions. Compare
reruns from the same initial state, especially for these changes since 0.5.0.

- The default condensation path uses vapor diffusivity and computes mean
  molecular speed from temperature and vapor molar mass. Supplying
  `dynamic_viscosity` on CPU retains the legacy path. Omit that override
  for the new default.
  Rebuild prepared plans and rerun affected growth, evaporation and fitted
  histories. See the [transport correction](https://particula.science/guide/processes/condensation/#vapor-diffusivity-and-the-collision-limit).
- [Discrete coagulation](https://particula.science/guide/processes/coagulation/)
  uses midpoint widths for births. Recheck number and mass histories on
  expanding grids. Repeat a resolution check before attributing differences
  to a physical mechanism.
- For [AIOMFAC gas exchange](https://particula.science/guide/processes/activity/aiomfac/#include-a-finite-gas-inventory),
  record the backend commit or wheel hash. The PyPI 0.1.5 backend can
  miss wet trace-component errors and skip dry NH₄Cl exchange. Audit wet
  inventories separately and exclude dry NH₄Cl exchange.

## Numerical evidence

The current starters use native Aerosol, ParticleData, GasData and
EnvironmentData. Use [local setup](local-setup.md) to choose a compatible
release. The older 0.2.x facade lacks these APIs. Native default 1 s/100-step
smokes passed: condensation total-mass error 7.9e-16, coagulation particle-mass
error 2.5e-9, with the existing 1e-6 helper tolerance unchanged.

- Particula 0.2.14, Python 3.12.12, NumPy 2.3.4, SciPy 1.16.2,
  Matplotlib 3.10.7: a 10 s CPU condensation run with 1,000 steps passed
  finite/nonnegative, number, and total-mass checks. Maximum relative mass
  error was 1.9e-15. Halving the time step changed final particle mass by
  approximately 0.0011%. This is one illustrative case, not broad convergence.
- A 40-bin coagulation trial on that environment with 1e12 particles/m^3,
  600 s duration, and 600 steps failed the 1e-6 relative mass tolerance:
  error was about 1.3%. Its cause is not established. Preserve the failure;
  do not loosen conservation tolerance or call arbitrary coagulation runs
  validated. Use condensation for first-run instructions.
- In a fresh Linux environment with the published Particula 0.4.1 wheel,
  Python 3.12.12, NumPy 2.5.5, SciPy 1.18.1 and Matplotlib 3.11.2, the
  default CPU condensation starter conserved number and passed its total
  mass check with maximum relative error 7.9e-16. This used the 0.4.x
  fallback in [local setup](local-setup.md). The bundled requirements
  target the standard profile in Particula 0.5.0 and later.
- GPU execution is not qualified by this plugin's CPU smoke tests.

## Host boundaries

CLI command syntax was inspected with Codex 0.167.0, Claude Code 2.1.319,
and OpenCode 2.1.3. These are validation targets, not claimed minimum versions.
Local marketplace install, six-skill inventory, and uninstall were checked in
isolated configurations for Codex and Claude. OpenCode discovered all six
skills from an extracted npm package after empty-session initialization.
The installed-package tests also cover resource paths, repeatable transforms,
duplicate preservation, and disposal; they do not call a model.
The OpenCode adapter uses the OpenCode 2 API. Helper 0.3.25 pins SDK 2.7.0.
For OpenCode 1, use the standalone skills bundle.

Package validation, installed-package checks, and a Python smoke run do not
establish successful model-driven execution in every host. Desktop uploads,
Cowork Python availability, and access to a pre-existing local virtual
environment require verification in the actual host. A package never grants
filesystem access on its own.

## Repository skills

Plugin 0.3.0 expands the catalog from six to eleven skills. The five repository
skills use the selected source checkout and its current instructions, not a
bundled copy of the library. The historical live-host checks above cover the
original six; package checks can verify the expanded catalog and resource paths
but do not establish live discovery or model-driven behavior in every host.

## Local documentation

Plugin 0.3.1 uses the selected interpreter's `particula_docs` locator to find
release-matched documentation, with explicit fallback for older installations.
Documentation packaging and locator checks do not expand the numerical or
live-host qualification above. Repository development still uses the selected
checkout, while reading a wheel's bundled documentation needs no checkout.

## Researcher issue reporting

Plugin 0.3.4 adds `particula-report` and `particula-examples`, bringing the
catalog to thirteen skills. The reporting skill prepares suspected-error
reports and requires researcher review before
posting. Package checks cover the shipped skill, supporting reference paths
and agreement with the GitHub issue template. These checks do not establish
model-driven investigation quality or live GitHub submission in every host.
Without execution or GitHub access, the skill records the missing evidence
and provides a report draft rather than claiming successful reproduction or
submission.

## Published example authoring

Plugin 0.3.4 adds `particula-examples` as the sixth repository skill. It provides
an adaptable scientific format, explanations before code, plots or process
visuals, closing reflections and topic/navigation completion. Package checks
cover its catalog entry and relocated references, not the scientific or visual
quality of future authored examples. Those require execution and inspection in
the selected checkout according to the example's own evidence requirements.

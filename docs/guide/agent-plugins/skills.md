---
description: Choose Particula Helper skills for modeling, measurements, archives, public GitHub feedback and library development.
---

# Particula Helper skills

Describe your research question in your own words. Your assistant loads the
relevant skills automatically. Use this reference to see what it can do or
to request a particular workflow by name. [Install Particula Helper](index.md).

## Set up and run a simulation

| Skill | What the assistant uses it for |
| --- | --- |
| `particula-setup` | Check the interpreter and installed capabilities, choose a research setup, verify CUDA when requested or get help with [optional GitHub CLI sign-in](index.md#optional-github-cli-sign-in). |
| `particula-guide` | Explain a physical process, an equation, or a Particula API. |
| `particula-build` | Turn a research question into a simulation with explicit inputs. |
| `particula-run` | Run a small local reference and save its results. |
| `particula-remote` | Plan a personal Compute job offline, recover an attempt by submission ID and verify selected results. |
| `particula-debug` | Investigate a traceback, numerical discrepancy, or failed conservation check. |

### Plan a job or recover a lost reply

Use a Helper checkout or archive containing `particula-remote` and an
environment with `particula-compute`. Prepare the [local Brownian
case](../getting-started/local-compute.md). Try “Use particula-remote to
plan this case offline. Show the inputs, transfer sizes, costs and limits.
Stop before authentication or submission.”

Before approving a run, agree on a private handoff file and persistent run
store. In a new session ask “Use the handoff to look up brownian-001.
Verify the original attempt and report any active sessions. Do not resubmit.”
Use [follow-up calculations and selective retrieval](../getting-started/compute-results.md)
to compare two groupings without repeating the simulation. Personal SSH
and [Colab](../getting-started/colab-compute.md) are experimental.
Default to one session for a series of cases. Confirm the target supports
the requested concurrency before planning additional sessions. One approval
can cover remote access, transfers and spending within its stated limits.

For a [personal worker](../getting-started/worker-compute.md), try “Recover
my approved matrix and report successful, failed and outstanding cases.
Check the pilot inventory and timestep sensitivity before any extension.”

For [Slurm](../getting-started/slurm-compute.md), try “Match the saved
cluster, account and task IDs. Reconcile this array without resubmitting.
Show which cases have verified summaries and which need more evidence.”

## Choose a science skill

Particula Helper 0.3.14 adds these workflows. Each uses the APIs available in
your selected Particula installation.

| Skill | Example task | Guide |
| --- | --- | --- |
| `particula-gas-chemistry` | Select a published reaction, lock its source and check a box-model trajectory. | [Gas chemistry](../processes/gas-chemistry.md) |
| `particula-aerosol-chemistry` | Bind an uptake or aging mechanism and balance the gas and particle reservoirs. | [Aerosol chemistry](../processes/resolved-chemistry.md) |
| `particula-optics` | Convert a measured size distribution into wavelength-dependent extinction. | [Particle optics](../optics/index.md) |
| `particula-solar-radiation` | Compare reflected solar flux above the same aerosol layer over ocean and soil. | [Solar radiative transfer](../optics/solar-flux.md) |
| `particula-measurements` | Align counter and sizer records on a UTC grid, then use a calibrated flow meter to derive number concentration from count rate. | [Import](../data-model/measurements.md) · [Compare](../data-model/measurement-collections.md) · [Calibrate](../data-model/measurement-processing.md) |

Use `particula-studies-literature` for simulation analysis and literature reports. In plugin versions through 0.3.4, the analysis skill is named `particula-analyze`.

Use `particula-chamber-analysis` to link bulk SOA yield fits to particle-resolved chamber microphysics. Use `particula-reaction-discovery` to propose reaction chains, fit their rates with automatic differentiation and compare their predictions on CUDA. Both are available from Particula Helper 0.3.8.

Use `particula-experimental-power` to estimate which measurements can distinguish competing processes. For example, ask whether additional size channels, better calibration or more independent chamber runs would distinguish dispersion-enhanced collisions from dilution. The skill includes a runnable simulated experiment.

Use `particula-toc` to design a 3 × 3 inch graphical abstract around one relationship from the study.

## Choose an archive skill

Particula Helper 0.3.15 introduced four archive skills. Version 0.3.16
adds guidance for ARM aerosol instruments and the Copernicus EAC4 map.
Particula 0.4.1 includes the archive commands and the offline map example.

| Skill | Task |
| --- | --- |
| `setup-data-sources` | [Configure desktop or batch credentials](../data-model/measurements.md#authenticate-once-and-download-archive-files) |
| `particula-data-arm` | [Select ARM files](../data-model/arm.md) and [process aerosol measurements](../data-model/arm-aerosol.md) |
| `particula-data-earthdata` | [Search NASA granules and screen MAIAC optical depth](../data-model/earthdata.md) |
| `particula-data-copernicus` | [Download a CAMS field and map its aerosol optical depth](../data-model/copernicus.md) |

For a first download, try asking “Use setup-data-sources to connect my NASA
Earthdata account, then use particula-data-earthdata to download the
January 1, 2025 New Mexico MAIAC example and verify the file.” Enter your
token in the terminal's hidden prompt.

## Find documentation from an assistant

The [LLM documentation index](https://particula.science/llms.txt)
links directly to maintained Markdown guides, Python examples and helper skills
in the upstream repository. It follows development `main`; check your installed
Particula version before using its APIs. This optional index helps assistants
retrieve documentation and does not provide a hosted agent or simulation API.

## Share feedback with researchers and developers

**Issues, Discussions, comments and attachments are public.** Remove secrets,
identifying details, private paths and unpublished or restricted research
material. Use synthetic or shareable examples. For private help, ask
`particula-guide` for an explanation or `particula-debug` for troubleshooting.

<a id="report-a-suspected-error"></a>

### Report a problem

Use `particula-report` for [GitHub Issues](https://github.com/uncscode/particula/issues)
that maintainers can act on. For a documentation correction, point to the
passage and explain the change. For unexpected results, the assistant checks
the installed version, source, related fixes and a minimal reproduction
where possible. It distinguishes observations from hypotheses. You can
report a concern without proving a bug.

> Use particula-report to draft an Issue about this unexpected change in
> mass. Use only the synthetic case and say which checks you ran. Draft only.

### Ask the community

Use `particula-discuss` for [GitHub Discussions](https://github.com/uncscode/particula/discussions)
about modeling choices, implementation approaches or other researchers'
experience. Try **Q&A** for a specific question or **General** for an open
comparison. Use a checkout or package containing the skill.

> Use particula-discuss to ask how other groups choose bin spacing for a
> growing aerosol mode. Include my two options and ask how they test for
> numerical spreading. Show me a draft only.

Both skills check existing posts and can propose a comment on a matching
thread. Before publishing, the assistant shows the exact title, text,
destination, category or thread and attachments for your explicit approval.
A draft-only request stops there. Without write access you get copyable
Markdown and the relevant GitHub link.

## Create or improve a published example

Ask: “Use particula-examples to turn this calculation into a worked example
with plots, explained code and topic links.” The skill provides an adaptable
format: question and physical setup, prose introducing each code block, visual
evidence with interpretation, conclusions/reflections and a next investigation.
Quantitative examples normally include plots; a process schematic can explain
the setup or serve a qualitative example. The structure can be adjusted to the
problem without losing the scientific explanation.

The workflow covers percent-cell Python, saved results and their provenance,
example registration, primary topic categorization, related reading links and
navigation. It distinguishes a full scientific refresh from a saved-data replot
or a prose-only edit, and checks the rendered figures and page. Private study
scripts remain the responsibility of particula-build.

## Contribute to the library

Repository contributors can use `particula-plan`, `particula-develop`,
`particula-test`, `particula-docs`, `particula-examples`, and `particula-review`. The repository's
[agent entry point](../../../AGENTS.md) links directly to each skill and its
shared references; installation is optional when working from that checkout.
The [plugin source](https://github.com/uncscode/particula/tree/main/plugins/particula-helper)
packages the same guidance for all supported hosts.

These skills use the selected source checkout and direct Python/pytest/Ruff,
plugin packaging and Astro/Starlight commands. They replace the retired root
ADW/OpenCode development workflow. The standalone OpenCode host adapter remains
available. Archived plans and architecture records retain historical context,
not authority over current native APIs or qualification evidence.

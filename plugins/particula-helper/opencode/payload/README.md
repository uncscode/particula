# Particula Helper

Particula Helper includes researcher workflows for designing simulations, comparing
them with observations and interpreting the results, plus six repository
development skills. The host supplies filesystem and
Python execution tools. Installing this plugin does not install Particula,
change Python environments, start a server, or run simulations.

## Install

Choose the commands for your host. To update an existing installation,
refresh its marketplace or reinstall from the desired archive, then start
a new session. Check the installed Helper version separately from Python.

Helper 0.3.25 includes a [method citation walkthrough](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/references/method-citations.md)
for Particula 0.6.0. Try asking “Collect the references for air viscosity
at 300 K, explain the parameter sources and save the report and BibTeX.”

```bash
codex plugin marketplace add uncscode/particula
codex plugin add particula-helper@particula

claude plugin marketplace add uncscode/particula
claude plugin install particula-helper@particula

muse plugins marketplace add particula uncscode/particula
muse plugins install particula-helper@particula

opencode plugin add 'github:uncscode/particula#main::path:plugins/particula-helper/opencode'
```

For a local OpenCode installation, use Node.js 22.19.0 or newer and run
`npm ci --ignore-scripts` inside the extracted `particula-helper/` package.

For Muse Code, you can also extract `particula-helper-muse.zip` and run
`muse plugins install` with the extracted directory. Verify the installation
with `muse skills list --source plugin --enabled-only`.

For Google Antigravity, run `agy plugin install ./plugins/particula-helper`
from a Particula checkout and use `agy plugin list --json` to inspect the skills.
You can also install the extracted `particula-helper-antigravity.zip` folder.

After installation, start a new session and ask
"Use particula-setup to check my project's existing .venv."
See the [installation and compatibility guide](https://particula.science/guide/agent-plugins/).

To share [public feedback](#share-feedback-with-particula) from your terminal,
ask “Use particula-setup to walk me through optional GitHub CLI sign-in.”
You can [sign in later](https://particula.science/guide/agent-plugins/#optional-github-cli-sign-in)
or skip it entirely for local work and drafts. Each post still requires your
explicit approval.

## Environment and science

Reuse the user's selected Python 3.12+ environment. For a fresh installation,
follow [local setup](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/references/local-setup.md) to inspect driver visibility,
choose a profile and verify the result. The starter `requirements.txt` requests
`particula[standard]>=0.5.0`. If your index only offers 0.4.1 or the project
requires 0.4.x, install
`python -m pip install "particula[data,aiomfac]>=0.4.1,<0.5" tqdm`
in a compatible new environment. The older wheel requires Warp.

Start with the CPU condensation example. Its numerical checks cover the
specified simulation. See [compatibility](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/references/compatibility.md) for
the known coagulation limitation and host verification boundaries.

Locate matching installed documentation with the selected interpreter's
`python -m particula_docs --json`, then search the returned directory. Wheel
installs include local guides, theory, contributor guidance, Python examples,
and data/images; editable installs point to the maintained repository docs.
See `references/sources.md` for search commands and older-version fallback.

## Plan or recover a personal Compute job

With a checkout or package containing
[particula-remote](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/skills/particula-remote/SKILL.md)
and a matching Particula Compute CLI, try “Plan my Brownian recipe offline.
Show the files, costs and limits. Stop before contacting any provider.”
After a lost reply, ask a new session to use your private handoff and look
up the submission ID without launching again. See the
[command examples](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/references/personal-compute.md).
For a supervised Linux host, use the
[worker procedure](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/references/personal-worker.md)
to qualify the pilot and recover a bounded ensemble by case ID.
On an existing cluster, follow the
[Slurm procedure](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/references/personal-slurm.md)
to recover the exact job or task and check its receipt.
SSH, Slurm and Colab are experimental. Installing the plugin grants no access or
spending authority.

## Choose a science workflow

| Skill | Example task |
| --- | --- |
| [Gas chemistry](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/skills/particula-gas-chemistry/SKILL.md) | Select a published reaction, lock its source and check a box-model trajectory. |
| [Aerosol chemistry](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/skills/particula-aerosol-chemistry/SKILL.md) | Bind an uptake or aging mechanism and balance the gas and particle reservoirs. |
| [Particle optics](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/skills/particula-optics/SKILL.md) | Convert a measured size distribution into wavelength-dependent extinction. |
| [Solar radiative transfer](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/skills/particula-solar-radiation/SKILL.md) | Compare reflected solar flux above the same aerosol layer over ocean and soil. |
| [Set up archive access](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/skills/setup-data-sources/SKILL.md) | Configure desktop or batch credentials for Particula archive downloads from ARM, ESA EarthCARE, NASA Earthdata or Copernicus ADS. |
| [Use DOE ARM data](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/skills/particula-data-arm/SKILL.md) | Discover and download ARM datastreams, verify files and process surface meteorology and aerosol instrument measurements in Particula. |
| [Use NASA Earthdata](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/skills/particula-data-earthdata/SKILL.md) | Search the NASA CMR granule catalog by collection, time and region, download protected science files and interpret MODIS MAIAC aerosol optical depth. |
| [Use Copernicus ADS data](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/skills/particula-data-copernicus/SKILL.md) | Retrieve and verify CAMS reanalysis fields with Particula, or plot regional 550 nm aerosol optical depth from a local EAC4 GRIB file. |
| [Instrument measurements](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/skills/particula-measurements/SKILL.md) | Align counter and sizer records on a UTC grid, then use a calibrated flow meter to derive number concentration from count rate. |

## Fit a chamber experiment or discover a reaction network

Use [particula-chamber-analysis](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/skills/particula-chamber-analysis/SKILL.md) to screen total SOA yield, carry competing fits into size-resolved comparisons, and determine which chemistry or microphysics the measurements constrain.

Use [particula-reaction-discovery](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/skills/particula-reaction-discovery/SKILL.md) to propose multigeneration reactions, fit continuous rates with automatic differentiation, and compare literature-supported pathways in CUDA replays. It includes a runnable synthetic two-reaction example.

## Design an experiment to distinguish aerosol processes

Use [particula-experimental-power](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/skills/particula-experimental-power/SKILL.md) to compare measurement precision, independent runs and new channels at a specified false-positive rate. Its paired-size example tests whether collision physics can be distinguished after fitting a common dilution loss.

## Analyze a study or write a literature comparison

Use [particula-studies-literature](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/skills/particula-studies-literature/SKILL.md) to check simulation outputs, compare them with published measurements and write a report whose title states the scientific finding.

Studies, worked examples and substantial guide or theory edits share
[drafting and editing roles](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/references/drafting-and-editing.md). An
independent literature reader can supply the study question. The page owner
checks the draft against the evidence and approves revisions directly.

Use [particula-toc](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/skills/particula-toc/SKILL.md) to turn a study finding into a square graphical abstract that accompanies its title.

## Share feedback with Particula

- Use [particula-report](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/skills/particula-report/SKILL.md)
  to draft a [GitHub Issue](https://github.com/uncscode/particula/issues)
  for a correction, documentation problem, debugging report or suspected
  scientific error. A simple correction needs only the location, problem
  and suggested change. A scientific concern can remain unresolved.
- Use [particula-discuss](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/skills/particula-discuss/SKILL.md)
  to draft a [GitHub Discussion](https://github.com/uncscode/particula/discussions)
  about a modeling choice, implementation approach or question for other
  researchers.

**Issues, Discussions, comments and attachments are public.** Use synthetic
or shareable examples. Both skills check for existing threads and show the
sanitized post, destination and attachments for explicit approval. Ask for
a draft only to stop with copyable Markdown. You also get a copyable draft
if your assistant cannot post.

## Repository development skills

Use these in a selected Particula source checkout. They do not apply to every
Python project or replace the researcher-oriented skills.

| Skill | Use |
| --- | --- |
| [particula-plan](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/skills/particula-plan/SKILL.md) | Scope changes with concrete code references and acceptance evidence |
| [particula-develop](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/skills/particula-develop/SKILL.md) | Implement native library, CPU process and GPU changes |
| [particula-test](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/skills/particula-test/SKILL.md) | Select suites and preserve independent scientific validation |
| [particula-docs](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/skills/particula-docs/SKILL.md) | Organize the topic graph and maintain guides, theory and docstrings |
| [particula-examples](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/skills/particula-examples/SKILL.md) | Create/edit worked examples with explained code, plots or process visuals, reflections and topic links |
| [particula-review](https://github.com/uncscode/particula/blob/main/plugins/particula-helper/skills/particula-review/SKILL.md) | Review scientific/API correctness and prepare requested commits/PRs |

For examples, `references/example-authoring.md` provides an adaptable structure:
question and setup, explained code, visual evidence, interpretation, closing
reflections and a next investigation. Introduce every code block in prose and
complete registration, topic categorization and navigation links.

In the repository, `AGENTS.md` routes to these canonical files. Shared guidance
lives in `references/repository-conventions.md`, `scientific-boundaries.md`,
`repository-validation.md`, and `docstrings.md`. This replaces the retired
root development workflow; the OpenCode host adapter here remains supported.
Documentation organization and narrative review share `references/documentation-topics.md`
and `references/scientific-narratives.md`. No skill requires the historical root workflow directory. Installed copies
must defer to the selected checkout's current instructions and configuration.

## Maintaining this package

Edit the canonical `skills/`, `scripts/`, and `references/` here. From the
repository root run:

```bash
python scripts/build_particula_plugins.py --sync
python scripts/build_particula_plugins.py --check --output /tmp/particula-plugins
```

The committed OpenCode payload is generated so Git subdirectory installation
works without accessing parent folders or running a prepare/install hook.
CI rejects drift. Plugin versions are independent of the Python library;
change all four plugin manifests, the OpenCode package version and both root
version entries in its shrinkwrap file together. Update release notes and
regenerate the payload. After validation, a version increase on upstream main
automatically publishes `particula-helper-vVERSION` with the tested archives.
Plugin releases do not replace the library release as GitHub Latest or publish
the Python package. Existing releases and historical drafts are preserved.
Archives are also attached to normal Particula releases; npm registry and
public plugin directory publication are separate actions.

# Define a gas reaction mechanism

Use a native mechanism when a gas can react even though it does not condense.
Each reaction specifies the molecules consumed and produced and the kinetic
law that advances it. A binding connects these names to the gas columns in
your aerosol. Choose `GasChemistry` for gas reactions, including optional
CPU budgets and prescribed gas histories. When gas reactions, particle
bulk reactions and reactive uptake must share one coupled solve, put
those channels in a version 2 [ResolvedChemistry mechanism](resolved-chemistry.md).
Keep each reaction in one mechanism to avoid counting it twice.
The [chamber pulse example](../../studies/examples/custom-processes/native_gas_chemistry.py)
contains a complete two-box simulation.

## Replay catalog 1.0.0 offline

Start here to take a named reaction through a box calculation. The
[catalog release](https://github.com/uncscode/particula/tree/74b72439b0eb9a621014a249112d51ad6e5f9ba8/chemistry_catalog)
pins **data**. These instructions use the **development checkout** for
the CLI, Python, example files and assessment scripts. A wheel with the
same library version need not have these features.

Use the complete [Particula source tree](https://github.com/uncscode/particula)
containing this guide revision, including `docs/data` and `chemistry_catalog`.
The older revision linked above identifies the reference data only.
Record the checkout commit with `git rev-parse HEAD` or keep the source
archive and its revision together. Install dependencies once. From the
checkout root in a fresh Python 3.12 environment, run
`python -m pip install -e '.[plot]'` (or `uv pip install -e '.[plot]'`).
A base install suffices for the gas calculations. Use the plotting
extra for the aerosol examples. The optional pytest commands in the
validation study also need pytest and pytest-cov. The shell commands
use Bash. Set up a new directory for each replay. Keep this shell open so the CLI and
Python use the same isolated catalog.

```bash
export ROOT="$PWD"
export PARTICULA_CHEM_CATALOG="$ROOT/.artifacts/replay/catalog.sqlite3"
mkdir -p .artifacts &&
mkdir .artifacts/replay &&
{
    python - <<'PY'
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from particula.dynamics.chemistry.catalog import ChemistryCatalog
from scripts import audit_chemistry_catalog as audit

catalog = ChemistryCatalog()
with TemporaryDirectory() as tmp:
    snapshots = audit._install(catalog, Path(tmp) / "assets")
catalog.path.with_name("release.json").write_text(json.dumps({"snapshots": snapshots}))
print(len(snapshots), "configurations")
PY
} &&
cd "$ROOT/.artifacts/replay" &&
cp "$ROOT"/docs/data/gas-chemistry/{daylight.txt,oh-targets.json} .
```

This checkout-only audit helper rebuilds and checks the archive locally
from `chemistry_catalog/`. Expect `10 configurations` and a successful
copy of both files. **Stop if any step fails.** A failed install can
leave a partial catalog. For a checksum error, restore a matching,
unmodified checkout. To retry, return to the checkout root with
`cd "$ROOT"` and replace `.artifacts/replay` with a fresh path such as
`.artifacts/replay-2` in the setup and later examples. Leave any
previous run intact. No upstream
model downloads or account are needed. For **offline** use skip every
CLI or Python `fetch` call below. The
[WACCM Python export](#export-waccm-offline-in-python) reads the local
manifest directly. In the OH, peroxy and pressure examples,
replace the entire `release = catalog.fetch(...)` line with the following
three lines. The adjacent lock writer still needs the local index.

```python
import json
from pathlib import Path
release = json.loads(Path("release.json").read_text())
```

Choose a calculation. Run only the indicated sections, keeping consecutive
Python blocks for each calculation in one session. Use fresh output names
on repeats. The tables in the [input assessment](../../studies/validation/condensation/gas-chemistry.md#offline-box-checks)
and [per-record results](../../studies/validation/condensation/gas-chemistry.md#catalog-100-coverage)
describe the supported range and how to inspect any other ID.

| Question | Path through this guide |
| --- | --- |
| Can I combine two ozone sinks? | Run the titration and network below. Compare the [conflict rules](#decide-which-channels-can-share-a-box). |
| Can O₂ close this MCM reaction? | [Check the source and the oxygen option](#check-an-mcm-oxygen-budget) before selecting a lock. |
| Does a proposed product change affect my study? | [Inspect MCM corrections](#inspect-a-proposed-mcm-product-correction) or [test a species identity](#test-a-proposed-mcm-species-identity) from a catalog or a York import. |
| Where does the oxygen go? | Compare [MCM 14 production](#account-for-oxygen-from-mcm-14) with [WACCM methane oxidation](#supply-oxygen-for-waccm-methane-oxidation). |
| What maintains OH? | Run the first three Python blocks in [paired boxes](#compare-evolving-and-maintained-oh), then [OH histories](#drive-oh-with-a-concentration-history) through the exposure check. Try supplying both `prescribed=["OH"]` and `forcing=pulse` to the same process. |
| Is a peroxy pool enough? | Run both blocks in [MCM 1000](#diagnose-an-mcm-peroxy-branch). Repeat the dynamic call after dropping one member, even one with a zero concentration. |
| Can pressure supply a collider? | Run the three blocks for [E3SM association](#check-e3sm-peroxynitric-acid-formation). |
| What does 20 ppb NO₂ become? | Run the [pulse](#run-an-isolated-photolysis-box), [synthetic spectrum](#calculate-a-synthetic-branch-frequency) and [Los Alamos day](#replay-a-los-alamos-day) through the results table. Test a copy of `no2.json` with the frequency units changed to `W/m^2`. |
| Do the organic yields predict particle growth? | Follow [organic gas production](#inspect-organic-gas-production) and [vapor transfer](#transfer-one-organic-vapor). Run the examples from the checkout root. |

### Compare titration with a two-reaction network

Select WACCM TSMLT1 by its pinned ID. Inspect the requirements before
binding. Save the [four-column input block](#bind-and-replay-a-closed-gas-box)
as `inputs.json` in the replay directory. Run these commands here once,
skipping the duplicate bind commands in that section.

```bash
W=$(python -c 'import json, sys; print(json.load(sys.stdin)["snapshots"]["waccm"]["id"])' < release.json)
particula chem search --snapshot "$W" --species NO --role reactant
particula chem export "$W/NO_O3" --target lock --output ozone-loss.lock.json
particula chem requirements --lock ozone-loss.lock.json --json
particula chem bind --lock ozone-loss.lock.json --inputs inputs.json --output box.json
particula chem bind --lock ozone-loss.lock.json --inputs box.json --json
```

The last command checks the saved initial state. Advance it on CPU
with no external exchanges. Repeat with [MCM α-pinene 7](#export-a-selected-gas-reaction)
under explicit evolving oxygen closure. Finally add WACCM `NO2_O3` to
the original WACCM loss. NO₂ now feeds a second reaction that produces
NO₃. Give this product its own initially empty column. All three runs
use the same 0.25 m³ volume, 298 K, 95 kPa and 60 elapsed seconds.

```python
import json
from pathlib import Path
from particula.dynamics.chemistry.catalog import ChemistryCatalog
from particula.dynamics.chemistry.catalog.closed_box import bind_closed_box
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.execution.cpu_simulation import CPUSimulation

catalog = ChemistryCatalog(read_only=True)
snapshots = json.loads(Path("release.json").read_text())["snapshots"]
w = snapshots["waccm"]["id"]
m = snapshots["mcm"]["id"]
catalog.export([m + "/7"], "implicit.lock", target="lock")
catalog.export([m + "/7"], "oxygen.lock", target="lock", close_oxygen=True)
pair = [w + "/NO_O3", w + "/NO2_O3"]
catalog.export(pair, "pair.lock", target="lock")
catalog.export([pair[0], m + "/7"], "overlap.lock", target="lock", close_oxygen=True)

def advance(lock, inputs):
    box = bind_closed_box(lock_path=lock, inputs=inputs)
    state = box.aerosol(volume_m3=0.25)
    solver = ChemistrySolver(method="rk23", rtol=1e-9, atol=1e-22)
    gas = GasChemistry(box.bound, solver, track_budget=True)
    gas.initialize_budget(state)
    run = CPUSimulation(state, gas, time_step=box.duration_s)
    run.step(box.duration_s)
    report = gas.report(run.snapshot())
    return {k: v["final"]["mol_m3"] * 1e6 for k, v in report["species"].items()}

print(advance("ozone-loss.lock.json", "box.json"))
print(advance("oxygen.lock", "inputs.json"))
network = json.loads(Path("inputs.json").read_text())
network["columns"].append(dict(name="NO3", initial=0,
    molar_mass_kg_per_mol=0.062004, saturation_ratio=0))
print(advance("pair.lock", network))
```

In µmol/m³, expect about 0.586070 NO and O₃ for WACCM and 0.615928
for MCM. In the pair, NO₃ should reach about 0.00019858 µmol/m³ and
NO + NO₂ + NO₃ must stay at 1 µmol/m³. Keep the lock with its inputs. Once selected, `advance` needs
only the lock and inputs, even on a machine without the SQLite index.

Run each command separately. Expect exit status 2. The first needs
the explicit O₂ policy at **lock creation**. The second double counts
titration even with O₂, so choose one source. The third needs the
NO₃ column added in Python above. A saved lock alone proves none of
these conditions.

```bash
particula chem bind --lock implicit.lock --inputs inputs.json --json
particula chem bind --lock overlap.lock --inputs inputs.json --json
particula chem bind --lock pair.lock --inputs inputs.json --json
```

## Write and bind a mechanism

Save this as `combine.yaml`. It describes a closed bimolecular reaction.
The example values are synthetic.

```yaml
version: 1
basis: mol/m^3-air
species:
  gas:A: {}
  gas:B: {}
  gas:C: {}
reactions:
  - id: combine
    reactants: {gas:A: 1, gas:B: 1}
    products: {gas:C: 1}
    rate: {type: constant, k: 2.0, units: m^3/mol/s}
```

Given an existing `aerosol` with gas names `precursor`, `B` and `C`, bind
the precursor alias. Gas molar masses come from the simulation in kg/mol.
For this reaction C must have the combined molar mass of A and B.

```python
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry

mechanism = ReactionMechanism.load("combine.yaml")
bound = mechanism.bind(aerosol.gas, {"gas:A": "precursor"})
solver = ChemistrySolver(method="rk23", rtol=1e-7, atol=1e-14)
chemistry = GasChemistry(bound, solver)
chemistry.execute(aerosol, time_step=1.0)
```

`ReactionMechanism.from_dict(mapping)` accepts the same records in Python.
`to_dict()` returns an independent normalized mapping. Use
`save("combine.json")` or `save("combine.yaml")` to share a mechanism.
The suffix selects the format. The reader rejects duplicate keys, unknown
versions, unrecognized reaction fields and unsupported rate units.

Version 1 accepts one `photolysis` reaction in a custom gas network with
constant or Arrhenius reactions. For a fixed frequency you can also use a
first-order `constant` rate in `1/s`. Record the light conditions and the
source of the frequency with your inputs.

A single photolysis reaction still requires the reviewed
[isolated CAMx CB6r5 row 1 lock](#run-an-isolated-photolysis-box) through
`bind_closed_box` with the default oxygen policy. The version 1
`e3sm_ho2no2` declaration likewise records a
[specific catalog binding](#check-e3sm-peroxynitric-acid-formation).
A standalone declaration cannot supply its source lock.

A gas ID matches the exact name after `gas:` unless the study supplies an
override. Each ID binds to one distinct existing column. Rebind after
reordering columns or changing a bound molar mass, and prepare a new GPU
owner. Concentrations can change during an ordinary run. Give each species
an optional `elements` mapping such as `{"H": 2, "O": 1}` for elemental
balance checks on reactions with complete compositions. Closed reactions
always undergo molar mass balance validation.
For a worked example, [follow sulfur from gas to particles](../../theory/thermodynamics/elemental-budgets.md#theory-1.3.1-p4)
and see why a balanced reaction can still put an atom in the wrong place.

### Cite a gas reaction

For a direct CPU calculation, use `from particula import citations`. Run
`chemistry.execute(...)` inside `with citations.collect() as calls:`
and read `calls.cite()` after the block. For a `CPUSimulation`, set
`capture_citations=True` when creating the simulation and use
`simulation.cite(mode="observed")` after stepping.
Only accepted cycles contribute to that report. Gas calls made inside
box callbacks or prepared CPU transfers add no direct citations, even
when the enclosing operation succeeds.

The report distinguishes fixed and modified Arrhenius rate laws. For
the isolated E3SM v3.0.0 `HO2NO2f` channel it also identifies the mechanism,
falloff calculation and host coefficients. Keep the source lock, fitted
parameter references and photolysis history with your inputs. A rate law
alone cannot identify those sources, and loading a catalog earns no credit.

### Run a custom network through dusk

For a synthetic 600 s example, let NO react with O₃ while the
[NO₂ photolysis frequency](../../theory/chemistry/ozone-chemistry.md#theory-2.3.2)
falls linearly to zero. This example assumes prompt O₃ formation after
photolysis. The combined reaction consumes one O₂ for atom balance.
Setting its kinetic order to zero makes the branch rate J(t) × [NO₂].
Use this approximation only while O₂ is abundant.

Start with a CPU aerosol `state` at 298 K and 101325 Pa. In the order
NO, NO₂, O₃, O₂, use molar masses of 0.030006, 0.046005, 0.047997 and
0.031998 kg/mol. Multiply the starting concentrations of 4e-10, 2e-9,
1.2e-6 and 8.6 mol/m³ by those masses to initialize the gas in kg/m³.

```python
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.execution.cpu_simulation import CPUSimulation

network = ReactionMechanism.from_dict({
    "version": 1,
    "basis": "mol/m^3-air",
    "species": {
        "gas:NO": {"elements": {"N": 1, "O": 1}},
        "gas:NO2": {"elements": {"N": 1, "O": 2}},
        "gas:O3": {"elements": {"O": 3}},
        "gas:O2": {"elements": {"O": 2}},
    },
    "reactions": [
        {
            "id": "titration",
            "reactants": {"gas:NO": 1, "gas:O3": 1},
            "products": {"gas:NO2": 1, "gas:O2": 1},
            "rate": {"type": "constant", "k": 1.1e4, "units": "m^3/mol/s"},
        },
        {
            "id": "light",
            "reactants": {"gas:NO2": 1, "gas:O2": 1},
            "products": {"gas:NO": 1, "gas:O3": 1},
            "orders": {"gas:O2": 0},
            "rate": {"type": "photolysis", "units": "1/s"},
        },
    ],
})
history = {
    "format": "particula.photolysis/1",
    "channel": "light",
    "branching_included": True,
    "units": "1/s",
    "times_s": [0, 600],
    "series": {
        "source": "model",
        "provenance": "Synthetic linear dusk",
        "interpolation": "linear",
        "max_gap_s": 600,
        "values": [0.008, 0],
        "qc": [0, 0],
    },
}
solver = ChemistrySolver(method="rk23", rtol=1e-9, atol=1e-20)
process = GasChemistry(network.bind(state.gas), solver, photolysis=history)
process.initialize_budget(state)
run = CPUSimulation(state, process, time_step=600)
run.step(600)
report = process.report(run.snapshot())
print(report["channels"]["light"]["extent_mol_m3"])
```

Match `channel` to the reaction ID. Supply a branch frequency in 1/s
at every sample, following the [history rules](#run-an-isolated-photolysis-box).
The final sample sets the end of coverage. RK23 evaluates J at each stage
and splits steps at sample times. Use `previous` for a stepped series.
Keep all gases freely evolving, include each elemental composition and use
a scalar absolute tolerance. The report saves the history in
`report["photolysis"]`. Supply the same history and provenance on restart.

For a full day, [follow 20 ppb of NO₂ through a synthetic mountain day](../../studies/examples/custom-processes/no2_day.py).
The CPU example builds the state above with a different temperature,
pressure and starting inventory. Compare noon NO with the amount left
six hours after sunset. It changes the dry air pair independently of the
light history, so the height labels isolate chemistry and density effects.
For a light history derived from spectral data, see
[how to calculate a branch frequency](#calculate-a-synthetic-branch-frequency).

## Import an NCAR mechanism

Convert a single gas phase in NCAR Mechanism Configuration 1.3.0 to a
native file. The [gas example](../../studies/examples/custom-processes/native_gas_chemistry.py)
download bundle includes both the A + B → C input and its converted JSON.
Run from the extracted bundle or repository root to reproduce the conversion.

```bash
python -m particula.dynamics.chemistry.ncar docs/data/gas-chemistry/combine-ncar.yaml combine-native.json
```

Load the output with `ReactionMechanism.load` and bind it as above.
When the source supplies molecular weights for all species with a net gain
or loss, the converter checks reaction mass balance before writing. Binding
checks the supplied weights in kg/mol against the simulation gas columns. This converter supports irreversible Arrhenius reactions
with one or two distinct unit-coefficient reactants, positive integer product
coefficients and ordinary evolving species. It accepts either `C` in kelvin or
`Ea` in joules per molecule. Pressure-dependent rates, fixed reservoirs,
other reaction types and unrecognized fields produce an error before export.
[NCAR rate definition](https://github.com/NCAR/MechanismConfiguration/blob/2069f9c97f08399b34ca3dcb104d3a5bf596ce40/docs/source/v1/reactions/arrhenius.rst)

## Select chemistry from an atmospheric model

Use the reaction catalog when you need a published equation and rate law in a
Particula box. For example, a study of ozone loss by NO can use one WACCM
reaction from a whole-atmosphere mechanism. Fetch a versioned Particula chemistry catalog release, retrieve a named source recipe, or import a local
model case. Particula indexes released reaction records and local source imports
in a SQLite catalog. Named source imports also retain the original files. The Python API and CLI use the same catalog.

### Choose the source files

| Import key | Source files and scientific choices |
| --- | --- |
| `waccm` | Use the `chem_mech.in` from your case or the pinned TSMLT1 mechanism. Some rates refer to CAM routines, and photolysis requires a light field. [TSMLT1 mechanism](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/pp_waccm_tsmlt_mam4/chem_mech.in) |
| `e3sm` | Choose a tagged EAM chemistry option. The v3.0.0 chemUCI–Linoz v3–MAM5–VBS file describes both molecular channels and yields into volatility classes. Keep the prescribed oxidants and aerosol treatment associated with that option. [E3SM mechanism](https://github.com/E3SM-Project/E3SM/blob/v3.0.0/components/eam/src/chemistry/pp_chemuci_linozv3_mam5_vbs/chem_mech.in) |
| `mcm` | In York's exporter, select the emitted precursors, inorganic chemistry and generic rates needed for your study. Download the KPP equations and retain the corresponding rate definitions and species table. Reactions that reference RO₂ use a sum of concentrations from the selected mechanism. [York exporter](https://mcm.york.ac.uk/MCM/export) · [Versioned archive](https://www.mcm.york.ac.uk/MCM/about/archive) |
| `wrf-chem` | Select the KPP equation file for the specific gas chemistry and aerosol configuration, such as MOZART with four-bin MOSAIC in v4.6.1. The mechanism includes comments about species omitted from the active equations and calls to WRF-supplied rate functions. [WRF-Chem equations](https://github.com/wrf-model/WRF/blob/v4.6.1/chem/KPP/mechanisms/mozart_mosaic_4bin/mozart_mosaic_4bin.eqn) |
| `cmaq` | Use the named mechanism's definition file. For example, CRACMM2 uses lumped organics, diagnostic species and rates that refer to other expressions. Preserve the source species names when deciding which channels can close a gas budget. [CMAQ 5.5 CRACMM2](https://github.com/USEPA/CMAQ/blob/5.5/CCTM/src/MECHS/cracmm2/mech_cracmm2.def) |
| `camx` | Match the versioned chemistry-parameter file to the gas mechanism selected in the model. The recipe pairs the EPA rate deck with the CAMx 7.20 CMC gain/loss and flux tables from a pinned source mirror. Local imports accept the matching pair or a numbered `mech.*` equation listing via `--companion`. Particula recognizes the ozone titration entry in the exact EPA CB6r5 parameter file below. [CMC source mirror](https://github.com/wcd940816/camx7.2modified/tree/dc4351b4dd5499cc53fc230317875ab831772473/src.v7.20/CMC) · [EPA CB6r5 parameters for CAMx 7.2](https://epa-2022-modeling-platform.s3.amazonaws.com/Model_jobs_v2/2022he_CAMx_base_12US2/CAMx7.2.chemparam.CB6r5_CF2E_NH3Rscale0) · [CAMx guide, §3.1](https://camx.com/Files/CAMxUsersGuide_v7.20.pdf) |
| `pmcamx` | Select the source archive for the biomass-burning aerosol treatment used in your case. Import `CAMx4.chemparam.7.CB5` for gas rates or `SOAP/soachem.f` as the primary file to inspect precursor oxidation, low/high-NOₓ yields and volatility-bin aging. Recipes `pmcamx-soap` and `pmcamx-soap-alt` select the base and alternative VBS schemes. Use the [organic gas diagnostic](#inspect-organic-gas-production) for a single call with host inputs. Particle formation requires additional physics. [Archived PMCAMx-SR sources](https://doi.org/10.5281/zenodo.4071362) · [Comparison of biomass-burning schemes](https://doi.org/10.5194/gmd-14-2041-2021) |

For a local CAMx or PMCAMx gas deck, inspect `metadata.source_rate_units`
in the reaction record. The pinned decks use molecular concentrations and
seconds. Local decks can declare `molecular units` or `ppm units` as a
distinct clause in the Description header. For a bimolecular reaction these
mean cm³ molecule⁻¹ s⁻¹ and ppm⁻¹ min⁻¹, respectively. The catalog preserves
declared ppm rates for inspection. Native export requires an implemented
conversion. If the evidence is missing or conflicting, the concentration and
time units are null in the record and the study lock.
[CAMx 7.20 guide, §3.1](https://www.camx.com/Files/CAMxUsersGuide_v7.20.pdf)

### Export a selected gas reaction

For an **online download**, run `particula chem fetch` for the latest stable
catalog release. Pin version 1.0.0 as shown below to reproduce this study.
For an online Python download, replace the `release = json.loads(...)` line
in the WACCM example with `release = ChemistryCatalog().fetch(catalog_version="1.0.0")`.
Both request a remote checksum even with a local index. If you followed
the [offline setup](#replay-catalog-100-offline), go straight to the CLI
search or [Python export](#export-waccm-offline-in-python). Catalog data
versions are independent of the installed Particula version.

Catalog 1.0.0 contains all 19,655 entries from the ten pinned configurations.
Of these, 2,304 convert individually by default and seven more use
`--close-oxygen` for NO + O₃. Separately, 3,833 isolated selections offer
`--reservoir O2` for [peroxy branches](#track-oxygen-from-one-mcm-peroxy-branch),
[other MCM products](#keep-no2-in-the-rate-for-mcm-11),
[MCM oxygen uptake](#supply-oxygen-when-oh-returns-in-mcm-16373),
[ozone reactions](#choose-a-radical-and-ozone-source),
[methane oxidation](#supply-oxygen-for-waccm-methane-oxidation)
or [other host model rows](#compare-methylperoxy-loss-in-two-host-models).
A conversion still needs a compatible gas layout
and a box scenario. Every entry retains its
reported chemistry and source location. For example, you can inspect and lock
both PMCAMx SOAP yield schemes. Entries that require host physics report the
reason when you request a native export. The two MCM configurations overlap.
[NCAR WACCM](https://www.cesm.ucar.edu/working-groups/whole-atmosphere/code) ·
[University of York MCM citation guidance](https://www.mcm.york.ac.uk/MCM/about/cite)

Fetch the ZIP once, then search and export offline. Particula verifies its
SHA-256 checksum and indexes its records alongside your local studies.
Use `particula chem fetch --json` for the release tag, snapshot IDs and citations.
A named import such as `particula chem fetch waccm` retrieves or reuses the
original upstream files when you need to audit or regenerate the conversion.
Set `PARTICULA_CHEM_CATALOG` to choose a SQLite path. The default is
`particula/chemistry.sqlite3` under the user's cache directory.

```bash
particula chem fetch --catalog-version 1.0.0
particula chem search --source waccm --species NO --role reactant --json
```

For a local case, use the import command below.

```bash
particula chem import waccm chem_mech.in --release MY_TAG --mechanism MY_CASE
```

Record the origin of local inputs with the
study. A snapshot ID pins the host, release, mechanism, optional aerosol
scheme, input digests and importer version. Use `--snapshot ID` to search just
that import. Pass a snapshot ID to export to lock its complete inventory.

For local MCM and WRF-Chem mechanisms, include the companion species file
with `--companion` when it defines the reservoirs. The importer applies
individual `#SETFIX` and `#SETVAR` overrides in file order. If different files
set the same species to conflicting types, consolidate those overrides into
one file. Expand KPP group selectors such as `ALL_SPEC` into individual names
before import.

Choose the result for `NO_O3`, the reaction NO + O₃ → NO₂ + O₂. Copy its
exact ID from the search results into `REACTION_ID` below. Inspect the
record before exporting, particularly when another source has a different
Arrhenius coefficient or assumes that a product belongs to a background
reservoir.

```bash
REACTION_ID='replace-with-the-returned-ID'
particula chem show "$REACTION_ID" --json
particula chem requirements "$REACTION_ID" --json
particula chem export "$REACTION_ID" --target lock --output ozone-loss.lock.json
particula chem export --lock ozone-loss.lock.json --target native --output ozone-loss.json
```

Load the CLI output in Python.

```python
from particula.dynamics.chemistry import ReactionMechanism

mechanism = ReactionMechanism.load("ozone-loss.json")
```

#### Export WACCM offline in Python

Start in the replay directory from the [offline setup](#replay-catalog-100-offline).
This alternative needs no CLI export. Use the local `release.json` to
select the exact snapshot even if other WACCM imports share the index.
The index supplies the reaction record for the lock.

```python
import json
from pathlib import Path
from particula.dynamics.chemistry.catalog import ChemistryCatalog

catalog = ChemistryCatalog(read_only=True)
release = json.loads(Path("release.json").read_text())
snapshot = release["snapshots"]["waccm"]["id"]
catalog.export([f"{snapshot}/NO_O3"], "ozone-loss-python.lock.json", target="lock")
```

Replay the lock with an empty ID list. This step needs only the lock
and a compatible Particula installation. It works in a new Python session
without the index or manifest.

```python
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.catalog import ChemistryCatalog

catalog = ChemistryCatalog(read_only=True)
catalog.export([], "ozone-loss-python.json", lock_path="ozone-loss-python.lock.json")
mechanism = ReactionMechanism.load("ozone-loss-python.json")
print(mechanism.to_dict()["reactions"][0]["id"])
```

Expect the original WACCM `source_snapshot` from `release.json` followed by
`/NO_O3`. The lock also pins the catalog revision (`:catalog@…`), so its
reaction ID is longer. Keep both files with the study.

#### Check the WACCM rate

For a complete box calculation, follow the [titration example](#compare-titration-with-a-two-reaction-network).
If you already have an `aerosol` and loaded either native file as
`mechanism`, give the box gas columns named `NO`, `O3`,
`NO2` and `O2`. Start NO and O₃ at 1 µmol/m³ each by setting each reactant's
concentration in kg/m³ to `1e-6 * molar_mass_kg_per_mol`. Set the product
concentrations to zero and the box temperature to 298 K. Advance the gas
chemistry alone.

```python
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry

solver = ChemistrySolver(method="rk23", rtol=1e-8, atol=1e-16)
GasChemistry(mechanism.bind(aerosol.gas), solver).execute(aerosol, time_step=60.0)
```

After 60 s, each reactant should have 0.586070 µmol/m³ remaining.
The analytical bimolecular solution is $c(t)=c_0/(1+k c_0 t)$ with $k$ in
m³ mol⁻¹ s⁻¹. [Original WACCM rate](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/pp_waccm_tsmlt_mam4/chem_mech.in#L785)

Inspect dependencies before expanding a single reaction into a pathway.
A photolysis rate needs a channel-specific frequency in s⁻¹. Check the
source equation and rate alongside the export diagnostic. Catalog 1.0.0
matches the letters `hv` inside `HVMK` in MCM full reaction 16371 even
though the equation lists no photon. A zero in a CAMx or PMCAMx deck
can stand for a host-supplied rate. Check the host before treating a
reaction as inactive. For CAMx CB6r5 row 1, see the
[isolated NO₂ experiment](#run-an-isolated-photolysis-box).

A volatility class needs a partitioning model to predict particle mass.
A hidden oxygen
reservoir can supply atoms that a closed native mechanism must account for.
For the reviewed NO + O₃ channel, `--close-oxygen` at lock creation or direct native export explicitly
includes O₂ in the closed gas inventory when the host treats it implicitly
or as a prescribed species. Provide its gas column when binding the result.
Retain such source records for comparison and check their export diagnostics
before selecting chemistry for a run. To trace a supported gas mechanism
into the implementation with CodeGraph, explore `ReactionMechanism.bind`
and `GasChemistry.execute`.

For MCM v3.3.1 α-pinene reaction 7, create a new lock with
`--close-oxygen`. Adding the flag while replaying a default lock fails.
The listed equation lacks two oxygen atoms on the product side. This
choice supplies them as evolving O₂. The report keeps the original
atom difference visible beside the closure decision. The same initial conditions
give 0.615928 µmol/m³ of each reactant after 60 s. Choose one source for
this pathway. Combining it with WACCM `NO_O3` would count the loss twice.
Native export rejects this overlap across snapshots.

### Check an MCM oxygen budget

Two extra oxygen atoms in the listed products could come from one O₂.
How do you tell whether the reaction supports that interpretation?
After the [offline setup](#replay-catalog-100-offline), compare two
complete MCM entries in the replay directory. Inspect the default
blockers and look for a separate `reservoir_option`.

```python
import json
from pathlib import Path
from particula.dynamics.chemistry.catalog import ChemistryCatalog

catalog = ChemistryCatalog(read_only=True)
snapshot = json.loads(Path("release.json").read_text())["snapshots"]["mcm-full"]

def inspect_channel(label):
    rid = snapshot["id"] + "/" + label
    return catalog.requirements([rid])["channels"][rid]

for label in ("11918", "16373"):
    channel = inspect_channel(label)
    print(label, channel["equation"], channel["source_atom_delta"])
    print(channel["blockers"])
    option = channel.get("reservoir_option")
    if option:
        print(option["declaration"], option["inputs"])
```

Both show `{'O': 2.0}` and fail default conversion. **Stop at 11918.**
The listed product places the substituents at different ring positions
from the parent. Adding O₂ would balance the atoms while leaving the
[structural discrepancy](../../studies/validation/condensation/gas-chemistry.md#why-121-candidates-stay-blocked)
unresolved. For [16373](#supply-oxygen-when-oh-returns-in-mcm-16373),
the declaration gives −1 O₂ per event and zero kinetic order in O₂.
Follow that example only if you can justify excess oxygen throughout.

For two more examples in the bundled complete snapshot, inspect `"9456"`
and `"14940"`. Select one at a time with `reservoir="O2"` and bind with
`accept_excess_oxygen=True`. For 9456, budget two O₂ per OH attack on
TM123B through the 0.21 branch. For 14940, budget one O₂ per HODMSO2
reaction with NO. This assumes that every such event produces dimethyl
sulfone. Check the [competing sulfur pathway](../../studies/validation/condensation/gas-chemistry.md#two-oxygen-budgets-for-hydroperoxyl-formation)
before using that assumption. Both rates have zero order in O₂.

To check production, try `"14963"` and `"11"`. Both lack two product
oxygen atoms. Only [11](#keep-no2-in-the-rate-for-mcm-11) has evidence
for one O₂ product. Keep each full ID in its own lock, even when the
[α-pinene and complete listings overlap](../../studies/validation/condensation/gas-chemistry.md#compare-the-two-mcm-inventories).

### Inspect a proposed MCM product correction

A missing product can change the chemistry even when an oxygen reservoir
could close the atom budget. For example, BCLKET preserves the carbon
skeleton of BCKBOO, including its four-membered ring. BCKET has an
additional ring that an O₂ adjustment cannot explain.

These six alternatives are **Particula hypotheses, unconfirmed by York**.
The numbers are complete KPP labels from the
[York 3.3.1 archive](https://mcm.york.ac.uk/MCM/about/archive).
The default selection retains the source equation and its export blocker.
Each alternative keeps the source rate and applies to one isolated channel.

| Label and source | Proposed product edit | Separate O₂ term per event |
| --- | --- | --- |
| [14916](https://mcm.york.ac.uk/MCM/species/C1H4C5CO3) | Add reactive O₃ to C1H4C5CO2H on the 0.15 branch. Keep the 0.41 peracid branch 14915 separate. | None |
| [9220](https://mcm.york.ac.uk/MCM/species/DM124O2) | Replace the returned DM124O2 radical with DM124O and retain NO₂. | Release one |
| [16284, 16285, 16286](https://mcm.york.ac.uk/MCM/species/BCKBOO) | Replace BCKET with [BCLKET](https://mcm.york.ac.uk/MCM/species/BCLKET) in the NO, NO₂ and SO₂ channels. | None |
| [14551](https://mcm.york.ac.uk/MCM/species/C626O) | Replace C622CO3 with [C517CO3](https://mcm.york.ac.uk/MCM/species/C517CO3). The listed reaction creates C₁H₂O per event. | Consume one at zero kinetic order |

Start with **one** source. After the [offline setup](#replay-catalog-100-offline),
use the installed catalog snapshot in the replay directory.

```python
import json
from pathlib import Path
from particula.dynamics.chemistry.catalog import ChemistryCatalog

catalog = ChemistryCatalog(read_only=True)
sid = json.loads(Path("release.json").read_text())["snapshots"]["mcm-full"]["id"]
```

Alternatively, run this block in the directory with the three unmodified
York files. For a named source download, replace the entire `import_file`
call with `sid = catalog.fetch("mcm-full")`. The IDs differ across imports.

```python
from particula.dynamics.chemistry.catalog import ChemistryCatalog

catalog = ChemistryCatalog()
sid = catalog.import_file(
    "mcm", "mcm_3-3-1_kpp_complete.eqn", release="3.3.1", mechanism="local",
    companions=["mcm_3-3-1_kpp_constants_mcm.f90", "mcm_3-3-1_species_complete.tsv"],
)
```

In either session, query by proposed product. Ordinary search still finds
the source products. Check the rationale and `issue` before selecting.
For a catalog fetch, direct MCM import or named source fetch, the CLI
reports matches on standard error unless you use `--json`. The complete
3.3.1 source has 26 proposals (six product edits, four species changes,
[two C₅ peracids](#test-the-methyl-position-in-a-c5-peracid),
[four nitrolactones](#test-nitrate-position-in-a-lactone) and
[ten alternate epoxide reactants](#test-an-alternate-reactant-for-epoxide-cleavage)) and
13 diagnostic losses. The source stays unchanged.
Matching subsets and relabeled equations can give an advisory. Only the
complete pinned source with both companions or its catalog 1.0.0 conversion
can apply a proposal.

```python
hit, = catalog.corrections(snapshot=sid, product="DM124O")
rid = hit["id"]
option = catalog.show(rid)["correction_option"]
print(rid, option["equation"], option["effective_equation"], option["rationale"])
if option["issue"]:
    raise ValueError(option["issue"])
report = catalog.requirements(rid, correction=option["id"])
print(report["channels"][rid]["native_reaction"])
catalog.export(rid, "radical.lock", target="lock", correction=option["id"])
catalog.export([], "radical.json", lock_path="radical.lock")
```

Expect DM124O + NO₂ + O₂, with kinetic orders of one for DM124O2 and
NO₃. The CLI uses the same options. In the same catalog, use the reaction
ID printed above and keep the quotes around it.

```bash
particula chem corrections --product DM124O --json
RID='replace-with-the-returned-reaction-ID'
particula chem requirements "$RID" --correction mcm-3.3.1-9220 --json
particula chem export "$RID" --correction mcm-3.3.1-9220 --target lock --output choice.lock
particula chem export --lock choice.lock --output choice.json
```

Keep the lock with the study. It records the original reaction, the
correction ID, database version and SHA-256, and the effective native
reaction. Replay checks these against the installed correction data.
Choose one source and one correction per lock. Do not combine this option
with `--reservoir` or `--close-oxygen`.

For `mcm-3.3.1-14551`, stop at the lock. The first-order KDEC law assumes
rapid oxygen capture and cannot model oxygen limitation. Use
[`bind_closed_box`](#bind-and-replay-a-closed-gas-box) with C626O, C517CO3
and O₂ columns, `accept_excess_oxygen=True` and strictly more initial
O₂ than C626O in mol/m³. Only O₂ may be maintained, with positive targets.
The [oxygen uptake example](#supply-oxygen-when-oh-returns-in-mcm-16373)
shows the signed supply convention. Balancing atoms and reproducing the
rate law cannot establish which product nature forms.

### Test a proposed MCM species identity

A species change affects every reaction that uses the name. For example,
York lists the same structure for
[MACRNBCO3H](https://mcm.york.ac.uk/MCM/species/MACRNBCO3H) and the acid
[MACRNBCO2H](https://mcm.york.ac.uk/MCM/species/MACRNBCO2H). Terminating
the acylperoxy radical with H gives a peracid on the 0.41 branch and
releases one O₂. The separate 0.15 branch still forms the acid and O₃.

These four **unconfirmed Particula hypotheses** use distinct gas columns
ending in `_P1`. Each retains its complete KPP rate expression. The
reaction families follow [Jenkin et al. (2019), R2b and R6a](https://doi.org/10.5194/acp-19-7691-2019).
That analogy cannot identify these particular products or validate the yields.

| Formation | Change at the product site | Proposed column and formula | kg/mol | Source rate |
| --- | --- | --- | --- | --- |
| [5850](https://mcm.york.ac.uk/MCM/species/ETOMENO3) | C–N to C–O–N | ETOMENO3_P1, C₃H₇NO₄ | 0.121092 | KRO2NO × 0.019 |
| [15529](https://mcm.york.ac.uk/MCM/species/C139NO3) | C–O–O–N to C–O–N | C139NO3_P1, C₁₃H₂₁NO₆ | 0.287312 | KRO2NO × 0.134 |
| [16017](https://mcm.york.ac.uk/MCM/species/C1212NO3) | C–O–O–N to C–O–N | C1212NO3_P1, C₁₂H₁₉NO₇ | 0.289284 | KRO2NO × 0.132 |
| [13832](https://mcm.york.ac.uk/MCM/species/MACRNBCO3H) | –C(=O)OH to –C(=O)OOH | MACRNBCO3H_P1, C₄H₇NO₇ | 0.181100 | KAPHO2 × 0.41 |

Use `catalog` and `sid` from [one source above](#inspect-a-proposed-mcm-product-correction).
Compare both structures and their masses. The gas box uses the same
abridged atomic weights for all columns. The source's tabulated g/mol
value is separate. For each loss, inspect the atom difference (products
minus reactants) after changing only the identity.

```python
hit, = catalog.corrections(snapshot=sid, product="MACRNBCO3H")
rid = hit["id"]
option = hit["correction_option"]
if option["issue"]:
    raise ValueError(option["issue"])
print(option["species_change"])
for loss in option["losses"]:
    print(loss["label"], loss["identity_only_atom_delta"], loss["blocked_reason"])
catalog.export(rid, "peracid.lock", target="lock", correction=option["id"])
```

All nine losses of these four species remain blocked. Run `particula chem corrections` without
`--product` to include loss diagnostics. Each shows the original equation
and why it is blocked. The nitrate photolyses (5869, 15550,
16038) now balance but lack supplied frequencies. The OH reactions
5870, 13837 and 13838 lack two H and one O. Reactions 15551 and 16039
still lack two H and involve ring opening. Photolysis 13839 leaves one
carbon unaccounted for. No missing product is assumed.

Use the lock with `bind_closed_box` and one isolated CPU gas process.
A detached native export would lose the identity evidence. Omit the
original species column. After budget initialization, use the process
to prescribe or evolve participating gases. Direct concentration edits
invalidate the isolated budget.

On restart, the budget checks prescribed gases against their targets
and compares changes in evolving gases with the saved reaction extent.
If you prescribe every participating gas, reservoir exchange offsets
every chemical change. Concentrations then cannot reveal an edited
extent. Keep the original checkpoint and leave at least one reacting
gas free to evolve if you need this independent check.

In this synthetic five-second experiment, hold O₂ fixed so its removal
measures the oxygen released by 13832.

```python
from particula.dynamics.chemistry.catalog.closed_box import bind_closed_box
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.execution.cpu_simulation import CPUSimulation

doses = [
    ("HO2", 0.033006, 1e-8),
    ("MACRNBCO3", 0.180092, 1e-8),
    ("MACRNBCO3H_P1", 0.181100, 0),
    ("O2", 0.031998, 4e-8),
]
inputs = dict(
    format="particula.closed-gas-inputs/1", provenance="Synthetic equal doses",
    temperature_K=285, pressure_Pa=95000, duration_s=5, units="mol/m^3",
    columns=[
        dict(name=name, molar_mass_kg_per_mol=mass, initial=dose, saturation_ratio=0)
        for name, mass, dose in doses
    ],
)
box = bind_closed_box(lock_path="peracid.lock", inputs=inputs)
gas = GasChemistry(
    box.bound, ChemistrySolver(rtol=1e-10, atol=1e-22), prescribed=["O2"]
)
state = box.aerosol(0.25)
gas.initialize_budget(state)
sim = CPUSimulation(state, gas, time_step=5)
sim.step(5)
report = gas.report(sim.snapshot())
print(report["channels"][rid]["extent_mol_m3"])
print(report["species"]["O2"]["replacement"]["mol_m3"])
```

Expect about **1.66616 × 10⁻⁹ mol/m³** of peracid and the same magnitude
of **negative** O₂ replacement. With equal initial doses $c_0$, the
extent is $c_0 u/(1+u)$ with $u=k c_0 t$. Use
$k=0.41(5.2\times10^{-13})\exp(980/T)$ in cm³ molecule⁻¹ s⁻¹ and
multiply by $6.02214076\times10^{17}$ for m³ mol⁻¹ s⁻¹. O₂ contributes
no kinetic order. Remove `prescribed=["O2"]` to let O₂ accumulate instead.

### Test the methyl position in a C5 peracid

Hydrogen termination of an acylperoxy radical should preserve its carbon
skeleton and release one O₂ [on branch R6a](https://doi.org/10.5194/acp-19-7691-2019).
In two York reactions, the methyl group in the listed product lies on
the opposite alkene carbon from the one in the radical. Both products
have formula C₅H₆O₄. Atom balance alone cannot distinguish them.

| Complete KPP label | York product | Proposed gas column | Methyl position from the peracid | Source rate |
| --- | --- | --- | --- | --- |
| [7750](https://mcm.york.ac.uk/MCM/species/MC3CODBCO3) | C5PACALD2 | MC3CODBCO3H_P1 | α | KAPHO2 × 0.41 |
| [7761](https://mcm.york.ac.uk/MCM/species/C3MCODBCO3) | C5PACALD1 | C3MCODBCO3H_P1 | β | KAPHO2 × 0.56 |

The corresponding peroxyacyl nitrates retain the radicals’ methyl positions.
The [MCM 3.2 archive](https://mcm.york.ac.uk/MCM/about/archive) also
supports these assignments. Its earlier peracids MC3ODBCO3H and C4CODBCO3H
have photolysis branches that retain the peracid group in CH3COCO3H and
HCOCO3H, respectively. The [2015 isoprene supplement](https://acp.copernicus.org/articles/15/11433/2015/)
already uses the current York pairing.

The two **unconfirmed Particula hypotheses** leave alkene geometry
unspecified, as in the radicals. The structures share connectivity with
C5PACALD1 and C5PACALD2, respectively, but York specifies Z geometry for
both. Those identities fit the separate hydroperoxyaldehyde pathways
16372 and 16396 in [Jenkin et al. (2015), Fig. 9](https://doi.org/10.5194/acp-15-11433-2015).
Neither proposal changes those pathways or inherits any product losses.
Omit both York isomers when binding the proposed column.

Use [one source](#inspect-a-proposed-mcm-product-correction) and the
five-second experiment above. Keep the same temperature, pressure and
initial doses. Change only the reaction lock and the two organic columns.
Each pass runs one isolated box with O₂ held fixed.

```python
for radical in ("MC3CODBCO3", "C3MCODBCO3"):
    product = radical + "H_P1"
    hit, = catalog.corrections(snapshot=sid, product=product)
    option = hit["correction_option"]
    if option["issue"]:
        raise ValueError(option["issue"])
    rid = hit["id"]
    lock = product + ".lock"
    catalog.export(rid, lock, target="lock", correction=option["id"])
    columns = [dict(c) for c in inputs["columns"]]
    columns[1].update(name=radical, molar_mass_kg_per_mol=0.129091)
    columns[2].update(name=product, molar_mass_kg_per_mol=0.130099)
    box = bind_closed_box(lock_path=lock, inputs=dict(inputs, columns=columns))
    gas = GasChemistry(
        box.bound, ChemistrySolver(rtol=1e-10, atol=1e-22), prescribed=["O2"]
    )
    state = box.aerosol(0.25)
    gas.initialize_budget(state)
    sim = CPUSimulation(state, gas, time_step=5)
    sim.step(5)
    report = gas.report(sim.snapshot())
    print(product, report["channels"][rid]["extent_mol_m3"],
          report["species"]["O2"]["replacement"]["mol_m3"])
```

Expect **1.66616 × 10⁻⁹** and **2.14498 × 10⁻⁹ mol/m³** of peracid,
respectively, with equal and opposite O₂ replacement. The difference
comes from the source branch factors. This checks the assumed rates
and budgets. It cannot establish the actual products or yields.

For the propyl isomers in 10271 and 10631, the peracids and the
peroxyacyl nitrates both match the opposite radical. Both propyl
families also feed the same radical in 10257 and 10617. Changing only
the products would leave conflicting precursor assignments. The
[IPRBQCO](https://mcm.york.ac.uk/MCM/species/IPRBQCO) reaction 10626
still gains one oxygen atom with either isomer. All three remain blocked.

### Test nitrate position in a lactone

Does oxidation of the alkoxy radical retain the nitrate on the adjacent
carbon? In [NBZFUO](https://mcm.york.ac.uk/MCM/species/NBZFUO), the
alkoxy site is C3, next to the lactone carbonyl at C2. The nitrate is on
C4. Reaction with O₂ can form HO₂ and a carbonyl at C3
([Saunders et al., reaction 21](https://acp.copernicus.org/articles/3/161/2003/acp-3-161-2003.pdf#page=10)).
York's [NBZFUONE](https://mcm.york.ac.uk/MCM/species/NBZFUONE) has
these positions reversed. The two isomers have the same mass.

These four **unconfirmed Particula hypotheses** keep the C4 nitrate
and leave stereochemistry unspecified. Each consumes one radical and
one O₂ and forms one HO₂ and one proposed molecule.

| Formation and radical | Proposed gas column | kg/mol | Competing ring opening | Blocked OH loss |
| --- | --- | --- | --- | --- |
| [8296, NBZFUO](https://mcm.york.ac.uk/MCM/species/NBZFUO) | NBZFUONE_P1 | 0.161069 | 8295 | 8297 |
| [9894, NEBFUO](https://mcm.york.ac.uk/MCM/species/NEBFUO) | NEBFUONE_P1 | 0.189123 | 9893 | 9895 |
| [10248, NPBFUO](https://mcm.york.ac.uk/MCM/species/NPBFUO) | NPBFUONE_P1 | 0.203150 | 10247 | 10249 |
| [10596, NIPBFUO](https://mcm.york.ac.uk/MCM/species/NIPBFUO) | NIPBFUONE_P1 | 0.203150 | 10595 | 10597 |

The [MCM v3.1 protocol, §2.3](https://acp.copernicus.org/articles/5/641/2005/acp-5-641-2005.pdf#page=5)
describes ring opening. The complete KPP file gives each competing
branch and each formation half of KDEC. Selecting formation alone uses
**5 × 10⁵ s⁻¹** times the radical concentration, with zero kinetic order
in O₂. The isolated radical can therefore convert completely. The factor
0.5 sets the rate here and does not cap conversion at 50%. This experiment
cannot establish a branching yield or predict oxygen limitation.

Replacing the C4 nitrate group with OH reproduces the listed hydroxy
product, for example [BZFUCO](https://mcm.york.ac.uk/MCM/species/BZFUCO).
That comparison tests connectivity only. With either isomer, the OH
reaction loses one oxygen atom. All four losses remain diagnostic. The
selection changes no downstream reaction.

Use `catalog` and `sid` from [one source](#inspect-a-proposed-mcm-product-correction).
Omit the York product column and supply strictly more initial O₂ than
radical in mol/m³. Explicitly accept excess O₂ throughout. Only O₂ may
be maintained and every target must be positive.

```python
from particula.dynamics.chemistry.catalog.closed_box import bind_closed_box
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.execution.cpu_simulation import CPUSimulation

hit, = catalog.corrections(snapshot=sid, product="NBZFUONE_P1")
rid, option = hit["id"], hit["correction_option"]
if option["issue"]:
    raise ValueError(option["issue"])
print(option["effective_equation"], option["losses"][0]["blocked_reason"])
catalog.export(rid, "lactone.lock", target="lock", correction=option["id"])
doses = [
    ("NBZFUO", 0.162077, 1e-8), ("O2", 0.031998, 8.0),
    ("HO2", 0.033006, 0), ("NBZFUONE_P1", 0.161069, 0),
]
inputs = dict(
    format="particula.closed-gas-inputs/1", provenance="Synthetic oxidation",
    accept_excess_oxygen=True, temperature_K=298, pressure_Pa=101325,
    duration_s=5e-7, units="mol/m^3",
    columns=[
        dict(name=name, molar_mass_kg_per_mol=mass, initial=dose, saturation_ratio=0)
        for name, mass, dose in doses
    ],
)
box = bind_closed_box(lock_path="lactone.lock", inputs=inputs)
gas = GasChemistry(
    box.bound, ChemistrySolver(rtol=1e-10, atol=1e-22), prescribed=["O2"]
)
state = box.aerosol(0.25)
gas.initialize_budget(state)
sim = CPUSimulation(state, gas, time_step=box.duration_s)
sim.step(box.duration_s)
report = gas.report(sim.snapshot())
print(report["channels"][rid]["extent_mol_m3"])
print(report["species"]["O2"]["replacement"]["mol_m3"])
```

At 0.5 µs, expect an extent of 10⁻⁸ × (1 − exp(−0.25)), about
**2.21199 × 10⁻⁹ mol/m³**. Fixed O₂ needs positive replacement equal
to that extent. Remove `prescribed=["O2"]` to let O₂ decrease with zero
replacement.

### Test an alternate reactant for epoxide cleavage

Which starting radical could give both fragments in reaction 7773?
[York’s TLEMUCO](https://mcm.york.ac.uk/MCM/species/TLEMUCO) and its
[peroxy precursor](https://mcm.york.ac.uk/MCM/species/TLEMUCO2) place
the radical group next to the ketone. The proposed TLEMUCO_P1 puts
the alkoxy group next to the epoxide and OH next to the ketone. These
isomers have the same mass. Supply a separate initial amount for the
proposed isomer. Leave out TLEMUCO and never assign the entire precursor
pool to TLEMUCO_P1 by default.

With this placement, breaking the bond between the alkoxy carbon and
the ring gives CO2H3CHO. Opening the remaining epoxide to form a carbonyl
and adding O₂ at the other ring carbon gives C3DIALO2. This atom mapping
tests a hypothesis. [Novelli et al., reactions R7 and R12](https://doi.org/10.1039/D0CP05555G)
found high barriers to these steps in related radicals. Oxygen capture
before ring opening could compete. The [aromatic protocol, §4.6.4](https://acp.copernicus.org/articles/3/181/2003/acp-3-181-2003.pdf#page=9)
describes the limited evidence for how these compounds degrade.

Both placements can give the products of the competing branch, which
keeps the epoxide intact. That agreement cannot tell us whether York
grouped two addition isomers under one name. Each Particula proposal
leaves stereochemistry unspecified and runs only the listed cleavage.
No precursor produces the proposed radical automatically.

| Complete KPP label | Starting gas column | Hydroxy fragment | Peroxy fragment | Excluded competitor |
| --- | --- | --- | --- | --- |
| 7773 | TLEMUCO_P1 | CO2H3CHO | C3DIALO2 | 7774 |
| 8072 | MXYMUCO_P1 | CO2H3CHO | C3MDIALO2 | 8071 |
| 8478 | PXYMUCO_P1 | CO2H3CHO | C4CO2O2 | 8477 |
| 8767 | OXYMUCO_P1 | C32OH13CO | C4MCO2O2 | 8766 |
| 9949 | EBZMUCO_P1 | CO3H4CHO | C3DIALO2 | 9948 |
| 10303 | PBZMUCO_P1 | C6O132OH | C3DIALO2 | 10302 |
| 10661 | IPBZMUCO_P1 | C5MO132OH | C3DIALO2 | 10660 |
| 10927 | OETLMUCO_P1 | C32OH13CO | C4ECO2O2 | 10926 |
| 11157 | METLMUCO_P1 | CO3H4CHO | C3MDIALO2 | 11156 |
| 11373 | PETLMUCO_P1 | CO3H4CHO | C4CO2O2 | 11372 |

Use `catalog` and `sid` from [one source](#inspect-a-proposed-mcm-product-correction).
Look up the complete label because several cleavages share a product.
Supply strictly more O₂ than radical in mol/m³, even when maintaining O₂.
Each event consumes one O₂. The isolated rate uses half of KDEC
(5 × 10⁵ s⁻¹) times the proposed radical concentration, with zero
kinetic order in O₂. This assumes excess O₂ throughout.

At the 2 µs decay time, the two RK23 estimates can agree even when
both are wrong. For these isolated first-order channels, the CPU gas
process also checks each trial extent against exponential decay.
You can verify the final extent with the expression below.

```python
from particula.dynamics.chemistry.catalog.closed_box import bind_closed_box
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.execution.cpu_simulation import CPUSimulation

rid = f"{sid}/7773"
option = catalog.show(rid)["correction_option"]
if option["issue"]:
    raise ValueError(option["issue"])
print(option["effective_equation"], option["species_change"]["proposed"])
catalog.export(rid, "epoxide.lock", target="lock", correction=option["id"])
doses = [
    ("TLEMUCO_P1", 0.173144, 1e-8), ("O2", 0.031998, 8.0),
    ("C3DIALO2", 0.103053, 0), ("CO2H3CHO", 0.102089, 0),
]
inputs = dict(
    format="particula.closed-gas-inputs/1", provenance="Synthetic cleavage",
    accept_excess_oxygen=True, temperature_K=298, pressure_Pa=101325,
    duration_s=2e-6, units="mol/m^3",
    columns=[
        dict(name=name, molar_mass_kg_per_mol=mass, initial=dose, saturation_ratio=0)
        for name, mass, dose in doses
    ],
)
box = bind_closed_box(lock_path="epoxide.lock", inputs=inputs)
solver = ChemistrySolver(rtol=1e-10, atol=1e-22)
gas = GasChemistry(box.bound, solver)
state = box.aerosol(0.25)
gas.initialize_budget(state)
sim = CPUSimulation(state, gas, time_step=box.duration_s)
sim.step(box.duration_s)
report = gas.report(sim.snapshot())
print(report["channels"][rid]["extent_mol_m3"])
print(report["species"]["O2"]["chemistry"]["mol_m3"])
```

After 2 µs each fragment gains 10⁻⁸ × (1 − exp(−1)), about
6.32121 × 10⁻⁹ mol/m³. The radical and O₂ each lose that amount.
Adding `prescribed=["O2"]` to `GasChemistry` supplies an equal positive
replacement. Only O₂ may be maintained. Conversion can exceed 50%
because the factor 0.5 scales the rate and the competitor is absent.
This calculation tests the assumed rate and material budget. It cannot
establish a physical branching fraction.

### Account for oxygen from MCM 14

The complete MCM 3.3.1 KPP file lists O₃ + OH → HO₂ on line 6259.
[IUPAC HOx13](https://iupac-aeris.ipsl.fr/datasheets/pdf/HOx13.pdf)
and [WACCM OH_O3](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/pp_waccm_tsmlt_mam4/chem_mech.in#L761)
identify one O₂ product per event. The MCM rate still depends only on O₃,
OH and temperature. The default conversion remains blocked.

After the [offline setup](#replay-catalog-100-offline), run this in the
replay directory. Inspect `reservoir_option` with `catalog.show(rid)` or
`particula chem requirements`. Select `reservoir="O2"` (CLI `--reservoir O2`)
when creating the lock. Select MCM 14 alone from catalog 1.0.0.
The lock pins the term and evidence. Keep the original lock with the box
for replay. The seven `--close-oxygen` titration selections still require
evolving O₂.

Use synthetic equal reactant doses at 298 K and explicitly supply every
initial concentration, including O₂. Hold O₂ constant and measure how
much leaves a 0.25 m³ box in ten seconds.

```python
import json
from pathlib import Path
from particula.dynamics.chemistry.catalog import ChemistryCatalog
from particula.dynamics.chemistry.catalog.closed_box import bind_closed_box
from particula.dynamics.chemistry.process import GasChemistry
from particula.execution.cpu_simulation import CPUSimulation

catalog = ChemistryCatalog(read_only=True)
release = json.loads(Path("release.json").read_text())
rid = release["snapshots"]["mcm-full"]["id"] + "/14"
catalog.export([rid], "oh-ozone.lock", target="lock", reservoir="O2")
inputs = dict(
    format="particula.closed-gas-inputs/1", provenance="Synthetic doses",
    temperature_K=298, pressure_Pa=95000, duration_s=10, units="mol/m^3",
    columns=[
        dict(name=name, initial=dose, molar_mass_kg_per_mol=mass,
             saturation_ratio=0)
        for name, dose, mass in [
            ("O3", 1e-6, 0.047997), ("OH", 1e-6, 0.017007),
            ("HO2", 0, 0.033006), ("O2", 2e-6, 0.031998),
        ]
    ],
)
box = bind_closed_box(lock_path="oh-ozone.lock", inputs=inputs)
gas = GasChemistry(box.bound, track_budget=True, prescribed=["O2"])
state = box.aerosol(volume_m3=0.25)
gas.initialize_budget(state)
sim = CPUSimulation(state, gas, time_step=box.duration_s)
sim.step(box.duration_s)
oxygen = gas.report(sim.snapshot())["species"]["O2"]
print(oxygen["chemistry"]["mol"], oxygen["replacement"]["mol"])
```

Expect about +7.60 × 10⁻⁸ mol produced and −7.60 × 10⁻⁸ mol removed.
Omit `prescribed` to let that product accumulate. For a varying target,
replace `prescribed` with a [concentration history](#specify-the-clock-and-sample-quality)
for O₂ covering elapsed seconds 0 through 10, starting at 2 × 10⁻⁶ mol/m³.
UTC is optional. Read `target_change` separately from the removal that
offsets chemistry.

### Choose a radical and ozone source

Which O₂ yield applies when the radical changes? OH + O₃ produces HO₂
and one O₂. HO₂ + O₃ produces OH and **two** O₂
([IUPAC HOx15](https://iupac-aeris.ipsl.fr/datasheets/pdf/HOx15.pdf)).
Choose one cell below for an isolated run. The entries in a column
describe alternative sources for the same loss. Adding their rates would
count that loss more than once.

| Catalog key | OH + O₃ | HO₂ + O₃ |
| --- | --- | --- |
| `mcm`, `mcm-full` | 14 in each | 18 in each still needs a rate implementation |
| `camx` | 12 | 13 |
| `pmcamx` | 12 | 13 |
| `cmaq` | R034 | R035 |

Use `OH` in the box even when CMAQ lists `HO`. Oxygen contributes no
kinetic factor. The [source laws and exclusions](../../studies/validation/condensation/gas-chemistry.md#oxygen-in-omitted-gas-products)
explain why identical yields can give different production rates.

Continue the MCM example above in the same Python session. Swap the
radical doses and select CAMx 13 in a fresh lock. Let O₂ accumulate
and compare its increase with the loss of O₃ in the same box.

```python
rid = release["snapshots"]["camx"]["id"] + "/13"
catalog.export([rid], "ho2-ozone.lock", target="lock", reservoir="O2")
doses = {"O3": 1e-6, "HO2": 1e-6, "OH": 0, "O2": 2e-6}
columns = [dict(c, initial=doses[c["name"]]) for c in inputs["columns"]]
box = bind_closed_box(lock_path="ho2-ozone.lock", inputs=dict(inputs, columns=columns))
state = box.aerosol(volume_m3=0.25)
gas = GasChemistry(box.bound, track_budget=True)
gas.initialize_budget(state)
sim = CPUSimulation(state, gas, time_step=box.duration_s)
sim.step(box.duration_s)
species = gas.report(sim.snapshot())["species"]
print(species["O2"]["chemistry"]["mol"], species["O3"]["chemistry"]["mol"])
```

Expect about +5.99 × 10⁻⁹ mol of O₂ and −3.00 × 10⁻⁹ mol of O₃ after
10 s. Here the O₂ replacement is zero. To hold O₂ constant instead,
pass `prescribed=["O2"]` to the new process and check that replacement
cancels the full two-molecule yield.

### Track oxygen from one MCM peroxy branch

An organic peroxy radical can react with HO₂ to produce a hydroperoxide
or to regenerate OH. Both of these paths release one O₂ per event.
The two paths have different rates. For example, the α-pinene export
assigns 15% of the CH3COCH2O2 + HO₂ rate to the OH branch (122) and
85% to HYPERACET formation (198). An isolated run of 122 measures only
the first branch. Keep the 0.15 factor in the source rate exactly once.

After the [offline setup](#replay-catalog-100-offline), select 122
alone. Check the offered declaration before exporting. Start with
10 nmol/m³ of each reactant at 298 K. Leave O₂ free to accumulate so
its increase measures the integrated reaction extent.

```python
import json
from pathlib import Path
from particula.dynamics.chemistry.catalog import ChemistryCatalog
from particula.dynamics.chemistry.catalog.closed_box import bind_closed_box
from particula.dynamics.chemistry.process import GasChemistry
from particula.execution.cpu_simulation import CPUSimulation

catalog = ChemistryCatalog(read_only=True)
release = json.loads(Path("release.json").read_text())
rid = release["snapshots"]["mcm"]["id"] + "/122"
print(catalog.show(rid)["reservoir_option"]["declaration"])
catalog.export([rid], "peroxy.lock", target="lock", reservoir="O2")
inputs = dict(
    format="particula.closed-gas-inputs/1", provenance="Synthetic doses",
    temperature_K=298, pressure_Pa=95000, duration_s=10, units="mol/m^3",
    columns=[
        dict(name=name, initial=dose, molar_mass_kg_per_mol=mass,
             saturation_ratio=0)
        for name, dose, mass in [
            ("CH3COCH2O2", 1e-8, 0.089070), ("HO2", 1e-8, 0.033006),
            ("CH3COCH2O", 0, 0.073071), ("OH", 0, 0.017007),
            ("O2", 0, 0.031998),
        ]
    ],
)
box = bind_closed_box(lock_path="peroxy.lock", inputs=inputs)
gas = GasChemistry(box.bound, track_budget=True)
state = box.aerosol(volume_m3=0.25)
gas.initialize_budget(state)
sim = CPUSimulation(state, gas, time_step=box.duration_s)
sim.step(box.duration_s)
report = gas.report(sim.snapshot())
print(report["species"]["O2"]["chemistry"]["mol"])
```

Expect about **1.88 × 10⁻¹⁰ mol** each of O₂, OH and CH3COCH2O after
10 s. With `prescribed=["O2"]`, the same production has an equal
negative replacement. Use only one oxygen owner. The O₂ kinetic order
is zero in either case.

The complete export lists this same reaction as 3780. Choose one
snapshot and use its exact names. For a different branch, check
`reservoir_option` again and supply that branch's gas columns.
The [peroxy checks](../../studies/validation/condensation/gas-chemistry.md#mcm-peroxy-products)
also cover RO₂ + NO₃ forming an oxy radical, NO₂ and O₂. Pool reactions,
acid plus ozone channels and unresolved fragment balances have different
material budgets.

### Keep NO2 in the rate for MCM 11

Why supply NO₂ if its concentration never changes? In both MCM exports,
reaction 11 consumes NO₂ and NO₃ and returns NO₂ with NO. The net
change of NO₂ is zero, but its concentration controls the rate of NO₃
loss. This example assumes one O₂ molecule per event. Experiments
support the net decomposition of NO₃ to NO and O₂, while the role of
NO₂ in this specific pathway remains uncertain.

After the [offline setup](#replay-catalog-100-offline), choose the
α-pinene entry alone. Start with 1 µmol/m³ of NO₂ and 0.1 µmol/m³ of
NO₃ at 298 K. Leave every gas free to evolve. Compare the reported
kinetic orders with each gas's net production in the 0.25 m³ box.

```python
import json
from pathlib import Path
from particula.dynamics.chemistry.catalog import ChemistryCatalog
from particula.dynamics.chemistry.catalog.closed_box import bind_closed_box
from particula.dynamics.chemistry.process import GasChemistry
from particula.execution.cpu_simulation import CPUSimulation

catalog = ChemistryCatalog(read_only=True)
release = json.loads(Path("release.json").read_text())
rid = release["snapshots"]["mcm"]["id"] + "/11"
catalog.export([rid], "nitrate.lock", target="lock", reservoir="O2")
inputs = dict(
    format="particula.closed-gas-inputs/1", provenance="Synthetic doses",
    temperature_K=298, pressure_Pa=95000, duration_s=600, units="mol/m^3",
    columns=[
        dict(name=name, initial=dose, molar_mass_kg_per_mol=mass,
             saturation_ratio=0)
        for name, dose, mass in [
            ("NO2", 1e-6, 0.046005), ("NO3", 1e-7, 0.062004),
            ("NO", 0, 0.030006), ("O2", 0, 0.031998),
        ]
    ],
)
box = bind_closed_box(lock_path="nitrate.lock", inputs=inputs)
gas = GasChemistry(box.bound, track_budget=True)
state = box.aerosol(volume_m3=0.25)
gas.initialize_budget(state)
sim = CPUSimulation(state, gas, time_step=box.duration_s)
sim.step(box.duration_s)
report = gas.report(sim.snapshot())
print(report["channels"][rid]["orders"])
for name, budget in report["species"].items():
    print(name, budget["chemistry"]["mol"] * 1e9, "nmol")
```

Both reactants have order one. After 600 s the box has lost **5.28 nmol**
of NO₃ and gained that amount each of NO and O₂. NO₂ has no net change.
Try doubling the initial NO₂ dose. The initial rate should double, but
the amount converted is limited by the available NO₃. The
[validation study](../../studies/validation/condensation/gas-chemistry.md#mcm-oxygen-production)
gives the exponential solution and identifies the other supported channels.
This calculation excludes competing reactions such as N₂O₅ formation.

### Supply oxygen for WACCM methane oxidation

Where do the two oxygen atoms in methylperoxy come from?
[WACCM TSMLT1 line 900](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/pp_waccm_tsmlt_mam4/chem_mech.in#L900)
lists CH₄ + OH → CH₃O₂ + H₂O. In oxygen-rich air, OH first abstracts
hydrogen from methane. The methyl radical then rapidly adds one O₂
molecule to form CH₃O₂
([Jacob, §11.3.3, R5 and R16](https://projects.iq.harvard.edu/files/acmg/files/intro_atmo_chem_bookchap11.pdf#page=11)).
Counting this O₂ as a reactant closes the material balance. Its kinetic
order is zero. The rate stays $k[\mathrm{CH_4}][\mathrm{OH}]$, with
$k = 2.45 \times 10^{-12} \exp(-1775\,\mathrm{K}/T)$ in
cm³ molecule⁻¹ s⁻¹, converted once to m³ mol⁻¹ s⁻¹.

Use this approximation only if you can justify excess O₂ and rapid addition
throughout the run. The model cannot predict oxygen-limited chemistry.
The default conversion stays blocked. After the [offline setup](#replay-catalog-100-offline),
select only catalog 1.0.0 `CH4_OH` with `reservoir="O2"` and `target="lock"`
(CLI `--reservoir O2 --target lock`). A standalone native export cannot
carry the study assumption. Bind with `accept_excess_oxygen=True` in your
inputs and retain the lock and inputs for replay.

In a synthetic 0.25 m³ box, maintain O₂ at 8 mol/m³ and let equal CH₄
and OH doses react for 10 s. Read the signed oxygen exchanges from the
CPU budget, which this channel enables automatically.

```python
import json
from pathlib import Path
from particula.dynamics.chemistry.catalog import ChemistryCatalog
from particula.dynamics.chemistry.catalog.closed_box import bind_closed_box
from particula.dynamics.chemistry.process import GasChemistry
from particula.execution.cpu_simulation import CPUSimulation

catalog = ChemistryCatalog(read_only=True)
release = json.loads(Path("release.json").read_text())
rid = release["snapshots"]["waccm"]["id"] + "/CH4_OH"
catalog.export([rid], "methane.lock", target="lock", reservoir="O2")
inputs = dict(
    format="particula.closed-gas-inputs/1", provenance="Synthetic doses",
    temperature_K=298, pressure_Pa=95000, duration_s=10, units="mol/m^3",
    accept_excess_oxygen=True,
    columns=[
        dict(name=name, initial=dose, molar_mass_kg_per_mol=mass,
             saturation_ratio=0)
        for name, dose, mass in [
            ("CH4", 1e-6, 0.016043), ("OH", 1e-6, 0.017007),
            ("CH3O2", 0, 0.047033), ("H2O", 0, 0.018015),
            ("O2", 8, 0.031998),
        ]
    ],
)
box = bind_closed_box(lock_path="methane.lock", inputs=inputs)
gas = GasChemistry(box.bound, prescribed=["O2"])
state = box.aerosol(volume_m3=0.25)
gas.initialize_budget(state)
sim = CPUSimulation(state, gas, time_step=box.duration_s)
sim.step(box.duration_s)
oxygen = gas.report(sim.snapshot())["species"]["O2"]
print(oxygen["chemistry"]["mol"], oxygen["replacement"]["mol"])
```

Expect about −9.20 × 10⁻⁹ mol consumed and +9.20 × 10⁻⁹ mol supplied.
Omit `prescribed` for a finite, evolving inventory. For a changing target,
use an O₂ [history](#specify-the-clock-and-sample-quality) in elapsed seconds
with positive values at every knot, starting at the initial concentration.
The import replacing chemical loss stays positive even if a falling target
makes `target_change` negative. Keep those contributions separate.

Run this channel alone with freely evolving CH₄ and OH. Either reactant
can limit the total extent, so the smaller starting molar concentration
bounds all possible O₂ consumption. Before choosing ownership, binding
requires strictly more O₂ than that bound, even for short runs and
prescribed cases. The CPU process checks evolving supply again at each
step and on restart. This conservative inventory check cannot establish
that the air is oxygen-rich. No background concentration is assumed.

Once the budget starts, let this process alone update the gas inventory.
Resetting OH between steps would invalidate the bound on total O₂ demand.
A restart preserves the original budget. At a fresh start after time zero,
supply the gas and environment at that time. A constant O₂ prescription
holds that starting value, while a time series must match the target
at the start. In both cases, check that rapid oxygen addition still applies.

### Compare methylperoxy loss in two host models

Does a balanced oxygen budget make two source mechanisms agree? WACCM
`CH3O2_CH3O2a` and E3SM `lch3o2` list the same net reaction,
2 CH₃O₂ → 2 CH₂O + 2 HO₂. The self-reaction releases one O₂. Each CH₃O
then takes up one O₂ to form CH₂O and HO₂, so each event consumes one O₂
overall. The rates differ because WACCM lists only the radical branch,
while E3SM assigns the **total** loss to it.

Run each row alone from the same synthetic dose. After the
[offline setup](#replay-catalog-100-offline), this example uses the same
excess O₂ rules as [methane oxidation](#supply-oxygen-for-waccm-methane-oxidation).

```python
import json
from pathlib import Path
from particula.dynamics.chemistry.catalog import ChemistryCatalog
from particula.dynamics.chemistry.catalog.closed_box import bind_closed_box
from particula.dynamics.chemistry.process import GasChemistry
from particula.execution.cpu_simulation import CPUSimulation

catalog = ChemistryCatalog(read_only=True)
release = json.loads(Path("release.json").read_text())
inputs = dict(
    format="particula.closed-gas-inputs/1", provenance="Synthetic doses",
    temperature_K=298, pressure_Pa=95000, duration_s=2, units="mol/m^3",
    accept_excess_oxygen=True,
    columns=[
        dict(name=name, initial=dose, molar_mass_kg_per_mol=mass,
             saturation_ratio=0)
        for name, dose, mass in [
            ("CH3O2", 1e-6, 0.047033), ("CH2O", 0, 0.030026),
            ("HO2", 0, 0.033006), ("O2", 8, 0.031998),
        ]
    ],
)
oxygen = {}
for key, label in [("waccm", "CH3O2_CH3O2a"), ("e3sm", "lch3o2")]:
    rid = release["snapshots"][key]["id"] + "/" + label
    option = catalog.show(rid)["reservoir_option"]["declaration"]
    print(key, option["applicability"])
    catalog.export([rid], f"{key}.lock", target="lock", reservoir="O2")
    box = bind_closed_box(lock_path=f"{key}.lock", inputs=inputs)
    gas = GasChemistry(box.bound, prescribed=["O2"])
    state = box.aerosol(volume_m3=1)
    gas.initialize_budget(state)
    sim = CPUSimulation(state, gas, time_step=box.duration_s)
    sim.step(box.duration_s)
    species = gas.report(sim.snapshot())["species"]
    oxygen[key] = species["O2"]["chemistry"]["mol"]
    print(key, oxygen[key], species["HO2"]["chemistry"]["mol"])
```

Expect O₂ changes of about −1.13 × 10⁻⁷ mol for WACCM and
−2.29 × 10⁻⁷ mol for E3SM. Each run forms twice that amount of HO₂. Both
budgets close, yet E3SM makes about twice as much HO₂. IUPAC assigns a
0.37 share to this branch at 298 K. The oxygen term completes the source
equation without correcting its branching.

The same opt-in covers [32 rows](../../studies/validation/condensation/gas-chemistry.md#oxygen-in-host-model-reactions)
from CAMx, PMCAMx, CMAQ, WACCM, E3SM and WRF-Chem. Read `applicability`
before selecting one. For E3SM `uci5`, use the separate
[water-dependent binding](#run-the-e3sm-ho2-self-reaction).

### Supply oxygen when OH returns in MCM 16373

In the complete MCM export, reaction 16373 returns OH after converting
C5HPALD1 to C4MALOHOOH. [Figure 9 of Jenkin et al.](https://doi.org/10.5194/acp-15-11433-2015)
shows the oxygen addition on this 0.359 branch. Each event consumes
one O₂. OH controls the rate, yet even a small OH dose can turn over
the entire C5HPALD1 inventory.

After the [offline setup](#replay-catalog-100-offline), select this
reaction alone with `reservoir="O2"` and `target="lock"`. The CLI
equivalent uses `--reservoir O2 --target lock`. The following synthetic
box holds oxygen constant for 20 s. Check both the chemical loss and the
import that maintains the target.

```python
import json
from pathlib import Path
from particula.dynamics.chemistry.catalog import ChemistryCatalog
from particula.dynamics.chemistry.catalog.closed_box import bind_closed_box
from particula.dynamics.chemistry.process import GasChemistry
from particula.execution.cpu_simulation import CPUSimulation

catalog = ChemistryCatalog(read_only=True)
release = json.loads(Path("release.json").read_text())
rid = release["snapshots"]["mcm-full"]["id"] + "/16373"
catalog.export([rid], "uptake.lock", target="lock", reservoir="O2")
inputs = dict(
    format="particula.closed-gas-inputs/1", provenance="Synthetic doses",
    temperature_K=298, pressure_Pa=95000, duration_s=20, units="mol/m^3",
    accept_excess_oxygen=True,
    columns=[
        dict(name=name, initial=dose, molar_mass_kg_per_mol=mass,
             saturation_ratio=0)
        for name, dose, mass in [
            ("C5HPALD1", 1e-7, 0.116116), ("OH", 1e-9, 0.017007),
            ("C4MALOHOOH", 0, 0.148114), ("O2", 8, 0.031998),
        ]
    ],
)
box = bind_closed_box(lock_path="uptake.lock", inputs=inputs)
gas = GasChemistry(box.bound, prescribed=["O2"])
state = box.aerosol(volume_m3=0.25)
gas.initialize_budget(state)
sim = CPUSimulation(state, gas, time_step=box.duration_s)
sim.step(box.duration_s)
report = gas.report(sim.snapshot())
print(report["channels"][rid]["orders"])
oxygen = report["species"]["O2"]
print(oxygen["chemistry"]["mol"], oxygen["replacement"]["mol"])
```

The box consumes **5.03 nmol** of O₂ and imports the same amount.
OH starts at just 0.25 nmol and has zero net change. Remove
`prescribed` to let O₂ fall by 5.03 nmol with no replacement. The rate
is unchanged because O₂ has kinetic order zero. To maintain a time series
instead, supply one O₂ [history](#specify-the-clock-and-sample-quality)
with strictly positive values, starting at the initial concentration.
Its net target change is separate from replacement.

Use this approximation only when you can justify rapid oxygen chemistry
in oxygen-rich air throughout. Binding requires initial O₂ strictly above
the largest possible demand even for a short or prescribed run. Here
the bound is 100 nmol/m³. For a two-O₂ channel such as complete 7375,
double the smaller of the benzene and OH molar concentrations. Evolving
O₂ must stay above the remaining demand. Run the gas process alone and
leave all other species free to evolve. Keep the lock and inputs for
restart. See the [uptake study](../../studies/validation/condensation/gas-chemistry.md#mcm-oxygen-uptake)
for channel evidence and exclusions.

### Inspect box inputs before export

Which initial concentrations does a two-reaction box need? After fetching
catalog 1.0.0, use the WACCM ID above to compare the channels offline.
The report also works for a complete snapshot or a saved selection,
including channels that cannot be exported.
If the cache is missing, fetch the catalog, import a local source or pass
an existing lock. Lock replay for inspection needs no database. Both
`requirements --lock` and `export --lock` reject duplicate JSON keys
because they make the recorded selection ambiguous.

```bash
SNAPSHOT="${REACTION_ID%/*}"
particula chem requirements "$REACTION_ID" "$SNAPSHOT/NO2_O3" --json
particula chem requirements --lock ozone-loss.lock.json --json
```

In Python, replay the same lock to find its snapshot. The following
selection adds the reaction that consumes NO₂. It leaves the lock intact.

```python
from particula.dynamics.chemistry.catalog import ChemistryCatalog

catalog = ChemistryCatalog(read_only=True)
saved = catalog.requirements(lock_path="ozone-loss.lock.json")
snapshot, = saved["snapshots"]
ids = [f"{snapshot}/NO_O3", f"{snapshot}/NO2_O3"]
report = catalog.requirements(ids)
for item in report["inputs"]:
    if item["quantity"] == "initial concentration":
        print(item["species"], item["units"], item["channels"])
```

Provide one gas column each for NO, O₃, NO₂, O₂ and NO₃. NO₂ now has a
production and a loss term in the same inventory. Even a product-only column
needs a stated initial concentration. Zero was a choice for the isolated
kinetic check. Supply positive, mass-consistent molar masses in kg/mol.
Dividing gas concentration in kg/m³ air by molar mass gives mol/m³ air.
The native rate law uses these concentrations and temperature in K to give
a reaction flux in mol/m³/s. Pressure and an inert particle state may be
needed by the surrounding box even when absent from that law.

Read `particula.chemical-requirements/1` in three steps.

1. Check `selection_sha256`, `close_oxygen` and `snapshots` against the
   study. IDs are sorted and repeated selections count once. Reordering
   keys inside the lock leaves the report unchanged. Replay uses only the
   saved policy. For eligible titrations, compare a fresh selection
   with `close_oxygen=True` or `--close-oxygen`. The listed
   `source_atom_delta` always describes the original equation, in atoms
   per extent. An empty mapping means it balances as listed. Null means
   that the balance could not be assessed.
2. Look up each full ID in `channels`. Start with the equation, source line,
   revision and metadata. Read all `blockers` alongside the first
   `export_issue`. For example, MCM α-pinene 101 needs a branch-specific
   photolysis frequency J in s⁻¹ and gains four oxygen atoms per listed
   event. Supplying J leaves that discrepancy. A raw rate tuple or a
   `family` label alone cannot establish a host law. Review
   `rate_review` and `guidance` before using source units. If conversion
   overflows, the channel retains its source evidence and a blocker.
   Its `native_reaction` is null.
3. Each `inputs` entry links its specification to affected channels.
   Check its role, provider, dimensions, range, time support and evidence.
   A required quantity may be derived or host-supplied. Conditional and
   unknown inputs require checking the named assumption or host routine.
   Null units or ranges are unresolved. Missing signals give no assurance
   that a host dependency is absent. For histories document the air basis,
   time alignment, averaging, interpolation and gaps. Track signed
   exchanges when holding a reservoir fixed.

### Interpret input specifications

One row groups identical specifications. Read `dimensions` before sharing
values. A box temperature can serve several channels. A `box, channel`
flux needs a separate value for each channel in each box. The same rule
applies to rate coefficients, signed exchanges and branch forcing. For
example, two reactions can each require J in s⁻¹ and still need different
photolysis histories.

The `provider` names a way to obtain a quantity. The `user` sets a scenario,
a `measurement` supplies an observed history, a `derivation` computes a
quantity from other inputs and the `host` supplies model-specific data or
logic. A radiation model can also supply J if its branch, time support and
units match. Record which source you use. The `status` describes a need
within the stated evidence or host branch. Check the condition for a
`conditional` item. An `optional` particle state may still be needed by a
surrounding container. An `unknown` item needs further source review.

The `role` describes how the box uses a quantity. An `evolving` inventory
can change as reactions consume it. A `product` receives material and
still needs an initial concentration when modeled as a gas. A
`prescribed` quantity follows a specified value or history, such as
temperature or branch J. An `external` quantity needs a separate model
or source decision, such as the particle population for uptake. A
`diagnostic` quantity, such as reaction flux, is calculated from other
quantities. An `assumption` records a condition you must justify. For
example, `accept_excess_oxygen=True` acknowledges rapid oxygen addition
throughout the methane run. You still supply the O₂ inventory separately.

Use the evidence for each channel to decide what to supply.

- For CAMx 3 the imported exponential requires temperature even before
  choosing oxygen closure. Nonzero temperature exponents and recognized
  falloff laws also require T. A compound rate with unknown semantics can
  leave T conditional. Source A units follow an explicit kinetic order
  when available. Otherwise the reader sums reactant coefficients. In
  `NO2 + hv = NO + O` that sum is two, but the photon contributes no gas
  concentration. The report gives A in s⁻¹ assuming first-order photolysis.
  A number alone cannot establish a usable J.
- In local CMAQ files, nonzero temperature terms in standard
  [falloff and reverse expressions](https://github.com/USEPA/CMAQ/blob/5.5/UTIL/chemmech/README.md#L291-L307)
  require T. Examples include `1.8E-30^-3 & {falloff} 2.8E-11^0` and
  `5.8E-27@-10840 *E<F-1>`. The temperature check ignores punctuation
  in [reference labels and inline comments](https://github.com/USEPA/CMAQ/blob/5.5/UTIL/chemmech/src/GET_MECHDEF_DATA.f#L307-L407).
  For example, `@4` in `*E<F@4>` belongs to the label.
  The report checks the two falloff terms
  separately from the [optional numeric factors](https://github.com/USEPA/CMAQ/blob/5.5/UTIL/chemmech/src/GET_MECHDEF_DATA.f#L805-L845).
  It leaves special `%` operators for host review and infers no local
  air density units from these forms. In pinned CRACMM2, `HAL_Ozone` uses pressure
  in atm when the sun is up and open water plus surf cover more than
  0.1% of the surface. The `@` parameters here apply to pressure. Daylight
  alone does not establish a J requirement. R070 needs wet air number
  density even though both temperature parameters are zero.
  [CRACMM2 rate routine](https://github.com/USEPA/CMAQ/blob/5.5/CCTM/src/MECHS/cracmm2/RXNS_FUNC_MODULE.F90#L357-L488)
- Read `dependencies.operator.references` in order within the source
  snapshot. CAMx 200 uses row 62, which uses row 54. The report identifies
  inherited temperature and collider needs without adding either row to
  the selection. CAMx 120 and PMCAMx 66 need air density. Supply pressure
  and T when deriving it or reproducing the host lookup table. The
  [CAMx 7.20 table](https://github.com/wcd940816/camx7.2modified/blob/dc4351b4dd5499cc53fc230317875ab831772473/src.v7.20/CAMx/exptbl.f#L88-L152)
  and the [PMCAMx-SR archive](https://doi.org/10.5281/zenodo.4071362)
  use distinct routines. The latter's `PMCAMx-SR-CB05/exptbl.f` lines
  85–126 include an additional pressure factor for type 6. Keep the
  table's ppm and hour basis separate from raw molecular coefficients.
- A standalone `J (1)` in an active rate or its definition needs a
  photolysis frequency. NO₂ loss, a zero prefactor and names such as
  `HVMK` or `NOTJ` alone cannot establish that need. New local CAMx and
  PMCAMx gas-deck imports use importer version 7. For the supported
  [CAMx header](https://github.com/wcd940816/camx7.2modified/blob/dc4351b4dd5499cc53fc230317875ab831772473/src.v7.20/CAMx/readchm.f#L820-L855),
  a secondary row such as `2 1 0.1` identifies J₂ as 0.1 times J₁.
  Obtain primary J₁ separately. Verify the scale and source convention
  before use. A negative scale would turn a positive J₁ into a negative
  frequency. Resolve the host convention before using that link. The
  report supplies no frequency. Complete lists can also
  establish `not designated` for a row, which leaves external forcing
  open. For version 7, missing or incomplete lists leave unlisted rows
  uncertain. Check the source deck. For older imports, reimporting a
  deck with complete lists under a fresh ID can recover designations or
  scales that the earlier reader omitted. Existing IDs and locks stay intact.
- In WRF-Chem T017, product M and the brace annotation leave identities
  to check. T134 explicitly references `C_M` in its rate. For CAMx 10,
  the M order uses the deck concentration basis in molecules/cm³.
  Effective host rate units still require verification.
- WACCM `usr_NO2_aer` needs [host aerosol inputs and a material budget](../../studies/validation/condensation/gas-chemistry.md#source-rate-families).
  It remains blocked. The same
  naming pattern in a local E3SM file is also provisional. Even if a
  numeric rate permits native gas export, check whether it represents
  the host uptake process. The gas law itself needs no particle state.
  The `heterogeneous_uptake` blocker then concerns reproducing the host
  process and can appear alongside an empty `network_issue`. CMAQ
  `HET_HO2` references a host operator. Resolve `heterogeneous_uptake`
  by checking particle surface area, composition and uptake physics or
  documenting an external rate and its provenance. Check the material
  budget independently. Neither clue establishes particle bins.
- On the pinned E3SM mechanism, read `host_routine.condition` before
  interpreting required inputs from the
  [E3SM v3 adjustment routine](https://github.com/E3SM-Project/E3SM/blob/v3.0.0/components/eam/src/chemistry/mozart/llnl_O1D_to_2OH_adj.F90#L139-L200).
  Active uci1–6 adjustments use temperature, uci6 also reads air number
  density, and uci7–9 divide corresponding forward rates by the listed
  quantities. The latter retain null source A units. Check the quenching
  coefficients, temperature sign and collider factor against the mechanism
  comments. [Mechanism lines 210–215](https://github.com/E3SM-Project/E3SM/blob/v3.0.0/components/eam/src/chemistry/pp_chemuci_linozv3_mam5_vbs/chem_mech.in#L210-L215)
  describe the uci6 placeholder and suggest complementary contributions
  from lhno3 and uci6. The report cannot establish which host branches ran.

### Decide which channels can share a box

For the pair above, both reactions consume O₃ and only one makes NO₂.
They share columns without duplicating a reaction. Adding CAMx CB6r5
row 3 to WACCM `NO_O3` would instead count the same titration twice,
even with explicit O₂. Choose one source and make a new lock.
Selecting a snapshot and one of its own IDs counts that ID only once.
Changing the selection order leaves the fingerprint unchanged.

Read both lists in the requirements report before exporting a network.
Look up each affected ID in `channels` for its source revision, rate
and blockers.

| Report field | Finding | Decision |
| --- | --- | --- |
| `conflicts` | `overlap` | Choose one snapshot for the matching pathway. Rates can differ. |
| `conflicts` | `parallel` | Distinct laws in one snapshot keep separate IDs, rates and extents. Check for a repeated law below. |
| `conflicts` | `alias` | Use one reviewed column, such as OH for HO and OH across reactions. O and O1D stay separate even though both contain one O atom. |
| `conflicts` | `composition` or `ownership` | Reconcile the formula or choose one inventory owner. A prescribed gas needs a signed exchange budget. |
| `source_conflicts` | `identity` | A local gas label occurs in multiple snapshots. Verify a shared identity in one source or rename distinct species and import again. |
| `source_conflicts` | `repeated` | Choose one ID for identical native sides, orders and rate laws in the same snapshot. |
| `source_conflicts` | `revision` | Choose one revision for a label within the same source and named mechanism. |
| `source_conflicts` | `RO2` or `SOAP` | Separate the snapshot pools or alternative schemes. The supported calculations remain diagnostic. |

Only `parallel` and `alias` are informational on their own. Check source
identities explicitly, especially for local species and lumped bins.
Matching names or formulas alone cannot establish chemical equivalence.
For example, two sources can call different isomers X and give both
the same atom counts. The catalog keeps X local to one snapshot.
Every local term needs a nonempty elemental composition with positive
integer counts, including products. For example, declaring `X = 0O`
leaves X unknown. The report cannot give an atom balance for that row.
Different snapshots can share reviewed gases such as OH. If one
source fixes HO, its OH terms also belong to that reservoir. A second
source that evolves OH creates an ownership conflict.
The same ownership check applies when `OH` or `C_OH` occurs only in a rate.
That modifier needs a concentration. It contributes no listed material
exchange. MCM recognizes `ro2` and `RO2` as references to the pool in
each source snapshot and preserves the member names.
If a single equation names both HO and OH, resolve the two spellings
at the source before importing it again.

For matching units, orders, activation energy and temperature exponent
`b`, compare the Arrhenius factors `A / T_ref_K**b`. For example, with
`b = 1` and zero activation energy, 1 s⁻¹ at a reference of 256 K and
2 s⁻¹ at 512 K both give 1.171875 s⁻¹ at 300 K. They agree at every
positive temperature, so choose one ID. Agreement at a single temperature
alone cannot establish a duplicate.

For bimolecular reactions, converting the prefactor from cm³ molecule⁻¹ s⁻¹
to m³ mol⁻¹ s⁻¹ can round two equivalent source laws differently. The
catalog compares the source laws as well when their units, order and
parameters agree with the recorded conversion. A duplicate in either
comparison requires an explicit choice.

When the source supplies the rate, its `kinetics` field must contain
four finite numbers in the order `A, C, b, Tref`. A missing law can
still be inspected. A malformed source rate model blocks conversion
and the error identifies the selected channel. When a lock already
contains a native law, the catalog checks that law independently.
The report keeps `raw_rate_model` visible even when it disagrees with the
source. To infer source parameters, units or a temperature requirement,
the model must match the source tuple, order and unit convention and
have a positive reference temperature. The reader uses the declared
kinetic order when present and otherwise sums the source reactants.
For example, a first-order model on a second-order NO + O₃ record cannot
justify listing `A` in s⁻¹. An omitted unit declaration allows the
reader default. An explicitly invalid one leaves a `rate_units` blocker
on an unresolved gas channel.

At `b = 0` the reference temperature drops out. If the activation energy
is also zero, the law matches a constant with the same coefficient and
units. For duplicate detection, a stored zero prefactor matches a zero
constant regardless of exponent or activation energy. The selected law
must still evaluate at the study temperature. For example, at 300 K with
`A = 0`, `b = 2048`, `T_ref_K = 1` and zero activation energy, the
intermediate power overflows before multiplication by zero. Binding
rejects this case. A zero source placeholder still needs resolution.

The native comparison uses the exact floating-point values the solver
reads. For example, the JSON integers `9007199254740992` and
`9007199254740993` become the same coefficient. The selection lock
retains the original numbers. In the requirements report, a native
constant lists `k` in the law's units. Only the Arrhenius channels list
`A`, `b`, `Ea_J_per_mol` and `T_ref_K` as native parameters.

Keep both original records for comparison with `--target lock`. A lock
can preserve rejected combinations. Native network export and gas box
binding report the affected IDs together and leave prior output intact.
Binding checks joint conflicts before considering `photolysis` or
`falloff`. Those fields require their respective isolated locks.
Required host or measurement inputs block native export even for a
single channel. For example, a numeric coefficient cannot replace a
required photolysis frequency. When uptake is conditional, an isolated
numeric gas law can still be exported for inspection. Binding rejects
that case.

For example, the two PMCAMx-SR `aging-20-19` alternatives transfer CG20
to CG19 with yields of 1.075 and 1.000. Check the bin yield basis before
choosing a variant. Precursor tables need bin mapping, the host law and
oxidant exposure. Interpolate when the NOₓ endpoints differ and check
density scaling for nonzero production. SOAP13 and SOAP16 have zero
yields in every declared bin. Their empty product lists describe those
tables. No molecular closure follows. Across variants the report compares
declared bins and nonempty active products separately, preserving
precursor and oxidant roles when rows move. Use units from each
channel's evidence, especially when combining local and archived tables.
Resolve each case against the source. An empty `network_issue` means the
native equations could be constructed. Source conflicts and missing
host inputs can still prevent assembly. The report neither binds a box
nor integrates or validates its chemistry. No inputs are filled in.
Use `--json` for compact output and select individual IDs first, since
a whole snapshot can produce a large report.

From a source checkout, run
`python -m scripts.assess_catalog_inputs --output .artifacts/catalog-inputs`
with a new output directory to replay the pinned catalog offline. The
[box checks and input gaps](../../studies/validation/condensation/gas-chemistry.md#offline-box-checks)
show how to read the report, including cases that stop at export or binding.
For the separate source-file comparison, run
`python -m scripts.assess_chemical_catalog` to
check all seven source families at 250, 298 and 320 K and compare the two
PMCAMx-SR biomass-burning aging coefficients.

### Inspect organic gas production

For the checkout replay, run these commands from the repository root
after [setup](#replay-catalog-100-offline). The two scripts read the
tracked SOAP tables directly. Run each calculation without opening
a figure on a headless machine. For interactive plots instead, run
each script directly with Python.

```bash
cd "$ROOT"
MPLBACKEND=Agg python -Werror - <<'PY'
import runpy
for source in ("custom-processes/soap_yields.py",
               "coupled-populations/radiation/soap_transfer.py"):
    print(source)
    example = runpy.run_path("docs/studies/examples/" + source)
    example["calculate"]()
PY
python -m scripts.assess_chemical_catalog --soap-only > .artifacts/replay/soap.json
```

Read these as three different experiments. Each uses one hour of
synthetic exposure. Carry the starting concentration and units with
each result.

| Output | Starting mixture | Quantity to check |
| --- | --- | --- |
| `soap_yields.py` | Separate 298 K cases with 1 ppm PAR, OLE or CNSB2 | At high NOₓ weight 0.3, raw PAR to CAS3 yield is 0.00391 ppm/ppm. Both schemes lose 0.2985 ppm CNSB2. Only the base scheme adds about 0.0224 ppm above that loss to CNSB1. |
| `soap_transfer.py` | 300 K, 1 ppm PAR and 0.001 ppm each of CAS4, COO1 and COOB1 | Only 0.76933 µg/m³ CAS3 enters the dry box from this call. Separate the synthetic X source from that import when interpreting growth. |
| `soap.json` | 298 K, 0.01 ppm per precursor and 0.001 ppm per gas bin | The CNSB2 aging loss is 0.0002985 ppm. Its starting amount is one thousandth of the aging example above. |

In the transfer output, also look for a **separate** 20 µg/m³ dry
control. The equilibrium split is about 6.62373 vapor and 13.37627
coating in µg/m³ from either start. Compare updated, frozen and
transparent light at 600 s in the runs with X.

Check the saved assessment's starting value and loss, then try omitting
the ten host rates from the base case. An empty rate map must fail
even if you know the NOₓ concentration.

```python
import json
from pathlib import Path
from particula.dynamics.chemistry.catalog import soap

scheme = "pmcamx-soap"
case = json.loads(Path(".artifacts/replay/soap.json").read_text())[scheme]
frame = case["synthetic_input"]
print(frame["bins"]["CNSB2"], case["diagnostic"]["bins_ppm"]["CNSB2"]["aging_loss"])
selection = soap.soap_selection(Path("chemistry_catalog"), scheme)
frame["fluxes"] = {}
soap.diagnose_soap(selection, scheme=scheme, **frame)
```

Choose `pmcamx-soap` for the original biomass-burning treatment or
`pmcamx-soap-alt` for the alternative. They predict different gains for 20
aging transfers. Their 23 first-generation channels use identical tables.
The [three worked boxes](../../studies/examples/custom-processes/soap_yields.py)
isolate NOₓ branching, competition between OH and ozone, and aging of
CNSB2. They require only CPU and the supplied catalog files.

In the saved `soap.json`, each scheme has its own 71 full IDs. Look up `SOAP1` or `aging-20-19`
in `catalog.channels`. Follow the same ID into `diagnostic.precursors` or
`diagnostic.aging` and then the gas name into `diagnostic.bins_ppm`.
The catalog describes source fields and native blockers. The diagnostic
describes one synthetic call. For example, the catalog names SQT for
SOAP21–23 but the driver actually supplies TERP to both slots. Summing
their scratch losses as consumption of real gas would double count TERP.

To substitute a host sample, use
`from particula.dynamics.chemistry.catalog import soap`.
Give `soap.diagnose_soap` the full `catalog.selection([snapshot_id])`
from the 1.0.0 release and the matching `scheme` key. In a checkout or the
example ZIP, `soap.soap_selection(Path("chemistry_catalog"), scheme)`
creates that selection offline. An individual ID, raw source import,
modified table or mixed selection cannot establish this call. The
`synthetic_input` object shows the remaining keywords. Convert JSON
`fluxes` keys back to integers before use.

| Argument | What to supply for one cell |
| --- | --- |
| `temperature`, `pressure`, `duration` | Same-call K and mb, with 100 < T < 340 and 50 < P < 1100. Use the chemistry interval in h. The diagnostic accepts 0–1 h. |
| `gas` | Post-CB05 PAR, CRES, TOL, XYL, OLE, IOLE, ISOP and TERP in ppm. Retain the host lump definitions. PAR represents paraffin carbon bonds. |
| `oxidants` | Returned O, OH, O3 and NO3 in ppm, fixed during the call. OH exposure equals OH times duration in ppm h. |
| `bins` | All 58 gas mixing ratios in ppm at SOAP entry. Use the exact names in `soap.BINS`, including initially empty bins. |
| `fluxes` | Final EBI reaction rates 54–60 and 68–70 in ppm/h. Require a positive total. A NOₓ concentration alone cannot determine this branch. |
| `units` | Declare `temperature="K"`, `pressure="mb"`, `duration="h"`, `mixing_ratio="ppm"` and `flux="ppm/h"` in one dictionary. Convert other units before calling. |

Use finite, nonnegative Python `float` or `int` values, including inside
each dictionary. Convert NumPy scalars explicitly. For example, if
`oh_ppm` is a host array in ppm, set `oxidants["OH"] = float(oh_ppm[cell])`.
Use Python `int` keys for the reaction IDs in `fluxes`. Temperature and
pressure must stay strictly inside the table bounds when rounded to
single precision. The rate total must fit the positive normal range of
single precision both before rounding and after adding the rounded rates
in `soap.FLUXES` order.

Supply either synchronized host outputs or explicit experimental inputs
for a sensitivity calculation. Zero OH isolates non-OH reactions and
turns off aging. The diagnostic accepts
synthetic zeros without imposing host floors. No profiles, missing bins,
photolysis or external material exchanges are inferred.

Check each bin as initial plus production plus aging gain minus aging loss.
The [source audit and replay](../../studies/validation/condensation/gas-chemistry.md#pmcamx-sr-organic-gas-diagnostics)
explain why external production, excess gain and unmatched losses remain
open. These terms cannot be used as a closed native reaction or as particle
mass. For time integration, select a supported mechanism and use
`GasChemistry` in `CPUSimulation` with explicit forcing and exchange budgets.

### Transfer one organic vapor

Use the [CAS3 worked example](../../studies/examples/coupled-populations/radiation/soap_transfer.py)
after the three gas boxes. Extract its ZIP and run `python example.py`.
Start with `source("pmcamx-soap")` or `source("pmcamx-soap-alt")`.
The [isolated comparison](../../studies/validation/condensation/gas-chemistry.md#follow-cas3-into-aas3)
explains the conversion to kg/m³ of air. Only CAS3 enters the dry sample.
Keep both `TEMPERATURE` and `state.environment.temperature[0]` at 300 K.
The example fixes vapor pressure and diffusivity at that temperature.
Both `equilibration` and `interval` reject other temperatures before exchange.

1. Set `total = imported_mass(call, "CAS3")["final"]` with the result
   of `source` as `call`. Run `equilibration(total, 0.0)` for a gas start
   or `equilibration(total, total)` for evaporation from a coated seed.
   The one-to-one map pairs gas column 1 (CAS3) with particle column 0
   (AAS3). Do not add reactive uptake for the same molecules.
2. For growth, inspect `radius_nm` and `fraction`. Change the count and
   per-particle seed mass together to keep the same seed mass per m³.
   Compare both phases at the same elapsed time before changing the step.
3. For a synthetic return effect, run `experiment(total)`
   and compare with `frozen=True`. The lamp converts a separate gas X
   to an equal-mass vapor. It never calls the gas diagnostic again.
   The two clocks set the frequency of optical updates and of the native
   `GasChemistry | MassCondensation` cycles. The transparent control
   (`depth_scale=0`) retains all particles.

To see where the dry calculation stops, run this from the checkout
root. The example must reject the changed temperature before transfer.
Recompute vapor pressure and diffusivity and check them against the
host before studying another temperature.

```python
import runpy

demo = runpy.run_path("docs/studies/examples/coupled-populations/radiation/soap_transfer.py")
sample = demo["chamber"](0.25, 20e-9)
sample.environment.temperature[0] = 299
demo["exchange"](sample)
```

For a second check, load the same script again and start a fresh
2 m³ box at 300 K with 2 µg/m³ CAS3 and 20 µg/m³ X. Test whether the
original frequency would still represent the particles 30 s later.
The particles grow, so the old rate would describe a frozen sensitivity
run. The check below detects the difference explicitly.

```python
import runpy
from math import isclose

demo = runpy.run_path("docs/studies/examples/coupled-populations/radiation/soap_transfer.py")
start = demo["chamber"](2.0, 2e-9, precursor=20e-9)
old = demo["frequency"](start.particles)
end, _ = demo["interval"](start, 0, 30, 5, old)
updated = demo["frequency"](end.particles)
print("Initial and updated J (1/s)", old, updated)
assert not isclose(old, updated, rel_tol=1e-9, abs_tol=0)
```

The equilibrium check supports one bulk endpoint under the stated
conditions. The model cannot infer a real photosensitive reaction for
X, a CAS3 molecular formula or a field light spectrum. For a reviewed
channel with a supplied J history, follow the
[isolated photolysis guide](#run-an-isolated-photolysis-box).

### Bind and replay a closed gas box

To reproduce the isolated WACCM check, start with the `NO_O3` selection
in `ozone-loss.lock.json` above. Save the following as `inputs.json`.
Each object gives one gas column in storage order. Use the exact native
name after `gas:` and one common concentration unit. The two initial zeros
isolate the products formed during the interval. Atmospheric O₂ would
normally have a substantial initial inventory.

```json
{
  "format": "particula.closed-gas-inputs/1",
  "provenance": "Isolated NO titration, CIAAW 2024 abridged masses",
  "temperature_K": 298,
  "pressure_Pa": 95000,
  "duration_s": 60,
  "units": "mol/m^3",
  "columns": [
    {"name": "NO", "molar_mass_kg_per_mol": 0.030006, "initial": 1e-6, "saturation_ratio": 0},
    {"name": "O3", "molar_mass_kg_per_mol": 0.047997, "initial": 1e-6, "saturation_ratio": 0},
    {"name": "NO2", "molar_mass_kg_per_mol": 0.046005, "initial": 0, "saturation_ratio": 0},
    {"name": "O2", "molar_mass_kg_per_mol": 0.031998, "initial": 0, "saturation_ratio": 0}
  ]
}
```

Use positive temperature, total pressure and duration. The native
environment requires pressure and a dimensionless saturation ratio per
column. Here 95 kPa is illustrative. The zero saturation ratios are
inactive in this gas-only calculation, which disables partitioning. They
supply no information about humidity. Give every column a finite positive
molar mass and finite nonnegative initial amount and saturation ratio.
For participating gases, binding checks declared masses or sums the
locked elemental counts using the
[CIAAW 2024 abridged weights](https://ciaaw.org/abridged-atomic-weights.htm)
for H, C, N, O, S, Cl and Br in g/mol, then divides by 1000. For example,
NO uses (14.007 + 15.999)/1000 kg/mol. Supply other gas columns explicitly
if needed. They remain outside the reaction network.

Inspect the saved selection, bind once, then replay offline. Choose a new
output filename. Both `--output` and Python's `save()` use a hard link to
publish the complete record without overwriting existing files. On a
filesystem without hard links, use `--json` or `to_dict()` instead.

```bash
particula chem requirements --lock ozone-loss.lock.json --json
particula chem bind --lock ozone-loss.lock.json --inputs inputs.json --output box.json
particula chem bind --lock ozone-loss.lock.json --inputs box.json --json
```

Keep the lock and `particula.closed-gas-box/1` record together. The record
retains the original inputs and provenance. Its `species_map` links
mechanism IDs to zero-based columns, roles and full channel IDs.
`initial_kg_m3` and `initial_mol_m3` follow **all** input columns.
Replay checks the selection digest, including oxygen policy, and recomputes
the mechanism digest, conversion, map and record checksum. To try another
scenario edit the initial inputs and bind again. A saved box describes
the initial state only. Record solver settings separately for a run.

Binding stops on unresolved channels, competing owners or overlapping
pathways. A supplied J history belongs to its isolated channel. For OH,
choose a constant prescription or one target history. Supplying both
would give the column two owners. A changed history requires a fresh
process configuration. Keep the selection lock when only the study
inputs change.
A missing product raises `MissingBoxInputError`. Inconsistent units or
an incompatible lock raise `IncompatibleBoxInputError`. With `--json`,
these errors include `type` and `field` on standard error. A successful
binding checks the native rate coefficients at the stated temperature.
It gives no assurance of integration accuracy or atmospheric validity.

#### Change concentration units

For `kg/m^3` of air, divide by kg/mol to obtain `mol/m^3` of air.
For `molecule/cm^3`, multiply by $10^6/N_A$ where $N_A$ is Avogadro's
constant in mol⁻¹. The locked WACCM rate already includes the corresponding
conversion from cm³ molecule⁻¹ s⁻¹ to m³ mol⁻¹ s⁻¹.

For a worked example of how water vapor changes the conversion, see
[air composition and concentration measures](../../theory/thermodynamics/air-composition.md#theory-1.1.3-p19).

For a molar mixing ratio $x$ use `mol/mol`, `ppm` or `ppb` (scale by
1, 10⁻⁶ or 10⁻⁹) and specify `air_basis`. Assuming ideal gases at the
initial temperature, $c=xP_b/(RT)$. For `wet`, $P_b$ is total pressure.
For `dry`, subtract the supplied water vapor partial pressure
`water_pressure_Pa` from total pressure. Supply zero only for known
water-free air. The partial pressure must be nonnegative and below total
pressure. If H₂O also evolves, its initial dry ratio must equal
$P_{H_2O}/P_b$. Omit the basis and water fields for absolute concentrations.

The mole fractions may sum to at most one, excluding water on a dry basis.
To accommodate rounding during unit conversion, the check accepts the
next representable float above one. It never renormalizes the columns.

This Python example converts the same initial values to dry ppb at a
chosen water vapor pressure of 1500 Pa, then compares the native arrays.

```python
import json
from pathlib import Path

import numpy as np
from particula.dynamics.chemistry.catalog.closed_box import bind_closed_box
from particula.util.constants import GAS_CONSTANT

lock = "ozone-loss.lock.json"
box = bind_closed_box(lock_path=lock, inputs="inputs.json")
dry = json.loads(Path("inputs.json").read_text())
dry.update(units="ppb", air_basis="dry", water_pressure_Pa=1500)
dry["provenance"] += ", dry ppb derived at 1500 Pa water vapor"
p_dry = dry["pressure_Pa"] - dry["water_pressure_Pa"]
for column in dry["columns"]:
    column["initial"] *= 1e9 * GAS_CONSTANT * dry["temperature_K"] / p_dry
other = bind_closed_box(lock_path=lock, inputs=dry)
np.testing.assert_allclose(
    other.gas.concentration, box.gas.concentration, rtol=1e-14, atol=0
)
other.save("dry-box.json")
```

Advance the saved dry case with the native CPU simulation. The empty
particle slot represents no particles in 1 m³ of air. Read the accepted
concentrations from a snapshot. The original box retains its initial state.

```python
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.execution.cpu_simulation import CPUSimulation

run = bind_closed_box(lock_path=lock, inputs="dry-box.json")
solver = ChemistrySolver(method="rk23", rtol=1e-8, atol=1e-16)
gas = GasChemistry(run.bound, solver)
state = run.aerosol(volume_m3=1.0)
simulation = CPUSimulation(state, gas, time_step=run.duration_s)
simulation.step(run.duration_s)
final = simulation.snapshot().gas
print(final.concentration[0] / final.molar_mass * 1e6)
```

The analytical rate is $k=3\times10^{-12}\exp(-1500/298)N_A 10^{-6}$
in m³ mol⁻¹ s⁻¹. Both inputs give about 0.586070 µmol/m³ each of NO and
O₃ and 0.413930 µmol/m³ each of NO₂ and O₂ after 60 s. Check nitrogen
and oxygen separately against 1 and 4 µmol of atoms per m³ and gas mass
against 7.8003 × 10⁻⁸ kg/m³. These checks test unit conversion and
isolated kinetics. For a constant reservoir, see the
[paired OH runs](#compare-evolving-and-maintained-oh).

## Run an isolated photolysis box

If you already have a frequency $J(t)$ for NO₂ → NO + O, you can ask
how much NO₂ dissociates over a given interval. This experiment keeps
atomic O as a product. It omits ozone formation, recycling and every
other reaction. Use it to check a supplied rate and the numerical solve.
It cannot predict atmospheric concentrations.

Use catalog 1.0.0 and select only CAMx 7.20 CB6r5 row 1 with the default
oxygen policy. The [EPA parameter file](https://epa-2022-modeling-platform.s3.amazonaws.com/Model_jobs_v2/2022he_CAMx_base_12US2/CAMx7.2.chemparam.CB6r5_CF2E_NH3Rscale0)
lists 1 as a primary photolysis reaction on line 10. The zero on line 150
is a placeholder. The secondary scales on lines 12–22 apply to other
reactions. The official [CAMx source distribution](https://www.camx.com/download/source/)
provides the model code.

In the pinned 7.20 mirror, [CMC/lsrxn1.f, line 30](https://github.com/wcd940816/camx7.2modified/blob/dc4351b4dd5499cc53fc230317875ab831772473/src.v7.20/CMC/lsrxn1.f#L30)
multiplies the rate by NO₂ once. In `CMC/lsrate1.f`,
[line 55](https://github.com/wcd940816/camx7.2modified/blob/dc4351b4dd5499cc53fc230317875ab831772473/src.v7.20/CMC/lsrate1.f#L55)
records NO₂ loss and
[line 90](https://github.com/wcd940816/camx7.2modified/blob/dc4351b4dd5499cc53fc230317875ab831772473/src.v7.20/CMC/lsrate1.f#L90)
and [line 98](https://github.com/wcd940816/camx7.2modified/blob/dc4351b4dd5499cc53fc230317875ab831772473/src.v7.20/CMC/lsrate1.f#L98)
give one NO and one O per NO₂ consumed. Supply the frequency for this
branch after accounting for branching. Particula applies no additional
yield or scaling.

For the offline route stay in the replay directory, use fresh filenames
and skip the fetch below. Otherwise start in an empty directory.
The full identifier pins the
source snapshot and the released conversion record. The selection digest
should be `4789707a3a77cdfbe31fd4255efe194da18245d3020b43b5327077fb21ea39a0`.
For this lock, the requirements report lists the inputs for `chem bind`.
Supply the branch frequency in place of a host rate law, along with
temperature, pressure, duration and all three gas columns and molar masses.
The raw deck parameters remain in the channel record. Catalog 1.0.0 omitted
the header designation. The report identifies the primary branch from the
pinned parameter deck and records that evidence in
`dependencies.deck_photolysis_evidence`. Standalone native export has no
forcing input and remains blocked. To change the frequency
or gas layout, bind a new box and construct a new `GasChemistry` process.

```bash
particula chem fetch --catalog-version 1.0.0
channel='camx:CB6r5@f1954108b1fc6ad31e0cee504af09d6e79e87ecf4b3446dee86f18d1e1bf08a6:catalog@5c406f091c63fb4c42ef103b73c0efd3800a5c0d06e5886eca0c93dfdc7a0fb9/1'
particula chem export "$channel" --target lock --output no2.lock
particula chem requirements --lock no2.lock --json
```

Save the following as `no2.json`. The synthetic frequency rises from
darkness to 0.01 s⁻¹ over 40 seconds and returns to zero by 100 seconds.
The box starts at 20 ppb NO₂ on a wet air basis, so its initial molar
concentration is $c_0 = 20 \times 10^{-9} P/(RT)$.

```json
{
  "format": "particula.closed-gas-inputs/1",
  "provenance": "Synthetic isolated NO2 loss, CIAAW 2024 abridged masses",
  "temperature_K": 298,
  "pressure_Pa": 101325,
  "duration_s": 120,
  "units": "ppb",
  "air_basis": "wet",
  "columns": [
    {"name": "NO2", "molar_mass_kg_per_mol": 0.046005, "initial": 20, "saturation_ratio": 0},
    {"name": "NO", "molar_mass_kg_per_mol": 0.030006, "initial": 0, "saturation_ratio": 0},
    {"name": "O", "molar_mass_kg_per_mol": 0.015999, "initial": 0, "saturation_ratio": 0}
  ],
  "photolysis": {
    "format": "particula.photolysis/1",
    "channel": "camx:CB6r5@f1954108b1fc6ad31e0cee504af09d6e79e87ecf4b3446dee86f18d1e1bf08a6:catalog@5c406f091c63fb4c42ef103b73c0efd3800a5c0d06e5886eca0c93dfdc7a0fb9/1",
    "branching_included": true,
    "units": "1/s",
    "times_s": [0, 40, 100, 120],
    "series": {
      "source": "model",
      "provenance": "Synthetic triangular J pulse for a solver check",
      "interpolation": "linear",
      "max_gap_s": 60,
      "values": [0, 0.01, 0, 0],
      "qc": [0, 0, 0, 0]
    }
  }
}
```

Use `measurement` or `model` and identify your data and time alignment
in `provenance`. Supply a finite nonnegative J and a passing QC flag
(`0`) at each sample. Times in seconds must increase strictly from zero to
`duration_s`. No gap may exceed `max_gap_s`. Optional `origin_utc` inside
`photolysis` labels zero in `YYYY-MM-DDTHH:MM:SSZ` form. It does not
shift the clock. For a constant use two equal values at the endpoints,
two zero flags and a gap limit covering the interval. For darkness,
supply an explicit series of zeros. Omitting `photolysis` raises
`MissingBoxInputError` for `inputs.photolysis`. A null value or incorrect
units raise `IncompatibleBoxInputError`.
Positive frequencies must be normal binary64 values. Choose
`previous` for a stepped history. The new value applies
from its knot onward. RK23 finishes each incoming interval using its
left limit and samples linear histories at each solver stage.

Bind and save the inputs before integrating. Supplying a different
channel, an unbranched rate, light intensity, a failed quality flag or
an incomplete series raises a box input error. A missing product column
also fails, even in darkness. Keep the saved record with the original
lock for offline replay.

```bash
particula chem bind --lock no2.lock --inputs no2.json --output no2-box.json --json
```

Use the native CPU solver with scalar absolute tolerance in mol/m³.
Photolysis enables the budget automatically. Initialize it once on a fresh
state. Leave all three gases free to evolve. Prescribed gases, concentration
targets, statistical particles, ROS3 and prepared execution are unsupported
for this channel.

```python
from particula.dynamics.chemistry.catalog.closed_box import bind_closed_box
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.execution.cpu_simulation import CPUSimulation

box = bind_closed_box(lock_path="no2.lock", inputs="no2-box.json")
state = box.aerosol(volume_m3=0.25)
gas = GasChemistry(box.bound, ChemistrySolver(rtol=1e-9, atol=1e-20))
gas.initialize_budget(state)
run = CPUSimulation(state, gas, time_step=120)
run.step(55)
run = CPUSimulation.resume(run.checkpoint(), gas)
run.step(120)
result = gas.report(run.snapshot())
no2 = result["species"]["NO2"]
print(no2["final"]["mol"] / no2["initial"]["mol"])
```

At fixed temperature and volume the remaining fraction is
$\exp(-\int_0^t J(s)\,ds)$. The triangle has area 0.5, giving
about 0.60653066 at 120 s. Each product gains $c_0(1-\exp(-0.5))$
mol/m³. Check `atoms_mol`, `mass_kg` and the channel extent in the
report. The saved box retains J and its source. Changing the series or
its provenance requires a fresh run. With direct `execute` or a
`RunnableSequence`, pass the accepted elapsed seconds as `time` on
each call. The native simulation owner does this automatically.

The two embedded RK23 estimates can agree even when the trial is
inaccurate. For this isolated channel, each trial also checks its extent
increment against $c_{\mathrm{NO_2}}(1-\exp(-D))$, where $D$ is the
trial duration times the mean of its two endpoint frequencies. This
integral is exact within a linear or constant segment. The larger error
controls acceptance. Accepted states still come from the RK23 stages.

Near depletion, J times the remaining NO₂ can round to zero. The solver
keeps the residual concentration. It rejects a subnormal flux when one
spacing in flux over the full history exceeds the tolerance and the
remaining NO₂ reaches that tolerance. The reference concentration is
the largest of the starting NO₂, NO₂ entering the current interval and
the cumulative reaction extent, all in mol/m³. This accounts for NO₂
supplied after a zero start. The tolerance is the smaller of `atol` and
`rtol` times that reference. If the relative term vanishes, the solver
uses `atol`. In either case it caps the tolerance at the reference so
underflow cannot silently discard an entire initial inventory.

### Calculate a synthetic branch frequency

Use this check to trace wavelength, area and branching through the same
box. If you already have branch J, skip the conversion. The spectral
helper supports **synthetic tests only**. No measured or modeled light
field or molecular data set has been qualified here.

For local spectral actinic photon flux $F_\lambda$, NO₂ absorption cross
section $\sigma$ and the yield $\Phi$ for NO + O, the branch frequency is

$$
J(t) = \int F_\lambda(t)\,\sigma(\lambda,T)\,\Phi(\lambda,T)\,d\lambda.
$$

With photons cm⁻² s⁻¹ nm⁻¹, cm² molecule⁻¹, dissociations per absorbed photon
for this branch (dimensionless) and nm, J has units s⁻¹. Count each
dissociation once, even though it makes two products. See
[Bohn et al., ACCENT comparison, §1, Eq. 2](https://acp.copernicus.org/articles/8/5373/2008/acp-8-5373-2008.pdf#page=2).

The box needs the integral of radiance over **all directions** without
cosine weighting, including direct, scattered and reflected light.
[Planar irradiance weights directions by the incidence cosine](https://acp.copernicus.org/articles/21/4869/2021/acp-21-4869-2021-supplement.pdf#page=3).
`particula.optics.solar.solar_irradiance` supplies extraterrestrial direct-normal
spectral irradiance. The CPU shortwave solver returns `actinic_flux` in
W m⁻² m⁻¹ at every interface. Select the box height and
[convert the spectrum to photons](../optics/solar-flux.md#convert-actinic-flux-to-photons)
using vacuum wavelength. The solver supplies no photolysis cross sections
or quantum yields. Modeled atmospheric spectra remain outside the synthetic
helper's scope. Summing horizontal irradiances loses the angular information.
[Compare a beam and a uniform sky](../../theory/chemistry/actinic-flux.md#theory-2.2.2)
at the same horizontal irradiance.

To reproduce the pulse above, start with the same `no2.json` and an
invented band from 350 to 370 nm. At the peak, the two bins contribute
$10^{15}\times10^{-18}\times0.5\times(5+15)=0.01$ s⁻¹ in total.
The bounds define the entire synthetic experiment. They have no
atmospheric significance.

```python
import json
from pathlib import Path

from particula.dynamics.chemistry.catalog.spectral_photolysis import (
    synthetic_no2_photolysis,
)

inputs = json.loads(Path("no2.json").read_text())
spectrum = {
    "format": "synthetic-no2-bins/1",
    "recipe": "Invented triangular light pulse, constant absorption and yield",
    "version": "1",
    "rights": "Original example under the Particula MIT license",
    "uncertainty": "Defined test values only, no physical error estimate",
    "angular_basis": "actinic-4pi-at-box",
    "branching_included": False,
    "temperature_K": 298,
    "wavelength_units": "nm",
    "band": [350, 370],
    "bins": [[350, 355], [355, 370]],
    "absorption_units": "cm^2/molecule",
    "absorption": [1e-18, 1e-18],
    "branch_yield": [0.5, 0.5],
    "flux_units": "photons/cm^2/s/nm",
    "times_s": [0, 40, 100, 120],
    "flux": [[0, 0], [1e15, 1e15], [0, 0], [0, 0]],
    "qc": [0, 0, 0, 0],
    "max_gap_s": 60,
    "interpolation": "linear",
}
inputs["photolysis"] = synthetic_no2_photolysis(inputs=inputs, spectrum=spectrum)
Path("spectral.json").write_text(json.dumps(inputs))
```

Bind `spectral.json` in place of `no2.json` to a fresh output file and
repeat the CPU run with that file. Expect the same remaining fraction
of 0.60653066. The output J includes branching. The input flag must be
false because the helper applies the yield once. The complete synthetic
input is saved as JSON in the series provenance. A declaration cannot
verify how an array was produced.

Each row of `flux` holds **densities** for the contiguous bins in order.
Give a left and right edge for every bin. Edges must match exactly,
including both ends of `band`. Use the same grid for both molecular arrays.
All three quantities are constant within each bin at the stated box
temperature. A zero needs an explicit value. The helper neither fills
gaps nor interpolates in temperature. Wavelengths can also use `m` and
absorption can use `m^2/molecule` (multiply by $10^4$ for cm²).
Treat the synthetic bins as vacuum wavelengths. For physical data,
declare air or vacuum wavelengths and align flux, absorption and yield
on one coordinate. Preserve photon counts under a change of variable
($F_{\lambda'}=F_\lambda |d\lambda/d\lambda'|$), transforming bin edges too.
Use vacuum wavelength for photon energy even for an air wavelength grid.
The following energy conversion assumes a vacuum grid.
For spectral actinic energy flux density in `W/m^2/m`, multiply by $10^{-13}$
to obtain W cm⁻² nm⁻¹ and by $\lambda/(hc)$ with wavelength in metres
to count photons. For constant energy density the photon density is
linear in wavelength, so the bin midpoint gives its exact mean.
Time interpolation applies to the integrated J on the elapsed clock.

### Replay a Los Alamos day

Compare the **morning** NO₂ loss. By evening, three very different
histories have consumed essentially the entire inventory. This isolated
box has no chemical source of NO₂ and no sink for NO or O.

Use 1 July 2025 in Los Alamos, New Mexico (America/Denver, MDT, UTC−6).
Local midnight to midnight spans 86,400 s from 06:00 UTC on July 1 to
06:00 UTC on July 2. Use [Los Alamos Airport, KLAM](https://api.weather.gov/stations/KLAM)
at 35.88° N, 106.27° W. Round the station elevation (7,171 ft, about
2.19 km) to the nearest model interface, **2 km** above sea level.
Put both ground and sample there. Hold the 0.25 m³ box at the standard
profile’s 275.154 K and 79,397.239 Pa ($P=n k_B T$ with
$n=2.09\times10^{25}$ m⁻³). Start with 20 ppb NO₂ and zero NO and O,
all relative to the same fixed wet air density. These are scenario
conditions. We have no local atmospheric reconstruction for this day.

#### Prepare four histories

Keep the row 1 `no2.lock` and original `no2.json` above. Copy
[daylight.txt](https://raw.githubusercontent.com/uncscode/particula/main/docs/data/gas-chemistry/daylight.txt)
from `docs/data/gas-chemistry/` in the same checkout into the working
directory. Its SHA-256 with LF endings is
`d055ff9d0a3d0176083f34d00b3c7792081ac19fae60d876322efc6491b86268`.
The columns give elapsed seconds and two modeled branch frequencies in
s⁻¹, first without aerosol and then with a fixed aerosol profile.
You can [regenerate the model output](#regenerate-the-daylight-samples)
separately. The chemistry replay works offline.

Sample every 300 s from midnight. For both modeled histories, impose
zero J at geometric sunrise (05:57:16 MDT) and sunset (20:20:45 MDT),
rounded to the nearest second, and throughout the night. This cutoff
omits twilight. TUV-x still gives nonzero J from diffuse light at sunrise,
about $1.82\times10^{-4}$ s⁻¹ without aerosol and $1.70\times10^{-4}$ s⁻¹
with aerosol. Linear interpolation connects the imposed zeros to the
nearest daylight samples.

The constant control runs even in darkness.
The other synthetic control follows a half sine between 06:00 and 18:00
MDT. These controls test timing and loss without assigning either curve
to real sunlight. Retain linear interpolation and the branch flag from
the original input. A zero QC flag here records a constructed sample
that passed the input checks.

```python
import json
from math import pi, sin
from pathlib import Path

import numpy as np

day = json.loads(Path("no2.json").read_text())
day.update(
    duration_s=86400,
    temperature_K=275.154,
    pressure_Pa=79397.239,
    provenance="KLAM standard column, CIAAW 2024 abridged masses",
)
rise, setting = 21436, 73245
data = np.loadtxt("daylight.txt")
assert np.array_equal(data[:, 0], np.arange(21600, 73201, 300))
assert np.all((data[:, 1:] > 0) & (data[:, 1:] < 0.05))
times = sorted(set(range(0, 86401, 300)) | {rise, setting})
history = day["photolysis"]
history.update(times_s=times, origin_utc="2025-07-01T06:00:00Z")
series = history["series"]
series.update(qc=[0] * len(times), max_gap_s=300)
model = (
    "KLAM 35.88N 106.27W, 2 km, PyEphem 4.2.1 geometric Sun, "
    "TUV-x 0.18.0 via MUSICA 0.19.0 / musica-data 2026.11.18 v54, "
    "NO2+hv->NO+O(3P) at unity / AU^2, zero outside horizon, "
)
for name, source in [
    ("constant", "Synthetic constant 1e-5/s"),
    ("sine", "Synthetic 06-18 MDT half sine, peak 0.01/s"),
    ("clear", model + "zero aerosol"),
    ("aerosol", model + "v54 aerosol above 2 km"),
]:
    if name == "constant":
        values = [1e-5] * len(times)
    elif name == "sine":
        values = [
            0.01 * sin(pi * (t - 21600) / 43200) if 21600 < t < 64800 else 0
            for t in times
        ]
    else:
        column = 1 if name == "clear" else 2
        values = np.interp(
            times, data[:, 0], data[:, column], left=0, right=0
        ).tolist()
    series.update(provenance=source, values=values)
    Path(f"{name}.json").write_text(json.dumps(day))
```

Bind each file once to the same selection. Use fresh output paths.

```bash
for name in constant sine clear aerosol; do
    particula chem bind --lock no2.lock --inputs "$name.json" --output "$name-box.json" --json
done
```

#### Check the loss and both products

To check offline reuse, copy only `no2.lock` and the four `*-box.json`
files for this day to an empty directory. Run this block there without
the catalog, original inputs or network access. Each CSV pairs J with
dimensionless cumulative exposure $D$, concentrations and signed errors
(numerical minus analytical) at every knot. The trapezoid rule integrates
the specified linear segments exactly up to roundoff. Compare RK23 with
$20\exp(-D)$ ppb NO₂ and $20(1-\exp(-D))$ ppb **each** of NO and O.
Multiplying the mole ratio by 20 converts back to the original ppb basis.

```python
import csv
import json
from math import exp, expm1
from pathlib import Path

from particula.dynamics.chemistry.catalog.closed_box import bind_closed_box
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.execution.cpu_simulation import CPUSimulation

solver = ChemistrySolver(rtol=1e-7, atol=1e-19, first_step=300, max_step=300)
for name in ("constant", "sine", "clear", "aerosol"):
    path = Path(f"{name}-box.json")
    history = json.loads(path.read_text())["inputs"]["photolysis"]
    times = history["times_s"]
    rates = history["series"]["values"]
    box = bind_closed_box(lock_path="no2.lock", inputs=path)
    state = box.aerosol(volume_m3=0.25)
    gas = GasChemistry(box.bound, solver)
    gas.initialize_budget(state)
    run = CPUSimulation(state, gas, time_step=300)
    dose = 0.0
    max_error = 0.0
    with open(f"{name}.csv", "w", newline="") as output:
        table = csv.writer(output)
        table.writerow(
            [
                "t_s",
                "J_per_s",
                "dose",
                "NO2_ppb",
                "NO_ppb",
                "O_ppb",
                "error_NO2_ppb",
                "error_NO_ppb",
                "error_O_ppb",
            ]
        )
        table.writerow([0, rates[0], 0, 20, 0, 0, 0, 0, 0])
        for i, t in enumerate(times[1:], 1):
            run.step(t)
            assert run.time == t
            dose += (t - times[i - 1]) * (rates[i - 1] + rates[i]) / 2
            report = gas.report(run.snapshot())
            species = report["species"]
            factor = 20 / species["NO2"]["initial"]["mol"]
            ppb = [
                factor * species[k]["final"]["mol"] for k in ("NO2", "NO", "O")
            ]
            gain = -20 * expm1(-dose)
            errors = [ppb[0] - 20 * exp(-dose), ppb[1] - gain, ppb[2] - gain]
            max_error = max(max_error, *map(abs, errors))
            table.writerow([run.time, rates[i], dose, *ppb, *errors])
            if t == 23400:
                print(name, "06:30 NO2 (ppb)", ppb[0])
    print(name, "dose", dose, "final NO2, NO, O (ppb)", ppb)
    print("Maximum absolute error (ppb)", max_error)
    assert max_error < 2e-5
    if name != "constant":
        assert ppb[0] < 1e-8
```

Expect the following results. The early sample at 06:30 MDT is 23,400 s
after midnight. For the three daylight runs, interpret final NO₂ only
as below $10^{-8}$ ppb. Once the solver’s absolute tolerance dominates,
the small residual can have a large relative error.

| Supplied J | Peak (s⁻¹) | Daily D | NO₂ at 06:30 (ppb) | Final NO₂ (ppb) | Final NO and O (ppb each) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Synthetic constant | 0.000010 | 0.864 | 15.8272 | 8.4295 | 11.5705 |
| Synthetic half sine | 0.010000 | 275.0088 | 6.1679 | < 0.00000001 | 20.0000 |
| Clear, aerosol free | 0.009856 | 357.9206 | 6.3830 | < 0.00000001 | 20.0000 |
| Clear, fixed aerosol | 0.010235 | 357.3286 | 7.3567 | < 0.00000001 | 20.0000 |

In these runs the aerosol lowered early J but raised peak J. The
morning difference of about 0.97 ppb largely disappears by the end
of the day. Both cases prescribe light throughout. Live feedback would
require recomputing the radiation field as particles evolve and passing
updated rates to the chemistry at synchronized times. This fixed
history cannot do that.

Check absolute species errors below $2\times10^{-5}$ ppb at all 291
times, including both dark periods for the daylight cases. This tests
the solve with a shared forcing. For a sensitivity check, multiply the
aerosol-free J values by 0.9 or 1.1 and rebind with updated provenance
on the 300 s grid. Expect 7.1553 or 5.6941 ppb at 06:30. The ±10% is
a stress test without a statistical interpretation.

#### Regenerate the daylight samples

For a cloud-free scenario, use [NCAR TUV-x 0.18.0](https://github.com/NCAR/tuv-x/tree/ac55c729c894fb37e698f31b06705648d9b79388)
through the [MUSICA standard v54 configuration](https://musica.readthedocs.io/en/stable/user_guide/python/notebooks/8.%20tuv-x_standard_configurations.html).
Run the following optional calculation in a separate directory and
environment. On Linux x86-64 with Python 3.12 use
`python -m pip install musica==0.19.0 musica-data==2026.11.18 ephem==4.2.1 numpy==2.5.5`.
The [configuration and data wheel](https://pypi.org/project/musica-data/2026.11.18/)
has SHA-256 `7dfdf16b9a4c20fabcdc9a489532ffd73e9af2d7d906aa89a7283c777bdc4ca5`.

Keep v54’s 156 wavelength bands (120–735 nm), extraterrestrial flux,
0.1 surface albedo and delta-Eddington two-stream treatment of direct
and diffuse light, including reflection. Retain the 1 km layers from
2 to 120 km for air, temperature, O₂ and O₃ (overhead O₃ about
$7.91\times10^{18}$ molecules cm⁻²). Scale only the optical depths
of `aerosol.v54.dat` above this ground by zero or one. The latter gives
optical depth 0.081143 at 550 nm, single scattering albedo 0.99 and
asymmetry factor 0.61 in optically active layers. This standard profile
is a reproducible perturbation without a local aerosol constraint.

Use the unrefracted solar center and a flat horizon without terrain
shading. In this release the [core applies a scale factor](https://github.com/NCAR/tuv-x/blob/ac55c729c894fb37e698f31b06705648d9b79388/src/core.F90#L278-L279).
Despite the argument name, passing 1.02 multiplied J by 1.02 at fixed
zenith angle. Run at unity and divide by squared distance in AU once.
Scaling the incident photon input by $1/1.02^2$ separately reproduced
this correction at 0.3 rad. Read the ground **rate** directly, including
the model’s temperature-dependent `NO2 tint` cross section and yield
(both `NO2_1.nc` in their respective directories). Map O(³P) to the
isolated O product. Do not apply a second yield.

Keep the diagnostic `actinic_flux` array out of the synthetic helper.
At unity distance and 0.3 rad, its direct component at 120 km was
1.0 at both 310 and 320 nm despite the per-nm photon flux label.
The [rate calculation](https://github.com/NCAR/tuv-x/blob/ac55c729c894fb37e698f31b06705648d9b79388/src/photolysis_rates.F90#L321-L325)
sums the direct, upward and downward components and multiplies by
extraterrestrial flux internally. Using the diagnostic values directly
as photon densities would omit that factor.

Run this block to write the two ground frequencies side by side.

```python
import os
from datetime import datetime, timedelta, timezone
from math import pi
from pathlib import Path

import ephem
import musica
import numpy as np
from musica.tuvx import v54

output = Path.cwd()
site = ephem.Observer()
site.lat, site.lon = "35.88", "-106.27"
site.elevation, site.pressure = 2000, 0
start = datetime(2025, 7, 1, 6, tzinfo=timezone.utc)
site.date = start
rise, setting = [
    round((event(ephem.Sun(), use_center=True) - site.date) * 86400)
    for event in (site.next_rising, site.next_setting)
]

z = musica.Grid(name="height", units="km", num_sections=118)
z.edges = np.arange(2.0, 121.0)
z.midpoints = z.edges[:-1] + 0.5
wave = v54.wavelength_grid()
grids = musica.GridMap()
grids["height", "km"] = z
grids["wavelength", "nm"] = wave
profiles = musica.ProfileMap()
for key in v54.profile_data_files:
    grid = wave if key in ("surface albedo", "extraterrestrial flux") else z
    profile = v54.profile(key, grid)
    profiles[key, profile.units] = profile

os.chdir(os.path.dirname(v54.config_file_path()))
branch = "NO2+hv->NO+O(3P)"


def column(scale):
    aerosol = v54.radiator("aerosol", z, wave)
    aerosol.optical_depths = aerosol.optical_depths * scale
    radiators = musica.RadiatorMap()
    radiators["aerosol"] = aerosol
    return musica.TUVX(
        grid_map=grids,
        profile_map=profiles,
        radiator_map=radiators,
        config_path=v54.config_file_path(),
    )


def frequency(model, angle, au):
    rates = model.run(
        sza=angle, earth_sun_distance=1.0
    ).photolysis_rate_constants
    assert rates.units == "s^-1" and rates.vertical_edge.units == "km"
    return rates.sel(reaction=branch, vertical_edge=2.0).item() / au**2


clear, loaded = column(0), column(1)
rows = []
for t in range(0, 86401, 300):
    if rise < t < setting:
        site.date = start + timedelta(seconds=t)
        sun = ephem.Sun(site)
        angle = pi / 2 - sun.alt
        assert 0 < angle < pi / 2
        pair = [
            frequency(m, angle, sun.earth_distance) for m in (clear, loaded)
        ]
        assert all(0 < j < 0.05 for j in pair)
        rows.append((t, *pair))
os.chdir(output)
np.savetxt(
    "daylight.txt",
    rows,
    fmt="%d %.9g %.9g",
    header="elapsed_s  no_aerosol_per_s  v54_aerosol_per_s",
)
print(rise, setting)
```

Check for elapsed seconds 21,436 and 73,245 and 173 illuminated rows.
For the refinement run, regenerate with a 150 s step. In the preparation
block, change the expected daylight times to
`np.arange(21450, 73201, 150)`, the full-day step and gap limit to 150 s
and update the provenance. Keep both horizon knots. Bind to fresh files
and replay as above. The solver stops at every requested time.

#### Check sensitivity to the sunrise cutoff

At 150 s spacing, daily exposures are 357.9373 and 357.3439 (without
and with aerosol), within 0.005% of the 300 s results. At 06:30, NO₂
falls to 6.3163 and 7.2793 ppb, respectively. This comparison gives
no general convergence bound. The first daylight sample
falls 14 s after sunrise instead of 164 s, while the sunset ramp stays
45 s long. The shorter sunrise ramp increases $D$ through 06:00 by
0.01361 and 0.01272, more than the net increases of 0.01052 and 0.01057
by 06:30. Grid alignment matters even at finer spacing. A 60 s grid
from midnight gives a 44 s ramp and raises the analytical aerosol-free
result at 06:30 to 6.3394 ppb.

To isolate the effect of omitted twilight, evaluate `frequency` every
10 s from 05:00 to 06:30 MDT, allowing zenith angles above 90°. Add
the unrounded sunrise (about 21,436.49 s after midnight) as a knot and keep
the model J there. Integrate by trapezoids to 06:30 and apply
$20\exp(-D)$. Starting at sunrise gives 6.316 and 7.277 ppb. Including
the modeled light from 05:00 onward lowers these to 5.736 and 6.675 ppb.
This tests the cutoff over one morning window. It does not establish
the accuracy of modeled twilight at the site.

As an independent scale check, [Saunders et al., Table 2, J4](https://acp.copernicus.org/articles/3/161/2003/acp-3-161-2003.pdf#page=6)
gives $0.01165\mu^{0.244}\exp(-0.267/\mu)$ s⁻¹ for positive solar
zenith cosine $\mu$. With the same 150 s geometry and night cutoff,
this gives peak 0.008805 s⁻¹ and daily exposure 311.34. That clear-sky
fit used 45° N and 0.5 km on July 1.

The daily totals hide a large difference in morning loss. By 06:30 MDT,
the 150 s MCM series gives $D=0.2211$, compared with $D=1.1526$ for
aerosol-free TUV-x. Applying $20\exp(-D)$ leaves **16.03 ppb** NO₂
with MCM and **6.32 ppb** with TUV-x. The two calculations share solar
angles but assume different atmospheres. The daily comparison checks
the scale of J. It cannot validate the morning profile or establish
accuracy at the site without independent observations.

### Choose a light source for a field experiment

The Los Alamos replay uses modeled branch J only. For another site or
date, set `origin_utc` on the supplied J history. The synthetic spectral
helper uses elapsed time only. Retain versions, QC, uncertainty, reuse
terms and gap limits with each new source.

| Route and source | Decision for July 1 and reuse | Next check |
| --- | --- | --- |
| Measured J | No matching ground series identified. [ATom CAFS](https://daac.ornl.gov/ATOM/guides/ATom_CAFS_Instrument_Data.html) reports aircraft data through 2018. No records reused. | Obtain permission and a station record with sampling height, UTC coverage, averaging intervals, calibration, angular response, dark correction, uncertainty, gaps and QC flags. Compare the measured branch with a model constrained to that atmosphere. |
| Modeled J | [MUSICA](https://pypi.org/project/musica/0.19.0/) and [musica-data](https://pypi.org/project/musica-data/2026.11.18/) list Apache-2.0. [PyEphem](https://pypi.org/project/ephem/4.2.1/) lists MIT. The synthetic controls and calculated series use the repository MIT license. | Check profile, horizon and radiative transfer assumptions against local measurements before drawing field conclusions. |
| Measured spectra | [LANL climatology, §7](https://cdn.lanl.gov/456d86c3-86dd-42cc-985f-4dc749584abc.pdf#page=43) describes broadband shortwave irradiance (0.3–2.8 μm). It cannot supply spectral actinic flux. No data copied. | Seek licensed, simultaneous up/down actinic spectra at the site, with the same timing and QC checks plus wavelength calibration and spectral response. |
| Modeled spectra | TUV-x offers component diagnostics. The direct rate avoids transferring spectra between grids. We could not establish a common air or vacuum wavelength convention from the molecular file metadata alone. | Verify wavelength conventions, direct and both diffuse components, bin integrals versus densities, grid convergence and the molecular data below. Compare integrated J with the same run’s branch rate as a units check and with independent actinometry for accuracy. |

For example, [Quick TUV 5.3](https://www.acom.ucar.edu/Models/TUV/Interactive_TUV/)
offers separate output choices for actinic flux and irradiance. Its
[instructions](https://www.acom.ucar.edu/Models/TUV/Interactive_TUV/InstructionsWebTUV.pdf#page=2)
specify unit weights for direct, diffuse down and diffuse up for the
all-direction field. Verify the output altitude and spectral units
before comparing any model with a local instrument.

Both spectral routes also need reusable, temperature-matched molecular
data. [JPL 19-5, Tables 4C-1-2 and 4C-1-3](https://jpldataeval.jpl.nasa.gov/pdf/NASA-JPL%20Evaluation%2019-5.pdf#page=599)
uses [Vandaele et al.](https://doi.org/10.1016/S0022-4073%2897%2900168-4)
absorption at 220 and 294 K. The yield table uses 248 and 298 K and
gives unity from 300 through 398 nm, then a wavelength-dependent falloff.
The two tables use different wavelength intervals. Multiply the tabulated
cross-section numbers by $10^{-20}$ to recover cm² per molecule.
Using 294 K absorption
at 298 K needs a justified temperature treatment. Establish common
spectral support, bound omitted tails, resolve structure within bins
and propagate flux, cross-section and yield uncertainties. Verify reuse
rights for each specific file before distributing it. The
[report’s copyright notice](https://jpldataeval.jpl.nasa.gov/pdf/NASA-JPL%20Evaluation%2019-5.pdf#page=2)
reserves rights to Caltech. No such tables are bundled with this calculation.

Measured light already includes ambient aerosol effects. For a clear-sky
model specify aerosol loading, optical properties and vertical distribution
or deliberately choose an aerosol-free control. Hold other inputs fixed
when comparing the two. A prescribed J history cannot respond to evolving
particles in the box.

## Rates, units and temperature

For reaction $r$ the molar extent rate per volume of air is
$q_r=k_r\prod_j c_j^{o_{rj}}$, where $c_j$ is mol/m³ and $o_{rj}$ is
the kinetic order. The species tendency sums products minus reactants times
$q_r$ over the mechanism. The process converts the native gas concentrations
in kg/m³ to molar units before integration and converts back on publication.

Stoichiometric coefficients are positive integers. If one loss has several
outcomes, write a separate reaction for each and
[split the rate coefficient](../../theory/chemistry/oxidation-precursors.md#theory-2.4.2-p9)
among them. The optional reaction
mapping `orders` overrides individual default reactant orders with
nonnegative integers. An additional rate dependency can have a positive
order and zero net stoichiometry. See the [worked example with a conserved collider](../../theory/chemistry/reaction-kinetics.md#theory-2.1.3-eq8). The rate units follow the sum of the orders.

| Total order | Coefficient units in the native file |
| --- | --- |
| 0 | `mol/m^3/s` |
| 1 | `1/s` |
| 2 | `m^3/mol/s` |
| 3 | `m^6/mol^2/s` |

For temperature dependence, replace the constant rate with an Arrhenius
record. For example, a second-order reaction may use
`{"type":"arrhenius","A":2,"b":1,"Ea_J_per_mol":1000,"T_ref_K":298,"units":"m^3/mol/s"}`.
The rate coefficient is $A(T/T_{ref})^b\exp[-E_a/(RT)]$. Each box supplies
its own positive temperature in K, held fixed during its chemistry interval.

## Diagnose an MCM peroxy branch

How fast would C66O2 form C66O at a given instant? In the complete
[York MCM v3.3.1 export](https://mcm.york.ac.uk/MCM/about/archive), KPP
reaction 1000 uses the total number density of the peroxy pool. The sum
includes C66O2 itself and excludes HO2. This branch exists only in the
complete mechanism. The α-pinene subset contains no C66O2.

For a reaction shared by both mechanisms, compare HOCH2CO3 → HCHO + HO2
in subset 114 and complete 2741. They use the same rate expression, but
the [pool sums](../../studies/validation/condensation/gas-chemistry.md#mcm-peroxy-pools)
require 68 and 1,228 member concentrations respectively. Neither row
supports the C66O2 diagnostic.

Select only complete reaction 1000 from catalog 1.0.0 with the default oxygen
policy. Use a fresh destination for the lock. After the first fetch, the
lock contains all the evidence needed for offline diagnostics. Inspect
the member names under the selected snapshot and the source units and
remaining blockers under the channel.

```python
from particula.dynamics.chemistry.catalog import ChemistryCatalog
from particula.dynamics.chemistry.catalog.ro2 import diagnose_c66o2

catalog = ChemistryCatalog()
release = catalog.fetch(catalog_version="1.0.0")
snapshot = release["snapshots"]["mcm-full"]["id"]
reaction = snapshot + "/1000"
lock = "peroxy.lock.json"
catalog.export([reaction], lock, target="lock")
report = catalog.requirements(lock_path=lock)
members = report["snapshots"][snapshot]["RO2"]
row = report["channels"][reaction]
print(len(members), row["dependencies"]["ro2_diagnostic"])
print(row["blockers"])
```

Choose one source for the pool at each stage. For a **dynamic sum**,
supply each of the 1,228 named slots exactly once, in any order. For a
**prescribed total**, supply only C66O2 and an external RO₂ value that
already includes it. Use finite nonnegative number densities in molecules
per cm³ of air throughout. Align measurements to the stage time and
verify their species coverage. A missing member or gap needs data.

Compare both choices at the same synthetic state. Here we deliberately
set every other slot to zero. For research data, pass the original
name–value pairs so duplicate entries can be detected. Rebuild the inputs
from the current state on every call.

```python
state = dict.fromkeys(members, 0.0)
state.update(C66O2=2e8, CH3O2=3e8, C2H5O2=5e8)
dynamic = diagnose_c66o2(
    lock, concentrations=list(state.items()), units="molecule/cm^3"
)
fixed = diagnose_c66o2(
    lock, concentrations=[("C66O2", 2e8)], prescribed_ro2=1e9,
    units="molecule/cm^3",
)
for result in (dynamic, fixed):
    print(result.pool, result.coefficient, result.progress)
    print(result.d_progress["C66O2"], result.material_blockers)
```

The branch factor is $b=0.6\times8.40\times10^{-13}$ cm³ molecule⁻¹ s⁻¹.
At $P=10^9$ molecules cm⁻³, both calculations give $k=bP=5.04\times10^{-4}$
s⁻¹ and progress $r=kx=100800$ molecules cm⁻³ s⁻¹ for $x=[\mathrm{C66O2}]$.
Changing $x$ also changes the dynamic pool. Its progress derivative is
$k+bx=6.048\times10^{-4}$ s⁻¹. Holding the total fixed gives just $k$.
The prescribed `RO2` derivative measures sensitivity to external forcing.

**Stop before integration.** The listed product has one fewer oxygen
atom than the reactant. The sum specifies neither a reaction partner
nor its products. Check identities, oxygen fate and signed exchanges
before constructing material tendencies. The diagnostic returns the
listed atom difference and material blockers even at zero progress.
Native export and box binding remain unavailable for this selection.

## Run the E3SM HO2 self-reaction

How fast does a pulse of HO₂ decay in humid air? E3SM v3.0.0 adds two
contributions to the same reaction, 2 HO₂ → H₂O₂ + O₂. Select both
`uci4` and `uci5` for the sum. To isolate one contribution, keep just
its ID in the selection. The box never adds the other term implicitly.

After the [offline setup](#replay-catalog-100-offline), save an ordinary
catalog 1.0.0 lock. Generic native export remains unavailable. Inspect
`ho2_self_inputs` for this CPU binding. Set water vapor explicitly in
molecules/cm³, even for a dry run (zero). Water stays fixed. Total air
density comes from pressure and temperature and enters only `uci4`.
Use 220–320 K and 100–10⁷ Pa. For mixing ratios use `air_basis="wet"`.

```python
import json
from pathlib import Path
from particula.dynamics.chemistry.catalog import ChemistryCatalog
from particula.dynamics.chemistry.catalog.closed_box import bind_closed_box
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.execution.cpu_simulation import CPUSimulation

catalog = ChemistryCatalog(read_only=True)
release = json.loads(Path("release.json").read_text())
base = release["snapshots"]["e3sm"]["id"]
lock = "ho2-self.lock"
catalog.export([base + "/uci4", base + "/uci5"], lock, target="lock")
print(catalog.requirements(lock_path=lock)["ho2_self_inputs"])
inputs = dict(
    format="particula.closed-gas-inputs/1", provenance="Synthetic HO2 pulse",
    temperature_K=298, pressure_Pa=101325, duration_s=100,
    units="molecule/cm^3",
    ho2_self=dict(oxygen="evolving", water_molecules_cm3=3.8e17),
    columns=[
        dict(name=name, initial=dose, molar_mass_kg_per_mol=mass,
             saturation_ratio=0)
        for name, dose, mass in [
            ("HO2", 1e9, 0.033006), ("H2O2", 0, 0.034014),
            ("O2", 0, 0.031998),
        ]
    ],
)
box = bind_closed_box(lock_path=lock, inputs=inputs)
process = GasChemistry(box.bound, ChemistrySolver(rtol=1e-10, atol=1e-25))
state = box.aerosol(1)
process.initialize_budget(state)
run = CPUSimulation(state, process, time_step=box.duration_s)
run.step(box.duration_s)
report = process.report(run.snapshot())
for rid, channel in report["channels"].items():
    print(rid.split("/")[-1], channel["extent_mol_m3"] * 6.02214076e17)
```

The two printed extents sum to about 2.425 × 10⁸ events/cm³. Each product
gains that many molecules/cm³ and HO₂ loses twice as many. Starting O₂
at zero isolates newly formed oxygen in this synthetic box. The three
columns evolve freely. Do not add M or water to them. See the
[rate and budget checks](../../studies/validation/condensation/gas-chemistry.md#water-dependent-ho2-loss).

## Check E3SM peroxynitric acid formation

How much HO₂ disappears in 100 s when NO₂ starts at the same number
density? Select only the forward association `HO2NO2f` from E3SM v3.0.0.
Use the default oxygen policy. The source lists M on both sides. The
[generated rate and tendencies](../../studies/validation/condensation/gas-chemistry.md#e3sm-forward-association)
establish M as a prescribed air bath for this specific channel.

Fetch catalog 1.0.0 once. Save the lock and inspect the isolated selection
offline thereafter. The generic export denial and source-only composition
screen remain visible. Look for the separate falloff binding in
`dependencies` and the required pressure in `inputs`.

```python
from particula.dynamics.chemistry.catalog import ChemistryCatalog
from particula.dynamics.chemistry.catalog.closed_box import bind_closed_box
from particula.dynamics.chemistry.catalog.e3sm import ho2no2_rate
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.execution.cpu_simulation import CPUSimulation

catalog = ChemistryCatalog()
release = catalog.fetch(catalog_version="1.0.0")
channel = release["snapshots"]["e3sm"]["id"] + "/HO2NO2f"
lock = "formation.lock.json"
catalog.export([channel], lock, target="lock")
requirements = catalog.requirements(lock_path=lock)
print(requirements["channels"][channel]["dependencies"])
```

Opt in with `falloff="e3sm_ho2no2"`. Give exactly three gas columns.
The masses use CIAAW abridged weights in kg/mol. The zero saturation
ratios fill the environment fields and have no kinetic role. At 300 K
and 100000 Pa the effective coefficient already includes the collider.
Adding M as a column or a kinetic order would double count it.

```python
inputs = dict(
    format="particula.closed-gas-inputs/1",
    falloff="e3sm_ho2no2",
    provenance="Synthetic equal doses, CIAAW 2024 abridged masses",
    units="molecule/cm^3", temperature_K=300, pressure_Pa=100000,
    duration_s=100,
    columns=[
        dict(name=name, initial=dose, molar_mass_kg_per_mol=mass,
             saturation_ratio=0)
        for name, dose, mass in [
            ("NO2", 1e9, 0.046005), ("HO2", 1e9, 0.033006),
            ("HO2NO2", 0, 0.079011),
        ]
    ],
)
box = bind_closed_box(lock_path=lock, inputs=inputs)
rate = ho2no2_rate(
    temperature_k=inputs["temperature_K"], pressure_pa=inputs["pressure_Pa"]
)
print(rate.effective, rate.m3_per_mol_s)
```

Expect 1.28437 × 10⁻¹² cm³ molecule⁻¹ s⁻¹ or 773466 m³ mol⁻¹ s⁻¹.
Advance the freely evolving gases using the native CPU RK23 budget.
Read concentrations back in molecules/cm³ in the original column order.

```python
chemistry = GasChemistry(box.bound, ChemistrySolver(rtol=1e-10, atol=1e-24))
state = box.aerosol(volume_m3=0.25)
chemistry.initialize_budget(state)
simulation = CPUSimulation(state, chemistry, time_step=box.duration_s)
simulation.step(box.duration_s)
gas = simulation.snapshot().gas
print(gas.concentration[0] / gas.molar_mass * 6.02214076e17)
```

Each reactant falls to about 8.86182 × 10⁸ molecules/cm³. The product
gains 1.13818 × 10⁸. To test pressure sensitivity, change total pressure
and bind a new box. The process reads temperature and pressure at each
interval and holds both fixed within it. The numerical domain is 220–320 K
and 100–10⁷ Pa. The extremes probe the formula. This isolated test omits
thermal decomposition, light, and other sinks. It cannot predict atmospheric
persistence or establish the physical accuracy of the source fit.

## Compare evolving and maintained OH

How much formaldehyde remains if an external source replaces every OH
molecule consumed? Use the same locked WACCM channel for two small CPU
boxes. The [source reaction at line 893](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/pp_waccm_tsmlt_mam4/chem_mech.in#L893)
is CH₂O + OH → CO + H₂O + H. Atomic H needs its own gas column.
This isolated experiment excludes subsequent reactions of H and radical
recycling.

Fetch catalog 1.0.0 once and save the lock in a fresh working directory.
Use the same Python session for the following blocks.

```python
from particula.dynamics.chemistry.catalog import ChemistryCatalog
from particula.dynamics.chemistry.catalog.closed_box import bind_closed_box
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.execution.cpu_simulation import CPUSimulation

catalog = ChemistryCatalog()
release = catalog.fetch(catalog_version="1.0.0")
snapshot = release["snapshots"]["waccm"]["id"]
lock = "formaldehyde.lock.json"
catalog.export([f"{snapshot}/CH2O_OH"], lock, target="lock")
```

Choose equal synthetic doses of 10⁹ molecules/cm³ for CH₂O and OH at
298 K. Over 120 s this gives about one e-fold of loss with maintained OH.
The pressure and zero saturation ratios are illustrative inputs to the
gas container. They have no effect on this rate. The masses are in kg/mol.

```python
inputs = dict(
    format="particula.closed-gas-inputs/1",
    provenance="Synthetic equal doses, CIAAW 2024 abridged masses",
    units="molecule/cm^3", temperature_K=298, pressure_Pa=95000,
    duration_s=120,
    columns=[
        dict(name=name, initial=dose, molar_mass_kg_per_mol=mass,
             saturation_ratio=0)
        for name, dose, mass in [
            ("CH2O", 1e9, 0.030026), ("OH", 1e9, 0.017007),
            ("CO", 0, 0.028010), ("H2O", 0, 0.018015), ("H", 0, 0.001008),
        ]
    ],
)
box = bind_closed_box(lock_path=lock, inputs=inputs)
solver = ChemistrySolver(rtol=1e-9, atol=1e-22)
```

Run the closed case first. Then hold OH at its stated initial concentration
during every kinetic evaluation. Each call starts from the same inputs.
Read the final CH₂O concentration in molecules/cm³ and the external OH
supply in mol for the represented 0.25 m³ of air.

```python
closed_gas = GasChemistry(box.bound, solver, track_budget=True)
fixed_gas = GasChemistry(box.bound, solver, prescribed=["OH"])
reports = []
for gas in (closed_gas, fixed_gas):
    state = box.aerosol(volume_m3=0.25)
    gas.initialize_budget(state)
    simulation = CPUSimulation(state, gas, time_step=box.duration_s)
    simulation.step(box.duration_s)
    reports.append(gas.report(simulation.snapshot()))
closed, buffered = reports
for run in (closed, buffered):
    gases = run["species"]
    print(gases["CH2O"]["final"]["mol_m3"] * 6.02214076e17)
    print(gases["OH"]["replacement"]["mol"])
    print(run["mass_kg"]["per_box"], run["atoms_mol"]["H"]["per_box"])
```

Check the endpoints in the source units. With $k=5.5\times10^{-12}\exp(125/T)$ in cm³ molecule⁻¹ s⁻¹ and initial dose $c_0$,
the closed solution $c_0/(1+k c_0 t)$ gives about 4.99013 × 10⁸
molecules/cm³ of each reactant. Maintained OH keeps the loss rate per
CH₂O molecule constant, so $c_0\exp(-k c_0 t)$ gives about 3.66427 × 10⁸
molecules/cm³ of CH₂O. Each product gains one molecule per CH₂O consumed.
External OH supply rises from zero to about 2.63018 × 10⁻¹⁰ mol per box.
These are numerical checks with synthetic exposure. Keep observations for
scoring separate from the prescribed inventory.

### Read the material budget

- `box` preserves the initial preflight record. Keep it with the lock,
  run report and input provenance. `final_kg_m3` follows all input columns.
  The species and budget tables cover only the bound gases.
- `channels` gives each accepted extent in mol/m³ and mol. The kinetic
  orders govern rates. The signed net coefficients govern material.
  For example, O₂ in WACCM `O1D_O2b` affects the rate and appears unchanged
  on both sides. Its net exchange is zero.
- For each gas, `chemistry` sums net coefficients times extents.
  `replacement` is its opposite for a prescribed gas and zero otherwise.
  Positive amounts enter the gas. To export newly formed H, use
  `prescribed=["OH", "H"]`. The H replacement becomes negative.
  A shared gas has one owner across all channels. Each entry reports
  `mol_m3`, `kg_m3`, `mol` and `kg`. Divide an amount by duration in seconds
  for a mean flux. For a constant target, `target_change` is zero.
- For mass and each element, check the `residual` against the scale of
  that inventory. Subtract the initial amount, signed external supply and
  changes by other processes from the final amount. `external` includes
  only `replacement` and `target_change`. `other_processes` records net
  changes to evolving gases between chemistry steps and at observation.
  The report sums the signed species terms separately for `per_m3` and
  `per_box` before rounding each residual.
  Check individual species too. A large background can hide a small error.

For a trace gain on a large background, read `chemistry` directly.
Subtracting two rounded water concentrations can lose significant digits.
The process carries the rounding error from each accepted RK23 addition
into the next step for both concentrations and extents. It advances a
depleting gas directly, so it can resolve a small remainder even when
the accumulated loss nearly equals the starting inventory.

Check the numeric range when choosing the air volume. Nonzero starting
inventories must be representable in both mol and kg per box before
integration. After deep depletion, a positive molar concentration can be
too small to represent in kg/m³ or mol per box. When a derived density
is subnormal or rounds to zero, the process computes kg by multiplying
mol/m³, molar mass and volume with a single rounding of the product.
Initial kg come from the supplied mass density and air volume. Near the
binary64 limit, a nonzero box exchange can round to zero per m³. These
trace values have limited precision. A rounded zero alone cannot
establish complete depletion.
Overflow and nonfinite values still cause an error.

### Combine gas chemistry with other processes

Use `box.aerosol(volume_m3=...)` for a gas-only box with an empty resolved
particle slot. For a populated aerosol, bind to the ordered gas columns
and supply your own native particle data. Use the catalog's `box.bound`
to retain its channel IDs, input record and oxygen policy. A hand-written
mechanism needs complete elemental compositions for budgets. Name targets
by their actual gas columns, including aliases. For each box, read
`gas.report(state, box=i)` using its zero-based index and its own constant
represented air volume. Unbound gases stay outside the budget.

When you call `gas.initialize_budget(state)` at elapsed time zero, every
box using a catalog binding must match its preflight gas densities,
`temperature_K` and `pressure_Pa`.
For a different start, update the original inputs, call
`bind_closed_box(lock_path=lock, inputs=inputs)` again and build a fresh
state and process from that binding. Hand-bound mechanisms can start
with different temperatures and pressures across boxes.

The report's `box` record describes catalog preflight. The native
environment can change after initialization. A fresh budget starting at
nonzero elapsed time uses the state supplied at that time, including its
environment, and accumulates no earlier exposure. Save that starting
state and record subsequent changes to temperature and pressure with
their times and box IDs to reproduce the run.

Call `initialize_budget` once per fresh aerosol. It registers native
`gas_chemistry.*` fields for a single budget. Every sequence or simulation
that advances this state must include its budget owner. A standalone split
or condensation solver cannot advance that clock.

For whole-cycle rollback and restart, pass the built-in processes directly
to `CPUSimulation`. For example, let OH evolve, then
[flush the chamber](dilution.md) at 0.001 s⁻¹ after each chemistry step.
Resume after 60 s with the same ordered sequence. Check the amount of
OH removed by dilution from the 0.25 m³ sample.

```python
from particula.dynamics import Dilution, DilutionStrategy

state = box.aerosol(volume_m3=0.25)
closed_gas.initialize_budget(state)
flush = Dilution(DilutionStrategy(coefficient=0.001))
sequence = closed_gas | flush
simulation = CPUSimulation(state, sequence, time_step=60)
simulation.step(60)
simulation = CPUSimulation.resume(simulation.checkpoint(), sequence)
simulation.step(120)
oh = closed_gas.report(simulation.snapshot())["species"]["OH"]
removed = -oh["other_processes"]["mol"]
assert removed > 0 and oh["replacement"]["mol"] == 0
print(removed)
```

Dilution removes about 2.76 × 10⁻¹¹ mol of OH over the two cycles.
This loss appears separately from the chemical loss. A prescribed OH
target would conflict with dilution because both would set that column.

If a sequence neighbor or a direct call changes an evolving gas density
since chemistry last published it, chemistry treats the new density as
an absolute overwrite. Its net change goes to `other_processes`.
The `replacement` field records only the supply or removal needed to
offset chemistry in a prescribed gas. Chemistry retains concentration
rounding corrections only for unchanged columns. Applying an old
correction after an overwrite could add mass the writer never supplied.

Repeated overwrites can discard a chemical gain smaller than the spacing
between representable concentrations on every cycle. For trace production
on a large background, read the species `chemistry` term and the channel
`extent_mol_m3`. Compare the mass and element `residual` values with the
trace signal as well as the total inventory.

Reserve prescribed columns for this gas process. Dilution writes every
gas. Nucleation consumes gases with positive counts in its injection
composition. A precursor used only to set the rate may be prescribed.
Condensation with gas updates enabled owns its mapped, partitioning gases
except those explicitly skipped. A zero instantaneous flux still counts
as a potential write. `OpticalHeating` writes the vapor column named by
`gas_water`. Leave that gas free to evolve. The scheduler checks these
conflicts before either process runs. Changing a prescribed density or
the volume invalidates continuation.

Budgets and prescriptions require native CPU RK23 and one scalar absolute
tolerance in mol/m³ for concentrations and extents. They exclude prepared
execution, statistical particles, ROS3 and the vector-only `integrate` method.
Ordinary closed `GasChemistry` retains its existing solver choices. Supply
real tolerances and step sizes. Only `rtol` may be zero.

Use budgets for small reaction selections. Each channel adds native
fields for its extent and rounding correction. Pairwise checks for
overlapping writes can become expensive as the number of fields grows.
Benchmark a representative sequence and box count before a larger study.

A rejected trial discards its changes and rounding errors.
`CPUSimulation.step` checks every box after the last writer and commits
state, clock and budget together. A failed cycle leaves the simulation at
its previous accepted time.

For this feature, use callbacks, custom process subclasses and
`CPUTransfer` wrappers only in direct sequences. `CPUSimulation` rejects
them. If a direct sequence needs a wrapper around the budget owner,
use `CPUTransfer(gas)`. Direct execution commits each successful gas
substep across all boxes. Earlier substeps and processes can remain
committed if a later process fails. The scheduler cannot infer which gas
columns an arbitrary callback writes. A conflict may surface after the
callback publishes changes. External side effects such as file writes
also survive failure.

Prescribing a column requires a balanced native mechanism. All seven
catalog 1.0.0 selections that require `--close-oxygen`, including MCM 7,
reserve O₂ for an evolving column. CAMx 12 lists O₃ + OH → HO₂. Its
products lack two oxygen atoms. The missing species and its coefficient
need source evidence before a flux can be assigned.

## Drive OH with a concentration history

Can a box finish with its original OH concentration and still need an
external supply? Continue the [paired OH runs](#compare-evolving-and-maintained-oh)
in the same Python session. Use the [synthetic OH samples](https://raw.githubusercontent.com/uncscode/particula/main/docs/data/gas-chemistry/oh-targets.json)
from `docs/data/gas-chemistry/oh-targets.json`. Save the file as
`oh-targets.json` beside the lock. These irregular samples illustrate a
measurement workflow. The second case represents output from a synthetic
model with OH increasing by 10⁷ molecules/cm³ each second.

Both sources prescribe absolute concentrations. For each gas choose one
owner. Leave it to evolve, hold it constant with `prescribed`, or name it
in `forcing["targets"]`. An emission rate would add material per unit time
while allowing the concentration to evolve. This process accepts no emission
rates. To compare a measurement with a prediction, keep that observation
out of the forcing.

### Specify the clock and sample quality

Use the same `particula.gas-targets/1` JSON file or Python mapping for
measurements and model output. Keep the original units, conversion and
sampling assumptions in the study record.

- All series share one strictly increasing `times_s` axis in elapsed
  simulation seconds. Start at zero. The last entry in `times_s` sets the
  end of the validity window, including on restart. Both endpoints are
  included. For a catalog binding the last entry must equal `duration_s`.
- Omit `origin_utc` for elapsed-only data. When supplied, it labels
  simulation second zero in `YYYY-MM-DDTHH:MM:SSZ` form. The label stays
  in the report and restart identity. It never shifts the samples or
  changes the chemistry. Only align to a calendar when a process explicitly
  needs an absolute date. Do not invent one or supply JSON `null`.
- Match `units` to the initial box. Use `molecule/cm^3`, `mol/m^3` or
  `kg/m^3` of air. The [same conversions](#change-concentration-units)
  apply at every sample. Convert mixing ratios upstream using the relevant
  air basis, pressure and temperature and document that choice.
- Give each exact gas name a `source` of `measurement` or `model`, a
  `provenance` string, point `values` and `qc` flags. Zero means usable.
  Translate the provider's flags explicitly. Every value must be finite
  and nonnegative. At time zero the first sample must match the initial
  column at binary64 precision. For a hand-bound target in
  `molecule/cm^3`, initialize the
  gas density in kg/m³ as `(value * (1e6 / AVOGADRO_NUMBER)) * molar_mass`.
  Use the first sample for `value`, the column's molar mass in kg/mol and
  `AVOGADRO_NUMBER` from `particula.util.constants`. Changing the order of
  operations can change the last bit. Use lists or one-dimensional unmasked
  NumPy arrays.
  Resolve missing or flagged samples before running and retain the
  original data.
- Exact zeros are valid. At each knot and requested stop, a positive
  target must convert to normal binary64 values in both mol/m³ and kg/m³
  (at least about 2.2251 × 10⁻³⁰⁸ in each). Preflight rejects smaller
  targets because rounding through mass density could erase part of a
  ramp on restart. This restriction applies to prescribed histories.
- Choose `max_gap_s` from the support of that source. Larger intervals
  fail preflight even beyond a requested early stop. For this check only,
  the process compares the shortest round-trip decimal representations
  of the binary64 times and limit exactly. From 0.3 to 0.4 s the gap
  meets a 0.1 s limit. Ending at 0.4000000000000001 s exceeds it.
  Integration uses the original timestamps.
- There is no extrapolation or automatic filling. Choose `interpolation`
  explicitly. With `linear`, adjacent points define a straight line.
  With `previous`, sample i holds from its timestamp up to the next
  timestamp, exclusive.
  Check the time convention before using interval means as point values.

Compare the histories at the same elapsed times. The pulse uses the
file's hold policy. The model uses a linear ramp. Print the two CH₂O
trajectories in molecules/cm³ alongside their common clock in seconds.

```python
import json
from pathlib import Path

import numpy as np

pulse = Path("oh-targets.json")
ramp = json.loads(pulse.read_text())
ramp["targets"]["OH"].update(
    source="model", provenance="Synthetic linear OH model, absolute number density",
    interpolation="linear", values=[1e9 + 1e7*t for t in ramp["times_s"]],
)
times = [17, 40.25, 53, 75, 91, 120]

def trajectory(source, stops):
    gas = GasChemistry(box.bound, solver, forcing=source)
    state = box.aerosol(volume_m3=0.25)
    gas.initialize_budget(state)
    simulation = CPUSimulation(state, gas, time_step=box.duration_s)
    runs = []
    for t in stops:
        simulation.step(t)
        assert simulation.time == t
        runs.append(gas.report(simulation.snapshot()))
        simulation = CPUSimulation.resume(simulation.checkpoint(), gas)
    return runs

def number(run, name):
    return run["species"][name]["final"]["mol_m3"] * 6.02214076e17

samples, model = trajectory(pulse, times), trajectory(ramp, times)
for t, a, b in zip(times, samples, model, strict=True):
    print(t, number(a, "CH2O"), number(b, "CH2O"))
```

The pulse removes more CH₂O by 53 s, but the ramp overtakes it by 75 s.
At fixed temperature the remaining fraction is
$\exp(-k\int_0^t c_{\mathrm{OH}}(s)\,ds)$. Rectangles for the pulse and
trapezoids for the ramp give OH exposures of 1.275 × 10¹¹ and
1.920 × 10¹¹ molecules s/cm³ at 120 s. The next example prints these as
approximately 2.1172 × 10⁻⁷ and 3.1882 × 10⁻⁷ mol s/m³, respectively.
Expect about 3.4414 × 10⁸ and 2.0062 × 10⁸ molecules/cm³ of
CH₂O, respectively. Each product gains the CH₂O loss. This checks prescribed
exposure in an isolated reaction. A real chamber would require evidence
for the OH history and its time resolution.

### Check jumps, restart and exchange

The process splits at each knot. RK23 evaluates concentrations at the
start, half step, three-quarter step and end of each trial. The last stage
uses the incoming interval's left limit. The reported target at a knot
and the next trial use the new sample, even for a jump at the final time.
A jump changes inventory instantly and adds no exposure. Rejected trials
contribute no exchange.

Compare each restarted run with a single call. Inspect the signed OH
budget at the downward jump and after the return to the starting value.
Here the amounts are mol per 0.25 m³ box.

```python
for source, runs in [(pulse, samples), (ramp, model)]:
    whole = trajectory(source, [120])[0]
    np.testing.assert_allclose(
        runs[-1]["final_kg_m3"], whole["final_kg_m3"], rtol=2e-8, atol=0,
    )
    for key, row in whole["channels"].items():
        np.testing.assert_allclose(
            runs[-1]["channels"][key]["extent_mol"], row["extent_mol"],
            rtol=2e-8, atol=0,
        )
    print(whole["exposure_mol_s_m3"]["OH"])
for run in (samples[2], samples[-1]):
    oh = run["species"]["OH"]
    print(run["time_s"], oh["replacement"]["mol"], oh["target_change"]["mol"])
```

At 53 s the pulse target has fallen below its initial value. Its negative
`target_change` more than offsets the positive chemical `replacement`.
By 120 s the net target change is zero and replacement is about
2.7227 × 10⁻¹⁰ mol. The external term in each mass and atom budget includes
both contributions. The baseline is the signed difference from the original
target. It does not measure the total material moved in both directions.

The simulation advances up to `time_step` seconds toward each requested
elapsed time. Here every requested stop is within one step. For shorter cycles,
repeat `step(t)` until the accepted time reaches `t`. Direct process and
sequence calls instead take a duration and the current `time` in seconds.
At large elapsed times, rounding can change the interval between two
representable times. In a budgeted cycle every process advances by the
difference between those endpoints. A positive substep that would leave
the clock unchanged fails before any process runs.

For a fresh start at a nonzero time, pass that time to both
`initialize_budget` and the simulation. The supplied state must already
match each target at that instant. Exposure and exchange begin there.
The detached `particula.gas-budget/1` report gives this `origin_s` and
the most recent interval's `start_s` and `time_s`.

A fresh adaptive controller starts at each knot and process boundary.
An extra stop between knots can change the step sizes. Compare within
numerical tolerances. Work statistics and `max_trials` cover one process
substep across all its knots. Choose a sufficient budget before starting
or shorten cycles at knots.

### Migrate a standalone gas run

Keep the original selection lock, inputs or saved box, volume, solver
settings and complete forcing history. `particula chem bind` and
`bind_closed_box` check inputs without advancing time. The standalone
runner has been removed. To replay a run, follow the paired OH example
above and map the previous arguments to the native simulation.

| Previous input or output | Native equivalent |
| --- | --- |
| `lock_path`, `inputs`, `volume_m3` | Bind the lock and inputs, then call `box.aerosol(volume_m3=...)`. |
| CPU solver, `prescribed`, `forcing` | Pass the solver and controls to `GasChemistry`. Use `track_budget=True` for a closed run. Call `initialize_budget` once on the fresh state. |
| `until_s` | Step toward the same elapsed stop, or `box.duration_s` for the full run. Repeat the original intermediate stops in order. |
| `particula.gas-box-run/1` or `/2` report | Read `gas.report(simulation.snapshot())` for `particula.gas-budget/1`. Compare species, channel extents, exposure and inventories at matching times and volumes. Report checksums include provenance and format. |
| Embedded JSON checkpoint | `CPUSimulation.resume` rejects the old mapping because it lacks native state. Rerun from the initial inputs up to the saved `time_s`, then take a native checkpoint. |

For example, repeat the pulse using elapsed seconds alone. Start a fresh
run for this comparison. Save at 40.25 s, restore without initializing
again and compare with the dated trajectory at 53 s.

```python
from particula.execution.cpu_restart import (
    load_cpu_checkpoint, save_cpu_checkpoint,
)

elapsed = json.loads(pulse.read_text())
del elapsed["origin_utc"]
gas = GasChemistry(box.bound, solver, forcing=elapsed)
state = box.aerosol(volume_m3=0.25)
gas.initialize_budget(state)
simulation = CPUSimulation(state, gas, time_step=box.duration_s)
simulation.step(17)
simulation.step(40.25)
save_cpu_checkpoint(simulation.checkpoint(), "pulse.npz")
simulation = CPUSimulation.resume(load_cpu_checkpoint("pulse.npz"), gas)
simulation.step(53)
resumed = gas.report(simulation.snapshot())
assert "origin_utc" not in resumed["forcing"]
assert resumed["species"] == samples[2]["species"]
assert resumed["exposure_mol_s_m3"] == samples[2]["exposure_mol_s_m3"]
```

Existing native checkpoints with valid dates keep their original identity.
Use the same process configuration, order, Particula and NumPy versions.
Adding, removing or changing the date on resume fails even though it leaves
the chemistry unchanged in a fresh run. Keep the JSON reports for analysis.
The native checkpoint carries concentrations, extents, rounding corrections
and the accepted clock.

### Use observations only to score a prediction

For the closed run, compare predicted OH with the same synthetic samples
at 17, 53 and 91 s. Use the shared elapsed clock and an illustrative
independent standard deviation of 10⁸ molecules/cm³. The loss operates
only on predictions after integration.

```python
from particula.dynamics.chemistry.observations import ObservationSeries

data = json.loads(pulse.read_text())
observed = data["targets"]["OH"]["values"][1:4]
stamps = data["times_s"][1:4]
comparison = ObservationSeries.create(stamps, np.array(observed)[:, None], [[1e16]])
predicted = []
state = box.aerosol(volume_m3=0.25)
closed_gas.initialize_budget(state)
simulation = CPUSimulation(state, closed_gas, time_step=box.duration_s)
for t in stamps:
    simulation.step(t)
    predicted.append([number(closed_gas.report(simulation.snapshot()), "OH")])
print(comparison.loss(predicted)[0])
```

Changing the comparison values changes the score while leaving OH free
to react. Use independent observations to assess a prescribed scenario.
Comparing a target to itself cannot test the chemistry.

## Integration, failure and restart

Use `rk23` for nonstiff cases. The `ros3` option uses the analytical
mass-action Jacobian and a pivoted dense solve for stiff networks. Both
support scalar or per-species absolute tolerances in mol/m³. A tolerance
tuple follows the sorted mechanism IDs in `mechanism.species`. The initial,
minimum and maximum steps are in seconds. `max_trials` bounds the sum of
accepted and rejected trials per box per interval. Negative trial inventories
trigger step reduction. Choose the interval and tolerances using independent
trajectory and budget checks for the mechanism. [Numerical integration](numerical-integration.md)

For first-order decay with rate constant $k$ and trial duration $h$, the
two RK23 estimates agree at $kh=1$. Both leave a fraction $1/3$ of the
precursor, while the exact fraction is $e^{-1}$. Ordinary gas and resolved
chemistry on NumPy and Warp also compare the trial increment with the
explicit midpoint increment from the second stage. They use the larger of
the absolute embedded difference and one sixteenth of the absolute midpoint
difference for each component. This keeps the usual estimate for pure
decay at $kh \leq 1/2$ and detects cancellation near one lifetime without
extra rate calls. The specialized CPU checks for isolated decay and
photolysis networks still apply.

If an earlier run could have taken a trial near one lifetime, rerun from
before that interval. Compare individual precursor and product concentrations
and any subsequent particle uptake with a smaller `max_step`. A closed mass
budget can hide a wrong product split.

For CUDA, register the adapter explicitly. This example starts from whatever
state is in `aerosol` at preparation.

```python
from particula import ProcessRegistry
from particula.dynamics.chemistry.adapter import GasChemistryAdapter

registry = ProcessRegistry()
registry.register(GasChemistry, GasChemistryAdapter())
with chemistry.prepare(
    aerosol, device="cuda:0", time_step=1.0, process_registry=registry
) as simulation:
    simulation.step()
    saved = simulation.checkpoint()

with chemistry.resume(saved, process_registry=registry) as simulation:
    simulation.step()
    result = simulation.snapshot()
```

Preparation uploads the compiled rates, orders, stoichiometry and indices.
Per-box trial states stay on device. With $n$ participating species, ROS3
uses two dense $n\times n$ matrices per box. The adapter checks its
`workspace_bytes` limit before allocation (default 256 MiB for scratch).
Checkpointed work counts are accepted trials, rejected trials, factorizations
and triangular-system solves, including residual corrections. The device
latches failure 100 for an unsuccessful interval and 101 for a nonfinite
rate coefficient. A synchronization, observation or checkpoint reports a
latched failure. A separate publication kernel commits gas only after all
boxes complete the chemistry operation.

Each process interval starts a fresh adaptive controller. NumPy continuation
uses `CPUSimulation.checkpoint()` and `CPUSimulation.resume()`. Prepared
CUDA continuation requires the same device, compatible mechanism, binding,
solver, and adapter. Both profiles resume at completed outer steps. The
[qualification record](../../studies/validation/condensation/gas-chemistry.md)
covers irreversible gas reactions at prescribed temperature. For bulk
particle reactions and shared gas uptake, see the [resolved chemistry
guide](resolved-chemistry.md).

## Search for a hidden intermediate

Does conversion from A to P require a delay while an intermediate accumulates?
A SiMBA-style search proposes reaction networks, and their predicted
concentration histories can be compared with observations. Give each species a
fixed column and supply the elementary steps allowed by the physical hypothesis.
Here A, I, and P are hypothetical isomers with identical molar masses. The
three rows below specify direct conversion and the two steps of a delayed route.
[SiMBA method](https://doi.org/10.1039/D5SC01473E)

```python
from particula.dynamics.chemistry.discovery import compile_network, enumerate_networks

catalog = {
    name: {"molar_mass_kg_per_mol": 0.1, "elements": {"X": 1}}
    for name in ("gas:A", "gas:I", "gas:P")
}
search = enumerate_networks(
    [(-1, 0, 1), (-1, 1, 0), (0, -1, 1)],
    initial=(True, False, False),
    products=(2,),
    net=(-1, 0, 1),
    max_steps=2,
    max_trials=10,
    max_candidates=10,
)
mechanisms = [
    compile_network(network, catalog, rates=[0.5] * len(network))
    for network in search.networks
]
```

The search returns two mechanisms. Each supplied rate here is an initial
first-order coefficient in s⁻¹. Bimolecular coefficients use m³ mol⁻¹ s⁻¹.
The catalog's insertion order defines the columns when compiling. For a known
overall reaction, `net` requires the selected rows to sum to its stoichiometry
with each step counted once. Omit it to explore competing branches. For a larger
bank, `balanced_steps(phases, composition)` generates single-phase steps with
one or two molecules on each side and a conserved element or pool budget.
Use `interchangeable` only for hidden species with equivalent physical
properties. Record `search.examined` and `search.limit` alongside fitted
results. A trial or candidate limit means eligible alternatives may remain.

For a fixed candidate, wrap each run's objective in an `ExperimentLoss` and
call `fit_experiments` from `particula.dynamics.chemistry.inference`. Reuse
a parameter index across runs to share a rate, and assign a different index
to each run-specific dose. Supply finite physical bounds and feasible starting
vectors. The fitter minimizes summed loss with bounded multistart L-BFGS-B
and accepts an analytical or AD gradient, or three-point finite differences.
Equal lower and upper bounds fix a coefficient for a profile or a zero-rate
control. Compare candidates with the same observations, error model, and refit
budget. Inspect each start's convergence and retain observational ties.
If an experiment measures only total conserved mass, every rate in both
example networks gives the same prediction. Time-resolved P adds information
about the lag. [Worked hidden-intermediate comparison](../../studies/examples/custom-processes/discover_hidden_intermediate.py)

For a coupled chamber, pass gas–particle column pairs to `exchange_pairs`.
A particle product can then age after its vapor precursor condenses, even
when its initial inventory is zero. Set `max_intermediates` to bound how
many noninitial, nonproduct columns a candidate can use.

To rank a search result, use `fit_networks(search, prepare, criterion=...,
tolerance=...)` from the inference module. The supplied `prepare(network)`
returns a `CandidateFit` with training experiments, bounds, starts and any
held-out experiments. With `criterion="held_out"`, choose the tolerance in
held-out loss units. With `criterion="aic"`, supply comparable negative log
likelihoods and choose the tolerance in AIC units. Each result carries its
score, gap, fitted parameters and competitive flag. Inspect all competitive
networks and the search's stopping reason before assigning an intermediate.

---
name: particula-gas-chemistry
description: "Select, lock and run atmospheric gas mechanisms from the Particula reaction catalog, author gas-phase rate laws, or check source kinetics against a box model."
---

# Gas chemistry

Start from the mechanism the researcher wants to reproduce. Locate
`guide/processes/gas-chemistry.md` under the documentation root returned by
the selected interpreter’s `python -m particula_docs`. Check that this install
provides `particula chem`. The Python library and downloadable reaction catalog
have independent versions.

For a published channel, fetch the study’s pinned catalog (for example,
`particula chem fetch --catalog-version 1.0.0`). Search by species and role
with `particula chem search --source waccm --species NO --role reactant --json`.
Inspect the returned ID with `particula chem show`. Check stoichiometry, source
rate units, prescribed reservoirs, photolysis and external rate dependencies.
Alternative models can describe the same reaction. Select one version per
pathway and retain its source and release.

Export the selection with `--target lock`, then use `particula chem export
--lock SELECTION --target native --output MECHANISM` for supported channels.
Read export diagnostics before promising a whole-network run. A lock preserves
the selection even when a host rate routine or reservoir treatment is missing.
Record explicit closed-box oxygen treatment when a source omits O₂.

For a hand-authored or exported gas mechanism, bind `ReactionMechanism` to
the box’s gas species and advance `GasChemistry`. Convert molar initial
conditions to native kg/m³ of air using species molar masses. Compare an
isolated reaction with its analytic trajectory before adding forcing or
coupling. A reproducible first check is WACCM NO + O₃ at 298 K. Starting
with 1 µmol/m³ of each reactant gives 0.586070 µmol/m³ of each after 60 s.
The same guide includes the species binding, solver call and expected result.

For particle-material chemistry use the aerosol chemistry skill. For inferring
an unknown pathway or fitting competing rates, use reaction discovery.

For installed documentation and older-version lookup, use the bundled
[version-matched documentation guide](../../references/sources.md).

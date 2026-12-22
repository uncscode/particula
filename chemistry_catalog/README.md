# Particula atmospheric reaction catalog

The [snapshot manifest](snapshots.json) identifies the source configuration,
input digests and citations for each conversion. Each JSON line preserves one source entry, including
its reported equation,
rate expression, units when known, and source location. Supported entries
also contain a validated native mechanism. Other entries carry a diagnostic
explaining what additional chemistry or host inputs execution would require.

| Configuration | Entries | Native | Upstream reference |
| --- | ---: | ---: | --- |
| [WACCM TSMLT1](waccm.jsonl) | 583 | 39 | [NCAR Whole Atmosphere Working Group](https://www.cesm.ucar.edu/working-groups/whole-atmosphere/code) |
| [MCM v3.3.1 α-pinene](mcm.jsonl) | 881 | 95 | [University of York mechanism exporter](https://www.mcm.york.ac.uk/MCM/export) |
| [MCM v3.3.1 full export](mcm-full.jsonl) | 16,698 | 2,153 | [MCM archive](https://www.mcm.york.ac.uk/MCM/about/archive) · [How to cite the mechanism and its construction protocols](https://www.mcm.york.ac.uk/MCM/about/cite) |
| [E3SM](e3sm.jsonl) | 104 | 4 | [E3SM v3.0.0](https://github.com/E3SM-Project/E3SM/releases/tag/v3.0.0) |
| [WRF-Chem](wrf-chem.jsonl) | 292 | 4 | [WRF v4.6.1](https://github.com/wrf-model/WRF/releases/tag/v4.6.1) |
| [CMAQ CRACMM2](cmaq.jsonl) | 531 | 4 | [EPA CMAQ mechanism](https://github.com/USEPA/CMAQ/tree/5.5/CCTM/src/MECHS/cracmm2) |
| [CAMx](camx.jsonl) | 234 | 6 | [CAMx source and documentation](https://www.camx.com/download/source/) |
| [PMCAMx gas chemistry](pmcamx.jsonl) | 190 | 6 | [Archived PMCAMx-SR sources](https://doi.org/10.5281/zenodo.4071362) |
| [PMCAMx SOAP](pmcamx-soap.jsonl) | 71 | 0 | [Base scheme](https://doi.org/10.5281/zenodo.4071362) |
| [PMCAMx SOAP alternative](pmcamx-soap-alt.jsonl) | 71 | 0 | [Alternative scheme](https://doi.org/10.5281/zenodo.4071362) |

The ten source configurations contain 19,655 entries. The table counts 2,311
individually converted channels, with overlap across configurations. The two
PMCAMx SOAP configurations have zero native gas channels. Their yields require
host oxidants and partitioning. Seven NO + O₃ records set
`requires_closed_oxygen` and require the study to include an evolving O₂
product. Catalog export enforces this choice through `--close-oxygen`.

For offline search, selection locks and export, see the
[gas chemistry guide](../docs/guide/processes/gas-chemistry.md#export-a-selected-gas-reaction).

## Release and reproducibility

The [catalog version](VERSION) controls the independent GitHub release tag,
for example `chemistry-catalog-v1.0.0`. On upstream main, changing VERSION
builds the ZIP from the committed records, runs the catalog tests and publishes
the ZIP and SHA-256 checksum. Use a new version for changed release contents.
Rebuild locally with `python -m scripts.build_chemistry_catalog --output dist/catalog`.

Use `particula chem fetch` for the latest stable data release or
`particula chem fetch --catalog-version 1.0.0` to reproduce a study.

## Proposed product corrections for MCM 3.3.1

The [correction database](../particula/dynamics/chemistry/catalog/mcm_corrections.json)
ships with the library. The offline build above also writes the same
`mcm_corrections.json` and its `.sha256` beside the ZIP. Check it in the
output directory with `sha256sum -c mcm_corrections.json.sha256`. Its own
version and digest identify the proposals independently of catalog 1.0.0.
The published ZIP, source records, counts and default locks stay unchanged.

These are **Particula hypotheses, unconfirmed by York**. Each entry gives
a complete KPP label, original equation and rate, proposed products,
signed O₂ stoichiometry (positive for release), effective equation,
evidence and source fingerprints. The separate
[species database](../particula/dynamics/chemistry/catalog/mcm_species_corrections.json)
keeps the original six proposal digests stable. Check the additional
file with `sha256sum -c mcm_species_corrections.json.sha256`. It pins
both identities, the formation branches and all nine blocked losses.
Only the four isolated formations can use the proposed species via
[a saved lock and CPU box](../docs/guide/processes/gas-chemistry.md#test-a-proposed-mcm-species-identity).
Of the 173 screened oxygen discrepancies, five have product proposals
and four have species proposals. The other 164 remain unresolved.
The extra carbon in 14551 puts it outside that oxygen-only set.

For a catalog installation or a direct import of the
[York archive](https://mcm.york.ac.uk/MCM/about/archive), run
`particula chem corrections --product BCLKET --json` or
`catalog.corrections(product="BCLKET")`. Inspect the returned source ID
and `correction_option.issue`. For local imports, select `--release 3.3.1`,
omit `--aerosol` and include both the constants and species files as
companions to the complete KPP equations. Follow the
[selection and replay guide](../docs/guide/processes/gas-chemistry.md#inspect-a-proposed-mcm-product-correction)
to opt into one isolated change. Never apply by reaction number alone.

Run `python -m pytest scripts/tests/catalog_corrections_test.py` for offline
checks. Set `PARTICULA_MCM_331_DIRECTORY` to the directory containing the
three original York files to repeat the checks on both a local import and
the named source recipe using the cached bytes.

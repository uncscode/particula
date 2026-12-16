# Study tables and reproduction environments

See the [standalone validation inventory](standalone-validation.md) for
script inputs, failure conditions and CI coverage.

Use Polars for new study tables and NumPy for scientific arrays. To run the
literature gallery and the table checks from the repository root, start in a
fresh Python 3.12 environment.

```sh
python -m pip install -e '.[data]' -e ./packages/particula-aiomfac pytest defusedxml
python -m pytest scripts/tests/study_tables_test.py scripts/tests/antarctic_ccn_test.py examples_tests/{bai,pallas}_number_spectrum_test.py
python -m scripts.render_literature_tocs
```

The optional property lookups in the soot, cough and pendant-drop examples
use `thermo` and `chemicals`. Install `.[extra]` in a separate environment
to exercise those lookups. Those dependencies still bring in pandas.
Use the website's pinned environment for publication graphics. Matplotlib
versions can change the SVG serialization.

## What was compared

The reference checkout was `986af22b5d`. The comparison used Python 3.12.12,
NumPy 2.3.4, SciPy 1.16.2, Matplotlib 3.10.7, pandas 2.3.3 for the reference
and Polars 2.2.0 for the migration. GPU runs used Warp 1.11.1 on an NVIDIA
GeForce RTX 5060. Each saved example manifest lists the hashes of its inputs.
The original results and sources are available in Git at the reference commit.

| Workflow | Evidence |
| --- | --- |
| DNS properties and kernels, CLOUD 1833, Mt. Soledad, both Pallas examples, Lund, Xiong coated salt, Bai and Titos | Replayed the same inputs. Compared captured plot coordinates and numerical tables where present. Published figure files were unchanged. |
| Liu terpene residues | Rebuilt the wet-spectrum bounds from the four digitized tables. The resulting CSV matched byte for byte. |
| Antarctic CCN | Verified the three station file digests. Matched 373 hours on 104 dates and the accepted set from 729 calibration scenarios. Across 6,561 model rows, the largest difference against the rounded archive was below 0.00000005. |
| Shear drop spectrum | Reran the seven CUDA ensembles with their original seeds. The largest saved numerical difference was below 2 × 10⁻¹⁷. |
| Sea2Cloud | Rebuilt the raw counter archive. The input audit, 11,863 plateaus, 5,934 pairs per clock, 1,176 clock scores and three event figures agreed. Reran the inverse, incoming and cruise scripts on the host. Profile differences were confined to near-zero initial counts and source terms. The largest change in the independent time-domain error was below 0.000018 cm⁻³. The original numerical checks passed. |
| Gallery and replot scripts | All 48 literature cards, eight Dunne PNGs and five Xiong PNGs matched their reference renderings. |

Run `python scripts/docs_examples.py check --changed --base upstream/main`
to check edited examples. Replay CUDA examples with an explicit refresh on
a CUDA host. The changed-example check skips CUDA execution.

## Remaining research dependencies

The migration covers the gallery, the affected website examples and the
repository scripts. Some independent analysis and plotting programs still
require pandas. Use the study's recorded environment and source revision to
reproduce those calculations. Source measurements, intermediate simulation
outputs and historical runtimes are not all present in this checkout.
Those programs have not all been replayed or migrated.

The initial 441 direct imports under `studies/` fell to 426 across 19 study
directories. To list the current files, run the following from the root.

```sh
git grep -lE '^[[:space:]]*(import pandas|from pandas)' -- 'studies/*.py'
```

Six original analysis downloads also contain pandas code. These cover Angle
glycine, Arctic soot, Baker, Titos, Walser and Williams Flats. Keep their
reproduction commands and recorded environments with the archived analyses.
For example, the Titos website example reads the retained tables with Polars,
while the archived analysis has its own dependencies.

`python scripts/check_study_dependencies.py upstream/main` checks direct
requirements, imports, dynamic lookups and table conversions. It compares
existing research dependencies against the base revision and checks Python
members of public study ZIPs. New programs must run without a pandas bridge.
When migrating another study, compare the same samples, joins, time windows,
units, fitted values and figures before replacing its recorded results.

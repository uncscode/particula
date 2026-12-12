---
description: Retrieve the 16 pinned E3SM atmosphere inputs, verify their digests offline, and inspect the native CASS forcing and prescribed-aerosol grids.
---

# Retrieve E3SM CASS forcing and prescribed aerosols

To compare aerosol providers under the same weather, keep the atmospheric forcing and physics tables fixed. Particula packages a manifest for 16 public inputs used by the Energy Exascale Earth System Model (E3SM) atmosphere tests. It records the original URL, relative path, role and SHA-256 for each file. The model source is pinned to revision `d5d5a0d7438a95c67a43e58121d4def7d328b1e4`. [E3SM atmosphere input archive](https://web.lcrc.anl.gov/public/e3sm/inputdata/atm/) · [Pinned model source](https://github.com/E3SM-Project/E3SM/tree/d5d5a0d7438a95c67a43e58121d4def7d328b1e4)

## List, download and verify the collection

Preview the collection offline before allocating space. Its files total 129,397,187 bytes (about 123.4 MiB). The public archive requires no account or token. When publishing results, cite the model revision and acknowledge the E3SM project and its sponsor. [E3SM acknowledgment guidance](https://e3sm.org/policies/acknowledge-e3sm/)

```bash
particula-data e3sm-list
```

Choose a destination for the input tree. The download preserves E3SM’s relative paths beginning with `atm/`. Run verification against the same root to detect a missing or altered file before building or launching the model. You can also point the verification command at an existing input cache while offline.

```bash
particula-data e3sm-download ./e3sm-inputdata
particula-data e3sm-verify ./e3sm-inputdata
```

If a file differs from the manifest, the command names it and stops. Move that file aside and repeat the download to restore the pinned original. A retry verifies and reuses completed files.

Once verification succeeds, [read the forcing profile and inspect the aerosol grid](#read-a-cass-profile-and-inspect-the-spa-grid) directly from the local archive. If you are configuring an E3SM run, [choose the inputs for your configuration](#choose-the-inputs-for-a-configuration) before running the optional replay comparison.

## Read a CASS profile and inspect the SPA grid

The periodic case starts 61,100 seconds after midnight on 24 July 2000. Install the optional Python package `netCDF4` to inspect the original files. The following code selects the CASS temperature at that time and at the supplied pressure level closest to 900 hPa. The forcing file reports pressure in pascals.

```python
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

root = Path("e3sm-inputdata/atm")
with Dataset(root / "cam/scam/iop/CASS_iopfile_4scam.nc") as cass:
    seconds = cass["tsec"][:]
    pressure = cass["lev"][:]
    time_index = np.flatnonzero(seconds == 61100).item()
    level_index = np.argmin(abs(pressure - 90000))
    temperature = cass["T"][time_index, level_index, 0, 0]
    print(cass["T"].dimensions, cass["T"].shape)
    print(f"{pressure[level_index] / 100:.2f} hPa, {temperature:.2f} K")
```

The selected level is 896.91 hPa, about 3.09 hPa below the requested pressure. Its temperature of 294.20 K is the archived value on that level. Estimating temperature at exactly 900 hPa would require interpolation between pressure levels. The CASS forcing file contains 505 profiles at 100-second intervals on 48 pressure levels at a single location, 36.605° N and 262.515° E.

### Estimate temperature at a station pressure

For a station reporting 900 hPa, compare its temperature with an estimate at that pressure. Use the two CASS levels bracketing the observation at the selected time. The calculation below interpolates linearly in pressure and rejects pressures outside this profile.

```python
with Dataset(root / "cam/scam/iop/CASS_iopfile_4scam.nc") as cass:
    temperature_profile = cass["T"][time_index, :, 0, 0]
order = np.argsort(pressure)
p = pressure[order]
target_pa = 90000
if not p[0] <= target_pa <= p[-1]:
    raise ValueError("Station pressure lies outside the CASS profile")
estimate = np.interp(target_pa, p, temperature_profile[order])
print(f"{estimate:.2f} K at {target_pa / 100:.0f} hPa")
```

At 61,100 s the bracketing levels are 896.91 and 907.56 hPa, with temperatures of 294.20 and 295.20 K. Linear interpolation gives 294.49 K at 900 hPa. Use the station pressure at its sampling height for this comparison. A sea-level-adjusted pressure places the observation at a different level.

### Identify the SPA aerosol axes

To see how SPA represents the aerosol field, inspect its cloud condensation nuclei (`CCN3`) and extinction arrays alongside the atmospheric initial state.

```python
init = root / "scream/init"
with Dataset(init / "spa_from_v3LRamip_CMIP6_2010_clim_ne2_c20260930.nc") as spa:
    for name in ("CCN3", "AER_EXT_SW", "AER_EXT_LW"):
        field = spa[name]
        print(name, field.dimensions, field.shape, field.units)

with Dataset(init / "screami_unit_tests_ne2np4L72_20260813.nc") as state:
    print("Initial-state levels:", len(state.dimensions["lev"]))
```

SPA provides 12 monthly fields on 218 columns and 80 hybrid model levels. `CCN3` gives nuclei per kilogram at 0.1% supersaturation. The shortwave extinction and longwave absorption fields have an additional axis for 14 and 16 spectral bands, respectively. The atmospheric initial state has 72 levels. Matching a CASS pressure level or a model layer to SPA therefore requires its pressure coordinate as well as a choice of column and month.

## Choose the inputs for a configuration

The stock doubly periodic case combines CASS weather forcing with the prescribed-aerosol climatology (SPA). The stock physics-only configuration uses SPA and its specified initial state without the CASS forcing. The run’s active process list determines whether it reads SPA. [Stock periodic configuration](https://github.com/E3SM-Project/E3SM/blob/d5d5a0d7438a95c67a43e58121d4def7d328b1e4/components/eamxx/tests/multi-process/dynamics_physics/homme_shoc_cld_spa_p3_rrtmgp_pg2_dp/input.yaml) · [Stock physics-only configuration](https://github.com/E3SM-Project/E3SM/blob/d5d5a0d7438a95c67a43e58121d4def7d328b1e4/components/eamxx/tests/multi-process/physics_only/shoc_cld_spa_p3_rrtmgp/input.yaml)

| Input group | Files | Where it is used |
| --- | ---: | --- |
| CASS forcing | 1 | The periodic cases read the site’s time-dependent meteorology. |
| SPA climatology | 1 | The stock periodic and physics-only cases read monthly aerosol fields. |
| Initial state and topography | 2 | Both atmospheric configurations start from the 72-level test state and specify the same terrain file. |
| P3 cloud microphysics tables | 5 | Both atmospheric configurations use P3. The collection includes the v4.1.1 lookup table and four double-precision rain tables. |
| RRTMGP gas coefficients, 2021 | 2 | Atmospheric cases use 112 shortwave and 128 longwave spectral quadrature points (`g112` and `g128`). |
| RRTMGP cloud optics | 2 | Both atmospheric configurations and the standalone radiation tests share the shortwave and longwave cloud tables. |
| RRTMGP standalone test inputs | 3 | The all-sky test supplies its own column profiles and uses the 2018 `g224` shortwave and `g256` longwave coefficients. |

The two gas-coefficient pairs integrate absorption over the same 14 shortwave and 16 longwave bands with different numbers of quadrature points. Use the pair named by the configuration when reproducing a radiation calculation. [Pinned radiation test](https://github.com/E3SM-Project/E3SM/blob/d5d5a0d7438a95c67a43e58121d4def7d328b1e4/components/eamxx/src/physics/rrtmgp/tests/rrtmgp_tests.cpp)

## Check SPA replay at the radiation and microphysics calls

The stock periodic case sets `do_aerosol_rad: false`. With that setting RRTMGP fills its four aerosol optics arrays with zeros. To test a provider handoff, set `do_aerosol_rad: true` in both the native SPA case and the adapter case. Keep the input files, atmospheric initial state and radiation cadence fixed. With `rad_frequency: 3`, the first four atmosphere steps include two radiation solves, on steps 1 and 4 (zero-based start-of-step indices 0 and 3). [Stock CASS settings](https://github.com/E3SM-Project/E3SM/blob/d5d5a0d7438a95c67a43e58121d4def7d328b1e4/components/eamxx/tests/multi-process/dynamics_physics/homme_shoc_cld_spa_p3_rrtmgp_pg2_dp/input.yaml#L73-L83) · [RRTMGP aerosol inputs](https://github.com/E3SM-Project/E3SM/blob/d5d5a0d7438a95c67a43e58121d4def7d328b1e4/components/eamxx/src/physics/rrtmgp/eamxx_rrtmgp_process_interface.cpp#L887-L921)

The optional CPU qualification uses a native SPA run, a second run that records the remapped SPA fields, and a third that replays those records through the Particula adapter with SPA removed. The test samples the arguments immediately before the physics calls. It compares `aero_tau_sw`, `aero_ssa_sw`, `aero_g_sw` and `aero_tau_lw` after RRTMGP reorders them to (column, level, band). Separately, it compares P3’s prescribed `nccn` in nuclei per kilogram on every step.

Start with a disposable copy of the adapter’s E3SM source and CPU build. Follow the adapter build instructions at Particula revision `35626d0f13`, which supplies the E3SM changes relative to the pinned upstream source. In that development image, mount this input-collection checkout read-only at `/src/collection`, the adapter checkout at `/src/particula`, and the verified input cache at `/work/inputdata`. Use the disposable source at `/src/e3sm` and build at `/work/build-cpu`. [Adapter build instructions](https://github.com/uncscode/particula/blob/35626d0f13dbf237d654ff739781151361e34e97/scripts/eamxx/README.md#rebuild-from-the-pinned-sources)

```bash
git -C /src/e3sm apply /src/collection/scripts/e3sm_cass_parity/consumers.patch
cmake --build /work/build-cpu --target homme_shoc_cld_spa_p3_rrtmgp_pg2_dp --parallel 6
PYTHONPATH=/src/collection python /src/collection/scripts/e3sm_cass_parity/qualify.py \
    /work/results/cass-consumer-parity
```

The runner requires a fresh results directory and verifies the 16 input digests before launching. On two CPU ranks, all four optical inputs matched the native SPA records exactly on both solves across 100 columns, 72 levels, 14 shortwave bands and 16 longwave bands. P3’s `nccn` matched exactly on all four steps. This tests the adapter’s replay of remapped SPA fields. An independently computed aerosol population would require its own reference.

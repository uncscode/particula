# Reproduce the KiD-A initialized forcing

The study uses KiD-A commit
`dcaf19a592942e7858c6f47fdba3591590e2c532`. Its original routines
produce the initialized atmosphere and independent staggered streamfunction
samples. Reproduce them from a clean checkout using Python, NumPy and
gfortran. Run these commands from Particula's root.

```sh
git clone https://github.com/Adehill/KiD-A.git /tmp/KiD-A
git -C /tmp/KiD-A checkout --detach dcaf19a592942e7858c6f47fdba3591590e2c532
python studies/kinematic-clouds/kid_reference.py /tmp/KiD-A /tmp/KiD-figures
```

The `*_profile.csv` outputs correspond to
`particula/flow/kinematic/data/` and the `*_corners.csv` outputs to
`particula/flow/kinematic/tests/data/`. Columns are defined by their headers.
GNU Fortran 16 generated the shipped values. The original
`src/test_cases_2d.f90` SHA-256 is
`3269192399c0eb499bc985ffb88305b38e070a0de8a36c184b6eacb5e9e777a5`.
Output comparisons use floating-point tolerances across compilers. The
upstream redistribution notice accompanies the initialized profiles.

| Case | Source configuration | Initialized reference |
| --- | --- | --- |
| 101 | `kida_icmw1D_bulk_template.nml` | RICO column, 120 levels, constant reference density 1 kg/m³, 600 s half-sine pulse. W3 in the template uses 3 m/s. The example selects workshop variant W2. |
| 601 | `CU_2D.nml` | Warm Hawaiian shower, 180 × 60 cells over 9 × 3 km. `set_2D_Cu_wind_field` controls the core and shear. |
| 650 | `kida_icmwSC_2d_bulk_template.nml` | 60 × 61 cells, 25 m spacing, including the extra level of the 1525 m source grid. The active periodic roll spans 0–1500 m. |
| 605 | `SQUALL_2D.nml` | 320 × 48 cells over 240 × 12 km. `set_gate_thermo_profile` initializes the thermodynamics and `set_squall` prescribes the storm-relative circulation. |

The extractor compiles the original initialization, interpolation, smoothing,
Exner pressure and wind routines in a small driver. It adds diagnostic writes
at streamfunction vertices, before face differencing. The unused cold-cloud
saturation option stops if called. The wind diagnostic subroutine has no
active modifications to wind at this revision. Comparisons cover initialized
prescribed forcing. Model feedback, nudging, microphysics and precipitation
are outside this extraction.

Reference densities follow the model's own smoothed initialization, including
the constant-density column switch. Use the same density for the wind
conversion, integrated cell mass and inlet mixing ratios. For interpolation
to a cell face on the physical boundary, extend the first or last linear
segment through the source stagger. The squall's primitive associates level
`rho(k)` with its streamfunction coordinate `zp(k)=z(k)-250 m`.

[KiD-A source](https://github.com/Adehill/KiD-A/tree/dcaf19a592942e7858c6f47fdba3591590e2c532) ·
[Workshop descriptions](https://adehill.github.io/KiD-A/)

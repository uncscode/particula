# Installation profile feasibility, 2026-12-12

The table below records a pre-cutover resolver experiment at `b00ed48d2d`.
The published 0.4.1 wheel required Warp. To validate a checkout with the new
profiles, build its candidate and run the actual installation matrix with
Python 3.12 and a recent pip.

```sh
python -m build --outdir candidates/base
python scripts/check_install_profiles.py candidates/base/*.whl --extended
```

The runner installs the exact local wheel into disposable environments,
checks its provenance, runs `pip check` and compares CPU results across
independent minimal GPU and core environments. The extended run also tests
the published 0.4.1 fallback and upgrades it in a disposable environment.
It forces reinstallation because the unreleased build can share that version.

## Decisions for the cutover

- Keep CPU core and standard available independently of Warp. Of 180 wheel-only
  resolutions, 162 succeeded. All 18 failures were Intel macOS selections
  requesting Warp. Exclude that target from advertised Warp support. An Apple
  silicon Warp wheel supports Warp CPU and does not establish CUDA availability.
- Keep external property lookup explicit. Only the selections including thermo
  resolved pandas (3.1.2). Both thermo 0.6.1 and its dependency chemicals 1.5.2
  require pandas. No successful selection pulled in ipykernel, nbclient,
  nbconvert, nbformat or JupyterLab. Contributor and legacy extras are outside
  this proposed research matrix.
- Standard includes the separate `particula-aiomfac` 0.1.5 universal wheel.
  Its metadata declares GPL-3.0-or-later and its wheel contains LICENSE and
  NOTICE. Preserve those notices and document that dependency separately from
  Particula's MIT code. The CPU wheel needs NumPy and SciPy. The backend's
  CUDA extra requires Warp >=1.11, satisfied by the 1.20.1 resolution.
- Limit wheel-only full-profile claims to tested targets. On macOS 13 arm64
  netCDF4 had no compatible wheel. macOS 14 arm64 resolved. On Intel macOS
  13 and 14 with Python 3.14, rasterio had no compatible wheel. macOS 15
  resolved both. Keep the individual provider extras available.
- Full resolved netCDF4 1.7.5.1.post1, rasterio 1.5.2 and eccodes 2.50.1.
  Linux and macOS resolved eccodeslib 2.50.0.34. Windows offered a native
  eccodes wheel. In a fresh Linux x64 Python 3.12 environment with the proposed
  full dependencies and the local wheel installed without its dependencies,
  the libraries reported netCDF 4.10.1, GDAL 3.12.2 and ecCodes 2.50.0.
  AIOMFAC imported and the doctor reported only Warp and thermo missing.
  Other targets are resolver checks. Native provider execution, credentials
  and CUDA availability require separate runtime checks.

## Dependency counts and download estimates

Cells give package count / compressed MiB excluding Particula itself (the
local wheel was 51.1 MiB). Ranges sum the smallest and largest matching wheel
per distribution where multiple files qualified. Actual download size depends
on installer tag preference and cache. The final column is the increment for
adding GPU to any preceding profile. Every successful GPU resolution added
only warp-lang and kept all other selected versions and wheel options.
A dash means no compatible wheel.

| Target | Python | Core | Standard | Full | Core + thermo | Standard + thermo | Full + thermo | Add GPU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Linux x64 | 3.12 | 4 / 49.6 | 28 / 121.8–127.0 | 48 / 219.4–224.7 | 10 / 89.4 | 32 / 161.2–166.4 | 52 / 258.8–264.1 | 1 / 143.2 |
| Linux x64 | 3.13 | 4 / 49.5 | 28 / 121.8–126.9 | 48 / 219.3–224.5 | 10 / 89.3 | 32 / 161.2–166.3 | 52 / 258.7–263.9 | 1 / 143.2 |
| Linux x64 | 3.14 | 4 / 49.5 | 28 / 122.8–127.9 | 48 / 220.2–225.4 | 10 / 89.4 | 32 / 162.3–167.3 | 52 / 259.6–264.8 | 1 / 143.2 |
| Linux arm64 | 3.12 | 4 / 47.8 | 28 / 115.9–121.2 | 48 / 211.5–216.8 | 10 / 87.2 | 32 / 154.8–160.1 | 52 / 250.4–255.7 | 1 / 141.8 |
| Linux arm64 | 3.13 | 4 / 47.8 | 28 / 115.9–121.1 | 48 / 211.4–216.6 | 10 / 87.1 | 32 / 154.7–159.9 | 52 / 250.2–255.5 | 1 / 141.8 |
| Linux arm64 | 3.14 | 4 / 47.9 | 28 / 116.0–121.2 | 48 / 211.4–216.7 | 10 / 87.3 | 32 / 154.9–160.1 | 52 / 250.4–255.6 | 1 / 141.8 |
| macOS arm64 | 3.12 | 4 / 25.0–37.9 | 28 / 86.8–102.1 | 45 / 135.2–150.4 | 10 / 64.0–76.9 | 32 / 125.4–140.7 | 49 / 173.8–189.0 | 1 / 27.4 |
| macOS arm64 | 3.13 | 4 / 25.0–37.8 | 28 / 86.8–102.0 | 45 / 135.2–150.4 | 10 / 64.0–76.9 | 32 / 125.4–140.7 | 49 / 173.8–189.0 | 1 / 27.4 |
| macOS arm64 | 3.14 | 4 / 25.0–37.9 | 28 / 86.8–102.1 | 45 / 135.2–150.5 | 10 / 64.1–77.0 | 32 / 125.5–140.8 | 49 / 173.9–189.2 | 1 / 27.4 |
| macOS x64 | 3.12 | 4 / 28.7–44.0 | 28 / 96.4–114.0 | 45 / 146.8–164.5 | 10 / 68.2–83.4 | 32 / 135.4–153.0 | 49 / 185.8–203.5 | — |
| macOS x64 | 3.13 | 4 / 28.7–43.9 | 28 / 96.4–114.0 | 45 / 146.9–164.5 | 10 / 68.2–83.4 | 32 / 135.4–153.0 | 49 / 185.9–203.5 | — |
| macOS x64 | 3.14 | 4 / 28.7–43.9 | 28 / 96.4–114.0 | 45 / 146.9–164.6 | 10 / 68.2–83.4 | 32 / 135.5–153.1 | 49 / 186.0–203.6 | — |
| Windows x64 | 3.12 | 4 / 47.1 | 29 / 116.7–118.3 | 45 / 168.6–177.3 | 10 / 85.7 | 33 / 154.8–156.4 | 49 / 206.7–215.4 | 1 / 129.5 |
| Windows x64 | 3.13 | 4 / 47.1 | 29 / 116.6–118.2 | 45 / 168.5–177.3 | 10 / 85.6 | 33 / 154.7–156.3 | 49 / 206.7–215.4 | 1 / 129.5 |
| Windows x64 | 3.14 | 4 / 47.9 | 29 / 117.6–119.2 | 45 / 171.2–179.9 | 10 / 86.6 | 33 / 155.9–157.5 | 49 / 209.4–218.2 | 1 / 129.5 |

## Reproduce against the preparation checkout

Use uv 0.13.12 against PyPI with a temporary requirements file. Start with
`project.dependencies` from `pyproject.toml` minus `warp-lang`. Append the
contents of the `data` and `aiomfac` extras plus `tqdm` for standard. For
full, append `earthcare`, `ebas`, `hrrr`, `terrain` and `auth` requirements to standard.
Repeat each with and without `thermo`, then repeat those six inputs with
`warp-lang>=1.11`. Use one requirement per line.

```sh
MACOSX_DEPLOYMENT_TARGET=15.0 uv pip compile - --format pylock.toml \
  --only-binary :all: --python-platform x86_64-manylinux_2_35 \
  --python-version 3.12 < requirements.in > pylock.toml
```

Repeat for 3.13 and 3.14 and for `aarch64-manylinux_2_35`,
`aarch64-apple-darwin`, `x86_64-apple-darwin` and `x86_64-pc-windows-msvc`.
Count `packages` entries and use each entry's `wheels[].size` in bytes.
Repeat the macOS checks with deployment targets 13.0 and 14.0 to check
older systems. Index contents can change between runs.

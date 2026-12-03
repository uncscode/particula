# Local EAMxx–Particula development

The optional EAMxx process `external_aerosol` can replace `spa` in the standalone CPU fixtures. The provider supplies the five existing CCN and optical fields. The host owns the clock, transported gases, and application of optional water and heat transfers before P3. The current companion revision is `046d4fcf5d` on the local E3SM branch. The [source patch](e3sm.patch) is relative to upstream merge base `d5d5a0d743`. It also applies cleanly to upstream master `fb1596f32c`. The coupled executable was built at the companion revision.

The original [water and chemistry qualification](wet-validation.md) used the Particula-specific companion revision `7fa29a6181`. The [provider comparison](report/provider-results.json) tests the general process against that archived wet run and against a second, standalone provider. The Particula worktree is on `codex/eamxx-particula-coupling`.

The [transport communication study](transport-accuracy.md) compares winds, integrated transfers, three native carrier fields and weighted markers. It includes a live nested-grid uptake and write-back test.

The [particle–vapor split validation](split-validation.md) follows individual weighted particles in three-dimensional EAMxx flow, transports vapor natively and returns CCN and band optics.

The [vertical turbulence validation](vertical-dispersion.md) tests the optional SHOC-driven aerosol walk against analytic columns and a live native tracer.

The [illustrated coupling report](report/summary.html) and [printable PDF](report/particula-scream.pdf) describe the EAMxx changes, the two-gas reaction, and the particle water and heat transfers measured before P3. Rebuild the chemistry and water figures from the compact figure values with `python scripts/eamxx/report/interface_figures.py`. To extract the chemistry series and pulse map again, pass `--case-root "$HOME/Code/eamxx-local/results/cass-wet-release"` or the directory from a fresh wet qualification run.

## Run another aerosol provider

Choose a Python module with `py_module_name` and place it on `py_module_path`. Its `create_provider(context, options)` factory runs once per process and MPI rank. The context includes local column IDs and coordinates, the Fortran MPI communicator handle, rank, and host thermodynamic constants. The flat `provider_options` sublist accepts string, boolean, integer and double values. The provider implements `step(timestamp, dt, fields)` and writes the five CCN/optics arrays in place. Opt into `restore_state` for a stateful provider and implement `restore(timestamp)`. The case must pair its saved provider state with that host restart.

The repeat of the dry CPU and CUDA fixtures reproduced the complete archived [control metrics](local-results.json), including 63 atmosphere variables in the CPU replay.

The [prescribed provider](prescribed_aerosol.py) requires only the five output fields. The [Particula adapter](../../particula/coupling/eamxx_provider.py) additionally requests flow, thermodynamics, the read-only tracer catalog and selected mass or number tracers and diagnostics through the case configuration. Tracer lists must be registered before transport starts. Host water/heat exchange uses per-cell kg and J for the completed interval. With this option the host provides read-only vapor and temperature to the CPU provider and expects two returned arrays. The local planar fixture specifies the cell area in square metres.

Existing run commands below generate the new process configuration. For hand-written cases, replace the former `particula` process block with `external_aerosol`, set the provider module and declare its field requirements. The runner generates a complete example in each case's `input.yaml`. Particula checkpoint arrays and diagnostic field names retain their original meanings. Host process tendency names now begin with `external_aerosol_`.

To repeat the provider comparison, choose a fresh results path. The last command compares all wet checkpoints and the full native history with the original local reference.

```bash
scripts/eamxx/container.sh cpu bash /src/particula/scripts/eamxx/qualify-wet.sh /work/results/provider-repeat
scripts/eamxx/container.sh cpu python /src/particula/scripts/eamxx/run_case.py dp prescribed-aerosol /work/results/provider-repeat/fixed --exchange /work/results/provider-repeat/state-fixed --steps 6 --grid-mean-cloud
scripts/eamxx/container.sh cpu env PYTHONPATH=/src/particula python /src/particula/scripts/eamxx/verify_providers.py /work/results/provider-repeat /work/results/cass-wet-release > scripts/eamxx/report/provider-results.json
python scripts/eamxx/report/plot_providers.py
```

## Resume on this workstation

Run commands from the Particula worktree. The existing checkouts, Docker images, compiled executables and input data are ready to use. The initial runs used Ubuntu 24.04 containers, Python 3.12, Open MPI and a GeForce RTX 5060. Results and checkpoints stay under `$HOME/Code/eamxx-local/results`. Each invocation takes a fresh output directory.

```bash
scripts/eamxx/container.sh cpu python /src/particula/scripts/eamxx/run_case.py \
  dp plane /work/results/my-plane --exchange /work/results/my-plane-state \
  --steps 7 --pulse --checkpoint-every 2
```

This runs a 50 km × 50 km CASS-forced plane with 10 × 10 host columns and 72 levels, on two MPI ranks. Particula owns a 20 × 20 grid offset by half a fine cell in both directions. It advances particle number, one dry material and one non-water vapor. The chemistry control transfers the fraction `1 − exp(−rate × dt)` of the vapor to occupied particles per step. The default rate is 0.0002 s⁻¹. The seed has dry radius 100 nm, material density 1,500 kg/m³, κ = 0.3 and complex refractive index 1.5 + 0.02i. The experiment fixes the cosine of the solar zenith angle at 0.65. The DP geometry stores metre coordinates in fields named latitude and longitude.

| Exchange mode | State and execution |
| --- | --- |
| `stock` | Use SPA directly. |
| `record`, `replay` | Record the five fields after each SPA call. Replace SPA and read the same timestep, column IDs and rank-local recording on replay. |
| `active` | HOMME transports three moist-air ratios. SHOC mixes them by default. Particula applies uptake and computes dry-air CCN and layer optics using host memory. |
| `device` | Same aligned-grid model with borrowed Kokkos CUDA views. Warp reads the physical shape and byte strides, stages float64 outputs, checks an error flag, writes the fields, and synchronizes before EAMxx advances. CPU preparation builds the optical tables once per rank. |
| `split` | Particula advances pressure-coordinate particle trajectories. EAMxx transports vapor. Local uptake updates both phases and publishes size-dependent feedback. Available on the periodic CPU fixture. |
| `plane` | Keep independent fine-grid inventories between calls. Reconstruct air transfers from host winds and pressure thickness. Native tracers travel alongside as a reference. The small-domain prototype gathers the plane across the atmosphere communicator and performs this reconstruction on CPU, including when EAMxx runs on CUDA. |

The fine model distributes horizontal face transfers from midlevel winds and mean layer mass. A periodic pressure correction reconciles column convergence with the host pressure change. Vertical transfers follow discrete layer continuity. The signed lower-boundary residual carries the local bottom-cell composition and is included in the budget. This is an independent discretization of resolved transport. The reference can additionally select HOMME-only advection with `--dynamics-only`. Fine-grid SHOC turbulent diffusion, deposition and cloud scavenging remain future work.

For the pulse, one timestamped source increases the three local carrier inventories around 45 km east, 25 km north and 850 hPa. Both meshes start from this pulse. Particula publishes CCN per kg dry air at 0.1% supersaturation, plus SW optical depth, single-scattering albedo, asymmetry and LW absorption depth. Fine-to-host projection accumulates extensive CCN, extinction, scattering and its first moment before normalization. The dry Mie tables use eight Planck-weighted quadrature points per RRTMGP band and 257 dry radii from 20 nm to 2 µm. This material and spectral weighting define the controlled test. Atmospheric production would require realistic composition, humidity-dependent optics, and optical convergence tests.

## Rebuild from the pinned sources

On this workstation the E3SM checkout already contains the patch. For a fresh machine, use a new checkout directory. The commands initialize only the submodules used by this standalone build.

```bash
particula_tree=$PWD
export EAMXX_SOURCE="$HOME/Code/E3SM"
export EAMXX_WORK="$HOME/Code/eamxx-local"
mkdir -p "$EAMXX_SOURCE" "$EAMXX_WORK/results"
git -C "$EAMXX_SOURCE" init
git -C "$EAMXX_SOURCE" remote add origin https://github.com/E3SM-Project/E3SM.git
git -C "$EAMXX_SOURCE" fetch --depth=1 origin d5d5a0d7438a95c67a43e58121d4def7d328b1e4
git -C "$EAMXX_SOURCE" switch -c codex/particula-coupling FETCH_HEAD
git_https=(-c url.https://github.com/.insteadOf=git@github.com:)
git "${git_https[@]}" -C "$EAMXX_SOURCE" submodule update --init --depth 1 \
  cime components/eam/src/physics/cosp2/external components/eam/src/physics/rrtmgp/external \
  externals/ekat externals/mam4xx externals/scorpio
git "${git_https[@]}" -C "$EAMXX_SOURCE/cime" submodule update --init --depth 1 CIME/non_py/cprnc
git "${git_https[@]}" -C "$EAMXX_SOURCE/externals/ekat" submodule update --init --depth 1 extern/kokkos
git -C "$EAMXX_SOURCE" apply --check "$particula_tree/scripts/eamxx/e3sm.patch"
git -C "$EAMXX_SOURCE" apply "$particula_tree/scripts/eamxx/e3sm.patch"
scripts/eamxx/fetch-inputs.sh "$EAMXX_WORK/inputdata" > "$EAMXX_WORK/results/inputs.sha256"
docker build -t particula-eamxx:cpu -f scripts/eamxx/Dockerfile scripts/eamxx
scripts/eamxx/container.sh cpu bash /src/particula/scripts/eamxx/build.sh cpu
```

For the RTX 5060, compile Kokkos for Blackwell SM 120. The normal Docker launcher uses `--gpus all`. This workstation's Docker daemon also supports explicit compute-device and read-only driver-library bindings, selected below. CUDA MPI communication is host staged.

```bash
docker build --build-arg BASE=nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66 \
  -t particula-eamxx:cuda -f scripts/eamxx/Dockerfile scripts/eamxx
export EAMXX_GPU_DEVICES=explicit
scripts/eamxx/container.sh cuda bash /src/particula/scripts/eamxx/build.sh cuda
```

## Repeat the qualification

```bash
scripts/eamxx/container.sh cpu bash /src/particula/scripts/eamxx/qualify-cpu.sh /work/results/cpu-new
EAMXX_GPU_DEVICES=explicit scripts/eamxx/container.sh cuda bash /src/particula/scripts/eamxx/qualify-cuda.sh /work/results/cuda-new
scripts/eamxx/container.sh cpu env PYTHONPATH=/src/particula python /src/particula/scripts/eamxx/measure.py \
  /work/results/cpu-new --gpu /work/results/cuda-new
```

The saved workstation results use the directories `qualification` and `qualification-cuda`. The stock atmosphere fixtures passed on CPU and CUDA with two MPI ranks. Active CUDA comparisons use one rank on the single GPU. Histories use the fixtures’ default output precision. The Particula mesh checkpoints and callback traces retain float64. The restart control resumes after step two on a skipped radiation update, restores the host radiation history and reads the Particula checkpoint at the same timestamp. The column replay control covers all twelve inner calls. A second restart takes the two-rank state at step 14, rebinds the same global fields on one rank, and advances through the periodic crossing. Its final maximum number difference divided by the two-rank peak was 0.259%. The same-rank restart agreed to float64 rounding in the fine inventories.

At the seventh step, the seeded run reduced domain-mean downward surface shortwave flux by 4.79 W/m² relative to the empty-aerosol run. The independently reconstructed layer heating from stored flux convergence agreed with EAMxx to 9.75 × 10⁻⁷ Pa K/s on the three radiation solves.

The 31-step pulse crosses the periodic seam. The offline replay uses the saved air masses and winds. The GPU matrix includes repeated runs and a grid-mean-cloud control for sensitivity to radiation sampling. A separate regression test uses padded and offset CUDA fields and verifies untouched sentinel values. The complete numerical comparisons and the scientific interpretation are available in the [result file](local-results.json) and [validation record](../../docs/studies/validation/prescribed-flow/index.md#two-way-eamxx-aerosol-coupling).

## Repeat the SPA and Particula comparison

The [report comparison](report/summary.html#spa-comparison) uses a stock-SPA run and the active particle split from the five-capability experiment. Both use 61 exchanges, 2 CPU ranks, the CASS forcing and grid-mean cloud optics. The comparison checks grid coordinates, timestamps and the initial atmospheric state. The aerosol initializations differ. The archived paired histories on this machine are in `/home/kyle/Code/eamxx-local/results/cass-five-capabilities/{spa,active}`.

To rerun from scratch, use the existing CPU fixture and a new results directory. The first command creates the active reference and its qualification controls. With an existing active reference, start at the stock run in a directory where `spa` is still available as a new case name.

```bash
case_dir=/work/results/cass-spa-comparison-new
scripts/eamxx/container.sh cpu bash /src/particula/scripts/eamxx/qualify-capabilities.sh "$case_dir"
scripts/eamxx/container.sh cpu python /src/particula/scripts/eamxx/run_case.py \
  dp stock "$case_dir/spa" --exchange "$case_dir/state-spa" --steps 61 --grid-mean-cloud
scripts/eamxx/container.sh cpu env PYTHONPATH=/src/particula python \
  /src/particula/scripts/eamxx/report/measure_spa.py "$case_dir" \
  /work/inputdata/atm/scream/init/rrtmgp-data-sw-g112-210809.nc > scripts/eamxx/report/spa-comparison.json
python scripts/eamxx/report/plot_spa.py
```

To redraw just the two figures, use the last command with the [saved values](report/spa-comparison.json).

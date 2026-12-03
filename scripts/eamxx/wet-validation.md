# Local CPU qualification for chemistry, aerosol liquid and wet optics

The original coupled qualification used the Particula-specific host process. The [external aerosol repeat](report/summary.html#providers) compares the new adapter and an independent prescribed provider on EAMxx revision `046d4fcf5d`.

On 3 December 2026 the generalized executable reproduced all 2,257 checkpoint arrays and all 104 native wet-history variables. The repeated chemistry, water, radiation, 47-step wet restart, two-step prescribed restart and frozen-layout checks returned the same numerical metrics as the original suite. The prescribed aerosol control retained all ten native tracers and reproduced its five specified outputs across every cell and band for six steps. [Provider results and executable checksum](report/provider-results.json)

The two-gas mechanism is a controlled mass-transfer experiment. EAMxx transports the precursor A and condensable vapor B as kg/kg moist air. Particula carries dry seed plus condensed B, liquid water in kg per physical particle, represented number, and position. IDs are persistent for the lifetime of the release. The new callback is opt-in through the case runner's `--exchange-physics chemistry|water|wet-optics`. Plain `split` reproduces the earlier dry endpoint control.

## Exchange and physical assumptions

- At registration, the process requests the active EAMxx tracer group as input and declares the mechanism's writable gases. The local catalog contains a read-only, strided array, native units, grid and field timestamp for each name. The Particula adapter supplies the mass basis for the known CASS fields. Mass and number ratios use moist air. P3's `bm` is rime volume per air mass in its science code, although the process declares its units as `1/kg`. The fixture inspects that field without converting it. Unrecognized tracer conventions stay unresolved. The prototype mechanism requires `particula_precursor` and `particula_vapor` as kg/kg. The CPU fixture has 12 active transported members and its compiled capacity is 13.
- Start with uniform gas A, zero B, and the same localized dry seed distribution as the historical control. Equal molecular masses allow A to convert to B one for one. At each substep solve the two sequential first-order reactions analytically with residence-weighted surface area frozen. The area per unit air mass sets B's rate. Partition the donor's finite B loss among the visiting particles by represented surface area times seconds. The host transports both returned concentrations on the following step.
- Midpoint advection and the SHOC pressure walk advance over one physical interval. Intersect their combined piecewise-linear path with periodic horizontal faces and linearly moving pressure interfaces. Shorter steps resolve more of the Brownian path. At the end of each visit, the accepted water belongs to that specific particle. Every subsequent boundary crossing debits and credits the carried kg before the next donor transaction. Each donor substep uses the incoming atmospheric frame with accumulated local vapor and temperature changes. Operators are split from the host transport.
- For subsaturated liquid growth, integrate the continuum heat- and vapor-diffusion equation implicitly in squared wet radius, using κ = 0.3, the Particula parcel's liquid saturation curve, and composition-dependent wet size. Competing demands are limited by the available vapor including same-donor evaporation. This prototype groups simultaneous requests by visit order within a substep. The atmospheric liquid saturation approximation can differ from the scheme used inside P3. At saturation or above, retain previously acquired water, record the exposure, and leave activation with the host. [κ-Köhler model](https://doi.org/10.5194/acp-7-1961-2007)
- EAMxx applies signed water and heat to the same layer before P3. For donor uptake Δm and host layer mass M = area × pressure thickness / g, Δqv = −Δm/M and ΔT = Lᵥ Δm/(cₚ M). For this 5 km square fixture cell the adapter checks the configured physical area against the coordinate-derived area. SCREAM supplies Lᵥ = 2,501,000 J/kg and cₚ = 1,004.64 J/(kg K). Liquid carried by particles has the same fusion-reference enthalpy as suspended liquid in SCREAM's water/energy check. The prescribed test includes that term and particle transport across the column boundary. The opt-in diagnostic `particula_water` reports liquid kg/kg moist air. Host conservation code and fixer thresholds are unchanged. A production global fixer would need to include the new reservoir and its flux.
- Wet optics uses wet sphere radius and Lorentz–Lorenz mixing by water and dry-material volume. The Particula Mie solver integrates eight Planck-weighted nodes in each of the 14 SW and 16 LW RRTMGP bands. The table uses 257 radii from 20 nm to 2 µm and 21 water fractions. Interpolate extensive cross sections and the first scattering moment before calculating albedo and asymmetry. Keep dry size and composition for the CCN eligibility test. The dry fixture material has constant index 1.5 + 0.02i.

## Results on this machine

The main suite used Particula `db0cd3eb76` and E3SM `7fa29a6181`. Particula `9944e6d2ac` also reserves a floating-point rounding margin when large weighted demands exhaust a donor. Repeating the full wet case with that guard reproduced every saved array at all 61 exchanges. The host changes above the original split touch two C++ files, with 80 inserted and four removed lines. One line corrects the dependency graph's indexing for a required tracer group. The additional repeated runs and saved-state replays use the CPU backend.

| Check | Observation |
| --- | --- |
| Chemistry and transport | The read-only catalog matched the host dependency graph. With feedback off, the ten unselected tracer histories matched the zero-rate case exactly. One host step after a local conversion of A into B, 48.98% of the B pulse was in other columns. |
| Water and energy seen by P3 | At 8 kg condensed, represented heating was 20.008 MJ. The same water moved one column east before evaporating. Native tendencies reconstructed both changed P3 inputs. The largest energy residual from differencing the stored host fields was 0.127 J, within the local floating-point resolution of temperature and vapor. |
| Particle and donor inventories | After 100 minutes, 1,408 weighted particles carried 95.02 kg of liquid. Maximum absolute cell water residual including transport was 3.78 × 10⁻¹⁵ kg. Maximum absolute domain residual per exchange was 1.43 × 10⁻¹⁴ kg. |
| Radiation | Using identical final particles, wet optics raised 441.5–625 nm optical depth from 0.00023244 to 0.00039123. Online, mean downward surface shortwave was 0.0153 W/m² lower with wet optics. This is a dilute, locally initialized plume. |
| Restart and layout | All 47 post-restart wet callbacks and the checked atmosphere fields matched exactly. On the frozen one- and three-rank replays, all particle positions matched exactly and maximum donor-water discrepancy was 1.67 × 10⁻¹⁶ kg. |
| Turbulent residence | On common paths, reducing the trajectory representation from 5 s to 1.25 s reduced per-particle RMS occupation-time error from 1.99 s to 0.70 s against a 0.3125 s reference. Mean reference residence was 13.25 ± 0.20 s (one standard error), compared with the analytic 13.14 s. |

[Figure, comparison and scope](report/summary.html#wet-exchange) · [Coupled values](report/wet-results.json) · [Turbulent occupation times](wet-residence.json)

## Reproduction

From this worktree with the local CPU development image, E3SM checkout at `7fa29a6181`, archived inputs and compiled fixture described in the [main runbook](README.md), use a fresh results directory.

```bash
scripts/eamxx/container.sh cpu bash /src/particula/scripts/eamxx/qualify-wet.sh /work/results/cass-wet-repeat
PYTHONPATH=. python scripts/eamxx/wet_residence.py
PYTHONPATH=. EAMXX_COEFFICIENTS="$HOME/Code/eamxx-local/inputdata/atm/scream/init" \
  python -m pytest -q --no-cov -Werror particula/coupling/tests/eamxx_donors_test.py scripts/eamxx/wet_optics_test.py
```

The complete suite runs 61 callbacks for SPA, dry endpoint split, water exchange with dry optics, and water exchange with wet optics. All use the same CASS fixture, two ranks and 100 s host steps. The three particle cases use the same stratified release and SHOC seed. Only the last two isolate the optical feedback online. Compare wet and dry optics on identical saved particles to remove atmospheric response from the comparison. The six-step chemistry controls disable radiation/CCN feedback. The five-step prescribed route records EAMxx tendencies for Particula and P3 in double precision. Reconstruct P3 entry from its post-microphysics state and tendency, accounting for its native vapor floor of 10⁻¹³ kg/kg. Pulse B into one cell once to verify horizontal transport by the next exchange. Test the prescribed crossing on restart, all remaining 47 wet exchanges on the same rank layout, and five exchanges of frozen forcing on one and three ranks. Frozen replay reconstructs intensive inputs from saved extensive arrays, allowing floating-point roundoff.

The standalone tests compare the two-gas solution with a matrix exponential, layer residence with exact crossing times at three resolutions, stiff humidity transitions with a refined independent ODE solution, and humid/dry equilibrium holds with independent κ-Köhler roots. A fixed-diffusivity experiment uses 4,096 common-noise particle paths and a Gaussian occupation-time reference. [Residence convergence values](wet-residence.json)

### Liquid-water optical measurements

The bundled three-column file contains wavelength (µm), refractive index n and extinction coefficient k for liquid water at 298 K, used at all fixture temperatures. The measurements are distributed under CC0 in the refractiveindex.info database. [Segelstein thesis](https://hdl.handle.net/10355/11599) · [Database record](https://refractiveindex.info/?shelf=main&book=H2O&page=Segelstein)

```bash
curl -fLsS https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/e6d15e364f70de1cad8a96a20f75689f2fba8b21/database/data/main/H2O/nk/Segelstein.yml -o /tmp/Segelstein.yml
sha256sum /tmp/Segelstein.yml
awk '/^        [0-9]/{print $1,$2,$3}' /tmp/Segelstein.yml > /tmp/segelstein-nk.txt
cmp /tmp/segelstein-nk.txt particula/coupling/data/segelstein-nk.txt
```

Raw SHA-256 is `27005e9b485366a02dde84e467a972595e0a4a98db36951ddcfeaf38dd9011b2`. Extracted SHA-256 is `3ed2deb01d4e09dfd939bb4be7a09374daf3c778ca83f180d93daf931450ca78`.

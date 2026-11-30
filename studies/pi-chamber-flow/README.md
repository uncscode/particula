# Fitting Π Chamber droplet spectra and lidar with a prescribed flow

In the clean background cloud, the counter measured a droplet peak at 13.9 µm and 140 cloud droplets/cm³. A two-layer model that grew droplets from dry seeds gave 19.5 µm and 26 cm⁻³. A prescribed-flow model with a fitted wet supply gave 11.5 µm and 129 cm⁻³. Across all four clouds, the respective errors were 68.2% and 12.4% in reserved size bins and 28.2% and 20.3% at reserved lidar heights. The inlet-only field with turbulent diffusion gave the lowest calibration error. Paired rolls with a central updraft better described the reserved lidar heights. The actual circulation remains unresolved. [Experiment](https://doi.org/10.1029/2026GL123212) · [Literature analysis](https://uncscode.github.io/particula/studies/literature/pi-chamber-lidar/)

![Observed and modeled wet spectra and lidar profiles in all four steady clouds. The prescribed-flow model places the clean peak nearer the measured diameter than the two-layer seed-growth model. The prescribed-flow model underestimates the polluted background return through much of the lower chamber.](../../docs/images/pi-chamber-lidar/kinematic-spectra-lidar.png)

## What each instrument gains

We compare both models on the same 112 reconstructed wet-diameter bins per cloud and 251 lidar markers across the four clouds, digitized from Figures 1 and 2. The **two-layer seed-growth model** grows dry salt seeds from a finite vapor supply. Four patches in each layer exchange particles and vapor. The plotted case localizes both vapor and dry-air inputs and gives the best joint spectrum and lidar score among the stationary cases in a 1,280-case screen (scramble 0, draw 126). The **prescribed-flow model** transports wet particles with a two-dimensional velocity field, turbulent diffusion and size-dependent settling. Its wet supply is fitted separately for each cloud. The error difference reflects both choices of transport and supply. [Two-layer spectra (source ZIP)](../../website/public/study-data/pi-chamber-lidar/source-data.zip) · [Spectrum comparison and lidar comparison (figure ZIP)](../../website/public/study-data/pi-chamber-lidar/figure-data.zip)

| Cloud state | Measured / prescribed-flow cloud peak (µm) | Spectrum error, two-layer / prescribed flow | Lidar error, two-layer / prescribed flow |
| --- | ---: | ---: | ---: |
| Clean background | 13.9 / 11.5 | 88% / 19% | 37% / 12% |
| Clean entrained | 9.2 / 9.2 | 64% / 11% | 28% / 21% |
| Polluted background | 4.8 / 5.0 | 57% / 9% | 14% / 24% |
| Polluted entrained | 4.0 / 4.3 | 59% / 9% | 29% / 22% |

The spectrum error sums absolute count differences over the reserved diameter bins and divides by their measured count. Lidar error is the root-mean-square residual at reserved heights divided by their measured mean. The overall percentages take the root mean square of the four state errors, giving each cloud equal weight. The cloud peak is the maximum of dN/dlog₁₀D above 2 µm. The comparison files identify two-layer seed growth as `earlier` and prescribed flow with fitted wet supply as `predicted`. [Per-state values (figure ZIP)](../../website/public/study-data/pi-chamber-lidar/figure-data.zip)

With two lognormal wet modes fitted to spectra and lidar alone, the prescribed-flow model matched the polluted background peak but gave 465 mg/m³ against 307 mg/m³ measured. Adding the reported liquid water to the calibration and allowing the cloud mode’s upper tail to narrow lowered that prediction to 331 mg/m³. In clean background, clean entrained and polluted entrained air the water-constrained fit gave 126, 85 and 218 mg/m³, compared with 137, 85 and 207 mg/m³ from Figure 1. Across the four states, adding that water constraint and tail flexibility at the selected flow setting lowered relative RMS water error from 31.5% to 6.2%. A matched fit with the same adjustable tail and the four water constraints omitted gave 26.2% error, including 449 mg/m³ in polluted background air. The water readings and the size spectra come from the same counter. The moment computed from digitized bin centers differs slightly from the reported water. [Water fit comparison (figure ZIP)](../../website/public/study-data/pi-chamber-lidar/figure-data.zip) · [Reported water (source ZIP)](../../website/public/study-data/pi-chamber-lidar/source-data.zip)

## Which sizes carry the optical change?

In the reconstructed polluted spectra, dry injection increased droplets between 2 and 8.056 µm by 202 cm⁻³ and decreased those above that bin edge by 130 cm⁻³. The prescribed-flow fit with the counter on the beam axis gives +209 and −104 cm⁻³. Under 515 nm Mie optics the larger drops account for the net decline in local backscatter, from 5.96 to 4.70 × 10⁻³ m⁻¹ sr⁻¹ across the full visible spectrum. At 27 common heights between 0.30 and 0.70 m, the measured beam return fell 23%, while the fitted column gave an 11% decrease. The fitted local spectrum therefore describes more of the polluted response than the modeled vertical field. [Size contributions and paired beam returns (figure ZIP)](../../website/public/study-data/pi-chamber-lidar/figure-data.zip)

Applying the effective-radius approximation from Supporting Text S1 to the reconstructed polluted background spectrum gives 0.220 m⁻¹ extinction, close to the plotted WELAS reference. At the same assumed efficiency of two, summing the individual bin areas gives 0.106 m⁻¹. Size-resolved Mie efficiencies give 0.115 m⁻¹. The horizontal probe separation further limits transfer to the beam. [Extinction references (figure ZIP)](../../website/public/study-data/pi-chamber-lidar/figure-data.zip) · [Source figure and retrieval](measurement-locations.md)

## What the flow comparison resolves

The clean and polluted upper lidar profiles crossed half their respective peak returns 3.5 and 4.2 cm lower under dry injection. A separate paired-gate calculation used each measured background as input and compared 270 flow and mixing settings, a uniform multiplier, and a translated background profile. A shared 4 cm translation was the best whole-profile translation in the tested 1 cm increments. This result suggested a useful length scale for comparing forward calculations of the cloud top. The joint fits below calculate absolute returns from modeled droplets with a single detector gain across all four conditions. [Interface heights (figure ZIP)](../../website/public/study-data/pi-chamber-lidar/figure-data.zip)

![Four prescribed steady air velocity fields on a common speed scale. The central beam and one assumed counter offset are shown in each model chamber section.](../../docs/images/pi-chamber-lidar/kinematic-flows.png)

We tested inlet-driven flow alone, one chamber-spanning roll, and paired rolls with a central updraft or downdraft. We screened 180 combinations of transport and visible-droplet source and loss settings on the calibration data. Six finalists entered the water-constrained fits, including the configurations favored by spectrum or lidar alone in the preceding screen. The inlet-only field ranked first by the combined calibration score. Its 20 L/min inflow descends at the center of the 2 m × 1 m section, turns outward and exits at the roof edges. Its fitted eddy diffusivity was 5 × 10⁻⁴ m²/s and its throughflow length parameter was 0.35 m. In background conditions it retains eddy mixing and sedimentation with zero imposed mean wind.

The competing two-roll configuration with a 0.05 m/s central updraft gave the lowest combined error on the reserved bins and heights. Its size and lidar errors were 13.1% and 17.7%, compared with 12.4% and 20.3% for the calibration winner. The two configurations also differ in where wet droplets form and deactivate. Separate chamber experiments found a single large-scale roll, which remains a physically motivated comparison. An off-axis measurement of air velocity or tracer arrival under the lidar experiment’s forcing could distinguish these fields. [Flow checks (figure ZIP)](../../website/public/study-data/pi-chamber-lidar/figure-data.zip) · [Independent chamber circulation measurements](https://amt.copernicus.org/articles/14/5473/2021/) · [2023 entrainment experiments](https://pmc.ncbi.nlm.nih.gov/articles/PMC10589611/)

## Why the wet source matters

Holding the fitted background wet source fixed and turning on the inlet reduced the predicted polluted cloud count from 1,582 to 1,315 cm⁻³. The measured count rose from 1,562 to 1,634 cm⁻³. Fitting the entrained wet population gave 1,687 cm⁻³. The fixed-source calculation actually gave a smaller polluted-entrained lidar error, 19% versus 22%, while its size error rose from 9% to 30%. The particle counter rules out an interpretation that would look plausible along the beam alone. [Counter and lidar controls (figure ZIP)](../../website/public/study-data/pi-chamber-lidar/figure-data.zip)

The fitted gross appearance rate of visible droplets was 8.6–10.9 cm⁻³ s⁻¹ in clean air and 120–170 cm⁻³ s⁻¹ in polluted air. These rates exceed the fresh seed feeds of 0.265 and 2.12 cm⁻³ s⁻¹. Their interpretation requires repeated activation or an equivalent supply from an unresolved wet population. At the selected setting, modeled irreversible visible losses through the floor and outlet used at most 87.4% of the gross seed feed on the reporting grid. This is a necessary bound on the proposed source. The calculation leaves the invisible salt reservoir, vapor budget and associated reactivation rates undetermined. A prognostic seed and vapor calculation would need to reproduce the population changes at the same feed.

## Model and scoring

- **Geometry.** Native Particula face transfers integrate the chamber streamfunction on an equal-volume rectangular section of thickness π/2 m, representing a 1 m high cylinder of radius 1 m. For horizontal coordinate x ∈ [−1,1] and height z ∈ [0,1] m, the roll is ψ = U sin[k(x+1)] sin(πz)/k, with k = mπ/2 and m = 1 or 2. The throughflow term uses a 0.16 m central inflow slit and two assumed 0.20 m peripheral exhaust slits. It varies vertically as z exp[(z−1)/L] in the normalized height coordinate. The net top flux is zero and each inlet/outlet pair balances the supplied volume. The slit spreads the flux across the section thickness. Local nozzle speed, cylinder geometry, the 2 cm **optical** aperture and coherent turbulent fluctuations are unresolved. The 2 L/min seed carrier sets the seed budget. Its local jet and the counter draw are omitted.
- **Wet transport.** For each wet diameter D, a steady conservative finite-volume balance includes air advection, constant eddy diffusivity, Particula gravitational settling and a positive source with shape proportional to exp[g(z−0.5)]. Wet populations relax on a prescribed renewal time. An additional first-order loss increases toward the roof and with the local dry-inlet tracer, with diameter dependence (8 µm/D)⁰·⁶⁵. A separate near-floor loss is tested. The unit inlet tracer decays with its fitted time constant. The source and deactivation laws describe exchange with unresolved sizes. Dry-air temperature and humidity enter the experimental interpretation. The solver does not evolve temperature or vapor.
- **Instruments.** The counter samples modeled concentrations at 0.65 m. The centered calibration aligned the counter with the central lidar beam. Supporting Figure S1 depicts an off-axis probe and specifies its height without giving a lateral offset. Refitting at 0.135 and 0.50 m separation retained the inlet-only calibration preference and the central updraft’s advantage on reserved data. [Instrument locations, retrieval and refits](measurement-locations.md) We represent each effective wet source by two positive lognormal modes integrated over the WELAS bins. The water fit adds one large-size tail parameter per state. Source amplitudes obey the gross-feed export bound. The lidar uses the same size-resolved field, archived 515 nm salt–water Mie backscatter and extinction, two-way top-down attenuation, clipped 1.5 cm gates and one fitted gain. Only the measured wet range 0.583–40.679 µm enters the absolute optical calculation.
- **Evaluation.** Every third four-bin group was reserved, giving 144 reserved and 304 fitted bins in total. Alternating 0.15 m height bands gave 112 reserved and 139 fitted markers. The shape fit used the training bins. Modal amplitudes, cloud tails and gain used the retained bins and heights plus four measured liquid-water values. Candidate ranking gave equal weight to the three types of normalized error. The reserved data test interpolation within these four clouds. Published class totals normalize the entire digitized distributions, the liquid-water constraint contains information from all sizes, and the profiles also informed the two-layer model comparison. Run-to-run uncertainties are unavailable.
- **Numerics.** The final calibration used 32 vertical cells and 22 transport diameters interpolated to 112 WELAS bins. With fitted source parameters and gain fixed, refining to 48 cells and 36 diameters gave 12.45% size and 20.31% lidar error. At 72 cells and 50 diameters they were 12.45% and 20.27%. Moving only the assumed counter 0.15 m off axis on the 48-cell grid raised size error to 13.31%. The executable checks nonnegative concentration, inlet/outlet volume balance and per-bin steady source–sink balance on every solve. The native replay validates shared face fluxes. [Calculation checks (figure ZIP)](../../website/public/study-data/pi-chamber-lidar/figure-data.zip)

## Reproduce the comparison

Run from the Particula worktree root with a Python environment containing Particula’s scientific dependencies, SciPy, pandas and Matplotlib. The selected checkout was upstream revision `acc17d684d`, with source version 0.4.0, Python 3.12.12, NumPy 2.3.4 and SciPy 1.16.2. These steady transport and fitting calculations run on CPU and reuse archived CUDA Mie coefficients.

```bash
export PYTHONPATH=.
export OPENBLAS_NUM_THREADS=1
for stage in fit interface transfer joint water placement report size_optics
do
    python "studies/pi-chamber-flow/$stage.py" --out .artifacts/pi-chamber-flow-replay || exit 1
done
```

The default replay directory is `.artifacts/pi-chamber-flow-replay/`. Each stage reads the preceding stage’s files there. Full parameter screens and intermediate fields are regenerated locally. Three ZIP downloads preserve the inputs and published evidence.

| Archive | Contents |
| --- | --- |
| [Source data](../../website/public/study-data/pi-chamber-lidar/source-data.zip) | `observations/` holds three digitized tables, `reference/` holds two seed-growth predictions, the 515 nm Mie coefficients and the Figure 2b extinction markers, and `maintained/matched-example.csv` supplies the two-layer comparison. |
| [Figure data](../../website/public/study-data/pi-chamber-lidar/figure-data.zip) | The comparison spectra, lidar profiles, model scores, water and extinction summaries, source and flow settings, placement and refinement values. CSV column names retain units and the original precision. |
| [Supporting tables](../../website/public/study-data/pi-chamber-lidar/supporting-tables.zip) | The historical dry-seed exposure, transport, loss and sensitivity results. Directory and column names match the [evidence inventory](../../docs/data/pi-chamber-lidar/README.txt). |

From the repository root, regenerate the published plots directly from the ZIPs, or rebuild the figure ZIP from the local replay above. The replot writes both PNGs to the replay directory and the TOC renderer writes its SVG under `docs/images/pi-chamber-lidar/`.

```bash
export PYTHONPATH=.
python studies/pi-chamber-flow/report.py --replot
python -m scripts.render_literature_tocs pi-chamber-lidar
python studies/pi-chamber-flow/pack_figures.py .artifacts/pi-chamber-flow-replay
```

To regenerate the interactive overview from the source and figure ZIPs, run
`PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python studies/pi-chamber-flow/animation.py`.
This refreshes the data embedded in the standalone HTML for the 60-second pulse
and continuous dry-inflow runs. The website build serves this file directly.

The fitting scripts accept an alternate source ZIP with `--data`. To use the selected velocity field in another calculation, run the following from the study directory with the repository on `PYTHONPATH`. The air properties are illustrative.

```python
import json
from flow import ChamberFlow
from scripts.pi_chamber_lidar.data import FIGURE_DATA, member

settings = json.load(member(FIGURE_DATA, "selected-flow.json"))
field = ChamberFlow(**settings["flow"])
replay = field.replay(
    nz=48, seconds=1.0, diffusivity=settings["diffusivity_m2_s"],
    temperature=293.15, pressure=101325.0, vapor=0.010,
)
```

The [data catalog](https://digitalcommons.mtu.edu/all-datasets/79/) returned HTTP 403 for the native download on 2026-11-29. We retrieved the [accepted manuscript](https://www.osti.gov/servlets/purl/3484638) and ran the saved figure extractor, producing byte-identical copies of all three observation tables used here. To repeat this check from the worktree root, use Poppler’s `pdfimages` and a scratch directory.

```bash
tmpdir=$(mktemp -d)
cp studies/pi-chamber-flow/reference/digitize.py "$tmpdir/"
curl -fLsS https://www.osti.gov/servlets/purl/3484638 -o "$tmpdir/manuscript.pdf"
python "$tmpdir/digitize.py" "$tmpdir/manuscript.pdf"
archive=website/public/study-data/pi-chamber-lidar/source-data.zip
for table in lidar_profiles microphysics spectra_bins
do
    unzip -p "$archive" "observations/$table.csv" | cmp - "$tmpdir/$table.csv" || exit 1
done
unzip -p "$archive" reference/welas_extinction_reference.csv | cmp - "$tmpdir/welas_extinction_reference.csv"
```

The digitizer verifies manuscript SHA-256 `dd46c7926dceb5e11e360d872dc9dfefe6d1e718afc65bbbb0f03179c6f094e6`. The Figure 1 digitizer, 212-bin Mie table and two seed-growth prediction files under `reference/` in the source ZIP came from `studies/pi-chamber-lidar/` in the saved `codex/pi-chamber-exposure` worktree at `1d8f30af315cb43cb3d53c4284c8d87ee4bca1b8`. The optics table’s SHA-256 is `ac842f609a44fb69df65c086bd7cc93b3cfd857d6acca283f113d8de67c340da`. Only its bin-averaged coefficients are reused.

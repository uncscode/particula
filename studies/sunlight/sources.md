# Input ledger v1

Audit date 2026-12-29. **Pass** applies only to original inputs.
**Restricted** allows the stated comparison or inspection only.
**Blocked** excludes calculation. In the rights columns, “hold” means
permission for that use has not been established here. Reading a paper
does not license its arrays. No third-party table accompanies this case.

| Input | Local use | Derived output | Redistribution | Scientific decision |
| --- | --- | --- | --- | --- |
| Case and invented cells | MIT | MIT | MIT with notice | Pass for synthetic checks |
| Station facts | Scenario labels | Cite source | Hold station products | Restricted to location |
| BIRA Files_97 | CC BY 4.0 | Credit and mark changes | Preserve attribution and license link | Blocked at box conditions |
| JPL absorption and yield | Read report | Hold | Hold | Blocked |
| IUPAC evaluation | Noncommercial study | Hold new products | Hold copies here | Restricted to rate screening |
| TSIS-1 HSRS | Inspect repository input | Hold | Hold | Blocked for absolute UV |
| AFGL and REPTRAN | Inspect repository inputs | Hold | Hold | Blocked for resolved UV |
| Particula CPU software | MIT | MIT code | MIT with notice | Restricted to solver checks |
| PyEphem software | MIT | Geometry check | MIT with notice | Restricted to geometry |
| TUV-x and MUSICA software | Apache-2.0 | Code terms only | Retain applicable notices | Restricted to comparison |
| Associated v54 data | Inspect provenance | Hold new products | Hold | Blocked as absolute spectra |
| Saved branch histories | Offline replay | Existing comparison only | Hold new bundles | Restricted to scenario |
| Aerosol, independent UV, sky and gas observations | None selected | Hold | Hold | Blocked |

All SHA-256 values below use original bytes (LF for repository text).
Verify before use, reject mismatches and record any transformation as a
new artifact. A missing digest means no file is admitted. Unreported
calibration, pressure dependence, uncertainty, resolution or terms remain
unknown for physical inputs. Instrument metadata do not apply to original
constants or software. The [case](case-v1.json) digest is
`3298dc0830cbae9da79fbdf84d9388f78deb3757807f2e18d6a89c823ec8f47e`.

## Molecular support

[Vandaele et al. (1998)](https://doi.org/10.1016/S0022-4073%2897%2900168-4)
and [BIRA-IASB v1, DOI 10.18758/6b80spv8](https://data.aeronomie.be/dataset/cross-sections-and-spectroscopic-molecular-parameters-about-no2)
identify the FT measurements. Use the dataset's Files_97 resources only,
with [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), dataset
credit, DOI and change record. Both downloads checked here have 27,993
rows, 2 cm⁻¹ resolution, paths 20 and 60 m and pressure 0.007–2 Torr.

| Resource | SHA-256 |
| --- | --- |
| [no2c_97.dat, 220 K](https://data.aeronomie.be/dataset/6ca5824b-6b5c-422e-842b-1e8e8a62f111/resource/a10628c9-2844-4160-9b13-1c246bde3932/download/no2c_97.dat) | `8fa43c685c070b7b1d19b24e4b8cbbc002fc4df2d6128feb8e8ddc2b4864f43d` |
| [no2r_97.dat, 294 K](https://data.aeronomie.be/dataset/6ca5824b-6b5c-422e-842b-1e8e8a62f111/resource/4f544a14-e50b-4a71-a8aa-da1c8ba07330/download/no2r_97.dat) | `8f5750a64dd27503f7d10046694789e0f578e7ff30fef3233c33f7d78790f829` |

Column 1 is air wavenumber. Column 2 already uses Edlén vacuum correction
(15 °C, 101325 Pa). Divide 10⁷ by column 2 for descending vacuum nm
(666.762 to 238.155), reverse paired rows and retain column 3 in cm²
per molecule. Reject −999 and negative values. The cold file has 656
negative values around 240–255 nm. Never clip them to bound a tail.
One-based rows 9021–19016 bracket 422–300 nm in both files, with
10503–10504 bracketing 398 nm. The authors' [uncertainty summary](https://modis-images.gsfc.nasa.gov/JavaHAWKS/Crosssection.pdf#page=12)
gives <3% above 250 nm at 294 K and about 3% above 333 nm at 220 K.
Neither covers all cold UV data. Pressure-sensitive structure and the
response at intermediate T require separate evidence.

Two other BIRA candidates remain blocked. In vacuum nm from column 2,
`tsimulation_2cm.asc` spans 238.168–757.784 and combines multiple sources.
`tdep_vis.asc` spans 384.724–724.835, covering the threshold but missing
the lower UV band. Both describe a linear temperature correction about
273 K. Verify the valid range, pressure, covariance, averaging, source
overlap, rights and matching branch yield before any use.

[Burkholder et al., JPL 19-5 (2019), PDF pp. 599–602](https://jpldataeval.jpl.nasa.gov/pdf/NASA-JPL%20Evaluation%2019-5.pdf#page=599)
is the broader reference. This screen checked indexed pp. 601–602 only.
No verified PDF digest or grant for table reuse (Caltech rights notice).
Table 4C-1-2 gives Vandaele interval means at 220 and 294 K. Multiply
by 10⁻²⁰ for cm² per molecule. The 298.507–303.030 nm interval straddles
the lower yield edge. Table 4C-1-3 gives the dimensionless NO + O(³P)
branch at 298 and 248 K, Roehl corrected by Troe.
Unity over 300–398 nm gives way to a steep
fall at 399–405 nm. The last two listed wavelengths are 420 and 422 nm,
with nonzero yield at 422. No 421 nm sample, extrapolation or universal
uncertainty is implied. Medium, pressure response, spectral averaging
kernel and a qualified temperature law for each quantity remain open.
Transform spectral densities with the coordinate Jacobian or conserve
bin totals. Resolve the product before averaging to retain covariance.

The [IUPAC evaluation](https://doi.org/10.5194/acp-4-1461-2004), reaction 68,
pp. 1605–1606, reviews Vandaele's high-resolution measurements.
Its tabulated 5 nm absorption averages come from Mérienne et al.
(1995, 1997), Coquart et al. (1995) and Jenouvrier et al. (1996).
Comment h (pp. 1603–1604) links the Vandaele measurements to the
long-path cell technique in comments a, b, d and g. Mérienne, Jenouvrier
and Coquart also coauthored Vandaele et al. (1998). The 298 K table
heading covers measurements at 293 K.
Match temperature and averaging windows before comparing with JPL at
294 K. Distinct sources provide only a partially independent check.
Both evaluations use Troe's corrected yield. The IUPAC yield ends at
415 nm and cannot verify the JPL endpoint at 422 nm. The independent second
transcription, tail envelopes and matched 275.154 K response are missing.

## Kinetic screen

Use [Atkinson et al. (2004), Table 1 and preferred values](https://acp.copernicus.org/articles/4/1461/2004/acp-4-1461-2004.pdf),
SHA-256 `599924f67a87e9ac95f1f2459b94d796e5fac8b71a67c4ecf6bd806d2058e104`.
The [article page](https://acp.copernicus.org/articles/4/1461/2004/)
marks [CC BY-NC-SA 2.5](https://creativecommons.org/licenses/by-nc-sa/2.5/).
Cite factual rate parameters only. Keep licensed material separate from
MIT inputs. Resolve intended output use before adoption. This is a
dated evaluation, with no claim of currency.

- Reaction 54, pp. 1574–1575, gives k = 1.4×10⁻¹² exp(−1310 K/T)
  cm³ molecule⁻¹ s⁻¹ at 195–308 K, bimolecular with no pressure term.
  Use ±0.08 in log₁₀ k at 298 K and ±200 K in E/R. Add
  0.4343 × 200 × abs(1/T − 1/298) to the log width (T in K).
  Convert by 10⁻⁶ N_A. Direct exponential and decimal base-ten checks
  give 7214.66 and 10392.79 m³ mol⁻¹ s⁻¹ at 275.154 and 298 K.
  The fit at 298 K is about 4% below the separately recommended point,
  within its uncertainty. Do not substitute the fixture constant.
- Reaction 1, p. 1473, 100–300 K, gives low-pressure coefficients for N₂ and O₂
  of 5.6 and 6.0 times 10⁻³⁴ (T/300 K)⁻²·⁶ cm⁶ molecule⁻² s⁻¹.
  Multiply each by collider density, sum and multiply by O₂ density.
  At 2.09×10¹⁹ molecules cm⁻³ use minimum O₂ and inert fractions
  0.2095 − 20×10⁻⁹ and 0.7905 − 65×10⁻⁹. Lower the rate by dividing
  by 10⁰·⁰⁵ × (300 K/T)⁰·⁵ for the quoted log and exponent allowances.
  This yields about 55,585 s⁻¹ or 18 μs under low-pressure scaling.
- Screen O + O₃, O + NO association, O + NO₂ abstraction and association
  (2, 31, 32, 33, valid respectively at 200–400, 200–300, 220–420
  and 200–400 K). Use the Table 1 high-pressure ceilings for both
  associations. For 2 and 32 apply the log and slope allowances as for
  54. For 31 apply ±0.3 log units and ±0.3 in the exponent. For 33
  apply only ±0.2 log units across 200–400 K (Appendix A3, p. 1537).
  The ±1 exponent allowance belongs to the low-pressure limit alone.

Let S be the lower stabilization frequency above and L the sum of upper
competing frequencies. The earlier 0.105% estimate wrongly applied the
±1 allowance to the high-pressure limit. With that corrected, independent
maxima of 25 ppb each for NO and NO₂ and 60 ppb for O₃ give L ≈ 56.62 s⁻¹
and L/(S + L) ≈ 0.102%. Those maxima cannot occur together.

For each case conserve N = NO + NO₂ and X = O₃ + NO₂ in ppb. With
x = NO₂, multiply the upper rate coefficients for reactions 31, 32 + 33
and 2 by N − x, x and X − x respectively, sum and scale by 10⁻⁹ times
air number density in cm⁻³. This linear function reaches its maximum at
x = 0 or min(N, X). For (N, X) = (20, 20), (20, 60) and (25, 60),
the maximum occurs at zero in each case. The largest L is 31.283 s⁻¹,
giving **<0.057% for these four pathways only** at the reference T and P.
This passes the instantaneous fraction criterion conditionally. Even
the dark control is included as an inventory envelope, without implying
atom production in darkness. Check falloff, collider applicability,
other sinks, repeated cycling and forcing timescales before admission.

## Radiation, comparisons and observations

Repository references below use [Particula 64876e6](https://github.com/uncscode/particula/tree/64876e6a5fed924385f2312317b061662928772f).
The [gas guide](../../docs/guide/processes/gas-chemistry.md) fixes the
[NWS KLAM](https://api.weather.gov/stations/KLAM) facts and v54 air
state used here. No live station feed is required.

- [Coddington et al., TSIS-1 HSRS full spectrum](https://doi.org/10.25980/249q-fs39).
  Follow the [LASP acquisition recipe and original CSV digest](../spectral-radiation/reference/README.md).
  In `particula/optics/reference_data/tsis1.txt`, rows 2–3723 are
  1 au bin means at 1 nm spacing in W m⁻² nm⁻¹. Convert to per metre
  by 10⁹ and apply inverse square distance once. Check wavelength medium,
  absolute calibration uncertainty, version and product terms before
  physical use. No box T or P dependence.
- [AFGL-TR-86-0110 and libRadtran 2.0.6 coarse REPTRAN](../../particula/optics/reference_data/gas-reference.md),
  reference v1. Use all 49 layers of the original archives as provenance,
  truncating at the selected ground for the case. The fixed profile stores
  Pa, K and water and ozone molecules m⁻³. Keep dimensionless gas depths
  consistent with the profile. Full and reduced grids have 4082 and 217
  nodes with repeated band limits starting near 280.034 nm. Use metre
  weights, never adjacent spacings. Custom sampling retains band-effective
  gas absorption. Require independent resolved UV depths and uncertainty.
  The [GPL notice](../../particula/optics/reference_data/REPTRAN-COPYING.txt)
  alone cannot settle underlying data rights.
- CPU `solar.py` and `radiative_transfer.py` provide geometry and ground
  `solve_shortwave` actinic energy at the last descending interface
  (W m⁻² m⁻¹). Direct-normal plus both diffuse hemispheres already
  count forward correction once. No cosine reprojection. No local UV
  accuracy follows. Compare geometric center angles in radians without
  refraction against [PyEphem 4.2.1](https://pypi.org/project/ephem/4.2.1/).
- Prior comparison provenance recorded 2026-12-20, retained here from
  the gas guide and prior wheel inventory. [NCAR TUV-x v0.18.0](https://github.com/NCAR/tuv-x/blob/ac55c729c894fb37e698f31b06705648d9b79388/src/photolysis_rates.F90#L321-L325)
  applies incident radiation internally. Its normalized direct diagnostic
  cannot supply absolute photons. [MUSICA 0.19.0](https://pypi.org/project/musica/0.19.0/)
  and [musica-data 2026.11.18](https://pypi.org/project/musica-data/2026.11.18/)
  use v54. The NO₂ files specify nm without confirmed medium, absorption
  242.433–660 nm at 220/294 K and yield 300–422 nm at 248/298 K with
  lower extrapolation. Shared inputs limit independence. The data wheel's
  Apache declaration leaves individual source terms unresolved. The
  `daylight.txt` file contains only positive modeled samples in s⁻¹
  (21600–73200 s elapsed, 300 s spacing). The guide adds zero values
  at geometric sunrise, sunset and throughout darkness during replay.
  The separate 10 s twilight sensitivity uses fresh model evaluations.
  Neither provides a field error estimate or independent validation.
- No calibrated colocated KLAM branch J, simultaneous hemispheric spectra
  or compatible trace gas record selected. [ATom CAFS L2, Hall and Ullmann](https://daac.ornl.gov/ATOM/guides/ATom_CAFS_Instrument_Data.html)
  concerns aircraft through 2018. [LANL climatology §7](https://cdn.lanl.gov/456d86c3-86dd-42cc-985f-4dc749584abc.pdf#page=43)
  describes broadband flux. Neither qualifies. This is a suitability
  screen, not an exhaustive availability search. Require rights, UTC
  windows, height, response, dark correction, calibration, uncertainty,
  gas interference and detection limits, QC and disjoint withheld periods
  before comparison. No independent UV reference or aerosol profile with
  qualified optical depth, scattering, phase and height has been selected.

### File identifiers

Repository files verified on the audit date, then historical CPython 3.12
Linux x86-64 wheel identifiers, data wheel and selected members from the
prior inventory. Reverify historical bytes before new use.

```text
3fccfc7415b2cf4743905c9f7566ed632046c7badbe59dec350dc108bc5b7b3f  particula/optics/reference_data/tsis1.txt
f08ef480333b3bfb6daf5c0972a201d5736d7b95a3738b17f826cf7d6437bf8d  particula/optics/reference_data/gas_full.npz
92ddac24d33d8966ca1226f54a8c67ff84b83f68fc24e7512315a026eb648834  particula/optics/reference_data/gas_reduced.npz
395526c38e527c7c8d804403f59e8365b9b3bf08d3151e66140c6002d5c7c51f  particula/optics/solar.py
b9328eb3953ce9b8211adeb19f7109508192029dcbfaa214342c77fa75f6bb3a  particula/optics/radiative_transfer.py
764c91234d8bc1a7192bfa7a3131535638d7d911a92e6914c4e43a4573f7cb28  docs/guide/processes/gas-chemistry.md
d055ff9d0a3d0176083f34d00b3c7792081ac19fae60d876322efc6491b86268  docs/data/gas-chemistry/daylight.txt
f16ed34b60056eeae3d8afc78ec528981d5a90977e1bc734b9308279eb016791  ephem 4.2.1
76f4082c568c73aa27429320aaec13c87e72993a2634e3e0644e187d3d1a1e44  musica 0.19.0
7dfdf16b9a4c20fabcdc9a489532ffd73e9af2d7d906aa89a7283c777bdc4ca5  musica-data 2026.11.18
1edf2c7c3fa447a8c411c741750be105202f05444d7ff4814d125a74a3d6004b  ./data/cross_sections/NO2_1.nc
000ca6f45e0afd1ce306abfc2a4afd9f8bba4c70b7c040f7e57afc7e4f253e54  ./data/profiles/atmosphere/air.v54.dat
e272d35057ad2e4947362173b827b4b6024e1e52f7dee9a2b9e29a3f47697f04  ./data/profiles/atmosphere/o2.v54.dat
0e712bde1a28b21d01b9094680ba54ca26e32456279cbbf8bbe774aff5c2b0a2  ./data/profiles/atmosphere/o3.v54.dat
d436805f455c543d4082fe3702a7a6cbeb45e6b05bb35785fcdf9830d9d7c78e  ./data/profiles/atmosphere/temperature.v54.dat
30263a8c99b57f37e25ff0e768ce8da529522d34c2a5a49df6d810a05db49b82  ./data/profiles/solar/extraterrestrial_flux.v54.dat
b6882fc1e7b547590d48d2386e96032bed3a2f2c794670579dbcd9f3b7a0c937  ./data/quantum_yields/NO2_1.nc
```

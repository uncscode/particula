# Replay a synthetic day of photolysis

Can the CPU solver supply the [frozen branch](README.md) with an angular
and spectral integral at every knot? The [invented column](optics-v1.md)
uses only the station clock and location for geometry. The resulting J
has no interpretation as local UV exposure or a measured NO₂ rate.

Run from the repository root with one CPU worker. For the baseline,
keep the whole record with any downstream result. Pass its `history`
to the subsequent cycle study unchanged.

```python
from studies.sunlight.day import run_day

record = run_day()
history = record["history"]
print(record["dose"], record["peak_per_s"], record["peak_s"])
print(record["history_sha256"])
```

Expect dimensionless dose 0.496490 and peak 1.35813 × 10⁻⁵ s⁻¹ at
47345.12 s. The UTC origin is July 1, 2025 at 06:00, midnight MDT.
Sunrise, meridian transit and sunset are approximately 05:57:15.5,
13:09:05.1 and 20:20:45.3 MDT. The clock includes both midnights.
The [solver driver](day.py) uses UTC throughout. It locates southward
transit and two geometric center crossings for this specific day.
It sets dark rows exactly to zero and brackets each crossing with
10 s samples. Linear interpolation then stays dark until sunrise.

The same row index selects the time, zenith/azimuth/distance triple,
ground spectrum, three band rates and total J. Quadrature nodes in
vacuum nm and weights in m appear in cell order. Use the last interface
at 2000 m ASL, 0 m AGL. The scalar flux already includes direct normal
and both diffuse hemispheres. Multiplying by cosine again would apply
a horizontal projection to a scalar quantity and corrupt J. In vacuum
above black ground, a beam at cosine 0.5 and a uniform sky both give
twice the J of a vertical beam at identical horizontal irradiance.

The history digest covers the [adapter output](spectral.py), whose
provenance includes the input spectrum and case digests. The optical
specification has its own digest. Archive the code revision, environment
and full JSON file hashes separately. Compare digests to trusted copies
for same-environment replay. Floating-point differences across machines
can change the digests.

## Check the resolutions

Use a new output directory. The [replay](refine.py) saves 16 JSON records,
prints seconds and bytes per run, and checks dose, peak and peak time
for the two finest pairs of each sequence. Discard incomplete runs.
Run the CPU controls with warnings as errors.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -Werror -m studies.sunlight.refine .artifacts/synthetic-day
python -m pytest -Werror scripts/tests/sunlight*py examples_tests/shortwave_guide_test.py
```

Baseline settings are 75 s, eight streams per hemisphere, eight layers
and four midpoints per band. Change one at a time. Signed differences
below are coarse minus fine, divided by fine for percentages. Low Sun
is the maximum absolute J difference on the union of knots within
300 s of either crossing. All peak shifts were zero at the saved knots.

| Resolution sequence | Pair | Dose (%) | Peak (%) | Low Sun (s⁻¹) |
| --- | --- | ---: | ---: | ---: |
| Seconds 300/150/75/37.5 | 150→75 | −0.000140 | 0 | 1.75e−13 |
| Streams 2/4/8/16 | 4→8 | −0.0628 | −0.0405 | 2.15e−9 |
| Layers 2/4/8/16 | 4→8 | +0.0790 | +0.0921 | 3.78e−9 |
| Nodes per band 1/2/4/8 | 2→4 | −0.2154 | −0.2184 | 1.11e−10 |

Angular errors reversed sign. The 8→16 differences shrank to +0.00416%
in dose and +0.00242% in peak, with both active band doses changing
in the same direction. A separate 32-stream SI quadrature check reduced
both differences from 16 streams below 0.0003%. The other extra levels
each differed from baseline by less than 0.055% in dose and peak.
Regular cadence changes insert different knots into the common horizon
grid. Direct 1 s sampling for 300 s inside both horizons gave maximum
baseline interpolation error below 1.17e−12 s⁻¹. Sampling ±75 s about
transit at 1 s located the peak one second earlier.

On one Linux CPU worker (Python 3.12.12, NumPy 2.3.4, SciPy 1.16.2)
the three profile angles took 2–3 ms each and the matrix about 30 s
and 6 MB. The maximum absolute spectral irradiance imbalance was below
1.4e−7 W m⁻² m⁻¹. This budget uses top reflection, layer net flux
differences and independent surface absorptance. It telescopes, so also
check zero layer absorption under conservative scattering and pure
attenuation over black ground. [PyEphem 4.2.1](sources.md#file-identifiers)
at the rounded 2000 m case elevation with
pressure zero and center crossings differed by under 1 s in each event,
0.003° in zenith and azimuth and 0.000081 au in distance at baseline
knots. The geometry check used the CPython 3.12 Linux x86-64 wheel
after verifying its SHA-256 against the source ledger.

## Limits of the handoff

Adding the fixed aerosol reduced dose by 8.27% and peak J by 2.83%.
The 1° cutoff and 5° terrain masks reduced dose by 0.00566% and 0.1873%
respectively. The masks use a linear transition of at most one second
on the illuminated side. The plane-parallel solver omits curved paths
near the horizon and this case excludes twilight. The rounded ground
differs from the station elevation of 2185.7208 m. A station calculation
would need consistent air state and gas depths at that height.
The control values express invented boundary changes only.

Retain all histories for the subsequent chemistry comparison, including
the 0.1 ppb trace criterion at common times. No chemical trajectory,
restart, physical molecular law, absolute UV check, external transfer
comparison or missing-tail bound follows from optical convergence.
Physical use remains blocked by the [source ledger](sources.md).

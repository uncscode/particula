# Coagulation convergence against a Gillespie reference

## Scalable native coagulation: issue 1661

At the finest step, the CUDA sampler and the CPU reference agreed to
within two combined standard errors for all three observables at all
three population sizes. This comparison asks whether a finite timestep
changes the simulated population enough to distinguish the change from
sampling variation.

The study used revision `eea5699f770c4c9a10a132fd7784a1d1ef75f699`
as its base, Python 3.12, Warp 1.11.1 and native CUDA on an RTX 5060
(driver 615.78.08).

The population has unit represented counts, density 1000 kg/m³, number density
10¹⁰ m⁻³, and an exactly resolved 7:1 ratio of 100 nm particles to 4 µm
collectors. Brownian motion, SP2016 differential settling and ST1956 turbulent
shear are summed at 298.15 K, 101325 Pa, dissipation 10⁻³ m²/s³ and fluid density
1.2 kg/m³. Varying particle count changes representative volume at fixed number
density. Each size uses 128 independent realizations over 1800.808 s.

The CPU reference is a continuous-time Gillespie chain that recomputes the CPU
strategy matrix after each merger. It independently selects exponentially timed
and rate-weighted pairs; it does not call the device sampler. Nominal GPU steps
are 225.101, 112.551 and 56.275 s, with explicit resource-bound checks in the
study driver. The tested configuration used no internal subcycling. Both
paths check mass and charge inventories. Device steps also check number
loss against accepted events.

The panels show the remaining number fraction, the fraction of the initial
count still present as particles below 0.5 µm in radius, and the surface
area relative to its initial value. Read zero on the difference axis as
equal ensemble means. A positive
value means CUDA retained more of that quantity. The bars extend two
combined standard errors on either side of the difference. They show
sampling uncertainty. The acceptance criterion below is wider.

Of the nine comparisons at the finest step, surface area for 64 particles
shows the largest difference relative to its sampling error. CUDA retained
99.616% of the initial surface area and the CPU reference retained
99.123%. Dividing the gap of 0.493 percentage points by its combined
standard error of 0.277 percentage points gives 1.78, the value in the
middle row below.

![Differences from the independent CPU reference with ensemble uncertainty](../../../../images/gpu/coagulation-convergence-1661.png)

| Particles | CPU events | CUDA events at finest step | Largest finest-step discrepancy / combined standard error |
| ---: | ---: | ---: | ---: |
| 32 | 857 | 843 | 0.43 |
| 64 | 1685 | 1598 | 1.78 |
| 128 | 3362 | 3312 | 0.71 |

All finest results satisfy the predeclared
criterion of five combined standard errors plus one event per ensemble
population. The [saved numerical data](https://github.com/uncscode/particula/blob/main/docs/data/gpu/coagulation-convergence-1661.json)
contain means, standard errors, actual steps and events for every refinement.

This establishes finite-ensemble agreement for this resolved bimodal case.
It does not demonstrate a formal convergence order, monotonic errors, physical
kernel accuracy against measurements, throughput, or adequate sampling of a
10⁶:1 rare minority. Removing a population cap does not solve rare-event
representation. Resource-admitted timesteps still require accuracy studies.

### Reproduce the comparison

From the checkout root, regenerate the tracked figure from the saved JSON with
`python -m scripts.gpu_studies.coagulation_convergence_figure`.
To repeat the ensemble calculation on CUDA, use a separate output path
so you can compare the new means with the published values.

```bash
mkdir -p .artifacts
python scripts/gpu_studies/coagulation_convergence.py \
  --device cuda:0 --ensembles 128 \
  --output .artifacts/coagulation-convergence.json
```

### CUDA population boundaries and resource scaling

The full scalable example also ran on the same RTX 5060 across both former
limits, with conservation and exact count-loss assertions. These are example
workloads, not maximum supported sizes. The time column measures preflight
wall time, including host setup and possible compilation during concurrent
validation; it is not a throughput benchmark. Storage excludes particle arrays.

| Active particles | Workspace/output bytes | Preflight seconds | Attempted trials | Accepted collisions |
| ---: | ---: | ---: | ---: | ---: |
| 255 | 31660 | 0.0273 | 64 | 1 |
| 256 | 31844 | 0.0021 | 64 | 3 |
| 257 | 32036 | 0.0015 | 64 | 0 |
| 2000 | 152868 | 0.0100 | 128 | 4 |
| 5000 | 332868 | 0.0420 | 128 | 6 |
| 10000 | 632868 | 0.1427 | 128 | 4 |
| 16383 | 1015844 | 0.4324 | 128 | 2 |
| 16384 | 1015908 | 0.4433 | 128 | 1 |
| 16385 | 1015964 | 0.3575 | 128 | 4 |
| 32768 | 1998948 | 1.4998 | 128 | 1 |

The 257-particle realization attempted 64 trials and accepted none; this is a
valid stochastic outcome. [Complete settings and results](https://github.com/uncscode/particula/blob/main/docs/data/gpu/coagulation-scaling-1661.json)
retain the exact timesteps and demand. Reproduce by calling `simulate` in
`docs/studies/validation/coagulation/native-sampling/scalable_coagulation.py` with `device="cuda:0"` and
`sizes=(255, 256, 257, 2000, 5000, 10000, 16383, 16384, 16385, 32768)`.

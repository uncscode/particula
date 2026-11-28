---
name: particula-optics
description: "Calculate Mie scattering, absorption, polarization and population optical coefficients, record optical histories, or fit particle optical measurements in Particula."
---

# Particle optics

Locate `guide/optics/index.md` and
`studies/validation/material-properties/sphere-optics/sphere_optics.py` with
the selected interpreter’s `python -m particula_docs`. Decide whether the
observation is a single-particle cross section, an angular signal, a bulk
coefficient, or transmission along a specified path.

For a homogeneous sphere use vacuum wavelength and particle radius in metres,
absolute particle index n + ik with k ≥ 0, and a real medium index. For example,
`get_mie_efficiencies(200e-9, 550e-9, 1.5 + 0.02j)` from `particula.optics`
uses an illustrative index. Apply `get_cross_sections` to convert efficiencies
to m². Check extinction against scattering plus absorption. When comparing
an angular instrument, integrate its acceptance over solid angle and retain
the frame and polarization convention.

For native particles use `OpticalConfig` and `population_optics`. Independently
sum cross section times number density to check bulk extinction in m⁻¹. Divide
represented counts by sampled air volume, and integrate a radius PDF with its
radius weights. Multiply a bulk coefficient by path length to obtain optical
depth. Weight bulk asymmetry by scattering. For humidified or absorbing
mixtures record how size and refractive index were assigned at each wavelength.

For evolving state, choose an optical recording cadence and compare the
observations against a few independently evaluated snapshots. For a retrieval,
use distinct wavelengths or humidities to test the fitted size, index or
mixing assumptions. A heating experiment also requires irradiance and an
energy balance. Use the solar radiation skill when the requested observable
is column flux or directional radiance over a surface.

For installed documentation and older-version lookup, use the bundled
[version-matched documentation guide](../../references/sources.md).

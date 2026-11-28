---
name: particula-solar-radiation
description: "Model solar shortwave transfer through aerosol parcels and layered columns, compare surfaces, or match broadband flux and directional sensor radiance in Particula."
---

# Solar radiative transfer

Locate the solar flux section of `guide/optics/index.md` using the selected
interpreter’s `python -m particula_docs`. Start with the executed
`studies/examples/coupled-populations/radiation/parcel_surfaces.py` and its
matched aerosol-present and aerosol-free controls. Use particle optics when
only cross sections or bulk extinction are needed.

Set site, UTC time, layer interfaces, solar spectrum, optical depth and
surface reflection. For a bounded parcel specify the incoming light at the
upper face. For a surface or top-of-atmosphere comparison include the
overlying atmosphere. Use `earth_reference` for an offline reference column.
Map population boxes to layers with `SpectralColumn.from_population`.
Keep direct-normal and diffuse-horizontal irradiance distinct.

Use `solve_shortwave` to resolve direct-down, diffuse-down and upwelling
spectra at each interface. Integrate using the supplied spectral weights.
For an aerosol effect subtract the aerosol-free case at fixed Sun,
atmosphere, surface and geometry. State the flux direction and the sign of
the difference. Check incident energy against reflected, surface-absorbed
and atmosphere-absorbed energy. Use a pure attenuation control and vary
angular streams at fixed spectral resolution to assess numerical error.

For satellite comparisons match footprint, viewing geometry and spectral
response. Hemispheric broadband flux (W/m²) and directional spectral
radiance carry different angular and wavelength measures. Use
`studies/validation/spectral-radiation/observations.md` for the CERES/MODIS
comparison. For Warp batches use `prepare_shortwave` with compatible grids,
enqueue and check solver status. For live prepared particles use
`ResidentShortwave`. The tested stream counts and low-Sun limits are in
`studies/validation/spectral-radiation/benchmark.md`.

For installed documentation and older-version lookup, use the bundled
[version-matched documentation guide](../../references/sources.md).

---
name: particula-aerosol-chemistry
description: "Build resolved particle bulk reactions and gas-to-particle reactive uptake in Particula, bind material columns, and check coupled gas and particle inventories."
---

# Aerosol chemistry

Use the selected interpreter’s `python -m particula_docs` to find
`guide/processes/resolved-chemistry.md` and its worked example
`studies/examples/custom-processes/resolved_reactive_uptake.py`. Choose the
physical pathway first. Bulk aging transforms material already in a particle.
Irreversible reactive uptake consumes gas at the particle surface.
Reversible vapor exchange uses the condensation and activity model.
Assign each transfer once when composing processes.

For a resolved population, load a version 2 `ReactionMechanism`, then call
`bind_resolved` with the aerosol and an explicit mapping from each particle
species to its material column. Allocate product columns before binding,
record species molar masses and material densities, and rebind when the
mapping changes. Use `ResolvedChemistry` to advance the coupled state.

Gas rates use mol/m³ of air. Bulk particle rates use mol/m³ of particle
material, recomputed from the current constituent volumes. Each box has one
gas reservoir shared by its particles. Compare the gas loss per box with
material gains weighted by represented particle counts, using kg and molar
element inventories consistently. Include the inert core in particle volume.
For competing uptake channels check that the probabilities for a gas sum
to at most one.

Omit `diffusion_m2_per_s` when `gamma` already includes gas diffusion or
when gas diffusion is negligible. To model gas diffusion, check whether the
selected version supports the field, then supply the same
positive gas diffusivity (m²/s) on every uptake channel for that gas and
use probabilities before gas diffusion losses. Each particle shares one
diffusion limit across those channels at its current radius.

Start with uptake into a fresh material followed by first-order aging.
Turn off uptake and aging in separate controls, check the initial bulk decay
or uptake flux independently, then refine the step for the coupled run.
For simultaneous condensation and reactions, report species ownership and
splitting order. The worked example qualifies specific cases on its recorded
backends. Use chamber analysis for fitting measurement histories and reaction
discovery for selecting among candidate mechanisms.

For installed documentation and older-version lookup, use the bundled
[version-matched documentation guide](../../references/sources.md).

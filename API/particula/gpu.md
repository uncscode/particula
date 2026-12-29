# particula.gpu

*module*

Experimental GPU acceleration module for particula.

This module provides GPU-accelerated data containers and CPU↔Warp
conversion helpers using NVIDIA Warp for high-performance particle
simulations.

Its low-level containers, conversion helpers, and explicit-transfer/direct-
kernel workflow are experimental. Their current import paths and caller-owned
transfer model remain supported.

The GPU module enables:
- GPU-resident particle, gas, and environment data via Warp structs
- Efficient multi-box CFD simulations with batch dimensions
- Manual transfer control between CPU and GPU (to_warp/from_warp)
- Top-level availability and transfer helpers, while direct GPU step imports
  live under ``particula.gpu.kernels``

> **Example**
>
> >>> import warp as wp
> >>> from particula.gpu import WarpParticleData, WarpGasData
> >>> wp.init()
> >>> # Create particle data for 2 boxes, 100 particles, 3 species
> >>> data = WarpParticleData()
> >>> data.masses = wp.zeros((2, 100, 3), dtype=wp.float64)

> **References**
>
> NVIDIA Warp documentation: https://nvidia.github.io/warp/

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/__init__.py#L1-L1)

## particula.gpu.__getattr__

*function*

```python
def __getattr__(name: str) -> Any
```

Resolve a public GPU symbol on first access and cache it in this module.

**Parameters**

- `name` (`str`) — Requested device type, availability flag or transfer helper.

**Returns**

- (`Any`) — The availability flag, requested type or callable.

**Raises**

- `AttributeError` — The module does not export the requested name.
- `RuntimeError` — A requested device type requires an unavailable Warp.
- `ImportError` — The statistical transfer module cannot import Warp.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/__init__.py#L90-L144)

**Modules**

- `particula.gpu._vapor_pressure`
- `particula.gpu.conversion`
- `particula.gpu.dynamics`
- `particula.gpu.kernels`
- `particula.gpu.nucleation_species_mapping`
- `particula.gpu.population_metadata`
- `particula.gpu.properties`
- `particula.gpu.species_mapping`
- `particula.gpu.statistical_coagulation`
- `particula.gpu.statistical_condensation`
- `particula.gpu.statistical_exchange`
- `particula.gpu.statistical_ions`
- `particula.gpu.statistical_loss`
- `particula.gpu.statistical_particles`
- `particula.gpu.statistical_pipeline`
- `particula.gpu.statistical_source`
- `particula.gpu.statistical_transport`
- `particula.gpu.warp_types`

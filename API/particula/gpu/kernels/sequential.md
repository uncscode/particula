# particula.gpu.kernels.sequential

*module*

Synchronous direct stochastic simulation on Warp CPU or CUDA.

One thread owns a box through all its events. Only the fixed random tape
travels to the device and the event log and validation flags return.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/sequential.py#L1-L1)

## particula.gpu.kernels.sequential._sequential

*function*

```python
def _sequential(masses: Any, population: Any, charge: Any, density: Any, volume: Any, dt: wp.float64, constant: wp.float64, viscosity: wp.float64, path: wp.float64, draws: Any, radius: Any, speed: Any, times: Any, pairs: Any, counts: Any)
```

Rebuild transport after each jump and scan the live triangle twice.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/sequential.py#L34-L141)

## particula.gpu.kernels.sequential.sequential_resolved_step_gpu

*function*

```python
def sequential_resolved_step_gpu(particles: Any, time_step: float, *, rng: np.random.Generator, config: SequentialResolvedConfig = _DEFAULT_CONFIG) -> ResolvedEvents
```

Advance equal-count resolved Warp particles in place synchronously.

**Parameters**

- `particles` (`Any`) — WarpParticleData on CPU or CUDA with water in masses.
- `time_step` (`float`) — Nonnegative duration (s).
- `rng` (`np.random.Generator`) — Caller-owned host generator for the fixed uniform draw tape.
- `config` (`SequentialResolvedConfig`) (default: `_DEFAULT_CONFIG`) — Kernel, air conditions and per-box work limits.

**Returns**

- (`ResolvedEvents`) — Host event log in chronological order per box.

**Raises**

- `ValueError` — Invalid data, arithmetic or work limit. Validation and
simulation failures precede publication of particle and RNG state.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/sequential.py#L144-L226)

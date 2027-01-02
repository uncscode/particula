# particula.gpu.kernels.super_droplet

*module*

Resident weighted super-droplets with tabulated or native pair rates.

This standalone reference solver follows Shima et al. (2009), §5.1.3,
https://doi.org/10.1002/qj.441. It does not use the equal-weight resolved
pipeline or the private dry Brownian lattice.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L1-L1)

## particula.gpu.kernels.super_droplet.PreparedSuperDroplets

*class*

```python
class PreparedSuperDroplets
```

Upload a fixed batch and retain its arrays on one Warp device.

**Parameters**

- `state` (`SuperDropletState`) — Initial slots, copied on upload. Empty slots must be zero.
- `density` — Positive kg/m³ for each dry species followed by water. Wet radius follows additive material volumes.
- `volume` — Positive represented air volume per box (m³).
- `kernel_radius` — Increasing positive radius nodes (m).
- `kernel` — Symmetric nonnegative table (m³/s) or SuperDropletKernel.
- `time_step` (`float`) — Prepared step duration in seconds.
- `device` (`str`) — Explicit Warp device such as "cpu" or "cuda:0".
- `seed` (`int`) (default: `0`) — Nonnegative integer for independent per-box stream starts.
- `multiple_collection` (`bool`) (default: `False`) — Permit stochastic rounding above one.

Use from one host thread on the original Warp stream. Steps enqueue
without inspection. Call check(), snapshot() or checkpoint() to detect
errors. A failed step and all later queued steps leave live state and
random cursors untouched until the error is acknowledged by inspection.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L167-L374)

### particula.gpu.kernels.super_droplet.PreparedSuperDroplets._buffers

*attribute* · *instance attribute*

```python
_buffers = Buffers()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L263-L263)

### particula.gpu.kernels.super_droplet.PreparedSuperDroplets._device

*attribute* · *instance attribute*

```python
_device = wp.get_device(device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L245-L245)

### particula.gpu.kernels.super_droplet.PreparedSuperDroplets._dt

*attribute* · *instance attribute*

```python
_dt = _time(time_step)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L206-L206)

### particula.gpu.kernels.super_droplet.PreparedSuperDroplets._graph

*attribute* · *instance attribute*

```python
_graph = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L247-L247)

### particula.gpu.kernels.super_droplet.PreparedSuperDroplets._multiple

*attribute* · *instance attribute*

```python
_multiple = int(multiple_collection)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L207-L207)

### particula.gpu.kernels.super_droplet.PreparedSuperDroplets._shape

*attribute* · *instance attribute*

```python
_shape = packed.shape
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L248-L248)

### particula.gpu.kernels.super_droplet.PreparedSuperDroplets._signature

*attribute* · *instance attribute*

```python
_signature = digest.hexdigest()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L262-L262)

### particula.gpu.kernels.super_droplet.PreparedSuperDroplets._stream

*attribute* · *instance attribute*

```python
_stream = self._device.stream if self._device.is_cuda else None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L246-L246)

### particula.gpu.kernels.super_droplet.PreparedSuperDroplets.__init__

*method*

```python
def __init__(state: SuperDropletState, *, density, volume, kernel_radius, kernel, time_step: float, device: str, seed: int = 0, multiple_collection: bool = False)
```

Validate and allocate all live and staging arrays.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L188-L295)

### particula.gpu.kernels.super_droplet.PreparedSuperDroplets._guard

*method*

```python
def _guard()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L297-L299)

### particula.gpu.kernels.super_droplet.PreparedSuperDroplets.capture

*method*

```python
def capture() -> None
```

Record a native CUDA step without advancing the batch.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L309-L322)

### particula.gpu.kernels.super_droplet.PreparedSuperDroplets.check

*method*

```python
def check() -> None
```

Read and acknowledge a pending rejection, raising ValueError.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L324-L338)

### particula.gpu.kernels.super_droplet.PreparedSuperDroplets.checkpoint

*method*

```python
def checkpoint() -> SuperDropletCheckpoint
```

Download exact state and RNG bytes after checking queued steps.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L348-L354)

### particula.gpu.kernels.super_droplet.PreparedSuperDroplets.restore

*method*

```python
def restore(checkpoint: SuperDropletCheckpoint) -> None
```

Replace state in place from a trusted compatible checkpoint.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L356-L374)

### particula.gpu.kernels.super_droplet.PreparedSuperDroplets.snapshot

*method*

```python
def snapshot() -> SuperDropletState
```

Check status and download a detached state.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L340-L346)

### particula.gpu.kernels.super_droplet.PreparedSuperDroplets.step

*method*

```python
def step() -> None
```

Enqueue one prepared interval, replaying the graph if captured.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L301-L307)

## particula.gpu.kernels.super_droplet.SuperDropletCheckpoint

*class* · *dataclass*

```python
class SuperDropletCheckpoint
```

Immutable same-plan continuation including per-box random cursors.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L48-L55)

### particula.gpu.kernels.super_droplet.SuperDropletCheckpoint.checksum

*attribute* · *instance attribute*

```python
checksum: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L55-L55)

### particula.gpu.kernels.super_droplet.SuperDropletCheckpoint.particles

*attribute* · *instance attribute*

```python
particles: bytes
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L53-L53)

### particula.gpu.kernels.super_droplet.SuperDropletCheckpoint.rng

*attribute* · *instance attribute*

```python
rng: bytes
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L54-L54)

### particula.gpu.kernels.super_droplet.SuperDropletCheckpoint.signature

*attribute* · *instance attribute*

```python
signature: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L52-L52)

### particula.gpu.kernels.super_droplet.SuperDropletCheckpoint.__init__

*method*

```python
def __init__(signature: str, particles: bytes, rng: bytes, checksum: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L0-L0)

## particula.gpu.kernels.super_droplet.SuperDropletKernel

*class* · *dataclass*

```python
class SuperDropletKernel
```

Select native reference pair rates with common air properties.

**Attributes**

- `mechanisms` (`tuple[str, ...]`) — Explicit tuple of supported Warp mechanism names.
- `temperature` (`float`) — Absolute air temperature (K).
- `pressure` (`float`) — Air pressure (Pa).
- `dissipation` (`float`) — Turbulent energy dissipation (m²/s³).
- `fluid_density` (`float`) — Air density (kg/m³).
- `charged_model` (`str`) — Named charged Brownian fit.
- `hamaker_constant` (`float | None`) — Dispersion constant (J) for van der Waals.
- `relative_permittivity` (`float | None`) — Dimensionless dielectric constant for dispersion.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L111-L133)

### particula.gpu.kernels.super_droplet.SuperDropletKernel.charged_model

*attribute* · *class attribute* · *instance attribute*

```python
charged_model: str = 'hard_sphere'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L131-L131)

### particula.gpu.kernels.super_droplet.SuperDropletKernel.dissipation

*attribute* · *instance attribute*

```python
dissipation: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L129-L129)

### particula.gpu.kernels.super_droplet.SuperDropletKernel.fluid_density

*attribute* · *instance attribute*

```python
fluid_density: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L130-L130)

### particula.gpu.kernels.super_droplet.SuperDropletKernel.hamaker_constant

*attribute* · *class attribute* · *instance attribute*

```python
hamaker_constant: float | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L132-L132)

### particula.gpu.kernels.super_droplet.SuperDropletKernel.mechanisms

*attribute* · *instance attribute*

```python
mechanisms: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L126-L126)

### particula.gpu.kernels.super_droplet.SuperDropletKernel.pressure

*attribute* · *instance attribute*

```python
pressure: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L128-L128)

### particula.gpu.kernels.super_droplet.SuperDropletKernel.relative_permittivity

*attribute* · *class attribute* · *instance attribute*

```python
relative_permittivity: float | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L133-L133)

### particula.gpu.kernels.super_droplet.SuperDropletKernel.temperature

*attribute* · *instance attribute*

```python
temperature: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L127-L127)

### particula.gpu.kernels.super_droplet.SuperDropletKernel.__init__

*method*

```python
def __init__(mechanisms: tuple[str, ...], temperature: float, pressure: float, dissipation: float, fluid_density: float, charged_model: str = 'hard_sphere', hamaker_constant: float | None = None, relative_permittivity: float | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L0-L0)

## particula.gpu.kernels.super_droplet.SuperDropletState

*class* · *dataclass*

```python
class SuperDropletState
```

Detached fp64 arrays with leading axes (box, slot).

**Attributes**

- `multiplicity` (`NDArray[np.float64]`) — Represented count per slot.
- `masses` (`NDArray[np.float64]`) — Dry kg per droplet, with a trailing species axis.
- `water` (`NDArray[np.float64]`) — Water kg per droplet.
- `charge` (`NDArray[np.float64]`) — Signed elementary charges per droplet.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L31-L45)

### particula.gpu.kernels.super_droplet.SuperDropletState.charge

*attribute* · *instance attribute*

```python
charge: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L45-L45)

### particula.gpu.kernels.super_droplet.SuperDropletState.masses

*attribute* · *instance attribute*

```python
masses: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L43-L43)

### particula.gpu.kernels.super_droplet.SuperDropletState.multiplicity

*attribute* · *instance attribute*

```python
multiplicity: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L42-L42)

### particula.gpu.kernels.super_droplet.SuperDropletState.water

*attribute* · *instance attribute*

```python
water: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L44-L44)

### particula.gpu.kernels.super_droplet.SuperDropletState.__init__

*method*

```python
def __init__(multiplicity: NDArray[np.float64], masses: NDArray[np.float64], water: NDArray[np.float64], charge: NDArray[np.float64]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L0-L0)

## particula.gpu.kernels.super_droplet._array

*function*

```python
def _array(value)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L58-L70)

## particula.gpu.kernels.super_droplet._pack

*function*

```python
def _pack(state: SuperDropletState)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L73-L97)

## particula.gpu.kernels.super_droplet._resolve

*function*

```python
def _resolve(kernel)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L136-L164)

## particula.gpu.kernels.super_droplet._time

*function*

```python
def _time(value)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L100-L108)

## particula.gpu.kernels.super_droplet.super_droplet_step_gpu

*function*

```python
def super_droplet_step_gpu(plan: PreparedSuperDroplets, time_step: float) -> None
```

Enqueue one direct interval (s) on a resident batch without replay.

A zero interval consumes no draws. Inspect plan.check() after a sequence
to detect failed trials. No host readbacks occur during submission.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/super_droplet.py#L377-L399)

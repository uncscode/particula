# particula.dynamics.optical_heating

*module*

Optically thin heating and one-way water evaporation of wet spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L1-L1)

## particula.dynamics.optical_heating._ADVANCE

*attribute* · *module attribute*

```python
_ADVANCE = OpticalHeating.advance
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L378-L378)

## particula.dynamics.optical_heating._BUCK

*attribute* · *module attribute*

```python
_BUCK = WaterBuckStrategy.pure_vapor_pressure
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L380-L380)

## particula.dynamics.optical_heating._EXECUTE

*attribute* · *module attribute*

```python
_EXECUTE = OpticalHeating.execute
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L376-L376)

## particula.dynamics.optical_heating._HEAT_CHANNELS

*attribute* · *module attribute*

```python
_HEAT_CHANNELS = ('absorbed', 'conduction', 'radiation', 'latent', 'sensible')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L20-L20)

## particula.dynamics.optical_heating._MAX_K

*attribute* · *module attribute*

```python
_MAX_K = 373.15
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L22-L22)

## particula.dynamics.optical_heating._MIN_K

*attribute* · *module attribute*

```python
_MIN_K = 273.15
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L21-L21)

## particula.dynamics.optical_heating._SUBSTEP

*attribute* · *module attribute*

```python
_SUBSTEP = OpticalHeating._box_substep_observations
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L377-L377)

## particula.dynamics.optical_heating._VALIDATE

*attribute* · *module attribute*

```python
_VALIDATE = OpticalHeating.validate
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L379-L379)

## particula.dynamics.optical_heating._WATER

*attribute* · *module attribute*

```python
_WATER = WaterBuckStrategy()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L23-L23)

## particula.dynamics.optical_heating.HeatingPhysics

*class* · *dataclass*

```python
class HeatingPhysics
```

Prescribed continuum transport and liquid-solution properties.

Conductivity is W/(m K), water diffusivity is m²/s, specific heat
capacities are J/(kg K), latent heat is J/kg, and radiation_temperature
is K. Kappa and grey infrared emissivity are dimensionless.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L26-L62)

### particula.dynamics.optical_heating.HeatingPhysics.conductivity

*attribute* · *class attribute* · *instance attribute*

```python
conductivity: float = 0.026
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L36-L36)

### particula.dynamics.optical_heating.HeatingPhysics.diffusivity

*attribute* · *class attribute* · *instance attribute*

```python
diffusivity: float = 2.5e-05
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L37-L37)

### particula.dynamics.optical_heating.HeatingPhysics.emissivity

*attribute* · *class attribute* · *instance attribute*

```python
emissivity: float = 0.95
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L41-L41)

### particula.dynamics.optical_heating.HeatingPhysics.kappa

*attribute* · *class attribute* · *instance attribute*

```python
kappa: float = 0.3
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L35-L35)

### particula.dynamics.optical_heating.HeatingPhysics.latent_heat

*attribute* · *class attribute* · *instance attribute*

```python
latent_heat: float = 2440000.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L40-L40)

### particula.dynamics.optical_heating.HeatingPhysics.radiation_temperature

*attribute* · *class attribute* · *instance attribute*

```python
radiation_temperature: float = 298.15
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L42-L42)

### particula.dynamics.optical_heating.HeatingPhysics.solute_heat_capacity

*attribute* · *class attribute* · *instance attribute*

```python
solute_heat_capacity: float = 1500.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L39-L39)

### particula.dynamics.optical_heating.HeatingPhysics.water_heat_capacity

*attribute* · *class attribute* · *instance attribute*

```python
water_heat_capacity: float = 4180.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L38-L38)

### particula.dynamics.optical_heating.HeatingPhysics.__init__

*method*

```python
def __init__(kappa: float = 0.3, conductivity: float = 0.026, diffusivity: float = 2.5e-05, water_heat_capacity: float = 4180.0, solute_heat_capacity: float = 1500.0, latent_heat: float = 2440000.0, emissivity: float = 0.95, radiation_temperature: float = 298.15) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L0-L0)

### particula.dynamics.optical_heating.HeatingPhysics.__post_init__

*method*

```python
def __post_init__()
```

Validate physical constants before evaluating a temperature root.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L44-L62)

## particula.dynamics.optical_heating.OpticalHeating

*class*

```python
class OpticalHeating(BoxProcess)
```

Bases: `particula.box_process.BoxProcess`

Heat a particle-resolved water/solute population with irradiance.

The irradiances are band-integrated W/m², one value per configured
wavelength. Absorption is recomputed from live wet sizes and composition
at the start of the process. Use attach_fields() before preparing the
sequence. Each box exchanges heat with its fixed-temperature gas and a
grey radiation bath. Evaporated water enters the named gas species.

The liquid, spherical continuum model neglects curvature in the vapor
balance. Its transport coefficients are prescribed. Complete optical
heat exchange and mass loss are implicit in particle temperature.
Geometry, irradiance, heat capacity and surrounding gas are evaluated
at the beginning of each cycle.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L135-L373)

### particula.dynamics.optical_heating.OpticalHeating._namespace

*attribute* · *class attribute* · *instance attribute*

```python
_namespace = 'optical_heating'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L151-L151)

### particula.dynamics.optical_heating.OpticalHeating.energy_fields

*attribute* · *instance attribute*

```python
energy_fields = tuple(({name}.{key}_energy for key in _HEAT_CHANNELS))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L190-L192)

### particula.dynamics.optical_heating.OpticalHeating.gas_water

*attribute* · *instance attribute*

```python
gas_water = gas_water
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L186-L186)

### particula.dynamics.optical_heating.OpticalHeating.irradiance

*attribute* · *instance attribute*

```python
irradiance = tuple((float(value) for value in flux))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L185-L185)

### particula.dynamics.optical_heating.OpticalHeating.optics

*attribute* · *instance attribute*

```python
optics = optics
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L166-L166)

### particula.dynamics.optical_heating.OpticalHeating.physics

*attribute* · *instance attribute*

```python
physics = HeatingPhysics() if physics is None else physics
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L167-L167)

### particula.dynamics.optical_heating.OpticalHeating.power_field

*attribute* · *instance attribute*

```python
power_field = {name}.absorbed_power
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L189-L189)

### particula.dynamics.optical_heating.OpticalHeating.temperature_field

*attribute* · *instance attribute*

```python
temperature_field = {name}.temperature
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L188-L188)

### particula.dynamics.optical_heating.OpticalHeating.water_material

*attribute* · *instance attribute*

```python
water_material = water_material
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L187-L187)

### particula.dynamics.optical_heating.OpticalHeating.extension_id

*attribute* · *instance attribute*

```python
extension_id = extension_id or name
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L105-L105)

### particula.dynamics.optical_heating.OpticalHeating.name

*attribute* · *instance attribute*

```python
name = name
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L100-L100)

### particula.dynamics.optical_heating.OpticalHeating.parameters

*attribute* · *instance attribute*

```python
parameters = parameters
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L110-L110)

### particula.dynamics.optical_heating.OpticalHeating.reads

*attribute* · *instance attribute*

```python
reads = tuple(reads)
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L101-L101)

### particula.dynamics.optical_heating.OpticalHeating.representations

*attribute* · *instance attribute*

```python
representations = tuple(representations)
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L104-L104)

### particula.dynamics.optical_heating.OpticalHeating.stochastic

*attribute* · *instance attribute*

```python
stochastic = stochastic
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L103-L103)

### particula.dynamics.optical_heating.OpticalHeating.version

*attribute* · *instance attribute*

```python
version = version
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L111-L111)

### particula.dynamics.optical_heating.OpticalHeating.writes

*attribute* · *instance attribute*

```python
writes = tuple(writes)
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L102-L102)

### particula.dynamics.optical_heating.OpticalHeating._bulk_layout

*attribute* · *class attribute* · *instance attribute*

```python
_bulk_layout: BulkLayout | None = None
```

Inherited from: `particula.runnable.RunnableABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L163-L163)

### particula.dynamics.optical_heating.OpticalHeating.__init__

*method*

```python
def __init__(optics, irradiance, *, gas_water, water_material=0, physics=None, name='optical_heating')
```

Bind optical forcing, liquid material index and gas species name.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L153-L216)

### particula.dynamics.optical_heating.OpticalHeating._box_substep_observations

*method*

```python
def _box_substep_observations(validating=False)
```

Commit optics only when every box in this substep publishes.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L292-L304)

### particula.dynamics.optical_heating.OpticalHeating._specs

*method*

```python
def _specs()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L228-L235)

### particula.dynamics.optical_heating.OpticalHeating._validate_representation

*method*

```python
def _validate_representation(aerosol)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L237-L241)

### particula.dynamics.optical_heating.OpticalHeating.advance

*method*

```python
def advance(aerosol, *, time, time_step, context)
```

Advance one box and add represented water and energy inventories.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L306-L373)

### particula.dynamics.optical_heating.OpticalHeating.attach_fields

*method*

```python
def attach_fields(aerosol)
```

Register diagnostic and thermal state on the initial aerosol.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L243-L250)

### particula.dynamics.optical_heating.OpticalHeating.configuration

*method*

```python
def configuration()
```

Return the parameters retained in exact process identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L218-L226)

### particula.dynamics.optical_heating.OpticalHeating.validate

*method*

```python
def validate(aerosol)
```

Require resolved slots, two materials and mapped vapor.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L252-L290)

### particula.dynamics.optical_heating.OpticalHeating.execute

*method*

```python
def execute(aerosol, time_step, sub_steps=1, *, context=None, time=0.0, _end_time=None)
```

Inherited from: `particula.box_process.BoxProcess`

Publish a successful process substep atomically across boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L128-L215)

### particula.dynamics.optical_heating.OpticalHeating.__or__

*method*

```python
def __or__(other: RunnableABC) -> RunnableSequence
```

Inherited from: `particula.runnable.RunnableABC`

Chain this Runnable with another using the '|' operator.

This method enables an easy way to sequence processes, so they
can be executed in a defined order.

**Parameters**

- `other` (`RunnableABC`) — Another Runnable to append after this one.

**Returns**

- (`RunnableSequence`) — A sequence containing both processes.

**Examples**

```py title="Chaining two processes"
combined_process = process1 | process2
final_aerosol = combined_process.execute(aerosol, time_step=1.0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L376-L397)

### particula.dynamics.optical_heating.OpticalHeating._advance_box

*method*

```python
def _advance_box(aerosol, time_step)
```

Inherited from: `particula.runnable.RunnableABC`

Dispatch one staged interval through the native extension seam.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L260-L262)

### particula.dynamics.optical_heating.OpticalHeating._box_worker

*method*

```python
def _box_worker(box, boxes, transaction)
```

Inherited from: `particula.runnable.RunnableABC`

Create isolated hook state for a single box.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L248-L250)

### particula.dynamics.optical_heating.OpticalHeating._execute_box

*method*

```python
def _execute_box(aerosol, time_step, sub_steps=1)
```

Inherited from: `particula.runnable.RunnableABC`

Execute the single-box numerical building block.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L264-L266)

### particula.dynamics.optical_heating.OpticalHeating._is_stochastic

*method*

```python
def _is_stochastic(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Report whether this process requires independent box streams.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L244-L246)

### particula.dynamics.optical_heating.OpticalHeating._prepare_commit

*method*

```python
def _prepare_commit(workers, uses_context)
```

Inherited from: `particula.runnable.RunnableABC`

Prepare a non-failing diagnostics publisher before numeric writes.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L252-L254)

### particula.dynamics.optical_heating.OpticalHeating._publish_batch

*method*

```python
def _publish_batch(aerosol, candidate, writers)
```

Inherited from: `particula.runnable.RunnableABC`

Commit all boxes together after successful staging.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L233-L235)

### particula.dynamics.optical_heating.OpticalHeating._rate_box

*method*

```python
def _rate_box(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Evaluate the single-box numerical building block.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L256-L258)

### particula.dynamics.optical_heating.OpticalHeating._validate_batch

*method*

```python
def _validate_batch(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Validate process-wide controls before staging boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L237-L238)

### particula.dynamics.optical_heating.OpticalHeating._writer_fields

*method*

```python
def _writer_fields(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Declare numeric destinations for transactional publication.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L240-L242)

### particula.dynamics.optical_heating.OpticalHeating.prepare

*method*

```python
def prepare(aerosol: Aerosol, *, time_step: float, backend: Backend | None = None, device: str = 'cuda:0', root_seed: int = 0, logical_box_ids=None, process_registry=None, condensation_reduction: str = 'auto', coagulation_work_config=None, coagulation_subcycling=None, statistical_coupling=None, statistical_capacity=None, time: float = 0.0) -> PreparedOwner
```

Inherited from: `particula.runnable.RunnableABC`

Upload native state once and prepare supported resident GPU physics.

**Parameters**

- `aerosol` (`Aerosol`) — Initial native particle, gas and environment state.
- `time_step` (`float`) — Fixed duration of each complete process cycle [s].
- `backend` (`Backend | None`) (default: `None`) — Backend.WARP by default; CPU execution uses execute().
- `device` (`str`) (default: `'cuda:0'`) — Explicit Warp device, default CUDA device zero.
- `root_seed` (`int`) (default: `0`) — Seed for persistent random streams. In a coupled statistical cycle, collisions, binomial loss and ion events share one counter per logical box. Fresh preparation resets counters, so choose a new seed for an independent segment.
- `logical_box_ids` (default: `None`) — Optional stable identities in physical box order.
- `process_registry` (default: `None`) — Exact-type custom GPU adapter registrations.
- `condensation_reduction` (`str`) (default: `'auto'`) — Slot summation mode (auto, serial, chunked).
- `coagulation_work_config` (default: `None`) — Coagulation budgets and maximum parallel pair-search lanes per box (CoagulationWorkConfig).
- `coagulation_subcycling` (default: `None`) — Optional bounded adaptive policy.
- `statistical_coupling` (default: `None`) — Optional end-of-cycle ions and exchange.
- `statistical_capacity` (default: `None`) — Fixed flank slots per statistical box, including vacant slots for births, daughters and transfers.
- `time` (`float`) (default: `0.0`) — Absolute initial simulation time [s].

**Returns**

- (`PreparedOwner`) — An owned prepared simulation. Use its context manager or close().
- (`PreparedOwner`) — snapshot() returns detached CPU state for analysis and plotting.

**Raises**

- `ValueError` — If process physics or state cannot be represented.
- `RuntimeError` — If the requested runtime/device is unavailable.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L268-L334)

### particula.dynamics.optical_heating.OpticalHeating.rate

*method*

```python
def rate(aerosol: Aerosol) -> Any
```

Inherited from: `particula.runnable.RunnableABC`

Evaluate detached box hooks and retain a leading box axis.

A bulk hook returns an ordered mapping of scalar tendencies per
second. Each key yields a detached float64 vector of shape (B,).
Other hooks retain their stacked array result.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L165-L176)

### particula.dynamics.optical_heating.OpticalHeating.resume

*method*

```python
def resume(checkpoint: PreparedCheckpoint, *, backend: Backend | None = None, device: str | None = None, process_registry=None, retry_subcycling=None) -> PreparedOwner
```

Inherited from: `particula.runnable.RunnableABC`

Resume exact saved state using the same process configuration.

**Parameters**

- `checkpoint` (`PreparedCheckpoint`) — Exact continuation returned by a prepared owner.
- `backend` (`Backend | None`) (default: `None`) — Backend.WARP by default.
- `device` (`str | None`) (default: `None`) — Exact checkpoint device by default; migration rejects.
- `process_registry` (default: `None`) — Compatible caller-supplied GPU implementations.
- `retry_subcycling` (default: `None`) — Explicitly relax a saved adaptive coagulation policy while retaining the outer timestep and random streams.

**Returns**

- (`PreparedOwner`) — A new owner preserving state, RNG words, timestep and counters.
- (`PreparedOwner`) — Capture is explicit again; native graph handles are never restored.

**Raises**

- `ValueError` — If configuration, order, schema or device differs, or
current population cannot be admitted (e.g. unequal Brownian
counts after a later process injected new particles).

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L336-L374)

## particula.dynamics.optical_heating._native

*function*

```python
def _native(process)
```

Do not attribute a substituted thermal or vapor calculation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L383-L403)

## particula.dynamics.optical_heating.heating_step

*function*

```python
def heating_step(radius, water, solute, activity, absorbed, old_temperature, ambient, vapor, water_molar_mass, dt, physics)
```

Solve one frozen-radius energy balance with conservative mass loss.

Returns new temperature [K], water transferred to gas [kg per particle],
and one energy amount [J per particle] for each heating ledger.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/optical_heating.py#L65-L132)

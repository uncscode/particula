# particula.execution.prepared_types

*module*

CPU-only result types for prepared simulation observations.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L1-L1)

## particula.execution.prepared_types.SimulationCheckpoint

*class* · *dataclass*

```python
class SimulationCheckpoint
```

In-memory, exact-device continuation of a prepared simulation.

Canonical resident bytes preserve primary state, acquired sidecars and
random words. The frozen process plans and timestep identify the compatible
runnable sequence. Schema v2 adds absolute initial time, field descriptors
and bytes, declared adapter-state bytes, and the device clock. Python
implementations are supplied again through the registry at restart.
The explicit v1 reader accepts built-in-only state with a zero time origin.
Auxiliary bytes preserve process ledgers, including crossing counts and
run identity when the diameter observer is enabled.
Resident CPU inspection arrays are detached but are not restart authority.
This is not a portable disk format or a device-migration interface.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L21-L49)

### particula.execution.prepared_types.SimulationCheckpoint.auxiliary

*attribute* · *class attribute* · *instance attribute*

```python
auxiliary: tuple[CheckpointPayload, ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L41-L41)

### particula.execution.prepared_types.SimulationCheckpoint.clock

*attribute* · *class attribute* · *instance attribute*

```python
clock: CheckpointPayload | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L46-L46)

### particula.execution.prepared_types.SimulationCheckpoint.execution_mode

*attribute* · *class attribute* · *instance attribute*

```python
execution_mode: str = 'resident'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L47-L47)

### particula.execution.prepared_types.SimulationCheckpoint.extension_state

*attribute* · *class attribute* · *instance attribute*

```python
extension_state: tuple[CheckpointPayload, ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L45-L45)

### particula.execution.prepared_types.SimulationCheckpoint.field_payloads

*attribute* · *class attribute* · *instance attribute*

```python
field_payloads: tuple[CheckpointPayload, ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L44-L44)

### particula.execution.prepared_types.SimulationCheckpoint.field_specs

*attribute* · *class attribute* · *instance attribute*

```python
field_specs: tuple[FieldSpec, ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L43-L43)

### particula.execution.prepared_types.SimulationCheckpoint.host_rng

*attribute* · *class attribute* · *instance attribute*

```python
host_rng: bytes | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L48-L48)

### particula.execution.prepared_types.SimulationCheckpoint.initial_time

*attribute* · *class attribute* · *instance attribute*

```python
initial_time: float = 0.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L42-L42)

### particula.execution.prepared_types.SimulationCheckpoint.processes

*attribute* · *instance attribute*

```python
processes: tuple[_ProcessPlan | GPUProcessPlan, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L39-L39)

### particula.execution.prepared_types.SimulationCheckpoint.resident

*attribute* · *instance attribute*

```python
resident: ResidentCheckpoint
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L38-L38)

### particula.execution.prepared_types.SimulationCheckpoint.schema_version

*attribute* · *instance attribute*

```python
schema_version: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L37-L37)

### particula.execution.prepared_types.SimulationCheckpoint.statistical_template

*attribute* · *class attribute* · *instance attribute*

```python
statistical_template: bytes | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L49-L49)

### particula.execution.prepared_types.SimulationCheckpoint.time_step

*attribute* · *instance attribute*

```python
time_step: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L40-L40)

### particula.execution.prepared_types.SimulationCheckpoint.__init__

*method*

```python
def __init__(schema_version: int, resident: ResidentCheckpoint, processes: tuple[_ProcessPlan | GPUProcessPlan, ...], time_step: float, auxiliary: tuple[CheckpointPayload, ...] = (), initial_time: float = 0.0, field_specs: tuple[FieldSpec, ...] = (), field_payloads: tuple[CheckpointPayload, ...] = (), extension_state: tuple[CheckpointPayload, ...] = (), clock: CheckpointPayload | None = None, execution_mode: str = 'resident', host_rng: bytes | None = None, statistical_template: bytes | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L0-L0)

## particula.execution.prepared_types.SimulationDiagnostics

*class* · *dataclass*

```python
class SimulationDiagnostics
```

Detached per-box diagnostics; no particle-slot arrays are downloaded.

Number and charge concentrations are in m^-3 and elementary charges/m³.
Particle/gas mass concentrations are kg/m³ in their independent species
orders. Active slots count representatives, while number concentration
includes multiplicity. Latent energy, when configured, is the last step's
signed per-box/full-gas energy [J]. Temperature is K, pressure Pa,
and volume m³.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L52-L76)

### particula.execution.prepared_types.SimulationDiagnostics.active_slots

*attribute* · *instance attribute*

```python
active_slots: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L67-L67)

### particula.execution.prepared_types.SimulationDiagnostics.charge_concentration

*attribute* · *instance attribute*

```python
charge_concentration: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L69-L69)

### particula.execution.prepared_types.SimulationDiagnostics.completed_steps

*attribute* · *instance attribute*

```python
completed_steps: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L64-L64)

### particula.execution.prepared_types.SimulationDiagnostics.gas_concentration

*attribute* · *instance attribute*

```python
gas_concentration: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L71-L71)

### particula.execution.prepared_types.SimulationDiagnostics.gas_names

*attribute* · *instance attribute*

```python
gas_names: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L66-L66)

### particula.execution.prepared_types.SimulationDiagnostics.latent_heat_energy

*attribute* · *instance attribute*

```python
latent_heat_energy: np.ndarray | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L76-L76)

### particula.execution.prepared_types.SimulationDiagnostics.number_concentration

*attribute* · *instance attribute*

```python
number_concentration: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L68-L68)

### particula.execution.prepared_types.SimulationDiagnostics.particle_mass_concentration

*attribute* · *instance attribute*

```python
particle_mass_concentration: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L70-L70)

### particula.execution.prepared_types.SimulationDiagnostics.pressure

*attribute* · *instance attribute*

```python
pressure: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L73-L73)

### particula.execution.prepared_types.SimulationDiagnostics.saturation_ratio

*attribute* · *instance attribute*

```python
saturation_ratio: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L74-L74)

### particula.execution.prepared_types.SimulationDiagnostics.simulated_time

*attribute* · *instance attribute*

```python
simulated_time: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L65-L65)

### particula.execution.prepared_types.SimulationDiagnostics.temperature

*attribute* · *instance attribute*

```python
temperature: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L72-L72)

### particula.execution.prepared_types.SimulationDiagnostics.volume

*attribute* · *instance attribute*

```python
volume: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L75-L75)

### particula.execution.prepared_types.SimulationDiagnostics.__init__

*method*

```python
def __init__(completed_steps: int, simulated_time: float, gas_names: tuple[str, ...], active_slots: np.ndarray, number_concentration: np.ndarray, charge_concentration: np.ndarray, particle_mass_concentration: np.ndarray, gas_concentration: np.ndarray, temperature: np.ndarray, pressure: np.ndarray, saturation_ratio: np.ndarray, volume: np.ndarray, latent_heat_energy: np.ndarray | None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L0-L0)

## particula.execution.prepared_types.StatisticalCoagulationCheckpoint

*class* · *dataclass*

```python
class StatisticalCoagulationCheckpoint
```

Continue a weighted collision race at a committed outer step.

The ordered state arrays preserve parent/daughter slot order, remaining
multiplicities, shape data and random counters. Gas and environment are
detached host data. The device identity and runtime restrict exact replay.
Durations are in seconds and the optional subcycle memory limit is in bytes.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L79-L99)

### particula.execution.prepared_types.StatisticalCoagulationCheckpoint.completed_steps

*attribute* · *instance attribute*

```python
completed_steps: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L98-L98)

### particula.execution.prepared_types.StatisticalCoagulationCheckpoint.device

*attribute* · *instance attribute*

```python
device: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L91-L91)

### particula.execution.prepared_types.StatisticalCoagulationCheckpoint.environment

*attribute* · *instance attribute*

```python
environment: EnvironmentData
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L95-L95)

### particula.execution.prepared_types.StatisticalCoagulationCheckpoint.gas

*attribute* · *instance attribute*

```python
gas: GasData
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L94-L94)

### particula.execution.prepared_types.StatisticalCoagulationCheckpoint.initial_time

*attribute* · *instance attribute*

```python
initial_time: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L96-L96)

### particula.execution.prepared_types.StatisticalCoagulationCheckpoint.process

*attribute* · *instance attribute*

```python
process: _ProcessPlan
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L92-L92)

### particula.execution.prepared_types.StatisticalCoagulationCheckpoint.runtime

*attribute* · *instance attribute*

```python
runtime: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L90-L90)

### particula.execution.prepared_types.StatisticalCoagulationCheckpoint.schema_version

*attribute* · *instance attribute*

```python
schema_version: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L89-L89)

### particula.execution.prepared_types.StatisticalCoagulationCheckpoint.state

*attribute* · *instance attribute*

```python
state: tuple[tuple[str, np.ndarray], ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L93-L93)

### particula.execution.prepared_types.StatisticalCoagulationCheckpoint.subcycling

*attribute* · *instance attribute*

```python
subcycling: tuple[float, int, int] | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L99-L99)

### particula.execution.prepared_types.StatisticalCoagulationCheckpoint.time_step

*attribute* · *instance attribute*

```python
time_step: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L97-L97)

### particula.execution.prepared_types.StatisticalCoagulationCheckpoint.__init__

*method*

```python
def __init__(schema_version: int, runtime: tuple, device: tuple, process: _ProcessPlan, state: tuple[tuple[str, np.ndarray], ...], gas: GasData, environment: EnvironmentData, initial_time: float, time_step: float, completed_steps: int, subcycling: tuple[float, int, int] | None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L0-L0)

## particula.execution.prepared_types.StatisticalPipelineCheckpoint

*class* · *dataclass*

```python
class StatisticalPipelineCheckpoint
```

Exact continuation for one fixed-capacity statistical cycle.

**Attributes**

- `inner` (`SimulationCheckpoint`) — Canonical endpoint, gas, forcing and time checkpoint.
- `signature` (`tuple`) — Ordered process configuration, including sampler limits.
- `identity` (`tuple`) — Box, material, ion and exchange identities.
- `template` (`tuple`) — Detached original statistical rows and their clock origins.
- `side` (`tuple`) — Live row and subgroup metadata, free ion counts, random keys, random counters and the next unused product origin.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L122-L139)

### particula.execution.prepared_types.StatisticalPipelineCheckpoint.identity

*attribute* · *instance attribute*

```python
identity: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L137-L137)

### particula.execution.prepared_types.StatisticalPipelineCheckpoint.inner

*attribute* · *instance attribute*

```python
inner: SimulationCheckpoint
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L135-L135)

### particula.execution.prepared_types.StatisticalPipelineCheckpoint.side

*attribute* · *instance attribute*

```python
side: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L139-L139)

### particula.execution.prepared_types.StatisticalPipelineCheckpoint.signature

*attribute* · *instance attribute*

```python
signature: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L136-L136)

### particula.execution.prepared_types.StatisticalPipelineCheckpoint.template

*attribute* · *instance attribute*

```python
template: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L138-L138)

### particula.execution.prepared_types.StatisticalPipelineCheckpoint.__init__

*method*

```python
def __init__(inner: SimulationCheckpoint, signature: tuple, identity: tuple, template: tuple, side: tuple) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L0-L0)

## particula.execution.prepared_types.StatisticalSourceLossCheckpoint

*class* · *dataclass*

```python
class StatisticalSourceLossCheckpoint
```

Exact source or sink continuation, including gas and RNG state.

Gas concentrations are kg/m³ and both clock fields are seconds. Device
arrays are detached at a committed boundary and preserve slot ordering.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L102-L119)

### particula.execution.prepared_types.StatisticalSourceLossCheckpoint.completed_steps

*attribute* · *instance attribute*

```python
completed_steps: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L119-L119)

### particula.execution.prepared_types.StatisticalSourceLossCheckpoint.device

*attribute* · *instance attribute*

```python
device: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L112-L112)

### particula.execution.prepared_types.StatisticalSourceLossCheckpoint.environment

*attribute* · *instance attribute*

```python
environment: EnvironmentData
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L116-L116)

### particula.execution.prepared_types.StatisticalSourceLossCheckpoint.gas

*attribute* · *instance attribute*

```python
gas: GasData
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L115-L115)

### particula.execution.prepared_types.StatisticalSourceLossCheckpoint.initial_time

*attribute* · *instance attribute*

```python
initial_time: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L117-L117)

### particula.execution.prepared_types.StatisticalSourceLossCheckpoint.process

*attribute* · *instance attribute*

```python
process: _ProcessPlan
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L113-L113)

### particula.execution.prepared_types.StatisticalSourceLossCheckpoint.runtime

*attribute* · *instance attribute*

```python
runtime: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L111-L111)

### particula.execution.prepared_types.StatisticalSourceLossCheckpoint.schema_version

*attribute* · *instance attribute*

```python
schema_version: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L110-L110)

### particula.execution.prepared_types.StatisticalSourceLossCheckpoint.state

*attribute* · *instance attribute*

```python
state: tuple[tuple[str, np.ndarray], ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L114-L114)

### particula.execution.prepared_types.StatisticalSourceLossCheckpoint.time_step

*attribute* · *instance attribute*

```python
time_step: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L118-L118)

### particula.execution.prepared_types.StatisticalSourceLossCheckpoint.__init__

*method*

```python
def __init__(schema_version: int, runtime: tuple, device: tuple, process: _ProcessPlan, state: tuple[tuple[str, np.ndarray], ...], gas: GasData, environment: EnvironmentData, initial_time: float, time_step: float, completed_steps: int) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_types.py#L0-L0)

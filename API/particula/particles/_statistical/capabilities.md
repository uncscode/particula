# particula.particles._statistical.capabilities

*module*

Live capability matrix for native statistical particle support.

Each row records process × strategy × backend qualification status synced with
``_reject_statistical_dynamics`` and the owning process adapters.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/capabilities.py#L1-L1)

## particula.particles._statistical.capabilities.CapabilityStatus

*attribute* · *module attribute*

```python
CapabilityStatus = Literal['qualified', 'explicitly_rejected', 'pending', 'not_applicable']
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/capabilities.py#L12-L17)

## particula.particles._statistical.capabilities.STATISTICAL_CAPABILITY_MATRIX

*attribute* · *module attribute*

```python
STATISTICAL_CAPABILITY_MATRIX: tuple[StatisticalCapabilityEntry, ...] = (StatisticalCapabilityEntry(key='storage_transfer', process='storage', strategy='StatisticalParticleData / to_warp_statistical_particles', cpu='qualified', warp_cpu='qualified', cuda='qualified', prepared='not_applicable', adaptive='not_applicable', capture='pending', checkpoint='qualified'), StatisticalCapabilityEntry(key='transport', process='transport', strategy='StatisticalParticleTransport / WarpStatisticalParticleTransport', cpu='qualified', warp_cpu='qualified', cuda='qualified', prepared='not_applicable', adaptive='not_applicable', capture='pending', checkpoint='qualified'), StatisticalCapabilityEntry(key='condensation_isothermal', process='condensation', strategy='MassCondensation(CondensationIsothermal)', cpu='qualified', warp_cpu='qualified', cuda='qualified', prepared='qualified', adaptive='not_applicable', capture='qualified', checkpoint='qualified'), StatisticalCapabilityEntry(key='condensation_staggered', process='condensation', strategy='MassCondensation(CondensationIsothermalStaggered)', cpu='qualified', warp_cpu='explicitly_rejected', cuda='explicitly_rejected', prepared='explicitly_rejected', adaptive='not_applicable', capture='explicitly_rejected', checkpoint='explicitly_rejected', rejection_reason='GPU preparation supports equal-step condensation only (CondensationIsothermal or CondensationLatentHeat).'), StatisticalCapabilityEntry(key='condensation_latent_heat', process='condensation', strategy='MassCondensation(CondensationLatentHeat) without ventilation', cpu='qualified', warp_cpu='qualified', cuda='qualified', prepared='qualified', adaptive='not_applicable', capture='qualified', checkpoint='qualified'), StatisticalCapabilityEntry(key='condensation_adaptive_ode', process='condensation', strategy='CondensationODE / GPUCondensationODE / GPUResidentCondensation', cpu='qualified', warp_cpu='qualified', cuda='qualified', prepared='not_applicable', adaptive='qualified', capture='qualified', checkpoint='qualified'), StatisticalCapabilityEntry(key='condensation_rising_parcel', process='condensation', strategy='StatisticalParcelHandoff(ParcelRK23 / ParcelROS3)', cpu='qualified', warp_cpu='explicitly_rejected', cuda='qualified', prepared='not_applicable', adaptive='qualified', capture='qualified', checkpoint='pending', rejection_reason='Resident multi-vapor parcel requires CUDA conditional graphs.'), StatisticalCapabilityEntry(key='coagulation_resolved_kernels', process='coagulation', strategy='Coagulation(particle_resolved kernels — full_pairs; Brownian size_first)', cpu='qualified', warp_cpu='qualified', cuda='qualified', prepared='qualified', adaptive='qualified', capture='explicitly_rejected', checkpoint='qualified', rejection_reason='Prepared statistical coagulation runs via explicit step() / subcycling without CUDA graph capture.'), StatisticalCapabilityEntry(key='coagulation_non_resolved_or_non_brownian_size_first', process='coagulation', strategy='Coagulation(discrete/continuous_pdf or non-Brownian size_first)', cpu='explicitly_rejected', warp_cpu='explicitly_rejected', cuda='explicitly_rejected', prepared='explicitly_rejected', adaptive='not_applicable', capture='explicitly_rejected', checkpoint='explicitly_rejected', rejection_reason='Statistical coagulation requires particle_resolved kernel strategies, and size_first sampling requires Brownian kernels.'), StatisticalCapabilityEntry(key='nucleation', process='nucleation', strategy='Nucleation', cpu='qualified', warp_cpu='qualified', cuda='qualified', prepared='qualified', adaptive='not_applicable', capture='explicitly_rejected', checkpoint='qualified', rejection_reason='Graph capture is unavailable for this prepared step.'), StatisticalCapabilityEntry(key='wall_loss', process='wall_loss', strategy='WallLoss', cpu='qualified', warp_cpu='qualified', cuda='qualified', prepared='qualified', adaptive='not_applicable', capture='explicitly_rejected', checkpoint='qualified', rejection_reason='Graph capture is unavailable for this prepared step.'), StatisticalCapabilityEntry(key='dilution', process='dilution', strategy='Dilution', cpu='qualified', warp_cpu='qualified', cuda='qualified', prepared='qualified', adaptive='not_applicable', capture='explicitly_rejected', checkpoint='qualified', rejection_reason='Graph capture is unavailable for this prepared step.'), StatisticalCapabilityEntry(key='gas_chemistry', process='chemistry', strategy='GasChemistry (RK23 or ROS3)', cpu='qualified', warp_cpu='qualified', cuda='qualified', prepared='qualified', adaptive='qualified', capture='explicitly_rejected', rejection_reason='Gas chemistry does not support graph capture.', checkpoint='qualified'), StatisticalCapabilityEntry(key='statistical_chemistry', process='chemistry', strategy='StatisticalChemistry (RK23)', cpu='qualified', warp_cpu='qualified', cuda='qualified', prepared='qualified', adaptive='qualified', capture='qualified', checkpoint='qualified'), StatisticalCapabilityEntry(key='statistical_ions', process='ions', strategy='advance_statistical_ions (LF2013)', cpu='qualified', warp_cpu='qualified', cuda='qualified', prepared='not_applicable', adaptive='not_applicable', capture='not_applicable', checkpoint='not_applicable'), StatisticalCapabilityEntry(key='statistical_equilibrium', process='equilibrium', strategy='Equilibria', cpu='explicitly_rejected', warp_cpu='explicitly_rejected', cuda='explicitly_rejected', prepared='explicitly_rejected', adaptive='not_applicable', capture='not_applicable', checkpoint='not_applicable', rejection_reason='Equilibria requires a phase-to-particle mapping.'), StatisticalCapabilityEntry(key='coupled_chemistry_growth', process='pipeline', strategy='StatisticalChemistry | MassCondensation', cpu='qualified', warp_cpu='qualified', cuda='qualified', prepared='qualified', adaptive='not_applicable', capture='qualified', checkpoint='qualified'), StatisticalCapabilityEntry(key='closed_exchange', process='transport', strategy='StatisticalExchange / WarpStatisticalExchange', cpu='qualified', warp_cpu='qualified', cuda='qualified', prepared='not_applicable', adaptive='not_applicable', capture='qualified', checkpoint='qualified'), StatisticalCapabilityEntry(key='prepared_coupled_pipeline', process='pipeline', strategy='Fixed-step statistical endpoints with full-pair collisions', cpu='qualified', warp_cpu='qualified', cuda='qualified', prepared='qualified', adaptive='not_applicable', capture='qualified', checkpoint='qualified'), StatisticalCapabilityEntry(key='coupled_observations', process='observations', strategy='Bulk, CCN and homogeneous optics in coupled cycles', cpu='qualified', warp_cpu='qualified', cuda='qualified', prepared='qualified', adaptive='not_applicable', capture='not_applicable', checkpoint='not_applicable'), StatisticalCapabilityEntry(key='snapshot_observations', process='observations', strategy='Dry counter, concentric spheres and air heating', cpu='qualified', warp_cpu='not_applicable', cuda='not_applicable', prepared='not_applicable', adaptive='not_applicable', capture='not_applicable', checkpoint='not_applicable'), StatisticalCapabilityEntry(key='individual_observations', process='observations', strategy='SeedCohort / DiameterCrossings', cpu='explicitly_rejected', warp_cpu='not_applicable', cuda='not_applicable', prepared='not_applicable', adaptive='not_applicable', capture='not_applicable', checkpoint='not_applicable', rejection_reason='Rows cannot identify individual resolved members.'))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/capabilities.py#L41-L336)

## particula.particles._statistical.capabilities.VALID_STATUSES

*attribute* · *module attribute*

```python
VALID_STATUSES: frozenset[str] = frozenset({'qualified', 'explicitly_rejected', 'pending', 'not_applicable'})
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/capabilities.py#L19-L21)

## particula.particles._statistical.capabilities.StatisticalCapabilityEntry

*class* · *dataclass*

```python
class StatisticalCapabilityEntry
```

One row of the tracked statistical-particle capability matrix.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/capabilities.py#L24-L38)

### particula.particles._statistical.capabilities.StatisticalCapabilityEntry.adaptive

*attribute* · *instance attribute*

```python
adaptive: CapabilityStatus
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/capabilities.py#L35-L35)

### particula.particles._statistical.capabilities.StatisticalCapabilityEntry.capture

*attribute* · *instance attribute*

```python
capture: CapabilityStatus
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/capabilities.py#L36-L36)

### particula.particles._statistical.capabilities.StatisticalCapabilityEntry.checkpoint

*attribute* · *instance attribute*

```python
checkpoint: CapabilityStatus
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/capabilities.py#L37-L37)

### particula.particles._statistical.capabilities.StatisticalCapabilityEntry.cpu

*attribute* · *instance attribute*

```python
cpu: CapabilityStatus
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/capabilities.py#L31-L31)

### particula.particles._statistical.capabilities.StatisticalCapabilityEntry.cuda

*attribute* · *instance attribute*

```python
cuda: CapabilityStatus
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/capabilities.py#L33-L33)

### particula.particles._statistical.capabilities.StatisticalCapabilityEntry.key

*attribute* · *instance attribute*

```python
key: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/capabilities.py#L28-L28)

### particula.particles._statistical.capabilities.StatisticalCapabilityEntry.prepared

*attribute* · *instance attribute*

```python
prepared: CapabilityStatus
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/capabilities.py#L34-L34)

### particula.particles._statistical.capabilities.StatisticalCapabilityEntry.process

*attribute* · *instance attribute*

```python
process: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/capabilities.py#L29-L29)

### particula.particles._statistical.capabilities.StatisticalCapabilityEntry.rejection_reason

*attribute* · *class attribute* · *instance attribute*

```python
rejection_reason: str = ''
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/capabilities.py#L38-L38)

### particula.particles._statistical.capabilities.StatisticalCapabilityEntry.strategy

*attribute* · *instance attribute*

```python
strategy: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/capabilities.py#L30-L30)

### particula.particles._statistical.capabilities.StatisticalCapabilityEntry.warp_cpu

*attribute* · *instance attribute*

```python
warp_cpu: CapabilityStatus
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/capabilities.py#L32-L32)

### particula.particles._statistical.capabilities.StatisticalCapabilityEntry.__init__

*method*

```python
def __init__(key: str, process: str, strategy: str, cpu: CapabilityStatus, warp_cpu: CapabilityStatus, cuda: CapabilityStatus, prepared: CapabilityStatus, adaptive: CapabilityStatus, capture: CapabilityStatus, checkpoint: CapabilityStatus, rejection_reason: str = '') -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/capabilities.py#L0-L0)

## particula.particles._statistical.capabilities.get_capability_entry

*function*

```python
def get_capability_entry(key: str) -> StatisticalCapabilityEntry
```

Look up a tracked capability row by its stable key.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/capabilities.py#L339-L344)
